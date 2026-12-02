"""Rewrite pipeline: original shards -> cleaned, shuffled, evenly sharded RecordV2 in the tree, behind a hard gate.

Per dataset (``plan`` -> ``run`` -> ``finalize`` -> ``verify`` -> ``complete``)
-------------------------------------------------------------------------------
* **plan**: resolve the original shards exactly like ``streams.resolve_dataset_shards`` (frozen), freeze the
  registry (a snapshot of the config file and its hash), size the output (``n_out`` shards of ~384 MiB, at
  least 16) from a sample, and split the output shards into groups that fit the local staging budget.
* **Stage A** (one task per SOURCE shard, per group): every physical record (ordinals count all), the
  ``#src=`` filter, ``DatasetBlocklist.is_blocked`` (checksum verified), ``adapters.adapt`` with the loader's
  default context (the rewritten rows equal what the loader produces today). Rows of blocked raw records are
  logged by record_key (removed/contamination); adapter drops/rejections are logged per raw record
  (removed/invalid); a truncated tail is logged too. Kept rows are appended to local bucket files
  ``b<k>/s<j>.frames`` with ``k = h(seed, record_key) mod n_out``: every duplicate of a key lands in the same
  output shard. The first pass also uploads the per-source index (every adapter row: ordinal, row, frame
  offset, payload length, payload checksum, record_key) and the source-aligned hash lines.
* **Stage B** (one task per OUTPUT shard): collapse record_key duplicates to the first occurrence in
  ``(source index, ordinal, row)`` order, append the negatives of the dropped occurrences to the kept row
  (records.normalize_text / bytes dedupe; never the positive; skipped when scores exist), log every dropped
  occurrence, order by ``h(seed, "pos", record_key)``, write with ``records.TFRecordShardWriter`` (validation
  and key checks on), upload write-once with a crc32c check, write a done marker.
* **finalize**: removed/{contamination,duplicates,invalid}.jsonl and manifest.txt (write-once).
* **verify** (one task per output shard, hard gate): read the uploaded shard from GCS (full CRC), decode
  strictly, ``record_problems(check_keys=True)``, spec identity, empty instruction; the shard's record_key set
  must equal the expected set (index multiset minus logged removals, routed by the shard hash); records
  sampled by hash (>= 1,000 per dataset, all when fewer) are compared byte for byte (every RecordV2 field,
  provenance included) with a reference rebuilt independently from the ORIGINAL shard (ranged read,
  checksum, adapter; merged duplicates rebuilt from every occurrence). Writes ``_hashes/<ds>/<shard>.jsonl.gz``.
* **complete**: only after every check passed: ``_COMPLETE.json`` and card.json.

Rebuilds (``--build-id vN``): write-once objects go to ``<dataset dir>/vN/`` and build state to
``$B/v2data/datasets_tree/vN/``; the seed and shard count of the superseded build are kept, so every shard of the
rebuild must equal the superseded shard minus the records removed on top (checked record by record in the gate);
the dataset root ``card.json`` then names the new build and lists the old one in ``superseded_builds`` (nothing is
deleted). ``--keyed-blocklist-from vM`` removes the records a contamination scan of build vM's TREE shards blocked
(re-keyed by record_key, every blocked record read back and checksum-verified).
``--allow-released`` (2026-10-01, the middle contamination policy): a rebuild under a LIGHTER blocklist may also add
rows, but only the records the superseded build removed as contamination (its ``removed/contamination.jsonl`` keys)
that the new list releases; everything else in the record-by-record comparison is unchanged. With it,
``--keyed-blocklist-from`` may name a build the current one superseded (the lists of scan-after-build datasets were
scanned on v1's tree shards).

    PYTHONPATH=src python3 -m openembed.datasets_tree.build run --datasets mmeb/OK-VQA --procs 120
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import dataclasses
import glob
import gzip
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import posixpath
import shutil
import socket
import struct
import sys
import time
import traceback
from typing import Any, Iterable, Mapping, Sequence

from openembed import adapters as A
from openembed import records as R
from openembed import streams as S
from openembed.datasets_tree import cards as C
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import hashes as H
from openembed.datasets_tree import layout as L
from openembed.registry import DatasetSpec, load_registry_module, parse_source, registry_hash
from openembed.tools import tfrecord_peek as tp

PLAN_SCHEMA = "wemm_tree_build_plan_v1"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
DEFAULT_STAGE = os.path.expanduser("~/dtree/stage")
STAGING_BUDGET_BYTES = 14 << 30     # local disk per host <= ~30 GB: Stage B peaks at ~2x one group (buckets + shard)
SAMPLE_TARGET = 1500             # verify samples ~this many records (>= 1,000 guaranteed above 1,500 rows)
PERCEPTUAL_DATASETS = frozenset({"doc/docbank_spans", "doc/docbank_pages", "doc/colpali_train",
                                 "doc/docvqa_q2page", "mmeb/ImageNet-1K", "mmeb/CIRR", "mmeb/NIGHTS"})
_HDR = struct.Struct("<IIQHQIqq")   # total_len, j, ordinal, row, offset, length, payload_hash, record_key
_HDR_LEN = _HDR.size - 4


class BuildError(RuntimeError):
    """A gate failed or the build state is inconsistent."""


# ============================================================================ keys
def _u64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def shard_of(record_key: int, seed: int, n_out: int) -> int:
    return _u64(b"shard|%d|%d" % (seed, record_key)) % n_out


def pos_key(record_key: int, seed: int) -> int:
    return _u64(b"pos|%d|%d" % (seed, record_key))


def sampled(record_key: int, seed: int, frac: float) -> bool:
    return frac >= 1.0 or _u64(b"verify|%d|%d" % (seed, record_key)) < int(frac * (1 << 64))


def keys_digest(keys: Iterable[int]) -> str:
    h = hashlib.sha256()
    for k in sorted(keys):
        h.update(struct.pack("<q", k))
    return h.hexdigest()


# ============================================================================ paths
def build_paths(dataset_id: str, category: str, *, tree_root: str = L.TREE_ROOT,
                build_root: str = L.build_dir(), build_id: str = L.BUILD_ID) -> dict:
    slug = L.slug(dataset_id)
    ds_dir = L.dataset_dir(dataset_id, category, tree_root)
    return {"slug": slug, "tree_dir": L.build_tree_dir(ds_dir, build_id), "card_dir": ds_dir, "build_id": build_id,
            "tree_root": tree_root, "build_root": build_root,
            "plan": f"{build_root}/plans/{slug}.json",
            "index": f"{build_root}/index/{slug}",
            "src_hashes": f"{build_root}/src_hashes/{slug}",
            "done": f"{build_root}/done/{slug}",
            "verify": f"{build_root}/verify/{slug}",
            "cross_drop": f"{build_root}/cross_drop/{slug}.json",
            "cross": f"{build_root}/cross/{slug}",
            "gate": f"{build_root}/gate/{slug}.json"}


# ============================================================================ registry snapshot
_REG_CACHE: dict[str, tuple[dict, dict, str]] = {}


def load_snapshot(path: str) -> tuple[dict[str, DatasetSpec], dict[str, str], str]:
    got = _REG_CACHE.get(path)
    if got is None:
        mod = load_registry_module(path)
        specs = {s.name: s for s in mod.REGISTRY}
        got = (specs, dict(mod.INSTRUCTIONS), registry_hash(tuple(mod.REGISTRY), dict(mod.INSTRUCTIONS)))
        _REG_CACHE[path] = got
    return got


def local_copy(uri: str, local_dir: str) -> str:
    """Local path of a (small) gs:// object, cached by content name."""
    if not G.is_gs(uri):
        return uri
    os.makedirs(local_dir, exist_ok=True)
    dest = os.path.join(local_dir, hashlib.sha1(uri.encode()).hexdigest()[:12] + "_" + os.path.basename(uri))
    if not os.path.exists(dest):
        data = G.read_bytes(uri)
        tmp = f"{dest}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, dest)
    return dest


# ============================================================================ plan
def _sample_row_bytes(spec: DatasetSpec, inst: Mapping[str, str], shards: Sequence[S.ShardRef],
                      max_records: int = 400) -> tuple[float, int]:
    """Mean encoded RecordV2 frame size over adapter rows sampled from spread shards."""
    total, n = 0, 0
    picks = [shards[int(i * (len(shards) - 1) / max(1, min(len(shards), 6) - 1))]
             for i in range(min(len(shards), 6))] if len(shards) > 1 else list(shards)
    per = max(50, max_records // max(1, len(picks)))
    for ref in picks:
        source = G.Source()
        handle = source.open(ref.uri)
        try:
            for i, _off, payload in S.iter_frames(handle[0], verify="length"):
                if i >= per * 20:
                    break
                ctx = A.AdapterContext().at(ref.uri, i, dict(ref.filters))
                rows = list(A.adapt(spec, payload, instructions=inst, ctx=ctx))
                for rec in rows:
                    total += len(R.encode_example(rec)) + 16
                    n += 1
                if n >= per * (picks.index(ref) + 1):
                    break
        except tp.TFRecordError:
            pass
        finally:
            source.close(handle)
        if n >= max_records:
            break
    return (total / n if n else 0.0), n


class _Lister:
    def glob(self, pattern):
        return G.list_objects(pattern)

    def read_text(self, uri):
        return G.read_text(uri)


def _blocklist_info(bl, root: str) -> dict:
    summary_text = G.read_text(f"{bl.dir}/_summary.json") or ""
    c = bl.counts()
    return {"root": root, "coverage": bl.coverage, "complete": True, "records": c["records"], "blocked": c["blocked"],
            "summary_sha256": hashlib.sha256(summary_text.encode()).hexdigest(), "scan_id": bl.summary.get("scan_id"),
            "layout": bl.layout}


def keyed_blocklist(dataset_id: str, category: str, *, previous_build_id: str, tree_root: str, blocklist_root: str,
                    keys_uri: str, log=print) -> dict:
    """The contamination blocklist of a PREVIOUS tree build (scanned on its tree shards, keyed by tree shard URI +
    ordinal) re-keyed by record_key, so a rebuild from the original sources can remove exactly those records.

    Every blocked tree record is read back and checksum-verified (``DatasetBlocklist.is_blocked`` with the payload);
    the blocklist must cover exactly the previous build's manifest. Writes ``keys_uri`` (write-once) and returns the
    plan's ``blocklist`` section (``mode: record_key``)."""
    from openembed.contamination import blocklist as BL
    ds_dir = L.dataset_dir(dataset_id, category, tree_root)
    prev_manifest = L.manifest_uri(L.build_tree_dir(ds_dir, previous_build_id))
    text = G.read_text(prev_manifest)
    if text is None:
        raise BuildError(f"{dataset_id}: previous build manifest {prev_manifest} missing")
    shards = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    bl = BL.DatasetBlocklist(dataset_id, root=blocklist_root, read_text=G.read_text)
    bl.require_complete()
    if set(bl.shards) != set(shards):
        raise BuildError(f"{dataset_id}: blocklist under {blocklist_root} covers {len(bl.shards)} shards, the "
                         f"{previous_build_id} manifest lists {len(shards)} (they must be the same shard URIs)")
    keys: dict[str, dict] = {}
    n_blocked = 0
    fields = ("eval_task", "match_type", "distance", "rule", "field", "eval_item")
    for uri in shards:
        entries = bl.blocked(uri)
        if not entries:
            continue
        found = 0
        source = G.Source()
        handle = source.open(uri)
        try:
            for o, _off, payload in S.iter_frames(handle[0], verify="full"):
                if o not in entries:
                    continue
                bl.is_blocked(uri, o, payload)                   # raises when the checksum does not match
                rec = R.decode_example(payload, strict=True)
                e = entries[o]
                prev = keys.setdefault(str(int(rec.record_key)), {**{k: e.get(k) for k in fields}, "tree": []})
                prev["tree"].append({"uri": uri, "ordinal": o})
                found += 1
            failure = source.finish(handle)
            if failure is not None:
                raise BuildError(f"{uri}: read failed: {failure}")
        finally:
            source.close(handle)
        if found != len(entries):
            raise BuildError(f"{uri}: {found} of {len(entries)} blocked ordinals found in the shard")
        n_blocked += found
    body = json.dumps({"dataset_id": dataset_id, "previous_build_id": previous_build_id, "manifest": prev_manifest,
                       "keys": keys}, sort_keys=True, separators=(",", ":"))
    if G.exists(keys_uri):
        if G.read_text(keys_uri) != body:
            raise BuildError(f"{keys_uri} exists with different content")
    else:
        G.write_text(keys_uri, body)
    log(f"[plan] {dataset_id}: {n_blocked} blocked {previous_build_id} tree records -> {len(keys)} record keys")
    return {**_blocklist_info(bl, blocklist_root), "mode": "record_key",
            "keyed_from": {"build_id": previous_build_id, "manifest": prev_manifest, "keys_uri": keys_uri,
                           "keys_sha256": hashlib.sha256(body.encode()).hexdigest(),
                           "blocked_tree_records": n_blocked, "distinct_keys": len(keys)}}


def current_build(dataset_id: str, category: str, tree_root: str = L.TREE_ROOT) -> dict | None:
    """The dataset's current build per its card: {build_id, manifest, complete, rows, status} (None: no built card)."""
    card = G.read_json(L.card_uri(L.dataset_dir(dataset_id, category, tree_root)))
    phys = (card or {}).get("physical") or {}
    if not card or card.get("mode") != "rewritten" or not phys.get("manifest"):
        return None
    return {"build_id": phys.get("build_id") or L.BUILD_ID, "manifest": phys["manifest"],
            "complete": phys.get("complete"), "rows": phys.get("rows"), "bytes": phys.get("bytes"),
            "shards": phys.get("shards"), "status": card.get("status"),
            "gate_report": (card.get("build") or {}).get("gate_report")}


def make_plan(dataset_id: str, snapshot_path: str, snapshot_uri: str, *, tree_root: str = L.TREE_ROOT,
              build_root: str = L.build_dir(), blocklist_root: str | None = None, staging_budget: int =
              STAGING_BUDGET_BYTES, lister=None, n_out: int | None = None, perceptual: bool | None = None,
              require_blocklist: bool = True, build_id: str = L.BUILD_ID, keyed_from: str | None = None,
              reason: str = "", expected_rows: int | None = None, allow_released: bool = False, log=print) -> dict:
    specs, inst, rhash = load_snapshot(snapshot_path)
    spec = specs[dataset_id]
    if L.mode_for(dataset_id) != "rewritten":
        raise BuildError(f"{dataset_id}: tree mode is {L.mode_for(dataset_id)}, not rewritten")
    lister = lister or _Lister()
    shards = S.resolve_dataset_shards(spec, lister)
    paths = build_paths(dataset_id, spec.category, tree_root=tree_root, build_root=build_root, build_id=build_id)
    previous = None
    card0 = G.read_json(L.card_uri(paths["card_dir"])) if build_id != L.BUILD_ID else None
    if card0 and card0.get("mode") == "in_place" and (card0.get("physical") or {}).get("manifest"):
        # conversion: an in-place dataset (v1 = its frozen original shards) is rewritten into <dir>/<build_id>/
        previous = {"build_id": L.BUILD_ID, "mode": "in_place", "tree_dir": paths["card_dir"],
                    "manifest": card0["physical"]["manifest"], "n_out": None, "seed": None,
                    "rows": card0["physical"].get("rows"), "complete": None, "status": card0.get("status"),
                    "gate_report": None, "plan": None, "build_root": None, "reason": reason, "compare": False}
    elif build_id != L.BUILD_ID:                 # a rebuild: same seed and shard count as the build it supersedes
        cur = current_build(dataset_id, spec.category, tree_root)
        if cur is None:
            raise BuildError(f"{dataset_id}: rebuild {build_id} needs a built current build (no built card)")
        if cur["build_id"] == build_id:
            raise BuildError(f"{dataset_id}: {build_id} is already the current build")
        prev_dir = L.build_tree_dir(paths["card_dir"], cur["build_id"])
        # the current build's state root: its gate report sits at <build_root>/gate/<slug>.json
        prev_root = (posixpath.dirname(posixpath.dirname(cur["gate_report"])) if cur.get("gate_report")
                     else L.build_dir(cur["build_id"], root=posixpath.dirname(build_root)))
        prev_paths = build_paths(dataset_id, spec.category, tree_root=tree_root, build_root=prev_root,
                                 build_id=cur["build_id"])
        prev_plan = G.read_json(prev_paths["plan"])
        if prev_plan is None:
            raise BuildError(f"{dataset_id}: plan of the current build {cur['build_id']} not found at "
                             f"{prev_paths['plan']}")
        if prev_plan["seed"] != L.BUILD_SEED:
            raise BuildError(f"{dataset_id}: current build seed {prev_plan['seed']} != {L.BUILD_SEED}")
        if n_out is None:
            n_out = int(prev_plan["n_out"])
        if n_out != int(prev_plan["n_out"]):
            raise BuildError(f"{dataset_id}: a rebuild keeps the shard count of {cur['build_id']} "
                             f"({prev_plan['n_out']}), got {n_out}")
        previous = {"build_id": cur["build_id"], "tree_dir": prev_dir, "manifest": cur["manifest"],
                    "n_out": int(prev_plan["n_out"]), "seed": prev_plan["seed"], "rows": cur["rows"],
                    "complete": cur["complete"], "status": cur["status"], "gate_report": cur["gate_report"],
                    "plan": prev_paths["plan"], "build_root": prev_root, "reason": reason,
                    "allow_released": bool(allow_released)}
        text = G.read_text(prev_paths["cross_drop"])
        if text is not None and not G.exists(paths["cross_drop"]):   # a decided cross-dataset drop carries over
            G.write_text(paths["cross_drop"], text)
    from openembed.contamination import blocklist as BL
    broot = blocklist_root or BL.ROOT
    bl_info = None
    if previous is not None and not previous["reason"]:
        previous["reason"] = ("in-place dataset rewritten into the tree" if previous.get("mode") == "in_place" else
                              f"contamination scan of the {keyed_from} tree shards: blocked records removed at build"
                              if keyed_from else "rebuild with the current contamination blocklist")
    if keyed_from is not None:
        ok = previous is not None and previous["build_id"] == keyed_from
        if not ok and allow_released and previous is not None:
            ok = keyed_from in {b.get("build_id") for b in (card0 or {}).get("superseded_builds") or []}
        if not ok:
            raise BuildError(f"{dataset_id}: --keyed-blocklist-from {keyed_from} must name the current build "
                             f"({(previous or {}).get('build_id')})"
                             + (" or a build it superseded" if allow_released else ""))
        bl_info = keyed_blocklist(dataset_id, spec.category, previous_build_id=keyed_from, tree_root=tree_root,
                                  blocklist_root=broot, keys_uri=f"{build_root}/blocklist_keys/{paths['slug']}.json",
                                  log=log)
    else:
        try:
            bl = BL.DatasetBlocklist(dataset_id, root=broot, read_text=G.read_text)
            bl.require_complete()
            missing = [s.uri for s in shards if s.uri not in bl.shards]
            if missing:
                raise BuildError(f"{dataset_id}: {len(missing)} source shards not in the blocklist summary: "
                                 f"{missing[:3]}")
            bl_info = _blocklist_info(bl, broot)
        except Exception as e:  # noqa: BLE001
            if require_blocklist:
                raise BuildError(f"{dataset_id}: no complete contamination blocklist under {broot}: {e}") from None
            if dataset_id not in L.SCAN_AFTER_BUILD and not dataset_id.startswith("sim/"):
                raise BuildError(f"{dataset_id}: building without a blocklist is only allowed for "
                                 f"{L.SCAN_AFTER_BUILD} (scanned after the build)") from None
    row_bytes, nsampled = _sample_row_bytes(spec, inst, shards)
    est_rows = int(expected_rows or spec.rows)
    src_bytes = sum(max(s.size, 0) for s in shards)
    est_bytes = int(est_rows * row_bytes) if row_bytes else src_bytes
    if n_out is None:
        n_out = max(L.MIN_SHARDS, int(round(est_bytes / (L.TARGET_SHARD_MIB << 20))))
    n_groups = max(1, math.ceil(est_bytes * 1.1 / staging_budget))
    groups = [list(range(n_out))[g::n_groups] for g in range(n_groups)]
    return {
        "schema": PLAN_SCHEMA, "dataset_id": dataset_id, "category": spec.category, "build_id": build_id,
        "seed": L.BUILD_SEED, "registry_snapshot": snapshot_uri, "registry_hash": rhash,
        "blocklist": bl_info, "sources": [{"uri": s.uri, "filters": [list(f) for f in s.filters], "size": s.size}
                                          for s in shards],
        "source_bytes": src_bytes, "est_rows": est_rows, "est_bytes": est_bytes, "row_bytes_sample": row_bytes,
        "rows_sampled": nsampled, "n_out": n_out, "groups": groups, "paths": paths, "previous_build": previous,
        "perceptual": bool(dataset_id in PERCEPTUAL_DATASETS if perceptual is None else perceptual),
        "code_hash": C.code_hash(REPO_ROOT), "created_at": C.now_iso(),
    }


# ============================================================================ worker context
_CTX: dict[str, Any] = {}


def _ctx(plan: Mapping, local_dir: str) -> dict:
    key = plan["paths"]["plan"]
    got = _CTX.get(key)
    if got is None:
        snap = local_copy(plan["registry_snapshot"], local_dir)
        specs, inst, rhash = load_snapshot(snap)
        if rhash != plan["registry_hash"]:
            raise BuildError(f"registry snapshot hash {rhash[:16]} != plan {plan['registry_hash'][:16]}")
        spec = specs[plan["dataset_id"]]
        bl, keyed = None, None
        blk = plan.get("blocklist")
        if blk and blk.get("mode") == "record_key":
            kf = blk["keyed_from"]
            text = G.read_text(kf["keys_uri"])
            if text is None or hashlib.sha256(text.encode()).hexdigest() != kf["keys_sha256"]:
                raise BuildError(f"{kf['keys_uri']}: missing or changed since the plan")
            keyed = {int(k): v for k, v in json.loads(text)["keys"].items()}
        elif blk:
            from openembed.contamination import blocklist as BL
            bl = BL.DatasetBlocklist(plan["dataset_id"], root=blk["root"], read_text=G.read_text)
            bl.require_complete()
        cross = None
        cd_uri = plan["paths"].get("cross_drop")
        text = G.read_text(cd_uri) if cd_uri else None
        if text is not None:
            cross = cross_decisions(text, plan["dataset_id"], cd_uri)
        got = {"spec": spec, "inst": inst, "bl": bl, "keyed": keyed, "cross": cross}
        _CTX.clear()
        _CTX[key] = got
    return got


def _filters(src: Mapping) -> dict:
    return {k: v for k, v in src["filters"]}


_KEY_FIELDS = ("pair_keys", "query_pairs")


def cross_decisions(text: str, dataset_id: str, uri: str = "") -> dict:
    """A cross-dataset drop decision file -> matcher. Two formats:

    * one decision: ``{dataset_id, keep_dataset, rule, decided_by, pair_keys}`` (the DocBank file);
    * several: ``{dataset_id, decisions: [{item, keep_dataset, rule, decided_by, pair_keys?, query_pairs?, ...}]}``.

    ``pair_keys`` match a row's same-direction pair key (identical record content); ``query_pairs`` match
    ``(query image id, query text key)`` = the same question on an image the decision names (e.g. a pixel-verified
    near duplicate)."""
    meta = json.loads(text)
    if meta.get("dataset_id") != dataset_id:
        raise BuildError(f"{uri} is for {meta.get('dataset_id')}, not {dataset_id}")
    decisions = meta["decisions"] if "decisions" in meta else [meta]
    pair, query = {}, {}
    for i, d in enumerate(decisions):
        for k in d.get("pair_keys") or ():
            pair.setdefault(int(k), i)
        for a, b in d.get("query_pairs") or ():
            query.setdefault((int(a), int(b)), i)
    dmeta = [{k: v for k, v in d.items() if k not in _KEY_FIELDS and k != "dataset_id"} for d in decisions]
    summary = (dmeta[0] if "decisions" not in meta else
               {"decisions": dmeta, **{k: v for k, v in meta.items() if k not in ("decisions", "dataset_id")}})
    return {"pair": pair, "query": query, "decisions": dmeta, "meta": summary,
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


# ============================================================================ Stage A
def _open(uri: str):
    source = G.Source()
    return source, source.open(uri)


def stage_a(plan: Mapping, j: int, out_set: frozenset | None, stage_dir: str, *, write_index: bool,
            local_dir: str) -> dict:
    """One source shard: adapt, gate, log, route kept rows to local bucket files (``out_set``)."""
    c = _ctx(plan, local_dir)
    spec, inst, bl, keyed = c["spec"], c["inst"], c["bl"], c.get("keyed")
    src = plan["sources"][j]
    uri, filters = src["uri"], _filters(src)
    seed, n_out = plan["seed"], plan["n_out"]
    handles: dict[int, Any] = {}
    rows, hash_lines, contam, invalid, cross_rows = [], [], [], [], []
    cross = c.get("cross")
    counts = collections.Counter()
    sha_cache: dict = {}
    truncated = None
    source, handle = _open(uri)
    consumed = 0
    try:
        try:
            for ordinal, offset, payload in S.iter_frames(handle[0], verify="full"):
                consumed = offset + 16 + len(payload)
                counts["physical_records"] += 1
                ctx = A.AdapterContext().at(uri, ordinal, filters)
                try:
                    recs = list(A.adapt(spec, payload, instructions=inst, ctx=ctx))
                except Exception as e:  # noqa: BLE001 - logged, never silent
                    invalid.append({"uri": uri, "ordinal": ordinal, "reason": f"adapter_exception:{type(e).__name__}",
                                    "detail": str(e)[:200]})
                    counts["adapter_exception"] += 1
                    continue
                if ctx.stats.get("skip:src_filter"):
                    counts["src_filtered_out"] += 1
                    continue
                counts["raw_records"] += 1
                entry = None
                if bl is not None and bl.is_blocked(uri, ordinal, payload):
                    entry = bl.blocked(uri)[ordinal]
                reasons = {k: v for k, v in sorted(ctx.stats.items())
                           if k.startswith(("drop:", "invalid:")) and v}
                if not recs:
                    if entry is not None:
                        contam.append({"uri": uri, "ordinal": ordinal, "row": None, "record_key": None,
                                       **{k: entry.get(k) for k in ("eval_task", "match_type", "distance", "rule",
                                                                    "field", "eval_item")}})
                        counts["blocked_raw_without_rows"] += 1
                    if reasons:
                        invalid.append({"uri": uri, "ordinal": ordinal, "reason": ",".join(reasons),
                                        "counts": reasons})
                        counts["invalid_raw"] += 1
                    else:
                        counts["raw_without_rows"] += 1
                    continue
                if reasons:
                    counts["raw_with_partial_rejects"] += 1
                    invalid.append({"uri": uri, "ordinal": ordinal, "reason": ",".join(reasons), "counts": reasons,
                                    "rows_kept": len(recs)})
                phash = R.content_key(payload)
                for r, rec in enumerate(recs):
                    rk = int(rec.record_key)
                    rows.append([ordinal, r, offset, len(payload), phash, rk])
                    counts["adapter_rows"] += 1
                    if write_index:
                        hash_lines.append(H.row_line(rec, ordinal, r, with_perceptual=plan["perceptual"],
                                                     sha_cache=sha_cache))
                    if entry is not None:
                        contam.append({"uri": uri, "ordinal": ordinal, "row": r, "record_key": rk,
                                       **{k: entry.get(k) for k in ("eval_task", "match_type", "distance", "rule",
                                                                    "field", "eval_item")}})
                        counts["rows_contamination"] += 1
                        continue
                    kentry = keyed.get(rk) if keyed is not None else None
                    if kentry is not None:         # blocked in a previous build's tree shards (same record_key)
                        contam.append({"uri": uri, "ordinal": ordinal, "row": r, "record_key": rk,
                                       "scope": "record_key", "blocked_tree_records": kentry.get("tree"),
                                       **{k: kentry.get(k) for k in ("eval_task", "match_type", "distance", "rule",
                                                                     "field", "eval_item")}})
                        counts["rows_contamination"] += 1
                        counts["rows_contamination_record_key"] += 1
                        continue
                    if cross is not None:
                        ln = H.row_line(rec, ordinal, r, sha_cache=sha_cache)
                        di, how = cross["pair"].get(ln["pk"]), "pair_key"
                        if di is None and cross["query"]:
                            di, how = cross["query"].get(H.query_pair(ln)), "query_pair"
                        if di is not None:
                            d = cross["decisions"][di]
                            x = {"uri": uri, "ordinal": ordinal, "row": r, "record_key": rk, "pair_key": ln["pk"],
                                 "match": how, "keep_dataset": d.get("keep_dataset"), "rule": d.get("rule")}
                            if d.get("item") is not None:
                                x["item"] = d["item"]
                            if how == "query_pair":
                                x["query_pair"] = list(H.query_pair(ln))
                            cross_rows.append(x)
                            counts["rows_cross_dataset"] += 1
                            continue
                    if out_set is None:
                        continue
                    k = shard_of(rk, seed, n_out)
                    if k not in out_set:
                        continue
                    fh = handles.get(k)
                    if fh is None:
                        d = os.path.join(stage_dir, f"b{k:05d}")
                        os.makedirs(d, exist_ok=True)
                        fh = handles[k] = open(os.path.join(d, f"s{j:05d}.frames"), "wb")
                    body = R.encode_example(rec)
                    fh.write(_HDR.pack(_HDR_LEN + len(body), j, ordinal, r, offset, len(payload), phash, rk))
                    fh.write(body)
                    counts["rows_staged"] += 1
                sha_cache.clear()
        except tp.TFRecordError as e:
            failure = source.finish(handle)
            if failure is not None:
                raise BuildError(f"{uri}: transfer failed at ordinal {counts['physical_records']}: {failure}")
            truncated = {"at_ordinal": counts["physical_records"], "error": str(e)[:200], "bytes_consumed": consumed}
            invalid.append({"uri": uri, "ordinal": counts["physical_records"], "reason": "truncated_shard_tail",
                            "detail": str(e)[:200]})
        else:
            failure = source.finish(handle)
            if failure is not None:
                raise BuildError(f"{uri}: transfer failed: {failure}")
            if src.get("size", -1) > 0 and consumed != src["size"]:
                raise BuildError(f"{uri}: consumed {consumed} of {src['size']} bytes (short read)")
    finally:
        source.close(handle)
        for fh in handles.values():
            fh.close()
    info = {"schema": "wemm_tree_source_index_v1", "dataset_id": plan["dataset_id"], "j": j, "uri": uri,
            "filters": src["filters"], "object_size": src.get("size"), "counts": dict(counts),
            "truncated": truncated, "rows": rows, "contamination": contam, "invalid": invalid}
    p = plan["paths"]
    if cross is not None:
        x_uri = f"{p['cross']}/s{j:05d}.json.gz"
        blob = gzip.compress(json.dumps({"cross_drop_sha256": cross["sha256"], "rows": cross_rows},
                                        separators=(",", ":"), sort_keys=True).encode(), mtime=0)
        if not G.exists(x_uri):
            G.write_bytes(x_uri, blob)
        elif G.read_bytes(x_uri) != blob:
            raise BuildError(f"{x_uri} exists with different content (cross-drop decision changed mid-build?)")
    if write_index:                 # hashes first: an index file implies its hash file exists (resume key)
        h_uri = f"{p['src_hashes']}/s{j:05d}.jsonl.gz"
        if not G.exists(h_uri):
            G.write_bytes(h_uri, H.encode_lines([{"uri": uri, **ln} for ln in hash_lines]))
        idx_uri = f"{p['index']}/s{j:05d}.json.gz"
        if not G.exists(idx_uri):
            G.write_bytes(idx_uri, gzip.compress(json.dumps(info, separators=(",", ":")).encode(), mtime=0))
    return {"j": j, "counts": dict(counts), "truncated": truncated}


# ============================================================================ Stage B
def _read_frames(path: str) -> Iterable[tuple[tuple, bytes]]:
    with open(path, "rb") as fh:
        data = fh.read()
    pos = 0
    while pos < len(data):
        total, j, o, r, off, ln, ph, rk = _HDR.unpack_from(data, pos)
        body = data[pos + _HDR.size: pos + 4 + total]
        if len(body) != total - _HDR_LEN:
            raise BuildError(f"{path}: truncated staging frame at {pos}")
        yield (j, o, r, off, ln, ph, rk), body
        pos += 4 + total


def merge_negatives(kept: R.RecordV2, others: Sequence[R.RecordV2]) -> list[tuple[int, int]]:
    """Append the negatives of duplicate occurrences to ``kept`` (in order); returns (texts, images) added per
    occurrence. Scored negatives are never merged (scores would misalign)."""
    if kept.neg_scores or any(o.neg_scores for o in others):
        return [(0, 0)] * len(others)
    pos = R.normalize_text(kept.target_text) if kept.target_text.strip() else None
    seen_t = {R.normalize_text(t) for t in kept.neg_texts}
    seen_i = {R.content_key(b) for b in kept.neg_images}
    added = []
    for o in others:
        nt = ni = 0
        for t in o.neg_texts:
            n = R.normalize_text(t)
            if n and n != pos and n not in seen_t:
                seen_t.add(n)
                kept.neg_texts.append(t)
                nt += 1
        for b in o.neg_images:
            key = R.content_key(b)
            if b and not (kept.target_image and b == kept.target_image) and key not in seen_i:
                seen_i.add(key)
                kept.neg_images.append(b)
                ni += 1
        added.append((nt, ni))
    return added


def _prov(plan: Mapping, occ: tuple) -> dict:
    j, o, r, off, ln, ph, rk = occ
    return {"uri": plan["sources"][j]["uri"], "j": j, "ordinal": o, "row": r, "offset": off, "length": ln,
            "payload_hash": ph}


def stage_b(plan: Mapping, k: int, stage_dir: str, *, local_dir: str) -> dict:
    c = _ctx(plan, local_dir)
    p = plan["paths"]
    name = L.shard_name(k, plan["n_out"])
    dest = f"{L.shards_dir(p['tree_dir'])}/{name}"
    marker_uri = f"{p['done']}/b{k:05d}.json"
    by_rk: dict[int, list] = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(stage_dir, f"b{k:05d}", "*.frames"))):
        for hdr, body in _read_frames(f):
            by_rk[hdr[6]].append((hdr, body))
    kept, dup_lines = [], []
    seed = plan["seed"]
    merged_rows = 0
    for rk, occ in by_rk.items():
        occ.sort(key=lambda e: (e[0][0], e[0][1], e[0][2]))
        rec = R.decode_example(occ[0][1], strict=True)
        merged = False
        if len(occ) > 1:
            others = [R.decode_example(b, strict=True) for _, b in occ[1:]]
            added = merge_negatives(rec, others)
            merged = any(a != (0, 0) for a in added)
            merged_rows += int(merged)
            for (hdr, _), (nt, ni) in zip(occ[1:], added):
                dup_lines.append({"scope": "within_dataset", "record_key": rk, "kept": _prov(plan, occ[0][0]),
                                  "dropped": _prov(plan, hdr), "merged_neg_texts": nt, "merged_neg_images": ni})
        kept.append((pos_key(rk, seed), rk, rec, occ[0][1], merged))
    kept.sort(key=lambda x: x[0])
    os.makedirs(os.path.join(stage_dir, "out"), exist_ok=True)
    local = os.path.join(stage_dir, "out", name)
    if os.path.exists(local):
        os.remove(local)
    with R.TFRecordShardWriter(local, validate=True, check_keys=True) as w:
        for _, rk, rec, body, merged in kept:
            if not merged and R.encode_example(rec) != body:
                raise BuildError(f"{plan['dataset_id']}: re-encoding record {rk} is not byte-identical")
            w.write(rec)
        n_bytes = w.bytes_written
    meta = G.describe(local)
    if G.exists(dest):
        got = G.describe(dest)
        if got["crc32c"] != meta["crc32c"] or got["size"] != meta["size"]:
            raise BuildError(f"{dest} exists with different content (crc {got['crc32c']} != {meta['crc32c']})")
        os.remove(local)
    else:
        G.put_file(local, dest, move=True)
    cross = c.get("cross")
    marker = {"k": k, "uri": dest, "rows": len(kept), "bytes": meta["size"], "crc32c": meta["crc32c"],
              "cross_drop_sha256": cross["sha256"] if cross else None,
              "keys_sha256": keys_digest(x[1] for x in kept), "duplicates": dup_lines, "merged_rows": merged_rows,
              "host": socket.gethostname(), "finished": C.now_iso()}
    G.write_json(marker_uri, marker)
    shutil.rmtree(os.path.join(stage_dir, f"b{k:05d}"), ignore_errors=True)
    return {"k": k, "rows": len(kept), "bytes": n_bytes, "duplicates": len(dup_lines)}


# ============================================================================ driver helpers
def _pool(procs: int):
    return cf.ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("fork"))


def _retry_map(fn, jobs: Sequence[tuple], procs: int, what: str, *, attempts: int = 3, log=print) -> list:
    """Run ``fn(*job)`` in a process pool; failed jobs are retried (fresh pool) up to ``attempts`` times."""
    results, todo = {}, list(range(len(jobs)))
    for attempt in range(1, attempts + 1):
        if not todo:
            break
        failed = []
        with _pool(min(procs, len(todo))) as ex:
            futs = {ex.submit(fn, *jobs[i]): i for i in todo}
            for n, fut in enumerate(cf.as_completed(futs), 1):
                i = futs[fut]
                try:
                    results[i] = fut.result()
                except Exception as e:  # noqa: BLE001
                    failed.append(i)
                    log(f"[{what}] job {i} attempt {attempt} failed: {type(e).__name__}: {str(e)[:300]}")
                    if attempt == attempts:
                        log(traceback.format_exc()[-2000:])
                if n % max(1, len(todo) // 10) == 0:
                    log(f"[{what}] {n}/{len(todo)} done (attempt {attempt})")
        todo = failed
    if todo:
        raise BuildError(f"[{what}] {len(todo)} jobs failed after {attempts} attempts: {todo[:10]}")
    return [results[i] for i in range(len(jobs))]


def _list_names(prefix: str) -> set[str]:
    return {u.rsplit("/", 1)[-1] for u, _ in G.list_objects(prefix + "/*")} if G.is_gs(prefix) else \
        {os.path.basename(x) for x in glob.glob(prefix + "/*")}


def _read_json_gz(uri: str):
    return json.loads(gzip.decompress(G.read_bytes(uri)))


def load_or_make_plan(dataset_id: str, args, log=print) -> dict:
    snap_uri = args.registry_snapshot
    specs, _, _ = load_snapshot(local_copy(snap_uri, args.local_dir))
    spec = specs[dataset_id]
    build_id = getattr(args, "build_id", None) or L.BUILD_ID
    build_root = getattr(args, "build_root", None) or L.build_dir(build_id)
    paths = build_paths(dataset_id, spec.category, tree_root=args.tree_root, build_root=build_root, build_id=build_id)
    got = G.read_json(paths["plan"])
    if got is not None:
        got.setdefault("build_id", L.BUILD_ID)
        if got["build_id"] != build_id:
            raise BuildError(f"{paths['plan']} is a {got['build_id']} plan, not {build_id}")
        for k, v in paths.items():          # plans written before a path key existed get it in memory
            got["paths"].setdefault(k, v)
        return got
    plan = make_plan(dataset_id, local_copy(snap_uri, args.local_dir), snap_uri, tree_root=args.tree_root,
                     build_root=build_root, blocklist_root=args.blocklist_root,
                     require_blocklist=not args.no_blocklist, build_id=build_id,
                     keyed_from=getattr(args, "keyed_blocklist_from", None), reason=getattr(args, "reason", ""),
                     expected_rows=getattr(args, "expected_rows", None),
                     allow_released=bool(getattr(args, "allow_released", False)), log=log)
    G.write_json(paths["plan"], plan)
    log(f"[plan] {dataset_id} {build_id}: {len(plan['sources'])} sources, est {plan['est_rows']} rows / "
        f"{plan['est_bytes'] / 1e9:.2f} GB -> {plan['n_out']} shards in {len(plan['groups'])} group(s)"
        + (f"; supersedes {plan['previous_build']['build_id']}" if plan.get("previous_build") else ""))
    return plan


# ============================================================================ run (Stage A + B)
def effective_groups(plan: Mapping, staging_budget: int = STAGING_BUDGET_BYTES) -> list[list[int]]:
    """The plan's output-shard groups, split further so one group's staging fits ``staging_budget`` bytes. Output
    shards are assigned by hash, so any partition of the shard indices builds identical shards."""
    per_shard = max(1, plan["est_bytes"]) / plan["n_out"]
    out = []
    for group in plan["groups"]:
        k = max(1, math.ceil(len(group) * per_shard * 1.15 / staging_budget))
        out.extend(group[i::k] for i in range(k))
    return [g for g in out if g]


def run_build(plan: dict, *, procs: int, stage_root: str, local_dir: str, log=print,
              staging_budget: int = STAGING_BUDGET_BYTES) -> None:
    ds = plan["dataset_id"]
    p = plan["paths"]
    bid = plan.get("build_id", L.BUILD_ID)
    stage_dir = os.path.join(stage_root, p["slug"] if bid == L.BUILD_ID else f"{p['slug']}_{bid}")
    n_src = len(plan["sources"])
    done = {int(n[1:6]) for n in _list_names(p["done"]) if n.startswith("b") and n.endswith(".json")}
    indexed = {int(n[1:6]) for n in _list_names(p["index"]) if n.startswith("s") and n.endswith(".json.gz")}
    groups = effective_groups(plan, staging_budget)
    if len(groups) != len(plan["groups"]):
        log(f"[run] {ds}: {len(plan['groups'])} plan group(s) split into {len(groups)} for a "
            f"{staging_budget / (1 << 30):.0f} GiB staging budget")
    for g, group in enumerate(groups):
        todo = sorted(set(group) - done)
        need_index = [j for j in range(n_src) if j not in indexed]
        if not todo and not need_index:
            log(f"[run] {ds}: group {g + 1}/{len(groups)} already built")
            continue
        shutil.rmtree(stage_dir, ignore_errors=True)
        os.makedirs(stage_dir, exist_ok=True)
        t0 = time.time()
        out_set = frozenset(todo) if todo else None
        jobs = [(plan, j, out_set, stage_dir, j not in indexed, local_dir) for j in range(n_src)]
        res = _retry_map(_stage_a_job, jobs, procs, f"A {ds} g{g}", log=log)
        staged = sum(r["counts"].get("rows_staged", 0) for r in res)
        log(f"[run] {ds}: group {g + 1}/{len(groups)} stage A {time.time() - t0:.0f}s, "
            f"{staged} rows staged for {len(todo)} shards")
        indexed.update(range(n_src))
        if todo:
            t1 = time.time()
            _retry_map(_stage_b_job, [(plan, k, stage_dir, local_dir) for k in todo], min(procs, 48),
                       f"B {ds} g{g}", log=log)
            done.update(todo)
            log(f"[run] {ds}: group {g + 1} stage B {time.time() - t1:.0f}s ({len(todo)} shards)")
        shutil.rmtree(stage_dir, ignore_errors=True)


def run_index(plan: dict, *, procs: int, stage_root: str, local_dir: str, log=print) -> dict:
    """Stage A without staging (index + source-aligned hash lines only): the dedup audit reads these before any
    tree shard is written."""
    ds = plan["dataset_id"]
    p = plan["paths"]
    indexed = {int(n[1:6]) for n in _list_names(p["index"]) if n.startswith("s") and n.endswith(".json.gz")}
    hashed = {int(n[1:6]) for n in _list_names(p["src_hashes"]) if n.startswith("s") and n.endswith(".jsonl.gz")}
    indexed &= hashed
    todo = [j for j in range(len(plan["sources"])) if j not in indexed]
    if not todo:
        log(f"[index] {ds}: all {len(plan['sources'])} sources indexed")
        return {"indexed": len(plan["sources"]), "new": 0}
    t0 = time.time()
    stage_dir = os.path.join(stage_root, p["slug"] + "_index")
    res = _retry_map(_stage_a_job, [(plan, j, None, stage_dir, True, local_dir) for j in todo], procs,
                     f"index {ds}", log=log)
    c = collections.Counter()
    for r in res:
        c.update(r["counts"])
    log(f"[index] {ds}: {len(todo)} sources in {time.time() - t0:.0f}s: {dict(c)}")
    return {"indexed": len(plan["sources"]), "new": len(todo), "counts": dict(c)}


def _stage_a_job(plan, j, out_set, stage_dir, write_index, local_dir):
    return stage_a(plan, j, out_set, stage_dir, write_index=write_index, local_dir=local_dir)


def _stage_b_job(plan, k, stage_dir, local_dir):
    return stage_b(plan, k, stage_dir, local_dir=local_dir)


# ============================================================================ finalize + verify + gate
def load_state(plan: Mapping, procs: int = 32) -> dict:
    """Indexes + done markers of a built dataset (all must exist)."""
    p = plan["paths"]
    n_src, n_out = len(plan["sources"]), plan["n_out"]
    with cf.ThreadPoolExecutor(max_workers=procs) as ex:
        idx = list(ex.map(_read_json_gz, [f"{p['index']}/s{j:05d}.json.gz" for j in range(n_src)]))
        markers = list(ex.map(G.read_json, [f"{p['done']}/b{k:05d}.json" for k in range(n_out)]))
    missing = [k for k, m in enumerate(markers) if m is None]
    if missing:
        raise BuildError(f"{plan['dataset_id']}: {len(missing)} output shards not built: {missing[:10]}")
    cross_text = G.read_text(p["cross_drop"]) if p.get("cross_drop") else None
    cross = None
    if cross_text is not None:
        sha = hashlib.sha256(cross_text.encode()).hexdigest()
        with cf.ThreadPoolExecutor(max_workers=procs) as ex:
            files = list(ex.map(_read_json_gz, [f"{p['cross']}/s{j:05d}.json.gz" for j in range(n_src)]))
        bad = [m["k"] for m in markers if m.get("cross_drop_sha256") != sha] + \
              [j for j, f in enumerate(files) if f["cross_drop_sha256"] != sha]
        if bad:
            raise BuildError(f"{plan['dataset_id']}: shards built under another cross-drop decision: {bad[:10]}")
        cross = {"meta": cross_decisions(cross_text, plan["dataset_id"], p["cross_drop"])["meta"], "sha256": sha,
                 "rows": [r for f in files for r in f["rows"]]}
    elif any(m.get("cross_drop_sha256") for m in markers):
        raise BuildError(f"{plan['dataset_id']}: markers carry a cross-drop decision that no longer exists")
    return {"index": idx, "markers": markers, "cross": cross}


def expected_keys(plan: Mapping, state: Mapping) -> tuple[dict[int, list], dict]:
    """Per output shard: the record_keys the gate expects = index multiset minus logged removals."""
    adapter = collections.Counter()
    occ_by_rk: dict[int, list] = collections.defaultdict(list)
    contam_raw, contam_rows = set(), set()
    for info in state["index"]:
        for c in info["contamination"]:
            if c.get("scope") == "record_key":           # one row blocked by key (a previous build's scan)
                contam_rows.add((info["j"], c["ordinal"], c["row"]))
            else:                                        # the raw record is blocked: all of its rows
                contam_raw.add((info["j"], c["ordinal"]))
    for info in state["index"]:
        j = info["j"]
        for o, r, off, ln, ph, rk in info["rows"]:
            adapter[rk] += 1
            if (j, o) not in contam_raw and (j, o, r) not in contam_rows:
                occ_by_rk[rk].append((j, o, r, off, ln, ph))
    removed = collections.Counter()
    n_contam = 0
    for info in state["index"]:
        for c in info["contamination"]:
            if c["record_key"] is not None:
                removed[c["record_key"]] += 1
                n_contam += 1
    n_dup = 0
    for m in state["markers"]:
        for d in m["duplicates"]:
            removed[d["record_key"]] += 1
            n_dup += 1
    n_cross = 0
    for x in (state.get("cross") or {}).get("rows", []):
        removed[x["record_key"]] += 1
        n_cross += 1
    cross_raw = {(x["uri"], x["ordinal"], x["row"]) for x in (state.get("cross") or {}).get("rows", [])}
    if cross_raw:
        uri_of = {info["j"]: info["uri"] for info in state["index"]}
        for rk in list(occ_by_rk):
            occ_by_rk[rk] = [o for o in occ_by_rk[rk] if (uri_of[o[0]], o[1], o[2]) not in cross_raw]
    remaining = adapter - removed
    over = [rk for rk, n in remaining.items() if n != 1]
    if over:
        raise BuildError(f"{plan['dataset_id']}: {len(over)} keys remain with count != 1 after removals: {over[:5]}")
    per_shard: dict[int, list] = collections.defaultdict(list)
    for rk in remaining:
        per_shard[shard_of(rk, plan["seed"], plan["n_out"])].append(rk)
    stats = {"adapter_rows": sum(adapter.values()), "removed_contamination": n_contam, "removed_duplicates": n_dup,
             "removed_cross_dataset": n_cross, "expected_rows": len(remaining)}
    return per_shard, {"stats": stats, "occ": occ_by_rk}


def reference_record(plan: Mapping, spec: DatasetSpec, inst: Mapping[str, str], occurrences: Sequence[tuple]
                     ) -> R.RecordV2:
    """Rebuild one tree record independently from the ORIGINAL shard(s)."""
    recs = []
    for j, o, r, off, ln, ph in occurrences:
        src = plan["sources"][j]
        payload = G.read_range(src["uri"], off + 12, ln)
        if R.content_key(payload) != ph:
            raise BuildError(f"{src['uri']}#{o}: ranged read checksum mismatch")
        rows = list(A.adapt(spec, payload, instructions=inst, ctx=A.AdapterContext().at(src["uri"], o, _filters(src))))
        recs.append(rows[r])
    ref = recs[0]
    if len(recs) > 1:
        merge_negatives(ref, recs[1:])
    return ref


def _field_diff(a: R.RecordV2, b: R.RecordV2) -> list[str]:
    da, db = R.decode_example(R.encode_example(a)).to_dict(), b.to_dict()
    return [k for k in da if da[k] != db[k]]


def verify_shard(plan: Mapping, k: int, expected: Sequence[int], samples: Mapping[int, Sequence[tuple]], *,
                 local_dir: str, write_hashes: bool = True) -> dict:
    c = _ctx(plan, local_dir)
    spec, inst = c["spec"], c["inst"]
    p = plan["paths"]
    tree_perceptual = "i" in spec.modality_sig
    uri = f"{L.shards_dir(p['tree_dir'])}/{L.shard_name(k, plan['n_out'])}"
    size = G.describe(uri)["size"]
    source, handle = _open(uri)
    keys, lines, problems, mismatches = [], [], [], []
    neg_t, neg_i = [], []
    checked = 0
    consumed = 0
    sha_cache: dict = {}
    try:
        for o, off, payload in S.iter_frames(handle[0], verify="full"):
            consumed = off + 16 + len(payload)
            rec = R.decode_example(payload, strict=True)
            probs = R.record_problems(rec, check_keys=True)
            if rec.dataset_id != spec.name:
                probs.append(f"dataset_id {rec.dataset_id!r}")
            if (rec.wemm_type, rec.task_subtype, rec.modality_sig) != (spec.wemm_type, spec.task_subtype,
                                                                       spec.modality_sig):
                probs.append("identity fields differ from the spec")
            if rec.instruction:
                probs.append("instruction not empty")
            if rec.group_key == 0:
                probs.append("group_key == 0")
            if probs and len(problems) < 20:
                problems.append({"ordinal": o, "record_key": rec.record_key, "problems": probs})
            keys.append(rec.record_key)
            neg_t.append(len(rec.neg_texts))
            neg_i.append(len(rec.neg_images))
            if write_hashes:                # tree hashes: perceptual for every image dataset (dedup audit)
                lines.append(H.row_line(rec, o, 0, with_perceptual=tree_perceptual, sha_cache=sha_cache))
                sha_cache.clear()
            occ = samples.get(rec.record_key)
            if occ is not None:
                ref = reference_record(plan, spec, inst, occ)
                diff = _field_diff(ref, rec)
                checked += 1
                if diff and len(mismatches) < 20:
                    mismatches.append({"record_key": rec.record_key, "fields": diff})
                elif diff:
                    mismatches.append({"record_key": rec.record_key})
        failure = source.finish(handle)
        if failure is not None:
            raise BuildError(f"{uri}: read failed: {failure}")
    finally:
        source.close(handle)
    if consumed != size:
        problems.append({"shard": uri, "problems": [f"consumed {consumed} of {size} bytes"]})
    ok_keys = sorted(keys) == sorted(expected)
    missing_samples = len(set(samples) - set(keys))
    res = {"k": k, "uri": uri, "rows": len(keys), "expected_rows": len(expected), "keys_equal": ok_keys,
           "unique_keys": len(set(keys)) == len(keys), "problems": problems, "sampled_checked": checked,
           "sampled_missing": missing_samples, "field_mismatches": len(mismatches), "mismatch_examples":
           mismatches[:20], "neg_texts_sum": sum(neg_t), "neg_texts_max": max(neg_t, default=0),
           "neg_images_sum": sum(neg_i), "neg_images_max": max(neg_i, default=0),
           "rows_with_neg_texts": sum(1 for x in neg_t if x), "rows_with_neg_images": sum(1 for x in neg_i if x)}
    if write_hashes:
        h_uri = L.hashes_uri(spec.name, uri, root=p["tree_root"], build_id=plan.get("build_id", L.BUILD_ID))
        data = H.encode_lines(lines)
        if G.exists(h_uri):
            if G.describe(h_uri)["crc32c"] != G.crc32c_b64_bytes(data):
                res["problems"].append({"hashes": f"{h_uri} exists with different content"})
        else:
            G.write_bytes(h_uri, data)
        res["hashes_uri"] = h_uri
    G.write_json(f"{p['verify']}/b{k:05d}.json", res, overwrite=True)
    return res


def _verify_job(plan, k, expected, samples, local_dir):
    return verify_shard(plan, k, expected, samples, local_dir=local_dir)


def _shard_records(uri: str) -> list[tuple[int, bytes]]:
    """(record_key, payload bytes) of every record of a tree shard, in file order (full CRC)."""
    source, handle = _open(uri)
    out = []
    try:
        for _o, _off, payload in S.iter_frames(handle[0], verify="full"):
            out.append((int(R.decode_example(payload, strict=True).record_key), bytes(payload)))
        failure = source.finish(handle)
        if failure is not None:
            raise BuildError(f"{uri}: read failed: {failure}")
    finally:
        source.close(handle)
    return out


def compare_with_previous(plan: Mapping, k: int, removed_keys: frozenset,
                          released_keys: frozenset = frozenset()) -> dict:
    """Shard ``k`` of a rebuild against shard ``k`` of the build it supersedes (same seed and shard count): every kept
    record byte-identical and in the same order, every dropped record removed on purpose (its key is a contamination
    removal of the rebuild), nothing added except ``released_keys`` (``--allow-released``: contamination removals of
    the superseded build that the rebuild's lighter list releases). A kept key may differ only when one of its
    duplicate occurrences was removed or released (its merged negatives then change)."""
    prev = plan["previous_build"]
    name = L.shard_name(k, plan["n_out"])
    old = _shard_records(f"{L.shards_dir(prev['tree_dir'])}/{name}")
    new = _shard_records(f"{L.shards_dir(plan['paths']['tree_dir'])}/{name}")
    new_by = dict(new)
    res = {"k": k, "old_rows": len(old), "new_rows": len(new), "identical": 0, "changed": 0, "changed_unexpected": 0,
           "dropped_removed": 0, "dropped_unexpected": 0, "examples_unexpected": []}
    for rk, body in old:
        got = new_by.get(rk)
        if got is None:
            if rk in removed_keys:
                res["dropped_removed"] += 1
            else:
                res["dropped_unexpected"] += 1
                if len(res["examples_unexpected"]) < 5:
                    res["examples_unexpected"].append({"record_key": rk, "what": "dropped"})
        elif got == body:
            res["identical"] += 1
        else:
            res["changed"] += 1
            if rk not in removed_keys and rk not in released_keys:
                res["changed_unexpected"] += 1
                if len(res["examples_unexpected"]) < 5:
                    res["examples_unexpected"].append({"record_key": rk, "what": "bytes differ"})
    old_keys = {rk for rk, _ in old}
    added = [rk for rk, _ in new if rk not in old_keys]
    res["added"] = len(added)
    res["added_released"] = sum(1 for rk in added if rk in released_keys)
    res["added_unexpected"] = res["added"] - res["added_released"]
    res["old_in_removed"] = sum(1 for rk, _ in old if rk in removed_keys)
    res["order_preserved"] = [rk for rk, _ in old if rk in new_by] == [rk for rk, _ in new if rk in old_keys]
    return res


def _compare_job(plan, k, removed_keys, released_keys=frozenset()):
    return compare_with_previous(plan, k, removed_keys, released_keys)


def contamination_keys(tree_dir: str) -> set[int]:
    """record_keys of the rows a build removed as contamination (its ``removed/contamination.jsonl``)."""
    text = G.read_text(L.removed_uri(tree_dir, "contamination"))
    if text is None:
        raise BuildError(f"{L.removed_uri(tree_dir, 'contamination')} missing")
    return {int(e["record_key"]) for e in map(json.loads, filter(str.strip, text.splitlines()))
            if e.get("record_key") is not None}


def write_removed_and_manifest(plan: Mapping, state: Mapping) -> dict:
    p = plan["paths"]
    tree = p["tree_dir"]
    contam, invalid, dups = [], [], []
    for info in sorted(state["index"], key=lambda x: x["j"]):
        contam.extend(dict(c, removed="contamination") for c in info["contamination"])
        invalid.extend(dict(v, removed="invalid") for v in info["invalid"])
    for m in state["markers"]:
        dups.extend(dict(d, removed="duplicate") for d in m["duplicates"])
    dups.sort(key=lambda d: (d["dropped"]["j"], d["dropped"]["ordinal"], d["dropped"]["row"]))
    cross = state.get("cross")
    if cross:
        dups.extend(dict(x, removed="duplicate", scope="cross_dataset", decision=cross["meta"])
                    for x in cross["rows"])

    def jsonl(lines):
        return "".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in lines)

    out = {}
    for kind, lines in (("contamination", contam), ("duplicates", dups), ("invalid", invalid)):
        uri = L.removed_uri(tree, kind)
        text = jsonl(lines)
        if G.exists(uri):
            if G.describe(uri)["crc32c"] != G.crc32c_b64_bytes(text.encode()):
                raise BuildError(f"{uri} exists with different content")
        else:
            G.write_text(uri, text)
        out[kind] = {"uri": uri, "lines": len(lines)}
    man_uri = L.manifest_uri(tree)
    man = "".join(m["uri"] + "\n" for m in sorted(state["markers"], key=lambda m: m["k"]))
    if G.exists(man_uri):
        if G.read_text(man_uri) != man:
            raise BuildError(f"{man_uri} exists with different content")
    else:
        G.write_text(man_uri, man)
    out["manifest"] = man_uri
    return out


def gate(plan: dict, *, procs: int, local_dir: str, log=print) -> dict:
    """Verify every output shard (hard gate); returns the gate report (also written to build state)."""
    ds = plan["dataset_id"]
    t0 = time.time()
    state = load_state(plan)
    per_shard, exp = expected_keys(plan, state)
    rows_expected = exp["stats"]["expected_rows"]
    frac = min(1.0, SAMPLE_TARGET / max(1, rows_expected))
    samples_by_shard: dict[int, dict] = collections.defaultdict(dict)
    for k, ks in per_shard.items():
        for rk in ks:
            if sampled(rk, plan["seed"], frac):
                samples_by_shard[k][rk] = exp["occ"][rk]
    jobs = [(plan, k, per_shard.get(k, []), samples_by_shard.get(k, {}), local_dir) for k in range(plan["n_out"])]
    res = _retry_map(_verify_job, jobs, min(procs, 64), f"verify {ds}", log=log)
    rows = sum(r["rows"] for r in res)
    marker_rows = sum(m["rows"] for m in state["markers"])
    checked = sum(r["sampled_checked"] for r in res)
    report = {
        "dataset_id": ds, "rows": rows, "marker_rows": marker_rows, "expected_rows": rows_expected,
        "adapter_rows": exp["stats"]["adapter_rows"], "removed": exp["stats"],
        "keys_equal_all_shards": all(r["keys_equal"] for r in res),
        "unique_keys_all_shards": all(r["unique_keys"] for r in res),
        "record_problems": sum(len(r["problems"]) for r in res),
        "problem_examples": [x for r in res for x in r["problems"]][:10],
        "sampled_checked": checked, "sampled_missing": sum(r["sampled_missing"] for r in res),
        "field_mismatches": sum(r["field_mismatches"] for r in res),
        "mismatch_examples": [x for r in res for x in r["mismatch_examples"]][:10],
        "neg_texts_mean": sum(r["neg_texts_sum"] for r in res) / max(1, rows),
        "neg_texts_max": max((r["neg_texts_max"] for r in res), default=0),
        "neg_images_mean": sum(r["neg_images_sum"] for r in res) / max(1, rows),
        "neg_images_max": max((r["neg_images_max"] for r in res), default=0),
        "rows_with_neg_texts": sum(r["rows_with_neg_texts"] for r in res),
        "rows_with_neg_images": sum(r["rows_with_neg_images"] for r in res),
        "shard_rows": [r["rows"] for r in res], "shard_bytes": [m["bytes"] for m in state["markers"]],
        "seconds": round(time.time() - t0, 1), "finished": C.now_iso(),
    }
    min_samples = min(1000, rows_expected)
    report["passed"] = bool(rows == marker_rows == rows_expected and report["keys_equal_all_shards"]
                            and report["unique_keys_all_shards"] and report["record_problems"] == 0
                            and report["field_mismatches"] == 0 and report["sampled_missing"] == 0
                            and checked >= min_samples)
    contam = [c for info in state["index"] for c in info["contamination"]]
    blk = plan.get("blocklist") or {}
    if blk.get("mode") == "record_key":                   # every key blocked in the previous build's shards was removed
        keyed = _ctx(plan, local_dir)["keyed"]
        found = {c["record_key"] for c in contam if c.get("scope") == "record_key"}
        missing = sorted(set(keyed) - found)
        report["keyed_blocklist"] = {"from_build": blk["keyed_from"]["build_id"],
                                     "blocked_tree_records": blk["keyed_from"]["blocked_tree_records"],
                                     "distinct_keys": len(keyed), "keys_removed": len(found & set(keyed)),
                                     "rows_removed": sum(1 for c in contam if c.get("scope") == "record_key"),
                                     "keys_missing_from_adapter_output": len(missing), "missing_examples": missing[:10]}
        report["passed"] = report["passed"] and not missing
    if plan.get("previous_build") and plan["previous_build"].get("compare", True):
        removed_keys = frozenset([c["record_key"] for c in contam if c.get("record_key") is not None] +
                                 [x["record_key"] for x in (state.get("cross") or {}).get("rows", [])])
        allow = bool(plan["previous_build"].get("allow_released"))
        released_keys = (frozenset(contamination_keys(plan["previous_build"]["tree_dir"]) - removed_keys) if allow
                         else frozenset())
        cmp_res = _retry_map(_compare_job, [(plan, k, removed_keys, released_keys) for k in range(plan["n_out"])],
                             min(procs, 32), f"previous {ds}", log=log)
        tot = collections.Counter()
        for r in cmp_res:
            tot.update({k: v for k, v in r.items() if isinstance(v, int) and not isinstance(v, bool) and k != "k"})
        prev_check = {"build_id": plan["previous_build"]["build_id"], **dict(tot),
                      "order_preserved": all(r["order_preserved"] for r in cmp_res),
                      "examples_unexpected": [x for r in cmp_res for x in r["examples_unexpected"]][:10]}
        if allow:
            prev_check["released_keys"] = len(released_keys)
        prev_check["passed"] = bool(tot["dropped_unexpected"] == 0
                                    and (tot["added_unexpected"] == 0 if allow else tot["added"] == 0)
                                    and tot["changed_unexpected"] == 0 and prev_check["order_preserved"]
                                    and tot["new_rows"] == rows
                                    and (blk.get("mode") != "record_key"
                                         or tot["dropped_removed"] == (tot["old_in_removed"] if allow else
                                                                       report["keyed_blocklist"]["distinct_keys"])))
        report["previous_build_check"] = prev_check
        report["passed"] = report["passed"] and prev_check["passed"]
    report["seconds"] = round(time.time() - t0, 1)
    G.write_json(plan["paths"]["gate"], report, overwrite=True)
    extra = ""
    if report.get("keyed_blocklist"):
        kb = report["keyed_blocklist"]
        extra += f" keyed: {kb['keys_removed']}/{kb['distinct_keys']} keys, {kb['rows_removed']} rows removed;"
    if report.get("previous_build_check"):
        pc = report["previous_build_check"]
        added_bad = pc.get("added_unexpected", pc["added"]) if "released_keys" in pc else pc["added"]
        extra += (f" vs {pc['build_id']}: identical {pc['identical']}, dropped (removed) {pc['dropped_removed']}, "
                  f"changed {pc['changed']}, added back (released) {pc.get('added_released', 0) if 'released_keys' in pc else 0}, "
                  f"unexpected {pc['dropped_unexpected'] + pc['changed_unexpected'] + added_bad}, passed={pc['passed']};")
    log(f"[gate] {ds}: passed={report['passed']} rows={rows} expected={rows_expected} sampled={checked} "
        f"mismatches={report['field_mismatches']} problems={report['record_problems']}{extra} ({report['seconds']}s)")
    return report


# ============================================================================ complete: _COMPLETE.json + card
def complete(plan: dict, report: Mapping, *, local_dir: str, default_budget: Mapping[str, int] | None = None,
             verify_summary: Mapping | None = None, log=print) -> dict:
    if not report.get("passed"):
        raise BuildError(f"{plan['dataset_id']}: gate did not pass; refusing to write _COMPLETE.json")
    c = _ctx(plan, local_dir)
    spec, inst = c["spec"], c["inst"]
    p = plan["paths"]
    state = load_state(plan)
    write_removed_and_manifest(plan, state)          # write-once objects only after the gate passed
    contam_by_task = collections.Counter()
    for info in state["index"]:
        for x in info["contamination"]:
            if x["record_key"] is not None:
                contam_by_task[x["eval_task"]] += 1
    invalid_by_reason = collections.Counter()
    counts = collections.Counter()
    truncated = []
    for info in state["index"]:
        counts.update(info["counts"])
        for v in info["invalid"]:
            for reason in v["reason"].split(","):
                invalid_by_reason[reason] += 1
        if info.get("truncated"):
            truncated.append({"uri": info["uri"], **info["truncated"]})
    merged_rows = sum(m.get("merged_rows", 0) for m in state["markers"])
    files = [{"uri": m["uri"], "rows": m["rows"], "bytes": m["bytes"], "crc32c": m["crc32c"]}
             for m in sorted(state["markers"], key=lambda m: m["k"])]
    total_bytes = sum(f["bytes"] for f in files)
    prev = plan.get("previous_build")
    comp = {
        "schema": L.COMPLETE_SCHEMA, "dataset_id": spec.name, "mode": "rewritten", "rows": report["rows"],
        "bytes": total_bytes, "shards": len(files), "files": files, "manifest": L.manifest_uri(p["tree_dir"]),
        "build_id": plan["build_id"], "seed": plan["seed"], "code_hash": plan["code_hash"],
        "registry_hash_at_build": plan["registry_hash"], "registry_snapshot": plan["registry_snapshot"],
        "sources": plan["sources"], "blocklist": plan["blocklist"], "gate": {k: report[k] for k in (
            "passed", "rows", "expected_rows", "adapter_rows", "keys_equal_all_shards", "sampled_checked",
            "field_mismatches", "record_problems") if k in report}, "counts": dict(counts), "finished": C.now_iso(),
    }
    if prev:
        comp["previous_build"] = {"build_id": prev["build_id"], "manifest": prev["manifest"],
                                  "check": report.get("previous_build_check")}
    comp_uri = L.complete_uri(p["tree_dir"])
    if G.exists(comp_uri):
        log(f"[complete] {spec.name}: _COMPLETE.json exists, leaving it")
    else:
        G.write_json(comp_uri, comp)
    rhash16 = plan["registry_hash"][:16]
    scan_after = plan.get("blocklist") is None
    card_dir = p.get("card_dir") or p["tree_dir"]
    old_card = G.read_json(L.card_uri(card_dir))
    card = C.base_card(spec, mode="rewritten", status="waiting_contamination_scan" if scan_after else "ready",
                       root=p["tree_root"], registry_hash=rhash16, default_budget=default_budget, repo_root=REPO_ROOT,
                       instructions=inst)
    card["provenance"].update({"builder": "src/openembed/datasets_tree/build.py", "original_shards": len(plan["sources"]),
                               "original_bytes": plan["source_bytes"], "registry_snapshot": plan["registry_snapshot"]})
    superseded = list((old_card or {}).get("superseded_builds") or [])
    if prev:
        card["provenance"]["rebuild_of"] = {"build_id": prev["build_id"], "reason": prev.get("reason") or ""}
        if not any(s.get("build_id") == prev["build_id"] for s in superseded):
            superseded.append({"build_id": prev["build_id"], "mode": prev.get("mode", "rewritten"),
                               "manifest": prev["manifest"], "complete": prev["complete"],
                               "rows": prev["rows"], "status_then": prev["status"], "gate_report": prev["gate_report"],
                               "plan": prev["plan"], "superseded_at": C.now_iso(), "reason": prev.get("reason") or "",
                               "objects": "kept (no deletes); never read by the registry or the loader"})
    if superseded:
        card["superseded_builds"] = superseded
    if spec.name in L.M5_BUILDS or spec.name in L.M1_BUILDS:   # staging builds (m5.py / m1.py) -> tree rewrite
        stage = G.read_json(plan["sources"][0]["uri"].rsplit("/", 1)[0] + "/_COMPLETE.json") or {}
        kind = "m1" if spec.name in L.M1_BUILDS else "m5"
        card["provenance"][f"{kind}_staging"] = {k: stage.get(k) for k in ("source", "rows", "counts", "mapping",
                                                                             "diverse_instruction_comparison")
                                                 if k in stage}
        card["provenance"]["builder"] = (f"src/openembed/datasets_tree/{kind}.py (staging) + "
                                         "src/openembed/datasets_tree/build.py")
        if kind == "m1":
            card["upstream"]["license"] = (stage.get("source") or {}).get("license") or card["upstream"]["license"]
    sizes = [f["bytes"] for f in files]
    card["physical"] = {"shards": len(files), "bytes": total_bytes, "rows": report["rows"], "rows_exact": True,
                        "build_id": plan["build_id"], "build_dir": p["tree_dir"],
                        "manifest": L.manifest_uri(p["tree_dir"]), "complete": comp_uri,
                        "shard_bytes": {"min": min(sizes), "max": max(sizes), "mean": round(total_bytes / len(sizes))},
                        "shard_rows": {"min": min(report["shard_rows"]), "max": max(report["shard_rows"])}}
    card["cleaning"] = {
        "transforms": C.transforms_for(spec, applied="at_build", instructions=inst) + [
            f"[at build] seeded global shuffle (seed {plan['seed']}): shard = h(seed, record_key) mod {plan['n_out']}, "
            "order within a shard = h(seed, 'pos', record_key)",
            "[at build] record_key duplicates collapsed to the first occurrence (source order); negatives of the "
            "dropped occurrences appended to the kept row (normalized-text / bytes dedupe)"],
        "rows_in": {"physical_records": counts.get("physical_records", 0),
                    "records_after_src_filter": counts.get("raw_records", 0),
                    "adapter_rows": report["adapter_rows"]},
        "removed": {
            "contamination": {"rows": report["removed"]["removed_contamination"], "by_eval_task": dict(contam_by_task),
                              "raw_records_without_rows": counts.get("blocked_raw_without_rows", 0),
                              "log": L.removed_uri(p["tree_dir"], "contamination")},
            "duplicates_within": {"rows": report["removed"]["removed_duplicates"], "rows_with_merged_negatives":
                                  merged_rows, "log": L.removed_uri(p["tree_dir"], "duplicates")},
            "duplicates_cross_dataset": ({"rows": report["removed"].get("removed_cross_dataset", 0),
                                          "status": "applied", "decision": state["cross"]["meta"],
                                          "rows_by_keep_dataset": dict(collections.Counter(
                                              x.get("keep_dataset") for x in state["cross"]["rows"])),
                                          "log": L.removed_uri(p["tree_dir"], "duplicates")}
                                         if state.get("cross") else
                                         {"rows": 0, "status": "none applied; proposals pending coordinator "
                                                               "decision (artifacts/dedup_report.md)"}),
            "invalid": {"raw_records": sum(1 for info in state["index"] for _ in info["invalid"]),
                        "by_reason": dict(invalid_by_reason), "log": L.removed_uri(p["tree_dir"], "invalid")},
        },
        "rows_out": report["rows"],
    }
    card["negatives"]["per_row"] = {"neg_texts_mean": round(report["neg_texts_mean"], 4),
                                    "neg_texts_max": report["neg_texts_max"],
                                    "rows_with_neg_texts": report["rows_with_neg_texts"],
                                    "neg_images_mean": round(report["neg_images_mean"], 4),
                                    "neg_images_max": report["neg_images_max"],
                                    "rows_with_neg_images": report["rows_with_neg_images"]}
    if scan_after:
        card["contamination"] = {"gate": "source_blocklist", "blocklist": None, "tree_manifest": L.manifest_uri(
            p["tree_dir"]), "status": "scan of the tree shards pending (contamination agent); keep the dataset "
            "disabled until its blocklist summary is complete; blocked rows are then skipped at read time"}
        card["cleaning"]["removed"]["contamination"] = {"rows": 0, "status": "not applied at build (scanned after "
                                                        "the build, applied at read time)"}
    else:
        card["contamination"] = {"gate": "applied_at_build", "blocklist": plan["blocklist"],
                                 "note": "blocked records removed at build (removed/contamination.jsonl); the loader "
                                         "accepts this card instead of the original per-shard blocklists"}
        if (plan["blocklist"] or {}).get("mode") == "record_key":
            kf = plan["blocklist"]["keyed_from"]
            card["contamination"]["note"] = (
                f"the contamination scan ran on the {kf['build_id']} tree shards; its {kf['blocked_tree_records']} "
                f"blocked records ({kf['distinct_keys']} record keys, each read back and checksum-verified) were "
                "removed from this build by record_key (removed/contamination.jsonl, scope record_key); the loader "
                "accepts this card")
            card["cleaning"]["removed"]["contamination"].update(
                scope="record_key", blocked_tree_records=kf["blocked_tree_records"], distinct_keys=kf["distinct_keys"],
                scanned_build=kf["build_id"])
    card["build"]["build_id"] = plan["build_id"]
    card["results"] = {"equivalence": {k: report[k] for k in ("passed", "rows", "expected_rows", "adapter_rows",
                                                              "keys_equal_all_shards", "unique_keys_all_shards",
                                                              "sampled_checked", "field_mismatches",
                                                              "record_problems")},
                       "v2_verify": dict(verify_summary or {"status": "pending"}),
                       "contamination": {"blocked_rows_removed": report["removed"]["removed_contamination"]},
                       "dedup": {"status": "see artifacts/dedup_report.md"}}
    if report.get("previous_build_check"):
        card["results"]["previous_build_check"] = report["previous_build_check"]
    if report.get("keyed_blocklist"):
        card["results"]["keyed_blocklist"] = report["keyed_blocklist"]
    if truncated:
        card["known_issues"].append({"issue": "truncated source shard", "details": truncated,
                                     "effect": "readable prefix rewritten; the cut record and everything after it "
                                               "are missing (no intact copy exists)"})
    card["build"].update({"code_hash": plan["code_hash"], "host": socket.gethostname(), "gate_report": p["gate"]})
    problems = C.card_problems(card, instructions=inst, spec=spec)
    if problems:
        raise BuildError(f"{spec.name}: card problems: {problems}")
    G.write_json(L.card_uri(card_dir), card, overwrite=True)
    log(f"[complete] {spec.name}: {report['rows']} rows, {len(files)} shards, {total_bytes / 1e9:.2f} GB")
    return card


# ============================================================================ CLI
def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "index", "run", "gate", "complete", "all"):
        s = sub.add_parser(name)
        s.add_argument("--datasets", nargs="+", required=True)
        s.add_argument("--registry-snapshot", required=True)
        s.add_argument("--tree-root", default=L.TREE_ROOT)
        s.add_argument("--build-id", default=L.BUILD_ID, help="v1 = first build; vN = rebuild into <dataset dir>/vN/")
        s.add_argument("--build-root", default=None, help="default $B/v2data/datasets_tree/<build-id>")
        s.add_argument("--blocklist-root", default=None)
        s.add_argument("--no-blocklist", action="store_true",
                       help="scan-after-build datasets only (layout.SCAN_AFTER_BUILD): WebQA, fever, trivia_qa")
        s.add_argument("--keyed-blocklist-from", default=None, metavar="BUILD_ID",
                       help="remove the records the contamination scan of that (current) build's TREE shards blocked")
        s.add_argument("--reason", default="", help="why this rebuild supersedes the current build (card)")
        s.add_argument("--allow-released", action="store_true",
                       help="a rebuild under a lighter blocklist may add back exactly the records the current build "
                            "removed as contamination and the new list releases (middle policy, 2026-10-01)")
        s.add_argument("--expected-rows", type=int, default=None,
                       help="output rows used to size the shards (default: the registry rows)")
        s.add_argument("--procs", type=int, default=120)
        s.add_argument("--stage-root", default=DEFAULT_STAGE)
        s.add_argument("--local-dir", default=os.path.expanduser("~/dtree/cache"))
        s.add_argument("--budgets-json", default="")
        s.add_argument("--staging-budget-gb", type=float, default=STAGING_BUDGET_BYTES / (1 << 30))
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _args(argv)
    budgets = {}
    if args.budgets_json and os.path.exists(args.budgets_json):
        L_ = json.load(open(args.budgets_json))
        budgets = {g: next((int(b) for b, v in per.items() if v.get("default")), None)
                   for g, per in L_["geometries"].items()}

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    failed = []
    for ds in args.datasets:
        try:
            plan = load_or_make_plan(ds, args, log=log)
            if args.cmd == "plan":
                continue
            if args.cmd == "index":
                run_index(plan, procs=args.procs, stage_root=args.stage_root, local_dir=args.local_dir, log=log)
                continue
            if args.cmd in ("run", "all"):
                run_build(plan, procs=args.procs, stage_root=args.stage_root, local_dir=args.local_dir, log=log,
                          staging_budget=int(args.staging_budget_gb * (1 << 30)))
            report = None
            if args.cmd in ("gate", "all"):
                report = gate(plan, procs=args.procs, local_dir=args.local_dir, log=log)
            if args.cmd in ("complete", "all"):
                report = report or G.read_json(plan["paths"]["gate"])
                complete(plan, report, local_dir=args.local_dir, default_budget=budgets, log=log)
        except Exception as e:  # noqa: BLE001 - next dataset
            failed.append(ds)
            log(f"[FAILED] {ds}: {type(e).__name__}: {e}")
            log(traceback.format_exc()[-3000:])
    log(f"[done] {len(args.datasets) - len(failed)} ok, failed: {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
