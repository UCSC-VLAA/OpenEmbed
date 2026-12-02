"""Train<->train dedup audit: per-record hashes of in-place/relocated datasets, overlap analysis, action table.

Subcommands
-----------
``hash``     one task per PHYSICAL shard (datasets sharing shards -- gen/*, enrich/* -- are hashed in one pass):
             stream every record, run each reading dataset's registry adapter (the frozen registry snapshot),
             flag contamination-blocked rows, write hash lines (``openembed.datasets_tree.hashes``) to
             ``$T/_hashes/<dataset_id>/<shard>.jsonl.gz`` (enrich: physical lines under
             ``$T/_hashes/_shared/enrich_train_200Mu/``). Write-once; existing outputs are skipped (resume).
``analyze``  load every dataset's hash lines (rewritten datasets: the build's source-aligned lines minus the rows
             removed for contamination), compute within-dataset duplicate rates, the cross-dataset overlap matrix
             at image / pair / text level, near-duplicate estimates (dHash16 multi-index + pHash) for the
             suspected pairs, and the proposed action table -> JSON.
``report``   render the markdown report from the analysis JSON.

Definitions
-----------
* image key: first 64 bits of sha256 of the image bytes (query and target images).
* pair key (``pk``): same modality direction + same query content + same target content (dataset excluded).
* undirected pair key (``uk``): the same two sides in either direction (i>t row vs t>i row of one pair).
* text key: content_key(normalize_text(text)) of query and target texts.
* near duplicate (hash level): dHash16 Hamming <= 8 AND pHash Hamming <= 12, exact sha256 excluded, both images
  non-flat (32x32 std >= 3). Not pixel-verified: lookalikes (templates, white-background products) inflate it.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from typing import Iterable, Mapping, Sequence

from openembed import adapters as A
from openembed import records as R
from openembed import streams as S
from openembed.datasets_tree import build as BD
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import hashes as H
from openembed.datasets_tree import layout as L
from openembed.registry import DatasetSpec

ENRICH_GROUP = "enrich_train_200Mu"
FAMILY_CODES = {"enrich/cap_web": "cw", "enrich/cap_dense": "cd", "enrich/ret": "rt", "enrich/qa_attribute": "qa_attribute",
                "enrich/qa_spatial": "qa_spatial", "enrich/qa_object": "qa_object", "enrich/qa_ocr": "qa_ocr",
                "enrich/qa_count": "qa_count", "enrich/qa_state": "qa_state", "enrich/qa_misc": "qa_misc"}


# ============================================================================ hash job
def shard_groups(specs: Mapping[str, DatasetSpec], datasets: Sequence[str], lister) -> list[dict]:
    """Physical shard -> [(dataset, filters)], in a deterministic order."""
    by_uri: dict[str, list] = collections.OrderedDict()
    names: dict[str, str] = {}
    build_ids: dict[str, str] = {}
    for ds in datasets:
        spec = specs[ds]
        shards = S.resolve_dataset_shards(spec, lister)
        from openembed.contamination import blocklist as BL
        scheme = BL.name_scheme_for([s.uri for s in shards])
        # an in_place rebuild (TREE_BUILD_IDS) reads <ds>/<build_id>/manifest.txt; its hash lines live under
        # hashes_dir(ds, root, build_id) so the superseded build's lines are never read with the current ones
        build_ids[ds] = L.build_id_of_manifest(spec.sources[0]) if spec.sources else L.BUILD_ID
        for s in shards:
            by_uri.setdefault(s.uri, []).append((ds, [list(f) for f in s.filters]))
            names[(ds, s.uri)] = L.hashes_uri(ds, s.uri, scheme=scheme).rsplit("/", 1)[-1]
    out = []
    for uri, readers in by_uri.items():
        out.append({"uri": uri, "readers": [{"dataset": ds, "filters": f, "name": names[(ds, uri)],
                                             "build_id": build_ids[ds]} for ds, f in readers]})
    return out


def _out_uri(tree_root: str, reader: Mapping, uri: str) -> str:
    ds = reader["dataset"]
    if ds.startswith("enrich/"):
        return f"{tree_root}/{L.HASHES_DIRNAME}/_shared/{ENRICH_GROUP}/{uri.rsplit('/', 1)[-1]}.jsonl.gz"
    return f"{L.hashes_dir(ds, tree_root, reader.get('build_id', L.BUILD_ID))}/{reader['name']}"


_HCTX: dict = {}


def _hctx(snapshot: str, local_dir: str, blocklist_root: str | None):
    if "specs" not in _HCTX:
        specs, inst, rhash = BD.load_snapshot(BD.local_copy(snapshot, local_dir))
        _HCTX.update(specs=specs, inst=inst, rhash=rhash, bls={})
    return _HCTX


def _blocklist(ctx, ds: str, root: str | None, uri: str):
    from openembed.contamination import blocklist as BL
    key = (ds, root)
    bl = ctx["bls"].get(key)
    if bl is None:
        try:
            bl = BL.DatasetBlocklist(ds, root=root or BL.ROOT, read_text=G.read_text)
            bl.require_complete()
        except Exception:  # noqa: BLE001 - no complete blocklist: rows are not flagged (recorded)
            bl = False
        ctx["bls"][key] = bl
    return bl or None


def hash_physical_shard(group: Mapping, *, snapshot: str, tree_root: str, local_dir: str, perceptual: Mapping[str, str],
                        blocklist_uri_map: Mapping[str, str] | None = None, blocklist_root: str | None = None) -> dict:
    """Hash one physical shard for every dataset reading it. ``perceptual[ds]`` in {none, query, target, both}."""
    ctx = _hctx(snapshot, local_dir, None)
    specs, inst = ctx["specs"], ctx["inst"]
    uri = group["uri"]
    readers = group["readers"]
    outs = {r["dataset"]: _out_uri(tree_root, r, uri) for r in readers}
    if all(G.exists(u) for u in set(outs.values())):
        return {"uri": uri, "skipped": True}
    enrich = [r for r in readers if r["dataset"].startswith("enrich/")]
    plain = [r for r in readers if not r["dataset"].startswith("enrich/")]
    lines: dict[str, list] = {r["dataset"]: [] for r in plain}
    enrich_lines: list = []
    counts = collections.Counter()
    bl_uri = (blocklist_uri_map or {}).get(uri, uri)
    pcache: dict = {}
    source, handle = BD._open(uri)
    t0 = time.time()
    try:
        for o, off, payload in S.iter_frames(handle[0], verify="full"):
            counts["physical"] += 1
            for r in plain:
                ds = r["dataset"]
                ctxa = A.AdapterContext().at(uri, o, {k: v for k, v in r["filters"]})
                recs = list(A.adapt(specs[ds], payload, instructions=inst, ctx=ctxa))
                if not recs:
                    continue
                bl = _blocklist(ctx, ds, blocklist_root, bl_uri)
                blocked = bool(bl is not None and bl.is_blocked(bl_uri, o, payload))
                mode = perceptual.get(ds, "none")
                for i, rec in enumerate(recs):
                    ln = H.row_line(rec, o, i, with_perceptual=False)
                    ln["off"], ln["len"] = off, len(payload)
                    if blocked:
                        ln["b"] = 1
                    for side, b, sha in (("q", rec.query_image, ln["qi"]), ("t", rec.target_image, ln["ti"])):
                        if b and (mode == "both" or (mode == "query" and side == "q") or (mode == "target" and side == "t")):
                            if sha not in pcache:               # rows of one shard often share an image
                                pcache[sha] = H.perceptual(b)
                                counts["perceptual_decodes"] += 1
                            ph = pcache[sha]
                            if ph is not None:
                                ln[f"{side}d"], ln[f"{side}p"], ln[f"{side}s"] = ph
                    lines[ds].append(ln)
                    counts[f"rows:{ds}"] += 1
            if enrich:
                ex = A.normalize_example(payload)
                jpg = A._bytes(ex, "jpg")
                phys = {"o": o, "off": off, "len": len(payload), "qi": H.sha256_hex(jpg), "f": {}}
                if perceptual.get("enrich/*", "none") != "none" and jpg:
                    ph = H.perceptual(jpg)
                    if ph is not None:
                        phys["qd"], phys["qp"], phys["qs"] = ph
                blocked_fams = []
                for r in enrich:
                    ds = r["dataset"]
                    ctxa = A.AdapterContext().at(uri, o, {})
                    recs = list(A.adapt(specs[ds], ex, instructions=inst, ctx=ctxa))
                    if not recs:
                        continue
                    bl = _blocklist(ctx, ds, blocklist_root, uri)
                    if bl is not None and bl.is_blocked(uri, o, payload):
                        blocked_fams.append(FAMILY_CODES[ds])
                    phys["f"][FAMILY_CODES[ds]] = [[i, rec.record_key, rec.target_key, H.text_key(rec.query_text),
                                                    H.text_key(rec.target_text)] for i, rec in enumerate(recs)]
                    counts[f"rows:{ds}"] += len(recs)
                if blocked_fams:
                    phys["b"] = blocked_fams
                enrich_lines.append(phys)
        failure = source.finish(handle)
        if failure is not None:
            raise BD.BuildError(f"{uri}: read failed: {failure}")
    except Exception as e:  # noqa: BLE001 - truncated shards keep their readable prefix
        from openembed.tools import tfrecord_peek as tp
        if not isinstance(e, tp.TFRecordError):
            raise
        failure = source.finish(handle)
        if failure is not None:
            raise BD.BuildError(f"{uri}: read failed: {failure}") from None
        counts["truncated_at"] = counts["physical"]
    finally:
        source.close(handle)
    for ds, ls in lines.items():
        u = outs[ds]
        if not G.exists(u):
            G.write_bytes(u, H.encode_lines([{"uri": uri, **ln} if i == 0 else ln for i, ln in enumerate(ls)]))
    if enrich:
        u = outs[enrich[0]["dataset"]]
        if not G.exists(u):
            G.write_bytes(u, H.encode_lines(enrich_lines))
    return {"uri": uri, "counts": dict(counts), "seconds": round(time.time() - t0, 2)}


def _hash_job(group, snapshot, tree_root, local_dir, perceptual, uri_map):
    return hash_physical_shard(group, snapshot=snapshot, tree_root=tree_root, local_dir=local_dir,
                               perceptual=perceptual, blocklist_uri_map=uri_map)


def perceptual_policy(datasets: Iterable[str], spec_arg: Sequence[str]) -> dict:
    """``--perceptual ds=mode`` (fnmatch patterns allowed) -> {dataset: mode}."""
    import fnmatch
    out = {}
    for item in spec_arg:
        pat, _, mode = item.partition("=")
        if mode not in ("none", "query", "target", "both"):
            raise ValueError(f"bad perceptual mode {item!r}")
        if pat == "enrich/*":
            out["enrich/*"] = mode
        for ds in datasets:
            if fnmatch.fnmatch(ds, pat):
                out[ds] = mode
    return out


def cmd_hash(args) -> int:
    specs, _, _ = BD.load_snapshot(BD.local_copy(args.registry_snapshot, args.local_dir))
    groups = shard_groups(specs, args.datasets, BD._Lister())
    uri_map = {}   # grd/*: the snapshot registry reads the ORIGINAL M2 shards (blocklists are keyed by them) and
                   # the hash files are named by basename, i.e. aligned with the relocated tree shards
    if args.limit_shards:
        step = max(1, len(groups) // args.limit_shards)
        groups = groups[::step][:args.limit_shards]
    i, n = args.part
    groups = groups[i::n]
    policy = perceptual_policy(args.datasets, args.perceptual)

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    log(f"[hash] {len(groups)} physical shards (part {i}/{n}) for {len(args.datasets)} datasets; perceptual {policy}")
    t0 = time.time()
    done, secs, rows = 0, 0.0, collections.Counter()
    failed = []
    with cf.ProcessPoolExecutor(max_workers=args.procs, mp_context=mp.get_context("fork")) as ex:
        futs = {ex.submit(_hash_job, g, args.registry_snapshot, args.tree_root, args.local_dir, policy, uri_map): g["uri"]
                for g in groups}
        for fut in cf.as_completed(futs):
            try:
                r = fut.result()
            except Exception as e:  # noqa: BLE001
                failed.append(futs[fut])
                log(f"[hash] FAILED {futs[fut]}: {type(e).__name__}: {str(e)[:300]}")
                continue
            done += 1
            secs += r.get("seconds", 0.0)
            for k, v in (r.get("counts") or {}).items():
                if k.startswith("rows:") or k == "physical":
                    rows[k] += v
            if done % max(1, len(groups) // 20) == 0:
                log(f"[hash] {done}/{len(groups)} shards, {time.time() - t0:.0f}s wall, {secs:.0f}s task time")
    log(f"[hash] finished {done} ok, {len(failed)} failed in {time.time() - t0:.0f}s: {dict(rows)}")
    if failed:
        log(f"[hash] failed shards: {failed[:20]}")
        return 1
    return 0


# ============================================================================ CLI
def _part(s: str) -> tuple[int, int]:
    a, b = s.split("/")
    return int(a), int(b)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hash")
    h.add_argument("--datasets", nargs="+", required=True)
    h.add_argument("--registry-snapshot", required=True)
    h.add_argument("--tree-root", default=L.TREE_ROOT)
    h.add_argument("--local-dir", default=os.path.expanduser("~/dtree/cache"))
    h.add_argument("--procs", type=int, default=120)
    h.add_argument("--part", type=_part, default=(0, 1))
    h.add_argument("--limit-shards", type=int, default=0)
    h.add_argument("--perceptual", nargs="*", default=[])
    args = ap.parse_args(argv)
    if args.cmd == "hash":
        return cmd_hash(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
