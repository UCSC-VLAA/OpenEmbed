#!/usr/bin/env python3
"""Write mined image negatives INTO a dataset's tree shards (P0-b delivery, plan milestone M4).

P0-a delivered TEXT negatives as a side-car the loader joins by ``record_key``. Image negatives cannot be
delivered that way: a side-car holds ``neg_image_refs = "<shard uri>#<ordinal>"``, so the loader would need an
``ImageNegResolver`` doing a random read into another shard of the same dataset for every row it emits. They are
materialised instead -- a NEW build of the dataset whose records are the old records plus their mined
``neg_images``, written 1:1 (same shard names, same order, same records, same ordinals) to ``<ds dir>/<build>/``.

Three things are proven per record before anything is uploaded:

* **equivalence with the previous build** -- the record re-encoded with its ORIGINAL negatives restored is
  byte-identical to the source payload, so nothing but ``neg_images`` / ``neg_scores`` moved;
* **the negative is the image the teacher scored** -- the bytes read at ``<shard uri>#<ordinal>`` hash to the
  ``cand_id`` (sha256) the pool holds for that candidate index (``neg_image_ids``), and the ref's shard/ordinal
  equal the pool's owner of that candidate, so a manifest that moved under the mining run is caught;
* **the record is still valid** -- ``records.validate_record(check_keys=True)``: ``record_key`` / ``target_key``
  still equal their recomputed values (negatives are in neither key), no negative equals the positive, no empty
  negative, ``neg_scores`` aligned.

Existing negatives are KEPT and come first; mined ones are appended (``--replace-existing`` to drop them). This
matters for CIRR, whose ``neg_images[0]`` is the query's own reference image -- the "source image as a negative"
supervision that the candidate-aware pilot measured as its largest paired effect.

Per-record hash lines (``_hashes/<ds>/<build>/<shard>.jsonl.gz``, the dedup audit's input) are rebuilt from the
previous build's lines with ``ni`` replaced: every other field (including the perceptual hashes) is a property
of the query / target images, which do not change. The v1 line's ``ti`` is compared with the record's target
image on the way through, so a hash file that does not line up with the shard is caught instead of copied.

Stages (resumable; a stage whose marker exists is skipped)::

    plan      registry -> current build -> manifest, card, side-car, pool; every ref checked against both
    collect   read each shard once, extract the needed candidate images into a local blob file (sha256-verified)
    write     shard by shard: rebuild, verify, upload, hash lines, per-shard stats
    finish    manifest.txt, _COMPLETE.json, card.json (physical -> new build, v1 -> superseded_builds)

Nothing is uploaded without ``--commit``; the default run does the whole thing locally and reports.

    # with the operator's credentials: copy the east5 mining outputs to central1 next to the tree
    gcloud storage cp $M/p0b/sidecars/mmeb/CIRR/sidecar.jsonl $B/v2data/mined/mmeb/CIRR/sidecar.jsonl
    gcloud storage cp $M/p0b/pools/mmeb/CIRR/pool.json        $B/v2data/mined/mmeb/CIRR/pool.json

    # on a central1 host (pure CPU; the east5 service account cannot read the central1 bucket)
    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 nice -n 10 python3 -m openembed.mining.inline_images \
        --dataset mmeb/CIRR --sidecar $B/v2data/mined/mmeb/CIRR/sidecar.jsonl \
        --pool $B/v2data/mined/mmeb/CIRR/pool.json --gate-json $B/v2data/mined/mmeb/CIRR/judge.json \
        --k 3 --work ~/inline/CIRR --commit
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Mapping, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import negatives as N                                          # noqa: E402
from openembed import records as R                                            # noqa: E402
from openembed import streams as S                                            # noqa: E402
from openembed.datasets_tree import cards as C                                # noqa: E402
from openembed.datasets_tree import gcs as G                                  # noqa: E402
from openembed.datasets_tree import hashes as H                               # noqa: E402
from openembed.datasets_tree import layout as L                               # noqa: E402
from openembed.mining import MINING_VERSION, TEACHER_ID                       # noqa: E402
from openembed.mining import pools as P                                       # noqa: E402
from openembed.registry import load_registry_module, parse_source, registry_hash   # noqa: E402

TOOL_VERSION = "wemm_inline_images_v1"
DEFAULT_REGISTRY = "configs/openembed/stage1_registry.py"


def log(msg: str) -> None:
    print(f"[inline {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def read_uri_bytes(uri: str) -> bytes:
    if G.is_gs(uri):
        return G.read_bytes(uri)
    with open(os.path.expanduser(uri), "rb") as fh:
        return fh.read()


def parse_ref(ref: str) -> tuple[str, int]:
    uri, _, ordinal = str(ref).rpartition("#")
    if not uri or not ordinal.isdigit():
        raise ValueError(f"bad neg_image_ref {ref!r} (want '<shard uri>#<ordinal>')")
    return uri, int(ordinal)


# ----------------------------------------------------------------------------- plan
def make_plan(args) -> dict:
    mod = load_registry_module(args.registry)
    specs = {s.name: s for s in mod.REGISTRY}
    if args.dataset not in specs:
        raise SystemExit(f"{args.dataset}: not in {args.registry}")
    spec = specs[args.dataset]
    if spec.modality_sig.split(">")[1] != "i":
        raise SystemExit(f"{args.dataset}: target side is {spec.modality_sig!r}; image negatives need '>i'")
    if len(spec.sources) != 1 or not parse_source(spec.sources[0])[0].endswith("/manifest.txt"):
        raise SystemExit(f"{args.dataset}: expected a single tree manifest source, got {spec.sources}")

    base = parse_source(spec.sources[0])[0]
    ds_dir, src_build = L.split_manifest_uri(base)
    tail = f"/{L.category_dir(spec.category)}/{args.dataset}"
    if not ds_dir.endswith(tail):
        raise SystemExit(f"{args.dataset}: {ds_dir} does not end with {tail}; cannot locate the tree root")
    tree_root = ds_dir[: -len(tail)]
    out_build = args.build_id or f"v{int(src_build[1:]) + 1}"
    if not L.is_build_id(out_build) or out_build == src_build:
        raise SystemExit(f"bad output build id {out_build!r} (current build is {src_build})")
    out_dir = L.build_tree_dir(ds_dir, out_build)

    card = G.read_json(L.card_uri(ds_dir))
    if not card or card.get("id") != args.dataset:
        raise SystemExit(f"{args.dataset}: no card at {L.card_uri(ds_dir)}")
    if (card.get("physical") or {}).get("manifest") != base:
        raise SystemExit(f"{args.dataset}: the card's current build is {(card.get('physical') or {}).get('manifest')},"
                         f" the registry reads {base}")
    if card.get("mode") != "rewritten" or card.get("status") != "ready":
        raise SystemExit(f"{args.dataset}: card mode={card.get('mode')} status={card.get('status')} "
                         "(the loader's build-applied contamination gate needs rewritten/ready)")
    manifest_text = G.read_text(base)
    if manifest_text is None:
        raise SystemExit(f"{base}: missing")
    shard_uris = [ln.strip() for ln in manifest_text.splitlines() if ln.strip()]
    uri_index = {u: i for i, u in enumerate(shard_uris)}

    if args.gate_json:
        gate = json.loads(read_uri_bytes(args.gate_json).decode("utf-8"))
        passed = bool(((gate.get("summary") or {}).get("gate") or {}).get("PASS"))
        if not passed and not args.no_require_gate:
            raise SystemExit(f"{args.dataset}: judge gate did not pass ({args.gate_json}); "
                             "--no-require-gate to override")
        gate_summary = {"uri": args.gate_json, "PASS": passed,
                        **{k: v for k, v in ((gate.get("summary") or {}).get("gate") or {}).items()}}
    elif args.no_require_gate:
        gate_summary = {"uri": None, "PASS": None, "note": "G4 judge gate skipped (--no-require-gate)"}
    else:
        raise SystemExit(f"{args.dataset}: --gate-json is required (the G4 image judge verdict); "
                         "--no-require-gate to build without it")

    pool = None
    pool_sha = ""
    if args.pool:
        pool_bytes = read_uri_bytes(args.pool)
        pool = P.load_pool_json(json.loads(pool_bytes.decode("utf-8")))
        pool_sha = pool.sha256()
        if not isinstance(pool, P.ImagePool):
            raise SystemExit(f"{args.pool}: not an image pool")
        if pool.dataset_id != args.dataset:
            raise SystemExit(f"{args.pool}: pool of {pool.dataset_id}, not {args.dataset}")
    elif not args.no_verify_cand_id:
        raise SystemExit("--pool is required (candidate sha256 verification); --no-verify-cand-id to build blind")

    side_bytes = read_uri_bytes(args.sidecar)
    side_sha = hashlib.sha256(side_bytes).hexdigest()
    if args.sidecar_complete:
        comp = json.loads(read_uri_bytes(args.sidecar_complete).decode("utf-8"))
        if comp.get("dataset_id") != args.dataset or comp["sidecar"]["sha256"] != side_sha:
            raise SystemExit(f"{args.sidecar_complete}: does not certify this side-car")

    k = int(args.k)
    use: dict[int, list[str]] = {}
    scores: dict[int, list[float]] = {}
    needed: dict[str, tuple[int, int]] = {}
    n_lines = n_refs = 0
    for lineno, line in enumerate(side_bytes.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        obj = json.loads(line)
        problems = N.validate_mined_entry(N.MinedEntry.from_json(obj))
        if problems:
            raise SystemExit(f"side-car line {lineno}: {'; '.join(problems)}")
        rk = int(obj["record_key"])
        if rk in use:
            raise SystemExit(f"side-car line {lineno}: duplicate record_key {rk}")
        refs = list(obj.get("neg_image_refs") or ())[:k]
        ids = list(obj.get("neg_image_ids") or ())[:k]
        sc = [float(x) for x in (obj.get("neg_image_scores") or ())][:k]
        n_lines += 1
        if not refs:
            continue
        if pool is not None and len(ids) != len(refs):
            raise SystemExit(f"side-car line {lineno}: {len(refs)} refs but {len(ids)} neg_image_ids")
        keys: list[str] = []
        for j, ref in enumerate(refs):
            uri, ordinal = parse_ref(ref)
            if uri not in uri_index:
                raise SystemExit(f"side-car line {lineno}: {uri} is not a shard of the current build")
            shard_idx = uri_index[uri]
            if pool is not None:
                pj = int(ids[j])
                if pool.owner_shard[pj] != shard_idx or pool.owner_ordinal[pj] != ordinal:
                    raise SystemExit(f"side-car line {lineno}: ref {ref} != pool owner of candidate {pj} "
                                     f"({shard_uris[pool.owner_shard[pj]]}#{pool.owner_ordinal[pj]})")
                key = pool.ids[pj]
            else:
                key = f"{shard_idx}#{ordinal}"
            prev = needed.get(key)
            if prev is not None and prev != (shard_idx, ordinal):
                raise SystemExit(f"candidate {key} has two owners {prev} and {(shard_idx, ordinal)}")
            needed[key] = (shard_idx, ordinal)
            keys.append(key)
            n_refs += 1
        use[rk] = keys
        if sc:
            scores[rk] = sc[:len(keys)]

    plan = {
        "schema": TOOL_VERSION, "dataset_id": args.dataset, "created_at": C.now_iso(),
        "registry": args.registry, "registry_hash": registry_hash(mod.REGISTRY, mod.INSTRUCTIONS),
        "ds_dir": ds_dir, "tree_root": tree_root, "category": spec.category,
        "modality_sig": spec.modality_sig,
        "src_build": src_build, "src_manifest": base, "src_shards": shard_uris,
        "out_build": out_build, "out_dir": out_dir, "out_manifest": L.manifest_uri(out_dir),
        "k": k, "replace_existing": bool(args.replace_existing), "keep_existing": not args.replace_existing,
        "sidecar": {"uri": args.sidecar, "sha256": side_sha, "rows": n_lines, "rows_with_refs": len(use),
                    "refs": n_refs, "complete": args.sidecar_complete or None},
        "pool": {"uri": args.pool or None, "sha256": pool_sha, "size": len(pool) if pool else 0},
        "gate": gate_summary, "teacher_id": TEACHER_ID, "mining_version": MINING_VERSION,
        "card_rows": (card.get("physical") or {}).get("rows"),
        "verify_cand_id": pool is not None, "hashes": args.hashes,
        "needed": {key: list(v) for key, v in needed.items()},
        "use": {str(rk): v for rk, v in use.items()},
        "scores": {str(rk): v for rk, v in scores.items()},
    }
    log(f"{args.dataset}: build {src_build} -> {out_build}, {len(shard_uris)} shards, side-car {n_lines} rows "
        f"({len(use)} with refs, {n_refs} refs -> {len(needed)} distinct candidate images), k={k}, "
        f"{'keep' if plan['keep_existing'] else 'replace'} existing negatives")
    return plan


# ----------------------------------------------------------------------------- collect
def collect(plan: Mapping, work: str) -> dict:
    """Extract every needed candidate image into ``work/blobs.bin`` (index ``work/blobs.json``)."""
    bin_path, idx_path = os.path.join(work, "blobs.bin"), os.path.join(work, "blobs.json")
    if os.path.exists(idx_path):
        idx = json.load(open(idx_path, encoding="utf-8"))
        if idx.get("keys_sha256") == _keys_digest(plan["needed"]):
            log(f"collect: {len(idx['index'])} images already in {bin_path} ({idx['bytes'] / 1e6:.0f} MB)")
            return idx
        raise SystemExit(f"{idx_path} was built for a different plan; delete it to rebuild")

    by_shard: dict[int, list[tuple[int, str]]] = {}
    for key, (shard_idx, ordinal) in plan["needed"].items():
        by_shard.setdefault(int(shard_idx), []).append((int(ordinal), key))
    index: dict[str, list[int]] = {}
    total = 0
    t0 = time.time()
    with open(bin_path + ".tmp", "wb") as out:
        for shard_idx in sorted(by_shard):
            wanted = dict(by_shard[shard_idx])                  # ordinal -> key
            uri = plan["src_shards"][shard_idx]
            src = G.Source()
            handle = src.open(uri)
            got = 0
            read_to_end = True
            try:
                for o, _off, payload in S.iter_frames(handle[0], verify="full"):
                    if o not in wanted:
                        continue
                    rec = R.decode_example(payload, strict=True)
                    data = bytes(rec.target_image)
                    if not data:
                        raise SystemExit(f"{uri}#{o}: no target image (candidate {wanted[o]})")
                    key = wanted[o]
                    if plan["verify_cand_id"]:
                        cid = P.image_cand_id(data)
                        if cid != key:
                            raise SystemExit(f"{uri}#{o}: image sha256 {cid[:16]} != pool candidate {key[:16]}")
                    index[key] = [out.tell(), len(data)]
                    out.write(data)
                    total += len(data)
                    got += 1
                    if got == len(wanted):
                        read_to_end = False      # never finish() a stream we stopped early: gcloud is still
                        break                    # sending and finish() would block for its 120 s timeout
                if read_to_end:
                    failure = src.finish(handle)
                    if failure is not None:
                        raise SystemExit(f"{uri}: read failed: {failure}")
            finally:
                src.close(handle)
            if got != len(wanted):
                raise SystemExit(f"{uri}: found {got} of {len(wanted)} candidate ordinals")
            log(f"collect: shard {shard_idx:02d} -> {got} images ({total / 1e6:.0f} MB total)")
    os.replace(bin_path + ".tmp", bin_path)
    idx = {"schema": TOOL_VERSION, "keys_sha256": _keys_digest(plan["needed"]), "index": index,
           "bytes": total, "images": len(index), "seconds": round(time.time() - t0, 1)}
    with open(idx_path, "w", encoding="utf-8") as fh:
        json.dump(idx, fh)
    log(f"collect: {len(index)} images, {total / 1e6:.0f} MB in {idx['seconds']}s -> {bin_path}")
    return idx


def _keys_digest(needed: Mapping[str, Sequence[int]]) -> str:
    h = hashlib.sha256()
    for key in sorted(needed):
        h.update(f"{key}:{needed[key][0]}:{needed[key][1]}\n".encode())
    return h.hexdigest()


# ----------------------------------------------------------------------------- write
class Blobs:
    def __init__(self, work: str):
        idx = json.load(open(os.path.join(work, "blobs.json"), encoding="utf-8"))
        self.index = {k: (int(v[0]), int(v[1])) for k, v in idx["index"].items()}
        self.fh = open(os.path.join(work, "blobs.bin"), "rb")

    def get(self, key: str) -> bytes:
        off, ln = self.index[key]
        self.fh.seek(off)
        data = self.fh.read(ln)
        if len(data) != ln:
            raise SystemExit(f"blob {key}: short read {len(data)} != {ln}")
        return data


def write_shard(plan: Mapping, k: int, work: str, blobs: Blobs, *, commit: bool, verify: str) -> dict:
    uri = plan["src_shards"][k]
    name = uri.rsplit("/", 1)[-1]
    stats_path = os.path.join(work, "stats", f"{name}.json")
    if os.path.exists(stats_path):
        res = json.load(open(stats_path, encoding="utf-8"))
        if res.get("committed") or not commit:
            log(f"shard {k:02d}: done ({res['rows']} rows, +{res['negatives_added']} negatives), skipping")
            return res
    local = os.path.join(work, "out", name)
    use, scores = plan["use"], plan["scores"]
    keep_existing = plan["keep_existing"]
    t0 = time.time()
    rows = added = rows_with = dropped_dup = dropped_pos = dropped_missing = 0
    neg_sum = neg_max = rows_with_neg = 0
    neg_hashes: dict[int, list[str]] = {}
    target_sha: dict[int, str] = {}
    keys: list[int] = []
    src = G.Source()
    handle = src.open(uri)
    try:
        with R.TFRecordShardWriter(local, validate=True, check_keys=True, overwrite=True) as w:
            for o, _off, payload in S.iter_frames(handle[0], verify="full"):
                rec = R.decode_example(payload, strict=True)
                orig_imgs, orig_scores = list(rec.neg_images), list(rec.neg_scores)
                have = {bytes(b) for b in orig_imgs} if keep_existing else set()
                new_imgs = list(orig_imgs) if keep_existing else []
                new_scores: list[float] = []
                entry = use.get(str(rec.record_key))
                if entry:
                    rows_with += 1
                    mined_scores = scores.get(str(rec.record_key)) or []
                    for j, key in enumerate(entry):
                        try:
                            data = blobs.get(key)
                        except KeyError:
                            dropped_missing += 1
                            continue
                        if data == bytes(rec.target_image):
                            dropped_pos += 1
                            continue
                        if data in have:
                            dropped_dup += 1
                            continue
                        have.add(data)
                        new_imgs.append(data)
                        new_scores.append(mined_scores[j] if j < len(mined_scores) else -1.0)
                        added += 1
                rec.neg_images = new_imgs
                if orig_scores:                      # keep the score list aligned when the build wrote one
                    rec.neg_scores = orig_scores + new_scores
                if verify == "full" or (verify == "sample" and o % 97 == 0):
                    rec.neg_images, rec.neg_scores = orig_imgs, orig_scores
                    if R.encode_example(rec) != payload:
                        raise SystemExit(f"{uri}#{o}: record changed in a field other than the negatives")
                    rec.neg_images = new_imgs
                    if orig_scores:
                        rec.neg_scores = orig_scores + new_scores
                w.write(rec)
                neg_sum += len(new_imgs)
                neg_max = max(neg_max, len(new_imgs))
                rows_with_neg += 1 if new_imgs else 0
                keys.append(rec.record_key)
                neg_hashes[o] = [H.sha256_hex(bytes(b)) for b in rec.neg_images]
                target_sha[o] = H.sha256_hex(bytes(rec.target_image)) if rec.target_image else ""
                rows += 1
            out_bytes, out_rows = w.bytes_written, w.records
        failure = src.finish(handle)
        if failure is not None:
            raise SystemExit(f"{uri}: read failed: {failure}")
    finally:
        src.close(handle)

    res = {"k": k, "shard": name, "src": uri, "dst": f"{L.shards_dir(plan['out_dir'])}/{name}",
           "rows": rows, "rows_with_mined": rows_with, "negatives_added": added,
           "dropped": {"equals_positive": dropped_pos, "duplicate": dropped_dup, "not_collected": dropped_missing},
           "neg_images_sum": neg_sum, "neg_images_max": neg_max, "rows_with_neg_images": rows_with_neg,
           "src_bytes": G.describe(uri)["size"], "bytes": out_bytes, "keys_sha256": _seq_digest(keys),
           "verify": verify, "seconds": round(time.time() - t0, 1), "committed": False}
    if out_rows != rows:
        raise SystemExit(f"{uri}: writer counted {out_rows} of {rows} rows")
    res["crc32c"] = G.crc32c_b64_file(local)
    if commit:
        G.put_file(local, res["dst"], overwrite=False)
        if plan["hashes"] != "skip":
            res["hashes_uri"] = _write_hashes(plan, uri, neg_hashes, target_sha)
        res["committed"] = True
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    log(f"shard {k:02d} {name}: {rows} rows, {rows_with} with mined, +{added} negatives, "
        f"{res['src_bytes'] / 1e6:.0f} -> {out_bytes / 1e6:.0f} MB in {res['seconds']}s"
        f"{' [uploaded]' if commit else ' [local only]'}")
    return res


def _seq_digest(keys: Sequence[int]) -> str:
    h = hashlib.sha256()
    for x in keys:
        h.update(f"{x}\n".encode())
    return h.hexdigest()


def _write_hashes(plan: Mapping, src_uri: str, neg_hashes: Mapping[int, Sequence[str]],
                  target_sha: Mapping[int, str]) -> str:
    """The previous build's hash lines with ``ni`` replaced (every other field is a query/target property)."""
    ds = plan["dataset_id"]
    root = plan.get("tree_root") or L.TREE_ROOT
    src_h = L.hashes_uri(ds, src_uri, root=root, build_id=plan["src_build"])
    dst_h = L.hashes_uri(ds, src_uri, root=root, build_id=plan["out_build"])
    if G.exists(dst_h):
        return dst_h
    lines = list(H.decode_lines(G.read_bytes(src_h)))
    seen = set()
    for ln in lines:
        o = int(ln["o"])
        if o not in neg_hashes:
            raise SystemExit(f"{src_h}: ordinal {o} is not in the shard")
        if ln.get("ti", "") != target_sha[o]:
            raise SystemExit(f"{src_h}#{o}: target image hash differs from the shard (hash file does not line up)")
        ln["ni"] = list(neg_hashes[o])
        seen.add(o)
    if seen != set(neg_hashes):
        raise SystemExit(f"{src_h}: covers {len(seen)} of {len(neg_hashes)} shard ordinals")
    G.write_bytes(dst_h, H.encode_lines(lines))
    return dst_h


# ----------------------------------------------------------------------------- finish
def finish(plan: Mapping, shard_stats: Sequence[Mapping], *, commit: bool) -> dict:
    files = [{"uri": s["dst"], "rows": s["rows"], "bytes": s["bytes"], "crc32c": s["crc32c"]}
             for s in sorted(shard_stats, key=lambda s: s["k"])]
    rows = sum(f["rows"] for f in files)
    total = sum(f["bytes"] for f in files)
    added = sum(s["negatives_added"] for s in shard_stats)
    rows_with = sum(s["rows_with_mined"] for s in shard_stats)
    sizes = [f["bytes"] for f in files]
    ds_dir, out_dir = plan["ds_dir"], plan["out_dir"]
    old_card = G.read_json(L.card_uri(ds_dir)) or {}
    old_phys = dict(old_card.get("physical") or {})
    if rows != old_phys.get("rows"):
        raise SystemExit(f"{plan['dataset_id']}: rebuilt {rows} rows, the card says {old_phys.get('rows')}")

    comp = {
        "schema": L.COMPLETE_SCHEMA, "dataset_id": plan["dataset_id"], "mode": "rewritten", "rows": rows,
        "bytes": total, "shards": len(files), "files": files, "manifest": plan["out_manifest"],
        "build_id": plan["out_build"], "finished": C.now_iso(), "builder": TOOL_VERSION,
        "registry_hash_at_build": plan["registry_hash"],
        "previous_build": {"build_id": plan["src_build"], "manifest": plan["src_manifest"],
                           "complete": L.complete_uri(L.build_tree_dir(ds_dir, plan["src_build"])),
                           "check": {"rows": rows, "keys_sha256_per_shard":
                                     {s["shard"]: s["keys_sha256"] for s in sorted(shard_stats, key=lambda s: s["k"])},
                                     "equivalence": "every record re-encoded with its previous-build negatives is "
                                                    "byte-identical to the previous build's payload"}},
        "mined_inline": {
            "tool": TOOL_VERSION, "mining_version": plan["mining_version"], "teacher_id": plan["teacher_id"],
            "sidecar": plan["sidecar"], "pool": plan["pool"], "gate": plan["gate"], "k": plan["k"],
            "kept_existing_negatives": plan["keep_existing"],
            "rows_with_mined_negatives": rows_with, "negatives_added": added,
            "dropped": {key: sum(s["dropped"][key] for s in shard_stats) for key in
                        ("equals_positive", "duplicate", "not_collected")},
            "verified": ["candidate bytes sha256 == pool cand_id" if plan["verify_cand_id"] else
                         "candidate bytes NOT verified (--no-verify-cand-id)",
                         "record re-encoded with the previous negatives == previous payload (byte-identical)",
                         "records.validate_record(check_keys=True) on every written record",
                         f"hash lines: {plan['hashes']} (ni replaced, ti compared with the shard)"]},
    }
    card = json.loads(json.dumps(old_card))
    card["physical"] = {**old_phys, "shards": len(files), "bytes": total, "rows": rows, "rows_exact": True,
                        "build_id": plan["out_build"], "build_dir": out_dir,
                        "manifest": plan["out_manifest"], "complete": L.complete_uri(out_dir),
                        "shard_bytes": {"min": min(sizes), "max": max(sizes), "mean": round(total / len(sizes))},
                        "shard_rows": {"min": min(f["rows"] for f in files), "max": max(f["rows"] for f in files)}}
    superseded = list(card.get("superseded_builds") or [])
    if not any(s.get("build_id") == plan["src_build"] for s in superseded):
        superseded.append({"build_id": plan["src_build"], "mode": "rewritten", "manifest": plan["src_manifest"],
                           "complete": L.complete_uri(L.build_tree_dir(ds_dir, plan["src_build"])),
                           "rows": old_phys.get("rows"), "status_then": old_card.get("status"),
                           "superseded_at": C.now_iso(),
                           "reason": f"mined image negatives written inline (k={plan['k']}, {TOOL_VERSION})",
                           "objects": "kept (no deletes); never read by the registry or the loader"})
    card["superseded_builds"] = superseded
    card.setdefault("provenance", {})["rebuild_of"] = {
        "build_id": plan["src_build"], "reason": "P0-b: mined image hard negatives materialised into the shards",
        "tool": f"src/openembed/mining/{os.path.basename(__file__)}"}
    neg = card.setdefault("negatives", {})
    neg["per_row"] = {**(neg.get("per_row") or {}),
                      "neg_images_mean": round(sum(s["neg_images_sum"] for s in shard_stats) / rows, 4),
                      "neg_images_max": max(s["neg_images_max"] for s in shard_stats),
                      "rows_with_neg_images": sum(s["rows_with_neg_images"] for s in shard_stats),
                      "rows_with_mined_negatives": rows_with}
    neg["mined_inline"] = comp["mined_inline"]
    eq = (card.setdefault("results", {}).setdefault("equivalence", {}))
    eq["scope"] = (f"{plan['out_build']}: the {plan['src_build']} payload is reproduced byte for byte after removing "
                   f"the mined image negatives (every record); the {plan['src_build']} gate result below is the "
                   "adapter-equivalence gate of that build")

    manifest_text = "".join(f"{f['uri']}\n" for f in files)
    if commit:
        G.write_text(plan["out_manifest"], manifest_text)
        G.write_json(L.complete_uri(out_dir), comp)
        G.write_json(L.card_uri(ds_dir), card, overwrite=True)
        log(f"finish: wrote {plan['out_manifest']}, _COMPLETE.json and updated the card")
    else:
        log(f"finish: DRY RUN, would write {plan['out_manifest']} ({len(files)} shards, {rows} rows, "
            f"{total / 1e9:.2f} GB) and point the card at {plan['out_build']}")
    return {"complete": comp, "card": card, "manifest": manifest_text}


# ----------------------------------------------------------------------------- main
def _args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--sidecar", required=True, help="sidecar.jsonl with neg_image_refs (gs:// or local)")
    ap.add_argument("--sidecar-complete", default="", help="_COMPLETE.json certifying the side-car's sha256")
    ap.add_argument("--pool", default="", help="pool.json of the image pool (candidate sha256 verification)")
    ap.add_argument("--gate-json", default="", help="judge_images.py output; its summary.gate.PASS must be true")
    ap.add_argument("--no-require-gate", action="store_true")
    ap.add_argument("--no-verify-cand-id", action="store_true")
    ap.add_argument("--k", type=int, default=3, help="mined negatives per row (side-car order, hardest first)")
    ap.add_argument("--replace-existing", action="store_true", help="drop the build's own negatives (default: keep)")
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--build-id", default="", help="output build id (default: the next one)")
    ap.add_argument("--work", default="", help="working directory (default ~/inline/<slug>)")
    ap.add_argument("--shards", default="", help="only these shard indices (e.g. 0,1,2 or 0-7)")
    ap.add_argument("--stage", default="all", choices=("plan", "collect", "write", "finish", "all"))
    ap.add_argument("--verify", default="full", choices=("full", "sample", "none"))
    ap.add_argument("--hashes", default="patch", choices=("patch", "skip"))
    ap.add_argument("--commit", action="store_true", help="upload; without it nothing leaves the work directory")
    return ap.parse_args(argv)


def _shard_list(arg: str, n: int) -> list[int]:
    if not arg:
        return list(range(n))
    out: list[int] = []
    for part in arg.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    bad = [i for i in out if not 0 <= i < n]
    if bad:
        raise SystemExit(f"shard indices out of range: {bad}")
    return sorted(set(out))


def main(argv=None) -> int:
    args = _args(argv)
    work = os.path.expanduser(args.work or f"~/inline/{L.slug(args.dataset)}")
    os.makedirs(os.path.join(work, "out"), exist_ok=True)
    os.makedirs(os.path.join(work, "stats"), exist_ok=True)
    plan_path = os.path.join(work, "plan.json")

    if args.stage in ("plan", "all") or not os.path.exists(plan_path):
        plan = make_plan(args)
        with open(plan_path, "w", encoding="utf-8") as fh:
            json.dump(plan, fh)
    else:
        plan = json.load(open(plan_path, encoding="utf-8"))
        log(f"{plan['dataset_id']}: plan.json reused ({plan['src_build']} -> {plan['out_build']})")
    if args.stage == "plan":
        return 0

    todo = _shard_list(args.shards, len(plan["src_shards"]))
    if args.stage != "finish":
        collect(plan, work)
        if args.stage == "collect":
            return 0
        blobs = Blobs(work)
        for k in todo:
            write_shard(plan, k, work, blobs, commit=args.commit, verify=args.verify)
        if args.stage == "write" or len(todo) != len(plan["src_shards"]):
            log(f"wrote {len(todo)} of {len(plan['src_shards'])} shards; run --stage finish when all are done")
            return 0

    all_stats = []
    for k in range(len(plan["src_shards"])):
        name = plan["src_shards"][k].rsplit("/", 1)[-1]
        p = os.path.join(work, "stats", f"{name}.json")
        if not os.path.exists(p):
            raise SystemExit(f"shard {k} has no stats file ({p}); run the write stage for it first")
        all_stats.append(json.load(open(p, encoding="utf-8")))
    if args.commit and not all(s.get("committed") for s in all_stats):
        raise SystemExit("not every shard was uploaded; re-run the write stage with --commit")
    out = finish(plan, all_stats, commit=args.commit)
    rows = out["complete"]["rows"]
    mi = out["complete"]["mined_inline"]
    log(f"DONE {plan['dataset_id']} {plan['out_build']}: {rows} rows, {mi['negatives_added']} negatives added to "
        f"{mi['rows_with_mined_negatives']} rows ({mi['rows_with_mined_negatives'] / rows:.1%})")
    log(f"registry: build_ids[{plan['dataset_id']!r}] = {plan['out_build']!r}, neg_primary='neg_images', "
        f"k_train_image={plan['k'] + (1 if plan['keep_existing'] else 0)} at most")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
