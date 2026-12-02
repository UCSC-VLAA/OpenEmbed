#!/usr/bin/env python3
"""Per-host embedding job for text-candidate mining (P0-a). Runs ON an east5 TPU host, one process per host.

    TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3 \\
    python -m openembed.mining.encode_host --host-index K --n-hosts N --datasets mmeb/OK-VQA ... \\
        --data-root gs://.../mining/data --out-root gs://.../mining --local ~/mining_work \\
        --hf-dir ~/models/Qwen3-VL-Embedding-8B --flax-dir ~/models/Qwen3-VL-Embedding-8B-flax \\
        --canary ~/models/Qwen3-VL-Embedding-8B-flax/gates/hf_ref.npz --embedder-file ~/t8b/official/models/qwen3_vl_embedding.py

Work split: shard ``i`` of a dataset manifest belongs to host ``i % N`` (tree shards are equal-sized after
the build's global shuffle); pool candidate ``j`` is encoded by host ``j % N``. Stages, every output
written to GCS as soon as it exists, idempotent through GCS markers:

  A  for every dataset: fetch this host's shards, read the RecordV2 rows, upload the pool part
     ``pools/<ds>/part-h<K>-of-<N>.json`` (skipped when present; rows are always re-read: they feed C).
  B  teacher session + canary (``canary/h<K>-of-<N>.json``; the job stops on FAIL).
  C  per dataset (skipped when ``embeddings/<ds>/_DONE-h<K>-of-<N>.json`` exists): wait for all N pool
     parts, merge deterministically (host 0 publishes ``pools/<ds>/pool.json``; other hosts verify the sha256),
     encode this host's pool slice -> ``embeddings/<ds>/pool-h<K>-of-<N>.npz``, encode this host's queries ->
     ``embeddings/<ds>/query-h<K>-of-<N>.npz``, then the ``_DONE`` marker with statistics.
  D  ``hosts/h<K>-of-<N>_DONE.json``.

Teacher contract (official Qwen3-VL-Embedding): query = registry instruction in the system message
(embedder appends '.' when needed) + user turn = image then text; candidates = text with the default
instruction "Represent the user's input."; pooled token <|endoftext|>; images 4,096..1,843,200 pixels.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import negatives as N  # noqa: E402
from openembed.mining import MINING_VERSION, TEACHER_ID  # noqa: E402
from openembed.mining import gcsio as G  # noqa: E402
from openembed.mining.pools import (P0A_DATASETS, P0B_DATASETS, P1_DATASETS, ImagePool, ImagePoolPart, Pool, PoolPart,  # noqa: E402
                               is_image_kind, read_shard)
from openembed.registry import load_registry_module, registry_hash  # noqa: E402

LOG_PATH = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a") as fh:
            fh.write(line + "\n")


def part_uri(out_root, ds, k, n):
    return f"{out_root}/pools/{ds}/part-h{k}-of-{n}.json"


def done_uri(out_root, ds, k, n):
    return f"{out_root}/embeddings/{ds}/_DONE-h{k}-of-{n}.json"


def dhash_hex(data: bytes) -> str:
    """256-bit dHash of an encoded image (``contamination.hashing``), ``""`` when it does not decode."""
    from openembed.contamination.hashing import image_signature
    sig = image_signature(data)
    return sig.dhash.hex() if sig.ok else ""


def fetch_shards(data_root: str, ds: str, local: str, host: int, n_hosts: int) -> list[tuple[int, str, str]]:
    """This host's shards of ``ds`` as ``(manifest_index, uri, local_path)`` (downloaded when missing)."""
    manifest = [ln.strip() for ln in G.cat_text(f"{data_root}/{ds}/manifest.txt").splitlines()
                if ln.strip() and not ln.startswith("#")]
    out = []
    for i, src in enumerate(manifest):
        if i % n_hosts != host:
            continue
        base = os.path.basename(src)
        uri = f"{data_root}/{ds}/shards/{base}"       # east5 copy of the canonical shard (same basename)
        path = os.path.join(local, ds.replace("/", "__"), "shards", base)
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            G.cp(uri, path + ".tmp")
            os.replace(path + ".tmp", path)
        out.append((i, uri, path))
    return out


def main(argv=None) -> int:
    global LOG_PATH
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host-index", type=int, required=True)
    ap.add_argument("--n-hosts", type=int, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--flax-dir", required=True)
    ap.add_argument("--embedder-file", required=True)
    ap.add_argument("--canary", required=True)
    ap.add_argument("--canary-threshold", type=float, default=0.9999)
    ap.add_argument("--devices", type=int, default=4)
    ap.add_argument("--matmul-precision", default="high")
    ap.add_argument("--prep-workers", type=int, default=32)
    ap.add_argument("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    ap.add_argument("--vocab-dir", default=os.path.join(REPO, "configs", "openembed", "label_vocab"))
    ap.add_argument("--verify", default="length", choices=["full", "length", "none"])
    ap.add_argument("--limit-records", type=int, default=0, help="smoke: cap rows per shard")
    ap.add_argument("--skip-canary", action="store_true")
    args = ap.parse_args(argv)

    k, n = args.host_index, args.n_hosts
    os.makedirs(args.local, exist_ok=True)
    LOG_PATH = os.path.join(args.local, f"encode_h{k}-of-{n}.log")
    module = load_registry_module(args.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    specs = {s.name: s for s in module.REGISTRY}
    inst = dict(module.INSTRUCTIONS)
    kinds = {**P0A_DATASETS, **P1_DATASETS, **P0B_DATASETS}
    for ds in args.datasets:
        if ds not in specs or ds not in kinds:
            raise SystemExit(f"{ds}: not a P0-a/P1 text-candidate or P0-b image-candidate dataset in the registry")
    log(f"encode_host h{k}/{n} datasets={args.datasets} registry {rhash[:16]} mining {MINING_VERSION}")

    # ---------------------------------------------------------------- A: shards, rows, pool parts
    rows_by_ds: dict[str, list] = {}
    for ds in args.datasets:
        t0 = time.time()
        shards = fetch_shards(args.data_root, ds, args.local, k, n)
        image_kind = is_image_kind(kinds[ds])
        part = ImagePoolPart() if image_kind else PoolPart()
        rows = []
        n_undecodable = 0
        for i, uri, path in shards:
            m = 0
            for qrow, rec in read_shard(ds, path, i, verify=args.verify, modality_sig=specs[ds].modality_sig,
                                        kind=kinds[ds]):
                if image_kind:
                    h = dhash_hex(rec.target_image)
                    n_undecodable += not h
                    part.add(qrow.target_norm, i, qrow.ordinal, h)
                    rows.append((qrow, rec.query_image, rec.query_text, rec.target_image))
                else:
                    part.add(rec.target_text, qrow.target_norm)
                    rows.append((qrow, rec.query_image, rec.query_text))
                m += 1
                if args.limit_records and m >= args.limit_records:
                    break
        rows_by_ds[ds] = rows
        puri = part_uri(args.out_root, ds, k, n)
        if not G.exists(puri):
            G.put_json(puri, part.to_json())
        n_distinct = len(part.owner) if image_kind else len(part.texts)
        log(f"A {ds}: {len(shards)} shard(s) -> {len(rows)} rows, {n_distinct} distinct targets"
            + (f", {n_undecodable} target images without dHash" if image_kind else "") + f" ({time.time() - t0:.0f}s)")

    # ---------------------------------------------------------------- B: teacher + canary
    from openembed.mining.teacher import BucketQueue, TeacherSession, canary, make_prep_pool, preprocess_stream
    prep_pool = make_prep_pool(args.embedder_file, args.hf_dir, workers=args.prep_workers)
    session = TeacherSession(args.hf_dir, args.flax_dir, devices=args.devices, matmul_precision=args.matmul_precision,
                             log=log)
    if not args.skip_canary:
        can = canary(session, args.canary, threshold=args.canary_threshold, log=log)
        G.put_json(f"{args.out_root}/canary/h{k}-of-{n}.json", can)
        if not can["PASS"]:
            log("CANARY FAILED: stopping (no mining with an unverified teacher)")
            return 3

    # ---------------------------------------------------------------- C: per dataset
    def encode_items(items, tag):
        """items: list of dict(id, instruction, text, image_bytes) -> (emb by id, bucket by id, errors, overflow)."""
        q = BucketQueue(session)
        emb, buck, errors = {}, {}, {}
        t0 = time.time()
        n_done = 0
        next_report = 2000
        for iid, sample, err in preprocess_stream(items, prep_pool):
            if sample is None:
                errors[iid] = err
                continue
            for meta, e, name in q.add(iid, sample):
                emb[meta], buck[meta] = e, name
                n_done += 1
            if n_done >= next_report:
                log(f"  {tag}: {n_done}/{len(items)} encoded ({time.time() - t0:.0f}s)")
                next_report += 2000
        for meta, e, name in q.flush():
            emb[meta], buck[meta] = e, name
        log(f"  {tag}: {len(emb)} encoded, {len(errors)} preprocess errors, {len(q.overflow)} overflow "
            f"in {time.time() - t0:.0f}s; buckets {dict(collections.Counter(buck.values()))}")
        return emb, buck, errors, list(q.overflow)

    for ds in args.datasets:
        duri = done_uri(args.out_root, ds, k, n)
        if G.exists(duri):
            log(f"C {ds}: _DONE marker exists, skipping")
            continue
        t_ds = time.time()
        spec = specs[ds]
        parts_uris = [part_uri(args.out_root, ds, h, n) for h in range(n)]
        G.wait_for(parts_uris, log=log)
        image_kind = is_image_kind(kinds[ds])
        if image_kind:
            pool = ImagePool.from_parts(ds, [ImagePoolPart.from_json(G.read_json(u)) for u in parts_uris])
        else:
            parts = [PoolPart.from_json(G.read_json(u)) for u in parts_uris]
            if kinds[ds] == "labels":
                vocab = N.LabelVocab.load(os.path.join(args.vocab_dir, ds.replace("/", "__") + ".json"))
                pool = Pool.from_vocab(ds, vocab, parts)
            else:
                pool = Pool.from_parts(ds, parts)
        sha = pool.sha256()
        pool_uri = f"{args.out_root}/pools/{ds}/pool.json"
        if k == 0:
            if not G.exists(pool_uri):
                G.put_json(pool_uri, dict(pool.to_json(), sha256=sha, mining_version=MINING_VERSION))
        else:
            G.wait_for([pool_uri], log=log)
            theirs = G.read_json(pool_uri)
            if theirs.get("sha256") != sha:
                raise SystemExit(f"{ds}: pool sha256 mismatch vs host 0 ({sha[:12]} vs {str(theirs.get('sha256'))[:12]})")
        if image_kind:
            log(f"C {ds}: pool {len(pool)} distinct target images over {pool.rows} rows "
                f"({sum(1 for h in pool.dhash if not h)} without dHash), sha {sha[:12]}")
            # this host encodes the candidates whose owner record lives in one of ITS shards (the bytes are local)
            by_pos = {(qrow.shard, qrow.ordinal): tgt for (qrow, _qi, _qt, tgt) in rows_by_ds[ds]}
            my_idx = [i for i in range(len(pool)) if pool.owner_shard[i] % n == k]
            missing = [i for i in my_idx if (pool.owner_shard[i], pool.owner_ordinal[i]) not in by_pos]
            if missing:
                raise SystemExit(f"{ds}: {len(missing)} owned pool images are not in this host's rows, e.g. "
                                 f"{[(pool.owner_shard[i], pool.owner_ordinal[i]) for i in missing[:3]]}")
            items = [{"id": i, "instruction": None, "text": None,
                      "image_bytes": by_pos[(pool.owner_shard[i], pool.owner_ordinal[i])]} for i in my_idx]
        else:
            log(f"C {ds}: pool {len(pool)} candidates ({pool.kind}; vocab {pool.n_vocab}, extra {pool.n_extra}), sha {sha[:12]}")
            # pool slice (candidates: default instruction)
            my_idx = [i for i in range(len(pool)) if i % n == k]
            items = [{"id": i, "instruction": None, "text": pool.texts[i], "image_bytes": None} for i in my_idx]
        pemb, pbuck, perr, pover = encode_items(items, f"{ds} pool slice ({len(items)})") if items else ({}, {}, {}, [])
        if perr or pover:
            raise SystemExit(f"{ds}: pool candidates failed to encode: errors {list(perr.items())[:3]} overflow {pover[:3]}")
        keep = [i for i in my_idx if i in pemb]
        local_dir = os.path.join(args.local, "out", ds.replace("/", "__"))
        os.makedirs(local_dir, exist_ok=True)
        pfile = os.path.join(local_dir, f"pool-h{k}-of-{n}.npz")
        np.savez(pfile, idx=np.asarray(keep, np.int64),
                 emb=np.stack([pemb[i] for i in keep]).astype(np.float32) if keep else np.zeros((0, 4096), np.float32),
                 bucket=np.asarray([pbuck[i] for i in keep]), pool_sha256=np.asarray(sha))
        G.cp(pfile, f"{args.out_root}/embeddings/{ds}/pool-h{k}-of-{n}.npz")

        # queries: registry instruction (== eval qry_inst for twins) in the system message; image then text
        rows = rows_by_ds[ds]
        instruction = inst[spec.instruction_key]
        q_side = spec.modality_sig.split(">")[0]
        items = []
        missing_pos = 0
        for j, row in enumerate(rows):
            qrow, image, qtext = row[0], row[1], row[2]
            if qrow.target_norm not in pool.index:
                missing_pos += 1
            items.append({"id": j, "instruction": instruction, "text": (qtext if "t" in q_side and qtext else None),
                          "image_bytes": image if "i" in q_side else None})
        # per-row exclusions (image kinds): pool indices of the row's own query image and curated negative images
        e_width = max([len(row[0].exclude_cands) for row in rows] + [0])
        qemb, qbuck, qerr, qover = encode_items(items, f"{ds} queries ({len(items)})")
        keep = [j for j in range(len(rows)) if j in qemb]
        skipped = [{"record_key": rows[j][0].record_key, "reason": qerr.get(j, "overflow")}
                   for j in range(len(rows)) if j not in qemb]
        qfile = os.path.join(local_dir, f"query-h{k}-of-{n}.npz")
        np.savez(qfile,
                 record_key=np.asarray([rows[j][0].record_key for j in keep], np.int64),
                 q_key=np.asarray([rows[j][0].q_key for j in keep], np.int64),
                 group_key=np.asarray([rows[j][0].group_key for j in keep], np.int64),
                 shard=np.asarray([rows[j][0].shard for j in keep], np.int32),
                 ordinal=np.asarray([rows[j][0].ordinal for j in keep], np.int32),
                 pos_idx=np.asarray([pool.index.get(rows[j][0].target_norm, -1) for j in keep], np.int64),
                 excl_idx=np.asarray([[pool.index.get(c, -1) for c in rows[j][0].exclude_cands]
                                      + [-1] * (e_width - len(rows[j][0].exclude_cands)) for j in keep],
                                     np.int64).reshape(len(keep), e_width),
                 emb=np.stack([qemb[j] for j in keep]).astype(np.float32) if keep else np.zeros((0, 4096), np.float32),
                 bucket=np.asarray([qbuck[j] for j in keep]), pool_sha256=np.asarray(sha))
        G.cp(qfile, f"{args.out_root}/embeddings/{ds}/query-h{k}-of-{n}.npz")
        os.remove(pfile)
        os.remove(qfile)
        secs = dict(session.bucket_seconds)
        stats = {"dataset_id": ds, "host_index": k, "n_hosts": n, "rows_read": len(rows), "queries_encoded": len(keep),
                 "skipped": skipped, "positive_not_in_pool": missing_pos, "pool_size": len(pool), "pool_sha256": sha,
                 "pool_slice": len(my_idx), "query_buckets": dict(collections.Counter(qbuck.values())),
                 "pool_buckets": dict(collections.Counter(pbuck.values())),
                 "seconds": round(time.time() - t_ds, 1), "teacher_id": TEACHER_ID, "teacher": session.manifest(),
                 "registry_hash": rhash, "mining_version": MINING_VERSION,
                 "cumulative_bucket_seconds": {b: round(v, 1) for b, v in secs.items()},
                 "cumulative_bucket_rows": dict(session.bucket_rows), "compile_seconds": session.compile_seconds}
        G.put_json(duri, stats)
        log(f"C {ds} DONE: {len(keep)}/{len(rows)} queries, {len(skipped)} skipped, pos-not-in-pool {missing_pos}, "
            f"{time.time() - t_ds:.0f}s")

    # ---------------------------------------------------------------- D
    total = {"host_index": k, "n_hosts": n, "datasets": args.datasets, "teacher": session.manifest(),
             "bucket_seconds": {b: round(v, 1) for b, v in session.bucket_seconds.items()},
             "bucket_rows": dict(session.bucket_rows), "compile_seconds": session.compile_seconds,
             "steps": session.stats["steps"], "rows": session.stats["rows"], "padded_rows": session.stats["padded_rows"],
             "chip_seconds_estimate": round(sum(session.bucket_seconds.values()) * session.n_dev, 1)}
    G.put_json(f"{args.out_root}/hosts/h{k}-of-{n}_DONE.json", total)
    log(f"ALL DONE h{k}/{n}: {total['rows']} rows in {sum(session.bucket_seconds.values()):.0f}s wall on {session.n_dev} chips")
    prep_pool.close()
    prep_pool.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
