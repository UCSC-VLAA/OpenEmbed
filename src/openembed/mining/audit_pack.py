#!/usr/bin/env python3
"""G4 audit packs: sampled (query, mined negative) pairs with images, built per host from its own shards.

    python -m openembed.mining.audit_pack --host-index K --n-hosts N --datasets ... --out-root gs://.../mining \\
        --data-root gs://.../mining/data --local ~/mining_work [--per-host 80]

Waits for ``sidecars/<ds>/_DONE.json``, joins this host's records (local shards fetched by encode_host)
with their side-car entries and writes ``audit/<ds>/pack-h<K>-of-<N>.jsonl``: one line per sampled record
with the query image (base64 of the stored bytes), question, positive, ONE negative sampled uniformly
among the first ``k_train`` (7) filtered negatives (what training would ship), an unrelated control
candidate (random pool text outside the raw top-100) and the record's scores. ``judge.py`` (GPU host)
merges the packs, takes 500 pairs per dataset and adds the known-answer controls.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import negatives as N  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.mining import gcsio as G  # noqa: E402
from openembed.mining.encode_host import fetch_shards  # noqa: E402
from openembed.mining.pools import Pool, is_image_kind, load_pool_json, read_shard  # noqa: E402

K_TRAIN = 7
K_TRAIN_IMAGE = 3


def image_pack(ds: str, *, out_root: str, data_root: str, local: str, per_pack: int, seed: int, pool) -> str:
    """P0-b audit pack for an image-candidate dataset, built by ONE host over ALL shards (a negative's bytes live in
    the owner record, which may sit in any shard). One line per sampled row: query text (+ query image for composed
    retrieval), the positive image, ONE negative sampled uniformly among the first ``K_TRAIN_IMAGE`` filtered
    negatives (what training would ship), and a known-unrelated control image (outside the raw top-100)."""
    ldir = os.path.join(local, "audit", ds.replace("/", "__"))
    os.makedirs(ldir, exist_ok=True)
    side_path = os.path.join(ldir, "sidecar.jsonl")
    if not os.path.exists(side_path):
        G.cp(f"{out_root}/sidecars/{ds}/sidecar.jsonl", side_path + ".tmp")
        os.replace(side_path + ".tmp", side_path)
    entries = {}
    with open(side_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                o = json.loads(line)
                entries[int(o["record_key"])] = o
    rng = np.random.default_rng([seed, N.dataset_seed_int(ds) % (2 ** 31)])
    shards = fetch_shards(data_root, ds, local, 0, 1)                       # every shard
    rows, by_pos = [], {}
    for i, _, path in shards:
        for qrow, rec in read_shard(ds, path, i, verify="length", kind="images"):
            by_pos[(i, qrow.ordinal)] = rec.target_image
            o = entries.get(qrow.record_key)
            if o is not None and o.get("neg_image_ids"):
                rows.append((qrow, rec, o))
    pick = rng.permutation(len(rows))[:per_pack]
    b64 = lambda b: base64.b64encode(b).decode("ascii")  # noqa: E731
    lines = []
    for j in pick.tolist():
        qrow, rec, o = rows[j]
        kk = min(K_TRAIN_IMAGE, len(o["neg_image_ids"]))
        r = int(rng.integers(kk))
        nid = int(o["neg_image_ids"][r])
        top = set(int(t) for t in o["top_ids"])
        cand = [c for c in range(len(pool)) if c not in top and c != int(o["pos_idx"])]
        uid = int(rng.choice(cand)) if cand else None
        owner = lambda c: by_pos[(pool.owner_shard[c], pool.owner_ordinal[c])]  # noqa: E731
        lines.append(json.dumps({
            "dataset_id": ds, "record_key": qrow.record_key, "modality_sig": rec.modality_sig, "candidate_kind": "image",
            "question": rec.query_text, "query_image_b64": b64(rec.query_image) if rec.query_image else None,
            "positive_b64": b64(rec.target_image), "neg_image_b64": b64(owner(nid)), "neg_id": nid, "neg_rank": r,
            "neg_score": o["neg_image_scores"][r], "pos_score": o["pos_score"], "n_negs": len(o["neg_image_ids"]),
            "neg_same_image": nid in set(o.get("same_image_ids", [])),
            "unrelated_b64": b64(owner(uid)) if uid is not None else None}, ensure_ascii=False))
    path = os.path.join(ldir, "pack-images.jsonl")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    uri = f"{out_root}/audit/{ds}/pack-images.jsonl"
    G.cp(path, uri)
    log(f"{ds}: {len(lines)} image audit rows from {len(rows)} candidates -> {uri}")
    return uri


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--host-index", type=int, required=True)
    ap.add_argument("--n-hosts", type=int, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--local", required=True)
    ap.add_argument("--per-host", type=int, default=80, help="records sampled per dataset on this host")
    ap.add_argument("--seed", type=int, default=20260916)
    args = ap.parse_args(argv)
    k, n = args.host_index, args.n_hosts
    for ds in args.datasets:
        uri = f"{args.out_root}/audit/{ds}/pack-h{k}-of-{n}.jsonl"
        if G.exists(uri):
            log(f"{ds}: pack exists, skipping")
            continue
        G.wait_for([f"{args.out_root}/sidecars/{ds}/_DONE.json"], log=log)
        pool_obj = G.read_json(f"{args.out_root}/pools/{ds}/pool.json")
        if is_image_kind(pool_obj.get("kind", "")):
            if k != 0:
                log(f"{ds}: image-candidate pack is built by host 0 only")
                continue
            if G.exists(f"{args.out_root}/audit/{ds}/pack-images.jsonl"):
                log(f"{ds}: image pack exists, skipping")
                continue
            image_pack(ds, out_root=args.out_root, data_root=args.data_root, local=args.local,
                       per_pack=args.per_host * n, seed=args.seed, pool=load_pool_json(pool_obj))
            continue
        ldir = os.path.join(args.local, "audit", ds.replace("/", "__"))
        os.makedirs(ldir, exist_ok=True)
        side_path = os.path.join(ldir, "sidecar.jsonl")
        if not os.path.exists(side_path):
            G.cp(f"{args.out_root}/sidecars/{ds}/sidecar.jsonl", side_path + ".tmp")
            os.replace(side_path + ".tmp", side_path)
        pool = Pool.from_json(G.read_json(f"{args.out_root}/pools/{ds}/pool.json"))
        entries = {}
        with open(side_path, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    o = json.loads(line)
                    entries[int(o["record_key"])] = o
        rng = np.random.default_rng([args.seed, k, N.dataset_seed_int(ds) % (2 ** 31)])
        shards = fetch_shards(args.data_root, ds, args.local, k, n)
        rows = []
        for i, _, path in shards:
            for qrow, rec in read_shard(ds, path, i, verify="length"):
                o = entries.get(qrow.record_key)
                if o is not None and o["neg_texts"]:
                    rows.append((qrow, rec, o))
        pick = rng.permutation(len(rows))[: args.per_host]
        lines = []
        for j in pick.tolist():
            qrow, rec, o = rows[j]
            kk = min(K_TRAIN, len(o["neg_texts"]))
            r = int(rng.integers(kk))
            # known-unrelated control: a candidate outside the raw top-100; for pools the top list covers
            # entirely (label sets), one of the lowest-ranked third of the raw top (least similar labels)
            top = set(o["top_ids"])
            cand = [c for c in range(len(pool)) if c not in top and c != o["pos_idx"]]
            if not cand:
                tail = [c for c in o["top_ids"][max(1, (2 * len(o["top_ids"])) // 3):] if c != o["pos_idx"]]
                cand = tail
            unrelated = pool.texts[int(rng.choice(cand))] if cand else None
            lines.append(json.dumps({
                "dataset_id": ds, "record_key": qrow.record_key, "modality_sig": rec.modality_sig,
                "question": rec.query_text, "positive": rec.target_text, "neg_text": o["neg_texts"][r], "neg_rank": r,
                "neg_score": o["neg_text_scores"][r], "pos_score": o["pos_score"], "n_negs": len(o["neg_texts"]),
                "neg_same_image": int(pool.index.get(R.normalize_text(o["neg_texts"][r]), -1)) in set(o.get("same_image_ids", [])),
                "unrelated": unrelated, "image_b64": base64.b64encode(rec.query_image).decode("ascii")}, ensure_ascii=False))
        path = os.path.join(ldir, f"pack-h{k}-of-{n}.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        G.cp(path, uri)
        log(f"{ds}: {len(lines)} audit rows from {len(rows)} candidates -> {uri}")
    log("AUDIT_PACK_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
