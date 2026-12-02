#!/usr/bin/env python3
"""Rebuild G4 audit packs from a re-filtered side-car, reusing the images of the original packs.

    python -m openembed.mining.repack --packs <dir>/pack-h*.jsonl --sidecar new.jsonl --pool pool.json \\
        --dataset mmeb/ChartQA --out new_pack.jsonl

The first audit packs (``openembed.mining.audit_pack``) sampled records on the TPU hosts, where the shards
were local, and stored the query image inline. A re-filter changes only WHICH negative a record ships,
so the same sampled records can be re-judged without touching a shard again: keep each pack row's
image / question / positive / unrelated control and replace ``neg_text`` with one of the record's NEW
negatives (uniform among the first ``k_train``, the same rule audit_pack used). Rows whose record has
no negative left after the re-filter are dropped, which is the honest thing to judge: those rows ship
no mined negative. Sampling happened before filtering and is independent of it, so the survivors stay
an unbiased sample of the records that do ship one.

Standard library + numpy only (runs on a laptop; no TensorFlow, no GCS).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

K_TRAIN = 7


def rebuild(pack_globs, sidecar_path: str, pool_path: str, dataset_id: str, out_path: str,
            k_train: int = K_TRAIN, seed: int = 20260916) -> dict:
    pool = json.load(open(pool_path, encoding="utf-8"))
    texts = pool["texts"]
    index = {t: i for i, t in enumerate(texts)}
    entries: dict[int, dict] = {}
    with open(sidecar_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                o = json.loads(line)
                entries[int(o["record_key"])] = o
    files = sorted(f for g in pack_globs for f in glob.glob(g))
    if not files:
        raise SystemExit(f"no pack files matched {pack_globs}")
    rng = np.random.default_rng(seed)
    out, stats = [], {"pack_rows": 0, "no_entry": 0, "no_negatives": 0, "written": 0, "same_neg_as_before": 0}
    for f in files:
        for line in open(f, encoding="utf-8"):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("dataset_id") != dataset_id:
                continue
            stats["pack_rows"] += 1
            e = entries.get(int(row["record_key"]))
            if e is None:
                stats["no_entry"] += 1
                continue
            negs, scores = e["neg_texts"], e["neg_text_scores"]
            if not negs:
                stats["no_negatives"] += 1
                continue
            r = int(rng.integers(min(k_train, len(negs))))
            same_img = set(int(x) for x in e.get("same_image_ids", ()))
            new = dict(row)
            new["neg_text"] = negs[r]
            new["neg_rank"] = r
            new["neg_score"] = scores[r]
            new["n_negs"] = len(negs)
            new["neg_same_image"] = index.get(negs[r], -1) in same_img
            new["refiltered"] = True
            stats["same_neg_as_before"] += int(negs[r] == row.get("neg_text"))
            out.append(json.dumps(new, ensure_ascii=False))
            stats["written"] += 1
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + ("\n" if out else ""))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", nargs="+", required=True)
    ap.add_argument("--sidecar", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--k-train", type=int, default=K_TRAIN)
    ap.add_argument("--seed", type=int, default=20260916)
    args = ap.parse_args(argv)
    st = rebuild(args.packs, args.sidecar, args.pool, args.dataset, args.out, args.k_train, args.seed)
    print(f"[repack] {args.dataset}: {st['written']} rows "
          f"(from {st['pack_rows']}; {st['no_negatives']} dropped: no negative left, {st['no_entry']} no entry; "
          f"{st['same_neg_as_before']} kept the same negative) -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
