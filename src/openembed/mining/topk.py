#!/usr/bin/env python3
"""Scores, raw top-100, filtered negatives and side-cars from the persisted embeddings (CPU, one host).

    python -m openembed.mining.topk --out-root gs://.../mining --data-root gs://.../mining/data --n-hosts N \\
        --datasets mmeb/OK-VQA ... --local ~/mining_work

Per dataset (skipped when ``sidecars/<ds>/_DONE.json`` exists): wait for every host's
``embeddings/<ds>/_DONE-h*-of-N.json``, assemble the pool matrix and all query rows, score every query
against the whole pool (cosine, fp32 embeddings, float64 accumulation), apply ``pools.select_negatives``
(same-query targets excluded, same-image targets flagged, ``s < min(0.95 s_pos, s_pos - 0.01)``, <= 20
negatives hardest first) and write

    sidecars/<ds>/sidecar.jsonl   ``negatives.MinedEntry`` lines (round-trip checked with JsonlMinedSidecar)
    sidecars/<ds>/stats.json      coverage vs the dataset card, pool size, drop rates, pos_rank histogram, ...
    sidecars/<ds>/uncovered.json  record keys without an entry (skipped by the encoder) and why
    topk/<ds>/topk.npz            record_key, pos_idx, pos_score, pos_rank, top_ids [N,100], top_scores [N,100]
    sidecars/<ds>/_DONE.json
"""
from __future__ import annotations

import argparse
import collections
import hashlib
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
from openembed.mining.pools import (FN_MARGIN, FN_RATIO, KEEP_IMAGE, KEEP_TEXT, NEAR_DUP_T, TOP_K, entry_json,  # noqa: E402
                               entry_json_images, is_image_kind, load_pool_json, select_negatives)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fetch(uri: str, local_dir: str) -> str:
    path = os.path.join(local_dir, os.path.basename(uri))
    if not os.path.exists(path):
        G.cp(uri, path + ".tmp")
        os.replace(path + ".tmp", path)
    return path


def mine_dataset(ds: str, *, out_root: str, data_root: str, n_hosts: int, local: str, chunk: int = 1024) -> dict:
    t0 = time.time()
    done_uris = [f"{out_root}/embeddings/{ds}/_DONE-h{h}-of-{n_hosts}.json" for h in range(n_hosts)]
    G.wait_for(done_uris, log=log)
    host_stats = [G.read_json(u) for u in done_uris]
    ldir = os.path.join(local, "topk", ds.replace("/", "__"))
    os.makedirs(ldir, exist_ok=True)
    pool_obj = G.read_json(f"{out_root}/pools/{ds}/pool.json")
    pool = load_pool_json(pool_obj)
    image_kind = is_image_kind(pool.kind)
    keep = KEEP_IMAGE if image_kind else KEEP_TEXT
    k_train = 3 if image_kind else 7
    sha = pool.sha256()
    if pool_obj.get("sha256") != sha:
        raise RuntimeError(f"{ds}: pool.json sha256 does not match its content")
    shard_uris = [ln.strip() for ln in G.cat_text(f"{data_root}/{ds}/manifest.txt").splitlines()
                  if ln.strip() and not ln.startswith("#")]                      # canonical shard uris (side-car refs)
    card = G.read_json(f"{data_root}/{ds}/card.json")
    query_has_image = "i" in str((card.get("task") or {}).get("modality_sig", "")).split(">")[0]

    # ---- pool matrix
    P = len(pool)
    pool_emb = np.zeros((P, 4096), np.float32)
    seen = np.zeros(P, bool)
    for h in range(n_hosts):
        z = np.load(_fetch(f"{out_root}/embeddings/{ds}/pool-h{h}-of-{n_hosts}.npz", ldir))
        if str(z["pool_sha256"]) != sha:
            raise RuntimeError(f"{ds}: pool part of host {h} was encoded for another pool")
        idx = z["idx"].astype(np.int64)
        if idx.size and seen[idx].any():
            raise RuntimeError(f"{ds}: pool candidates encoded twice (host {h})")
        seen[idx] = True
        pool_emb[idx] = z["emb"]
    if not seen.all():
        raise RuntimeError(f"{ds}: {int((~seen).sum())} pool candidates without embeddings")
    norms = np.linalg.norm(pool_emb, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-3):
        raise RuntimeError(f"{ds}: pool embeddings are not unit norm (min {norms.min():.4f} max {norms.max():.4f})")

    # ---- queries
    parts = []
    for h in range(n_hosts):
        z = np.load(_fetch(f"{out_root}/embeddings/{ds}/query-h{h}-of-{n_hosts}.npz", ldir))
        if str(z["pool_sha256"]) != sha:
            raise RuntimeError(f"{ds}: query part of host {h} was encoded for another pool")
        part = {k: z[k] for k in ("record_key", "q_key", "group_key", "shard", "ordinal", "pos_idx", "emb", "bucket")}
        part["excl_idx"] = z["excl_idx"] if "excl_idx" in z.files else np.full((part["record_key"].shape[0], 0), -1, np.int64)
        parts.append(part)
    e_width = max(p["excl_idx"].shape[1] for p in parts)
    for p in parts:                                                 # pad the per-row exclusion lists to one width
        pad = e_width - p["excl_idx"].shape[1]
        if pad:
            p["excl_idx"] = np.concatenate([p["excl_idx"], np.full((p["excl_idx"].shape[0], pad), -1, np.int64)], axis=1)
    Q = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n_q = int(Q["record_key"].shape[0])
    if len(set(Q["record_key"].tolist())) != n_q:
        raise RuntimeError(f"{ds}: duplicate record keys across query parts")
    order = np.lexsort((Q["ordinal"], Q["shard"]))            # deterministic side-car order: shard, ordinal
    Q = {k: v[order] for k, v in Q.items()}
    pos_idx = Q["pos_idx"].astype(np.int64)
    valid = pos_idx >= 0
    uncovered = []
    for hs in host_stats:
        uncovered.extend(hs.get("skipped", []))
    for rk in Q["record_key"][~valid].tolist():
        uncovered.append({"record_key": int(rk), "reason": "positive_not_in_pool"})

    # exclusion sets: targets of records with the same query key (never negatives); same-image targets (flagged)
    by_q: dict[int, set] = collections.defaultdict(set)
    by_g: dict[int, set] = collections.defaultdict(set)
    for qk, gk, pi in zip(Q["q_key"].tolist(), Q["group_key"].tolist(), pos_idx.tolist()):
        if pi >= 0:
            by_q[qk].add(pi)
            by_g[gk].add(pi)

    # ---- scoring
    lines: list[str] = []
    top_ids = np.full((n_q, TOP_K), -1, np.int64)
    top_scores = np.full((n_q, TOP_K), np.nan, np.float32)
    pos_score = np.full(n_q, np.nan, np.float32)
    pos_rank = np.full(n_q, -1, np.int64)
    n_negs = np.zeros(n_q, np.int64)
    c = collections.Counter()
    top1_neg = []
    pool64 = pool_emb.astype(np.float64)
    for s in range(0, n_q, chunk):
        e = s + min(chunk, n_q - s)
        S = Q["emb"][s:e].astype(np.float64) @ pool64.T                      # [b, P]
        for r in range(e - s):
            i = s + r
            pi = int(pos_idx[i])
            if pi < 0:
                continue
            excl = by_q[int(Q["q_key"][i])] - {pi}
            excl |= {int(x) for x in Q["excl_idx"][i].tolist() if x >= 0} - {pi}
            # same-image flags need a source image; text queries all share the empty-image group key
            same_img = (by_g[int(Q["group_key"][i])] - {pi}) if query_has_image else set()
            near = ()
            if image_kind:
                kk = min(TOP_K, S.shape[1])
                raw_top = np.argpartition(-S[r], kk - 1)[:kk] if kk < S.shape[1] else np.arange(S.shape[1])
                near = pool.near_duplicates(pi, raw_top.tolist(), NEAR_DUP_T)
            sel = select_negatives(S[r], pi, excl, same_image=same_img, keep=keep, near_dup=near)
            k = sel.top_ids.shape[0]
            top_ids[i, :k] = sel.top_ids
            top_scores[i, :k] = sel.top_scores
            pos_score[i] = sel.pos_score
            pos_rank[i] = sel.pos_rank
            n_negs[i] = len(sel.neg_ids)
            c["top_entries"] += k
            c["same_query_dropped"] += sel.n_same_query_dropped
            c["fn_dropped"] += sel.n_fn_dropped
            c["same_image_in_top"] += sel.n_same_image_in_top
            c["same_image_kept_as_neg"] += sum(1 for j in sel.neg_ids if j in same_img)
            c["near_dup_dropped"] += sel.n_near_dup_dropped
            c["own_image_excluded"] += sum(1 for x in Q["excl_idx"][i].tolist() if x >= 0 and x != pi)
            if sel.neg_ids:
                top1_neg.append(sel.neg_scores[0])
            if image_kind:
                lines.append(json.dumps(entry_json_images(int(Q["record_key"][i]), sel, pool, shard_uris, pos_idx=pi,
                                                          excluded=sorted(excl)), ensure_ascii=False))
            else:
                lines.append(json.dumps(entry_json(int(Q["record_key"][i]), sel, pool, pos_idx=pi, excluded=sorted(excl)),
                                        ensure_ascii=False))
        if (s // chunk) % 10 == 0:
            log(f"  {ds}: scored {e}/{n_q}")

    # ---- side-car round trip through the loader's reader
    sidecar_path = os.path.join(ldir, "sidecar.jsonl")
    with open(sidecar_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    side = N.JsonlMinedSidecar(path=sidecar_path)
    if len(side) != len(lines):
        raise RuntimeError(f"{ds}: side-car round trip lost rows ({len(side)} != {len(lines)})")
    for rk in Q["record_key"][valid][:1000].tolist():
        ent = side.get(int(rk))
        if ent is None or N.validate_mined_entry(ent):
            raise RuntimeError(f"{ds}: side-car entry for {rk} missing or invalid")
    with open(sidecar_path, "rb") as fh:
        side_bytes = fh.read()

    # ---- stats
    dataset_rows = int(card["physical"]["rows"])
    ps = pos_score[valid]
    pr = pos_rank[valid]
    nn = n_negs[valid]
    stats = {
        "dataset_id": ds, "mining_version": MINING_VERSION, "teacher_id": TEACHER_ID,
        "pool": {"size": P, "kind": pool.kind, "n_vocab": getattr(pool, "n_vocab", 0), "n_extra": getattr(pool, "n_extra", 0),
                 "sha256": sha, "rows_seen_by_pool_parts": pool.rows,
                 "images_without_dhash": (sum(1 for h in pool.dhash if not h) if image_kind else None)},
        "rows": {"dataset_card": dataset_rows, "queries_encoded": n_q, "entries": len(lines),
                 "uncovered": len(uncovered), "coverage": len(lines) / dataset_rows if dataset_rows else 0.0},
        "filter": {"policy": f"top-{TOP_K}; drop positive + same-query targets"
                             + (f" + the row's own images + dHash near-duplicates of the positive (T={NEAR_DUP_T})" if image_kind else "")
                             + f"; keep s < min({FN_RATIO}*s_pos, s_pos-{FN_MARGIN}); store <= {keep}",
                   "near_dup_dropped": c["near_dup_dropped"], "own_image_excluded": c["own_image_excluded"],
                   "k_train": k_train, "candidate_kind": "image" if image_kind else "text",
                   "top_entries": c["top_entries"],
                   "same_query_dropped": c["same_query_dropped"],
                   "same_query_drop_rate": c["same_query_dropped"] / max(c["top_entries"], 1),
                   "fn_dropped": c["fn_dropped"], "fn_drop_rate": c["fn_dropped"] / max(c["top_entries"], 1),
                   "same_image_in_top": c["same_image_in_top"], "same_image_kept_as_neg": c["same_image_kept_as_neg"]},
        "negatives": {"mean": float(nn.mean()) if nn.size else 0.0, "median": float(np.median(nn)) if nn.size else 0.0,
                      "rows_with_0": int((nn == 0).sum()), "rows_with_lt7": int((nn < 7).sum()),
                      "rows_with_lt_k_train": int((nn < k_train).sum()),
                      "rows_with_20": int((nn >= 20).sum()), "rows_with_keep": int((nn >= keep).sum()),
                      "hist": {str(i): int((nn == i).sum()) for i in range(0, keep + 1)},
                      "top1_neg_score_mean": float(np.mean(top1_neg)) if top1_neg else None},
        "positive": {"score_mean": float(ps.mean()) if ps.size else None, "score_p10": float(np.quantile(ps, 0.1)) if ps.size else None,
                     "rank1": float((pr == 1).mean()) if pr.size else None, "rank_le10": float((pr <= 10).mean()) if pr.size else None,
                     "rank_le100": float((pr <= 100).mean()) if pr.size else None, "rank_mean": float(pr.mean()) if pr.size else None},
        "query_buckets": dict(collections.Counter(Q["bucket"].tolist())),
        "hosts": [{"host": hs["host_index"], "rows_read": hs["rows_read"], "queries_encoded": hs["queries_encoded"],
                   "seconds": hs["seconds"], "skipped": len(hs.get("skipped", []))} for hs in host_stats],
        "sidecar": {"sha256": hashlib.sha256(side_bytes).hexdigest(), "bytes": len(side_bytes), "rows": len(lines)},
        "seconds": round(time.time() - t0, 1),
    }
    np.savez(os.path.join(ldir, "topk.npz"), record_key=Q["record_key"], pos_idx=pos_idx, pos_score=pos_score,
             pos_rank=pos_rank, top_ids=top_ids, top_scores=top_scores, pool_sha256=np.asarray(sha))
    with open(os.path.join(ldir, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1, sort_keys=True)
    with open(os.path.join(ldir, "uncovered.json"), "w") as fh:
        json.dump(uncovered, fh, indent=1)
    G.cp(sidecar_path, f"{out_root}/sidecars/{ds}/sidecar.jsonl")
    G.cp(os.path.join(ldir, "stats.json"), f"{out_root}/sidecars/{ds}/stats.json")
    G.cp(os.path.join(ldir, "uncovered.json"), f"{out_root}/sidecars/{ds}/uncovered.json")
    G.cp(os.path.join(ldir, "topk.npz"), f"{out_root}/topk/{ds}/topk.npz")
    G.put_json(f"{out_root}/sidecars/{ds}/_DONE.json", {"dataset_id": ds, "rows": len(lines), "coverage": stats["rows"]["coverage"],
                                                        "sidecar_sha256": stats["sidecar"]["sha256"], "seconds": stats["seconds"]})
    log(f"{ds}: {len(lines)} entries (coverage {stats['rows']['coverage']:.4f}), pool {P}, mean negs {stats['negatives']['mean']:.2f}, "
        f"fn-drop {stats['filter']['fn_drop_rate']:.3f}, same-query-drop {stats['filter']['same_query_drop_rate']:.3f}, "
        f"pos rank1 {stats['positive']['rank1']:.3f} in {stats['seconds']}s")
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--n-hosts", type=int, required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--local", required=True)
    args = ap.parse_args(argv)
    for ds in args.datasets:
        if G.exists(f"{args.out_root}/sidecars/{ds}/_DONE.json"):
            log(f"{ds}: side-car _DONE exists, skipping")
            continue
        mine_dataset(ds, out_root=args.out_root, data_root=args.data_root, n_hosts=args.n_hosts, local=args.local)
    log("TOPK_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
