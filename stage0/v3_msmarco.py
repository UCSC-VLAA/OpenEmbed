"""STAGE-0 v3 — MS MARCO v2.1 -> text-retrieval rows with judged hard negatives.

MS MARCO is the one source whose hard negatives require no mining at all. Each row is a real
search query with TEN candidate passages that a retrieval system returned, and a human
`is_selected` label on each. The selected passage is the positive; the other nine were
retrieved for this query and judged NOT to answer it, which is the definition of a hard
negative — plausible enough to be retrieved, wrong enough to be rejected.

ANSWER LEAKAGE IS FILTERED, per the standing rule for this family. A rejected passage can
still contain the answer string (the annotator picked a better passage, not the only correct
one). Training on that teaches the model to push away text that answers the query. The
dataset ships the `answers` field, so the check is exact rather than heuristic.

Two smaller guards, both from things that have bitten this project:
  * a negative identical to the positive is dropped — dedup by ANSWER STRING elsewhere in
    the pipeline produced exactly this
  * rows are written only with at least MIN_NEG surviving negatives, so a row never claims
    hard negatives it does not have

~808K queries across 7 shards, ~1.7 GB — small enough to need no streaming gymnastics.
License: MS MARCO non-commercial research; carried on every row.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GCS_ROOT, host_id, upload_atomic  # noqa: E402

REPO = "microsoft/ms_marco"
N_SHARDS = 7
LICENSE = "MS MARCO (non-commercial research)"
K_NEG = 8
MIN_NEG = 2
MAX_PASSAGE = 1200
INSTR = "Find the passage that answers this question: "


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{GCS_ROOT}/v3/text_retrieval_msmarco")
    ap.add_argument("--rows-per-shard", type=int, default=20000)
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
    ap.add_argument("--max-shards", type=int, default=N_SHARDS)
    args = ap.parse_args()

    host, nhosts = host_id()
    import pyarrow.parquet as pq
    import tensorflow as tf

    def _b(v):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))

    def _f(vs):
        return tf.train.Feature(float_list=tf.train.FloatList(value=vs))

    st = collections.Counter()
    buf, shard_i = [], 0

    def flush():
        nonlocal buf, shard_i
        if not buf:
            return
        lp = f"/tmp/msm_{host}_{shard_i:05d}.tfrecord"
        with tf.io.TFRecordWriter(lp) as w:
            for r in buf:
                w.write(r)
        upload_atomic(lp, f"{args.out}/part-h{host:03d}-{shard_i:05d}.tfrecord")
        os.remove(lp)
        shard_i += 1
        buf = []

    mine = [i for i in range(args.max_shards) if i % nhosts == host]
    for idx in mine:
        name = f"v2.1/train-{idx:05d}-of-00007.parquet"
        url = f"https://huggingface.co/datasets/{REPO}/resolve/main/{name}"
        lp = f"/tmp/_msm_{host}.parquet"
        hdr = ["-H", f"Authorization: Bearer {args.token}"] if args.token else []
        r = subprocess.run(["curl", "-sSL", *hdr, "--max-time", "1800", url, "-o", lp],
                           capture_output=True)
        if r.returncode != 0 or not os.path.exists(lp) or os.path.getsize(lp) < 1_000_000:
            st["shard_download_fail"] += 1
            print(f"[msm] FAIL {name}: {r.stderr[-200:]!r}", flush=True)
            continue

        try:
            for rg in range(pq.ParquetFile(lp).num_row_groups):
                for row in pq.ParquetFile(lp).read_row_group(rg).to_pylist():
                    q = (row.get("query") or "").strip()
                    P = row.get("passages") or {}
                    texts = P.get("passage_text") or []
                    sel = P.get("is_selected") or []
                    answers = [norm(a) for a in (row.get("answers") or []) if a]
                    if not q or len(texts) != len(sel):
                        st["malformed"] += 1
                        continue
                    pos_i = [i for i, s in enumerate(sel) if s == 1]
                    if not pos_i:
                        st["no_selected_passage"] += 1
                        continue
                    pos = (texts[pos_i[0]] or "").strip()[:MAX_PASSAGE]
                    if not pos:
                        st["empty_positive"] += 1
                        continue

                    negs = []
                    for i, t in enumerate(texts):
                        if i in pos_i:
                            continue
                        t = (t or "").strip()[:MAX_PASSAGE]
                        if not t or norm(t) == norm(pos):
                            st["neg_equals_pos"] += 1
                            continue
                        # ANSWER LEAKAGE: a rejected passage that still contains the answer
                        # is not a negative, it is an unlabelled positive
                        if any(a and a in norm(t) for a in answers):
                            st["neg_contains_answer_dropped"] += 1
                            continue
                        negs.append(t)
                        if len(negs) >= K_NEG:
                            break
                    if len(negs) < MIN_NEG:
                        st["too_few_negatives"] += 1
                        continue

                    buf.append(tf.train.Example(features=tf.train.Features(feature={
                        "jpg": _b(b""),                     # text-only anchor
                        "query_text": _b((INSTR + q).encode("utf8")),
                        "text": _b(pos.encode("utf8")),
                        "cand_jpg": _b(b""),
                        "neg_text": _b("\x1f".join(negs).encode("utf8")),
                        "teacher_scores": _f([-1.0] * 9),
                        "src": _b(b"retrieval/msmarco_v21"),
                        "license": _b(LICENSE.encode("utf8")),
                    })).SerializeToString())
                    st["rows"] += 1
                    st[f"negs_{len(negs)}"] += 1
                    if len(buf) >= args.rows_per_shard:
                        flush()
        except Exception as e:
            st["parquet_error"] += 1
            print(f"[msm] parquet error {name}: {type(e).__name__}: {e}", flush=True)
        finally:
            if os.path.exists(lp):
                os.remove(lp)
        st["shards_done"] += 1
        print(f"[msm] host {host}: shard {idx} done, {st['rows']:,} rows", flush=True)

    flush()
    print(f"[msm] host {host} DONE rows={st['rows']:,} shards_written={shard_i}", flush=True)
    for k in sorted(st):
        print(f"[msm]   {k:30s} {st[k]:,}", flush=True)


if __name__ == "__main__":
    main()
