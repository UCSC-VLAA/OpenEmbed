"""STAGE-0 v3 — text-retrieval top-up, closing the ~1.38M gap left after MS MARCO.

Runs on a TPU host: pure text, no GPU, so it does not queue behind the bidirectional-retrieval
build or ImageNet-21K.

TWO SOURCE SHAPES, one converter:

  * TRIPLET  (`anchor`, `positive`, `negative_1..N`) — negatives are already mined and are
    real BM25/model-retrieved distractors. Used as-is.
  * PAIR     (`anchor`, `positive`) — no negatives ship with these, so they are mined IN
    CORPUS: an inverted index over the positives, scored by idf-weighted rare-term overlap,
    which is BM25's discriminative core. A negative therefore shares salient vocabulary with
    the query and is wrong elsewhere — the same structural definition used for the image
    families, not a random other passage.

ANSWER LEAKAGE IS FILTERED IN BOTH SHAPES. A retrieved-but-unlabelled passage can still
answer the query; training on it teaches the model to push away correct text. On MS MARCO
this filter alone removed 236,323 passages, the single highest-impact check in that build, so
it is applied here rather than assumed unnecessary because a dataset ships "negatives".

A negative identical to the positive is dropped, and a row is written only when at least
MIN_NEG survive — a row never claims negatives it does not have.
"""
from __future__ import annotations

import argparse
import collections
import math
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GCS_ROOT, host_id, upload_atomic  # noqa: E402

HF = "https://huggingface.co/datasets/sentence-transformers"
K_NEG = 8
MIN_NEG = 2
MAX_CHARS = 1200
INSTR = "Find the passage that answers this question: "

# (name, config, files, shape, license)
SOURCES = [
    ("hotpotqa", "triplet-20", 3, "triplet", "CC BY-SA 4.0"),
    # quora-duplicates DROPPED: its `triplet` config ships exactly ONE negative per row,
    # so every row fails MIN_NEG and the smoke produced 0 rows from 101,762 attempts.
    # It is paraphrase data rather than passage retrieval anyway — the right call is to
    # drop the source, not to lower the bar for it.
    ("gooaq", "pair", 2, "pair", "Apache-2.0"),
    ("trivia-qa", "pair", 1, "pair", "Apache-2.0"),
    ("eli5", "pair", 1, "pair", "BSD-3-Clause"),
    ("natural-questions", "pair", 1, "pair", "CC BY-SA 3.0"),
    ("squad", "pair", 1, "pair", "CC BY-SA 4.0"),
    # --- top-up sources, added after the first six landed 1.88M against a 3M target. ---
    # `nfiles` is NOT a knob: it is BOTH the loop bound AND part of the filename the builder
    # requests (`train-{fi:05d}-of-{nfiles:05d}.parquet`), so raising it on an existing source
    # asks for a file that does not exist. Growing the family means new sources, and these
    # counts were read off the HF tree API rather than guessed.
    ("paq", "pair", 88, "pair", "CC BY-SA 4.0"),                 # question -> passage, 65M pairs
    ("s2orc", "title-abstract-pair", 62, "pair", "ODC-BY 1.0"),  # scientific, different domain
    ("specter", "triplet", 1, "triplet", "ODC-BY 1.0"),          # ships real mined negatives
]

STOP = set("""a an the of in on at to for with and or is are was were be been being this that
these those it its as by from into over under above below what which who when where how why
do does did can could would should will may might must have has had not no yes""".split())
TOKEN = re.compile(r"[a-z][a-z0-9'-]{1,}")


def toks(t):
    return [w for w in TOKEN.findall((t or "").lower()) if w not in STOP and len(w) > 2]


def norm(s):
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def mine_pair_negatives(rows, k=K_NEG):
    """BM25's core: idf-weighted rare-term overlap over the positives of this corpus."""
    inv = collections.defaultdict(set)
    for i, (_, pos) in enumerate(rows):
        for w in set(toks(pos)):
            inv[w].add(i)
    n = len(rows)
    idf = {w: math.log(n / (1 + len(s))) for w, s in inv.items()}
    out = []
    for i, (q, pos) in enumerate(rows):
        # ties in idf (terms of the same document frequency) by the term itself: in set order the 16 kept terms,
        # hence the negatives, followed the process's PYTHONHASHSEED
        terms = sorted(set(toks(q)), key=lambda w: (-idf.get(w, 0), w))[:16]
        score = collections.defaultdict(float)
        for w in terms:
            post = inv.get(w, ())
            if len(post) > n // 8:          # a term in >12% of the corpus carries no signal
                continue
            for j in post:
                if j != i:
                    score[j] += idf[w]
        cand = [rows[j][1] for j, _ in sorted(score.items(), key=lambda kv: -kv[1])[:k * 3]]
        out.append(cand)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{GCS_ROOT}/v3/text_retrieval_topup")
    ap.add_argument("--rows-per-shard", type=int, default=20000)
    ap.add_argument("--target", type=int, default=1_380_000)
    ap.add_argument("--only", default="",
                    help="comma-separated source names to run. A top-up must NOT re-walk the "
                         "sources that already shipped: the loop stops at --target, so without "
                         "this it would spend the whole budget re-downloading the first six and "
                         "add nothing.")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN", ""))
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
        lp = f"/tmp/v3txt_{host}_{shard_i:05d}.tfrecord"
        with tf.io.TFRecordWriter(lp) as w:
            for r in buf:
                w.write(r)
        upload_atomic(lp, f"{args.out}/part-h{host:03d}-{shard_i:05d}.tfrecord")
        os.remove(lp)
        shard_i += 1
        buf = []

    def emit(q, pos, negs, src, lic):
        q, pos = (q or "").strip(), (pos or "").strip()[:MAX_CHARS]
        if not q or not pos:
            st[f"{src}:empty"] += 1
            return
        npos = norm(pos)
        keep = []
        for t in negs:
            t = (t or "").strip()[:MAX_CHARS]
            if not t or norm(t) == npos:
                st[f"{src}:neg_eq_pos"] += 1
                continue
            # ANSWER LEAKAGE: a "negative" containing the positive's text answers the query
            if npos and (npos in norm(t) or norm(t) in npos):
                st[f"{src}:neg_contains_answer"] += 1
                continue
            keep.append(t)
            if len(keep) >= K_NEG:
                break
        if len(keep) < MIN_NEG:
            st[f"{src}:too_few_negs"] += 1
            return
        buf.append(tf.train.Example(features=tf.train.Features(feature={
            "jpg": _b(b""),
            "query_text": _b((INSTR + q).encode("utf8")),
            "text": _b(pos.encode("utf8")),
            "cand_jpg": _b(b""),
            "neg_text": _b("\x1f".join(keep).encode("utf8")),
            "teacher_scores": _f([-1.0] * 9),
            "src": _b(f"retrieval/{src}".encode("utf8")),
            "license": _b(lic.encode("utf8")),
        })).SerializeToString())
        st["rows"] += 1
        st[f"{src}:rows"] += 1
        if len(buf) >= args.rows_per_shard:
            flush()

    hdr = ["-H", f"Authorization: Bearer {args.token}"] if args.token else []
    only = {s.strip() for s in args.only.split(",") if s.strip()}
    for name, cfg, nfiles, shape, lic in SOURCES:
        if only and name not in only:
            continue
        if st["rows"] >= args.target:
            break
        for fi in range(nfiles):
            if st["rows"] >= args.target:
                break
            fn = f"train-{fi:05d}-of-{nfiles:05d}.parquet"
            url = f"{HF}/{name}/resolve/main/{cfg}/{fn}"
            lp = f"/tmp/_txt_{host}.parquet"
            r = subprocess.run(["curl", "-sSL", *hdr, "--max-time", "2400", url, "-o", lp],
                               capture_output=True)
            if r.returncode != 0 or not os.path.exists(lp) or os.path.getsize(lp) < 100_000:
                st[f"{name}:download_fail"] += 1
                print(f"[txt] FAIL {name}/{cfg}/{fn}", flush=True)
                continue
            try:
                pf = pq.ParquetFile(lp)
                cols = [c.name for c in pf.schema_arrow]
                negcols = sorted([c for c in cols if c.startswith("negative")],
                                 key=lambda c: int(re.sub(r"\D", "", c) or 0))
                acol = "anchor" if "anchor" in cols else cols[0]
                pcol = "positive" if "positive" in cols else cols[1]
                for rg in range(pf.num_row_groups):
                    if st["rows"] >= args.target:
                        break
                    tbl = pq.ParquetFile(lp).read_row_group(rg).to_pylist()
                    if shape == "triplet" and negcols:
                        for row in tbl:
                            if st["rows"] >= args.target:
                                break
                            emit(row.get(acol), row.get(pcol),
                                 [row.get(c) for c in negcols], name, lic)
                    else:
                        pairs = [(row.get(acol), row.get(pcol)) for row in tbl]
                        pairs = [(a, b) for a, b in pairs if a and b]
                        mined = mine_pair_negatives(pairs)
                        for (a, b), negs in zip(pairs, mined):
                            if st["rows"] >= args.target:
                                break
                            emit(a, b, negs, name, lic)
                print(f"[txt] {name}/{cfg} file {fi}: total rows now {st['rows']:,}", flush=True)
            except Exception as e:
                st[f"{name}:parquet_error"] += 1
                print(f"[txt] error {name}: {type(e).__name__}: {e}", flush=True)
            finally:
                if os.path.exists(lp):
                    os.remove(lp)

    flush()
    print(f"[txt] DONE rows={st['rows']:,} shards={shard_i}", flush=True)
    for k in sorted(st):
        print(f"[txt]   {k:34s} {st[k]:,}", flush=True)


if __name__ == "__main__":
    main()
