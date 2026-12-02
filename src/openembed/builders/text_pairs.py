"""July 2026 text-pair and MS MARCO passage shards, rebuilt from the public sources (release, 2026-11-03).

Two sets of text shards of the final recipe were written in July 2026 by scripts that were never under version control:
``data/text_pairs_data/{all-nli,quora-duplicates,natural-questions,gooaq}`` (2026-07-09, a pod-side
``build_text_pairs_tfrecords.py``; read by ``text/allnli``, ``text/quora_dup`` and ``text/nq``) and
``OpenEmbed-Stage2-Data/text_retrieval_tfrecords/msmarco-passage`` (2026-07-21, ``make_text_retrieval_tfrecords.py``; read by
``text/msmarco_passage``). This module is those conversions, one ``Run`` per uploaded directory, and checks itself against
the uploaded shards (``verify``), like builders/mmeb_train.py and builders/vqa_ext.py.

Runs (``keys``: the order in which that run's TensorFlow writer serialized the feature map, constant within a run)
----
=================  ======================================================  ==========  =======  ======================================
directory          source (data files at the pinned revision)              order       cap      keys
=================  ======================================================  ==========  =======  ======================================
all-nli            sentence-transformers/all-nli triplet/train             file        150,000  neg_text text jpg query_text
quora-duplicates   sentence-transformers/quora-duplicates triplet/train    file        100,000  neg_text text jpg query_text
natural-questions  sentence-transformers/natural-questions pair/train      file        100,000  neg_text text jpg query_text
gooaq              sentence-transformers/gooaq pair/train                  file        200,000  neg_text text jpg query_text
msmarco-passage    Tevatron/msmarco-passage train.jsonl.gz                 shuffled    300,000  text cand_jpg src jpg query_text
                                                                                                neg_text
=================  ======================================================  ==========  =======  ======================================

Rows
* pairs and triplets: ``query_text`` = the first column, ``text`` = the second, ``neg_text`` = the third ("" for a pair),
  each without surrounding blanks (214 Quora positives end in a blank), ``jpg`` = "";
* msmarco-passage: the rows in the order of ``datasets`` streaming with ``shuffle(seed=0, buffer_size=50_000)`` (the July
  script's defaults; reproduced here without ``datasets``: a 50,000-row buffer, the slot to emit drawn by
  ``numpy.random.default_rng(0).integers(0, 50_000, size=1_000)`` batch after batch); ``query_text`` = the query,
  ``text`` = the first positive passage as "<title>. <text>" (the text alone without a title), ``neg_text`` = the first
  ``max_negs`` negative passages in that form joined by \\x1f, ``jpg`` = ``cand_jpg`` = "", ``src`` = "msmarco-passage/default";
  a row without a query or a positive passage is skipped (none was);
* shard ``k`` (``part-NNNNN.tfrecord``) holds rows ``k*20,000 ..``; the cap stops the run.

Verification (``verify``): every shard is built in memory and its md5 compared with the bucket listing; with ``--shards``
(local copies of the uploaded shards) the records are also compared one by one, so a difference is located.

    PYTHONPATH=src python3 -m openembed.builders.text_pairs fetch  --run all-nli
    PYTHONPATH=src python3 -m openembed.builders.text_pairs verify --run all-nli --listing bucket_text_pairs_data.json \\
        --shards DIR --report R.json
    PYTHONPATH=src python3 -m openembed.builders.text_pairs build  --run all-nli --out O

Source files are read from ``--raw`` (``<raw>/<repo with / as __>/<file>``; ``fetch`` downloads them at the pinned revision).
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from typing import Iterator, Sequence

from openembed.builders.mmeb_train import fetch
from openembed.tools.tfrecord_peek import KIND_BYTES, encode_example, frame_record, iter_tfrecord, parse_example

SCHEMA = "wemm_text_pairs_build_v1"
RAW = "/data/omni_data_raw/text_july"
BUILD = "/data/omni_build/text_july"
SHARD = 20_000
NEG_SEP = "\x1f"
PAIR_KEYS = ("neg_text", "text", "jpg", "query_text")


@dataclass(frozen=True)
class Run:
    name: str
    directory: str                  # relative to the project root of the bucket
    repo: tuple[str, str]           # (repo id, revision)
    files: tuple[str, ...]          # data files of the split, in reading order
    columns: tuple[str, ...]        # query, positive[, negative] (msmarco-passage: the Tevatron columns)
    cap: int
    keys: tuple[str, ...]
    shuffle: tuple[int, int] = (0, 0)   # (seed, buffer size) of the streaming shuffle; buffer 0 = file order
    max_negs: int = 0
    src: str = ""


ST = "sentence-transformers"
RUNS = {
    "all-nli": Run("all-nli", "data/text_pairs_data/all-nli", (f"{ST}/all-nli", "d482672c8e74ce18da116f430137434ba2e52fab"),
                   ("triplet/train-00000-of-00001.parquet",), ("anchor", "positive", "negative"), 150_000, PAIR_KEYS),
    "quora-duplicates": Run("quora-duplicates", "data/text_pairs_data/quora-duplicates",
                            (f"{ST}/quora-duplicates", "41f699770310302022a4dd75d4cf903bfef9ea46"),
                            ("triplet/train-00000-of-00001.parquet",), ("anchor", "positive", "negative"), 100_000, PAIR_KEYS),
    "natural-questions": Run("natural-questions", "data/text_pairs_data/natural-questions",
                             (f"{ST}/natural-questions", "f9e894e1081e206e577b4eaa9ee6de2b06ae6f17"),
                             ("pair/train-00000-of-00001.parquet",), ("query", "answer"), 100_000, PAIR_KEYS),
    "gooaq": Run("gooaq", "data/text_pairs_data/gooaq", (f"{ST}/gooaq", "b089f728748a068b7bc5234e5bcf5b25e3c8279c"),
                 ("pair/train-00000-of-00002.parquet", "pair/train-00001-of-00002.parquet"), ("question", "answer"), 200_000,
                 PAIR_KEYS),
    "msmarco-passage": Run("msmarco-passage", "OpenEmbed-Stage2-Data/text_retrieval_tfrecords/msmarco-passage",
                           ("Tevatron/msmarco-passage", "330a160b40a739d4c07d52c7ce562e2c549214c0"), ("train.jsonl.gz",),
                           ("query", "positive_passages", "negative_passages"), 300_000,
                           ("text", "cand_jpg", "src", "jpg", "query_text", "neg_text"), shuffle=(0, 50_000), max_negs=12,
                           src="msmarco-passage/default"),
}
# registry dataset id -> run (gooaq's directory is not read by the final recipe: text/gooaq comes from stage-0)
DATASETS = {"text/allnli": "all-nli", "text/quora_dup": "quora-duplicates", "text/nq": "natural-questions",
            "text/msmarco_passage": "msmarco-passage"}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def shard_name(k: int) -> str:
    return f"part-{k:05d}.tfrecord"


def buffer_shuffled(rows: Iterator, seed: int, buffer_size: int) -> Iterator:
    """``datasets`` IterableDataset.shuffle(seed, buffer_size) over one data source (BufferShuffledExamplesIterable)."""
    import numpy as np
    rng = np.random.default_rng(seed)

    def slots():
        while True:
            yield from (int(i) for i in rng.integers(0, buffer_size, size=1000))

    pick, buf = slots(), []
    for x in rows:
        if len(buf) == buffer_size:
            i = next(pick)
            yield buf[i]
            buf[i] = x
        else:
            buf.append(x)
    rng.shuffle(buf)
    yield from buf


def passage(p) -> str:
    if isinstance(p, dict):
        title = (p.get("title") or "").strip()
        text = (p.get("text") or "").strip()
        return (f"{title}. {text}" if title else text).strip()
    return (p or "").strip() if isinstance(p, str) else ""


def source_rows(run: Run, raw: str) -> Iterator[tuple[str, str, list[str]]]:
    """(query, positive, negatives) in the run's order; rows the July code skipped are left out."""
    if run.shuffle[1]:
        def lines():
            for f in run.files:
                with gzip.open(fetch(*run.repo, f, raw), "rt", encoding="utf-8") as fh:
                    for line in fh:
                        if line.strip():
                            yield json.loads(line)
        q_col, pos_col, neg_col = run.columns
        for r in buffer_shuffled(lines(), *run.shuffle):
            q = (r.get(q_col) or "").strip()
            pos = [t for t in (passage(p) for p in r.get(pos_col) or []) if t]
            if not q or not pos:
                continue
            yield q, pos[0], [t for t in (passage(p) for p in r.get(neg_col) or []) if t]
        return
    import pyarrow.parquet as pq
    for f in run.files:
        pf = pq.ParquetFile(fetch(*run.repo, f, raw))
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=list(run.columns))
            for vals in zip(*(t.column(c).to_pylist() for c in run.columns)):
                q, pos, *negs = ((v or "").strip() for v in vals)
                yield q, pos, negs


def encode_rec(run: Run, q: str, pos: str, negs: Sequence[str]) -> bytes:
    if run.max_negs:
        negs = negs[:run.max_negs]
    f = {"jpg": b"", "query_text": q, "text": pos, "neg_text": NEG_SEP.join(negs), "cand_jpg": b"", "src": run.src}
    return encode_example({k: (KIND_BYTES, [f[k]]) for k in run.keys}, sort_keys=False)


def shards(run: Run, raw: str) -> Iterator[tuple[int, list[bytes]]]:
    buf, k, n = [], 0, 0
    for q, pos, negs in source_rows(run, raw):
        if n >= run.cap:
            break
        buf.append(encode_rec(run, q, pos, negs))
        n += 1
        if len(buf) == SHARD:
            yield k, buf
            k, buf = k + 1, []
    if buf:
        yield k, buf


def load_listing(paths: Sequence[str]) -> dict[str, dict]:
    """bucket listing JSON(s) -> "<directory>/<file>" (relative to the project root) -> {size, md5 (hex)}."""
    out = {}
    for p in paths:
        with open(p) as fh:
            for o in json.load(fh):
                key = o["name"].split("OpenEmbed/", 1)[-1]
                out[key] = {"size": int(o["size"]), "md5": base64.b64decode(o["md5_hash"]).hex() if o.get("md5_hash") else None}
    return out


def run_build(run: Run, out: str, raw: str) -> dict:
    d = os.path.join(out, run.directory)
    os.makedirs(d, exist_ok=True)
    rows = 0
    for k, recs in shards(run, raw):
        with open(os.path.join(d, shard_name(k)) + ".tmp", "wb") as fh:
            for p in recs:
                fh.write(frame_record(p))
        os.replace(os.path.join(d, shard_name(k)) + ".tmp", os.path.join(d, shard_name(k)))
        rows += len(recs)
        log(f"[{run.name}] {shard_name(k)}: {len(recs):,} rows")
    return {"run": run.name, "rows": rows}


def run_verify(run: Run, raw: str, listing: Sequence[str], shards_dir: str | None, report: str | None) -> dict:
    lst = load_listing(listing)
    listed = sorted(k.rsplit("/", 1)[1] for k in lst if k.startswith(run.directory + "/") and k.endswith(".tfrecord"))
    res = {"schema": SCHEMA, "run": run.name, "directory": run.directory, "source": asdict(run), "rows": 0, "shards": [],
           "listed_shards": len(listed), "md5_equal_listing": 0, "records_compared": 0, "record_mismatch": 0,
           "first_mismatch": None}
    built = []
    for k, recs in shards(run, raw):
        name = shard_name(k)
        built.append(name)
        md5 = hashlib.md5(b"".join(frame_record(p) for p in recs)).hexdigest()
        want = (lst.get(f"{run.directory}/{name}") or {}).get("md5")
        res["md5_equal_listing"] += int(md5 == want)
        res["rows"] += len(recs)
        res["shards"].append({"name": name, "rows": len(recs), "md5": md5, "equal_listing": md5 == want})
        if shards_dir and os.path.exists(os.path.join(shards_dir, name)):
            with open(os.path.join(shards_dir, name), "rb") as fh:
                for i, (theirs, ours) in enumerate(zip(iter_tfrecord(fh), recs)):
                    res["records_compared"] += 1
                    if bytes(theirs) != ours:
                        res["record_mismatch"] += 1
                        if res["first_mismatch"] is None:
                            a, b = parse_example(theirs), parse_example(ours)
                            res["first_mismatch"] = {"shard": name, "record": i, "fields": sorted(
                                x for x in set(a) | set(b) if a.get(x) != b.get(x)),
                                "theirs": {x: [v[:300] for v in a[x][1]] for x in a},
                                "ours": {x: [v[:300] for v in b[x][1]] for x in b}}
        log(f"[{run.name}] {name}: {len(recs):,} rows, md5 {'=' if md5 == want else '!='} listing")
    res["names_equal_listing"] = built == listed
    res["pass"] = bool(built and res["names_equal_listing"] and res["md5_equal_listing"] == len(built))
    res["verified"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if report:
        os.makedirs(os.path.dirname(os.path.abspath(report)), exist_ok=True)
        with open(report, "w") as fh:
            json.dump(res, fh, indent=1, default=repr)
    log(f"[{run.name}] {res['rows']:,} rows in {len(built)} shards, md5 = listing {res['md5_equal_listing']}/{len(built)}, "
        f"names {'=' if res['names_equal_listing'] else '!='} listing -> {'PASS' if res['pass'] else 'FAIL'}")
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("fetch", "build", "verify"))
    ap.add_argument("--run", action="append", default=[], help="run name (repeatable); default: all")
    ap.add_argument("--dataset", action="append", default=[], help="registry id instead of a run name")
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--listing", action="append", default=[])
    ap.add_argument("--shards", default=None, help="verify: local copies of the uploaded shards of the run's directory")
    ap.add_argument("--report", default=None, help="verify: JSON report path ({run} is replaced by the run name)")
    args = ap.parse_args(argv)
    names = args.run + [DATASETS[d] for d in args.dataset] or list(RUNS)
    ok = True
    for n in names:
        run = RUNS[n]
        if args.cmd == "fetch":
            for f in run.files:
                log(f"[{n}] {fetch(*run.repo, f, args.raw)}")
        elif args.cmd == "build":
            run_build(run, args.out, args.raw)
        else:
            sd = args.shards.replace("{run}", n) if args.shards else None
            rep = args.report.replace("{run}", n) if args.report else None
            ok &= run_verify(run, args.raw, args.listing, sd, rep)["pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
