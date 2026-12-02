"""Top-up retrieval parquets of 2026-08-01 (``stage0/topup/retrieval``), rebuilt from the public sources (release, 2026-11-03).

The M5 staging builds (``datasets_tree/m5.py``: ``text/fever``, ``text/trivia_qa``) read two parquets that a pull on a lab
host wrote on 2026-08-01 and uploaded to ``stage0/topup/retrieval/`` (a shell pull with ``datasets`` and a TriviaQA script,
never under version control). This module is that pull, and checks the whole chain: public files -> parquet -> M5 shards.

Tables
------
* ``fever.parquet``: the train split of ``copenlu/fever_gold_evidence`` (``train.jsonl`` at a6b8d891), every row in file
  order with its six fields (claim, label, evidence [[page, line, sentence]], id, verifiable, original_id), as
  ``datasets`` loaded it and ``Dataset.to_parquet`` saved it;
* ``triviaqa_rc.parquet``: ``mandarjoshi/trivia_qa`` config ``rc``, split train (``rc/train-000NN-of-00026.parquet`` at
  0f7faf33, the streaming order). Per row: the aliases are ``normalized_aliases`` (else ``aliases``) plus the answer
  ``value``; the contexts are ``entity_pages.wiki_context`` then ``search_results.search_context``; each context is split at
  blank lines and the first paragraph of at least 80 characters (stripped) whose normalized text (lower case, every run of
  characters other than a-z, 0-9 and blank replaced by a blank) contains a normalized alias is the passage, cut to 2,000
  characters; ``answer`` = the value (else the first alias). Rows without a question, an alias or a context, or whose
  answer is not located, are skipped; the pull stops at 200,000 rows (not reached: 137,668 of 138,384).

Verification (``verify``): each rebuilt table equals the uploaded parquet column by column, row by row (``--parquet``: local
copies of the bucket objects), and m5's own mapping (``fever_rows`` / ``trivia_rows`` and ``make_record``, provenance
labelled with the bucket parquet's URI as in the staging build) writes shards whose md5 equal the bucket listing of
``v2data/m5/<name>``.

    PYTHONPATH=src python3 -m openembed.builders.topup_retrieval verify --name fever --parquet DIR --listing bucket_m5.json \\
        --report R.json
    PYTHONPATH=src python3 -m openembed.builders.topup_retrieval build --name triviaqa --out O

Source files are read from ``--raw`` (``<raw>/<repo with / as __>/<file>``), downloaded at the pinned revision when absent.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import sys
import tempfile
import time
from typing import Sequence

from openembed.builders.mmeb_train import fetch

SCHEMA = "wemm_topup_retrieval_build_v1"
RAW = "/data/omni_data_raw/topup_retrieval"
BUILD = "/data/omni_build/topup_retrieval"
FEVER = ("copenlu/fever_gold_evidence", "a6b8d891d393e97a4efac791afffb2d7de5e57c6")        # 2022-11-17
TRIVIA = ("mandarjoshi/trivia_qa", "0f7faf33a3908546c6fd5b73a660e0f8ff173c2f")             # 2024-01-05
TRIVIA_FILES = tuple(f"rc/train-{i:05d}-of-00026.parquet" for i in range(26))
TRIVIA_LIMIT = 200_000
MIN_PARAGRAPH = 80
MAX_PASSAGE = 2000
PARQUET = {"fever": "fever.parquet", "triviaqa": "triviaqa_rc.parquet"}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def fever_table(raw: str):
    import pyarrow as pa
    schema = pa.schema([("claim", pa.string()), ("label", pa.string()), ("evidence", pa.list_(pa.list_(pa.string()))),
                        ("id", pa.string()), ("verifiable", pa.string()), ("original_id", pa.int64())])
    rows = []
    with open(fetch(*FEVER, "train.jsonl", raw), encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return pa.Table.from_pylist(rows, schema=schema)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower()).strip()


def locate(ex: dict) -> dict | None:
    """One TriviaQA rc row -> {question, passage, answer}, or None when the pull skipped it."""
    q = (ex.get("question") or "").strip()
    ans = ex.get("answer") or {}
    aliases = [a for a in (ans.get("normalized_aliases") or ans.get("aliases") or []) if a and a.strip()]
    if ans.get("value"):
        aliases.append(ans["value"])
    ctxs = []
    for blk in (ex.get("entity_pages") or {}, ex.get("search_results") or {}):
        for key in ("wiki_context", "search_context"):
            ctxs += [c for c in (blk.get(key) or []) if c and c.strip()]
    if not q or not aliases or not ctxs:
        return None
    na = [_norm(a) for a in aliases if _norm(a)]
    for c in ctxs:
        for para in re.split(r"\n{2,}", c):
            if len(para.strip()) >= MIN_PARAGRAPH and any(a in _norm(para) for a in na):
                return {"question": q, "passage": para.strip()[:MAX_PASSAGE], "answer": ans.get("value") or aliases[0]}
    return None


def trivia_table(raw: str):
    import pyarrow as pa
    import pyarrow.parquet as pq
    rows = []
    for f in TRIVIA_FILES:
        pf = pq.ParquetFile(fetch(*TRIVIA, f, raw))
        for rg in range(pf.num_row_groups):
            for ex in pf.read_row_group(rg, columns=["question", "answer", "entity_pages", "search_results"]).to_pylist():
                r = locate(ex)
                if r is not None:
                    rows.append(r)
                    if len(rows) >= TRIVIA_LIMIT:
                        return pa.Table.from_pylist(rows)
        log(f"[triviaqa] {f}: {len(rows):,} rows")
    return pa.Table.from_pylist(rows)


def table(name: str, raw: str):
    return fever_table(raw) if name == "fever" else trivia_table(raw)


def compare_tables(ours, theirs) -> dict:
    out = {"rows_ours": ours.num_rows, "rows_theirs": theirs.num_rows, "columns": {}}
    for c in theirs.column_names:
        if c not in ours.column_names:
            out["columns"][c] = "missing"
            continue
        a, b = ours.column(c).to_pylist(), theirs.column(c).to_pylist()
        bad = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        out["columns"][c] = {"differing_rows": len(bad), "first": bad[:3]}
    out["equal"] = (ours.num_rows == theirs.num_rows and set(ours.column_names) == set(theirs.column_names)
                    and all(isinstance(v, dict) and not v["differing_rows"] for v in out["columns"].values()))
    return out


def m5_shards(name: str, tbl, out_dir: str) -> list[str]:
    """m5.build's shards of ``tbl`` written to ``out_dir`` (same names, records and provenance labels)."""
    from openembed import records as R
    from openembed.datasets_tree import m5
    src = m5.SOURCES[name]
    rows, counts = (m5.fever_rows if name == "fever" else m5.trivia_rows)(tbl)
    n = max(1, -(-len(rows) // m5.ROWS_PER_SHARD))
    paths = []
    for k in range(n):
        path = os.path.join(out_dir, f"part-{k:05d}-of-{n:05d}.tfrecord")
        with R.TFRecordShardWriter(path, validate=True, check_keys=True, overwrite=True) as w:
            for i, q, t in rows[k * m5.ROWS_PER_SHARD:(k + 1) * m5.ROWS_PER_SHARD]:
                w.write(m5.make_record(src["dataset_id"], src["subtype"], src["license"], f"{src['parquet']}#row={i}", q, t))
        paths.append(path)
    log(f"[{name}] m5 mapping: {len(rows):,} rows in {n} shards; {dict(counts)}")
    return paths


def load_listing(paths: Sequence[str]) -> dict[str, str]:
    out = {}
    for p in paths:
        with open(p) as fh:
            for o in json.load(fh):
                if o.get("md5_hash"):
                    out[o["name"].split("OpenEmbed/", 1)[-1]] = base64.b64decode(o["md5_hash"]).hex()
    return out


def run_verify(name: str, raw: str, parquet_dir: str | None, listing: Sequence[str], report: str | None) -> dict:
    import pyarrow.parquet as pq
    tbl = table(name, raw)
    res = {"schema": SCHEMA, "name": name, "source": {"fever": FEVER, "triviaqa": TRIVIA}[name], "rows": tbl.num_rows,
           "table": None, "shards": []}
    if parquet_dir:
        res["table"] = compare_tables(tbl, pq.read_table(os.path.join(parquet_dir, PARQUET[name])))
        log(f"[{name}] table = uploaded parquet: {res['table']['equal']} ({res['table']['columns']})")
    lst = load_listing(listing)
    with tempfile.TemporaryDirectory(prefix=f"topup_{name}_") as tmp:
        for p in m5_shards(name, tbl, tmp):
            h = hashlib.md5(open(p, "rb").read()).hexdigest()
            key = f"v2data/m5/{name}/{os.path.basename(p)}"
            res["shards"].append({"name": os.path.basename(p), "md5": h, "equal_listing": h == lst.get(key)})
    listed = sorted(k for k in lst if k.startswith(f"v2data/m5/{name}/") and k.endswith(".tfrecord"))
    res["listed_shards"] = len(listed)
    res["shards_md5_equal_listing"] = sum(s["equal_listing"] for s in res["shards"])
    res["pass"] = bool(res["shards"] and res["shards_md5_equal_listing"] == len(res["shards"]) == len(listed)
                       and (res["table"] is None or res["table"]["equal"]))
    res["verified"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if report:
        with open(report, "w") as fh:
            json.dump(res, fh, indent=1)
    log(f"[{name}] {res['rows']:,} table rows; m5 shards md5 = listing {res['shards_md5_equal_listing']}/"
        f"{len(res['shards'])} (listed {len(listed)}) -> {'PASS' if res['pass'] else 'FAIL'}")
    return res


def run_build(name: str, raw: str, out: str) -> None:
    import pyarrow.parquet as pq
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    tbl = table(name, raw)
    pq.write_table(tbl, os.path.join(d, PARQUET[name]), compression="zstd")
    m5_shards(name, tbl, d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "verify"))
    ap.add_argument("--name", nargs="+", choices=sorted(PARQUET), default=sorted(PARQUET))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--parquet", default=None, help="verify: local copies of stage0/topup/retrieval/*.parquet")
    ap.add_argument("--listing", action="append", default=[], help="verify: bucket listing of v2data/m5")
    ap.add_argument("--report", default=None, help="verify: JSON report ({name} is replaced)")
    args = ap.parse_args(argv)
    ok = True
    for n in args.name:
        if args.cmd == "build":
            run_build(n, args.raw, args.out)
        else:
            ok &= run_verify(n, args.raw, args.parquet, args.listing,
                             args.report.replace("{name}", n) if args.report else None)["pass"]
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
