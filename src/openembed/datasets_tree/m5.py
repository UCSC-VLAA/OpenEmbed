"""M5 staging builds: FEVER and TriviaQA topup parquets -> RecordV2 shards under ``$B/v2data/m5/<name>/``.

These are the registry's planned sources of ``text/fever`` and ``text/trivia_qa`` (adapter ``v2native``). They are
staging data: the contamination scan runs on them, then the standard tree rewrite (``build.py``) cleans, dedups
and shuffles them into ``$B/datasets/text/text/{fever,trivia_qa}/``.

Row mapping (documented in the cards)
-------------------------------------
* ``text/trivia_qa``: ``stage0/topup/retrieval/triviaqa_rc.parquet`` (question, passage, answer): query = question,
  target = passage (the paragraph the answer was located in; the project's existing convention in
  ``stage0/v2_build.py``). Rows with a blank passage are dropped. The answer is not used.
* ``text/fever``: ``stage0/topup/retrieval/fever.parquet`` (claim, label, evidence[[page, line, sentence]]):
  labels SUPPORTS and REFUTES (the registry instruction N-FEVER retrieves documents that "support or refute"
  the claim); NOT ENOUGH INFO has no evidence and is dropped. One row per (claim, evidence page): target =
  page title (underscores -> spaces) + newline + that page's evidence sentences in line order. Wikipedia PTB
  escapes are restored (-LRB- -> '(', -RRB- -> ')', -LSB- -> '[', -RSB- -> ']', -LCB- -> '{', -RCB- -> '}',
  -COLON- -> ':').
* Both: instruction empty, no explicit negatives, group_key = content key of the normalized query (the adapters'
  rule for text rows), provenance ``<parquet uri>#row=<i>``, license from the upstream where known.
Exact duplicate rows are left to the tree rewrite (logged there).

    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 python3 -m openembed.datasets_tree.m5 --name fever --out-root gs://.../v2data/m5
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import sys
import tempfile
import time

from openembed import records as R
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L

TOPUP = f"{L.B}/stage0/topup/retrieval"
M5_ROOT = f"{L.V2DATA}/m5"
ROWS_PER_SHARD = 20_000
SOURCES = {
    "fever": {"dataset_id": "text/fever", "parquet": f"{TOPUP}/fever.parquet", "subtype": "fact_verification",
              "license": "CC BY-SA 3.0"},
    "triviaqa": {"dataset_id": "text/trivia_qa", "parquet": f"{TOPUP}/triviaqa_rc.parquet",
                 "subtype": "wiki_passage_retrieval", "license": ""},
}
PTB = (("-LRB-", "("), ("-RRB-", ")"), ("-LSB-", "["), ("-RSB-", "]"), ("-LCB-", "{"), ("-RCB-", "}"),
       ("-COLON-", ":"))


def unptb(s: str) -> str:
    for a, b in PTB:
        s = s.replace(a, b)
    return " ".join(s.split())


def fever_rows(table) -> tuple[list[tuple[int, str, str]], collections.Counter]:
    """[(row index, claim, target)] and counters."""
    counts = collections.Counter()
    out = []
    claims, labels, evidence = (table.column(c).to_pylist() for c in ("claim", "label", "evidence"))
    for i, (claim, label, ev) in enumerate(zip(claims, labels, evidence)):
        counts["rows"] += 1
        label = str(label or "").upper()
        if label not in ("SUPPORTS", "REFUTES"):
            counts[f"drop:label_{label.lower().replace(' ', '_') or 'missing'}"] += 1
            continue
        claim = " ".join(str(claim or "").split())
        if not claim or not ev:
            counts["drop:no_claim_or_evidence"] += 1
            continue
        pages: dict[str, list[tuple[int, str]]] = collections.OrderedDict()
        for e in ev:
            if not isinstance(e, (list, tuple)) or len(e) < 3 or not str(e[2] or "").strip():
                counts["skip:bad_evidence_item"] += 1
                continue
            try:
                line = int(e[1])
            except (TypeError, ValueError):
                line = 1 << 30
            pages.setdefault(str(e[0]), []).append((line, unptb(str(e[2]))))
        if not pages:
            counts["drop:no_usable_evidence"] += 1
            continue
        for page, sents in pages.items():
            seen, body = set(), []
            for _, s in sorted(sents):
                if s not in seen:
                    seen.add(s)
                    body.append(s)
            title = unptb(page.replace("_", " "))
            out.append((i, claim, f"{title}\n{' '.join(body)}"))
            counts[f"emit:{label.lower()}"] += 1
    return out, counts


def trivia_rows(table) -> tuple[list[tuple[int, str, str]], collections.Counter]:
    counts = collections.Counter()
    out = []
    for i, (q, p) in enumerate(zip(table.column("question").to_pylist(), table.column("passage").to_pylist())):
        counts["rows"] += 1
        q = " ".join(str(q or "").split())
        p = str(p or "").strip()
        if not q or not p:
            counts["drop:blank_question_or_passage"] += 1
            continue
        out.append((i, q, p))
        counts["emit"] += 1
    return out, counts


def make_record(dataset_id: str, subtype: str, license_: str, prov: str, query: str, target: str) -> R.RecordV2:
    rec = R.RecordV2(dataset_id=dataset_id, wemm_type="retrieval", task_subtype=subtype, modality_sig="t>t",
                     query_text=query, target_text=target, license=license_, provenance=prov)
    R.assign_keys(rec)
    rec.group_key = R.content_key(b"text", R.normalize_text(query).encode("utf-8"))
    return rec


def build(name: str, *, out_root: str = M5_ROOT, log=print) -> dict:
    import pyarrow.parquet as pq
    src = SOURCES[name]
    out_dir = f"{out_root}/{name}"
    done = G.read_json(f"{out_dir}/_COMPLETE.json")
    if done is not None:
        log(f"[m5] {name}: already complete ({done['rows']} rows)")
        return done
    table = pq.read_table(io.BytesIO(G.read_bytes(src["parquet"])))
    rows, counts = (fever_rows if name == "fever" else trivia_rows)(table)
    files = []
    tmp = tempfile.mkdtemp(prefix=f"m5_{name}_")
    n_shards = max(1, -(-len(rows) // ROWS_PER_SHARD))
    for k in range(n_shards):
        part = rows[k * ROWS_PER_SHARD:(k + 1) * ROWS_PER_SHARD]
        local = os.path.join(tmp, f"part-{k:05d}-of-{n_shards:05d}.tfrecord")
        with R.TFRecordShardWriter(local, validate=True, check_keys=True) as w:
            for i, q, t in part:
                w.write(make_record(src["dataset_id"], src["subtype"], src["license"], f"{src['parquet']}#row={i}", q, t))
        info = G.put_file(local, f"{out_dir}/{os.path.basename(local)}", move=True)
        files.append({"uri": info["uri"], "rows": len(part), "bytes": info["size"], "crc32c": info["crc32c"]})
    G.write_text(f"{out_dir}/manifest.txt", "".join(f["uri"] + "\n" for f in files))
    comp = {"schema": "wemm_m5_staging_v1", "dataset_id": src["dataset_id"], "source": src["parquet"],
            "rows": len(rows), "files": files, "counts": dict(counts), "mapping": __doc__.split("Row mapping")[1]
            .split("    PYTHONPATH")[0].strip(), "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    G.write_json(f"{out_dir}/_COMPLETE.json", comp)
    log(f"[m5] {name}: {len(rows)} rows in {len(files)} shards; {dict(counts)}")
    return comp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", nargs="+", choices=sorted(SOURCES), default=sorted(SOURCES))
    ap.add_argument("--out-root", default=M5_ROOT)
    args = ap.parse_args(argv)
    for n in args.name:
        build(n, out_root=args.out_root, log=lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
