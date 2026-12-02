"""Middle-policy re-check of blocked training records (2026-10-01): keep a record blocked only when it
reproduces an eval item -- the same query and the same answer --, release records that merely share an image or a text
with an eval item (the strict scan blocks both; ``openembed.contamination.scan`` rules ``same_type_image`` / ``text``).

    python -m openembed.contamination.exact_items --datasets mmeb/ScienceQA ... --plan plan.json --shards-root /local/mirror \
        --index /data/omni_build/contam/eval_index --image-root /data/MMEB/image-tasks \
        --eval-rows ~/mmeb_eval/data/image-query --out out_dir [--procs 32]

``plan.json`` (written by ``plan`` on a machine with GCS access): per dataset its blocklist entries grouped by scanned
shard and the shard's URI; ``--shards-root`` holds the shards under ``<root>/<bucket path>``. ``write --plan plan.json
--verdicts out_dir --dst local_dir`` turns the verdicts into blocklists of the strict lists' layout (kept records only).

A blocked record is an EXACT eval item when some eval row e (any of the 36 tasks; its positive = the first
candidate, the other 999 are distractors) satisfies
  query  : e has a query image -> the record's query image matches it (pixel-verified, as the scan); e's query text,
           normalized like the scan's index (placeholders and generic instructions stripped), is empty or equals the
           record's normalized query text; e has no query image -> the record has none;
  answer : e's positive text equals the record's target text (normalized; short answers also through
           ``records.answer_norm_text``), or e's positive image matches the record's target image; a record whose target
           modality differs from e's positive (a text passage for a page screenshot) counts as the same answer.
"Equals" for texts includes the scan's near-exact match (13-gram Jaccard >= 0.8 for texts of >= 30 characters).
Retrieval rows between a text and an image are also tested reversed (a training i2t pair equal to an eval t2i pair).
Image-caption retrieval (``CAPTION_PAIR_TASKS``): the image alone, or a caption of >= ``CAPTION_MIN_CHARS`` alone,
identifies the item when the record is itself an image-caption pair (i>t, t>i, t>it): COCO's five captions of one
image are paraphrases, news photos recur with reworded captions, a recropped photo escapes the image matcher.
A physical record is kept blocked when any of its adapted rows is exact. Records that cannot be read, or whose
payload hash differs from the blocklist's ``record_content_hash`` (the shard is not the one scanned), stay blocked.

Outputs: ``<out>/<slug>.json`` (counts, per-reason tallies, examples) and ``<out>/<slug>.verdicts.jsonl`` (one line per
blocked record: shard, ordinal, exact, reason, eval row) -- the input of the middle-policy blocklists.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import argparse
import collections
import concurrent.futures as cf
import glob
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

EXACT_ITEMS_VERSION = "wemm_exact_items_v2"
RETRIEVAL_REVERSIBLE = {"image_t2i", "image_i2t"}            # eval parsers whose (text, image) pair has no direction
CAPTION_PAIR_TASKS = {"VisualNews_t2i", "VisualNews_i2t", "MSCOCO_t2i", "MSCOCO_i2t", "EDIS"}
CAPTION_PAIR_RECORDS = {"i>t", "t>i", "t>it"}
CAPTION_MIN_CHARS = 60                                       # the scan's caption floor (index.MatchParams)


def slug(ds: str) -> str:
    return ds.replace("/", "__")


# --------------------------------------------------------------------------- eval rows
class EvalRows:
    """The 36 eval tasks' rows with normalized texts, keyed by image path and by text."""

    def __init__(self, rows_dir: str, tasks=None):
        import pyarrow.parquet as pq
        from openembed.contamination import hashing as H
        from openembed.contamination import index as IX
        from openembed import records as R
        self.rows = []
        self.by_qimg = collections.defaultdict(list)
        self.by_pimg = collections.defaultdict(list)
        self.by_qtext = collections.defaultdict(list)
        self.by_ptext = collections.defaultdict(list)
        tasks = tasks or sorted(IX.EVAL_TASK_PARSER)
        for task in tasks:
            parser = IX.EVAL_TASK_PARSER[task]
            for f in sorted(glob.glob(os.path.join(rows_dir, task, "test-*.parquet"))):
                cols = pq.ParquetFile(f).read().to_pydict()
                for r in range(len(cols["qry_text"])):
                    qt, qi = cols["qry_text"][r] or "", cols["qry_img_path"][r] or ""
                    tts, tis = list(cols["tgt_text"][r] or []), list(cols["tgt_img_path"][r] or [])
                    pt, pi = (tts[0] if tts else "") or "", (tis[0] if tis else "") or ""
                    e = {"id": len(self.rows), "task": task, "parser": parser, "qi": qi, "pi": pi,
                         "qt": H.normalize_match_text(qt), "pt": H.normalize_match_text(pt),
                         "pt_ans": R.answer_norm_text(pt) if pt else "", "qt_raw": qt[:160], "pt_raw": pt[:120]}
                    self.rows.append(e)
                    if qi:
                        self.by_qimg[qi].append(e["id"])
                    if pi:
                        self.by_pimg[pi].append(e["id"])
                    if e["qt"]:
                        self.by_qtext[e["qt"]].append(e["id"])
                    if e["pt"]:
                        self.by_ptext[e["pt"]].append(e["id"])


# --------------------------------------------------------------------------- verdict of one adapted row
def _norm_side(rec, H, R, prefixes=()):
    q_side, t_side = rec.modality_sig.split(">")
    qt = H.normalize_match_text(rec.query_text or "", prefixes=prefixes) if "t" in q_side else ""
    tt = H.normalize_match_text(rec.target_text or "") if "t" in t_side else ""
    ta = R.answer_norm_text(rec.target_text) if ("t" in t_side and rec.target_text) else ""
    qi = rec.query_image if "i" in q_side else b""
    ti = rec.target_image if "i" in t_side else b""
    return qt, tt, ta, qi, ti


def row_verdict(rec, ev: EvalRows, img_paths: dict, *, prefixes=(), q_alts=(), t_alts=()):
    """(exact, reason, eval row id or -1). ``img_paths`` = {"q": set of eval paths matching the query image,
    "t": set matching the target image}; ``q_alts`` / ``t_alts``: normalized eval texts near-exact to the record's
    query / target text (``EvalIndex.match_texts``)."""
    from openembed.contamination import hashing as H
    from openembed import records as R
    qt, tt, ta, qi, ti = _norm_side(rec, H, R, prefixes)
    qset = ({qt} | set(q_alts)) if qt else set()
    tset = ({tt} | set(t_alts)) if tt else set()
    qpaths, tpaths = img_paths.get("q", set()), img_paths.get("t", set())
    cand = set()
    for p in qpaths | tpaths:
        cand.update(ev.by_qimg.get(p, ()))
        cand.update(ev.by_pimg.get(p, ()))
    for s in qset | tset:
        cand.update(ev.by_qtext.get(s, ()))
        cand.update(ev.by_ptext.get(s, ()))
    if not cand:
        return False, "no_eval_row_shares_query_or_answer", -1

    def query_ok(e):
        if e["qi"]:
            if not (qi and e["qi"] in qpaths):
                return False
        elif qi:
            return False
        return (not e["qt"]) or (e["qt"] in qset)

    def answer_ok(e):
        if e["pt"] or e["pt_ans"]:
            if tt:
                return e["pt"] in tset or bool(ta and ta == e["pt_ans"])
            return not ti or not e["pi"]               # no comparable text target: modality differs -> same answer
        if e["pi"]:
            if ti:
                return e["pi"] in tpaths
            return True                                # the record answers in text, e in an image: modality differs
        return True

    caption_pair = rec.modality_sig in CAPTION_PAIR_RECORDS
    for i in sorted(cand):
        e = ev.rows[i]
        if query_ok(e) and answer_ok(e):
            return True, "same_query_and_answer", i
        if e["parser"] in RETRIEVAL_REVERSIBLE:
            # reversed pair: the record's query is e's positive and its target is e's query
            rq_ok = ((e["pi"] and qi and e["pi"] in qpaths) or (e["pt"] and e["pt"] in qset))
            rt_ok = ((e["qi"] and ti and e["qi"] in tpaths) or (e["qt"] and e["qt"] in tset))
            if rq_ok and rt_ok:
                return True, "same_pair_reversed", i
        if caption_pair and e["task"] in CAPTION_PAIR_TASKS:
            img = e["qi"] if e["parser"] == "image_i2t" else e["pi"]
            cap = e["pt"] if e["parser"] == "image_i2t" else e["qt"]
            if img and img in (qpaths | tpaths):
                return True, "caption_pair_same_image", i
            if cap and len(cap) >= CAPTION_MIN_CHARS and cap in (qset | tset):
                return True, "caption_pair_same_caption", i
    return False, "shares_image_or_text_only", -1


# --------------------------------------------------------------------------- worker
_W: dict = {}


def _init(index_dir, image_root, rows_dir, registry):
    from openembed.contamination import index as IX
    from openembed.registry import load_registry_module
    m = load_registry_module(registry)
    _W["legacy"] = {s.name: s for s in getattr(m, "LEGACY_REGISTRY", m.REGISTRY)}
    _W["inst"] = dict(m.INSTRUCTIONS)
    _W["idx"] = IX.EvalIndex(index_dir, image_root=image_root)
    _W["ev"] = EvalRows(rows_dir)


def _image_paths(images: list[bytes]):
    """Eval image paths matched by each image (pixel-verified, the scan's matcher)."""
    from openembed.contamination import hashing as H
    idx = _W["idx"]
    out = [set() for _ in images]
    sigs, keep = [], []
    for i, b in enumerate(images):
        if not b:
            continue
        sig = H.image_signature(b)
        if sig.ok:
            sigs.append(sig)
            keep.append(i)
    if not sigs:
        return out
    arr = H.sigs_to_arrays(sigs)
    for m in idx.match_images(arr, image_bytes=[images[i] for i in keep]):
        out[keep[m.row]].add(idx.paths[m.eval_idx])
    return out


def _text_alts(norms: list[str]) -> list[set]:
    """Normalized eval texts near-exact to each normalized text (the scan's text matcher)."""
    idx = _W["idx"]
    out = [set() for _ in norms]
    for m in idx.match_texts(norms):
        out[m.row].add(idx.norm_texts[m.text_id])
    return out


def _work(job):
    """job = (dataset, blocklist name, local shard path, [blocklist entries]) -> list of verdict dicts."""
    from openembed import adapters as A
    from openembed import records as R
    from openembed.contamination import blocklist as BL
    from openembed.contamination import hashing as H
    from openembed.tools import tfrecord_peek as tp
    ds, key, path, entries = job
    spec = _W["legacy"][ds]
    want = {int(e["ordinal"]): e for e in entries}
    prefixes = tuple(x for x in ((_W["inst"].get(spec.instruction_key) or ""),) if x)
    got = {}
    try:
        with open(path, "rb") as fh:
            for ordinal, payload in enumerate(tp.iter_tfrecord(fh, verify="length")):
                if ordinal not in want:
                    continue
                h = want[ordinal].get("record_content_hash")
                if h is not None and BL.record_content_hash(payload) != int(h):
                    got[ordinal] = (True, "hash_mismatch_kept_blocked", -1)
                    continue
                ctx = A.AdapterContext().at(path, ordinal, {})
                try:
                    recs = list(A.adapt(spec, payload, instructions=_W["inst"], ctx=ctx))
                except Exception as e:  # noqa: BLE001
                    got[ordinal] = (True, f"adapter_error:{type(e).__name__}", -1)
                    continue
                if not recs:
                    got[ordinal] = (True, "no_row_kept_blocked", -1)
                    continue
                verdict = (False, "shares_image_or_text_only", -1)
                for rec in recs:
                    q_side, t_side = rec.modality_sig.split(">")
                    paths = _image_paths([rec.query_image if "i" in q_side else b"",
                                          rec.target_image if "i" in t_side else b""])
                    qt, tt, _ta, _qi, _ti = _norm_side(rec, H, R, prefixes)
                    alts = _text_alts([qt, tt])
                    v = row_verdict(rec, _W["ev"], {"q": paths[0], "t": paths[1]}, prefixes=prefixes,
                                    q_alts=alts[0], t_alts=alts[1])
                    if v[0]:
                        verdict = v
                        break
                    if v[1] != "shares_image_or_text_only":
                        verdict = v
                got[ordinal] = verdict
    except OSError as e:
        for o in want:
            got.setdefault(o, (True, f"unreadable:{type(e).__name__}", -1))
    out = []
    for o, e in want.items():
        ex, reason, rid = got.get(o, (True, "ordinal_not_found_kept_blocked", -1))
        row = _W["ev"].rows[rid] if rid >= 0 else None
        out.append({"dataset_id": ds, "blocklist": key, "shard": os.path.basename(path), "ordinal": o,
                    "exact": bool(ex), "reason": reason, "strict_rule": e.get("rule"),
                    "eval_task": row["task"] if row else e.get("eval_task"),
                    "eval_query": row["qt_raw"] if row else "", "eval_answer": row["pt_raw"] if row else ""})
    return out


# --------------------------------------------------------------------------- plan (GCS side)
def cmd_plan(a) -> int:
    """Blocklist entries per dataset and scanned shard, with the shard URIs and sizes taken from the scan plans
    (``<contamination>/plans/*.json``: the shards each scan actually read; registry sources may have moved since)."""
    from openembed.mining import gcsio as G
    root = a.blocklists_root.rsplit("/blocklists", 1)[0]
    shard_of: dict[str, dict[str, tuple[str, int]]] = collections.defaultdict(dict)
    plans = sorted(G.ls(f"{root}/plans/{a.scan_plans}"))
    with cf.ThreadPoolExecutor(4) as ex:            # more parallel CLI calls break its credential store
        loaded = list(ex.map(lambda u: (u, json.loads(G.cat_text(u))), plans))
    for u, pl in sorted(loaded, key=lambda x: x[1].get("created_unix", 0)):
        for sh in pl.get("shards", []):
            for ds, _flt in sh.get("consumers", []):
                base = os.path.basename(sh["uri"])
                parent = os.path.basename(os.path.dirname(sh["uri"]))
                for key in (base, f"{parent}__{base}"):         # blocklists name colliding basenames <parent>__<base>
                    shard_of[ds][key] = (sh["uri"], int(sh.get("size", 0)))
    plan = {"version": EXACT_ITEMS_VERSION, "blocklists_root": a.blocklists_root, "datasets": {}}

    def one(ds):
        files = [u for u in G.ls(f"{a.blocklists_root}/{ds}/*.jsonl")]
        per = {}
        for u in files:
            base = os.path.basename(u)[: -len(".jsonl")]
            entries = [json.loads(x) for x in G.cat_text(u).splitlines() if x.strip()]
            if entries:
                uri, size = shard_of.get(ds, {}).get(base, ("", 0))
                per[base] = {"uri": uri, "size": size, "entries": entries}
        return ds, per
    total = 0
    with cf.ThreadPoolExecutor(4) as ex:
        for ds, per in ex.map(one, a.datasets):
            plan["datasets"][ds] = per
            n = sum(len(v["entries"]) for v in per.values())
            gb = sum(v["size"] for v in per.values()) / 1e9
            total += gb
            miss = [b for b, v in per.items() if not v["uri"]]
            print(f"  {ds:30s} {len(per):5d} shards with blocked records, {n:7,d} entries, {gb:7.2f} GB"
                  f"{'  MISSING URIS: %d' % len(miss) if miss else ''}", flush=True)
    with open(a.out, "w") as fh:
        json.dump(plan, fh)
    print(f"plan -> {a.out}; shards to read {total:.1f} GB")
    return 0


def cmd_run(a) -> int:
    plan = json.load(open(a.plan))
    os.makedirs(a.out, exist_ok=True)
    jobs = []
    for ds in a.datasets or sorted(plan["datasets"]):
        for base, v in plan["datasets"][ds].items():
            uri = v["uri"]
            local = os.path.join(a.shards_root, uri[len("gs://"):]) if uri.startswith("gs://") else uri
            jobs.append((ds, base, local, v["entries"]))
    t0 = time.time()
    results = collections.defaultdict(list)
    with cf.ProcessPoolExecutor(a.procs, initializer=_init,
                                initargs=(a.index, a.image_root, a.eval_rows, a.registry)) as ex:
        for k, res in enumerate(ex.map(_work, jobs, chunksize=1)):
            for r in res:
                results[r["dataset_id"]].append(r)
            if (k + 1) % 20 == 0:
                print(f"  {k + 1}/{len(jobs)} shards, {time.time() - t0:.0f}s", flush=True)
    for ds, rows in sorted(results.items()):
        tally = collections.Counter(r["reason"] for r in rows)
        by_rule = collections.Counter((r["strict_rule"], r["exact"]) for r in rows)
        n_ex = sum(r["exact"] for r in rows)
        summary = {"version": EXACT_ITEMS_VERSION, "dataset_id": ds, "blocked_strict": len(rows), "exact": n_ex,
                   "recovered": len(rows) - n_ex, "reasons": dict(tally),
                   "by_strict_rule": {f"{k[0]}|{'exact' if k[1] else 'released'}": v for k, v in by_rule.items()},
                   "examples_exact": [r for r in rows if r["exact"]][:5],
                   "examples_released": [r for r in rows if not r["exact"]][:5]}
        with open(os.path.join(a.out, f"{slug(ds)}.json"), "w") as fh:
            json.dump(summary, fh, indent=1, ensure_ascii=False)
        with open(os.path.join(a.out, f"{slug(ds)}.verdicts.jsonl"), "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{ds:30s} blocked {len(rows):7,d}  exact {n_ex:7,d}  recovered {len(rows) - n_ex:7,d}  {dict(tally)}",
              flush=True)
    return 0


def cmd_write(a) -> int:
    """Middle-policy blocklists in the strict lists' layout (``blocklists/<ds>/_summary.json`` + one file per shard
    with kept records + ``blocklists/_index.json``), written to a LOCAL directory for review and upload. A strict
    entry stays unless its record's verdict is a release; an entry without a verdict stays."""
    from openembed.contamination import blocklist as BL
    from openembed.mining import gcsio as G
    plan = json.load(open(a.plan))
    src = plan["blocklists_root"].rsplit("/blocklists", 1)[0]
    os.makedirs(os.path.join(a.dst, "blocklists"), exist_ok=True)
    index, totals = {}, collections.Counter()
    for ds in a.datasets or sorted(plan["datasets"]):
        vf = os.path.join(a.verdicts, f"{slug(ds)}.verdicts.jsonl")
        verdict = {}
        for line in open(vf):
            r = json.loads(line)
            if r.get("blocklist") is None:
                raise SystemExit(f"{vf}: verdicts without a blocklist name (written before {EXACT_ITEMS_VERSION})")
            verdict[(r["blocklist"], int(r["ordinal"]))] = bool(r["exact"])
        summ = json.loads(G.cat_text(f"{src}/blocklists/{ds}/_summary.json"))
        if summ.get("layout", BL.LAYOUT_PER_DATASET) != BL.LAYOUT_PER_DATASET:
            raise SystemExit(f"{ds}: layout {summ.get('layout')} (only per-dataset lists are re-checked)")
        out_dir = os.path.join(a.dst, "blocklists", ds)
        os.makedirs(out_dir, exist_ok=True)
        kept_tot = released = 0
        for uri, info in summ["shards"].items():
            n_old = int(info.get("blocked", 0))
            if n_old == 0:
                continue
            key = info["file"][: -len(".jsonl")]
            entries = (plan["datasets"][ds].get(key) or {}).get("entries")
            if entries is None or len(entries) != n_old:
                raise SystemExit(f"{ds}/{info['file']}: plan holds {len(entries or [])} entries, summary {n_old}")
            kept = [e for e in entries if verdict.get((key, int(e["ordinal"])), True)]
            released += n_old - len(kept)
            kept_tot += len(kept)
            info["blocked"] = len(kept)
            info["blocked_strict"] = n_old
            if kept:
                with open(os.path.join(out_dir, info["file"]), "w") as fh:
                    for e in kept:
                        fh.write(json.dumps(e, sort_keys=True) + "\n")
        summ.setdefault("totals", {})["blocked_strict"] = summ["totals"].get("blocked", 0)
        summ["totals"]["blocked"] = kept_tot
        summ["policy"] = {"name": "exact_items", "version": EXACT_ITEMS_VERSION, "strict_root": src,
                          "kept": kept_tot, "released": released, "created_unix": int(time.time())}
        with open(os.path.join(out_dir, "_summary.json"), "w") as fh:
            json.dump(summ, fh, indent=1)
        index[ds] = {"dir": f"blocklists/{ds}", "coverage": summ["coverage"], "complete": summ["complete"],
                     "layout": BL.LAYOUT_PER_DATASET, "records": summ["totals"].get("records", 0),
                     "blocked": kept_tot, "blocked_strict": kept_tot + released}
        totals["kept"] += kept_tot
        totals["released"] += released
        print(f"  {ds:30s} kept {kept_tot:6,d}  released {released:6,d}", flush=True)
    with open(os.path.join(a.dst, "blocklists", "_index.json"), "w") as fh:
        json.dump({"version": BL.BLOCKLIST_VERSION, "policy": "exact_items", "policy_version": EXACT_ITEMS_VERSION,
                   "strict_root": src, "created_unix": int(time.time()), "datasets": dict(sorted(index.items()))},
                  fh, indent=1)
    print(f"{len(index)} datasets -> {a.dst}: kept {totals['kept']:,d}, released {totals['released']:,d}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    reg = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
    p = sub.add_parser("plan")
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--blocklists-root",
                   default=f"{OPENEMBED_ROOT}/v2data/contamination/blocklists")
    p.add_argument("--registry", default=reg)
    p.add_argument("--out", required=True)
    p.add_argument("--scan-plans", default="*.json",
                   help="glob of the scan plans to read under <contamination>/plans/ (e.g. vn_20261001.json)")
    r = sub.add_parser("run")
    r.add_argument("--plan", required=True)
    r.add_argument("--datasets", nargs="*", default=None)
    r.add_argument("--shards-root", required=True)
    r.add_argument("--index", required=True)
    r.add_argument("--image-root", required=True)
    r.add_argument("--eval-rows", required=True)
    r.add_argument("--registry", default=reg)
    r.add_argument("--out", required=True)
    r.add_argument("--procs", type=int, default=32)
    w = sub.add_parser("write")
    w.add_argument("--plan", required=True)
    w.add_argument("--verdicts", required=True, help="the run's --out directory")
    w.add_argument("--datasets", nargs="*", default=None)
    w.add_argument("--dst", required=True, help="local directory (upload separately)")
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "run": cmd_run, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
