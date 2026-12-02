"""Cross-lingual question -> page rows for the multilingual VisDoc tasks (2026-10-24): the evaluation languages
checked first, the questions translated with Qwen2.5-VL-7B-Instruct on the evaluation host, scanned for contamination.

The three multilingual ViDoRe v2 tasks of the VisDoc score (esg_reports_v2, biomedical_lectures_v2, economics_reports_v2,
"_multilingual" in MMEB-V2) ask every question in English, French, Spanish and German, a quarter each, over pages of
English documents (checked 2026-10-24 on the eval copies: the queries' ``language`` column). Our training has English
questions on English pages and same-language questions on vdr pages, but no question in another language than its page.
These datasets take the English rows of three same-document-negative sets and replace each question by its translation
into ONE of French, Spanish or German (a seeded hash of the source record key picks the language, so a page appears once
per dataset and in-batch duplicates of a positive do not occur); the page and its same-document negative stay as they are.

=========================  ==========================================================================================
visdoc/colpali_pdf_hn_xl   every g0 row of visdoc/colpali_pdf_hn (Claude-written questions on web PDFs)
visdoc/vdr_en_hn_xl        every g0 row of visdoc/vdr_en_hn (synthetic questions on web PDF pages)
visdoc/docmatix_ir_hn_xl   every row of a seeded sample of the g0 shard files of visdoc/docmatix_ir_hn, about
                           ``--docmatix-rows`` rows (default 50,000; whole files, so the 364 GB source is not read)
=========================  ==========================================================================================

Translation: Qwen2.5-VL-7B-Instruct, text only, greedy (a separate script; the
output is ``translations.jsonl`` with one cleaned translation or a rejection reason per source key). Overlap with the
VisDoc evaluation: the source rows are g0 (page not an eval page, question not an eval question); the TRANSLATED question is
checked again against every eval query of every language with the same test as visdoc_train (normalized exact match, or
13-gram Jaccard >= 0.8 for texts of >= 30 normalized characters) and dropped on a hit. The usual contamination scan of the
new shards runs afterwards, as for every dataset.

    PYTHONPATH=src python3 -m openembed.builders.visdoc_xling export --out O [--docmatix-rows 50000]
    PYTHONPATH=src python3 -m openembed.builders.visdoc_xling build --out O --translations O/translations.jsonl --procs 32
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time

from openembed import records as R

SCHEMA = "wemm_visdoc_xling_build_v1"
SEED = 20261024
LANGS = ("fr", "es", "de")
LANG_NAMES = {"fr": "French", "es": "Spanish", "de": "German"}
HN_BUILD = "/data/omni_build/visdoc_hn"     # visdoc_train --negatives output (sources + the eval index)
SOURCES = ("visdoc/colpali_pdf_hn", "visdoc/vdr_en_hn", "visdoc/docmatix_ir_hn")
SUFFIX = "_xl"
SHARD_ROWS = 600
TRANSLATOR = "Qwen/Qwen2.5-VL-7B-Instruct"


def xl_id(source_id: str) -> str:
    return source_id + SUFFIX


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def _u64(s: str) -> int:
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "big")


def lang_for(source_key: int) -> str:
    return LANGS[_u64(f"{SEED}|lang|{source_key}") % len(LANGS)]


def source_files(source_id: str, root: str | None = None) -> list[str]:
    """The source's g0 shard files, in the order of its _COMPLETE.json."""
    root = root or HN_BUILD
    with open(os.path.join(root, slug(source_id), "_COMPLETE.json")) as fh:
        done = json.load(fh)
    return [os.path.join(root, slug(source_id), f["file"]) for f in done["files"] if f["group"] == "g0"]


def sampled_files(source_id: str, rows_wanted: int) -> list[str]:
    """Every g0 file of the source, or for docmatix_ir_hn a seeded subset of whole files holding about rows_wanted rows."""
    files = source_files(source_id)
    if not source_id.startswith("visdoc/docmatix_ir"):
        return files
    with open(os.path.join(HN_BUILD, slug(source_id), "_COMPLETE.json")) as fh:
        rows = {f["file"]: int(f["rows"]) for f in json.load(fh)["files"] if f["group"] == "g0"}
    ranked = sorted(files, key=lambda p: _u64(f"{SEED}|docmatix_file|{os.path.basename(p)}"))
    out, n = [], 0
    for p in ranked:
        if n >= rows_wanted:
            break
        out.append(p)
        n += rows[os.path.relpath(p, os.path.join(HN_BUILD, slug(source_id)))]
    return sorted(out)


def _export_file(task):
    source_id, path = task
    return [{"src": source_id, "file": os.path.basename(path), "ord": i, "key": int(rec.record_key),
             "lang": lang_for(int(rec.record_key)), "query": rec.query_text}
            for i, rec in enumerate(R.iter_records(path))]


def run_export(out: str, docmatix_rows: int, procs: int, log=print) -> dict:
    os.makedirs(out, exist_ok=True)
    tasks = [(s, p) for s in SOURCES for p in sampled_files(s, docmatix_rows)]
    counts = collections.Counter()
    path = os.path.join(out, "queries.jsonl")
    with open(path + ".tmp", "w") as fh:
        if procs <= 1:
            results = map(_export_file, tasks)
        else:
            pool = mp.Pool(procs)
            results = pool.imap(_export_file, tasks, chunksize=1)
        for rows in results:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                counts[(r["src"], r["lang"])] += 1
        if procs > 1:
            pool.close()
            pool.join()
    os.replace(path + ".tmp", path)
    summary = {"schema": SCHEMA, "step": "export", "seed": SEED, "docmatix_rows": docmatix_rows,
               "rows": sum(counts.values()), "by_source_lang": {f"{s}|{lg}": n for (s, lg), n in sorted(counts.items())}}
    with open(os.path.join(out, "export_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1)
    log(f"[export] {summary['rows']} questions -> {path}")
    return summary


# ============================================================================ build
_TR: dict | None = None
_OV = None


def load_translations(path: str) -> dict[int, tuple[str, str]]:
    out = {}
    with open(path) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("ok"):
                out[int(r["key"])] = (r["lang"], r["text"])
    return out


def default_overlap():
    from openembed.builders import visdoc_train as VT
    return VT.VisdocOverlap(HN_BUILD)


OVERLAP_FACTORY = default_overlap             # tests replace it (procs=1 runs in this process)


def _init_build(translations: str):
    global _TR, _OV
    _TR = load_translations(translations)
    _OV = OVERLAP_FACTORY()


def _build_file(task):
    source_id, path, out, index, count = task
    target = xl_id(source_id)
    stats = collections.Counter()
    rows = []
    for rec in R.iter_records(path):
        key = int(rec.record_key)
        tr = _TR.get(key)
        if tr is None:
            continue
        lang, text = tr
        rows.append((rec, lang, text))
    dropped = _OV.text_dropped([t for _, _, t in rows]) if rows else []
    shard = os.path.join(out, slug(target), "g0", f"part-{index:05d}-of-{count:05d}.tfrecord")
    os.makedirs(os.path.dirname(shard), exist_ok=True)
    n = 0
    with R.TFRecordShardWriter(shard) as w:
        for (rec, lang, text), why in zip(rows, dropped):
            if why:
                stats[f"drop:eval_query_{why}"] += 1
                continue
            new = R.RecordV2(dataset_id=target, wemm_type=rec.wemm_type, task_subtype=rec.task_subtype,
                             modality_sig=rec.modality_sig, query_text=text, instruction=rec.instruction,
                             target_image=rec.target_image,
                             neg_images=list(rec.neg_images), license=rec.license,
                             provenance=(f"{rec.provenance} | question translated from English to {LANG_NAMES[lang]} "
                                         f"by {TRANSLATOR} (source {source_id} key {int(rec.record_key)})"))
            try:
                R.assign_keys(new, source_image=rec.target_image)
            except R.RecordError as e:
                stats[f"drop:keys_{type(e).__name__}"] += 1
                continue
            problems = R.record_problems(new)
            if problems:
                stats["drop:record_problem"] += 1
                continue
            w.write(new)
            n += 1
            stats[f"rows:{lang}"] += 1
    return {"dataset_id": target, "file": os.path.relpath(shard, os.path.join(out, slug(target))), "rows": n,
            "bytes": os.path.getsize(shard), "stats": dict(stats)}


def run_build(out: str, translations: str, procs: int, log=print) -> dict:
    wanted = collections.defaultdict(set)              # source -> shard files that have translated rows
    with open(translations) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("ok"):
                wanted[r["src"]].add(r["file"])
    tasks = []
    for s in SOURCES:
        files = [p for p in source_files(s) if os.path.basename(p) in wanted[s]]
        tasks += [(s, p, out, i, len(files)) for i, p in enumerate(files)]
    infos = []
    t0 = time.time()
    if procs <= 1:
        _init_build(translations)
        results = map(_build_file, tasks)
    else:
        pool = mp.Pool(procs, initializer=_init_build, initargs=(translations,))
        results = pool.imap_unordered(_build_file, tasks, chunksize=1)
    for k, info in enumerate(results):
        infos.append(info)
        if (k + 1) % 100 == 0:
            log(f"[build] {k + 1}/{len(tasks)} files, {time.time() - t0:.0f}s")
    if procs > 1:
        pool.close()
        pool.join()
    summary = {}
    for s in SOURCES:
        target = xl_id(s)
        mine = sorted((i for i in infos if i["dataset_id"] == target), key=lambda i: i["file"])
        stats = collections.Counter()
        for i in mine:
            stats.update(i["stats"])
        files = []
        for i in mine:
            p = os.path.join(out, slug(target), i["file"])
            if i["rows"] == 0:
                os.remove(p)
                continue
            h = hashlib.sha256()
            with open(p, "rb") as fh:
                for b in iter(lambda: fh.read(1 << 22), b""):
                    h.update(b)
            files.append({"dataset_id": target, "group": "g0", "file": i["file"], "rows": i["rows"],
                          "bytes": i["bytes"], "sha256": h.hexdigest()})
        if not files:
            log(f"[build] {target}: no translated rows, nothing written")
            continue
        done = {"schema": SCHEMA, "dataset_id": target, "source_dataset": s, "translator": TRANSLATOR,
                "languages": list(LANGS), "sig": "t>i", "wemm_type": "retrieval", "task_subtype": "q2page",
                "rows": sum(f["rows"] for f in files), "bytes": sum(f["bytes"] for f in files),
                "groups": {"g0": {"rows": sum(f["rows"] for f in files), "bytes": sum(f["bytes"] for f in files),
                                  "shards": len(files)}},
                "family_counts": dict(stats), "files": files, "seed": SEED, "host": os.uname().nodename,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with open(os.path.join(out, slug(target), "_COMPLETE.json"), "w") as fh:
            json.dump(done, fh, indent=1)
        summary[target] = {k: done[k] for k in ("rows", "bytes")} | {"shards": len(files), "counts": dict(stats)}
        log(f"[build] {target}: {done['rows']} rows in {len(files)} shards, {stats}")
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--out", required=True)
    e.add_argument("--docmatix-rows", type=int, default=50_000)
    e.add_argument("--procs", type=int, default=32)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--translations", required=True)
    b.add_argument("--procs", type=int, default=32)
    a = ap.parse_args(argv)
    if a.cmd == "export":
        run_export(a.out, a.docmatix_rows, a.procs)
    else:
        print(json.dumps(run_build(a.out, a.translations, a.procs), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
