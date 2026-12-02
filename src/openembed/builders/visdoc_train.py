"""Question -> document page training rows for the VisDoc push (2026-10-10).

The 24 tasks of the MMEB-V2 VisDoc score retrieve a document page for a text question. Our registry had about 158k
such rows (DocVQA pages for the most part); these builders add the public training sets made for exactly this task.
Every build runs on the host that holds the raw files (eval-host), writes RecordV2 shards to a local directory and never
touches GCS (the upload is a separate step, as for builders/ood_twins.py).

Datasets (one per source, so that a training step, which holds one dataset, has pages of one kind, like an eval corpus)
--------
=======================  ==========================================================================================
visdoc/colpali_<src>     vidore/colpali_train_set, train split; src = pdf (Claude-written queries on web PDFs),
                         docvqa, tatdqa, infovqa (source "Infographic-VQA"), arxivqa (source "arxiv_qa")
visdoc/visrag_<src>      openbmb/VisRAG-Ret-Train-In-domain-data; src = plotqa, arxivqa, infovqa, mpdocvqa, slidevqa,
                         chartqa (the train splits of the six VisRAG test sets' sources)
visdoc/visrag_syn        openbmb/VisRAG-Ret-Train-Synthetic-data (GPT-4o queries on textbook, paper and manual pages)
visdoc/docmatix_ir       Tevatron/docmatix-ir queries (filtered Docmatix questions) on HuggingFaceM4/Docmatix pages;
                         one query per page, at most ``--max-rows`` pages (a seeded hash picks them)
visdoc/vdr_<lang>        llamaindex/vdr-multilingual-train (Apache-2.0); lang = en, es, it, de, fr (queries in that
                         language on web PDF pages; the stored negatives are page ids of other rows, not used)
=======================  ==========================================================================================

Rows: ``modality_sig`` t>i, ``query_text`` = the question verbatim, ``target_image`` = the page (JPEG and PNG kept as they are,
any other format re-encoded as JPEG quality 92 without chroma subsampling, ``JPEG_PAGE``); no explicit negatives (a
page is up to 1,280 image tokens at the default document budget, so the document geometry holds no extra pages).
``instruction`` stays empty: the registry supplies it at train time (V-VISDOC = the eval query instruction, T-NONE =
the bare page of the eval candidates).

Overlap with the VisDoc evaluation data -> groups
-------------------------------------------------
Every row is compared with ALL queries and ALL corpus pages under ``--eval-data`` (the BEIR-layout copies the harness
reads, MMEB_VISDOC_LOCAL: queries / corpus / qrels per directory), not just the task of the same source:

* **dropped**: the question's normalized text (``hashing.normalize_match_text``) equals a VisDoc eval query, or its
  13-gram Jaccard with one is >= 0.8 (texts of >= 30 normalized characters).
* **g2**: the page is the positive page of some eval query.
* **g1**: the page is some other eval corpus page.
* **g0**: no overlap.

An image matches by sha256 of the bytes or by a perceptual candidate (dHash16 <= 8, pHash <= 12, same-size thumb) that
passes the calibrated verification of the contamination scan (32x32 correlation prefilter, 128x128 pixel check,
full-resolution confirmation): the eval pages are indexed with ``contamination.index.build_index`` itself, under a task
table of the eval directories instead of the 36 image tasks. Groups go to separate shard sets, so the policy is a
choice of manifest (strict = g0). The usual contamination scan against the 36 MMEB image tasks still runs on the
shards afterwards.

    PYTHONPATH=src python3 -m openembed.builders.visdoc_train index --out O --procs 64
    PYTHONPATH=src python3 -m openembed.builders.visdoc_train build --family visrag_in --out O --procs 64

Same-document negatives (``--negatives``, 2026-10-12)
-----------------------------------------------------
The evaluation corpora of the multi-page tasks (ViDoRe v2, ViDoSeek, MMLongBench, MP-DocVQA) are mostly pages of
the same documents, which in-batch negatives of random pages never show the model. With ``--negatives`` the builder
writes, for the sets whose raw data carry a document structure, NEW datasets ``<id>_hn`` whose rows add ONE
explicit negative page (``neg_images``) from the same document: ColPali web PDFs (another page of the same PDF
directory), ColPali ArxivQA (another figure of the same paper), Docmatix-IR (another page of the same Docmatix
example) and vdr-multilingual (the first of the dataset's own mined negatives found in the same parquet file).
The negative must differ from the positive (sha256) and must not be an eval corpus page (``page_groups`` g0 only);
a row without a usable negative keeps none (the loss handles fewer than k). The other sets have no document ids
(VisRAG in-domain) or one page per document (ColPali DocVQA / TAT-DQA / InfographicVQA) and are not built. Rows,
groups and keys are otherwise the originals' (dataset_id enters the record key, so ``_hn`` rows have new keys).
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
from typing import Iterable, Mapping, Sequence

from openembed import records as R
from openembed.contamination import hashing as H
from openembed.contamination import index as IX

SCHEMA = "wemm_visdoc_train_build_v1"
SEED = 20261010
GROUPS = ("g0", "g1", "g2")
JPEG_PAGE = {"format": "JPEG", "quality": 92, "subsampling": 0}
TEXT_JACCARD = 0.8
BATCH = 256                       # rows per signature / matching batch inside a worker

RAW = "/data/omni_data_raw"
BUILD = "/data/omni_build/visdoc"
EVAL_DATA = "/data/MMEB/visdoc-tasks/data"

L_COLPALI = ("vidore/colpali_train_set (ColPali training set; card states no license): DocVQA, InfographicVQA, "
             "TAT-DQA and ArxivQA train splits under their own terms, plus web PDFs with Claude-generated queries")
L_VISRAG_IN = ("openbmb/VisRAG-Ret-Train-In-domain-data (card states no license): the train splits of ArxivQA, ChartQA, "
               "MP-DocVQA, InfographicVQA, PlotQA and SlideVQA under their own terms")
L_VISRAG_SYN = ("openbmb/VisRAG-Ret-Train-Synthetic-data (card states no license): pages of OpenStax textbooks, ICML / "
                "NeurIPS 2023 papers and manualslib manuals with GPT-4o-generated queries")
L_DOCMATIX = ("Tevatron/docmatix-ir (MIT) queries on HuggingFaceM4/Docmatix (MIT) pages; Docmatix pages come from the "
              "PDFA collection (Industry Documents Library / Common Crawl PDFs) under their own terms")
L_VDR = ("llamaindex/vdr-multilingual-train (Apache-2.0): pages of public web PDFs with synthetic queries in English, "
         "Spanish, Italian, German and French")
VDR_LANGS = ("en", "es", "it", "de", "fr")

COLPALI_SOURCES = {"pdf": "pdf", "docvqa": "docvqa", "tatdqa": "tatdqa", "Infographic-VQA": "infovqa",
                   "arxiv_qa": "arxivqa"}
VISRAG_SOURCES = {"PlotQA": "plotqa", "ArxivQA": "arxivqa", "InfoVQA": "infovqa", "MP-DocVQA": "mpdocvqa",
                  "SlideVQA": "slidevqa", "ChartQA": "chartqa"}
FAMILIES = ("colpali", "visrag_in", "visrag_syn", "docmatix_ir", "vdr")
NEG_SUFFIX = "_hn"                      # the same-document-negative variant of a dataset (--negatives)
NEG_ELIGIBLE = frozenset({"visdoc/colpali_pdf", "visdoc/colpali_arxivqa", "visdoc/docmatix_ir"}
                         | {f"visdoc/vdr_{lang}" for lang in VDR_LANGS})
NEG_CANDS = 4                           # candidate pages kept per document in the pre-pass (ColPali)
NEGATIVES = False                       # set by --negatives before the workers fork


def neg_id(dataset_id: str) -> str:
    return dataset_id + NEG_SUFFIX


def base_id(dataset_id: str) -> str:
    return dataset_id[: -len(NEG_SUFFIX)] if dataset_id.endswith(NEG_SUFFIX) else dataset_id


def dataset_ids(family: str) -> list[str]:
    if NEGATIVES:
        return [neg_id(d) for d in _base_dataset_ids(family) if d in NEG_ELIGIBLE]
    return _base_dataset_ids(family)


def _base_dataset_ids(family: str) -> list[str]:
    if family == "colpali":
        return [f"visdoc/colpali_{s}" for s in sorted(set(COLPALI_SOURCES.values()))]
    if family == "visrag_in":
        return [f"visdoc/visrag_{s}" for s in sorted(set(VISRAG_SOURCES.values()))]
    if family == "visrag_syn":
        return ["visdoc/visrag_syn"]
    if family == "docmatix_ir":
        return ["visdoc/docmatix_ir"]
    if family == "vdr":
        return [f"visdoc/vdr_{lang}" for lang in VDR_LANGS]
    raise ValueError(f"unknown family {family!r}")


def license_for(dataset_id: str) -> str:
    dataset_id = base_id(dataset_id)
    if dataset_id.startswith("visdoc/colpali_"):
        return L_COLPALI
    if dataset_id == "visdoc/visrag_syn":
        return L_VISRAG_SYN
    if dataset_id.startswith("visdoc/visrag_"):
        return L_VISRAG_IN
    if dataset_id == "visdoc/docmatix_ir":
        return L_DOCMATIX
    if dataset_id.startswith("visdoc/vdr_"):
        return L_VDR
    raise ValueError(dataset_id)


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def _u64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def image_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    if data[:4] in (b"GIF8",):
        return "gif"
    return "bin"


def page_bytes(data: bytes) -> bytes:
    """The page as stored in the shards: JPEG and PNG bytes verbatim, anything else re-encoded with ``JPEG_PAGE``.
    (The ColPali, VisRAG in-domain and VisRAG synthetic builds of 2026-10-10 re-encoded PNG too: VisRAG synthetic's
    PNG pages, 868 KB on average, became JPEGs of about the same size; Docmatix onwards keeps PNG.)"""
    if image_ext(data) in ("jpg", "png"):
        return data
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, **JPEG_PAGE)
    return buf.getvalue()


def _cell_bytes(cell) -> bytes:
    if isinstance(cell, dict):
        return bytes(cell.get("bytes") or b"")
    return bytes(cell or b"")


# ============================================================================ eval side
def eval_dirs(eval_data: str) -> list[str]:
    """The BEIR-layout directories under ``eval_data`` (superseded copies, renamed *.unfixed_*, are skipped)."""
    out = []
    for d in sorted(os.listdir(eval_data)):
        p = os.path.join(eval_data, d)
        if "unfixed" in d or not os.path.isdir(p):
            continue
        if glob.glob(os.path.join(p, "corpus", "*.parquet")) and glob.glob(os.path.join(p, "queries", "*.parquet")):
            out.append(d)
    return out


def extract_eval(eval_data: str, pages_root: str, log=print) -> tuple[dict, dict]:
    """Write every eval corpus page to ``pages_root/<dir>/<corpus-id>.<ext>`` (bytes verbatim) and return
    (items for ``index.build_index``, extra: positive page paths per directory and query counts)."""
    import pyarrow.parquet as pq
    images, texts, tasks, positives = [], {}, {}, {}
    for d in eval_dirs(eval_data):
        base = os.path.join(eval_data, d)
        qfiles = sorted(glob.glob(os.path.join(base, "queries", "*.parquet")))
        cfiles = sorted(glob.glob(os.path.join(base, "corpus", "*.parquet")))
        rfiles = sorted(glob.glob(os.path.join(base, "qrels", "*.parquet")))
        n_q = 0
        for f in qfiles:
            for q in pq.read_table(f, columns=["query"]).column("query").to_pylist():
                if q and str(q).strip():
                    texts[(d, "query", str(q))] = 1
                    n_q += 1
        pos = set()
        for f in rfiles:
            t = pq.read_table(f).to_pydict()
            for cid, sc in zip(t["corpus-id"], t.get("score", [1] * len(t["corpus-id"]))):
                if sc is None or sc > 0:
                    pos.add(str(cid))
        os.makedirs(os.path.join(pages_root, d), exist_ok=True)
        n_c = 0
        for f in cfiles:
            pf = pq.ParquetFile(f)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["corpus-id", "image"])
                for cid, cell in zip(t.column("corpus-id").to_pylist(), t.column("image").to_pylist()):
                    data = _cell_bytes(cell)
                    if not data:
                        continue
                    cid = str(cid)
                    name = re.sub(r"[^A-Za-z0-9._-]", "_", cid)
                    if len(name) > 120:                  # SlideVQA ids run past the 255-byte file name limit
                        name = f"{name[:80]}__{hashlib.sha1(cid.encode()).hexdigest()[:16]}"
                    rel = f"{d}/{name}.{image_ext(data)}"
                    full = os.path.join(pages_root, rel)
                    if not os.path.exists(full):
                        with open(full + ".tmp", "wb") as fh:
                            fh.write(data)
                        os.replace(full + ".tmp", full)
                    images.append({"path": rel, "task": d, "roles": IX.ROLE_CAND, "texts": []})
                    if cid in pos:
                        positives.setdefault(d, []).append(rel)
                    n_c += 1
        tasks[d] = {"parser": "visdoc", "type": "retrieval", "rows": n_q,
                    "files": [{"name": os.path.relpath(f, eval_data), "sha256": sha256_file(f)}
                              for f in qfiles + cfiles + rfiles]}
        log(f"[eval] {d}: {n_q} queries, {n_c} pages, {len(positives.get(d, []))} positive pages")
    items = {"version": IX.INDEX_VERSION, "tasks": tasks,
             "images": sorted(images, key=lambda x: x["path"]),
             "texts": [{"task": t, "role": r, "text": s} for (t, r, s) in sorted(texts)]}
    return items, {"positives": positives, "dirs": sorted(tasks)}


def _use_eval_tasks(tasks: Sequence[str]) -> None:
    """Point the index module's task table at the eval directories (this process only): build_index and EvalIndex
    look the table up at call time, so the 36-task index code serves the VisDoc pages unchanged."""
    IX.EVAL_TASKS = tuple(tasks)
    IX.EVAL_TASK_TYPE = {t: "retrieval" for t in tasks}


def build_eval_index(eval_data: str, out: str, procs: int, log=print) -> dict:
    pages_root = os.path.join(out, "_eval_pages")
    items, extra = extract_eval(eval_data, pages_root, log=log)
    _use_eval_tasks(extra["dirs"])
    idx_dir = os.path.join(out, "_eval_index")
    manifest = IX.build_index(items, pages_root, idx_dir, procs=procs, log=log)
    with open(os.path.join(idx_dir, "visdoc_extra.json"), "w") as fh:
        json.dump(extra, fh)
    log(f"[eval] index: {manifest['counts']}")
    return manifest


class VisdocOverlap:
    """Groups rows against the VisDoc eval index written by :func:`build_eval_index`."""

    def __init__(self, out: str):
        idx_dir = os.path.join(out, "_eval_index")
        with open(os.path.join(idx_dir, "visdoc_extra.json")) as fh:
            extra = json.load(fh)
        _use_eval_tasks(extra["dirs"])
        self.ev = IX.EvalIndex(idx_dir, image_root=os.path.join(out, "_eval_pages"))
        pos_paths = {p for ps in extra["positives"].values() for p in ps}
        self.pos_idx = {i for i, p in enumerate(self.ev.paths) if p in pos_paths}
        self.query_norms = set(self.ev.norm_texts)       # every eval text is a query here

    def text_dropped(self, queries: Sequence[str]) -> list[str]:
        """'' or the reason, per query."""
        norms = [H.normalize_match_text(q or "") for q in queries]
        out = ["text_exact" if n and n in self.query_norms else "" for n in norms]
        long_ = [i for i, n in enumerate(norms) if not out[i] and len(n) >= self.ev.params.text_min_chars]
        if long_:
            for m in self.ev.match_texts([norms[i] for i in long_], jaccard=TEXT_JACCARD):
                out[long_[m.row]] = out[long_[m.row]] or m.kind
        return out

    def page_groups(self, pages: Sequence[bytes]) -> tuple[list[str], list[str]]:
        """(group, how) per page: g2 positive page, g1 other eval page, g0 none."""
        sigs = [H.image_signature(b) for b in pages]
        arr = H.sigs_to_arrays(sigs)
        groups, how = ["g0"] * len(pages), [""] * len(pages)
        for m in self.ev.match_images(arr, image_bytes=pages):
            g = "g2" if m.eval_idx in self.pos_idx else "g1"
            if groups[m.row] == "g0" or (g == "g2" and groups[m.row] == "g1"):
                groups[m.row] = g
                how[m.row] = f"{m.kind}:{self.ev.paths[m.eval_idx]}"
        return groups, how


_OVERLAP: VisdocOverlap | None = None


def _overlap(out: str) -> VisdocOverlap:
    global _OVERLAP
    if _OVERLAP is None:
        _OVERLAP = VisdocOverlap(out)
    return _OVERLAP


# ============================================================================ sources
def colpali_files(raw: str) -> list[str]:
    return sorted(glob.glob(os.path.join(raw, "colpali_train_set", "data", "train-*.parquet")))


def visrag_in_files(raw: str) -> list[str]:
    return sorted(glob.glob(os.path.join(raw, "visrag_in", "data", "train-*.parquet")))


def visrag_syn_files(raw: str) -> list[str]:
    return sorted(glob.glob(os.path.join(raw, "visrag_syn", "data", "train-*.parquet")))


def docmatix_files(raw: str) -> list[str]:
    return sorted(glob.glob(os.path.join(raw, "docmatix", "data", "train-*.parquet")))


def vdr_files(raw: str) -> list[str]:
    return sorted(f for lang in VDR_LANGS for f in glob.glob(os.path.join(raw, "vdr_multilingual", lang, "train-*.parquet")))


def iter_parquet_rows(path: str, family: str):
    """(row index, dataset_id, query, image bytes, provenance) of one parquet file of a parquet family."""
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    names = pf.schema_arrow.names
    cols = ["query", "image", "source", "id", "language"] + [c for c in ("image_filename", "negatives") if c in names]
    i = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=[c for c in cols if c in names]).to_pydict()
        for k in range(len(t["query"])):
            src = t.get("source", [""] * len(t["query"]))[k] or ""
            extra = None                           # --negatives: the row's document structure
            if family == "colpali":
                if src not in COLPALI_SOURCES:
                    raise ValueError(f"{path} row {i}: unknown ColPali source {src!r}")
                did = f"visdoc/colpali_{COLPALI_SOURCES[src]}"
                fn = str(t.get("image_filename", [""] * len(t["query"]))[k] or "")
                prov = f"colpali:{os.path.basename(path)}#{i}|src={src}|file={fn}"
                if src == "pdf" and "/" in fn:
                    extra = "pdf:" + fn.rsplit("/", 2)[-2]            # .../pages_extracted/<domain>/<pdf>/page_N.jpg
                elif src == "arxiv_qa" and fn:
                    extra = "arxiv:" + os.path.basename(fn).rsplit("_", 1)[0]   # <paper>_<figure>.jpg
            elif family == "visrag_in":
                if src not in VISRAG_SOURCES:
                    raise ValueError(f"{path} row {i}: unknown VisRAG source {src!r}")
                did = f"visdoc/visrag_{VISRAG_SOURCES[src]}"
                prov = f"visrag_in:{os.path.basename(path)}#{i}|src={src}"
            elif family == "visrag_syn":
                did = "visdoc/visrag_syn"
                prov = f"visrag_syn:{os.path.basename(path)}#{i}|src={src}"
            elif family == "vdr":
                lang = t.get("language", [""] * len(t["query"]))[k] or ""
                if lang not in VDR_LANGS:
                    raise ValueError(f"{path} row {i}: unknown vdr language {lang!r}")
                did = f"visdoc/vdr_{lang}"
                rid = str(t.get("id", [""] * len(t["query"]))[k] or "")
                prov = f"vdr:{rid}|{os.path.basename(os.path.dirname(path))}/{os.path.basename(path)}#{i}"
                extra = (rid, _id_list(t.get("negatives", [None] * len(t["query"]))[k]))
            else:
                raise ValueError(family)
            yield i, did, t["query"][k] or "", _cell_bytes(t["image"][k]), prov, extra
            i += 1


def _id_list(cell) -> list[str]:
    """The vdr ``negatives`` cell: a list of ids, or its string form."""
    if cell is None:
        return []
    if isinstance(cell, (list, tuple)):
        return [str(x) for x in cell]
    try:
        import ast
        v = ast.literal_eval(str(cell))
        return [str(x) for x in v] if isinstance(v, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return []


# ---------------------------------------------------------------------------- negative candidates (--negatives)
# Pages of one ColPali document (and the vdr pages a row's mined negatives name) sit in several parquet files, so a
# per-file search found a negative for 37% of the ColPali PDF rows and none for ArxivQA (smoke, 2026-10-12). The
# pre-pass reads every file once (one pickle per file under ``<out>/_negcands/<family>/_files/``) and merges them into
# the candidate store: ``pages.bin`` (the page bytes, appended) and ``index.pkl`` (key -> [(sha256, offset, length)]),
# keyed by document (ColPali: up to NEG_CANDS distinct pages) or by referenced page id (vdr), looked up by the build
# workers. One flat file instead of a pickle per key: the vdr store holds 367k pages (79 GB), and the shared build
# host wrote small files at 43 per second (2026-10-12).
_NEGCANDS: dict = {}                              # store root -> its loaded index (once per process)


def negcand_index(out: str, family: str) -> dict:
    import pickle
    root = os.path.join(out, "_negcands", family)
    ix = _NEGCANDS.get(root)
    if ix is None:
        if not os.path.exists(os.path.join(root, "_DONE")):
            raise RuntimeError(f"candidate store of {family} not built under {root}")
        with open(os.path.join(root, "index.pkl"), "rb") as fh:
            ix = pickle.load(fh)
        _NEGCANDS[root] = ix
    return ix


def _prepass_file(task: tuple) -> dict:
    """One parquet file -> its per-key candidates, pickled under <out>/_negcands/<family>/_files/<index>.pkl."""
    import pickle
    family, out, path, index, wanted = task
    dst = os.path.join(out, "_negcands", family, "_files", f"{index:05d}.pkl")
    if os.path.exists(dst):
        return {"index": index, "cached": True}
    found: dict[str, list] = {}
    for b in iter_parquet_rows(path, family):
        if b[1] not in NEG_ELIGIBLE or not b[3] or b[5] is None:
            continue
        if family == "colpali":
            key = b[5]
        else:
            key = b[5][0]
            if key not in wanted:
                continue
        sha = hashlib.sha256(b[3]).digest()
        lst = found.setdefault(key, [])
        if len(lst) < NEG_CANDS and all(sha != x[0] for x in lst):
            lst.append((sha, b[3]))
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst + ".tmp", "wb") as fh:
        pickle.dump(found, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(dst + ".tmp", dst)
    return {"index": index, "keys": len(found), "pages": sum(len(v) for v in found.values())}


def negative_prepass(family: str, out: str, files: Sequence[str], procs: int, log=print) -> None:
    """Build the candidate store of a family (idempotent: the merged store is marked by _DONE)."""
    import pickle
    import pyarrow.parquet as pq
    root = os.path.join(out, "_negcands", family)
    if os.path.exists(os.path.join(root, "_DONE")) and os.path.exists(os.path.join(root, "index.pkl")):
        log(f"[neg] {family}: candidate store ready under {root}")
        return
    wanted: set = set()
    if family == "vdr":                                 # the ids a row's negatives list names, among the dataset's ids
        ids, refs = set(), []
        for path in files:
            t = pq.ParquetFile(path).read(columns=["id", "negatives"]).to_pydict()
            ids.update(str(x) for x in t["id"])
            refs.extend(_id_list(n)[:NEG_CANDS] for n in t["negatives"])
        wanted = {n for lst in refs for n in lst if n in ids}
        log(f"[neg] vdr: {len(ids):,} ids, {len(wanted):,} referenced as a negative (first {NEG_CANDS} per row)")
    t0 = time.time()
    jobs = [(family, out, f, k, wanted) for k, f in enumerate(files)]
    with mp.get_context("fork").Pool(procs) as pool:
        for k, info in enumerate(pool.imap_unordered(_prepass_file, jobs), 1):
            if k % 16 == 0 or k == len(jobs):
                log(f"[neg] {family}: pre-pass {k}/{len(jobs)} files, {time.time() - t0:.0f} s")
    # Merge file by file: the accepted pages are appended to pages.bin, only the index stays in memory (the first
    # version accumulated the pages of a family in one process, which the shared build host could not hold).
    index: dict[str, list] = {}
    n_pages = off = 0
    with open(os.path.join(root, "pages.bin.tmp"), "wb") as out_fh:
        for k in range(len(files)):
            with open(os.path.join(root, "_files", f"{k:05d}.pkl"), "rb") as fh:
                part = pickle.load(fh)
            for key, lst in part.items():
                ents = index.setdefault(key, [])
                for sha, data in lst:
                    if len(ents) < NEG_CANDS and all(sha != e[0] for e in ents):
                        out_fh.write(data)
                        ents.append((sha, off, len(data)))
                        off += len(data)
                        n_pages += 1
            del part
            if (k + 1) % 16 == 0 or k + 1 == len(files):
                log(f"[neg] {family}: merge {k + 1}/{len(files)} files, {len(index):,} keys, {n_pages:,} pages, "
                    f"{off / 2**30:.1f} GiB, {time.time() - t0:.0f} s")
    os.replace(os.path.join(root, "pages.bin.tmp"), os.path.join(root, "pages.bin"))
    with open(os.path.join(root, "index.pkl.tmp"), "wb") as fh:
        pickle.dump(index, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(os.path.join(root, "index.pkl.tmp"), os.path.join(root, "index.pkl"))
    with open(os.path.join(root, "_DONE"), "w") as fh:
        json.dump({"keys": len(index), "pages": n_pages, "bytes": off, "files": len(files),
                   "seconds": round(time.time() - t0)}, fh)
    log(f"[neg] {family}: candidate store {len(index):,} keys, {n_pages:,} pages, {off / 2**30:.1f} GiB, "
        f"{time.time() - t0:.0f} s")


def load_negcands(out: str, family: str, key: str) -> list:
    """The stored candidate pages of a key, [(sha256, page bytes)]; [] for a key without any."""
    ents = negcand_index(out, family).get(key)
    if not ents:
        return []
    with open(os.path.join(out, "_negcands", family, "pages.bin"), "rb") as fh:
        res = []
        for sha, pos, n in ents:
            fh.seek(pos)
            res.append((sha, fh.read(n)))
    return res


# ---------------------------------------------------------------------------- Docmatix-IR
def docmatix_layout(files: Sequence[str]) -> list[int]:
    """Cumulative example counts: example index e lives in files[k] with offset[k] <= e < offset[k + 1]."""
    import pyarrow.parquet as pq
    off = [0]
    for f in files:
        off.append(off[-1] + pq.ParquetFile(f).metadata.num_rows)
    return off


def docmatix_plan(ir_jsonl: str, offsets: Sequence[int], max_rows: int, seed: int = SEED) -> dict[int, list]:
    """file index -> [(row in file, image index, query_id, query)]: the FIRST query of every positive page, then a
    seeded hash keeps at most ``max_rows`` pages. Only the first positive of a query is used."""
    import bisect
    first: dict[tuple[int, int], tuple[str, str]] = {}
    with open(ir_jsonl, encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            pos = r.get("positive_passages") or []
            if not pos:
                continue
            ex, _, im = str(pos[0]["docid"]).partition("_")
            key = (int(ex), int(im or 0))
            if key not in first:
                first[key] = (str(r["query_id"]), r.get("query") or "")
    keys = sorted(first, key=lambda k: _u64(f"{seed}|dmx|{k[0]}_{k[1]}"))[:max_rows]
    per_file: dict[int, list] = collections.defaultdict(list)
    for ex, im in keys:
        k = bisect.bisect_right(offsets, ex) - 1
        if not 0 <= k < len(offsets) - 1:
            continue
        qid, q = first[(ex, im)]
        per_file[k].append((ex - offsets[k], im, qid, q))
    for k in per_file:
        per_file[k].sort()
    return per_file


def iter_docmatix_rows(path: str, todo: Sequence[tuple], stats: collections.Counter):
    """Rows of one Docmatix file for the planned (row, image index, query_id, query) tuples; checks that the query is
    the Docmatix question it claims to be (query_id = <example>_<question index>)."""
    import pyarrow.parquet as pq
    if not todo:
        return
    want = collections.defaultdict(list)
    for row, im, qid, q in todo:
        want[row].append((im, qid, q))
    pf = pq.ParquetFile(path)
    base = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        if not any(base <= r < base + n for r in want):
            base += n
            continue
        t = pf.read_row_group(rg, columns=["images", "texts"]).to_pydict()
        for j in range(n):
            for im, qid, q in want.get(base + j, ()):
                imgs = t["images"][j] or []
                txts = t["texts"][j] or []
                qi = int(qid.partition("_")[2] or -1)
                user = (txts[qi] or {}).get("user", "") if 0 <= qi < len(txts) else ""
                same = H.normalize_match_text(user) == H.normalize_match_text(q)
                stats["query_check_same" if same else "query_check_differs"] += 1
                if im >= len(imgs):
                    stats["drop:image_index_out_of_range"] += 1
                    continue
                neg = None
                if NEGATIVES and len(imgs) > 1:         # another page of the same Docmatix example
                    others = [k for k in range(len(imgs)) if k != im]
                    neg = _cell_bytes(imgs[others[_u64(f"{SEED}|dneg|{base + j}|{im}") % len(others)]])
                yield base + j, "visdoc/docmatix_ir", q, _cell_bytes(imgs[im]), \
                    f"docmatix_ir:{qid}|page={os.path.basename(path)}#{base + j}#{im}|question_check={int(same)}", neg
        base += n


# ============================================================================ build
def shard_path(out: str, dataset_id: str, group: str, index: int, count: int) -> str:
    return os.path.join(out, slug(dataset_id), group, f"part-{index:05d}-of-{count:05d}.tfrecord")


def image_problem(data: bytes) -> str:
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            im.verify()
    except Exception as e:  # noqa: BLE001
        return f"undecodable:{type(e).__name__}"
    return "" if min(w, h) >= 2 else f"too_small:{w}x{h}"


def make_record(dataset_id: str, query: str, page: bytes, provenance: str,
                neg_page: bytes | None = None) -> tuple[R.RecordV2 | None, str]:
    rec = R.RecordV2(dataset_id=dataset_id, wemm_type="retrieval", task_subtype="q2page", modality_sig="t>i",
                     query_text=query, target_image=page, license=license_for(dataset_id), provenance=provenance,
                     neg_images=[neg_page] if neg_page else [])
    try:
        R.assign_keys(rec, source_image=page)
    except R.RecordError as e:
        return None, f"keys:{type(e).__name__}"
    problems = R.record_problems(rec)
    if problems:
        return None, "record_problem:" + problems[0][:80]
    return rec, ""


def build_file(task: tuple) -> dict:
    """One input file -> its rows of every dataset and group, each (dataset, group) in its own shard."""
    family, out, path, index, count, todo = task
    done = os.path.join(out, "_done", family, f"{index:05d}.json")
    if os.path.exists(done):
        with open(done) as fh:
            return json.load(fh)
    ov = _overlap(out)
    stats: collections.Counter = collections.Counter()
    seen: set = set()
    buf: dict[tuple[str, str], list] = collections.defaultdict(list)
    rows = iter_docmatix_rows(path, todo, stats) if family == "docmatix_ir" else iter_parquet_rows(path, family)
    def pick_negative(b, sha):
        """Raw bytes of the same-document negative of row b (positive sha256 = sha), or None: the candidate store of
        negative_prepass (ColPali: another page of the document; vdr: the first mined negative with a stored page)."""
        extra = b[5] if len(b) > 5 else None
        if family == "docmatix_ir":
            return extra
        if family == "colpali":
            opts = [x for x in load_negcands(out, family, extra) if x[0] != sha] if extra else []
            return opts[_u64(f"{SEED}|neg|{b[1]}|{b[0]}") % len(opts)][1] if opts else None
        if family == "vdr":
            for nid in (extra[1][:NEG_CANDS] if extra else []):
                for x in load_negcands(out, family, nid):
                    if x[0] != sha:
                        return x[1]
        return None

    def flush(batch):
        dropped = ov.text_dropped([b[2] for b in batch])
        keep = []
        for b, why in zip(batch, dropped):
            if why:
                stats[f"drop:eval_query_{why}"] += 1
            else:
                keep.append(b)
        if not keep:
            return
        pages, originals, ok = [], [], []
        for b in keep:
            data = b[3]
            why = image_problem(data) if data else "empty"
            if why:
                stats[f"drop:image_{why}"] += 1
                continue
            try:
                pages.append(page_bytes(data))
            except Exception as e:  # noqa: BLE001
                stats[f"drop:reencode_{type(e).__name__}"] += 1
                continue
            originals.append(data)
            ok.append(b)
        if not ok:
            return
        groups, how = ov.page_groups(originals)          # the source bytes: an identical file matches by sha256
        negs = [None] * len(ok)
        if NEGATIVES:
            raw_negs = [pick_negative(b, hashlib.sha256(o).digest()) for b, o in zip(ok, originals)]
            idx = [k for k, n in enumerate(raw_negs) if n]
            if idx:
                ngroups, _ = ov.page_groups([raw_negs[k] for k in idx])   # never an eval corpus page
                for k, ng in zip(idx, ngroups):
                    if ng != "g0":
                        stats["neg:dropped_eval_page"] += 1
                        continue
                    if image_problem(raw_negs[k]):
                        stats["neg:dropped_undecodable"] += 1
                        continue
                    try:
                        negs[k] = page_bytes(raw_negs[k])
                    except Exception as e:  # noqa: BLE001
                        stats[f"neg:reencode_{type(e).__name__}"] += 1
        for b, page, g, h, neg in zip(ok, pages, groups, how, negs):
            i, did, query, _, prov = b[:5]
            q = query.strip()
            key = (did, H.normalize_match_text(q), hashlib.sha256(page).digest())
            if key in seen:
                stats["drop:duplicate_query_page"] += 1
                continue
            seen.add(key)
            if neg is not None and hashlib.sha256(neg).digest() == hashlib.sha256(page).digest():
                stats["neg:equals_positive"] += 1
                neg = None
            stats[f"neg:{'with' if neg else 'without'}:{did}"] += 1
            rec, why = make_record(did, q, page, prov + f"|group={g}" + (f"|overlap={h}" if h else "")
                                   + f"|neg={int(neg is not None)}", neg_page=neg)
            if rec is None:
                stats[f"drop:{why}"] += 1
                continue
            buf[(did, g)].append(rec)
            stats[f"rows:{did}:{g}"] += 1

    batch = []
    for b in rows:
        if not (b[2] or "").strip():
            stats["drop:query_empty"] += 1
            continue
        if NEGATIVES:                                 # the _hn datasets: only the sets with a document structure
            if b[1] not in NEG_ELIGIBLE:
                stats["drop:not_in_negative_scope"] += 1
                continue
            b = (b[0], neg_id(b[1])) + tuple(b[2:])
        batch.append(b)
        if len(batch) >= BATCH:
            flush(batch)
            batch = []
    if batch:
        flush(batch)
    files = []
    for (did, g), recs in sorted(buf.items()):
        recs.sort(key=lambda r: _u64(f"{SEED}|order|{r.record_key}"))
        p = shard_path(out, did, g, index, count)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        keys = set()
        with R.TFRecordShardWriter(p, overwrite=True) as w:
            for rec in recs:
                if rec.record_key in keys:
                    stats["drop:duplicate_record_key"] += 1
                    continue
                keys.add(rec.record_key)
                w.write(rec)
            n, nbytes = w.records, w.bytes_written
        files.append({"dataset_id": did, "group": g, "file": os.path.relpath(p, os.path.join(out, slug(did))),
                      "rows": n, "bytes": nbytes, "sha256": sha256_file(p)})
    info = {"family": family, "input": path, "index": index, "files": files, "counts": dict(stats)}
    os.makedirs(os.path.dirname(done), exist_ok=True)
    with open(done + ".tmp", "w") as fh:
        json.dump(info, fh)
    os.replace(done + ".tmp", done)
    return info


def run_build(family: str, out: str, procs: int, *, raw: str = RAW, max_rows: int = 1_000_000,
              limit_files: int = 0, log=print) -> dict:
    if not os.path.exists(os.path.join(out, "_eval_index", "manifest.json")):
        raise FileNotFoundError(f"no eval index under {out}/_eval_index: run the index step first")
    if family == "docmatix_ir":
        files = docmatix_files(raw)
        offsets = docmatix_layout(files)
        per_file = docmatix_plan(os.path.join(raw, "docmatix_ir", "train.jsonl"), offsets, max_rows)
        log(f"[plan] docmatix_ir: {offsets[-1]:,} examples in {len(files)} files, "
            f"{sum(len(v) for v in per_file.values()):,} pages planned")
        todo = [per_file.get(k, []) for k in range(len(files))]
    else:
        files = {"colpali": colpali_files, "visrag_in": visrag_in_files, "visrag_syn": visrag_syn_files,
                 "vdr": vdr_files}[family](raw)
        todo = [None] * len(files)
    if not files:
        raise FileNotFoundError(f"no input files for {family} under {raw}")
    if limit_files:
        files, todo = files[:limit_files], todo[:limit_files]
    if NEGATIVES and family in ("colpali", "vdr"):
        negative_prepass(family, out, files, procs, log=log)
    jobs = [(family, out, f, k, len(files), todo[k]) for k, f in enumerate(files)]
    t0 = time.time()
    infos = []
    _overlap(out)                                   # load once before forking: the workers share it
    with mp.get_context("fork").Pool(procs) as pool:
        for k, info in enumerate(pool.imap_unordered(build_file, jobs), 1):
            infos.append(info)
            if k % 8 == 0 or k == len(jobs):
                rows = sum(f["rows"] for i in infos for f in i["files"])
                log(f"[build] {family}: {k}/{len(jobs)} files, {rows:,} rows, {time.time() - t0:.0f} s")
    return finalize(family, out, infos, log=log)


def finalize(family: str, out: str, infos: Sequence[Mapping], log=print) -> dict:
    counts: collections.Counter = collections.Counter()
    by_ds: dict[str, list] = collections.defaultdict(list)
    for i in infos:
        counts.update(i["counts"])
        for f in i["files"]:
            by_ds[f["dataset_id"]].append(f)
    summary = {}
    for did in dataset_ids(family):
        fs = sorted(by_ds.get(did, []), key=lambda f: f["file"])
        groups = {}
        for g in GROUPS:
            gf = [f for f in fs if f["group"] == g]
            if gf:
                groups[g] = {"rows": sum(f["rows"] for f in gf), "bytes": sum(f["bytes"] for f in gf),
                             "shards": len(gf)}
        comp = {"schema": SCHEMA, "dataset_id": did, "family": family, "license": license_for(did),
                "sig": "t>i", "wemm_type": "retrieval", "task_subtype": "q2page",
                "rows": sum(f["rows"] for f in fs), "bytes": sum(f["bytes"] for f in fs), "groups": groups,
                "family_counts": dict(counts), "files": fs, "seed": SEED, "host": os.uname().nodename,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        d = os.path.join(out, slug(did))
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "_COMPLETE.json"), "w") as fh:
            json.dump(comp, fh, indent=1)
        summary[did] = {g: v["rows"] for g, v in groups.items()}
    drops = {k: v for k, v in counts.items() if k.startswith("drop:") or k.startswith("query_check")}
    log(f"[build] {family}: {summary}; drops {drops}")
    return {"datasets": summary, "drops": drops}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("index", "build"))
    ap.add_argument("--family", choices=FAMILIES)
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--eval-data", default=EVAL_DATA)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--max-rows", type=int, default=1_000_000, help="Docmatix-IR: pages kept (one query each)")
    ap.add_argument("--limit-files", type=int, default=0, help="first N input files only (smoke)")
    ap.add_argument("--negatives", action="store_true",
                    help="build the <id>_hn datasets: one same-document negative page per row (see the module doc)")
    a = ap.parse_args(argv)
    global NEGATIVES
    NEGATIVES = bool(a.negatives)
    os.makedirs(a.out, exist_ok=True)
    if a.step == "index":
        build_eval_index(a.eval_data, a.out, a.procs)
        return 0
    if not a.family:
        ap.error("build needs --family")
    run_build(a.family, a.out, a.procs, raw=a.raw, max_rows=a.max_rows, limit_files=a.limit_files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
