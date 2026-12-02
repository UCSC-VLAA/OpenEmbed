"""MMEB-v2 image-task eval index: build, save/load, and lookups.

Source of truth
---------------
* Metadata: ``ziyjiang/MMEB_Test_Instruct`` parquets (``<Task>/test-*.parquet``; columns
  ``qry_text, qry_img_path, tgt_text[], tgt_img_path[], qry_inst, tgt_inst``). Row r's positive
  candidate is ``tgt_*[0]`` (the harness' ``label_name = cand_names[0]``).
* Images: ``mmeb_v1.tar.gz`` extracted; ``<image_root>/<qry_img_path|tgt_img_path>``.

What is indexed
---------------
* **Every referenced image** (query and candidate roles, deduplicated by path) with the
  signatures of :mod:`hashing` plus its task, role bitmask and the eval texts it is paired with
  (``image_texts``, used by the image+text drop rule):
    - as a query image: the row's ``qry_text``; for i2t tasks also the positive caption;
    - as a row's positive target: the row's ``qry_text`` and ``tgt_text[0]`` (if any);
    - as any candidate with its own text (WebQA/EDIS/OVEN/RefCOCO-Matching): that text.
  VQA answers and class labels are never paired (short answers are ignored by design).
* **Every eval text** (qry_text and tgt_text, deduplicated after normalization) with task,
  role and a *family*. Only texts of the risky families -- caption (MSCOCO), news
  (VisualNews, N24News, EDIS), dialog (VisDial), wiki (WebQA, OVEN candidates), nq
  (Wiki-SS-NQ) -- can block a training record on a text-only match; the rest ("other": VQA
  questions, edit modifications, grounding expressions) are indexed for reporting and for the
  image+text rule. Class labels (image_cls candidates) and VQA answers are not indexed as texts.
  Texts shorter than ``MatchParams.text_min_chars`` after normalization never match text-only.

On disk (``<out>/``)
--------------------
``manifest.json`` (versions, params, counts, file sha256, generic instruction list),
``images.npz`` (signature columns), ``images.json.gz`` (paths, per-image paired text ids),
``texts.npz`` (row table + MinHash signatures + ragged shingles), ``texts.json.gz`` (normalized
text per text id + one raw example), ``items.json.gz`` (the extracted metadata, for audit).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np

if __package__ in (None, ""):                   # python3 src/openembed/contamination/index.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from openembed.contamination import hashing as H

INDEX_VERSION = "contam_index_v1"

# ----------------------------------------------------------------------------- eval task table
EVAL_TASK_PARSER: dict[str, str] = {
    "ImageNet-1K": "image_cls", "ImageNet-A": "image_cls", "ImageNet-R": "image_cls",
    "ObjectNet": "image_cls", "Country211": "image_cls", "N24News": "image_cls",
    "HatefulMemes": "image_cls", "VOC2007": "image_cls", "SUN397": "image_cls",
    "Place365": "image_cls",
    "OK-VQA": "image_qa", "A-OKVQA": "image_qa", "DocVQA": "image_qa",
    "InfographicsVQA": "image_qa", "ChartQA": "image_qa", "Visual7W": "image_qa",
    "ScienceQA": "image_qa", "VizWiz": "image_qa", "GQA": "image_qa", "TextVQA": "image_qa",
    "VisDial": "image_t2i", "CIRR": "image_i2i_vg", "VisualNews_t2i": "image_t2i",
    "VisualNews_i2t": "image_i2t", "MSCOCO_t2i": "image_t2i", "MSCOCO_i2t": "image_i2t",
    "NIGHTS": "image_i2i_vg", "WebQA": "image_t2i", "FashionIQ": "image_i2i_vg",
    "Wiki-SS-NQ": "image_t2i", "OVEN": "image_i2i_vg", "EDIS": "image_t2i",
    "MSCOCO": "image_i2i_vg", "RefCOCO": "image_i2i_vg", "RefCOCO-Matching": "image_i2i_vg",
    "Visual7W-Pointing": "image_i2i_vg",
}
EVAL_TASKS: tuple[str, ...] = tuple(EVAL_TASK_PARSER)

# Coarse task type shared by eval tasks and training datasets ("same-task-type image match").
TASK_TYPES = ("cls", "vqa", "retrieval", "composed", "grounding")
EVAL_TASK_TYPE: dict[str, str] = {}
for _t, _p in EVAL_TASK_PARSER.items():
    EVAL_TASK_TYPE[_t] = {"image_cls": "cls", "image_qa": "vqa", "image_t2i": "retrieval",
                          "image_i2t": "retrieval"}.get(_p, "")
EVAL_TASK_TYPE.update({"CIRR": "composed", "NIGHTS": "composed", "FashionIQ": "composed",
                       "OVEN": "retrieval", "MSCOCO": "grounding", "RefCOCO": "grounding",
                       "RefCOCO-Matching": "grounding", "Visual7W-Pointing": "grounding"})
assert set(EVAL_TASK_TYPE.values()) == set(TASK_TYPES) and len(EVAL_TASKS) == 36

ROLE_QUERY, ROLE_CAND = 1, 2
ROLE_NAMES = {ROLE_QUERY: "query", ROLE_CAND: "cand", ROLE_QUERY | ROLE_CAND: "query+cand"}

TEXT_FAMILIES = ("other", "caption", "news", "dialog", "wiki", "nq")
RISKY_TEXT_FAMILIES = ("caption", "news", "dialog", "wiki", "nq")
TEXT_FAMILY: dict[tuple[str, str], str] = {
    ("MSCOCO_t2i", "query"): "caption", ("MSCOCO_i2t", "cand"): "caption",
    ("VisualNews_t2i", "query"): "news", ("VisualNews_i2t", "cand"): "news",
    ("N24News", "query"): "news", ("EDIS", "query"): "news", ("EDIS", "cand"): "news",
    ("VisDial", "query"): "dialog",
    ("WebQA", "query"): "wiki", ("WebQA", "cand"): "wiki", ("OVEN", "cand"): "wiki",
    ("Wiki-SS-NQ", "query"): "nq",
}
PAIR_KINDS = ("query_text", "pos_text", "cand_text")


@dataclass
class MatchParams:
    """Matching thresholds (calibrated).

    An image match is sha256 equality, or a perceptual CANDIDATE (same-size thumb key, dHash16
    <= dhash_t, or pHash <= phash_p) that passes the 32x32 correlation prefilter and the
    128x128 pixel verification (hashing.pixel_verify)."""

    dhash_t: int = 8              # dHash16 Hamming <= dhash_t (candidate)
    phash_p: int = 12             # pHash-64 Hamming <= phash_p (candidate)
    min_std: float = 4.0          # perceptual matching only when both images have 32x32 gray
                                  # std >= min_std (flat images: sha256 only)
    max_bucket: int = 2048        # dHash band buckets larger than this are skipped
    prefilter_corr32: float = 0.80  # candidates need 32x32 gray correlation >= this
    hr_max_frac: float = 0.01     # 128x128: share of pixels differing by > 32 levels (blurred)
    hr_min_corr: float = 0.90     # 128x128 Pearson correlation
    hr_align: bool = True         # small crop/pad alignment search
    full_max_side: int = 384      # stage-2 confirmation resolution cap (0 = off); needs the
                                  # eval images on disk (EvalIndex(image_root=...))
    full_max_frac: float = 0.01
    full_min_corr: float = 0.90
    full_max_block: float = 0.03  # max share of differing pixels in any 1/16 x 1/16 block
    max_failed_verifications_per_image: int = 24  # templated content (maps, charts): stop after
                                  # this many FAILED pixel verifications of one training image
                                  # (nearest first); successes never stop verification, and
                                  # byte-identical eval files share one verdict
    text_min_chars: int = 30      # normalized length for text-only matching
    text_min_chars_caption: int = 60  # caption family (MSCOCO): shorter captions repeat across
                                  # images ("a red double decker bus driving down a street"; 204
                                  # captions repeat inside the eval set itself) -> report only
    text_jaccard: float = 0.8     # 13-gram Jaccard for a near-exact text match

    def to_json(self) -> dict:
        return asdict(self)


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------------------- metadata
def extract_eval_items(meta_dir: str, tasks: Sequence[str] = EVAL_TASKS) -> dict:
    """Parquets -> plain dict of images (path, task, roles, paired texts) and texts.

    Needs pyarrow (run where it is installed; the result is JSON)."""
    import pyarrow.parquet as pq

    images: dict[str, dict] = {}
    texts: dict[tuple[str, str, str], int] = {}
    task_info: dict[str, dict] = {}

    def img(path: str, task: str, role: int) -> dict:
        d = images.get(path)
        if d is None:
            d = images[path] = {"path": path, "task": task, "roles": 0, "texts": []}
        if d["task"] != task:
            raise ValueError(f"image path {path} used by two tasks ({d['task']}, {task})")
        d["roles"] |= role
        return d

    def pair(d: dict, kind: str, text: str) -> None:
        if text and text.strip() and [kind, text] not in d["texts"]:
            d["texts"].append([kind, text])

    for task in tasks:
        files = sorted(glob.glob(os.path.join(meta_dir, task, "test-*.parquet")))
        if not files:
            raise FileNotFoundError(f"no parquet for task {task} under {meta_dir}")
        parser = EVAL_TASK_PARSER[task]
        n_rows = 0
        for f in files:
            cols = pq.ParquetFile(f).read().to_pydict()
            for r in range(len(cols["qry_text"])):
                n_rows += 1
                qt, qi = cols["qry_text"][r] or "", cols["qry_img_path"][r] or ""
                tts, tis = list(cols["tgt_text"][r] or []), list(cols["tgt_img_path"][r] or [])
                if qt.strip():
                    texts[(task, "query", qt)] = 1
                if parser not in ("image_cls", "image_qa"):          # no labels / answers
                    for t in tts:
                        if t and t.strip():
                            texts[(task, "cand", t)] = 1
                if qi:
                    d = img(qi, task, ROLE_QUERY)
                    pair(d, "query_text", qt)
                    if parser == "image_i2t" and tts:
                        pair(d, "pos_text", tts[0])
                for i, p in enumerate(tis):
                    if not p:
                        continue
                    d = img(p, task, ROLE_CAND)
                    t_i = tts[i] if i < len(tts) else ""
                    if i == 0:
                        pair(d, "query_text", qt)
                        pair(d, "pos_text", t_i)
                    else:
                        pair(d, "cand_text", t_i)
        task_info[task] = {"parser": parser, "type": EVAL_TASK_TYPE[task], "rows": n_rows,
                           "files": [{"name": os.path.relpath(f, meta_dir),
                                      "sha256": _sha256_file(f)} for f in files]}
    return {
        "version": INDEX_VERSION,
        "tasks": task_info,
        "images": sorted(images.values(), key=lambda d: d["path"]),
        "texts": [{"task": t, "role": r, "text": s} for (t, r, s) in sorted(texts)],
    }


# ----------------------------------------------------------------------------- build
def _sig_worker(args):
    root, path = args
    full = os.path.join(root, path)
    try:
        with open(full, "rb") as fh:
            data = fh.read()
    except OSError as e:
        return path, None, f"missing: {type(e).__name__}", None
    sig = H.image_signature(data)
    hr = None
    if sig.ok:
        try:
            hr = (H.decode_gray_hr(data), H.decode_chroma(data))
        except Exception:                           # noqa: BLE001
            hr = None
    return path, sig, "", hr


def _text_family(task: str, role: str) -> str:
    return TEXT_FAMILY.get((task, role), "other")


def build_index(items: dict, image_root: str, out_dir: str, *, procs: int = 8,
                params: MatchParams | None = None, log=print) -> dict:
    """Compute all signatures and write the index directory. Returns the manifest."""
    params = params or MatchParams()
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    task_id = {t: i for i, t in enumerate(EVAL_TASKS)}

    # ---- images
    img_items = items["images"]
    paths = [d["path"] for d in img_items]
    sigs: dict[str, H.ImageSig] = {}
    hrs: dict[str, np.ndarray] = {}
    errors: dict[str, str] = {}
    work = [(image_root, p) for p in paths]

    def take(i, p, s, err, hr):
        if s is None:
            errors[p] = err
            return
        sigs[p] = s
        if not s.ok:
            errors[p] = s.err
        if hr is not None:
            hrs[p] = hr
        if (i + 1) % 20000 == 0:
            log(f"[index] {i + 1}/{len(work)} images ({time.time() - t0:.0f}s)")

    if procs > 1:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(procs) as pool:
            for i, res in enumerate(pool.imap_unordered(_sig_worker, work, chunksize=64)):
                take(i, *res)
    else:
        for i, w in enumerate(work):
            take(i, *_sig_worker(w))
    ordered = [sigs.get(p) or H.ImageSig(sha256=b"\x00" * 32, ok=False, err=errors.get(p, ""))
               for p in paths]
    arr = H.sigs_to_arrays(ordered)
    present = np.array([p in sigs for p in paths], dtype=bool)
    img_task = np.array([task_id[d["task"]] for d in img_items], dtype=np.int16)
    img_roles = np.array([d["roles"] for d in img_items], dtype=np.uint8)

    # ---- texts: unique normalized strings
    norm_id: dict[str, int] = {}
    norm_list: list[str] = []
    raw_example: list[str] = []

    def tid(raw: str) -> int:
        n = H.normalize_match_text(raw)
        if not n:
            return -1
        i = norm_id.get(n)
        if i is None:
            i = norm_id[n] = len(norm_list)
            norm_list.append(n)
            raw_example.append(raw)
        return i

    rows = []                                          # (text_id, task_id, role, family_id)
    fam_id = {f: i for i, f in enumerate(TEXT_FAMILIES)}
    seen_rows = set()
    for t in items["texts"]:
        i = tid(t["text"])
        if i < 0:
            continue
        role = ROLE_QUERY if t["role"] == "query" else ROLE_CAND
        key = (i, task_id[t["task"]], role)
        if key in seen_rows:
            continue
        seen_rows.add(key)
        rows.append((i, task_id[t["task"]], role, fam_id[_text_family(t["task"], t["role"])]))
    image_texts = []
    for d in img_items:
        pairs = []
        for kind, raw in d["texts"]:
            i = tid(raw)
            if i >= 0:
                pairs.append([i, PAIR_KINDS.index(kind)])
        image_texts.append(pairs)

    rows_arr = np.array(rows, dtype=np.int64).reshape(-1, 4)
    keys = np.array([H.text_key(n) for n in norm_list], dtype=np.uint64)
    norm_len = np.array([len(n) for n in norm_list], dtype=np.int32)
    mh_ids = np.flatnonzero(norm_len >= params.text_min_chars).astype(np.int64)
    sh_list = [H.shingle_hashes(norm_list[i]) for i in mh_ids]
    mh_sig = (np.stack([H.minhash(s) for s in sh_list]) if sh_list
              else np.zeros((0, H.NUM_PERM), dtype=np.uint32))
    sh_off = np.zeros(len(sh_list) + 1, dtype=np.int64)
    if sh_list:
        sh_off[1:] = np.cumsum([s.size for s in sh_list])
    shingles = np.concatenate(sh_list) if sh_list else np.zeros(0, dtype=np.uint64)

    # ---- write
    gray32 = arr.pop("gray32")
    np.savez(os.path.join(out_dir, "images.npz"), **arr, present=present, task=img_task,
             roles=img_roles)
    np.save(os.path.join(out_dir, "gray32.npy"), gray32)          # mmap-able (prefilter)
    gray_hr = np.zeros((len(paths), H.HR_SIZE, H.HR_SIZE), dtype=np.uint8)
    chroma = np.zeros((len(paths), H.CHROMA_CELLS, H.CHROMA_CELLS, 2), dtype=np.int8)
    for i, pth in enumerate(paths):
        if pth in hrs:
            gray_hr[i], chroma[i] = hrs[pth]
    np.save(os.path.join(out_dir, "gray128.npy"), gray_hr)        # mmap-able (verification)
    np.save(os.path.join(out_dir, "chroma8.npy"), chroma)
    with gzip.open(os.path.join(out_dir, "images.json.gz"), "wt") as fh:
        json.dump({"paths": paths, "image_texts": image_texts, "errors": errors}, fh)
    np.savez(os.path.join(out_dir, "texts.npz"), rows=rows_arr, keys=keys, norm_len=norm_len,
             mh_ids=mh_ids, mh_sig=mh_sig, sh_off=sh_off, shingles=shingles)
    with gzip.open(os.path.join(out_dir, "texts.json.gz"), "wt") as fh:
        json.dump({"norm": norm_list, "raw_example": raw_example}, fh)
    with gzip.open(os.path.join(out_dir, "items.json.gz"), "wt") as fh:
        json.dump(items, fh)

    from PIL import __version__ as pil_version
    per_task = defaultdict(lambda: {"images": 0, "query_images": 0, "cand_images": 0,
                                    "decode_fail": 0, "texts": 0, "text_only_eligible": 0})
    for d, ok, pres in zip(img_items, arr["ok"], present):
        c = per_task[d["task"]]
        c["images"] += 1
        c["query_images"] += int(bool(d["roles"] & ROLE_QUERY))
        c["cand_images"] += int(bool(d["roles"] & ROLE_CAND))
        c["decode_fail"] += int(not (ok and pres))
    for i, tk, role, fam in rows:
        c = per_task[EVAL_TASKS[tk]]
        c["texts"] += 1
        c["text_only_eligible"] += int(TEXT_FAMILIES[fam] in RISKY_TEXT_FAMILIES
                                       and norm_len[i] >= params.text_min_chars)
    manifest = {
        "version": INDEX_VERSION,
        "hash_version": H.HASH_VERSION,
        "text_norm_version": H.TEXT_NORM_VERSION,
        "created_unix": int(time.time()),
        "build_seconds": round(time.time() - t0, 1),
        "image_root": image_root,
        "libs": {"numpy": np.__version__, "pillow": pil_version, "python": sys.version.split()[0]},
        "params": params.to_json(),
        "hash_params": {"draft": list(H.DRAFT_SIZE), "dhash": [H.DHASH_W, H.DHASH_H],
                        "dhash_bands": H.DHASH_BANDS, "phash": [H.PHASH_SRC, H.PHASH_LOW],
                        "thumb": [H.THUMB_SIZE, H.THUMB_LEVELS], "shingle_n": H.SHINGLE_N,
                        "num_perm": H.NUM_PERM, "lsh": [H.LSH_BANDS, H.LSH_ROWS]},
        "generic_prefixes": list(H.generic_prefixes()),
        "counts": {
            "images": len(paths), "images_present": int(present.sum()),
            "images_decoded": int((arr["ok"] & present).sum()),
            "images_flat": int(((arr["std"] < params.min_std) & arr["ok"]).sum()),
            "unique_sha256": len({bytes(r) for r, ok in zip(arr["sha256"], present) if ok}),
            "text_rows": len(rows), "unique_norm_texts": len(norm_list),
            "minhash_texts": int(len(mh_ids)),
            "image_text_pairs": int(sum(len(p) for p in image_texts)),
        },
        "tasks": {t: {**items["tasks"][t], **per_task[t]} for t in EVAL_TASKS},
        "task_types": EVAL_TASK_TYPE,
        "text_families": {f"{t}|{r}": f for (t, r), f in TEXT_FAMILY.items()},
        "errors_sample": dict(list(errors.items())[:20]),
    }
    manifest["files"] = {f: _sha256_file(os.path.join(out_dir, f))
                         for f in ("images.npz", "gray32.npy", "gray128.npy", "chroma8.npy",
                                   "images.json.gz", "texts.npz", "texts.json.gz", "items.json.gz")}
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    log(f"[index] done: {manifest['counts']} in {manifest['build_seconds']}s")
    return manifest


# ----------------------------------------------------------------------------- lookups
@dataclass
class ImageMatch:
    row: int            # row in the query batch
    eval_idx: int       # eval image index
    kind: str           # sha256 | thumb | dhash | phash
    distance: int
    corr: float = -1.0  # 32x32 gray correlation (-1 = not computed)
    hr_frac: float = -1.0
    hr_corr: float = -1.0
    hr_how: str = ""    # identity | crop_train@s | crop_eval@s | "" (not verified)
    verified: bool = False


@dataclass
class TextMatch:
    row: int
    text_id: int
    kind: str           # text_exact | text_minhash
    distance: float     # 0 for exact, 1 - Jaccard for minhash


KIND_RANK = {"sha256": 0, "thumb": 1, "dhash": 2, "phash": 3, "text_exact": 4, "text_minhash": 5}


def _range_pairs(lo: np.ndarray, hi: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Expand per-row [lo, hi) ranges into (row, position) pairs, vectorized."""
    counts = hi - lo
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    r = np.repeat(rows, counts)
    starts = np.repeat(lo - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    pos = starts + np.arange(total)
    return r, pos


class EvalIndex:
    """Loaded eval index with vectorized lookups."""

    def __init__(self, index_dir: str, params: MatchParams | None = None, *,
                 pin_generic: bool = True, image_root: str | None = None):
        self.dir = index_dir
        self.image_root = image_root
        self._eval_bytes_cache: dict[int, bytes] = {}
        with open(os.path.join(index_dir, "manifest.json"), "rb") as fh:
            raw_manifest = fh.read()
        self.manifest = json.loads(raw_manifest)
        self.manifest_sha256 = hashlib.sha256(raw_manifest).hexdigest()
        if self.manifest.get("hash_version") != H.HASH_VERSION:
            raise ValueError(f"index hash_version {self.manifest.get('hash_version')} != "
                             f"code {H.HASH_VERSION}")
        if pin_generic:
            H.set_generic_prefixes(self.manifest["generic_prefixes"])
        self.params = params or MatchParams(**self.manifest["params"])

        z = np.load(os.path.join(index_dir, "images.npz"))
        self.sha256 = z["sha256"]
        self.dhash = z["dhash"]
        self.phash = z["phash"]
        self.thumb = z["thumb"]
        self.std = z["std"]
        self.ok = z["ok"] & z["present"]
        self.present = z["present"]
        self.task = z["task"].astype(np.int64)
        self.roles = z["roles"]
        self.width, self.height = z["width"], z["height"]
        g = os.path.join(index_dir, "gray32.npy")
        self.gray32 = np.load(g, mmap_mode="r") if os.path.exists(g) else None
        g = os.path.join(index_dir, "gray128.npy")
        self.gray_hr = np.load(g, mmap_mode="r") if os.path.exists(g) else None
        g = os.path.join(index_dir, "chroma8.npy")
        self.chroma = np.load(g) if os.path.exists(g) else None
        with gzip.open(os.path.join(index_dir, "images.json.gz"), "rt") as fh:
            j = json.load(fh)
        self.paths: list[str] = j["paths"]
        self.image_texts: list[list[list[int]]] = j["image_texts"]
        self.n_images = len(self.paths)

        t = np.load(os.path.join(index_dir, "texts.npz"))
        self.text_rows = t["rows"]                         # (text_id, task_id, role, family)
        self.text_keys = t["keys"]
        self.norm_len = t["norm_len"]
        self.mh_ids = t["mh_ids"]
        self.mh_sig = t["mh_sig"]
        self.sh_off = t["sh_off"]
        self.shingles = t["shingles"]
        with gzip.open(os.path.join(index_dir, "texts.json.gz"), "rt") as fh:
            tj = json.load(fh)
        self.norm_texts: list[str] = tj["norm"]
        self.raw_examples: list[str] = tj["raw_example"]
        self._build_tables()

    # ---- tables
    def _build_tables(self) -> None:
        p = self.params
        self.sha_map: dict[bytes, list[int]] = defaultdict(list)
        for i in np.flatnonzero(self.present):
            self.sha_map[self.sha256[i].tobytes()].append(int(i))
        self.sha_map = dict(self.sha_map)
        info = self.ok & (self.std >= p.min_std)
        self.info_idx = np.flatnonzero(info)
        order = np.argsort(self.thumb[self.info_idx], kind="stable")
        self.thumb_sorted = self.thumb[self.info_idx][order]
        self.thumb_ids = self.info_idx[order]
        bands = H.dhash_band_values(self.dhash[self.info_idx]) if len(self.info_idx) else \
            np.zeros((0, H.DHASH_BANDS), dtype=np.uint64)
        self.band_sorted, self.band_ids = [], []
        for b in range(H.DHASH_BANDS):
            o = np.argsort(bands[:, b], kind="stable")
            self.band_sorted.append(bands[o, b])
            self.band_ids.append(self.info_idx[o])
        self.phash_info = self.phash[self.info_idx]
        # texts: per-text family/eligibility, key table, LSH tables
        n_txt = len(self.norm_texts)
        self.text_family = np.zeros(n_txt, dtype=np.int64)     # a risky family wins over other
        for tid_, _tk, _role, fam in self.text_rows:
            if TEXT_FAMILIES[fam] in RISKY_TEXT_FAMILIES:
                self.text_family[tid_] = fam
        self.rows_by_text: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for tid_, tk, role, fam in self.text_rows:
            self.rows_by_text[int(tid_)].append((int(tk), int(role), int(fam)))
        elig = np.flatnonzero(self.norm_len >= p.text_min_chars)
        o = np.argsort(self.text_keys[elig], kind="stable")
        self.tkey_sorted = self.text_keys[elig][o]
        self.tkey_ids = elig[o]
        self.mh_pos = {int(t): k for k, t in enumerate(self.mh_ids)}
        keys = H.lsh_band_keys(self.mh_sig) if len(self.mh_ids) else \
            np.zeros((0, H.LSH_BANDS), dtype=np.uint64)
        self.lsh_sorted, self.lsh_pos = [], []
        for b in range(H.LSH_BANDS):
            o = np.argsort(keys[:, b], kind="stable")
            self.lsh_sorted.append(keys[o, b])
            self.lsh_pos.append(o)

    def text_shingles(self, text_id: int) -> np.ndarray:
        k = self.mh_pos[text_id]
        return self.shingles[self.sh_off[k]:self.sh_off[k + 1]]

    def task_name(self, eval_idx: int) -> str:
        return EVAL_TASKS[int(self.task[eval_idx])]

    # ---- images
    def match_images(self, arr: dict[str, np.ndarray], *, kinds: Iterable[str] = (
            "sha256", "thumb", "dhash", "phash"), dhash_t: int | None = None,
            phash_p: int | None = None, image_bytes: Sequence[bytes] | None = None,
            verify: bool = True, return_rejected: bool = False) -> list[ImageMatch]:
        """All (row, eval image) matches of a batch of signature arrays (hashing.sigs_to_arrays).

        dHash candidates come from exact band equality (complete for dhash_t <= 12, except
        oversized buckets); pHash is compared brute force against every informative eval
        image. Flat images (std < min_std) on either side only match by sha256.

        With ``verify`` (default) every non-sha256 candidate must pass the 32x32 correlation
        prefilter and the 128x128 pixel verification, which needs ``image_bytes[row]`` (the
        encoded training image). ``return_rejected`` also returns failed candidates
        (``verified=False``) for calibration."""
        p = self.params
        T = p.dhash_t if dhash_t is None else dhash_t
        P = p.phash_p if phash_p is None else phash_p
        kinds = set(kinds)
        out: list[ImageMatch] = []
        n = len(arr["sha256"])
        if n == 0:
            return out
        if "sha256" in kinds:
            for i in range(n):
                hits = self.sha_map.get(arr["sha256"][i].tobytes())
                if hits:
                    out.extend(ImageMatch(i, e, "sha256", 0) for e in hits)
        valid = np.flatnonzero(arr["ok"] & (arr["std"] >= p.min_std))
        if valid.size == 0 or self.info_idx.size == 0:
            return out
        if "thumb" in kinds:
            q = arr["thumb"][valid]
            lo = np.searchsorted(self.thumb_sorted, q, "left")
            hi = np.searchsorted(self.thumb_sorted, q, "right")
            r, pos = _range_pairs(lo, hi, valid)
            out.extend(ImageMatch(int(a), int(self.thumb_ids[b]), "thumb", 0)
                       for a, b in zip(r, pos))
        if "dhash" in kinds:
            if T > H.DHASH_BANDS - 1:
                raise ValueError(f"dhash_t {T} > {H.DHASH_BANDS - 1}: band lookup is not exact")
            qb = H.dhash_band_values(arr["dhash"][valid])
            cand_r, cand_e = [], []
            for b in range(H.DHASH_BANDS):
                lo = np.searchsorted(self.band_sorted[b], qb[:, b], "left")
                hi = np.searchsorted(self.band_sorted[b], qb[:, b], "right")
                big = (hi - lo) > p.max_bucket
                hi = np.where(big, lo, hi)
                r, pos = _range_pairs(lo, hi, valid)
                cand_r.append(r)
                cand_e.append(self.band_ids[b][pos])
            r = np.concatenate(cand_r)
            e = np.concatenate(cand_e)
            if r.size:
                pair = np.unique(r.astype(np.int64) * self.n_images + e.astype(np.int64))
                r, e = pair // self.n_images, pair % self.n_images
                d = H.hamming_packed(arr["dhash"][r], self.dhash[e])
                keep = d <= T
                out.extend(ImageMatch(int(a), int(b), "dhash", int(c))
                           for a, b, c in zip(r[keep], e[keep], d[keep]))
        if "phash" in kinds and P >= 0:
            ph = arr["phash"][valid]
            for s in range(0, valid.size, 64):
                D = H.hamming_u64(ph[s:s + 64, None], self.phash_info[None, :])
                ii, jj = np.nonzero(D <= P)
                out.extend(ImageMatch(int(valid[s + a]), int(self.info_idx[b]), "phash",
                                      int(D[a, b])) for a, b in zip(ii, jj))
        for m in out:
            if m.kind == "sha256":
                m.verified = True
        if not verify:
            return out
        return self._verify(out, arr, image_bytes, return_rejected)

    def _verify(self, matches: list[ImageMatch], arr: dict[str, np.ndarray],
                image_bytes: Sequence[bytes] | None, return_rejected: bool) -> list[ImageMatch]:
        """Prefilter (32x32 correlation) + 128x128 pixel verification of perceptual candidates.
        Several kinds for one (row, eval image) pair are verified once."""
        p = self.params
        pm = [m for m in matches if m.kind != "sha256"]
        if not pm:
            return matches
        if self.gray32 is None or self.gray_hr is None or "gray32" not in arr:
            raise ValueError("index has no gray32/gray128 arrays; rebuild it")
        if image_bytes is None:
            raise ValueError("pixel verification needs image_bytes (or verify=False)")
        r = np.array([m.row for m in pm], dtype=np.int64)
        e = np.array([m.eval_idx for m in pm], dtype=np.int64)
        c = H.gray_corr(arr["gray32"][r], np.asarray(self.gray32[e]))
        for m, v in zip(pm, c):
            m.corr = round(float(v), 4)
        hr_cache: dict[int, np.ndarray | None] = {}
        verdict: dict[tuple[int, int], tuple] = {}
        by_file: dict[tuple[int, bytes], tuple] = {}
        # Templated content (maps, charts) can put hundreds of eval images inside the hash radius
        # of one training image. Verify nearest first; stop after max_failed_verifications FAILED
        # checks. Successes never stop verification: eval files are often byte-identical across
        # tasks (the same COCO image in RefCOCO, RefCOCO-Matching, OK-VQA, ...), and every task
        # must be seen for the same-type rule. Byte-identical eval files share one verdict.
        rank = {"thumb": 0, "dhash": 1, "phash": 2}
        order = sorted(range(len(pm)), key=lambda i: (pm[i].row, -pm[i].corr, rank[pm[i].kind],
                                                       pm[i].distance))
        failed: dict[int, int] = defaultdict(int)
        self.verify_truncated = getattr(self, "verify_truncated", 0)
        for i in order:
            m = pm[i]
            key = (m.row, m.eval_idx)
            if key in verdict:
                continue
            fkey = (m.row, self.sha256[m.eval_idx].tobytes())
            if fkey in by_file:
                verdict[key] = by_file[fkey]
                continue
            if m.corr >= p.prefilter_corr32 and failed[m.row] >= p.max_failed_verifications_per_image:
                verdict[key] = (False, -1.0, -1.0, "not_verified_cap")
                self.verify_truncated += 1
            if key not in verdict:
                if m.corr < p.prefilter_corr32:
                    verdict[key] = (False, -1.0, -1.0, "prefilter")
                else:
                    if m.row not in hr_cache:
                        try:
                            hr_cache[m.row] = (H.decode_gray_hr(image_bytes[m.row]),
                                               H.decode_chroma(image_bytes[m.row]))
                        except Exception:           # noqa: BLE001
                            hr_cache[m.row] = None
                    tr = hr_cache[m.row]
                    if tr is None:
                        verdict[key] = (False, -1.0, -1.0, "decode_hr_failed")
                    else:
                        e_ = m.eval_idx
                        small = min(int(arr["width"][m.row]), int(arr["height"][m.row]),
                                    int(self.width[e_]), int(self.height[e_]))
                        ok, f, cc, how = H.pixel_verify(
                            tr[0], np.asarray(self.gray_hr[e_]), max_frac=p.hr_max_frac,
                            min_corr=p.hr_min_corr, align=p.hr_align,
                            size=small if small < H.HR_SIZE else None, train_chroma=tr[1],
                            eval_chroma=self.chroma[e_] if self.chroma is not None else None)
                        if ok and p.full_max_side > H.HR_SIZE:
                            ok, f, cc, how = self._fullres(image_bytes[m.row], e_, how)
                        verdict[key] = (ok, round(f, 5), round(cc, 4), how)
                        failed[m.row] += int(not ok)
                if verdict[key][3] != "not_verified_cap":
                    by_file[fkey] = verdict[key]
        for m in pm:
            ok, f, cc, how = verdict[(m.row, m.eval_idx)]
            m.verified, m.hr_frac, m.hr_corr, m.hr_how = ok, f, cc, how
        return [m for m in matches if m.verified or return_rejected]

    # ---- texts
    def match_texts(self, norms: Sequence[str], *, jaccard: float | None = None,
                    min_chars: int | None = None) -> list[TextMatch]:
        """Text-only matches (normalized exact, or 13-gram Jaccard >= threshold) of already
        normalized strings against every eval text of at least ``min_chars`` characters.
        A pair that matches exactly is not reported again as text_minhash."""
        p = self.params
        J = p.text_jaccard if jaccard is None else jaccard
        L = p.text_min_chars if min_chars is None else min_chars
        out: list[TextMatch] = []
        rows = [i for i, s in enumerate(norms) if len(s) >= L]
        if not rows:
            return out
        keys = np.array([H.text_key(norms[i]) for i in rows], dtype=np.uint64)
        lo = np.searchsorted(self.tkey_sorted, keys, "left")
        hi = np.searchsorted(self.tkey_sorted, keys, "right")
        exact: set[tuple[int, int]] = set()
        for k in np.flatnonzero(hi > lo):
            i = rows[k]
            for pos in range(lo[k], hi[k]):
                t = int(self.tkey_ids[pos])
                if self.norm_texts[t] == norms[i]:
                    out.append(TextMatch(i, t, "text_exact", 0.0))
                    exact.add((i, t))
        if not len(self.mh_ids):
            return out
        shs = [H.shingle_hashes(norms[i]) for i in rows]
        sigs = np.stack([H.minhash(sh) for sh in shs])
        bk = H.lsh_band_keys(sigs)                                   # (n, bands)
        cand_r, cand_k = [], []
        ridx = np.arange(len(rows))
        for b in range(H.LSH_BANDS):
            a = np.searchsorted(self.lsh_sorted[b], bk[:, b], "left")
            z = np.searchsorted(self.lsh_sorted[b], bk[:, b], "right")
            r, pos = _range_pairs(a, z, ridx)
            cand_r.append(r)
            cand_k.append(self.lsh_pos[b][pos])
        r = np.concatenate(cand_r)
        if r.size == 0:
            return out
        k = np.concatenate(cand_k).astype(np.int64)
        pair = np.unique(r.astype(np.int64) * (len(self.mh_ids) + 1) + k)
        for rr, kk in zip(pair // (len(self.mh_ids) + 1), pair % (len(self.mh_ids) + 1)):
            i, t = rows[int(rr)], int(self.mh_ids[int(kk)])
            if (i, t) in exact:
                continue
            sh = shs[int(rr)]
            other = self.shingles[self.sh_off[kk]:self.sh_off[kk + 1]]
            if min(sh.size, other.size) < J * max(sh.size, other.size):
                continue
            jac = H.jaccard_sorted(sh, other)
            if jac >= J:
                out.append(TextMatch(i, t, "text_minhash", round(1.0 - jac, 4)))
        return out

    def eval_image_bytes(self, eval_idx: int) -> bytes:
        b = self._eval_bytes_cache.get(eval_idx)
        if b is None:
            if not self.image_root:
                raise ValueError("stage-2 verification needs EvalIndex(image_root=...) "
                                 "(or MatchParams.full_max_side=0)")
            with open(os.path.join(self.image_root, self.paths[eval_idx]), "rb") as fh:
                b = fh.read()
            if len(self._eval_bytes_cache) > 256:
                self._eval_bytes_cache.clear()
            self._eval_bytes_cache[eval_idx] = b
        return b

    def _fullres(self, train_bytes: bytes, eval_idx: int, how1: str) -> tuple[bool, float, float, str]:
        p = self.params
        try:
            ok, f, c, how, r = H.fullres_verify(train_bytes, self.eval_image_bytes(eval_idx),
                                                max_side=p.full_max_side, max_frac=p.full_max_frac,
                                                min_corr=p.full_min_corr, align=p.hr_align,
                                                max_block=p.full_max_block)
        except ValueError:
            raise
        except Exception as ex:                     # noqa: BLE001 - decode problems
            return False, -1.0, -1.0, f"fullres_error:{type(ex).__name__}"
        tag = f"{how1}|full{r}:{how}"
        return ok, f, c, tag

    def image_pair_texts(self, eval_idx: int) -> list[tuple[int, str]]:
        """(text_id, pair kind) paired with an eval image (for the image+text rule)."""
        return [(int(t), PAIR_KINDS[k]) for t, k in self.image_texts[eval_idx]]

    def texts_equivalent(self, norm: str, text_id: int) -> tuple[bool, float]:
        """Is a normalized training text the same as eval text ``text_id`` (exact, or both at
        least text_min_chars and Jaccard >= text_jaccard)? Returns (match, 1 - Jaccard)."""
        other = self.norm_texts[text_id]
        if not norm or not other:
            return False, 1.0
        if norm == other:
            return True, 0.0
        p = self.params
        if len(norm) < p.text_min_chars or len(other) < p.text_min_chars:
            return False, 1.0
        a, b = H.shingle_hashes(norm), H.shingle_hashes(other)
        if min(a.size, b.size) < p.text_jaccard * max(a.size, b.size):
            return False, 1.0
        j = H.jaccard_sorted(a, b)
        return j >= p.text_jaccard, round(1.0 - j, 4)


# ----------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="MMEB-v2 image-task eval index")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("extract-meta", help="parquets -> items.json.gz (needs pyarrow)")
    a.add_argument("--meta-dir", required=True)
    a.add_argument("--out", required=True)
    b = sub.add_parser("build", help="items + extracted images -> index dir")
    b.add_argument("--items", required=True)
    b.add_argument("--image-root", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--procs", type=int, default=16)
    for k, v in MatchParams().to_json().items():
        b.add_argument(f"--{k.replace('_', '-')}", type=type(v), default=v)
    c = sub.add_parser("info", help="print manifest counts")
    c.add_argument("--index", required=True)
    args = ap.parse_args(argv)

    if args.cmd == "extract-meta":
        items = extract_eval_items(args.meta_dir)
        with gzip.open(args.out, "wt") as fh:
            json.dump(items, fh)
        print(f"images={len(items['images'])} texts={len(items['texts'])} -> {args.out}")
    elif args.cmd == "build":
        with gzip.open(args.items, "rt") as fh:
            items = json.load(fh)
        params = MatchParams(**{k: getattr(args, k) for k in MatchParams().to_json()})
        build_index(items, args.image_root, args.out, procs=args.procs, params=params)
    elif args.cmd == "info":
        idx = EvalIndex(args.index)
        print(json.dumps({"counts": idx.manifest["counts"], "params": asdict(idx.params)}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
