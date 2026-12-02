"""MMEB-train and three extra VQA train sets -> the July 2026 conversion shards (release, 2026-11-03).

Twenty-two datasets of the final recipe are rewritten by the tree builder (``datasets_tree/build.py``) from TFRecord
shards that conversion runs wrote in July 2026 under ``OpenEmbed-Stage2-Data/``; ``doc/docvqa_q2page`` reads two of
the same shard sets. The scripts of those runs (scripts/make_mmeb_train_tfrecords.py, scripts/make_extra_vqa_tfrecords.py,
never under version control) were edited after the runs (the July-4 runs wrote no ``cand_jpg``, the earliest one no
``neg_text``), so they no longer reproduce what was uploaded. This module is the conversion as each run did it, one ``Run``
per run, and it checks itself against the uploaded shards (``verify``).

Runs (``keys``: the order in which that run's TensorFlow writer serialized the feature map; protobuf leaves map order
open, it was constant within a run, and reproducing it makes the output byte-identical)
----
=========================  ==========  =======  ======  ===========================================  ==================
directory                  uploaded    cap      shard   keys                                         datasets
=========================  ==========  =======  ======  ===========================================  ==================
mmeb_train_tfrecords       2026-07-04  50,000   10,000  query_text text jpg src                      2 (``plain``)
mmeb_train_tfrecords_hn    2026-07-05  100,000  5,000   jpg src neg_text query_text text             14 (``hn``)
mmeb_train_cand_tfrecords  2026-07-16  50,000   2,000   neg_text text jpg query_text cand_jpg src    3 (``cand``)
mmeb_extra_tfrecords       2026-07-16  48,000   2,000   text cand_jpg neg_text query_text jpg src    GQA, ScienceQA
mmeb_extra_tfrecords       2026-07-18  50,000   2,000   neg_text cand_jpg jpg src query_text text    TextVQA
=========================  ==========  =======  ======  ===========================================  ==================

GQA's cap is what was uploaded (24 full shards); the July command line is not recorded, so a larger cap whose last shard
was never uploaded cannot be ruled out. Caps and shard sizes of the other runs follow from the row counts and shard counts.

MMEB-train rows (``plain``, ``hn``, ``cand``; TIGER-Lab/MMEB-train at ``REVISION``, the only revision since 2025-01-28)
-----------------------------------------------------------------------------------------------------------------------
The ``original`` split of a config in file order, shuffled with ``random.Random(0)``, converted in that order until
``cap`` rows are written (skipped rows do not count):

* image query, text positive (I->T, IT->T): ``jpg`` = query image, ``query_text`` = the query without its
  ``<|image_N|>`` placeholder, ``text`` = the positive, ``neg_text`` = the curated negative (runs that write it);
* text query, image positive (T->I): ``jpg`` = positive image, ``query_text`` = "", ``text`` = the query, ``neg_text`` = "";
* image on both sides (``cand`` only; elsewhere skipped): ``jpg`` = query image, ``query_text`` = the query,
  ``cand_jpg`` = positive image, ``text`` = ``neg_text`` = "";
* any other row, and a row whose image path is not a member of ``images_zip/<config>.zip``, is skipped.

``src`` = ``mmeb_train/<config>``; image bytes are the zip members verbatim; shard ``k`` = rows ``k*shard ..``.

Extra VQA rows (from scripts/make_extra_vqa_tfrecords.py; streaming order = data files sorted, rows in file order)
---------------------------------------------------------------------------------------------------------------
``query_text`` = "Represent the given image with the following question: <question>", ``neg_text`` = ``cand_jpg`` = "",
``src`` = ``extra/<task>``, images re-encoded with PIL (RGB, JPEG quality 92):

* GQA (lmms-lab/GQA ``train_balanced_instructions`` joined on ``imageId`` with ``train_balanced_images``): ``text`` =
  ``fullAnswer`` (the eval candidates are full sentences);
* ScienceQA (derek-thomas/ScienceQA train, rows with an image): ``text`` = ``choices[answer]``;
* TextVQA (lmms-lab/textvqa train): ``text`` = the most frequent of the ten answers, lowercased; an answer string is
  used at most 100 times.

Re-encoding makes the image bytes depend on the Pillow / libjpeg build (Pillow 12.3.0 reproduced the July bytes);
``verify`` re-encodes sampled records and reports byte and pixel agreement.

Verification (``verify``)
-------------------------
For every record of every shard read (local copies or ``gs://`` objects): the TFRecord CRCs, the key order, every text
field byte for byte, and the image as CRC-32 plus size against the zip member's central-directory entry (MMEB-train);
``--frames`` re-encodes each record from the plan with the shard's own image bytes and compares the frame byte for
byte; sampled records fetch the zip member and compare sha256. Without reading a shard, the predicted byte size of
EVERY shard is compared with the bucket listing, and the md5 of every shard read (crc32c for composite uploads, which
carry no md5) is compared with the listing (so a local copy counts only when it is the uploaded object).

    PYTHONPATH=src python3 -m openembed.builders.mmeb_train index  --out O                    # parquet + zip directories
    PYTHONPATH=src python3 -m openembed.builders.mmeb_train plan   --out O --dataset mmeb/A-OKVQA
    PYTHONPATH=src python3 -m openembed.builders.mmeb_train verify --out O --dataset mmeb/A-OKVQA --shards DIR \\
        --listing bucket_mmeb_train_tfrecords_hn.json --frames --sample 8
    PYTHONPATH=src python3 -m openembed.builders.mmeb_train build  --out O --dataset mmeb/A-OKVQA [--zips DIR]

``build`` writes ``O/<directory>/<config>/part-NNNNN.tfrecord`` (the uploaded layout); it reads the images zips from
``--zips`` when given, else remotely through ``huggingface_hub.HfFileSystem`` (slow, fine for a few shards).
"""
from __future__ import annotations

import argparse
import base64
import collections
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import random
import re
import sys
import time
import zipfile
import zlib
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

from openembed.tools.tfrecord_peek import KIND_BYTES, RecordSource, encode_example, frame_record, iter_tfrecord, \
    parse_example

SCHEMA = "wemm_mmeb_train_build_v1"
SEED = 0                                    # random.Random(SEED).shuffle(row indices), as in July

REPO_ID = "TIGER-Lab/MMEB-train"
REVISION = "76dd0a440b6d4c02776830a804443fffbb2d0bfa"     # 2025-01-28, unchanged since; read by the July runs
SPLIT = "original"
EXTRA_SOURCES = {           # repo id, revision (both unchanged since before July 2026), data files of the split read
    "GQA_images": ("lmms-lab/GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8", "train_balanced_images/train-*.parquet"),
    "GQA": ("lmms-lab/GQA", "a6e72d6e1b912da88af8b2f9eba05d5ea8ec2dd8", "train_balanced_instructions/train-*.parquet"),
    "ScienceQA": ("derek-thomas/ScienceQA", "f18b0a70359ebfb41f658fd564208d0355b013f4", "data/train-*.parquet"),
    "TextVQA": ("lmms-lab/textvqa", "9c0699cd19768ac5ab97568f6b3cbac4c0062884", "data/train-*.parquet"),
}
EXTRA_INSTR = "Represent the given image with the following question: {q}"
EXTRA_JPEG_QUALITY = 92
TEXTVQA_MAX_PER_ANSWER = 100

RAW = "/data/omni_data_raw/mmeb_train"
BUILD = "/data/omni_build/mmeb_train"
STAGE2 = "OpenEmbed-Stage2-Data"           # the uploaded directories sit under <root>/OpenEmbed-Stage2-Data/

IMG_PH = re.compile(r"<\|image_\d+\|>\s*")


@dataclass(frozen=True)
class Run:
    name: str
    directory: str
    cap: int
    shard: int
    keys: tuple[str, ...]
    neg_text: bool = False          # writes MMEB-train's curated negative for image -> text rows
    both_images: bool = False       # keeps rows with an image on both sides (positive = candidate image)
    source: str = "mmeb_train"      # mmeb_train | extra


RUNS = {
    "plain": Run("plain", "mmeb_train_tfrecords", 50_000, 10_000, ("query_text", "text", "jpg", "src")),
    "hn": Run("hn", "mmeb_train_tfrecords_hn", 100_000, 5_000, ("jpg", "src", "neg_text", "query_text", "text"),
              neg_text=True),
    "cand": Run("cand", "mmeb_train_cand_tfrecords", 50_000, 2_000,
                ("neg_text", "text", "jpg", "query_text", "cand_jpg", "src"), neg_text=True, both_images=True),
    "extra_gqa": Run("extra_gqa", "mmeb_extra_tfrecords", 48_000, 2_000,
                     ("text", "cand_jpg", "neg_text", "query_text", "jpg", "src"), source="extra"),
    "extra_sqa": Run("extra_sqa", "mmeb_extra_tfrecords", 50_000, 2_000,
                     ("text", "cand_jpg", "neg_text", "query_text", "jpg", "src"), source="extra"),
    "extra_textvqa": Run("extra_textvqa", "mmeb_extra_tfrecords", 50_000, 2_000,
                         ("neg_text", "cand_jpg", "jpg", "src", "query_text", "text"), source="extra"),
}

# registry dataset id -> (run, MMEB-train config or extra task)
DATASETS = {
    "mmeb/MSCOCO_t2i": ("plain", "MSCOCO_t2i"),
    "mmeb/VisualNews_t2i": ("plain", "VisualNews_t2i"),
    "mmeb/A-OKVQA": ("hn", "A-OKVQA"),
    "mmeb/ChartQA": ("hn", "ChartQA"),
    "mmeb/DocVQA": ("hn", "DocVQA"),
    "mmeb/HatefulMemes": ("hn", "HatefulMemes"),
    "mmeb/ImageNet-1K": ("hn", "ImageNet_1K"),
    "mmeb/InfographicsVQA": ("hn", "InfographicsVQA"),
    "mmeb/MSCOCO_i2t": ("hn", "MSCOCO_i2t"),
    "mmeb/N24News": ("hn", "N24News"),
    "mmeb/OK-VQA": ("hn", "OK-VQA"),
    "mmeb/SUN397": ("hn", "SUN397"),
    "mmeb/VOC2007": ("hn", "VOC2007"),
    "mmeb/VisDial": ("hn", "VisDial"),
    "mmeb/Visual7W": ("hn", "Visual7W"),
    "mmeb/VisualNews_i2t": ("hn", "VisualNews_i2t"),
    "mmeb/CIRR": ("cand", "CIRR"),
    "mmeb/MSCOCO_grd": ("cand", "MSCOCO"),
    "mmeb/NIGHTS": ("cand", "NIGHTS"),
    "mmeb/GQA": ("extra_gqa", "GQA"),
    "mmeb/ScienceQA": ("extra_sqa", "ScienceQA"),
    "mmeb/TextVQA": ("extra_textvqa", "TextVQA"),
}


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def shard_name(k: int) -> str:
    return f"part-{k:05d}.tfrecord"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


# ============================================================================ inputs
def hf_path(repo: str, revision: str, filename: str) -> str:
    return f"datasets/{repo}@{revision}/{filename}"


def fetch(repo: str, revision: str, filename: str, raw: str) -> str:
    """Local copy of one file of a dataset repo at a pinned revision (``raw/<repo>/<filename>``)."""
    dest = os.path.join(raw, repo.replace("/", "__"), filename)
    if os.path.exists(dest):
        return dest
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo, filename, repo_type="dataset", revision=revision, cache_dir=os.path.join(raw, ".hf"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    os.symlink(os.path.realpath(p), dest + ".tmp")
    os.replace(dest + ".tmp", dest)
    return dest


def list_repo_files(repo: str, revision: str, pattern: str) -> list[str]:
    import fnmatch
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(repo, repo_type="dataset", revision=revision)
    return sorted(f for f in files if fnmatch.fnmatch(f, pattern))


def open_zip(task: str, zips: str | None) -> zipfile.ZipFile:
    """``images_zip/<task>.zip``: a local copy under ``zips`` when there is one, else read remotely (range requests)."""
    if zips and os.path.exists(os.path.join(zips, f"{task}.zip")):
        return zipfile.ZipFile(os.path.join(zips, f"{task}.zip"))
    from huggingface_hub import HfFileSystem
    fh = HfFileSystem().open(hf_path(REPO_ID, REVISION, f"images_zip/{task}.zip"), "rb", block_size=1 << 20)
    return zipfile.ZipFile(fh)


def zip_members(zf: zipfile.ZipFile) -> dict[str, tuple[int, int]]:
    """name -> (CRC-32, size) of the uncompressed member; a repeated name resolves to its last entry, as ZipFile does."""
    return {i.filename: (i.CRC, i.file_size) for i in zf.infolist()}


def index_paths(out: str, task: str) -> tuple[str, str]:
    d = os.path.join(out, "index")
    return os.path.join(d, f"{task}.rows.jsonl.gz"), os.path.join(d, f"{task}.members.json.gz")


def run_index(tasks: Sequence[str], out: str, raw: str, zips: str | None) -> dict:
    """Parquet rows and zip central directories of the MMEB-train configs (a few MB per config, no image bytes)."""
    import pyarrow.parquet as pq
    os.makedirs(os.path.join(out, "index"), exist_ok=True)
    summary = {}
    for task in tasks:
        rows_p, mem_p = index_paths(out, task)
        pq_file = fetch(REPO_ID, REVISION, f"{task}/{SPLIT}-00000-of-00001.parquet", raw)
        rows = pq.read_table(pq_file).to_pylist()
        with gzip.open(rows_p + ".tmp", "wt", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(rows_p + ".tmp", rows_p)
        t0 = time.time()
        with open_zip(task, zips) as zf:
            members = zip_members(zf)
        with gzip.open(mem_p + ".tmp", "wt", encoding="utf-8") as fh:
            json.dump(members, fh)
        os.replace(mem_p + ".tmp", mem_p)
        summary[task] = {"rows": len(rows), "parquet_sha256": sha256_file(pq_file), "members": len(members),
                         "columns": sorted(rows[0]) if rows else [], "zip_directory_s": round(time.time() - t0, 1)}
        log(f"[index] {task}: {len(rows):,} rows, {len(members):,} zip members")
    with open(os.path.join(out, "index", "_index.json"), "w") as fh:
        json.dump({"schema": SCHEMA, "repo": REPO_ID, "revision": REVISION, "split": SPLIT, "tasks": summary}, fh,
                  indent=1)
    return summary


def load_index(out: str, task: str) -> tuple[list[dict], dict[str, tuple[int, int]]]:
    rows_p, mem_p = index_paths(out, task)
    with gzip.open(rows_p, "rt", encoding="utf-8") as fh:
        rows = [json.loads(line) for line in fh]
    with gzip.open(mem_p, "rt", encoding="utf-8") as fh:
        members = {k: tuple(v) for k, v in json.load(fh).items()}
    return rows, members


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# ============================================================================ plan
@dataclass
class Rec:
    shard: int
    pos: int
    row: int                        # index of the source row (parquet row; extra: running index of the stream)
    query_text: str
    text: str
    neg_text: str = ""
    jpg: str = ""                   # zip member name (MMEB-train) or "<data file>#<row>" (extra)
    cand_jpg: str = ""
    jpg_crc: int = -1
    jpg_size: int = -1
    cand_crc: int = -1
    cand_size: int = -1


def clean_query(q: str | None) -> str:
    return IMG_PH.sub("", q or "").strip()


def member_name(rel: str, task: str, names: Mapping) -> str | None:
    """The zip member an MMEB-train image path resolves to (the July resolution order)."""
    for cand in (rel, rel.lstrip("./"), rel[len("images/"):] if rel.startswith("images/") else rel, f"{task}/{rel}"):
        if cand in names:
            return cand
    return None


def plan_mmeb(run: Run, task: str, rows: Sequence[Mapping], members: Mapping[str, tuple[int, int]]
              ) -> tuple[list[Rec], collections.Counter]:
    idx = list(range(len(rows)))
    random.Random(SEED).shuffle(idx)
    out: list[Rec] = []
    counts: collections.Counter = collections.Counter()
    for i in idx:
        if len(out) >= run.cap:
            break
        r = rows[i]
        qi, pi = (r.get("qry_image_path") or "").strip(), (r.get("pos_image_path") or "").strip()
        qt, pt = clean_query(r.get("qry")), (r.get("pos_text") or "").strip()
        neg = (r.get("neg_text") or "").strip() if run.neg_text else ""
        if run.both_images and qi and pi:
            refs, rec = (qi, pi), dict(query_text=qt, text="", neg_text="")
        elif qi and not pi and pt:
            refs, rec = (qi,), dict(query_text=qt, text=pt, neg_text=neg)
        elif pi and not qi and qt:
            refs, rec = (pi,), dict(query_text="", text=qt, neg_text="")
        else:
            counts["skip:no_image_text_pair"] += 1
            continue
        names = [member_name(p, task, members) for p in refs]
        if any(n is None for n in names):
            counts["skip:image_not_in_zip"] += 1
            continue
        k = len(out)
        rr = Rec(shard=k // run.shard, pos=k % run.shard, row=i, jpg=names[0], **rec)
        rr.jpg_crc, rr.jpg_size = members[names[0]]
        if len(names) == 2:
            rr.cand_jpg = names[1]
            rr.cand_crc, rr.cand_size = members[names[1]]
        out.append(rr)
    counts["rows"] = len(out)
    counts["source_rows"] = len(rows)
    return out, counts


def _varint_len(n: int) -> int:
    k = 1
    while n >= 0x80:
        n >>= 7
        k += 1
    return k


def _ld_len(n: int) -> int:
    """Length of one length-delimited protobuf field with a one-byte tag holding ``n`` bytes."""
    return 1 + _varint_len(n) + n


def frame_len(run: Run, task: str, rec: Rec) -> int:
    """Exact TFRecord frame size of ``rec`` (needs the image sizes only)."""
    lens = value_lengths(run, task, rec)
    entries = 0
    for k in run.keys:
        feature = _ld_len(_ld_len(lens[k]))                    # Feature{bytes_list{value}}
        entries += _ld_len(_ld_len(len(k)) + _ld_len(feature))     # Features.feature map entry
    return 12 + _ld_len(entries) + 4


def value_lengths(run: Run, task: str, rec: Rec) -> dict[str, int]:
    return {"jpg": rec.jpg_size, "cand_jpg": max(rec.cand_size, 0),
            "src": len(f"{src_prefix(run)}/{task}".encode()), "query_text": len(rec.query_text.encode()),
            "text": len(rec.text.encode()), "neg_text": len(rec.neg_text.encode())}


def src_prefix(run: Run) -> str:
    return "mmeb_train" if run.source == "mmeb_train" else "extra"


def encode_rec(run: Run, task: str, rec: Rec, jpg: bytes, cand: bytes = b"") -> bytes:
    """The TFRecord frame of one row, features serialized in the run's key order."""
    vals = {"jpg": jpg, "cand_jpg": cand, "src": f"{src_prefix(run)}/{task}".encode(),
            "query_text": rec.query_text.encode(), "text": rec.text.encode(), "neg_text": rec.neg_text.encode()}
    return frame_record(encode_example({k: (KIND_BYTES, [vals[k]]) for k in run.keys}, sort_keys=False))


def plan_paths(out: str, dataset_id: str) -> tuple[str, str]:
    d = os.path.join(out, "plan")
    return os.path.join(d, f"{slug(dataset_id)}.jsonl.gz"), os.path.join(d, f"{slug(dataset_id)}.json")


def write_plan(out: str, dataset_id: str, recs: Sequence[Rec], counts: Mapping, extra: Mapping | None = None) -> dict:
    run_name, task = DATASETS[dataset_id]
    run = RUNS[run_name]
    rec_p, sum_p = plan_paths(out, dataset_id)
    os.makedirs(os.path.dirname(rec_p), exist_ok=True)
    with gzip.open(rec_p + ".tmp", "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    os.replace(rec_p + ".tmp", rec_p)
    shards = collections.Counter(r.shard for r in recs)
    sizes = collections.Counter()
    if run.source == "mmeb_train":
        for r in recs:
            sizes[r.shard] += frame_len(run, task, r)
    plan = {"schema": SCHEMA, "dataset_id": dataset_id, "run": asdict(run), "task": task, "counts": dict(counts),
            "rows": len(recs), "shards": {shard_name(k): {"rows": shards[k], "bytes": sizes.get(k)} for k in sorted(shards)},
            "seed": SEED, **(extra or {})}
    with open(sum_p, "w") as fh:
        json.dump(plan, fh, indent=1)
    return plan


def read_plan(out: str, dataset_id: str) -> tuple[dict, list[Rec]]:
    rec_p, sum_p = plan_paths(out, dataset_id)
    with open(sum_p) as fh:
        plan = json.load(fh)
    with gzip.open(rec_p, "rt", encoding="utf-8") as fh:
        recs = [Rec(**json.loads(line)) for line in fh]
    return plan, recs


def run_plan(dataset_id: str, out: str, raw: str) -> dict:
    run_name, task = DATASETS[dataset_id]
    run = RUNS[run_name]
    if run.source == "mmeb_train":
        rows, members = load_index(out, task)
        recs, counts = plan_mmeb(run, task, rows, members)
        with open(os.path.join(out, "index", "_index.json")) as fh:
            idx = json.load(fh)
        extra = {"source": {"repo": REPO_ID, "revision": REVISION, "split": SPLIT, **idx["tasks"][task]}}
    else:
        recs, counts, extra = plan_extra(run, task, raw)
    plan = write_plan(out, dataset_id, recs, counts, extra)
    log(f"[plan] {dataset_id}: {len(recs):,} rows in {len(plan['shards'])} shards; {dict(counts)}")
    return plan


# ============================================================================ extra VQA
def extra_files(name: str, raw: str) -> list[str]:
    """Data files of one extra source in streaming order: the local copy under ``raw`` when there is one, else an
    ``hf://`` path read with range requests (only the columns and row groups asked for are transferred)."""
    repo, rev, pattern = EXTRA_SOURCES[name]
    out = []
    for f in list_repo_files(repo, rev, pattern):
        local = os.path.join(raw, repo.replace("/", "__"), f)
        out.append(local if os.path.exists(local) else "hf://" + hf_path(repo, rev, f))
    return out


def open_parquet(path: str):
    import pyarrow.parquet as pq
    if path.startswith("hf://"):
        from huggingface_hub import HfFileSystem
        return pq.ParquetFile(HfFileSystem().open(path[len("hf://"):], "rb", block_size=1 << 22))
    return pq.ParquetFile(path)


def extra_rows(task: str, raw: str) -> Iterable[tuple[str, dict]]:
    """(source ref "<file>#<row>", text columns + ``has_image``) in streaming order. Only the ``image.path`` leaf is
    read for presence (a row without an image has a null struct); image bytes are read at build / verify time."""
    cols = {"GQA": ["imageId", "question", "fullAnswer"], "ScienceQA": ["question", "choices", "answer", "image.path"],
            "TextVQA": ["question", "answers", "image.path"]}[task]
    for f in extra_files(task, raw):
        t = open_parquet(f).read(columns=cols)
        base = os.path.basename(f)
        for j, r in enumerate(t.to_pylist()):
            if "image" in r:
                r["has_image"] = r.pop("image") is not None
            yield f"{base}#{j}", r


def gqa_image_index(raw: str) -> dict[str, str]:
    """GQA imageId -> "<file>#<row>" of ``train_balanced_images`` (the July run joined on it; a repeated id keeps its
    last row, as the July dict did)."""
    idx = {}
    for f in extra_files("GQA_images", raw):
        base = os.path.basename(f)
        for j, i in enumerate(open_parquet(f).read(columns=["id"]).column("id").to_pylist()):
            idx[str(i)] = f"{base}#{j}"
    return idx


def plan_extra(run: Run, task: str, raw: str) -> tuple[list[Rec], collections.Counter, dict]:
    counts: collections.Counter = collections.Counter()
    out: list[Rec] = []
    seen: collections.Counter = collections.Counter()
    images = gqa_image_index(raw) if task == "GQA" else None
    for n, (ref, r) in enumerate(extra_rows(task, raw)):
        if len(out) >= run.cap:
            break
        q = (r.get("question") or "").strip()
        if task == "GQA":
            jpg, ans = images.get(str(r.get("imageId"))), (r.get("fullAnswer") or "").strip()
            if not jpg or not ans or not q:
                counts["skip:missing"] += 1
                continue
        elif task == "ScienceQA":
            choices, ai = r.get("choices") or [], r.get("answer")
            if not r["has_image"] or not q or not isinstance(ai, int) or ai >= len(choices):
                counts["skip:no_image_or_answer"] += 1
                continue
            jpg, ans = ref, str(choices[ai]).strip()
            if not ans:
                counts["skip:empty_answer"] += 1
                continue
        else:
            answers = [str(a).strip().lower() for a in (r.get("answers") or []) if str(a).strip()]
            if not q or not answers:
                counts["skip:no_question_or_answers"] += 1
                continue
            ans = collections.Counter(answers).most_common(1)[0][0]
            if seen[ans] >= TEXTVQA_MAX_PER_ANSWER:
                counts["skip:answer_cap"] += 1
                continue
            if not r["has_image"]:
                counts["skip:no_image"] += 1
                continue
            seen[ans] += 1
            jpg = ref
        k = len(out)
        out.append(Rec(shard=k // run.shard, pos=k % run.shard, row=n, query_text=EXTRA_INSTR.format(q=q), text=ans,
                       jpg=jpg))
    counts["rows"] = len(out)
    srcs = {name: {"repo": EXTRA_SOURCES[name][0], "revision": EXTRA_SOURCES[name][1], "files": EXTRA_SOURCES[name][2]}
            for name in ((task, "GQA_images") if task == "GQA" else (task,))}
    return out, counts, {"source": srcs, "jpeg_quality": EXTRA_JPEG_QUALITY}


def reencode_jpeg(data: bytes) -> bytes:
    """The July re-encoding: decode with PIL, convert to RGB when needed, JPEG quality 92."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    if im.mode != "RGB":
        im = im.convert("RGB")
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=EXTRA_JPEG_QUALITY)
    return buf.getvalue()


class ExtraImages:
    """Image bytes of ``<file>#<row>`` refs, read one row group at a time (the last one is kept)."""

    def __init__(self, task: str, raw: str):
        name = "GQA_images" if task == "GQA" else task
        self.files = {os.path.basename(f): f for f in extra_files(name, raw)}
        self._pf: dict = {}
        self._cur, self._col, self._start = None, None, 0

    def _group(self, base: str, row: int) -> tuple[int, int]:
        pf = self._pf.get(base)
        if pf is None:
            pf = self._pf[base] = open_parquet(self.files[base])
        start = 0
        for g in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if row < start + n:
                return g, start
            start += n
        raise IndexError(f"{base}#{row}")

    def raw_bytes(self, ref: str) -> bytes:
        base, j = ref.rsplit("#", 1)
        g, start = self._group(base, int(j))
        if self._cur != (base, g):
            self._col = self._pf[base].read_row_group(g, columns=["image"]).column("image")
            self._cur, self._start = (base, g), start
        img = self._col[int(j) - self._start].as_py()
        if img.get("bytes"):
            return img["bytes"]
        with open(img["path"], "rb") as fh:
            return fh.read()

    def jpeg(self, ref: str) -> bytes:
        return reencode_jpeg(self.raw_bytes(ref))


# ============================================================================ build
class ZipImages:
    def __init__(self, task: str, zips: str | None):
        self.zf = open_zip(task, zips)

    def __call__(self, name: str) -> bytes:
        return self.zf.read(name) if name else b""


def build_shard(job: tuple) -> dict:
    dataset_id, out, raw, zips, k, recs = job
    run_name, task = DATASETS[dataset_id]
    run = RUNS[run_name]
    path = os.path.join(out, run.directory, task, shard_name(k))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if run.source == "mmeb_train":
        images = ZipImages(task, zips)
        get = lambda r: (images(r.jpg), images(r.cand_jpg))  # noqa: E731
    else:
        ex = ExtraImages(task, raw)
        get = lambda r: (ex.jpeg(r.jpg), b"")  # noqa: E731
    h, n, size = hashlib.md5(), 0, 0
    with open(path + ".tmp", "wb") as fh:
        for r in recs:
            jpg, cand = get(r)
            fr = encode_rec(run, task, r, jpg, cand)
            fh.write(fr)
            h.update(fr)
            n += 1
            size += len(fr)
    os.replace(path + ".tmp", path)
    return {"file": os.path.relpath(path, out), "rows": n, "bytes": size, "md5": h.hexdigest()}


def run_build(dataset_id: str, out: str, raw: str, zips: str | None, procs: int) -> dict:
    plan, recs = read_plan(out, dataset_id)
    by: dict[int, list[Rec]] = collections.defaultdict(list)
    for r in recs:
        by[r.shard].append(r)
    jobs = [(dataset_id, out, raw, zips, k, sorted(v, key=lambda r: r.pos)) for k, v in sorted(by.items())]
    with mp.Pool(min(procs, len(jobs))) as pool:
        files = sorted(pool.imap_unordered(build_shard, jobs), key=lambda f: f["file"])
    comp = {"schema": SCHEMA, "dataset_id": dataset_id, "rows": sum(f["rows"] for f in files),
            "bytes": sum(f["bytes"] for f in files), "files": files, "plan": {k: plan[k] for k in ("run", "task", "counts")},
            "host": os.uname().nodename, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    run = RUNS[DATASETS[dataset_id][0]]
    with open(os.path.join(out, run.directory, DATASETS[dataset_id][1], "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh, indent=1)
    log(f"[build] {dataset_id}: {comp['rows']:,} rows, {comp['bytes'] / 1e9:.2f} GB in {len(files)} shards")
    return comp


# ============================================================================ verify
def load_listing(paths: Sequence[str]) -> dict[str, dict]:
    """``gcloud storage objects list --format=json(name,size,md5_hash,crc32c_hash)`` output(s) ->
    "<directory>/<task>/<file>" -> {size, md5 (hex) or None}."""
    out = {}
    for p in paths:
        with open(p) as fh:
            for o in json.load(fh):
                key = o["name"].split(f"{STAGE2}/", 1)[-1]
                md5 = base64.b64decode(o["md5_hash"]).hex() if o.get("md5_hash") else None
                out[key] = {"size": int(o["size"]), "md5": md5, "crc32c": o.get("crc32c_hash")}
    return out


class Crc32c:
    """Streaming CRC-32C of a whole object, the checksum GCS keeps for composite objects (which have no md5).
    google_crc32c when importable, else the numpy block path of ``tfrecord_peek`` continued chunk by chunk."""

    def __init__(self):
        try:
            import google_crc32c
            self._c = google_crc32c.Checksum()
        except ImportError:
            self._c, self._reg = None, 0xFFFFFFFF

    def update(self, data: bytes) -> None:
        if self._c is not None:
            self._c.update(bytes(data))
            return
        from openembed.tools import tfrecord_peek as T
        mv = memoryview(data).cast("B")
        nblk = len(mv) // T._BLOCK if len(mv) >= T._NUMPY_MIN else 0
        if nblk:
            import numpy as np
            cols = np.asfortranarray(np.frombuffer(mv, dtype=np.uint8, count=nblk * T._BLOCK).reshape(nblk, T._BLOCK))
            raw = np.zeros(nblk, dtype=np.uint32)
            mask, eight = np.uint32(0xFF), np.uint32(8)
            for j in range(T._BLOCK):
                raw = T._TABLE_NP[(raw ^ cols[:, j]) & mask] ^ (raw >> eight)
            z0, z1, z2, z3 = T._zero_op_tables(T._BLOCK)
            reg = self._reg
            for r in raw.tolist():
                reg = z0[reg & 0xFF] ^ z1[(reg >> 8) & 0xFF] ^ z2[(reg >> 16) & 0xFF] ^ z3[reg >> 24] ^ r
            self._reg = reg
        self._reg = T._crc_update(self._reg, mv[nblk * T._BLOCK:])

    def gcs(self) -> str:
        """base64 of the big-endian checksum, the form of ``crc32c_hash`` in object listings."""
        v = int.from_bytes(self._c.digest(), "big") if self._c is not None else self._reg ^ 0xFFFFFFFF
        return base64.b64encode(v.to_bytes(4, "big")).decode()


def _fields(payload: bytes) -> tuple[list[str], dict[str, bytes]]:
    ex = parse_example(payload)
    return list(ex), {k: (v[1][0] if v[1] else b"") for k, v in ex.items()}


def verify_shard(job: tuple) -> dict:
    """Read one shard and compare it with the plan rows of that shard (see the module docstring)."""
    dataset_id, uri, recs, frames, sample, out, raw = job
    run_name, task = DATASETS[dataset_id]
    run = RUNS[run_name]
    want_src = f"{src_prefix(run)}/{task}".encode()
    res = {"uri": uri, "planned": len(recs), "rows": 0, "key_order_bad": 0, "text_mismatch": 0, "image_mismatch": 0,
           "frame_mismatch": 0, "examples": [], "sampled": {}}
    extra = ExtraImages(task, raw) if run.source == "extra" else None
    keep = set(range(0, len(recs), max(1, len(recs) // sample))) if sample else set()
    md5, crc = hashlib.md5(), Crc32c()

    class Tee:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            b = self.fh.read(n)
            md5.update(b)
            crc.update(b)
            return b

    def bad(kind: str, i: int, detail: str):
        res[kind] += 1
        if len(res["examples"]) < 5:
            res["examples"].append(f"{kind} at {i}: {detail}")

    with RecordSource(uri) as fh:
        tee = Tee(fh)
        for i, payload in enumerate(iter_tfrecord(tee, verify="full")):
            res["rows"] += 1
            if i >= len(recs):
                bad("text_mismatch", i, "more records than planned")
                continue
            r = recs[i]
            order, v = _fields(payload)
            if tuple(order) != run.keys:
                bad("key_order_bad", i, f"{order}")
            want = {"query_text": r.query_text.encode(), "text": r.text.encode(), "neg_text": r.neg_text.encode(),
                    "src": want_src}
            for k in run.keys:
                if k in want and v.get(k) != want[k]:
                    bad("text_mismatch", i, f"{k}: shard {v.get(k, b'')[:60]!r} plan {want[k][:60]!r}")
            jpg, cand = v.get("jpg", b""), v.get("cand_jpg", b"")
            if run.source == "mmeb_train":
                if (zlib.crc32(jpg), len(jpg)) != (r.jpg_crc, r.jpg_size):
                    bad("image_mismatch", i, f"jpg {r.jpg}")
                if "cand_jpg" in run.keys and (zlib.crc32(cand), len(cand)) != (max(r.cand_crc, 0), max(r.cand_size, 0)):
                    bad("image_mismatch", i, f"cand_jpg {r.cand_jpg}")
            elif i in keep:
                mine = extra.jpeg(r.jpg)
                res["sampled"][str(i)] = {"ref": r.jpg, "bytes_equal": mine == jpg, "len_shard": len(jpg),
                                          "len_ours": len(mine), **pixel_check(mine, jpg)}
            if frames and encode_rec(run, task, r, jpg, cand)[12:-4] != bytes(payload):
                bad("frame_mismatch", i, "re-encoded frame differs")
            if run.source == "mmeb_train" and i in keep:
                res["sampled"][str(i)] = {"member": r.jpg, "sha256": hashlib.sha256(jpg).hexdigest()}
    res["md5"] = md5.hexdigest()            # iter_tfrecord reads to EOF: checksums of the whole object
    res["crc32c"] = crc.gcs()
    if res["rows"] < len(recs):
        bad("text_mismatch", res["rows"], f"{len(recs) - res['rows']} planned rows missing")
    return res


def pixel_check(a: bytes, b: bytes) -> dict:
    try:
        import numpy as np
        from PIL import Image
        x = np.asarray(Image.open(io.BytesIO(a)).convert("RGB"), dtype=np.int16)
        y = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.int16)
        if x.shape != y.shape:
            return {"pixels": f"shape {x.shape} vs {y.shape}"}
        d = np.abs(x - y)
        return {"pixel_max_abs": int(d.max()), "pixel_mean_abs": round(float(d.mean()), 4)}
    except Exception as e:  # noqa: BLE001
        return {"pixels": f"error {e}"}


def check_samples(dataset_id: str, results: Sequence[dict], zips: str | None) -> dict:
    """MMEB-train: fetch the sampled zip members and compare their sha256 with the shard bytes. Extra VQA: count the
    sampled records whose re-encoded image equals the shard's bytes (compared in ``verify_shard``)."""
    run_name, task = DATASETS[dataset_id]
    if RUNS[run_name].source != "mmeb_train":
        n = sum(len(r["sampled"]) for r in results)
        eq = sum(1 for r in results for s in r["sampled"].values() if s.get("bytes_equal"))
        return {"sampled": n, "sha256_equal": eq, "sha256_differ": n - eq} if n else {}
    images = ZipImages(task, zips)
    eq = ne = 0
    for res in results:
        for i, s in res["sampled"].items():
            ok = hashlib.sha256(images(s["member"])).hexdigest() == s["sha256"]
            s["member_sha256_equal"] = ok
            eq, ne = eq + ok, ne + (not ok)
    return {"sampled": eq + ne, "sha256_equal": eq, "sha256_differ": ne}


def run_verify(dataset_id: str, out: str, raw: str, shards: str, listing: Sequence[str], *, frames: bool,
               sample: int, files: Sequence[str] | None, procs: int, zips: str | None) -> dict:
    plan, recs = read_plan(out, dataset_id)
    run_name, task = DATASETS[dataset_id]
    run = RUNS[run_name]
    lst = load_listing(listing) if listing else {}
    by: dict[int, list[Rec]] = collections.defaultdict(list)
    for r in recs:
        by[r.shard].append(r)
    names = [shard_name(k) for k in sorted(by)]
    # sizes of every planned shard against the listing (no data read)
    prefix = f"{run.directory}/{task}/"
    listed = {k[len(prefix):]: v for k, v in lst.items() if k.startswith(prefix) and k.endswith(".tfrecord")}
    size_check = None
    if lst:
        size_check = {"listed_shards": len(listed), "planned_shards": len(names),
                      "same_names": sorted(listed) == names,
                      "size_equal": sum(1 for n in names if plan["shards"][n]["bytes"] == (listed.get(n) or {}).get("size")),
                      "size_differ": [n for n in names if plan["shards"][n]["bytes"] is not None
                                      and plan["shards"][n]["bytes"] != (listed.get(n) or {}).get("size")][:10]}
    todo = list(files) if files else names
    jobs = []
    for n in todo:
        k = int(n.split("-")[1].split(".")[0])
        uri = shards.rstrip("/") + "/" + n
        jobs.append((dataset_id, uri, sorted(by[k], key=lambda r: r.pos), frames, sample, out, raw))
    with mp.Pool(max(1, min(procs, len(jobs)))) as pool:
        results = sorted(pool.imap_unordered(verify_shard, jobs), key=lambda r: r["uri"])
    for res in results:
        n = res["uri"].rsplit("/", 1)[1]
        obj = listed.get(n) or {}
        res["listing_md5"], res["listing_crc32c"] = obj.get("md5"), obj.get("crc32c")
        # the object checksum the listing has: md5, else crc32c (composite uploads carry no md5)
        if res["listing_md5"]:
            res["checksum_equal_listing"] = res["listing_md5"] == res["md5"]
        elif res["listing_crc32c"]:
            res["checksum_equal_listing"] = res["listing_crc32c"] == res["crc32c"]
        else:
            res["checksum_equal_listing"] = None
    samples = check_samples(dataset_id, results, zips) if sample else {}
    tot = lambda k: sum(r[k] for r in results)  # noqa: E731
    rep = {"schema": SCHEMA, "dataset_id": dataset_id, "run": run.name, "task": task, "planned_rows": len(recs),
           "planned_shards": len(names), "read_shards": len(results), "read_rows": tot("rows"),
           "planned_rows_of_read_shards": tot("planned"),
           "key_order_bad": tot("key_order_bad"), "text_mismatch": tot("text_mismatch"),
           "image_mismatch": tot("image_mismatch"), "frame_mismatch": tot("frame_mismatch") if frames else None,
           "checksum_equal_listing": sum(1 for r in results if r["checksum_equal_listing"]),
           "checksum_differ_listing": [r["uri"] for r in results if r["checksum_equal_listing"] is False],
           "size_check": size_check, "samples": samples, "shards": results,
           "verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    rep["pass"] = verdict(rep)
    d = os.path.join(out, "verify")
    os.makedirs(d, exist_ok=True)
    tag = "all" if not files else f"{len(files)}of{len(names)}"
    with open(os.path.join(d, f"{slug(dataset_id)}.{tag}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    log(f"[verify] {dataset_id}: read {rep['read_shards']}/{rep['planned_shards']} shards, {rep['read_rows']:,} rows "
        f"(planned {rep['planned_rows_of_read_shards']:,}); key order bad {rep['key_order_bad']}, text "
        f"{rep['text_mismatch']}, image {rep['image_mismatch']}, frame {rep['frame_mismatch']}; checksum = listing "
        f"{rep['checksum_equal_listing']}/{rep['read_shards']}; sizes {size_check}; samples {samples} -> "
        f"{'PASS' if rep['pass'] else 'FAIL'}")
    return rep


def verdict(rep: Mapping) -> bool:
    ok = rep["read_shards"] > 0 and rep["read_rows"] == rep["planned_rows_of_read_shards"]
    ok = ok and not (rep["key_order_bad"] or rep["text_mismatch"] or rep["image_mismatch"] or rep["frame_mismatch"])
    sc = rep["size_check"]
    if sc is not None:
        ok = ok and sc["same_names"] and (RUNS[rep["run"]].source != "mmeb_train" or sc["size_equal"] == sc["planned_shards"])
    ok = ok and not rep["checksum_differ_listing"]
    s = rep["samples"]
    if s:
        ok = ok and s["sha256_differ"] == 0
    return bool(ok)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("index", "plan", "build", "verify"))
    ap.add_argument("--dataset", action="append", default=[], help="registry id (repeatable); default: all")
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--raw", default=RAW, help="downloaded source files (parquet, extra VQA data files)")
    ap.add_argument("--zips", default=None, help="directory of images_zip/<config>.zip copies; default: read remotely")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--shards", default=None, help="verify: directory or gs:// prefix holding the dataset's shards")
    ap.add_argument("--listing", action="append", default=[], help="verify: bucket listing JSON (sizes, md5)")
    ap.add_argument("--files", default=None, help="verify: comma-separated shard names to read (default: all)")
    ap.add_argument("--frames", action="store_true", help="verify: re-encode every record and compare the frame")
    ap.add_argument("--sample", type=int, default=0, help="verify: records per shard whose source image is checked")
    args = ap.parse_args(argv)
    ids = args.dataset or sorted(DATASETS)
    for d in ids:
        if d not in DATASETS:
            ap.error(f"unknown dataset {d}")
    if args.cmd == "index":
        tasks = sorted({DATASETS[d][1] for d in ids if RUNS[DATASETS[d][0]].source == "mmeb_train"})
        run_index(tasks, args.out, args.raw, args.zips)
        return 0
    for d in ids:
        if args.cmd == "plan":
            run_plan(d, args.out, args.raw)
        elif args.cmd == "build":
            run_build(d, args.out, args.raw, args.zips, args.procs)
        else:
            if not args.shards:
                ap.error("verify needs --shards")
            files = [f.strip() for f in args.files.split(",")] if args.files else None
            run_verify(d, args.out, args.raw, args.shards, args.listing, frames=args.frames, sample=args.sample,
                       files=files, procs=args.procs, zips=args.zips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
