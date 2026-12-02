"""External VQA and document sets -> the July 2026 conversion shards of conversion/make_vqa_tfrecords.py (release, 2026-11-03).

Six shard sets of the final recipe were written in July 2026 by conversion/make_vqa_tfrecords.py (never under version
control) and are rewritten by the tree builder (``datasets_tree/build.py``): ``ext/cauldron_{dvqa,st_vqa,vqav2}``,
``ext/lov_{ai2d,tqa}`` and ``data/docmatix_data`` (read by ``ext/docmatix`` and, next to two MMEB sets, by
``doc/docvqa_q2page``). This module is that conversion as each run did it, one ``Run`` per uploaded directory, and checks
itself against the uploaded shards (``verify``), like builders/mmeb_train.py.

Runs (``keys``: the order in which that run's TensorFlow writer serialized the feature map, constant within a run)
----
==================  ==========================================  ===========  =======  =====  ===========================================
directory           source (data files, streaming order)        mode         cap      shard  keys
==================  ==========================================  ===========  =======  =====  ===========================================
cauldron_dvqa       HuggingFaceM4/the_cauldron dvqa             cauldron     -        5,000  src text jpg neg_text query_text
cauldron_st_vqa     HuggingFaceM4/the_cauldron st_vqa           cauldron     -        5,000  query_text jpg neg_text text src
cauldron_vqav2      HuggingFaceM4/the_cauldron vqav2            cauldron     400,000  5,000  query_text jpg text neg_text src
lov_ai2d            lmms-lab/LLaVA-OneVision-Data               conversations -       5,000  jpg text neg_text src query_text
                    ai2d(cauldron,llava_format)
lov_tqa             ... tqa(cauldron,llava_format)              conversations -       5,000  query_text src neg_text jpg text
docmatix_data       HuggingFaceM4/Docmatix images (data/)       cauldron     -        2,000  jpg text neg_text src query_text
==================  ==========================================  ===========  =======  =====  ===========================================

Rows (the July code): source rows in streaming order (data files sorted, rows in file order).

* ``cauldron``: a row without images is skipped; otherwise every turn of ``texts`` gives (``images[0]``, ``user``,
  ``assistant``) (multi-page Docmatix documents: the first page);
* ``conversations``: a row without ``image`` is skipped; every human turn is paired with the next gpt turn;
* the question loses ``<|image_N|>`` / ``<image>`` placeholders and surrounding blanks, the answer surrounding blanks; a turn
  with an empty question or answer is skipped;
* ``query_text`` = "Represent the given image with the following question: " + question, ``text`` = answer, ``neg_text`` = "",
  ``src`` = ``vqa/<tag>``; ``jpg`` = the image decoded by PIL, converted to RGB and saved as JPEG quality 90 (every turn
  re-encodes its row's image; Pillow 12.3.0 reproduces the July bytes, see ``verify``);
* shard ``k`` holds rows ``k*shard ..``; ``cap`` stops the run.

What was uploaded is not always what was converted: of cauldron_dvqa's 466 shards, 51 with scattered indices were uploaded
(``uploaded``); the Docmatix run had no cap and was cut off while writing row 47,254 (of a 9.5M-turn stream), so its last
uploaded shard ends with the first 241,752 bytes of that row's frame (``cut``); readers stop at the truncated frame.

Verification (``verify``): per record the TFRecord CRCs, the key order, every text field byte for byte, and with
``--frames`` the whole frame re-encoded from the plan with the shard's own image bytes; sampled records re-encode the source
image and compare bytes (and pixels); the checksum of every shard read (md5, or crc32c for composite uploads) against the
bucket listing; the shard names against the listing. The truncated tail is compared with the re-encoded cut-off row.

    PYTHONPATH=src python3 -m openembed.builders.vqa_ext plan   --out O --dataset ext/cauldron_st_vqa
    PYTHONPATH=src python3 -m openembed.builders.vqa_ext verify --out O --dataset ext/cauldron_st_vqa --shards DIR \\
        --listing bucket_vqa_tfrecords.json --frames --sample 2
    PYTHONPATH=src python3 -m openembed.builders.vqa_ext build  --out O --dataset ext/cauldron_st_vqa

``build`` writes ``O/<directory>/part-NNNNN.tfrecord`` for the uploaded shards (``--all-shards``: every converted shard),
the Docmatix cut included. Source files are read from ``--raw`` (``<raw>/<repo with / as __>/<file>``, Docmatix also from
``DOCMATIX_LOCAL``) when present, else remotely with range requests.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from typing import Iterable, Mapping, Sequence

from openembed.builders.mmeb_train import Crc32c, hf_path, list_repo_files, load_listing, open_parquet, pixel_check
from openembed.tools.tfrecord_peek import KIND_BYTES, RecordSource, TFRecordError, encode_example, frame_record, \
    iter_tfrecord, parse_example

SCHEMA = "wemm_vqa_ext_build_v1"
INSTR = "Represent the given image with the following question: "
IMG_PH = re.compile(r"<\|image_\d+\|>\s*|<image>\s*")
JPEG_QUALITY = 90

CAULDRON = ("HuggingFaceM4/the_cauldron", "847a98a779b1652d65111daf20c972dfcd333605")      # 2024-05-06
LOV = ("lmms-lab/LLaVA-OneVision-Data", "7ca5e5bf8b2006d5dfa0549756198474f0897f63")         # 2025-05-24
DOCMATIX = ("HuggingFaceM4/Docmatix", "0725b65616e0e5f6024be10e38ddf8d8c48664fd")           # 2024-08-26
DOCMATIX_LOCAL = "/data/omni_data_raw/docmatix"      # the visdoc download (10-10), same file names

RAW = "/data/omni_data_raw/vqa_ext"
BUILD = "/data/omni_build/vqa_ext"

DVQA_UPLOADED = (6, 11, 14, 17, 19, 49, 54, 73, 74, 89, 95, 102, 109, 128, 129, 134, 138, 152, 156, 171, 178, 192, 198, 204,
                 212, 237, 245, 253, 263, 266, 286, 330, 332, 339, 352, 356, 357, 375, 388, 395, 397, 400, 402, 404, 408, 417,
                 419, 432, 434, 438, 460)


@dataclass(frozen=True)
class Run:
    name: str
    directory: str                  # relative to the project root of the bucket
    repo: tuple[str, str]           # (repo id, revision)
    pattern: str                    # data files of the split, sorted = streaming order
    mode: str                       # cauldron | conversations
    tag: str                        # src = vqa/<tag>
    shard: int
    keys: tuple[str, ...]
    cap: int = 0                    # 0: no cap
    uploaded: tuple[int, ...] = ()  # shard indices that were uploaded; () = every shard
    cut: tuple[int, int] = (0, 0)   # (rows written, bytes of the next row's frame) when the run was cut off


RUNS = {
    "cauldron_dvqa": Run("cauldron_dvqa", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_dvqa", CAULDRON, "dvqa/train-*.parquet",
                         "cauldron", "cauldron_dvqa", 5_000, ("src", "text", "jpg", "neg_text", "query_text"),
                         uploaded=DVQA_UPLOADED),
    "cauldron_st_vqa": Run("cauldron_st_vqa", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_st_vqa", CAULDRON,
                           "st_vqa/train-*.parquet", "cauldron", "cauldron_st_vqa", 5_000,
                           ("query_text", "jpg", "neg_text", "text", "src")),
    "cauldron_vqav2": Run("cauldron_vqav2", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_vqav2", CAULDRON,
                          "vqav2/train-*.parquet", "cauldron", "cauldron_vqav2", 5_000,
                          ("query_text", "jpg", "text", "neg_text", "src"), cap=400_000),
    "lov_ai2d": Run("lov_ai2d", "OpenEmbed-Stage2-Data/vqa_tfrecords_v8/lov_ai2d", LOV,
                    "ai2d(cauldron,llava_format)/train-*.parquet", "conversations", "LLaVA-OneVision-Data", 5_000,
                    ("jpg", "text", "neg_text", "src", "query_text")),
    "lov_tqa": Run("lov_tqa", "OpenEmbed-Stage2-Data/vqa_tfrecords_v8/lov_tqa", LOV,
                   "tqa(cauldron,llava_format)/train-*.parquet", "conversations", "LLaVA-OneVision-Data", 5_000,
                   ("query_text", "src", "neg_text", "jpg", "text")),
    "docmatix_data": Run("docmatix_data", "data/docmatix_data", DOCMATIX, "data/train-*.parquet", "cauldron", "docmatix",
                         2_000, ("jpg", "text", "neg_text", "src", "query_text"), cut=(47_253, 241_752)),
}
# registry dataset id -> run
DATASETS = {"ext/cauldron_dvqa": "cauldron_dvqa", "ext/cauldron_st_vqa": "cauldron_st_vqa",
            "ext/cauldron_vqav2": "cauldron_vqav2", "ext/lov_ai2d": "lov_ai2d", "ext/lov_tqa": "lov_tqa",
            "ext/docmatix": "docmatix_data"}


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def shard_name(k: int) -> str:
    return f"part-{k:05d}.tfrecord"


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def source_dir(dataset_id: str) -> str:
    """The uploaded directory a dataset's card names, relative to the project root (collect_rebuild.py)."""
    return RUNS[DATASETS[dataset_id]].directory


# ============================================================================ inputs
def data_files(run: Run, raw: str) -> list[str]:
    """The run's data files in streaming order: a local copy when there is one, else an ``hf://`` path."""
    repo, rev = run.repo
    out = []
    for f in list_repo_files(repo, rev, run.pattern):
        local = [os.path.join(raw, repo.replace("/", "__"), f)]
        if repo == DOCMATIX[0]:
            local.append(os.path.join(DOCMATIX_LOCAL, f))
        hit = next((p for p in local if os.path.exists(p)), None)
        out.append(hit or "hf://" + hf_path(repo, rev, f))
    return out


def source_rows(run: Run, raw: str) -> Iterable[tuple[str, int, dict]]:
    """(data file name, row, text columns + ``has_image``) in streaming order; only the ``path`` leaf of the image
    column is read (an absent image is an empty list or a null struct)."""
    cols = ["texts", "images.list.element.path"] if run.mode == "cauldron" else ["conversations", "image.path"]
    for f in data_files(run, raw):
        t = open_parquet(f).read(columns=cols).to_pylist()
        base = os.path.basename(f)
        for j, r in enumerate(t):
            r["has_image"] = bool(r.pop("images")) if run.mode == "cauldron" else r.pop("image") is not None
            yield base, j, r


def turns(run: Run, r: Mapping) -> Iterable[tuple[str, str]]:
    """(question, answer) pairs of one source row, before the empty-text check (the July ``rows()``)."""
    if run.mode == "cauldron":
        for turn in r.get("texts") or []:
            yield turn.get("user"), answer_str(turn.get("assistant"))
        return
    pending = None
    for turn in r.get("conversations") or []:
        role = turn.get("from") or turn.get("role")
        val = turn.get("value") or turn.get("content") or ""
        if role in ("human", "user"):
            pending = val
        elif role in ("gpt", "assistant") and pending is not None:
            yield pending, answer_str(val)
            pending = None


def answer_str(a) -> str:
    """The July ``_answer_str``: str, list (most common), or dict (multiple_choice_answer / answer / text)."""
    if a is None:
        return ""
    if isinstance(a, str):
        return a.strip()
    if isinstance(a, dict):
        for k in ("multiple_choice_answer", "answer", "text"):
            if a.get(k):
                return answer_str(a[k])
        return ""
    if isinstance(a, (list, tuple)) and a:
        flat = [x for x in (answer_str(v) for v in a) if x]
        return collections.Counter(flat).most_common(1)[0][0] if flat else ""
    return str(a).strip()


# ============================================================================ plan
@dataclass
class Rec:
    shard: int
    pos: int
    n: int                          # running index of the row written
    query_text: str
    text: str
    jpg: str                        # "<data file>#<row>": the row's (first) image


def plan_run(run: Run, raw: str, *, all_shards: bool = False) -> tuple[list[Rec], collections.Counter, Rec | None]:
    """Rows of the uploaded shards (every shard with ``all_shards``) and, for a cut-off run, the row being written."""
    keep = None if (all_shards or not run.uploaded) else set(run.uploaded)
    counts: collections.Counter = collections.Counter()
    out: list[Rec] = []
    n = 0
    cut_rec = None
    for base, j, r in source_rows(run, raw):
        if not r["has_image"]:
            counts["skip:row_without_image"] += 1
            continue
        for q, a in turns(run, r):
            if run.cap and n >= run.cap:
                break
            q = IMG_PH.sub("", str(q or "")).strip()
            if not (q and a):
                counts["skip:empty_question_or_answer"] += 1
                continue
            rec = Rec(shard=n // run.shard, pos=n % run.shard, n=n, query_text=INSTR + q, text=a, jpg=f"{base}#{j}")
            if run.cut[0] and n == run.cut[0]:
                cut_rec = rec
                break
            if keep is None or rec.shard in keep:
                out.append(rec)
            n += 1
        if (run.cap and n >= run.cap) or cut_rec is not None:
            break
    counts["rows_written"] = n
    counts["rows_planned"] = len(out)
    return out, counts, cut_rec


def plan_paths(out: str, dataset_id: str) -> tuple[str, str]:
    d = os.path.join(out, "plan")
    return os.path.join(d, f"{slug(dataset_id)}.jsonl.gz"), os.path.join(d, f"{slug(dataset_id)}.json")


def run_plan(dataset_id: str, out: str, raw: str, all_shards: bool = False) -> dict:
    run = RUNS[DATASETS[dataset_id]]
    recs, counts, cut_rec = plan_run(run, raw, all_shards=all_shards)
    rec_p, sum_p = plan_paths(out, dataset_id)
    os.makedirs(os.path.dirname(rec_p), exist_ok=True)
    with gzip.open(rec_p + ".tmp", "wt", encoding="utf-8") as fh:
        for r in recs:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    os.replace(rec_p + ".tmp", rec_p)
    shards = collections.Counter(r.shard for r in recs)
    plan = {"schema": SCHEMA, "dataset_id": dataset_id, "run": asdict(run), "counts": dict(counts), "rows": len(recs),
            "shards": {shard_name(k): {"rows": shards[k]} for k in sorted(shards)},
            "cut_row": asdict(cut_rec) if cut_rec else None, "jpeg_quality": JPEG_QUALITY}
    with open(sum_p, "w") as fh:
        json.dump(plan, fh, indent=1)
    log(f"[plan] {dataset_id}: {counts['rows_written']:,} rows written by the run, {len(recs):,} in {len(shards)} planned "
        f"shards; {dict(counts)}{'; cut at row ' + str(cut_rec.n) if cut_rec else ''}")
    return plan


def read_plan(out: str, dataset_id: str) -> tuple[dict, list[Rec]]:
    rec_p, sum_p = plan_paths(out, dataset_id)
    with open(sum_p) as fh:
        plan = json.load(fh)
    with gzip.open(rec_p, "rt", encoding="utf-8") as fh:
        recs = [Rec(**json.loads(line)) for line in fh]
    return plan, recs


# ============================================================================ images and records
def reencode_jpeg(data: bytes) -> bytes:
    """The July ``_to_jpeg_bytes`` of a decoded image: ``img.convert("RGB").save(JPEG, quality=90)``."""
    from PIL import Image
    im = Image.open(io.BytesIO(data))
    im.load()
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format="JPEG", quality=JPEG_QUALITY)
    return buf.getvalue()


class Images:
    """Source image bytes of ``<file>#<row>`` refs, one row group at a time (the last one is kept)."""

    def __init__(self, run: Run, raw: str):
        self.run = run
        self.files = {os.path.basename(f): f for f in data_files(run, raw)}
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
        col = "images" if self.run.mode == "cauldron" else "image"
        if self._cur != (base, g):
            self._col = self._pf[base].read_row_group(g, columns=[col]).column(col)
            self._cur, self._start = (base, g), start
        v = self._col[int(j) - self._start].as_py()
        img = v[0] if self.run.mode == "cauldron" else v
        if img.get("bytes"):
            return img["bytes"]
        with open(img["path"], "rb") as fh:
            return fh.read()

    def jpeg(self, ref: str) -> bytes:
        return reencode_jpeg(self.raw_bytes(ref))


def encode_rec(run: Run, rec: Rec, jpg: bytes) -> bytes:
    vals = {"jpg": jpg, "text": rec.text.encode(), "query_text": rec.query_text.encode(), "neg_text": b"",
            "src": f"vqa/{run.tag}".encode()}
    return frame_record(encode_example({k: (KIND_BYTES, [vals[k]]) for k in run.keys}, sort_keys=False))


# ============================================================================ build
def build_shard(job: tuple) -> dict:
    dataset_id, out, raw, k, recs, cut = job
    run = RUNS[DATASETS[dataset_id]]
    path = os.path.join(out, run.directory, shard_name(k))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    images = Images(run, raw)
    h, n, size = hashlib.md5(), 0, 0
    with open(path + ".tmp", "wb") as fh:
        for r in recs:
            fr = encode_rec(run, r, images.jpeg(r.jpg))
            fh.write(fr)
            h.update(fr)
            n += 1
            size += len(fr)
        if cut is not None:                       # the July run was cut off while writing this row
            fr = encode_rec(run, cut, images.jpeg(cut.jpg))[:run.cut[1]]
            fh.write(fr)
            h.update(fr)
            size += len(fr)
    os.replace(path + ".tmp", path)
    return {"file": os.path.relpath(path, out), "rows": n, "bytes": size, "md5": h.hexdigest(), "cut_tail": cut is not None}


def run_build(dataset_id: str, out: str, raw: str, procs: int) -> dict:
    plan, recs = read_plan(out, dataset_id)
    cut = Rec(**plan["cut_row"]) if plan.get("cut_row") else None
    by: dict[int, list[Rec]] = collections.defaultdict(list)
    for r in recs:
        by[r.shard].append(r)
    last = max(by) if by else -1
    jobs = [(dataset_id, out, raw, k, sorted(v, key=lambda r: r.pos), cut if (cut and k == last) else None)
            for k, v in sorted(by.items())]
    with mp.Pool(max(1, min(procs, len(jobs)))) as pool:
        files = sorted(pool.imap_unordered(build_shard, jobs), key=lambda f: f["file"])
    comp = {"schema": SCHEMA, "dataset_id": dataset_id, "rows": sum(f["rows"] for f in files),
            "bytes": sum(f["bytes"] for f in files), "files": files, "host": os.uname().nodename,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out, RUNS[DATASETS[dataset_id]].directory, "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh, indent=1)
    log(f"[build] {dataset_id}: {comp['rows']:,} rows, {comp['bytes'] / 1e9:.2f} GB in {len(files)} shards")
    return comp


# ============================================================================ verify
def verify_shard(job: tuple) -> dict:
    """Read one shard and compare it with its plan rows; ``cut``: the row the July run was writing when it stopped."""
    dataset_id, uri, recs, frames, sample, raw, cut = job
    run = RUNS[DATASETS[dataset_id]]
    want_src = f"vqa/{run.tag}".encode()
    res = {"uri": uri, "planned": len(recs), "rows": 0, "key_order_bad": 0, "text_mismatch": 0, "frame_mismatch": 0,
           "examples": [], "sampled": {}, "tail_bytes": 0, "tail_equal": None}
    images = Images(run, raw) if (sample or cut is not None) else None
    keep = set(range(0, len(recs), max(1, len(recs) // sample))) if sample else set()
    md5, crc = hashlib.md5(), Crc32c()

    class Tee:
        """Checksums every byte read; ``since`` holds the bytes read after the last complete frame."""

        def __init__(self, fh):
            self.fh = fh
            self.since = bytearray()

        def read(self, n=-1):
            b = self.fh.read(n)
            md5.update(b)
            crc.update(b)
            self.since += b
            return b

    def bad(kind: str, i: int, detail: str):
        res[kind] += 1
        if len(res["examples"]) < 5:
            res["examples"].append(f"{kind} at {i}: {detail}")

    with RecordSource(uri) as fh:
        tee = Tee(fh)
        try:
            for i, payload in enumerate(iter_tfrecord(tee, verify="full")):
                tee.since = bytearray()          # iter_tfrecord has read exactly through the end of this frame
                res["rows"] += 1
                if i >= len(recs):
                    bad("text_mismatch", i, "more records than planned")
                    continue
                r = recs[i]
                order, v = _fields(payload)
                if tuple(order) != run.keys:
                    bad("key_order_bad", i, f"{order}")
                want = {"query_text": r.query_text.encode(), "text": r.text.encode(), "neg_text": b"", "src": want_src}
                for k in want:
                    if v.get(k) != want[k]:
                        bad("text_mismatch", i, f"{k}: shard {v.get(k, b'')[:60]!r} plan {want[k][:60]!r}")
                jpg = v.get("jpg", b"")
                if frames and encode_rec(run, r, jpg)[12:-4] != bytes(payload):
                    bad("frame_mismatch", i, "re-encoded frame differs")
                if i in keep:
                    mine = images.jpeg(r.jpg)
                    res["sampled"][str(i)] = {"ref": r.jpg, "bytes_equal": mine == jpg, "len_shard": len(jpg),
                                              "len_ours": len(mine), **pixel_check(mine, jpg)}
        except TFRecordError as e:
            res["truncated"] = str(e)
        while True:                       # the rest of the object: the cut-off frame, if any, and the checksums
            if not tee.read(1 << 20):
                break
        tail = bytes(tee.since)
        res["tail_bytes"] = len(tail)
    if tail:
        if cut is None:
            bad("text_mismatch", res["rows"], f"{len(tail)} bytes after the last complete record")
        else:
            mine = encode_rec(run, cut, images.jpeg(cut.jpg))
            res["tail_equal"] = tail == mine[:len(tail)] and len(tail) == run.cut[1]
            res["tail_of_frame"] = f"{len(tail)}/{len(mine)}"
    res["md5"], res["crc32c"] = md5.hexdigest(), crc.gcs()
    if res["rows"] < len(recs):
        bad("text_mismatch", res["rows"], f"{len(recs) - res['rows']} planned rows missing")
    return res


def _fields(payload: bytes) -> tuple[list[str], dict[str, bytes]]:
    ex = parse_example(payload)
    return list(ex), {k: (v[1][0] if v[1] else b"") for k, v in ex.items()}


def run_verify(dataset_id: str, out: str, raw: str, shards: str, listing: Sequence[str], *, frames: bool, sample: int,
               files: Sequence[str] | None, procs: int) -> dict:
    plan, recs = read_plan(out, dataset_id)
    run = RUNS[DATASETS[dataset_id]]
    cut = Rec(**plan["cut_row"]) if plan.get("cut_row") else None
    lst = load_listing(listing) if listing else {}
    by: dict[int, list[Rec]] = collections.defaultdict(list)
    for r in recs:
        by[r.shard].append(r)
    names = [shard_name(k) for k in sorted(by)]
    stage2 = "OpenEmbed-Stage2-Data/"
    prefix = (run.directory[len(stage2):] if run.directory.startswith(stage2) else run.directory) + "/"
    listed = {k[len(prefix):]: v for k, v in lst.items() if k.startswith(prefix) and k.endswith(".tfrecord")}
    if not listed and lst:                 # listings of directories outside OpenEmbed-Stage2-Data keep the full name
        listed = {k.rsplit("/", 1)[1]: v for k, v in lst.items() if f"/{run.directory}/" in f"/{k}" and k.endswith(".tfrecord")}
    last = names[-1] if names else None
    todo = list(files) if files else names
    jobs = []
    for n in todo:
        k = int(n.split("-")[1].split(".")[0])
        jobs.append((dataset_id, shards.rstrip("/") + "/" + n, sorted(by[k], key=lambda r: r.pos), frames, sample, raw,
                     cut if (cut is not None and n == last) else None))
    with mp.Pool(max(1, min(procs, len(jobs)))) as pool:
        results = sorted(pool.imap_unordered(verify_shard, jobs), key=lambda r: r["uri"])
    for res in results:
        obj = listed.get(res["uri"].rsplit("/", 1)[1]) or {}
        if obj.get("md5"):
            res["checksum_equal_listing"] = obj["md5"] == res["md5"]
        elif obj.get("crc32c"):
            res["checksum_equal_listing"] = obj["crc32c"] == res["crc32c"]
        else:
            res["checksum_equal_listing"] = None
    smp = [s for r in results for s in r["sampled"].values()]
    samples = {"sampled": len(smp), "sha256_equal": sum(1 for s in smp if s["bytes_equal"]),
               "sha256_differ": sum(1 for s in smp if not s["bytes_equal"])} if smp else {}
    tot = lambda k: sum(r[k] for r in results)  # noqa: E731
    rep = {"schema": SCHEMA, "dataset_id": dataset_id, "run": run.name, "planned_rows": len(recs),
           "planned_shards": len(names), "read_shards": len(results), "read_rows": tot("rows"),
           "planned_rows_of_read_shards": tot("planned"), "key_order_bad": tot("key_order_bad"),
           "text_mismatch": tot("text_mismatch"), "image_mismatch": 0,
           "frame_mismatch": tot("frame_mismatch") if frames else None,
           "checksum_equal_listing": sum(1 for r in results if r["checksum_equal_listing"]),
           "checksum_differ_listing": [r["uri"] for r in results if r["checksum_equal_listing"] is False],
           "size_check": {"listed_shards": len(listed), "planned_shards": len(names), "same_names": sorted(listed) == names},
           "cut": {"tail_equal": next((r["tail_equal"] for r in results if r["tail_equal"] is not None), None),
                   "tail_of_frame": next((r.get("tail_of_frame") for r in results if r.get("tail_of_frame")), None)}
           if cut is not None else None,
           "samples": samples, "shards": results, "verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    ok = rep["read_shards"] > 0 and rep["read_rows"] == rep["planned_rows_of_read_shards"]
    ok = ok and not (rep["key_order_bad"] or rep["text_mismatch"] or rep["frame_mismatch"] or rep["checksum_differ_listing"])
    ok = ok and (not lst or rep["size_check"]["same_names"]) and (not samples or samples["sha256_differ"] == 0)
    if cut is not None and any(r["uri"].endswith(last) for r in results):
        ok = ok and rep["cut"]["tail_equal"] is True
    rep["pass"] = bool(ok)
    d = os.path.join(out, "verify")
    os.makedirs(d, exist_ok=True)
    tag = "all" if not files else f"{len(files)}of{len(names)}"
    with open(os.path.join(d, f"{slug(dataset_id)}.{tag}.json"), "w") as fh:
        json.dump(rep, fh, indent=1)
    log(f"[verify] {dataset_id}: read {rep['read_shards']}/{rep['planned_shards']} shards, {rep['read_rows']:,} rows "
        f"(planned {rep['planned_rows_of_read_shards']:,}); key order bad {rep['key_order_bad']}, text "
        f"{rep['text_mismatch']}, frame {rep['frame_mismatch']}; checksum = listing {rep['checksum_equal_listing']}/"
        f"{rep['read_shards']}; names {rep['size_check']}; samples {samples}; cut {rep['cut']} -> "
        f"{'PASS' if rep['pass'] else 'FAIL'}")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("plan", "build", "verify"))
    ap.add_argument("--dataset", action="append", default=[], help="registry id (repeatable); default: all")
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--raw", default=RAW, help="local copies of source files, <raw>/<repo with / as __>/<file>")
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--all-shards", action="store_true", help="plan / build every converted shard, not only the uploaded")
    ap.add_argument("--shards", default=None, help="verify: directory or gs:// prefix holding the dataset's shards")
    ap.add_argument("--listing", action="append", default=[], help="verify: bucket listing JSON (sizes, checksums)")
    ap.add_argument("--files", default=None, help="verify: comma-separated shard names to read (default: all planned)")
    ap.add_argument("--frames", action="store_true", help="verify: re-encode every record and compare the frame")
    ap.add_argument("--sample", type=int, default=0, help="verify: records per shard whose image is re-encoded")
    args = ap.parse_args(argv)
    ids = args.dataset or sorted(DATASETS)
    for d in ids:
        if d not in DATASETS:
            ap.error(f"unknown dataset {d}")
    for d in ids:
        if args.cmd == "plan":
            run_plan(d, args.out, args.raw, all_shards=args.all_shards)
        elif args.cmd == "build":
            run_build(d, args.out, args.raw, args.procs)
        else:
            if not args.shards:
                ap.error("verify needs --shards")
            files = [f.strip() for f in args.files.split(",")] if args.files else None
            run_verify(d, args.out, args.raw, args.shards, args.listing, frames=args.frames, sample=args.sample,
                       files=files, procs=args.procs)
    return 0


if __name__ == "__main__":
    sys.exit(main())
