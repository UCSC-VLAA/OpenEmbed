"""M1 WebQA: download TIGER-Lab/MMEB-train WebQA (parquet + image archive) and build RecordV2 staging shards.

``mmeb/WebQA`` is ``t>it``: query = question, target = Wikipedia image + its caption (the MMEB-v2 eval renders the
candidate as image + "Represent the given Wikipedia image with related text information: <caption>"). The B1
build kept only the image and the question (``make_mmeb_train_tfrecords.py`` dropped ``pos_text``), so the rows are
rebuilt from the raw MMEB-train files.

Steps (run on a central1 host with internet access; never on the laptop)
------------------------------------------------------------------------
1. ``download`` (NOT used: the files were downloaded separately, 2026-09-15): resolve the repo revision (commit sha), list the WebQA parquet file(s) and ``images_zip/WebQA.zip``,
   download them at that revision with ``huggingface_hub`` (no dataset scripts, no remote code), sha256 each file,
   upload them write-once to ``$B/v2data/downloads/mmeb_train/WebQA/`` with ``SOURCE.json`` (repo, revision, files,
   sizes, sha256, time).
2. ``stage``: parquet + zip (read back from GCS) -> ``$B/v2data/m1/WebQA/part-*.tfrecord`` (the registry's planned
   source) + ``manifest.txt`` + ``_COMPLETE.json``. Row mapping:
   * query_text  = ``qry`` without media placeholders and without the leading eval instruction (key I-WEBQA);
   * target_image = zip member of ``pos_image_path`` (same path variants as the B1 builder), bytes unchanged;
   * target_text = ``pos_text`` without placeholders and without the leading target instruction (key T-WIKI-IT);
   * no negatives (registry k = 0), instruction empty, group_key = content key of the target image,
     provenance ``<parquet uri>#row=<i>``.
   Rows missing the image, the question or the caption are dropped and counted.
3. The standard tree rewrite then builds ``$B/datasets/document/mmeb/WebQA/`` (``build.py --scan-after-build``): the
   dataset stays disabled until the contamination agent has scanned the tree shards.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
import os
import sys
import tempfile
import time
import zipfile
from typing import Mapping

from openembed import records as R
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L

REPO_ID = "TIGER-Lab/MMEB-train"
# Hub metadata read 2026-09-15: revision 76dd0a440b6d4c02776830a804443fffbb2d0bfa (lastModified 2025-01-28);
# WebQA/original-00000-of-00001.parquet 2,573,567 B (LFS sha256 b1580e6d34a9...), images_zip/WebQA.zip 245,028,204 B
# (LFS sha256 c5e5c40b9c7c...).
PINNED_REVISION = "76dd0a440b6d4c02776830a804443fffbb2d0bfa"
TASK = "WebQA"
DOWNLOAD_ROOT = f"{L.V2DATA}/downloads/mmeb_train/{TASK}"
STAGE_ROOT = f"{L.V2DATA}/m1/{TASK}"
DATASET_ID = "mmeb/WebQA"
ROWS_PER_SHARD = 2000
PLACEHOLDERS = ("<|image_1|>", "<image>", "<|image_pad|>")


# ----------------------------------------------------------------------------- download
def list_repo_files(revision: str | None = None) -> tuple[str, list[dict]]:
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.dataset_info(REPO_ID, revision=revision, files_metadata=True)
    files = []
    for s in info.siblings or []:
        name = s.rfilename
        # the "original" split (what the B1 build used); "train" is a byte-identical copy and "diverse_instruction"
        # rewrites the instructions, which the registry resolves at read time anyway
        if (name.startswith(f"{TASK}/original-") and name.endswith(".parquet")) or name == f"images_zip/{TASK}.zip":
            files.append({"name": name, "size": s.size, "lfs_sha256": getattr(getattr(s, "lfs", None), "sha256", None)})
    return info.sha, sorted(files, key=lambda f: f["name"])


def download(*, out_root: str = DOWNLOAD_ROOT, local_dir: str = os.path.expanduser("~/dtree/downloads"),
             revision: str | None = PINNED_REVISION, log=print) -> dict:
    from huggingface_hub import hf_hub_download
    existing = G.read_json(f"{out_root}/SOURCE.json")
    if existing is not None:
        log(f"[m1] download already recorded at revision {existing['revision']}")
        return existing
    sha, files = list_repo_files(revision)
    if not any(f["name"].endswith(".zip") for f in files) or not any(f["name"].endswith(".parquet") for f in files):
        raise RuntimeError(f"{REPO_ID}@{sha}: expected {TASK} parquet(s) and images_zip/{TASK}.zip, got {files}")
    os.makedirs(local_dir, exist_ok=True)
    out = []
    for f in files:
        path = hf_hub_download(REPO_ID, f["name"], repo_type="dataset", revision=sha, local_dir=local_dir)
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(16 << 20), b""):
                h.update(chunk)
        digest = h.hexdigest()
        if f.get("lfs_sha256") and f["lfs_sha256"] != digest:
            raise RuntimeError(f"{f['name']}: sha256 {digest} != hub LFS sha256 {f['lfs_sha256']}")
        dest = f"{out_root}/{f['name']}"
        G.put_file(path, dest)
        out.append({**f, "sha256": digest, "uri": dest, "bytes": os.path.getsize(path)})
        log(f"[m1] {f['name']}: {out[-1]['bytes']:,} bytes sha256 {digest}")
    src = {"repo_id": REPO_ID, "repo_type": "dataset", "revision": sha, "task": TASK, "files": out,
           "downloaded": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "tool": "huggingface_hub.hf_hub_download"}
    G.write_json(f"{out_root}/SOURCE.json", src)
    return src


# ----------------------------------------------------------------------------- mapping
def strip_placeholders(s: str) -> str:
    for p in PLACEHOLDERS:
        s = s.replace(p, "")
    return s.strip()


def strip_prefix(s: str, prefix: str) -> tuple[str, bool]:
    for p in (prefix, prefix.rstrip(), prefix.rstrip(".:").rstrip()):
        if p and s.startswith(p):
            return s[len(p):].strip(), True
    return s.strip(), False


def zip_member(names: set, rel: str) -> str | None:
    rel = (rel or "").strip()
    for cand in (rel, rel.lstrip("./"), rel[len("images/"):] if rel.startswith("images/") else rel, f"{TASK}/{rel}"):
        if cand in names:
            return cand
    return None


def rows_from_table(table, zf: zipfile.ZipFile, instructions: Mapping[str, str], parquet_uri: str
                    ) -> tuple[list[R.RecordV2], collections.Counter]:
    counts = collections.Counter()
    names = set(zf.namelist())
    cols = {c: table.column(c).to_pylist() for c in ("qry", "pos_text", "pos_image_path")}
    q_inst, t_inst = instructions["I-WEBQA"], instructions["T-WIKI-IT"]
    out = []
    for i, (qry, pos_text, pos_img) in enumerate(zip(cols["qry"], cols["pos_text"], cols["pos_image_path"])):
        counts["rows"] += 1
        q, had_q = strip_prefix(strip_placeholders(str(qry or "")), q_inst)
        t, had_t = strip_prefix(strip_placeholders(str(pos_text or "")), t_inst)
        counts["query_instruction_stripped"] += int(had_q)
        counts["target_instruction_stripped"] += int(had_t)
        member = zip_member(names, str(pos_img or ""))
        if not q:
            counts["drop:no_question"] += 1
            continue
        if not t:
            counts["drop:no_caption"] += 1
            continue
        if member is None:
            counts["drop:image_missing_in_zip"] += 1
            continue
        img = zf.read(member)
        rec = R.RecordV2(dataset_id=DATASET_ID, wemm_type="retrieval", task_subtype="wiki_image_text_qa",
                         modality_sig="t>it", query_text=" ".join(q.split()), target_image=img, target_text=t,
                         provenance=f"{parquet_uri}#row={i}|{member}")
        R.assign_keys(rec, source_image=img)
        problems = R.record_problems(rec)
        if problems:
            counts["drop:record_problems"] += 1
            continue
        out.append(rec)
        counts["emit"] += 1
    return out, counts


def _sha256sums(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            out[parts[1]] = parts[0]
    return out


def compare_diverse(train, diverse, instructions: Mapping[str, str]) -> dict:
    """Does ``diverse_instruction`` differ from ``train`` in more than the instruction text? Row-aligned check:
    same row count, same image paths, and the train question / caption (instructions stripped) end each diverse
    query / candidate text."""
    t = {c: train.column(c).to_pylist() for c in ("qry", "pos_text", "pos_image_path")}
    d = {c: diverse.column(c).to_pylist() for c in ("qry", "pos_text", "pos_image_path")}
    n = min(len(t["qry"]), len(d["qry"]))
    same_img = sum(1 for i in range(n) if t["pos_image_path"][i] == d["pos_image_path"][i])
    q_suffix = c_suffix = 0
    for i in range(n):
        q, _ = strip_prefix(strip_placeholders(str(t["qry"][i] or "")), instructions["I-WEBQA"])
        c, _ = strip_prefix(strip_placeholders(str(t["pos_text"][i] or "")), instructions["T-WIKI-IT"])
        q_suffix += int(bool(q) and strip_placeholders(str(d["qry"][i] or "")).endswith(q))
        c_suffix += int(bool(c) and strip_placeholders(str(d["pos_text"][i] or "")).endswith(c))
    return {"rows_train": len(t["qry"]), "rows_diverse": len(d["qry"]), "rows_compared": n,
            "same_image_path": same_img, "train_question_is_suffix_of_diverse_query": q_suffix,
            "train_caption_is_suffix_of_diverse_candidate": c_suffix,
            "differs_only_in_instruction_text": bool(len(t["qry"]) == len(d["qry"]) == same_img == q_suffix == c_suffix)}


def stage(*, download_root: str = DOWNLOAD_ROOT, out_root: str = STAGE_ROOT, instructions: Mapping[str, str],
          log=print) -> dict:
    """Staging from the coordinator's download (2026-09-15): ``PROVENANCE.json`` + ``SHA256SUMS`` +
    ``WebQA/{train,original,diverse_instruction}-*.parquet`` + ``images_zip/WebQA.zip``; ``train`` is canonical."""
    import pyarrow.parquet as pq
    done = G.read_json(f"{out_root}/_COMPLETE.json")
    if done is not None:
        return done
    prov = G.read_json(f"{download_root}/PROVENANCE.json")
    sums = _sha256sums(G.read_text(f"{download_root}/SHA256SUMS") or "")
    if prov is None or not sums:
        raise RuntimeError(f"no PROVENANCE.json / SHA256SUMS under {download_root}")

    def fetch(rel: str) -> bytes:
        data = G.read_bytes(f"{download_root}/{rel}")
        got = hashlib.sha256(data).hexdigest()
        if sums.get(rel) != got:
            raise RuntimeError(f"{rel}: sha256 {got} != SHA256SUMS {sums.get(rel)}")
        return data

    train_rel = f"{TASK}/train-00000-of-00001.parquet"
    diverse_rel = f"{TASK}/diverse_instruction-00000-of-00001.parquet"
    zf = zipfile.ZipFile(io.BytesIO(fetch(f"images_zip/{TASK}.zip")))
    train = pq.read_table(io.BytesIO(fetch(train_rel)))
    diverse = pq.read_table(io.BytesIO(fetch(diverse_rel))) if diverse_rel in sums else None
    recs, counts = rows_from_table(train, zf, instructions, f"{download_root}/{train_rel}")
    tmp = tempfile.mkdtemp(prefix="m1_webqa_")
    n = max(1, -(-len(recs) // ROWS_PER_SHARD))
    files = []
    for k in range(n):
        local = os.path.join(tmp, f"part-{k:05d}-of-{n:05d}.tfrecord")
        part = recs[k * ROWS_PER_SHARD:(k + 1) * ROWS_PER_SHARD]
        with R.TFRecordShardWriter(local) as w:
            for rec in part:
                w.write(rec)
        info = G.put_file(local, f"{out_root}/{os.path.basename(local)}", move=True)
        files.append({"uri": info["uri"], "rows": len(part), "bytes": info["size"], "crc32c": info["crc32c"]})
    G.write_text(f"{out_root}/manifest.txt", "".join(f["uri"] + "\n" for f in files))
    comp = {"schema": "wemm_m1_staging_v1", "dataset_id": DATASET_ID, "source": {**prov, "sha256": sums,
            "canonical_split": train_rel}, "rows": len(recs), "files": files, "counts": dict(counts),
            "diverse_instruction_comparison": compare_diverse(train, diverse, instructions) if diverse is not None else None,
            "mapping": __doc__.split("Row mapping:")[1].split("3. The standard")[0].strip(),
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    G.write_json(f"{out_root}/_COMPLETE.json", comp)
    log(f"[m1] staged {len(recs)} rows in {n} shards: {dict(counts)}; diverse: {comp['diverse_instruction_comparison']}")
    return comp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=("list", "download", "stage"))
    ap.add_argument("--revision", default=PINNED_REVISION)
    args = ap.parse_args(argv)

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    if args.step == "list":
        sha, files = list_repo_files(args.revision)
        print(json.dumps({"revision": sha, "files": files}, indent=1))
    elif args.step == "download":
        download(revision=args.revision, log=log)
    else:
        from openembed.registry import load_registry
        _, inst = load_registry()
        stage(instructions=inst, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
