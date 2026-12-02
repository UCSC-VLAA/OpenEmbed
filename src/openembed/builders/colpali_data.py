"""ColPali training pages of July 2026 (``data/colpali_data``), rebuilt from vidore/colpali_train_set (release, 2026-11-03).

``doc/colpali_train`` reads ``data/colpali_data/part-0000{0..3}.tfrecord`` (2026-07-10), written by a pod-side conversion
that was never under version control. This module is that conversion and checks itself against the uploaded shards
(``verify``), like builders/vqa_ext.py.

Rows: the train split of ``vidore/colpali_train_set`` (``data/train-000NN-of-00082.parquet`` at e13d3594) in file order,
stored reversed (the page is the anchor): ``query_text`` = "", ``text`` = the query without surrounding blanks (52 of the
first 2,000 end in one), ``neg_text`` = "", ``src`` = "colpali", ``jpg`` = the page decoded by PIL, converted to RGB and saved
as JPEG quality 90 (Pillow 12.3.0 reproduces the July bytes); feature order ``query_text text neg_text src jpg``; shard ``k``
holds rows ``k*2,000 ..``. The run had no cap and was cut off while writing: 7,609 rows were written whole (shard 3 holds
1,609) and shard 3 ends with the first 540,096 bytes of the frame of the next row (``CUT``), which is how it was uploaded;
readers stop at the truncated frame (the registry counts 7,609 rows).

Verification (``verify``): each shard is built in memory and its crc32c (the uploads are composite objects, without md5)
and size compared with the bucket listing; with ``--shards`` (local copies) the whole records of the shards present are
compared one by one.

    PYTHONPATH=src python3 -m openembed.builders.colpali_data verify --listing bucket_colpali_data.json --shards DIR --report R.json
    PYTHONPATH=src python3 -m openembed.builders.colpali_data build --out O

Source files are read from ``--raw`` (``<raw>/<file>``, the visdoc download of the repo) or downloaded at the pinned
revision into ``<raw>/<repo with / as __>/<file>``.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Iterator, Sequence

from openembed.builders.mmeb_train import Crc32c, fetch
from openembed.builders.vqa_ext import reencode_jpeg
from openembed.tools.tfrecord_peek import KIND_BYTES, TFRecordError, encode_example, frame_record, iter_tfrecord, parse_example

SCHEMA = "wemm_colpali_data_build_v1"
REPO = ("vidore/colpali_train_set", "e13d3594064836f7fd69fad7e3d2b51065b335c7")     # 2025-06-20
FILES = tuple(f"data/train-{i:05d}-of-00082.parquet" for i in range(82))
RAW = "/data/omni_data_raw/colpali_train_set"                      # the visdoc download (10-10)
BUILD = "/data/omni_build/colpali_data"
DIRECTORY = "data/colpali_data"
SHARD = 2_000
CUT = (7_609, 540_096)          # (rows written whole, bytes of the next row's frame) when the run was cut off
KEYS = ("query_text", "text", "neg_text", "src", "jpg")


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def source_file(f: str, raw: str) -> str:
    p = os.path.join(raw, f)
    return p if os.path.exists(p) else fetch(*REPO, f, raw)


def source_rows(raw: str, limit: int) -> Iterator[tuple[str, bytes]]:
    """(query, page image bytes) of the first ``limit`` rows in file order."""
    import pyarrow.parquet as pq
    n = 0
    for f in FILES:
        pf = pq.ParquetFile(source_file(f, raw))
        for rg in range(pf.num_row_groups):
            t = pf.read_row_group(rg, columns=["query", "image"])
            for q, im in zip(t.column("query").to_pylist(), t.column("image").to_pylist()):
                yield (q or "").strip(), im["bytes"]
                n += 1
                if n >= limit:
                    return


def encode_rec(job: tuple[str, bytes]) -> bytes:
    q, img = job
    f = {"query_text": b"", "text": q, "neg_text": b"", "src": b"colpali", "jpg": reencode_jpeg(img)}
    return encode_example({k: (KIND_BYTES, [f[k]]) for k in KEYS}, sort_keys=False)


def shards(raw: str, procs: int) -> Iterator[tuple[int, list[bytes], bytes]]:
    """(shard index, whole records, trailing bytes): the trailing bytes are the cut-off frame, on the last shard only."""
    buf, k = [], 0
    with mp.Pool(procs) as pool:
        for i, payload in enumerate(pool.imap(encode_rec, source_rows(raw, CUT[0] + 1), chunksize=4)):
            if i == CUT[0]:
                yield k, buf, frame_record(payload)[:CUT[1]]
                return
            buf.append(payload)
            if len(buf) == SHARD:
                yield k, buf, b""
                k, buf = k + 1, []
    if buf:
        yield k, buf, b""


def shard_name(k: int) -> str:
    return f"part-{k:05d}.tfrecord"


def load_listing(paths: Sequence[str]) -> dict[str, dict]:
    out = {}
    for p in paths:
        with open(p) as fh:
            for o in json.load(fh):
                out[o["name"].split("OpenEmbed/", 1)[-1]] = {"size": int(o["size"]), "crc32c": o.get("crc32c_hash")}
    return out


def run_verify(raw: str, listing: Sequence[str], shards_dir: str | None, procs: int, report: str | None) -> dict:
    lst = load_listing(listing)
    listed = sorted(k.rsplit("/", 1)[1] for k in lst if k.startswith(DIRECTORY + "/") and k.endswith(".tfrecord"))
    res = {"schema": SCHEMA, "directory": DIRECTORY, "source": REPO, "rows": 0, "cut": {"rows_written": CUT[0],
           "tail_of_frame": CUT[1]}, "shards": [], "listed_shards": len(listed), "crc32c_equal_listing": 0,
           "records_compared": 0, "record_mismatch": 0, "first_mismatch": None}
    built = []
    for k, recs, tail in shards(raw, procs):
        name = shard_name(k)
        built.append(name)
        c, size = Crc32c(), len(tail)
        for p in recs:
            fr = frame_record(p)
            c.update(fr)
            size += len(fr)
        c.update(tail)
        want = lst.get(f"{DIRECTORY}/{name}") or {}
        ok = c.gcs() == want.get("crc32c") and size == want.get("size")
        res["crc32c_equal_listing"] += int(ok)
        res["rows"] += len(recs)
        res["shards"].append({"name": name, "rows": len(recs), "tail_bytes": len(tail), "bytes": size, "crc32c": c.gcs(),
                              "equal_listing": ok})
        if shards_dir and os.path.exists(os.path.join(shards_dir, name)):
            with open(os.path.join(shards_dir, name), "rb") as fh:
                theirs = iter_tfrecord(fh)
                for i, ours in enumerate(recs):
                    try:
                        t = next(theirs)
                    except (StopIteration, TFRecordError):
                        break
                    res["records_compared"] += 1
                    if bytes(t) != ours:
                        res["record_mismatch"] += 1
                        if res["first_mismatch"] is None:
                            a, b = parse_example(t), parse_example(ours)
                            res["first_mismatch"] = {"shard": name, "record": i, "fields": sorted(
                                x for x in set(a) | set(b) if a.get(x) != b.get(x))}
        log(f"[colpali] {name}: {len(recs):,} rows{f' + {len(tail):,} bytes of a cut-off frame' if tail else ''}, "
            f"{size:,} bytes, crc32c {'=' if ok else '!='} listing")
    res["names_equal_listing"] = built == listed
    res["pass"] = bool(built and res["names_equal_listing"] and res["crc32c_equal_listing"] == len(built)
                       and not res["record_mismatch"])
    res["verified"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    if report:
        with open(report, "w") as fh:
            json.dump(res, fh, indent=1)
    log(f"[colpali] {res['rows']:,} rows in {len(built)} shards, crc32c = listing {res['crc32c_equal_listing']}/{len(built)}, "
        f"records compared {res['records_compared']:,} ({res['record_mismatch']} differ) -> {'PASS' if res['pass'] else 'FAIL'}")
    return res


def run_build(raw: str, out: str, procs: int) -> None:
    d = os.path.join(out, DIRECTORY)
    os.makedirs(d, exist_ok=True)
    for k, recs, tail in shards(raw, procs):
        path = os.path.join(d, shard_name(k))
        with open(path + ".tmp", "wb") as fh:
            for p in recs:
                fh.write(frame_record(p))
            fh.write(tail)
        os.replace(path + ".tmp", path)
        log(f"[colpali] {shard_name(k)}: {len(recs):,} rows")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "verify"))
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out", default=BUILD)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--listing", action="append", default=[])
    ap.add_argument("--shards", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        run_build(args.raw, args.out, args.procs)
        return 0
    return 0 if run_verify(args.raw, args.listing, args.shards, args.procs, args.report)["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
