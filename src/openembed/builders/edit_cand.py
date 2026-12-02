"""Image-editing corpora: the second conversion stage, edit_tfrecords -> edit_cand (release, 2026-11-03).

The 25 editing corpora of the final recipe (``edit/*``) are read in place from ``edit_cand/<corpus>/`` (CIRR schema: query
image + edit instruction -> edited image). They were made in two stages:

1. public sources -> ``edit_tfrecords/<corpus>/`` at the bucket root (fields source_jpg, target_jpg, instruction, dataset,
   width, height, meta_json; ``meta_json`` names the source, e.g. osunlp/MagicBrush), written on 2026-08-11 by a pipeline
   outside this repository. That stage is NOT reproduced here, so these corpora count as ``partial``;
2. ``edit_tfrecords`` -> ``edit_cand``: this module, the conversion of conversion/convert_edit_to_cand.py (July 2026, TF) and
   convert_edit_to_cand_nptf.py (2026-09-16, both never under version control) plus the de-duplication drop sets of
   2026-09-17/18 (applied by datasets_tree/shard_rewrite.py or by the converter).

Conversion, per raw shard, records in order: a record without source or target image or with a blank instruction is
skipped; otherwise ``jpg`` = source_jpg, ``query_text`` = instruction (verbatim), ``text`` = ``neg_text`` = "", ``cand_jpg`` =
target_jpg, ``src`` = "edit/" + dataset (the corpus directory when the field is empty). Image bytes pass through.

What the current shards are (``MODES``)
---------------------------------------
* ``plain`` (14 corpora): cand ``<stem>.tfrecord`` = convert(raw ``<stem>.tfrecord``);
* ``raw_drop`` (ultraedit_v2, seededit, unicedit, gptimageedit_omniedit; 2026-09-18): the raw drop set's ordinals (raw record
  positions, invalid records included) are left out while converting;
* ``cand_drop`` (hqedit, nhredit2; 2026-09-18): cand ``<stem>.v2.tfrecord`` = convert(raw) minus the cand drop set's ordinals
  (positions among the converted records);
* ``raw_cleaned`` (scaleedit, crispedit, anyedit: cand ``.v3``; imgedit, omniedit: cand ``.v2``; 2026-09-17/18): the raw
  layer itself was rewritten to ``<stem>.v3.tfrecord`` with its drop set (the originals were deleted
  afterwards), and the cand shard = convert(raw ``.v3``).

The drop sets (``v2data/edit_clean/{raw_<corpus>,edit__<corpus>}/drop_set.json.gz``: per shard the sorted ordinals) are
data.

The converter runs serialized the feature map in different orders (TensorFlow, per process; the no-TF converter, sorted),
so ``build`` takes the order (default sorted) and ``verify`` reads each cand shard's order from its first record, requires it
constant within the shard and re-encodes every converted record in that order.

    PYTHONPATH=src python3 -m openembed.builders.edit_cand verify --corpus magicbrush --raw R --cand C [--drop-sets D] \\
        [--listing raw.json --listing cand.json]
    PYTHONPATH=src python3 -m openembed.builders.edit_cand build --corpus magicbrush --raw R --out O [--key-order sorted]
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import os
import sys
import time
from typing import Iterable, Iterator, Mapping

from openembed.builders.mmeb_train import Crc32c
from openembed.tools.tfrecord_peek import KIND_BYTES, encode_example, frame_record, iter_tfrecord, parse_example

SCHEMA = "wemm_edit_cand_build_v1"
FIELDS = ("jpg", "query_text", "text", "neg_text", "cand_jpg", "src")
RAW_ROOT = "edit_tfrecords"             # at the bucket root (the first stage's output)
CAND_ROOT = "edit_cand"                 # under the project root
DROP_ROOT = "v2data/edit_clean"

PLAIN = ("aurora", "dressed", "gptimageedit_hqedit", "gptimageedit_ultraedit", "humanedit", "ip2p", "magicbrush", "nein",
         "nhredit", "pica", "picobanana", "pipe", "refedit", "weave")
MODES = {**{c: ("plain", "", "") for c in PLAIN},
         # corpus: (mode, raw suffix, cand suffix)
         "gptimageedit_omniedit": ("raw_drop", "", ""), "seededit": ("raw_drop", "", ""),
         "ultraedit_v2": ("raw_drop", "", ""), "unicedit": ("raw_drop", "", ""),
         "hqedit": ("cand_drop", "", ".v2"), "nhredit2": ("cand_drop", "", ".v2"),
         "scaleedit": ("raw_cleaned", ".v3", ".v3"), "crispedit": ("raw_cleaned", ".v3", ".v3"),
         "anyedit": ("raw_cleaned", ".v3", ".v3"), "imgedit": ("raw_cleaned", ".v3", ".v2"),
         "omniedit": ("raw_cleaned", ".v3", ".v2")}
DATASETS = {f"edit/{c}": c for c in MODES}


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def source_dir(dataset_id: str) -> str:
    """The directory the dataset's tree manifest lists, relative to the project root (collect_rebuild.py)."""
    return f"{CAND_ROOT}/{DATASETS[dataset_id]}"


def stem(name: str) -> str:
    """``anyedit-s05-00175.v3.tfrecord`` -> ``anyedit-s05-00175``."""
    return os.path.basename(name).split(".")[0]


def load_drops(path: str | None) -> dict[str, set[int]]:
    """drop_set.json.gz -> {shard stem: ordinals}."""
    if not path:
        return {}
    with open(path, "rb") as fh:
        d = json.loads(gzip.decompress(fh.read()))
    return {stem(s["uri"]): set(int(x) for x in s["drop"]) for s in d["shards"] if s["drop"]}


def _get(ex: Mapping, name: str) -> bytes:
    v = ex.get(name)
    vals = v[1] if v else []
    return vals[0] if vals and isinstance(vals[0], bytes) else b""


def convert(raw_payloads: Iterable[bytes], corpus: str, *, raw_drop: set[int] = frozenset(),
            cand_drop: set[int] = frozenset(), counts: dict | None = None) -> Iterator[dict[str, bytes]]:
    """The cand records of one raw shard (see the module docstring for the two drop sets)."""
    c = counts if counts is not None else {}
    k = 0                                         # position among the converted records (cand v1 ordinal)
    for o, payload in enumerate(raw_payloads):
        c["raw"] = c.get("raw", 0) + 1
        if o in raw_drop:
            c["dropped_raw"] = c.get("dropped_raw", 0) + 1
            continue
        ex = parse_example(payload)
        src_img, tgt_img, instr = _get(ex, "source_jpg"), _get(ex, "target_jpg"), _get(ex, "instruction")
        if not src_img or not tgt_img or not instr.strip():
            c["skipped_invalid"] = c.get("skipped_invalid", 0) + 1
            continue
        k += 1
        if (k - 1) in cand_drop:
            c["dropped_cand"] = c.get("dropped_cand", 0) + 1
            continue
        dsn = _get(ex, "dataset") or corpus.encode()
        c["out"] = c.get("out", 0) + 1
        yield {"jpg": src_img, "query_text": instr, "text": b"", "neg_text": b"", "cand_jpg": tgt_img, "src": b"edit/" + dsn}


def encode(rec: Mapping[str, bytes], keys: Iterable[str]) -> bytes:
    return frame_record(encode_example({k: (KIND_BYTES, [rec[k]]) for k in keys}, sort_keys=False))


def read_payloads(path: str, sums: dict | None = None) -> Iterator[bytes]:
    """TFRecord payloads of a local shard (CRCs checked); ``sums`` gets the md5 and crc32c of the whole file."""
    md5, crc = hashlib.md5(), Crc32c()

    class Tee:
        def __init__(self, fh):
            self.fh = fh

        def read(self, n=-1):
            b = self.fh.read(n)
            md5.update(b)
            crc.update(b)
            return b

    with open(path, "rb") as fh:
        yield from iter_tfrecord(Tee(fh), verify="full")
    if sums is not None:
        sums["md5"], sums["crc32c"] = md5.hexdigest(), crc.gcs()


def drops_for(corpus: str, shard_stem: str, drop_dir: str | None) -> tuple[set[int], set[int]]:
    mode = MODES[corpus][0]
    if not drop_dir or mode not in ("raw_drop", "cand_drop"):
        return set(), set()
    kind = "raw_" if mode == "raw_drop" else "edit__"
    d = load_drops(os.path.join(drop_dir, f"{kind}{corpus}.json.gz")).get(shard_stem, set())
    return (d, set()) if mode == "raw_drop" else (set(), d)


def listing_sums(paths: Iterable[str]) -> dict[str, dict]:
    """object basename -> {size, md5 (hex), crc32c} from ``gcloud storage objects list --format=json`` outputs."""
    out = {}
    for p in paths:
        with open(p) as fh:
            for o in json.load(fh):
                out[o["name"]] = {"size": int(o["size"]), "crc32c": o.get("crc32c_hash"),
                                  "md5": base64.b64decode(o["md5_hash"]).hex() if o.get("md5_hash") else None}
    return out


def matches_listing(lst: Mapping[str, dict], suffix: str, sums: Mapping[str, str]) -> bool | None:
    obj = next((v for k, v in lst.items() if k.endswith(suffix)), None)
    if obj is None:
        return None
    return obj["md5"] == sums["md5"] if obj.get("md5") else obj.get("crc32c") == sums["crc32c"]


def run_verify(corpus: str, raw: str, cand: str, drop_dir: str | None, listings: list[str], out: str) -> dict:
    """Convert one raw shard and compare it, record by record, with the cand shard."""
    raw_drop, cand_drop = drops_for(corpus, stem(raw), drop_dir)
    counts: dict = {}
    raw_sums, cand_sums = {}, {}
    mine = convert(read_payloads(raw, raw_sums), corpus, raw_drop=raw_drop, cand_drop=cand_drop, counts=counts)
    res = {"schema": SCHEMA, "dataset_id": f"edit/{corpus}", "mode": MODES[corpus][0], "raw": os.path.basename(raw),
           "cand": os.path.basename(cand), "raw_drop": len(raw_drop), "cand_drop": len(cand_drop), "cand_rows": 0,
           "field_mismatch": 0, "frame_mismatch": 0, "key_orders": [], "examples": []}
    order = None
    for i, payload in enumerate(read_payloads(cand, cand_sums)):
        res["cand_rows"] += 1
        ex = parse_example(payload)
        keys = tuple(ex)
        if order is None:
            order = keys
            res["key_orders"].append(list(keys))
        elif keys != order and list(keys) not in res["key_orders"]:
            res["key_orders"].append(list(keys))
        want = next(mine, None)
        got = {k: _get(ex, k) for k in FIELDS}
        if want is None or got != want or set(keys) != set(FIELDS):
            res["field_mismatch"] += 1
            if len(res["examples"]) < 5:
                diff = [k for k in FIELDS if want is None or got.get(k) != want.get(k)]
                res["examples"].append(f"record {i}: fields differ {diff}")
            continue
        if encode(want, keys)[12:-4] != bytes(payload):
            res["frame_mismatch"] += 1
    extra = sum(1 for _ in mine)                  # converted records the cand shard does not have
    lst = listing_sums(listings)
    res.update({"converted_rows": counts.get("out", 0), "extra_converted": extra, "counts": counts,
                "raw_checksum_equal_listing": matches_listing(lst, f"{RAW_ROOT}/{corpus}/{os.path.basename(raw)}", raw_sums),
                "cand_checksum_equal_listing": matches_listing(lst, f"{CAND_ROOT}/{corpus}/{os.path.basename(cand)}", cand_sums),
                "verified": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    res["pass"] = bool(res["cand_rows"] > 0 and res["field_mismatch"] == 0 and res["frame_mismatch"] == 0 and extra == 0
                       and len(res["key_orders"]) == 1 and res["raw_checksum_equal_listing"] is not False
                       and res["cand_checksum_equal_listing"] is not False
                       and counts.get("dropped_raw", 0) == len(raw_drop) and counts.get("dropped_cand", 0) == len(cand_drop))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, f"edit__{corpus}.{stem(raw)}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    log(f"[verify] edit/{corpus} ({res['mode']}) {stem(raw)}: raw {counts.get('raw', 0):,} -> converted "
        f"{res['converted_rows']:,} (skipped {counts.get('skipped_invalid', 0)}, raw drops {counts.get('dropped_raw', 0)}/"
        f"{len(raw_drop)}, cand drops {counts.get('dropped_cand', 0)}/{len(cand_drop)}); cand {res['cand_rows']:,} rows, "
        f"fields {res['field_mismatch']}, frames {res['frame_mismatch']}, extra {extra}, key orders {len(res['key_orders'])}; "
        f"checksums = listing raw {res['raw_checksum_equal_listing']} cand {res['cand_checksum_equal_listing']} -> "
        f"{'PASS' if res['pass'] else 'FAIL'}")
    return res


def run_build(corpus: str, raw: str, out: str, drop_dir: str | None, key_order: str) -> dict:
    raw_drop, cand_drop = drops_for(corpus, stem(raw), drop_dir)
    keys = sorted(FIELDS) if key_order == "sorted" else tuple(key_order.split(","))
    if set(keys) != set(FIELDS):
        raise SystemExit(f"--key-order must name {FIELDS}")
    path = os.path.join(out, CAND_ROOT, corpus, stem(raw) + MODES[corpus][2] + ".tfrecord")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    counts: dict = {}
    h, n = hashlib.md5(), 0
    with open(path + ".tmp", "wb") as fh:
        for rec in convert(read_payloads(raw), corpus, raw_drop=raw_drop, cand_drop=cand_drop, counts=counts):
            fr = encode(rec, keys)
            fh.write(fr)
            h.update(fr)
            n += 1
    os.replace(path + ".tmp", path)
    log(f"[build] edit/{corpus}: {os.path.relpath(path, out)} {n:,} rows {counts}")
    return {"file": os.path.relpath(path, out), "rows": n, "md5": h.hexdigest(), "counts": counts}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("build", "verify"))
    ap.add_argument("--corpus", required=True, choices=sorted(MODES))
    ap.add_argument("--raw", required=True, help="local copy of the raw shard (edit_tfrecords/<corpus>/<stem>[.v3].tfrecord)")
    ap.add_argument("--cand", help="verify: local copy of the cand shard")
    ap.add_argument("--drop-sets", default=None, help="directory of raw_<corpus>.json.gz / edit__<corpus>.json.gz")
    ap.add_argument("--listing", action="append", default=[], help="verify: bucket listing JSON(s) for the checksums")
    ap.add_argument("--out", default="edit_cand_build")
    ap.add_argument("--key-order", default="sorted", help="build: comma-separated feature order, or 'sorted'")
    args = ap.parse_args(argv)
    if args.cmd == "verify":
        if not args.cand:
            ap.error("verify needs --cand")
        return 0 if run_verify(args.corpus, args.raw, args.cand, args.drop_sets, args.listing, args.out)["pass"] else 1
    run_build(args.corpus, args.raw, args.out, args.drop_sets, args.key_order)
    return 0


if __name__ == "__main__":
    sys.exit(main())
