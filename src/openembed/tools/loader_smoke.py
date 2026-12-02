#!/usr/bin/env python3
"""Real-data loader smoke: OpenEmbedLoader on REAL shards with REAL (G2-enforced) blocklists, then a resume.

Checks what unit tests on local synthetic shards cannot: gcloud / gfile byte streams (including the
``-r OFFSET-`` re-open that resume uses), ``DatasetBlocklist`` over GCS, manifest sources, production
adapters on real rows and prefetch threads. Read-only and bounded (``--steps`` x ``--rows`` rows per
dataset). A small generous geometry per modality family is used unless ``--geometries`` is given.

    python3 src/openembed/tools/loader_smoke.py --datasets mmeb/OK-VQA text/msmarco_passage mmeb/CIRR \\
        grd/refexp_matching --rows 32 --steps 8 --resume-at 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import packer as PK  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed.geometry import Geometry, default_bucket_lengths, load_geometry_table  # noqa: E402
from openembed.loader import LoaderConfig, OpenEmbedLoader  # noqa: E402
from openembed.registry import GEOMETRY_IDS, load_registry  # noqa: E402


def smoke_geometries(R: int, budget: int = 1024, doc_budget: int = 1280, n_shards: int = 4) -> dict[str, Geometry]:
    out = {}
    unit = 4 * n_shards
    for gid in GEOMETRY_IDS:
        if gid == "t2t":
            out[gid] = Geometry(gid, rows=R, cols=16 * R, n_bins=24, bin_len=2048, max_docs=17 * R // unit * unit + unit,
                                n_shards=n_shards, max_text_tokens=1024)
            continue
        b = doc_budget if gid.endswith("_doc") else budget
        slots = -(-4 * R // unit) * unit                  # every bucket can hold all images of a small step
        out[gid] = Geometry(gid, rows=R, cols=8 * R, n_bins=4 * n_shards * max(1, R // 16), bin_len=4096,
                            max_docs=9 * R // unit * unit + unit,
                            vision_buckets=tuple((p, slots) for p in default_bucket_lengths(b)),
                            image_max_tokens=b, n_shards=n_shards, max_text_tokens=1024)
    return {k: g.validate() for k, g in out.items()}


def uids(batch):
    return {(u[0],) + tuple(u[1]) + (u[2],) for u in batch["meta"]["row_uids"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=32)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--resume-at", type=int, default=4)
    ap.add_argument("--host-index", type=int, default=1)
    ap.add_argument("--n-hosts", type=int, default=2)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--geometries", default="", help="geometry config (default: small smoke geometries)")
    ap.add_argument("--allow-incomplete-blocklists", action="store_true")
    ap.add_argument("--run-id", default=f"smoke-{os.getpid()}")
    ap.add_argument("--registry", default="", help="registry config (default: the stage-1 registry)")
    args = ap.parse_args(argv)

    specs, inst = load_registry(args.registry) if args.registry else load_registry()
    geos = load_geometry_table(args.geometries) if args.geometries else smoke_geometries(args.rows)
    tok = pf.load_tokenizer()

    def mk(state=None):
        cfg = LoaderConfig(seed=5, host_index=args.host_index, n_hosts=args.n_hosts,
                           shares={n: 1.0 for n in args.datasets}, run_id=args.run_id, lookahead_steps=2,
                           interleave_cycle=2, interleave_block=8, shuffle_buffer_default=64, threaded_io=True,
                           schedule_block=100, workers=args.workers,
                           allow_incomplete_blocklists=args.allow_incomplete_blocklists)
        return OpenEmbedLoader(list(specs), inst, geos, cfg, tokenizer=tok, state=state)

    t0 = time.time()
    ld = mk()
    batches = []
    try:
        for _ in range(args.steps):
            b = ld.next_batch()
            m = b["meta"]
            problems = PK.check_batch(b, geos[m["geometry_id"]])
            c = m["counts"]
            print(f"step {m['step']:3d} {m['dataset_id']:26s} rows={c['rows_valid']}/{geos[m['geometry_id']].rows} "
                  f"cols={c['cols_valid']} docs={c['docs_valid']} tokens={c['tokens_used']} images={c['images_used']} "
                  f"wait={m['data_wait_s']:.1f}s problems={problems}", flush=True)
            if problems:
                raise SystemExit(f"contract problems: {problems}")
            batches.append(b)
        counters = {n: dict(d.stream.counters) for n, d in ld._ds.items() if d.stream}
    finally:
        ld.close()
    print(json.dumps({"stream_counters": counters}, indent=1))
    k = args.resume_at
    snap = json.loads(json.dumps(batches[k - 1]["meta"]["resume"]))
    before = set().union(*(uids(b) for b in batches[:k]))
    after_ref = set().union(*(uids(b) for b in batches[k:])) if len(batches) > k else set()
    n_offsets = sum(1 for e in snap["datasets"].values() for p in e["stream"]["plans"] if p["start"][1] > 0)
    ld2 = mk(state=snap)
    try:
        res = [ld2.next_batch() for _ in range(args.steps)]
        first = {n: d.stream.first_read[:3] for n, d in ld2._ds.items() if d.stream}
    finally:
        ld2.close()
    after_res = set().union(*(uids(b) for b in res))
    print(f"resume from step {k}: plans re-opened at a byte offset: {n_offsets}; first reads: {first}")
    print(f"replayed rows: {len(after_res & before)} | rows the reference shipped after {k}: {len(after_ref)} | "
          f"of those shipped after resume: {len(after_ref & after_res)}")
    if after_res & before:
        raise SystemExit("resume replayed rows that shipped before the snapshot")
    print(f"OK in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
