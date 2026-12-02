"""Each dataset's REAL per-step token demand, and the smallest bin count that still ships every row. No pixels.

Why (2026-09-23): a geometry's LLM capacity (``n_bins x bin_len`` per host) is computed on every step whether the
packer filled it or not -- within one geometry device time does not move with token fill (production it2t_s:
cls/places365 at 24% fill 3.81 s/step, enrich/cap_dense at 65% 3.85 s). Per dataset the demand is stable (CV
0.1-4% across steps and hosts), so a tier sized to the dataset's own demand removes padding without touching rows,
columns or negatives. The measurement that sized today's tiers (
2026-09-18) reads the FIRST ~333 records of 3 shards and is stale for 14 of 87 datasets (edit/weave real mean
3.2x the measured one, edit/pica 1.7x, ...) -- exactly the kind of error behind the 2026-09-20 ``it2i_large_s``
tier that shipped 320 of 512 rows.

This tool reads what training reads: the same ``OpenEmbedLoader`` (registry, per-host shard order, interleave, shuffle
buffer, blocklists, mined side-cars, label pools) over ONE dataset, with sizes-only processing (image headers ->
grids, no pixel decode) and the real ``StepPacker`` as a dry run. Every step it packs the offered rows at the
production geometry (that drives the loader, as in training) and, for every CANDIDATE ``n_bins`` (same geometry
otherwise), packs ``candidate carry + the step's fresh rows`` with that candidate's own carry. A candidate that
ships R rows on every step keeps ``offered = R * (1 + margin)``, i.e. it sees exactly the rows training would,
so "ships R on every step, never truncates the label pool" is an exact test on this data, not an estimate.

One dataset / host index per process (``--dataset``); ``--all`` runs every enabled dataset x ``--host_indices``
as nice'd subprocesses, skipping outputs that already exist (restartable, and a double launch is harmless).

  JAX_PLATFORMS=cpu OPENEMBED_GCS_CLIENT=1 nice -n 10 ~/venv_train/bin/python src/openembed/tools/tier_check.py \\
      --all --jobs 40 --host_indices 0,5 --steps 40 --out_dir ~/train/tiercheck/r1
  python src/openembed/tools/tier_check.py --summarize ~/train/tiercheck/r1     # per dataset: demand + min feasible bins
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import functools
import glob
import json
import math
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "src", "openembed"), os.path.join(REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg):
    print(f"[tier_check {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def out_path(out_dir: str, dataset: str, host_index: int) -> str:
    return os.path.join(out_dir, f"{dataset.replace('/', '__')}.h{host_index}.jsonl")


def ladder(base_bins: int, n_shards: int, tokens: int, bin_len: int, max_candidates: int = 24) -> list[int]:
    """Candidate n_bins: multiples of n_shards from just below the token lower bound up to the production value."""
    lo = max(n_shards, int(math.floor(0.97 * tokens / bin_len / n_shards)) * n_shards)
    lo = min(lo, base_bins)
    n = (base_bins - lo) // n_shards + 1
    step = n_shards * max(1, int(math.ceil(n / max_candidates)))
    out = list(range(lo, base_bins, step))
    return sorted(set(out + [base_bins]))


def run_one(args) -> int:
    os.environ["OPENEMBED_VISUAL_BUDGET"] = str(args.visual_budget)
    os.environ["OPENEMBED_DOC_BUDGET"] = str(args.doc_budget)
    from openembed.geometry import load_geometry_table                                 # noqa: E402
    from openembed.loader import LoaderConfig, OpenEmbedLoader                              # noqa: E402
    from openembed.packer import StepPacker                                            # noqa: E402
    from openembed.processor import SampleProcessor                                    # noqa: E402
    from openembed.registry import TIER_SEP, geometry_family, load_registry          # noqa: E402

    table = load_geometry_table(args.geometries)        # train_config_stage1.GEOMETRY_TABLE (no jax import)
    specs, instr = load_registry(args.registry)
    by = {s.name: s for s in specs}
    if args.dataset not in by or not by[args.dataset].enabled:
        raise SystemExit(f"{args.dataset}: not an enabled registry dataset")
    lcfg = LoaderConfig(seed=args.seed, host_index=args.host_index, n_hosts=args.n_hosts,
                        run_id=f"tiercheck_{os.getpid()}", shares={args.dataset: 1.0}, workers=0,
                        threaded_io=True, byte_source=args.byte_source, keep_last_offered=True,
                        max_io_retries=8, skip_unreadable_shards=True)
    t0 = time.time()
    if args.override:
        # a roomier (or different) shape for THIS dataset, e.g. when its production geometry itself drops rows: the
        # loader is driven by it, and the candidates vary n_bins on top of it
        fam = table[by[args.dataset].geometry]
        over = json.loads(args.override)
        if "vision_buckets" in over:
            over["vision_buckets"] = tuple(tuple(b) for b in over["vision_buckets"])
        if "n_bins" in over and geometry_family(fam.geometry_id) != fam.geometry_id:
            raise SystemExit(f"--override n_bins: {args.dataset} sits on bin tier {fam.geometry_id}, whose id names its "
                             f"n_bins; run it with OPENEMBED_BIN_TIERS=0 (on its family) to override n_bins")
        table = dict(table)
        table[fam.geometry_id] = dataclasses.replace(fam, **over).validate()
    loader = OpenEmbedLoader(specs, instr, table, lcfg, tokenizer_path=args.tokenizer, log=log)
    ds = loader._ds[args.dataset]
    geo = ds.geometry
    R = geo.rows
    # sizes only: the inline worker's processor without pixel decode (same specs, limits, label vocabs)
    w, p = loader._inline_worker, loader._payload
    w["proc"] = SampleProcessor(p["specs"], p["instructions"], loader.tok, limits=p["limits"], decode_pixels=False,
                                decode_mode=p["decode_mode"], label_vocabs=p.get("label_vocabs") or {})
    ds.packer.pack = functools.partial(ds.packer.pack, dry_run=True)
    log(f"{args.dataset} h{args.host_index}: loader ready in {time.time() - t0:.0f}s, geometry {geo.geometry_id} "
        f"({geo.n_bins} x {geo.bin_len}), {len(ds.shards)} shards")

    cands: dict[int, dict] = {}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    tmp = args.out + ".part"
    t_start = time.time()
    try:
        with open(tmp, "w", buffering=1) as fh:
            for step in range(args.steps):
                n_carry = len(ds.carry)
                batch = loader.next_batch()
                meta = batch["meta"]
                c = meta["counts"]
                offered = loader.last_offered
                fresh = offered[n_carry:]
                if not cands:                                    # candidates from the first step's demand
                    fam_id = geometry_family(geo.geometry_id)
                    for nb in ladder(geo.n_bins, geo.n_shards, c["tokens_used"], geo.bin_len):
                        cand = dataclasses.replace(geo, geometry_id=f"{fam_id}{TIER_SEP}{nb}", n_bins=nb)
                        cands[nb] = {"packer": StepPacker(cand), "carry": [], "failed_at": None}
                label_docs, label_idx = loader._label_pool(ds, step)
                res_c = {}
                for nb, cd in cands.items():
                    if cd["failed_at"] is not None:
                        continue
                    r = cd["packer"].pack(step=step, dataset_id=args.dataset, rows=cd["carry"] + fresh,
                                          n_carry=len(cd["carry"]), label_docs=label_docs,
                                          label_pool_indices=label_idx, dry_run=True)
                    cc = r.batch["meta"]["counts"]
                    cd["carry"] = r.carried
                    ok = (cc["rows_valid"] == R and cc.get("label_pool_truncated", 0) <= c.get("label_pool_truncated", 0)
                          and len(r.dropped) <= c.get("rows_dropped", 0))
                    if not ok:
                        cd["failed_at"] = step
                    res_c[nb] = [cc["rows_valid"], cc.get("label_pool_truncated", 0), len(r.dropped), cc["tokens_used"],
                                 len(r.carried)]
                fh.write(json.dumps({
                    "step": step, "dataset": args.dataset, "host_index": args.host_index, "geometry": geo.geometry_id,
                    "n_bins": geo.n_bins, "bin_len": geo.bin_len, "n_carry": n_carry, "n_fresh": len(fresh),
                    "rows_valid": c["rows_valid"], "tokens_used": c["tokens_used"], "docs_valid": c["docs_valid"],
                    "cols_valid": c["cols_valid"], "cols_explicit": c.get("cols_explicit"),
                    "images_used": c.get("images_used"), "images_per_bucket": c.get("images_per_bucket"),
                    "images_spilled": c.get("images_spilled"), "patches_used": c.get("patches_used"),
                    "label_pool_truncated": c.get("label_pool_truncated", 0), "rows_dropped": c.get("rows_dropped", 0),
                    "rows_carried": c.get("rows_carried"), "cands": res_c,
                    "t": round(time.time() - t_start, 2)}) + "\n")
                if step % 10 == 0:
                    alive = sorted(nb for nb, cd in cands.items() if cd["failed_at"] is None)
                    log(f"{args.dataset} h{args.host_index} step {step}: tokens {c['tokens_used']:,} "
                        f"({c['tokens_used'] / geo.tokens:.3f} of {geo.n_bins} bins), smallest alive candidate "
                        f"{alive[0] if alive else None}")
        summary = {"summary": True, "dataset": args.dataset, "host_index": args.host_index, "override": args.override,
                   "geometry": geo.geometry_id, "n_bins": geo.n_bins, "bin_len": geo.bin_len, "steps": args.steps,
                   "candidates": {nb: cd["failed_at"] for nb, cd in sorted(cands.items())},
                   "min_feasible": min((nb for nb, cd in cands.items() if cd["failed_at"] is None), default=None),
                   "seconds": round(time.time() - t_start, 1), "stream_counters": dict(ds.stream.counters)}
        with open(tmp, "a") as fh:
            fh.write(json.dumps(summary) + "\n")
        os.replace(tmp, args.out)
        log(f"{args.dataset} h{args.host_index}: done in {summary['seconds']}s, min feasible n_bins "
            f"{summary['min_feasible']} (production {geo.n_bins})")
    finally:
        loader.close()
    return 0


def run_all(args) -> int:
    from openembed.registry import load_registry                                       # noqa: E402
    specs, _ = load_registry(args.registry)
    names = [s.name for s in specs if s.enabled and (not args.datasets or s.name in args.datasets.split(","))]
    hosts = [int(h) for h in args.host_indices.split(",")]
    jobs = [(n, h) for n in names for h in hosts if not os.path.exists(out_path(args.out_dir, n, h))]
    os.makedirs(args.out_dir, exist_ok=True)
    log(f"{len(jobs)} jobs to run ({len(names) * len(hosts) - len(jobs)} already done), {args.jobs} at a time")
    running: list[tuple[subprocess.Popen, str, int]] = []
    failed = []
    while jobs or running:
        while jobs and len(running) < args.jobs:
            n, h = jobs.pop(0)
            logf = open(out_path(args.out_dir, n, h)[:-6] + ".log", "w")
            cmd = [sys.executable, os.path.abspath(__file__), "--dataset", n, "--host_index", str(h),
                   "--steps", str(args.steps), "--out", out_path(args.out_dir, n, h), "--seed", str(args.seed),
                   "--byte_source", args.byte_source, "--registry", args.registry, "--tokenizer", args.tokenizer,
                   "--geometries", args.geometries, "--override", args.override,
                   "--visual_budget", str(args.visual_budget), "--doc_budget", str(args.doc_budget)]
            running.append((subprocess.Popen(["nice", "-n", "10"] + cmd, stdout=logf, stderr=subprocess.STDOUT), n, h))
        time.sleep(2)
        still = []
        for pr, n, h in running:
            rc = pr.poll()
            if rc is None:
                still.append((pr, n, h))
            elif rc != 0:
                failed.append((n, h, rc))
                log(f"FAILED {n} h{h} rc={rc}")
        running = still
    log(f"all done; {len(failed)} failed: {failed}")
    return 1 if failed else 0


def summarize(out_dir: str) -> int:
    per = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(out_dir, "*.jsonl"))):
        rows = [json.loads(line) for line in open(f)]
        if not rows or not rows[-1].get("summary"):
            continue
        s = rows[-1]
        steps = [r for r in rows if not r.get("summary")]
        tok = [r["tokens_used"] for r in steps]
        per[s["dataset"]][s["host_index"]] = dict(summary=s, tokens=tok, trunc=sum(r["label_pool_truncated"] for r in steps))
    print(f"{'dataset':34s} {'geometry':10s} {'prod':>5s} {'min feasible per host':>24s} {'tok mean':>10s} "
          f"{'tok max':>10s} {'cv':>6s}")
    for name, hs in sorted(per.items(), key=lambda kv: next(iter(kv[1].values()))["summary"]["geometry"]):
        s0 = next(iter(hs.values()))["summary"]
        tok = [t for h in hs.values() for t in h["tokens"]]
        mu = sum(tok) / len(tok)
        sd = (sum((t - mu) ** 2 for t in tok) / len(tok)) ** 0.5
        mf = ",".join(str(h["summary"]["min_feasible"]) for _, h in sorted(hs.items()))
        print(f"{name:34s} {s0['geometry']:10s} {s0['n_bins']:5d} {mf:>24s} {mu:10,.0f} {max(tok):10,d} {sd / mu:6.3f}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a = ap.add_argument
    a("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    a("--geometries", default=os.path.join(REPO, "configs", "openembed", "geometries_stage1.py"))
    a("--tokenizer", default=os.path.join(REPO, "local_qwen35_config", "tokenizer.json"))
    a("--visual_budget", type=int, default=1024)
    a("--doc_budget", type=int, default=1280)
    a("--seed", type=int, default=0)
    a("--n_hosts", type=int, default=8)
    a("--byte_source", default="auto", choices=("auto", "cli", "client"))
    a("--steps", type=int, default=40)
    a("--dataset", default="")
    a("--host_index", type=int, default=0)
    a("--out", default="")
    a("--all", action="store_true")
    a("--datasets", default="", help="with --all: comma list (default: every enabled dataset)")
    a("--host_indices", default="0,5")
    a("--jobs", type=int, default=32)
    a("--out_dir", default="")
    a("--summarize", default="", help="directory of finished outputs -> table")
    a("--override", default="", help="JSON of Geometry fields replacing the dataset's geometry, e.g. "
                                     "'{\"cols\": 2048, \"max_docs\": 2560}' (the loader runs on it)")
    args = ap.parse_args(argv)
    if args.summarize:
        return summarize(args.summarize)
    if args.all:
        if not args.out_dir:
            raise SystemExit("--all needs --out_dir")
        return run_all(args)
    if not (args.dataset and args.out):
        raise SystemExit("need --dataset and --out (or --all / --summarize)")
    return run_one(args)


if __name__ == "__main__":
    sys.exit(main())
