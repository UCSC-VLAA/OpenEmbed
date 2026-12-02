#!/usr/bin/env python3
"""Publish gated side-cars from east5 ``mining/`` to the canonical central1 ``$B/v2data/mined/<dataset_id>/``
(server-side copies with the operator's credentials; nothing is downloaded).

    python -m openembed.mining.publish --datasets mmeb/OK-VQA ... [--require-gate] [--dry-run]

Per dataset: reads ``$M/sidecars/<ds>/stats.json`` (+ ``$M/audit/<ds>/judge.json`` when present), decides
pass/fail (coverage >= 0.99, judge gate PASS unless ``--no-require-gate``), copies ``sidecar.jsonl`` and
``stats.json`` server-side and writes ``_COMPLETE.json`` (``openembed.mining.sidecar.complete_record``) with the
side-car sha256 the host computed on the uploaded bytes (the loader re-verifies it at load time).
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed.mining import MINING_VERSION, TEACHER_ID  # noqa: E402
from openembed.mining import gcsio as G  # noqa: E402
from openembed.mining import sidecar as SC  # noqa: E402
from openembed.registry import load_registry_module, registry_hash  # noqa: E402

M_DEFAULT = f"{OPENEMBED_ROOT}/mining"
MIN_COVERAGE = 0.99


def decide(stats: dict, judge: dict | None, *, require_gate: bool) -> tuple[bool, list[str]]:
    reasons = []
    cov = stats["rows"]["coverage"]
    if cov < MIN_COVERAGE:
        reasons.append(f"coverage {cov:.4f} < {MIN_COVERAGE}")
    if judge is None:
        if require_gate:
            reasons.append("no G4 judge result")
    else:
        s = judge["summary"]
        if not s["controls"]["judge_usable"]:
            reasons.append("judge failed its known-answer controls")
        if s["false_negative_rate"] > 0.08:
            reasons.append(f"false negatives {100 * s['false_negative_rate']:.1f}% > 8%")
        if s["effective_hard_rate"] < 0.45:
            reasons.append(f"effective-hard {100 * s['effective_hard_rate']:.1f}% < 45%")
    return not reasons, reasons


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--mining-root", default=M_DEFAULT)
    ap.add_argument("--mined-root", default=SC.MINED_ROOT_DEFAULT)
    ap.add_argument("--no-require-gate", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    args = ap.parse_args(argv)
    module = load_registry_module(args.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    out = {}
    for ds in args.datasets:
        m = f"{args.mining_root}/sidecars/{ds}"
        if not G.exists(f"{m}/_DONE.json"):
            out[ds] = {"published": False, "reasons": ["side-car not finished"]}
            print(f"[publish] {ds}: side-car not finished", flush=True)
            continue
        stats = G.read_json(f"{m}/stats.json")
        juri = f"{args.mining_root}/audit/{ds}/judge.json"
        judge = G.read_json(juri) if G.exists(juri) else None
        ok, reasons = decide(stats, judge, require_gate=not args.no_require_gate)
        gate = {"PASS": ok, "reasons": reasons, "coverage": stats["rows"]["coverage"],
                "judge": (judge or {}).get("summary", {}) and {k: (judge["summary"][k]) for k in
                                                              ("n_real", "false_negative_rate", "effective_hard_rate", "weak_rate", "controls", "model")},
                "judge_uri": juri if judge else None}
        rec = SC.complete_record(ds, b"", rows=stats["sidecar"]["rows"], dataset_rows=stats["rows"]["dataset_card"],
                                 teacher_id=TEACHER_ID, pool_sha256=stats["pool"]["sha256"], pool_size=stats["pool"]["size"],
                                 registry_hash=rhash, gate=gate,
                                 pointers={"mining_root": args.mining_root, "embeddings": f"{args.mining_root}/embeddings/{ds}/",
                                           "topk": f"{args.mining_root}/topk/{ds}/topk.npz", "pool": f"{args.mining_root}/pools/{ds}/pool.json",
                                           "stats": f"{m}/stats.json", "uncovered": f"{m}/uncovered.json", "audit": f"{args.mining_root}/audit/{ds}/"},
                                 extra={"mining_version": MINING_VERSION, "filter": stats["filter"]["policy"]})
        rec["sidecar"]["sha256"] = stats["sidecar"]["sha256"]          # computed on the host on the uploaded bytes
        rec["sidecar"]["bytes"] = stats["sidecar"]["bytes"]
        out[ds] = {"published": ok and not args.dry_run, "reasons": reasons, "coverage": stats["rows"]["coverage"]}
        print(f"[publish] {ds}: {'PASS' if ok else 'FAIL'} {reasons} coverage {stats['rows']['coverage']:.4f}", flush=True)
        if not ok or args.dry_run:
            continue
        dst = SC.dataset_dir(ds, args.mined_root)
        G.guard_write(dst + "/")
        G.cp(f"{m}/sidecar.jsonl", f"{dst}/sidecar.jsonl")
        G.cp(f"{m}/stats.json", f"{dst}/stats.json")
        G.put_json(f"{dst}/_COMPLETE.json", rec)
        print(f"[publish] {ds}: -> {dst}", flush=True)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
