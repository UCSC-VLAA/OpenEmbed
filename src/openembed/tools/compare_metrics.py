"""Compare two runs' ``metrics.jsonl`` against the guarantees the loader actually makes.

Two runs of the same config are NOT bit-identical: ``loader.py`` states that batch composition is not
reproducible across runs, because rows enter the ready queue in worker-completion order. So a loss that
differs between two runs proves nothing. What IS guaranteed, and what this checks:

MUST match  -- ``(step, dataset, geometry)`` is a pure function of the schedule. If this differs, hosts in
               one job would build different programs for the same step and the pod's group leader halts.
SHOULD be close -- the loss/accuracy trajectory. Reported as deltas, never as a pass/fail, because the
               expected difference is not zero.
FREE        -- timings, memory, counters, and anything else.

Use it to check that a plumbing change (``--prep_prefetch``) left the schedule alone, and to see the
speed difference in the same table.

    PYTHONPATH=src python3 -m openembed.tools.compare_metrics A/metrics.jsonl B/metrics.jsonl
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys

MUST = ("dataset", "geometry")
TRAJECTORY = ("loss", "acc_at_1", "grad_norm", "logit_scale")
SHAPE = ("rows_valid", "cols_valid", "tokens", "tokens_used", "docs_valid")


def load(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def wall(r: dict) -> float:
    # --dispatch_ahead: ahead_s of data_s + put_s ran while the step before was still on the chips
    return r.get("step_s", 0.0) + r.get("data_s", 0.0) + r.get("put_s", 0.0) - r.get("ahead_s", 0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--max_report", type=int, default=8)
    args = ap.parse_args(argv)

    A, B = load(args.a), load(args.b)
    by_a = {r["step"]: r for r in A}
    by_b = {r["step"]: r for r in B}
    common = sorted(set(by_a) & set(by_b))
    print(f"A {args.a}: {len(A)} steps, prep_prefetch={A[0].get('prep_prefetch') if A else '?'}")
    print(f"B {args.b}: {len(B)} steps, prep_prefetch={B[0].get('prep_prefetch') if B else '?'}")
    print(f"common steps: {len(common)}")
    if not common:
        print("FAIL: no overlapping steps")
        return 1

    bad = [(s, k, by_a[s].get(k), by_b[s].get(k)) for s in common for k in MUST
           if by_a[s].get(k) != by_b[s].get(k)]
    if bad:
        print(f"FAIL schedule: {len(bad)} mismatches in {MUST}")
        for s, k, va, vb in bad[:args.max_report]:
            print(f"  step {s:>4} {k}: {va!r} != {vb!r}")
        return 1
    print(f"PASS schedule: (step -> dataset, geometry) identical over all {len(common)} steps")

    print(f"\n{'field':14s} {'A mean':>12s} {'B mean':>12s} {'max |A-B|':>12s}  (expected non-zero: "
          f"composition is not reproducible)")
    for k in TRAJECTORY + SHAPE:
        va = [by_a[s].get(k) for s in common if isinstance(by_a[s].get(k), (int, float))]
        vb = [by_b[s].get(k) for s in common if isinstance(by_b[s].get(k), (int, float))]
        if len(va) != len(common) or len(vb) != len(common):
            continue
        d = max(abs(x - y) for x, y in zip(va, vb))
        print(f"{k:14s} {st.mean(va):12.4f} {st.mean(vb):12.4f} {d:12.4f}")

    print(f"\n{'':14s} {'A':>12s} {'B':>12s} {'B/A':>8s}")
    steady_a = [r for r in A if not r.get("first_call_for_geometry")]
    steady_b = [r for r in B if not r.get("first_call_for_geometry")]
    for label, f in (("wall s/step", wall), ("tpu step_s", lambda r: r.get("step_s", 0.0)),
                     ("host data_s", lambda r: r.get("data_s", 0.0))):
        ma = st.mean([f(r) for r in steady_a]) if steady_a else 0.0
        mb = st.mean([f(r) for r in steady_b]) if steady_b else 0.0
        print(f"{label:14s} {ma:12.2f} {mb:12.2f} {mb / ma if ma else 0:8.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
