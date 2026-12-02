"""Pairs per step of each dataset, and the length of a run that is given in pairs (2026-09-29).

A step trains ONE dataset on ``rows x n_hosts`` pairs (512 x 16 = 8192 on two joined v5p-64 slices). With every step
at that size a small dataset gets very few updates: mmeb/ScienceQA has 3,620 rows, 0.44 steps per pass, so its six
passes of a 100M-pair run are 2.7 updates, each holding every row more than twice. Measured 2026-09-28: the same pairs
in steps of 2048 instead of 4096 scored +0.85 (wemm_b2048), and the gain sat in the small and medium datasets.

``row_caps`` gives such a dataset a smaller step: rows / 2^k per host with the smallest k that leaves at least
``min_steps_per_pass`` steps in one pass, never below ``min_pairs_per_step`` pairs over all hosts.

What a cap is. The static shapes do not change: a capped dataset fills ``cap`` of the ``rows`` query rows of its
geometry and the rest stay invalid, exactly like any short step, so NO program is compiled for it. The price is
device time: a capped step costs what a full step costs. For the 100M-pair round of the at-scale recipe that is
+13.6% steps and about +15% time (31 of 95 datasets capped, 4.9% of the pairs).

Shares. The registry's shares (raw or epoch-capped) are shares of the run's PAIRS; the schedule hands out STEPS. A
capped dataset needs rows / cap times the steps for the same pairs, so its share of steps is share x rows / cap. With
caps of the form rows / 2^k the factor is a power of two and the product is exact in floating point, so every host
computes the same schedule.

Length. ``steps_for_pairs`` turns a budget of pairs into steps: pairs x sum_i(p_i / pairs_per_step_i) with p the
normalised shares. The learning-rate schedule, the checkpoints and the evaluation points are all in steps.

Standard library only (no JAX, no numpy): the trainer, the launcher's helper and the recipe scripts share it.

    python -m openembed.run_plan --pairs 100000000 --hosts 16 --min_steps_per_pass 8 --epoch_cap 1
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from fractions import Fraction
from typing import Iterable, Mapping

__all__ = ["row_cap", "row_caps", "step_shares", "pairs_per_step", "steps_for_pairs", "pairs_for_steps", "describe"]

MIN_PAIRS_PER_STEP = 512


def row_cap(dataset_rows: int, geometry_rows: int, n_hosts: int, *, min_steps_per_pass: int,
            min_pairs_per_step: int = MIN_PAIRS_PER_STEP) -> int:
    """Rows per host of one step of a dataset with ``dataset_rows`` rows: ``geometry_rows`` halved until one pass has
    at least ``min_steps_per_pass`` steps, while the step keeps at least ``min_pairs_per_step`` pairs over all hosts.
    ``min_steps_per_pass`` <= 0 or an unknown row count (<= 0) = no cap."""
    cap = int(geometry_rows)
    if min_steps_per_pass <= 0 or not dataset_rows or dataset_rows <= 0:
        return cap
    while (dataset_rows < min_steps_per_pass * cap * n_hosts and cap % 2 == 0
           and (cap // 2) * n_hosts >= min_pairs_per_step):
        cap //= 2
    return cap


def row_caps(rows: Mapping[str, int], geometry_rows: Mapping[str, int], n_hosts: int, *, min_steps_per_pass: int,
             min_pairs_per_step: int = MIN_PAIRS_PER_STEP) -> dict[str, int]:
    """dataset -> rows per host per step, for the datasets that are CAPPED (everything else runs full steps).
    ``rows``: dataset -> rows of the dataset; ``geometry_rows``: dataset -> query rows of its geometry."""
    out = {}
    for name in sorted(geometry_rows):
        cap = row_cap(int(rows.get(name) or 0), geometry_rows[name], n_hosts, min_steps_per_pass=min_steps_per_pass,
                      min_pairs_per_step=min_pairs_per_step)
        if cap != geometry_rows[name]:
            out[name] = cap
    return out


def step_shares(shares: Mapping[str, float], geometry_rows: Mapping[str, int],
                caps: Mapping[str, int]) -> dict[str, float]:
    """Shares of STEPS that give every dataset its share of PAIRS: share x rows / cap (same scale as ``shares``).
    Without caps the result equals ``shares`` value for value."""
    out = {}
    for name, v in shares.items():
        cap = caps.get(name)
        out[name] = float(v) if cap is None else float(v) * (geometry_rows[name] / cap)
    return out


def pairs_per_step(names: Iterable[str], geometry_rows: Mapping[str, int], caps: Mapping[str, int],
                   n_hosts: int) -> dict[str, int]:
    return {n: int(caps.get(n, geometry_rows[n])) * int(n_hosts) for n in names}


def _steps_per_pair(shares: Mapping[str, float], per_step: Mapping[str, int]) -> Fraction:
    """sum_i p_i / pairs_per_step_i with p = shares / sum(shares), exact."""
    fr = {n: Fraction(float(v)) for n, v in shares.items() if v > 0}
    total = sum(fr.values())
    if not total:
        raise ValueError("all shares are zero")
    return sum(v / per_step[n] for n, v in fr.items()) / total


def steps_for_pairs(pairs: float, shares: Mapping[str, float], per_step: Mapping[str, int]) -> int:
    """Steps of a run that sees ``pairs`` pairs with ``shares`` of the PAIRS (rounded up)."""
    if not pairs or pairs <= 0:
        raise ValueError(f"pairs must be > 0, got {pairs!r}")
    return int(math.ceil(Fraction(float(pairs)) * _steps_per_pair(shares, per_step)))


def pairs_for_steps(steps: int, shares: Mapping[str, float], per_step: Mapping[str, int]) -> float:
    """Pairs a run of ``steps`` steps sees (the inverse of ``steps_for_pairs``, not rounded)."""
    return float(Fraction(int(steps)) / _steps_per_pair(shares, per_step))


def describe(shares: Mapping[str, float], rows: Mapping[str, int], geometry_rows: Mapping[str, int],
             caps: Mapping[str, int], n_hosts: int, *, pairs: float = 0.0) -> dict:
    """The plan as one JSON-able record (what the trainer logs and the launcher's helper prints)."""
    names = sorted(n for n, v in shares.items() if v > 0)
    per = pairs_per_step(names, geometry_rows, caps, n_hosts)
    total = sum(float(shares[n]) for n in names)
    spp = _steps_per_pair(shares, per)
    out = {"n_hosts": int(n_hosts), "datasets": len(names), "capped": len([n for n in names if n in caps]),
           "mean_pairs_per_step": float(1 / spp),
           "pairs_per_step_histogram": {str(k): sum(1 for n in names if per[n] == k) for k in sorted(set(per.values()))},
           "share_of_pairs_capped": sum(float(shares[n]) for n in names if n in caps) / total,
           "share_of_steps_capped": float(sum(Fraction(float(shares[n])) / per[n] for n in names if n in caps)
                                          / (spp * Fraction(total).limit_denominator(10 ** 12)))
           if caps else 0.0}
    if pairs and pairs > 0:
        steps = steps_for_pairs(pairs, shares, per)
        out.update(pairs=float(pairs), steps=steps, steps_at_full_size=float(sum(
            Fraction(float(pairs)) * Fraction(float(shares[n])) / Fraction(total).limit_denominator(10 ** 12)
            / (geometry_rows[n] * n_hosts) for n in names)))
        out["by_dataset"] = {n: {"rows": int(rows.get(n) or 0), "pairs_per_step": per[n],
                                 "pairs": pairs * float(shares[n]) / total,
                                 "steps": pairs * float(shares[n]) / total / per[n],
                                 "passes": (pairs * float(shares[n]) / total / rows[n]) if rows.get(n) else None}
                             for n in names if n in caps}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default="")
    ap.add_argument("--geometry_table", default="")
    ap.add_argument("--pairs", type=float, required=True, help="the run's length in seen pairs")
    ap.add_argument("--hosts", type=int, required=True, help="hosts of the job (8 per v5p-64 slice)")
    ap.add_argument("--rows", type=int, default=0, help="per-host rows of a scaled table (0 = the production table)")
    ap.add_argument("--min_steps_per_pass", type=int, default=8)
    ap.add_argument("--min_pairs_per_step", type=int, default=MIN_PAIRS_PER_STEP)
    ap.add_argument("--epoch_cap", type=int, default=1, help="1 = registry.capped_shares at --pairs, 0 = raw shares")
    ap.add_argument("--share_multipliers", default="")
    ap.add_argument("--registry_disable", default="", help="dataset-name prefixes or =<name> to disable (as the trainer's flag)")
    ap.add_argument("--json", action="store_true", help="print the whole plan as JSON (default: a table)")
    ap.add_argument("--steps_only", action="store_true", help="print the number of steps and nothing else")
    args = ap.parse_args(argv)
    from openembed.run_plan_inputs import plan_inputs
    shares, rows, grows = plan_inputs(args.registry, args.geometry_table, rows_override=args.rows,
                                      epoch_cap_budget_pairs=args.pairs if args.epoch_cap else 0.0,
                                      share_multipliers=args.share_multipliers, registry_disable=args.registry_disable)
    caps = row_caps(rows, grows, args.hosts, min_steps_per_pass=args.min_steps_per_pass,
                    min_pairs_per_step=args.min_pairs_per_step)
    d = describe(shares, rows, grows, caps, args.hosts, pairs=args.pairs)
    if args.steps_only:
        print(d["steps"])
    elif args.json:
        json.dump(d, sys.stdout, indent=1, sort_keys=True)
        print()
    else:
        print(f"{d['datasets']} datasets, {d['capped']} capped; {d['pairs']:,.0f} pairs = {d['steps']:,} steps "
              f"({d['steps_at_full_size']:,.0f} at the full size, +{100 * (d['steps'] / d['steps_at_full_size'] - 1):.1f}%); "
              f"mean pairs per step {d['mean_pairs_per_step']:,.0f}; capped datasets hold "
              f"{100 * d['share_of_pairs_capped']:.1f}% of the pairs and {100 * d['share_of_steps_capped']:.1f}% of the steps")
        print("pairs per step -> datasets:", d["pairs_per_step_histogram"])
        print("| dataset | rows | pairs per step | steps | passes |")
        print("|---|---|---|---|---|")
        for n, e in sorted(d["by_dataset"].items(), key=lambda kv: (kv[1]["pairs_per_step"], kv[1]["rows"])):
            print(f"| {n} | {e['rows']:,} | {e['pairs_per_step']} | {e['steps']:.0f} | {e['passes']:.1f} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
