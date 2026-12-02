"""Split a multi-host run's step time into DEVICE and HOST critical path, from every host's metrics.jsonl.

One step is ONE SPMD program over all 8 hosts: each host dispatches when its own batch is ready, and the global
InfoNCE gather / gradient all-reduce wait for the LAST host. So on any single host

    step_s = device time + time spent waiting for the slowest host      (NOT device time)
    data_s = that host's own wait for its batch                          (NOT the step's host cost)

and reading one host (worker 0) turns "worker 0 stopped waiting" into "step_s went up" -- the 2026-09-21/22
sched_ab and pnab2 puzzles. Per step, across hosts:

    device    = min_h step_s             (the last host to dispatch waits for nobody)
    host_crit = max_h (data_s + put_s)   (the host that gated the step)
    wall      = host_crit + device       (checked: median residual 0.000 s, 8 hosts' walls within 0.007 s)

With --dispatch_ahead a step's batch and dispatch mostly happen while the step before it still runs: that part,
``ahead_s``, is not on the critical path and is taken out of data_s + put_s (records without it count 0).

Every worker writes its OWN ~/train/results/<RUN>/<arm>/metrics.jsonl on its own disk (and TPU worker 0 is not
jax process 0), so fetch all of them, e.g.

    for w in 0 1 2 3 4 5 6 7; do for a in pn_lut pn_arith; do
      gcloud compute tpus tpu-vm scp --zone=us-central1-a --worker=$w \\
        "a v5p-64 pod:~/train/results/$R/$a/metrics.jsonl" "d/w$w.$a.jsonl"; done; done
    python src/openembed/tools/host_split.py --arm lut='d/w*.pn_lut.jsonl' --arm arith='d/w*.pn_arith.jsonl'

With two or more arms, arm 0 is the reference and steps are paired by index. That pairing is fair only when the
arms ran the same schedule (same seed and --schedule_block): same dataset and geometry per step. The batch
CONTENT still differs between runs -- the loader ships rows in decode-completion order -- so pair on time only.
First-call-for-geometry (compile) steps are excluded from every steady-state figure.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import random
import statistics as st
import sys


def load_arm(pattern: str) -> list[list[dict]]:
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no files match {pattern!r}")
    hosts = [[json.loads(line) for line in open(f)] for f in files]
    n = min(len(h) for h in hosts)
    if any(len(h) != n for h in hosts):
        print(f"  ! {pattern}: hosts have different step counts {[len(h) for h in hosts]}; using the first {n}")
    for h in hosts[1:]:
        for i in range(n):
            if h[i]["step"] != hosts[0][i]["step"] or h[i]["dataset"] != hosts[0][i]["dataset"]:
                raise SystemExit(f"{pattern}: hosts disagree at row {i} ({h[i]['step']}/{h[i]['dataset']} vs "
                                 f"{hosts[0][i]['step']}/{hosts[0][i]['dataset']})")
    return [h[:n] for h in hosts]


def split(hosts: list[list[dict]]) -> list[dict]:
    out = []
    for i in range(len(hosts[0])):
        rs = [h[i] for h in hosts]
        host = [r["data_s"] + r["put_s"] - r.get("ahead_s", 0.0) for r in rs]
        walls = [h_ + r["step_s"] for h_, r in zip(host, rs)]
        crit = max(range(len(rs)), key=lambda k: host[k])
        out.append(dict(step=rs[0]["step"], dataset=rs[0]["dataset"], geometry=rs[0]["geometry"],
                        compile=bool(rs[0].get("first_call_for_geometry")), wall=st.median(walls),
                        wall_spread=max(walls) - min(walls), device=min(r["step_s"] for r in rs),
                        host_crit=host[crit], crit_host=crit, rows=rs[0].get("rows_valid", 0),
                        loader_max=max((r.get("host_build_s") or {}).get("loader", 0.0) for r in rs)))
    return out


def boot_ci(idx, num, den, iters=4000, seed=0):
    rng = random.Random(seed)
    xs = []
    for _ in range(iters):
        s = [rng.choice(idx) for _ in idx]
        d = sum(den(i) for i in s)
        xs.append(sum(num(i) for i in s) / d * 100 if d else float("nan"))
    xs.sort()
    return xs[int(0.025 * iters)], xs[int(0.975 * iters) - 1]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True, help="label=glob of that arm's per-host metrics files")
    a = ap.parse_args(argv)
    arms = []
    for spec in a.arm:
        label, _, pat = spec.partition("=")
        if not pat:
            raise SystemExit(f"--arm wants label=glob, got {spec!r}")
        hosts = load_arm(pat)
        arms.append((label, split(hosts), len(hosts)))

    for label, P, nh in arms:
        ss = [i for i, p in enumerate(P) if not p["compile"]]
        spread = [P[i]["wall_spread"] for i in ss]
        resid = [P[i]["wall"] - P[i]["host_crit"] - P[i]["device"] for i in ss]
        W = sum(P[i]["wall"] for i in ss)
        D = sum(P[i]["device"] for i in ss)
        H = sum(P[i]["host_crit"] for i in ss)
        R = sum(P[i]["rows"] for i in ss)
        print(f"[{label}] {nh} hosts, {len(P)} steps, {len(ss)} steady | check: median wall spread across hosts {st.median(spread):.3f}s, "
              f"median residual {st.median(resid):+.3f}s")
        print(f"    mean wall {W/len(ss):7.3f} s | device {D/len(ss):7.3f} ({D/W*100:4.1f}%) | "
              f"host critical path {H/len(ss):6.3f} ({H/W*100:4.1f}%) | global pairs/s {R/W:7.1f}")

    if len(arms) < 2:
        return 0
    ref_label, L, _ = arms[0]
    for label, A, _ in arms[1:]:
        n = min(len(L), len(A))
        if any(L[i]["dataset"] != A[i]["dataset"] for i in range(n)):
            print(f"\n[{label} vs {ref_label}] different step order -- not paired"); continue
        ss = [i for i in range(n) if not L[i]["compile"] and not A[i]["compile"]]
        Wl = sum(L[i]["wall"] for i in ss)
        d = {i: A[i]["wall"] - L[i]["wall"] for i in ss}
        print(f"\n[{label} vs {ref_label}] {len(ss)} paired steps (same step order)")
        for key, name in (("wall", "wall"), ("device", "device"), ("host_crit", "host crit")):
            tl = sum(L[i][key] for i in ss); ta = sum(A[i][key] for i in ss)
            lo, hi = boot_ci(ss, lambda i, k=key: A[i][k] - L[i][k], lambda i, k=key: L[i][k])
            print(f"    Δ{name:6s} {(ta-tl)/max(tl, 1e-9)*100:+6.2f}%  ({(ta-tl)/len(ss):+.3f} s/step)  "
                  f"bootstrap 95% CI [{lo:+.2f}, {hi:+.2f}]%")
        xs = sorted(d.values())
        k = max(1, round(0.025 * len(xs)))
        trim = xs[k:-k] if len(xs) > 2 * k else xs
        walsh = [(xs[i] + xs[j]) / 2 for i in range(len(xs)) for j in range(i, len(xs))]
        mean_l = Wl / len(ss)
        print(f"    robust: median paired difference {st.median(xs):+.3f} s/step | 2.5%-trimmed mean {st.mean(trim)/mean_l*100:+.2f}% | "
              f"Hodges–Lehmann {st.median(walsh)/mean_l*100:+.2f}%")
        top = sorted(ss, key=lambda i: -abs(d[i]))[:5]
        print("    largest paired differences: " + ", ".join(
            f"{i} {L[i]['dataset']} {d[i]:+.1f}s (loader_max {L[i]['loader_max']:.0f}→{A[i]['loader_max']:.0f})"
            for i in top))
        print(f"    by geometry: n | device {ref_label}→{label} | host critical path | wall | {ref_label} wall share")
        G = collections.defaultdict(list)
        for i in ss:
            G[L[i]["geometry"]].append(i)
        for g, idx in sorted(G.items(), key=lambda kv: -sum(L[i]["wall"] for i in kv[1])):
            m = lambda P, key: st.mean(P[i][key] for i in idx)                         # noqa: E731
            dl, da, hl, ha, wl, wa = (m(L, "device"), m(A, "device"), m(L, "host_crit"), m(A, "host_crit"),
                                      m(L, "wall"), m(A, "wall"))
            print(f"      {g:11s} {len(idx):3d} | {dl:7.2f} → {da:7.2f} ({(da-dl)/dl*100:+6.1f}%) | "
                  f"{hl:6.2f} → {ha:6.2f} | {wl:7.2f} → {wa:7.2f} ({(wa-wl)/wl*100:+6.1f}%) | "
                  f"{sum(L[i]['wall'] for i in idx)/Wl*100:5.1f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
