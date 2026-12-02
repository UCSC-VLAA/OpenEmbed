"""Where does DEVICE time actually go, at the coarse level and at the leaf level?

``jax.profiler.trace`` writes ``*.trace.json.gz`` beside the xplane (a Chrome trace, so no tensorboard
plugin -- not installed on the pods). Only TPU device lines are read; host lines would count the same work
twice.

THE TRAP THIS TOOL EXISTS TO AVOID. The ``XLA Ops`` line is a HIERARCHY: an outer ``while`` or
``conditional`` event SPANS its body, so naively summing durations double counts. Measured 2026-09-22 on an
it2t_s trace: durations summed to 10,156 ms over a 5,062 ms timeline -- ratio 2.006, with 98.8% of events
contained in an earlier one. Every "op X is N% of device time" taken from such a sum is wrong by ~2x and
mis-attributes besides. So this assigns a DEPTH by stacking the intervals and reports:

  * TOP LEVEL -- the outermost events, which tile the timeline. Use these for "the LLM scan vs the vision
    tower vs the collectives".
  * LEAVES -- events containing no other event. Use these for which primitive dominates.

Both are checked against the timeline span and the tool says so when they do not tile it.

    python src/openembed/tools/trace_breakdown.py <trace_dir_or_file> [--device TPU:0] [--top 20] [--names]
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re
import sys


def load(path: str):
    if os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "**", "*.trace.json.gz"), recursive=True))
        if not hits:
            sys.exit(f"no *.trace.json.gz under {path}")
        path = hits[-1]
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return path, json.load(f)


def device_line(doc, device: str):
    ev = doc["traceEvents"]
    pn = {e["pid"]: e["args"].get("name", "") for e in ev
          if e.get("ph") == "M" and e.get("name") == "process_name"}
    tn = {(e["pid"], e["tid"]): e["args"].get("name", "") for e in ev
          if e.get("ph") == "M" and e.get("name") == "thread_name"}
    keys = [(p, t) for (p, t), n in tn.items()
            if n == "XLA Ops" and device in (pn.get(p) or "")]
    if not keys:
        avail = sorted({n for n in pn.values() if "TPU" in (n or "")})
        sys.exit(f"no 'XLA Ops' line for {device}; devices present: {avail}")
    xs = [e for e in ev if e.get("ph") == "X" and e.get("dur") and (e["pid"], e["tid"]) in keys]
    return xs, sorted({n for n in pn.values() if "TPU" in (n or "")})


def with_depth(xs):
    """Stack the intervals: depth 0 = outermost. Returns [(name, dur, depth, is_leaf)]."""
    xs = sorted(xs, key=lambda e: (e["ts"], -e["dur"]))
    out, stack = [], []                      # stack of (end, index into out)
    for e in xs:
        s, d = e["ts"], e["dur"]
        while stack and stack[-1][0] <= s:
            stack.pop()
        depth = len(stack)
        out.append([e["name"], float(d), depth, True])
        if stack:
            out[stack[-1][1]][3] = False     # the parent is not a leaf
        stack.append((s + d, len(out) - 1))
    return out


def shape_hints(doc, names):
    """`long_name` carries the operand shapes, which is how a bare `while.305` gets identified."""
    hint = {}
    for e in doc["traceEvents"]:
        if e.get("ph") == "X" and e.get("name") in names and e["name"] not in hint:
            ln = (e.get("args") or {}).get("long_name") or ""
            hint[e["name"]] = re.sub(r"\s+", " ", ln)[:150]
    return hint


def table(title, rows, span_ms, top, hints=None):
    agg = collections.Counter()
    for n, d, _, _ in rows:
        agg[n] += d
    tot = sum(agg.values())
    print(f"\n=== {title} ===")
    print(f"{len(rows)} events, durations sum to {tot/1000:.1f} ms, timeline span {span_ms:.1f} ms, "
          f"coverage {100*tot/1000/span_ms:.1f}%")
    if tot / 1000 > span_ms * 1.05:
        print("⚠ the sum exceeds the timeline span -- events still nest, do not quote the shares below")
    print(f"{'ms':>10s} {'%span':>7s} {'n':>6s}  op")
    for n, d in agg.most_common(top):
        line = f"{d/1000:10.1f} {100*d/1000/span_ms:6.1f}% {sum(1 for r in rows if r[0]==n):6d}  {n}"
        if hints and n in hints:
            line += f"\n{'':28s}{hints[n][:120]}"
        print(line)
    return agg, tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--device", default="TPU:0")
    ap.add_argument("--top", type=int, default=16)
    ap.add_argument("--names", action="store_true", help="print each op's operand shapes (long_name)")
    a = ap.parse_args()

    path, doc = load(a.path)
    xs, devs = device_line(doc, a.device)
    print(f"trace: {path}")
    print(f"devices: {devs}  reading the 'XLA Ops' line of {a.device} ({len(xs)} events)")
    lo = min(e["ts"] for e in xs)
    hi = max(e["ts"] + e["dur"] for e in xs)
    span = (hi - lo) / 1000.0
    rows = with_depth(xs)
    raw = sum(r[1] for r in rows) / 1000.0
    print(f"timeline span {span:.1f} ms; all event durations sum to {raw:.1f} ms (ratio {raw/span:.2f} "
          f"-- >1 means nesting, hence the two levels below)")
    hints = shape_hints(doc, {r[0] for r in rows}) if a.names else None
    table("top level (outer events, tiling the timeline -- use this for the large shares)",
          [r for r in rows if r[2] == 0], span, a.top, hints)
    table("leaves (no child events -- use this to find the most expensive primitive)",
          [r for r in rows if r[3]], span, a.top, hints)


if __name__ == "__main__":
    main()
