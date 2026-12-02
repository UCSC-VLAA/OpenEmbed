#!/usr/bin/env python3
"""Did every host of a multi-host run agree, step for step?

``schedule.StepSchedule`` promises that the dataset of a global step is a pure function of
``(shares, seed, registry_hash, block, step)``, so hosts need no communication to pick the same one. That is a
design claim; this checks it against what the processes actually did. It reads every host's ``metrics.jsonl``
under ``<gcs>/h*/<run>/`` and verifies, for each stage:

* **schedule**: all hosts report the same ``dataset`` and ``geometry`` for the same ``step`` (a disagreement means
  the hosts computed different batches and the global InfoNCE mixed two datasets);
* **fingerprint**: all hosts agree on ``fingerprint_digest`` (same code, registry, geometry table, thresholds);
* **step coverage**: all hosts ran the same set of steps (a host that silently died leaves a short list);
* **resume**: with ``--resume-pair a,b``, the steps run twice must carry the same dataset in both runs.

    python -m openembed.tools.check_agreement --gcs gs://.../v2data/_train_mh/<RUN_ID> [--resume-pair resume_a,resume_b]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def _ls(prefix: str) -> list[str]:
    r = subprocess.run(["gcloud", "storage", "ls", prefix], capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []


def _cat(uri: str) -> str:
    r = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def read_hosts(gcs: str) -> dict[str, dict[str, list[dict]]]:
    """{host: {stage: [metric lines]}} from ``<gcs>/h*/<stage>/metrics.jsonl``."""
    out: dict[str, dict[str, list[dict]]] = {}
    for hdir in _ls(gcs.rstrip("/") + "/"):
        host = hdir.rstrip("/").rsplit("/", 1)[-1]
        if not host.startswith("h"):
            continue
        stages: dict[str, list[dict]] = {}
        for sdir in _ls(hdir):
            stage = sdir.rstrip("/").rsplit("/", 1)[-1]
            text = _cat(sdir.rstrip("/") + "/metrics.jsonl")
            rows = [json.loads(l) for l in text.splitlines() if l.strip()]
            if rows:
                stages[stage] = rows
        if stages:
            out[host] = stages
    return out


def check(hosts: dict[str, dict[str, list[dict]]], resume_pair: tuple[str, str] | None) -> int:
    problems = 0
    if len(hosts) < 2:
        print(f"only {len(hosts)} host directory found -- this check needs the per-host prefixes "
              f"(<gcs>/h0 .. h7); nothing to compare")
        return 1
    stages = sorted({s for h in hosts.values() for s in h})
    print(f"{len(hosts)} hosts: {sorted(hosts)}\nstages: {stages}\n")
    for stage in stages:
        present = {h: v[stage] for h, v in hosts.items() if stage in v}
        if len(present) != len(hosts):
            print(f"[{stage}] MISSING on {sorted(set(hosts) - set(present))}")
            problems += 1
        by_step: dict[int, dict[str, tuple] ] = collections.defaultdict(dict)
        fps: dict[str, set] = collections.defaultdict(set)
        for host, rows in present.items():
            for r in rows:
                by_step[int(r["step"])][host] = (r.get("dataset"), r.get("geometry"))
                if r.get("fingerprint_digest"):
                    fps[host].add(r["fingerprint_digest"])
        bad = [(s, v) for s, v in sorted(by_step.items()) if len(set(v.values())) > 1]
        short = [h for h, rows in present.items() if len(rows) != max(len(x) for x in present.values())]
        fpset = {next(iter(v)) for v in fps.values() if v}
        print(f"[{stage}] steps={len(by_step)} hosts={len(present)} "
              f"schedule_disagreements={len(bad)} short_hosts={short or 'none'} "
              f"fingerprints={len(fpset) if fpset else 'not recorded'}")
        for s, v in bad[:5]:
            print(f"    step {s}: " + ", ".join(f"{h}={d}" for h, d in sorted(v.items())))
        problems += len(bad) + (1 if len(fpset) > 1 else 0) + (1 if short else 0)
    if resume_pair:
        a, b = resume_pair
        for host in sorted(hosts):
            ra = {int(r["step"]): r.get("dataset") for r in hosts[host].get(a, [])}
            rb = {int(r["step"]): r.get("dataset") for r in hosts[host].get(b, [])}
            both = sorted(set(ra) & set(rb))
            diff = [s for s in both if ra[s] != rb[s]]
            print(f"[resume {host}] {a}: steps {min(ra, default=0)}-{max(ra, default=0)}, "
                  f"{b}: {min(rb, default=0)}-{max(rb, default=0)}, overlap={len(both)}, dataset_diff={len(diff)}")
            problems += len(diff)
    print("\n" + ("AGREEMENT OK" if problems == 0 else f"{problems} PROBLEM(S)"))
    return 0 if problems == 0 else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gcs", required=True, help="gs://.../_train_mh/<RUN_ID>")
    ap.add_argument("--resume-pair", default="", help="e.g. resume_a,resume_b")
    args = ap.parse_args(argv)
    pair = tuple(args.resume_pair.split(",")) if args.resume_pair else None
    return check(read_hosts(args.gcs), pair)  # type: ignore[arg-type]


if __name__ == "__main__":
    raise SystemExit(main())
