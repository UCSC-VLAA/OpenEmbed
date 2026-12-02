#!/usr/bin/env python3
"""Mirror a multi-host training run into Weights & Biases, from OUTSIDE the pod.

``trainer.py`` writes ``metrics.jsonl`` per host and rsyncs it to
``<gcs>/h<N>/<stage>/`` every ``--sync_every`` steps. This tails those objects and logs the steps to wandb. It
runs wherever the credentials are -- normally the laptop -- **so the wandb key never lands on the TPU hosts**,
which are shared with other users. The cost is the sync period of lag (25 steps by default).

    WANDB_API_KEY=... python -m openembed.tools.wandb_sidecar \\
        --gcs gs://.../v2data/_train_mh/<RUN_ID> --stage train --project openembed [--poll 60]

Scalars come from host 0 (the loss is global, so every host reports the same value); ``hosts_reporting`` counts
how many hosts have synced that step, which is how a host that died shows up. Re-running the sidecar resumes the
same wandb run and skips steps it already logged, so it is safe to restart or to point at a finished run.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

SCALARS = ("loss", "L_64", "acc_at_1", "logit_scale", "grad_norm", "update_norm", "step_s", "data_s",
           "tokens_used", "rows_valid_host", "cols_valid_host", "images", "hbm_peak_gib", "duty_peak",
           "fill_tokens", "fill_rows", "pairs_seen", "tokens_per_s", "pairs_per_s", "rows_dropped",
           "io_shards_skipped")


def _cat(uri: str) -> str:
    r = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def _ls(prefix: str) -> list[str]:
    r = subprocess.run(["gcloud", "storage", "ls", prefix], capture_output=True, text=True)
    return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []


def read_steps(gcs: str, stage: str) -> tuple[dict[int, dict], dict[int, int]]:
    """({step: host-0 metrics}, {step: how many hosts reported it})."""
    by_step: dict[int, dict] = {}
    seen: dict[int, int] = {}
    for hdir in _ls(gcs.rstrip("/") + "/"):
        host = hdir.rstrip("/").rsplit("/", 1)[-1]
        if not host.startswith("h"):
            continue
        for line in _cat(f"{hdir.rstrip('/')}/{stage}/metrics.jsonl").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            st = int(d["step"])
            seen[st] = seen.get(st, 0) + 1
            if host == "h0" or st not in by_step:
                by_step[st] = d
    return by_step, seen


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--gcs", required=True, help="gs://.../_train_mh/<RUN_ID>")
    ap.add_argument("--stage", default="train")
    ap.add_argument("--project", default="openembed")
    ap.add_argument("--entity", default="")
    ap.add_argument("--poll", type=float, default=60.0, help="seconds between GCS reads")
    ap.add_argument("--once", action="store_true", help="log what is there and exit (no polling)")
    args = ap.parse_args(argv)

    run_id = args.gcs.rstrip("/").rsplit("/", 1)[-1]
    import wandb
    run = wandb.init(project=args.project, entity=args.entity or None, id=f"{run_id}_{args.stage}",
                     name=f"{run_id}/{args.stage}", resume="allow",
                     config={"run_id": run_id, "stage": args.stage, "source": args.gcs,
                             "note": "mirrored from GCS by openembed.tools.wandb_sidecar (the pod has no wandb key)"})
    logged: set[int] = set()
    idle = 0
    while True:
        by_step, seen = read_steps(args.gcs, args.stage)
        new = sorted(s for s in by_step if s not in logged)
        for st in new:
            d = by_step[st]
            payload = {k: d[k] for k in SCALARS if k in d and isinstance(d[k], (int, float))}
            payload["hosts_reporting"] = seen.get(st, 0)
            payload[f"loss/{d.get('geometry', 'unknown')}"] = d.get("loss")
            run.log(payload, step=st)
            logged.add(st)
        if new:
            idle = 0
            print(f"[sidecar] logged {len(new)} step(s), through {max(new)} "
                  f"(hosts {seen.get(max(new), 0)})", flush=True)
        else:
            idle += 1
            if idle % 10 == 1:
                print(f"[sidecar] nothing new (last {max(logged) if logged else '-'}), "
                      f"{time.strftime('%H:%M:%S')}", flush=True)
        if args.once:
            break
        time.sleep(args.poll)
    run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
