"""scripts/train_multihost.sh: automatic restarts and the files of earlier segments.

The REAL launcher runs here with a fake trainer (`$HOME/venv_train/bin/python`), a fake GCS (`gcloud` mapped onto a
directory) and fake `sudo` / `hostname` / `curl`. Linux only: the launcher is written for the TPU hosts (GNU date)."""
from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="the launcher runs on the TPU hosts (Linux)")

FAKE_TRAINER = r'''#!/usr/bin/env python3
"""Stands in for src/openembed/trainer.py: what it does in attempt k is the k-th word of $FAKE_PLAN
(crash | done | hang_short); every call is recorded in $FAKE_CALLS."""
import json, os, sys, time
a = sys.argv[1:]
out = a[a.index("--out_dir") + 1]
calls = os.environ["FAKE_CALLS"]
n = sum(1 for _ in open(calls)) if os.path.exists(calls) else 0
open(calls, "a").write(json.dumps({"resume": "--resume" in a, "argv": a[:6], "args": a,
                                   "gcs_map": os.environ.get("OPENEMBED_GCS_MAP", "")}) + "\n")
plan = os.environ["FAKE_PLAN"].split(",")
what = plan[min(n, len(plan) - 1)]
start = 0
m = os.path.join(out, "metrics.jsonl")
if "--resume" in a:
    start = 10
    print(f"[trainer 00:00:00] RESUMED from step {start} pairs_seen=1", flush=True)
with open(m, "a") as f:
    for step in range(start, start + 5):
        print(f"[trainer 00:00:00] step {step} x/y loss=1.0", flush=True)
        f.write(json.dumps({"step": step, "segment": n}) + "\n")
    if what == "crash":
        f.write('{"step": %d, "segm' % (start + 5))          # died inside a write
if what == "crash":
    print("Traceback (most recent call last):\nOSError: [Errno 28] No space left on device", flush=True)
    sys.exit(1)
print('[trainer 00:00:00] DONE {"end_step": 20}', flush=True)
'''

FAKE_GCLOUD = r'''#!/usr/bin/env python3
"""gcloud storage cp | ls [-l] | mv | rsync -r, with gs://bucket/path kept under $FAKE_GCS/bucket/path."""
import os, shutil, sys, time
root = os.environ["FAKE_GCS"]
a = [x for x in sys.argv[1:] if x not in ("storage",)]
loc = lambda u: os.path.join(root, u[len("gs://"):]) if u.startswith("gs://") else u
cmd, rest = a[0], a[1:]
flags = [x for x in rest if x.startswith("-") and x != "-"]
args = [x for x in rest if not x.startswith("-") or x == "-"]
if cmd == "cp":
    src, dst = args
    if src == "-":
        os.makedirs(os.path.dirname(loc(dst)), exist_ok=True)
        open(loc(dst), "w").write(sys.stdin.read())
        sys.exit(0)
    if not os.path.isfile(loc(src)):
        sys.exit(1)
    os.makedirs(os.path.dirname(os.path.abspath(loc(dst))), exist_ok=True)
    shutil.copyfile(loc(src), loc(dst))
elif cmd == "ls":
    p = loc(args[0])
    if os.path.isdir(p):
        for x in sorted(os.listdir(p)):
            print(args[0].rstrip("/") + "/" + x)
    elif os.path.isfile(p):
        t = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(os.path.getmtime(p)))
        print(f"{os.path.getsize(p):>10}  {t}  {args[0]}" if "-l" in flags else args[0])
    else:
        sys.exit(1)
elif cmd == "mv":
    src, dst = args
    if not os.path.isfile(loc(src)):
        sys.exit(1)
    os.replace(loc(src), loc(dst))
elif cmd == "rsync":
    src, dst = args
    for d, _, files in os.walk(src):
        for f in files:
            s = os.path.join(d, f)
            t = os.path.join(loc(dst), os.path.relpath(s, src))
            os.makedirs(os.path.dirname(t), exist_ok=True)
            shutil.copyfile(s, t)
else:
    sys.exit(2)
'''


def make(tmp_path, plan: str, **env):
    home = tmp_path / "home"
    bin_dir = tmp_path / "bin"
    gcs = tmp_path / "gcs"
    (home / "OpenEmbed" / "scripts").mkdir(parents=True, exist_ok=True)
    (home / "venv_train" / "bin").mkdir(parents=True, exist_ok=True)
    (home / "train").mkdir(exist_ok=True)
    bin_dir.mkdir(exist_ok=True)
    gcs.mkdir(exist_ok=True)
    for f in ("train_multihost.sh", "host_index.sh"):
        shutil.copy(os.path.join(REPO, "scripts", f), home / "OpenEmbed" / "scripts" / f)
    files = {home / "venv_train" / "bin" / "python": FAKE_TRAINER, bin_dir / "gcloud": FAKE_GCLOUD,
             bin_dir / "sudo": "#!/bin/bash\nexit 0\n", bin_dir / "curl": "#!/bin/bash\nexit 22\n",
             bin_dir / "hostname": "#!/bin/bash\necho t1v-n-test0000-w-0\n"}
    for path, text in files.items():
        path.write_text(text)
        os.chmod(path, os.stat(path).st_mode | stat.S_IEXEC)
    keep = {k: v for k, v in os.environ.items() if not k.startswith(("OPENEMBED_", "MEGASCALE_", "TRAIN_", "RUN_"))}
    e = dict(keep, HOME=str(home), PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_GCS=str(gcs), FAKE_PLAN=plan,
             FAKE_CALLS=str(tmp_path / "calls.jsonl"), STAGES="train", TRAIN_STEPS="20", N_HOSTS="1",
             RUN_RESTART_DELAY_S="0", BARRIER_POLL_S="0", RUN_MIN_ATTEMPT_S="0", OPENEMBED_LAUNCH_ID="t1",
             OPENEMBED_DATA="gs://openembed-release/v1")
    e.update({k: str(v) for k, v in env.items()})
    return home, gcs, e


def launch(tmp_path, plan: str, run_id: str = "run_x", **env):
    home, gcs, e = make(tmp_path, plan, **env)
    r = subprocess.run(["bash", str(home / "OpenEmbed" / "scripts" / "train_multihost.sh"), run_id],
                       capture_output=True, text=True, env=e, timeout=300)
    calls = [json.loads(line) for line in open(tmp_path / "calls.jsonl")]
    out = home / "train" / "results" / run_id / "train"
    remote = gcs / "openembed-release/v1/v2data/_train_mh" / run_id
    return r, calls, out, remote


def steps(path):
    return [(json.loads(line)["segment"], json.loads(line)["step"]) for line in open(path)]


def test_a_run_that_finishes_is_started_once(tmp_path):
    r, calls, out, remote = launch(tmp_path, "done")
    assert r.returncode == 0 and "MULTIHOST_DONE run_x" in r.stdout and "restart" not in r.stdout, r.stdout + r.stderr
    assert len(calls) == 1 and calls[0]["resume"] is False
    assert sorted(os.listdir(out)) == ["log.txt", "metrics.jsonl"]
    assert sorted(os.listdir(remote / "_barrier")) == ["train_t1"]


def test_a_crash_is_resumed_and_nothing_of_the_first_segment_is_lost(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash,done")
    assert r.returncode == 0 and "MULTIHOST_DONE run_x" in r.stdout, r.stdout + r.stderr
    assert "no DONE, restart 1 of 5" in r.stdout and "kept the earlier segment's log as log.until_" in r.stdout
    assert [c["resume"] for c in calls] == [False, True]
    logs = sorted(f for f in os.listdir(out) if f.startswith("log"))
    earlier = [f for f in logs if f.startswith("log.until_")]
    assert len(logs) == 2 and len(earlier) == 1 and "log.txt" in logs
    assert "No space left on device" in open(out / earlier[0]).read() and "DONE" not in open(out / earlier[0]).read()
    assert "RESUMED from step 10" in open(out / "log.txt").read() and "Traceback" not in open(out / "log.txt").read()
    # the fake trainer does not heal the cut line (the real one does, test_diskfull.py): both segments are there
    lines = open(out / "metrics.jsonl").read().split("\n")
    assert [json.loads(x)["step"] for x in lines[:5]] == [0, 1, 2, 3, 4] and '"segment": 1' in lines[5]
    assert sorted(os.listdir(remote / "_barrier")) == ["train_t1", "train_t1_try1"]
    assert sorted(os.listdir(remote / "h0" / "train")) == sorted(os.listdir(out))


def test_it_gives_up_after_the_allowed_restarts(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash", TRAIN_MAX_RESTARTS=2)
    assert len(calls) == 3 and [c["resume"] for c in calls] == [False, True, True]
    assert "not finished after 2 restarts, giving up" in r.stdout and "MULTIHOST_DONE" in r.stdout
    assert len([f for f in os.listdir(out) if f.startswith("log")]) == 3


def test_no_restart_when_switched_off(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash", TRAIN_MAX_RESTARTS=0)
    assert len(calls) == 1 and "restart" not in r.stdout


def test_a_trainer_that_dies_at_start_up_twice_is_not_started_a_third_time(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash", RUN_MIN_ATTEMPT_S=1000)
    assert len(calls) == 2 and "two attempts in a row ended within 1000 s, giving up" in r.stdout


def test_no_restart_when_a_host_did_not_come_back(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash,done", N_HOSTS=2)
    assert len(calls) == 1 and "only 1 of 2 hosts came back, not restarting" in r.stdout


def test_a_resume_on_a_new_pod_keeps_what_the_first_pod_wrote(tmp_path):
    """The local directory is empty (new machine); GCS holds the first pod's log and metrics of the same host index."""
    home, gcs, e = make(tmp_path, "done")
    first = gcs / "openembed-release/v1/v2data/_train_mh/run_x/h0/train"
    first.mkdir(parents=True)
    (first / "log.txt").write_text("[trainer 00:00:00] step 0 first pod\n")
    (first / "metrics.jsonl").write_text("".join(json.dumps({"step": s, "segment": -1}) + "\n" for s in range(3)))
    r, calls, out, remote = launch(tmp_path, "done", TRAIN_RESUME=1)
    assert r.returncode == 0 and calls[0]["resume"] is True, r.stdout + r.stderr
    assert "kept the earlier segment's log on GCS as log.until_" in r.stdout
    assert "fetched the earlier segments' metrics.jsonl from GCS (3 lines)" in r.stdout
    names = sorted(os.listdir(first))
    earlier = [f for f in names if f.startswith("log.until_")]
    assert len(names) == 3 and len(earlier) == 1 and {"log.txt", "metrics.jsonl"} <= set(names)
    assert "first pod" in open(first / earlier[0]).read() and "RESUMED" in open(first / "log.txt").read()
    assert steps(first / "metrics.jsonl") == [(-1, 0), (-1, 1), (-1, 2)] + [(0, s) for s in range(10, 15)]


def flag(call, name):
    a = call["args"]
    return a[a.index(name) + 1] if name in a else None


def test_a_run_given_in_steps_passes_what_it_always_passed(tmp_path):
    r, calls, out, remote = launch(tmp_path, "done", TRAIN_EPOCH_CAP=1, N_HOSTS=1)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls[0]
    assert flag(c, "--steps") == flag(c, "--total_steps") == "20"
    assert flag(c, "--epoch_cap_budget_pairs") == str(20 * 1 * 512)
    assert "--pairs_budget" not in c["args"] and "--min_steps_per_pass" not in c["args"]


def test_a_run_given_in_pairs_lets_the_trainer_derive_the_steps(tmp_path):
    r, calls, out, remote = launch(tmp_path, "crash,done", TRAIN_PAIRS=100000000, TRAIN_MIN_STEPS_PER_PASS=8,
                                   TRAIN_EPOCH_CAP=1)
    assert r.returncode == 0 and len(calls) == 2, r.stdout + r.stderr
    for c in calls:                                                   # the restart passes the same numbers
        assert flag(c, "--steps") == flag(c, "--total_steps") == "0"
        assert flag(c, "--pairs_budget") == flag(c, "--epoch_cap_budget_pairs") == "100000000"
        assert flag(c, "--min_steps_per_pass") == "8" and flag(c, "--min_pairs_per_step") == "512"
    assert calls[1]["resume"] is True


def test_smaller_steps_without_a_budget_in_pairs_are_refused(tmp_path):
    home, gcs, e = make(tmp_path, "done", TRAIN_MIN_STEPS_PER_PASS=8)
    r = subprocess.run(["bash", str(home / "OpenEmbed" / "scripts" / "train_multihost.sh"), "run_x"],
                       capture_output=True, text=True, env=e, timeout=300)
    assert r.returncode == 2 and "needs TRAIN_PAIRS" in r.stdout
    assert not os.path.exists(tmp_path / "calls.jsonl")


def test_a_run_that_starts_from_another_run_passes_the_source_on_every_attempt(tmp_path):
    src = "gs://openembed-release/v1/v2data/checkpoints/run_a/train:2000"
    r, calls, out, remote = launch(tmp_path, "crash,done", TRAIN_INIT_FROM=src)
    assert r.returncode == 0 and len(calls) == 2, r.stdout + r.stderr
    assert [flag(c, "--init_from") for c in calls] == [src, src]
    assert [c["resume"] for c in calls] == [False, True]          # the restart resumes THIS run's checkpoint
    r, calls, out, remote = launch(tmp_path / "plain", "done")
    assert "--init_from" not in calls[0]["args"]


def test_a_run_on_the_us_east5_copy_writes_there_and_reads_through_the_map(tmp_path):
    """2026-10-10: GCSROOT in us-east5 + OPENEMBED_GCS_MAP: outputs and caches go to the copy's root, inputs keep their
    us-central1 URIs (the trainer maps them), the web group is disabled, and nothing is written to us-central1."""
    central = "gs://openembed-release/v1"
    east = "gs://your-bucket-2/openembed"
    src = f"{central}/v2data/checkpoints/run_a/train:2000"
    r, calls, out, remote = launch(tmp_path, "crash,done", GCSROOT=f"{east}/v2data", OPENEMBED_GCS_MAP=f"{central}/={east}/",
                                   TRAIN_REGISTRY_DISABLE="enrich/,gen/", TRAIN_INIT_FROM=src)
    assert r.returncode == 0 and len(calls) == 2, r.stdout + r.stderr
    for c in calls:
        assert flag(c, "--registry_disable") == "enrich/,gen/" and flag(c, "--init_from") == src
        assert flag(c, "--ckpt_dir") == f"{east}/v2data/checkpoints/run_x/train"
        assert flag(c, "--compilation_cache_dir") == f"{east}/v2data/xla_cache"
        assert flag(c, "--program_cache_dir") == f"{east}/v2data/programs"
        assert c["gcs_map"] == f"{central}/={east}/"
    gcs = tmp_path / "gcs"
    assert sorted(os.listdir(gcs / "your-bucket-2/openembed/v2data/_train_mh/run_x/_barrier")) \
        == ["train_t1", "train_t1_try1"]
    assert not os.path.exists(gcs / "your-bucket")
    r, calls, out, remote = launch(tmp_path / "plain", "done")      # the default run is unchanged
    assert "--registry_disable" not in calls[0]["args"] and calls[0]["gcs_map"] == ""
    assert flag(calls[0], "--ckpt_dir") == f"{central}/v2data/checkpoints/run_x/train"


def test_without_fsdp_the_stash_and_the_argv_are_what_they_were(tmp_path):
    r, calls, out, remote = launch(tmp_path, "done")
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls[0]
    assert "--fsdp" not in c["args"] and flag(c, "--gradcache_stash") == "-1"
    assert flag(c, "--gradcache_stash_by_geometry").startswith("it2i_large__b400:3")


def test_fsdp_passes_the_flag_and_an_unset_stash_is_off(tmp_path):
    """2026-10-17: FSDP=1 -> --fsdp 1; the pass-1 stash is refused under FSDP, so unset stash settings mean off."""
    r, calls, out, remote = launch(tmp_path, "done", FSDP=1)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls[0]
    assert flag(c, "--fsdp") == "1" and flag(c, "--gradcache_stash") == "0"
    assert "--gradcache_stash_by_geometry" not in c["args"]


def test_fsdp_passes_an_explicit_stash_for_the_trainer_to_refuse(tmp_path):
    r, calls, out, remote = launch(tmp_path, "done", FSDP=1, GRADCACHE_STASH=-1)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls[0]
    assert flag(c, "--fsdp") == "1" and flag(c, "--gradcache_stash") == "-1"
