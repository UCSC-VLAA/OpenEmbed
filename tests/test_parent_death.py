"""A SIGKILLed trainer must take its helper processes with it. ``kill -9`` is how resume drills end and how
production runs have been stopped, and it used to leave the loader's spawn workers, the multiprocessing resource
tracker and the HBM sampler running forever (2026-09-22: 979 orphans, 1.44 TB RSS, on a v5p-64 pod).

A child process plays the trainer: a real OpenEmbedLoader over the mini registry of test_loader.py with 2 spawn
workers, driven from a thread that then exits (the prep-prefetch pattern: CPython spawns the workers from that
thread, which is why PR_SET_PDEATHSIG would kill them here with the trainer alive), plus an HbmSampler over stub
tpu-info modules. The test checks that the children outlive that thread and the pool still works, SIGKILLs the
trainer, and requires every child gone within a few seconds.

Linux only: the orphans happen on the TPU VMs, and the worker watchdog is a no-op elsewhere.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "tests"))

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"),
                                reason="parent-death handling is Linux-only (the orphans are on the TPU VMs)")

GONE_WITHIN_S = 10.0              # workers poll every loader.PARENT_POLL_S (2 s), the sampler every 0.2 s

# Just enough of grpc + tpu_info for tools/hbm_sampler.py to reach its sampling loop (every sample reads "na").
STUBS = {
    "grpc/__init__.py": "def local_channel_credentials():\n    return None\n\n\n"
                        "def secure_channel(target, credentials):\n    return None\n",
    "tpu_info/__init__.py": "",
    "tpu_info/proto/__init__.py": "",
    "tpu_info/proto/tpu_metric_service_pb2.py": "class MetricRequest:\n    def __init__(self, **kw):\n        pass\n",
    "tpu_info/proto/tpu_metric_service_pb2_grpc.py":
        "class RuntimeMetricServiceStub:\n    def __init__(self, channel):\n        pass\n\n"
        "    def GetRuntimeMetric(self, request, timeout=None):\n        raise RuntimeError('no TPU here')\n",
}


def alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"      # a zombie is dead, just not reaped yet
    except FileNotFoundError:
        return False


def play_trainer(root: str, report: str) -> None:
    """The child: start everything the way training does, write the children's pids to ``report``, wait for
    the SIGKILL."""
    import threading
    from multiprocessing import resource_tracker

    import test_loader as T
    from openembed import prompt_format as pf
    from openembed.trainer import HbmSampler

    shards = T.build_mini(root)
    mini = {"specs": T.mini_specs(root), "bl_root": T.complete_blocklists(root, shards)}
    loader = T.make_loader(mini, pf.load_tokenizer(), host=0, n_hosts=2, workers=2, raw_per_task=4)
    prefetch = threading.Thread(target=lambda: [loader.next_batch() for _ in range(6)], name="prep-prefetch")
    prefetch.start()
    prefetch.join()                   # the thread that spawned the workers has exited ...
    time.sleep(1.0)
    loader.next_batch()               # ... and the pool still works: its workers were not killed with it
    hbm = HbmSampler(sys.executable, os.path.join(root, "hbm.jsonl"), period=0.2)
    time.sleep(1.0)
    pids = {"workers": sorted(loader._pool._processes), "sampler": hbm.proc.pid,
            "tracker": getattr(resource_tracker._resource_tracker, "_pid", None)}
    with open(report + ".tmp", "w") as f:
        json.dump(pids, f)
    os.replace(report + ".tmp", report)
    while True:
        time.sleep(60)


def test_children_exit_when_the_trainer_is_sigkilled(tmp_path):
    for rel, src in STUBS.items():
        p = tmp_path / "stubs" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(src)
    root, report, log_path = tmp_path / "mini", tmp_path / "children.json", tmp_path / "trainer.log"
    root.mkdir()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(tmp_path / "stubs"), os.path.join(REPO, "src"),
                                                      os.path.join(REPO, "tests")]))
    with open(log_path, "wb") as log:
        trainer = subprocess.Popen([sys.executable, os.path.abspath(__file__), str(root), str(report)], env=env,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    children: list[int] = []
    try:
        deadline = time.time() + 120
        while not report.exists():
            assert trainer.poll() is None, \
                f"trainer died before reporting (rc={trainer.returncode}):\n{log_path.read_text()[-4000:]}"
            assert time.time() < deadline, f"trainer never reported its children:\n{log_path.read_text()[-4000:]}"
            time.sleep(0.2)
        pids = json.loads(report.read_text())
        assert len(pids["workers"]) == 2, pids
        children = pids["workers"] + [pids["sampler"]] + ([pids["tracker"]] if pids["tracker"] else [])
        assert all(alive(p) for p in children), {p: alive(p) for p in children}
        assert (root / "hbm.jsonl").read_text().count("\n") > 0, "the sampler never reached its loop"

        trainer.kill()
        trainer.wait()
        t0 = time.time()
        while any(alive(p) for p in children) and time.time() - t0 < GONE_WITHIN_S:
            time.sleep(0.1)
        left = [p for p in children if alive(p)]
        assert not left, f"still running {GONE_WITHIN_S:.0f} s after the trainer's SIGKILL: {left} of {pids}"
    finally:                          # never leave orphans behind, pass or fail (the sampler has its own group)
        for pid in [p for p in children if alive(p)]:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            os.killpg(trainer.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        trainer.wait()


if __name__ == "__main__":
    play_trainer(sys.argv[1], sys.argv[2])
