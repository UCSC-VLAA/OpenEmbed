"""--dispatch_ahead (src/openembed/trainer.py): step N+1 is dispatched before the metrics of step N are read.

Pinned:
  * read_before_next: the steps finished before the next dispatch (the last one, the regression check, every
    checkpoint, --stop_after_step, this process's --fail_at_step, the edges of a trace window) and only those
  * _DevicePrefetch(ahead=True): two batches transferred ahead, a third only once a step has ENDED (``done()``), in
    order: two steps in the loop's hands and still at most two batches on the devices. Without ``ahead`` the slot
    comes back at ``next()``, as before (tests/test_device_prefetch.py)
  * _MetricsFetch: results in order with the time each arrived, on one daemon thread; a failed fetch raises in
    the caller
  * the trainer end to end on CPU (subprocesses; the tiny text-only model of the train-step tests, synthetic rows of
    two text geometries = two programs, prep and device prefetch): with the flag every record's values, the
    regression check, every checkpoint and the summary are those of the run without it, bit for bit; the log lines
    come in the same order; the steps the loop does not have to finish first are dispatched while the step before
    still runs (ahead_s > 0). A run that fails while a step is in flight still records that step and exits with the
    error; resumed with the flag from its last checkpoint, it ends with the weights of the run without it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openembed.trainer import _DevicePrefetch, _MetricsFetch, read_before_next  # noqa: E402


# ----------------------------------------------------------------------------------------------- read_before_next
def test_read_before_next_finishes_exactly_the_steps_whose_state_is_read_or_that_end_the_loop():
    kw = dict(steps=20, ckpt_every=5, regress_at=3)
    reasons = {s: read_before_next(s, **kw) for s in range(20)}
    # step s ends with s + 1 updates applied: the regression check after 3, checkpoints after 5, 10, 15, the last step
    assert {s: r for s, r in reasons.items() if r} == {2: "regression check", 4: "checkpoint", 9: "checkpoint",
                                                       14: "checkpoint", 19: "last step"}
    # a run whose length is no multiple of the cadence checkpoints its last step as well (should_checkpoint)
    assert read_before_next(21, steps=22, ckpt_every=5) == "last step"
    assert [s for s in range(22) if read_before_next(s, steps=22, ckpt_every=5)] == [4, 9, 14, 19, 21]
    assert read_before_next(4, steps=20) == ""                                 # no checkpoint dir: ckpt_every 0
    assert read_before_next(6, steps=20, stop_after=7) == "stop_after_step"
    assert read_before_next(8, steps=20, stop_after=7) == "stop_after_step"    # >=, as the loop tests it
    assert read_before_next(5, steps=20, stop_after=7) == ""
    assert read_before_next(13, steps=20, fail_at=14) == "restart drill"
    assert read_before_next(14, steps=20, fail_at=14) == ""
    assert read_before_next(4, steps=20, trace_lo=5) == "trace start"          # the window opens with nothing in flight
    assert read_before_next(5, steps=20, trace_lo=5) == ""
    assert read_before_next(6, steps=20, trace_lo=5, trace_stop=True) == "trace stop"
    assert read_before_next(0, steps=1) == "last step"


# ----------------------------------------------------------------------------------------------- _DevicePrefetch
class _Producer:
    def __init__(self, n):
        self.i, self.n, self.closed = 0, n, False

    def next(self):
        i = self.i
        self.i += 1
        return ({"step": i}, f"geo{i}", {"arr": i}, 1, None)

    def close(self):
        self.closed = True


def _puts_after(puts, lock, wait=0.25):
    time.sleep(wait)
    with lock:
        return list(puts)


def test_device_prefetch_ahead_keeps_two_batches_and_frees_a_slot_when_a_step_ends():
    puts, lock = [], threading.Lock()

    def put(arrays):
        with lock:
            puts.append(arrays["arr"])
        return arrays["arr"] * 10

    d = _DevicePrefetch(_Producer(6), put, 6, ahead=True)
    try:
        assert _puts_after(puts, lock) == [0, 1]                 # the step to dispatch and the one behind it
        a = d.next()
        b = d.next()                                             # step 0 runs, step 1 is dispatched behind it
        assert (a[0]["step"], a[5], b[0]["step"], b[5]) == (0, 0, 1, 10)
        assert _puts_after(puts, lock) == [0, 1]                 # taking batches gives no slot back: no third batch
        d.done()                                                 # step 0 ended
        assert _puts_after(puts, lock) == [0, 1, 2]
        assert d.next()[0]["step"] == 2
        assert _puts_after(puts, lock) == [0, 1, 2]
        d.done()
        d.done()                                                 # a step finished before the next dispatch (drain)
        assert _puts_after(puts, lock) == [0, 1, 2, 3, 4]
        assert [d.next()[0]["step"] for _ in range(2)] == [3, 4]
        d.done()
        assert d.next()[0]["step"] == 5
    finally:
        d.close()


def test_device_prefetch_without_ahead_is_unchanged():
    """The old contract: one transferred batch waits, ``next()`` gives the slot back (trace14devpf: +1 batch)."""
    puts, lock = [], threading.Lock()

    def put(arrays):
        with lock:
            puts.append(arrays["arr"])
        return arrays["arr"]

    d = _DevicePrefetch(_Producer(3), put, 3)
    try:
        assert _puts_after(puts, lock) == [0]
        assert d.next()[0]["step"] == 0
        assert _puts_after(puts, lock) == [0, 1]
    finally:
        d.close()


# ----------------------------------------------------------------------------------------------- _MetricsFetch
def test_metrics_fetch_returns_each_result_in_order_with_the_time_it_arrived():
    gates = [threading.Event(), threading.Event()]

    def fetch(i):
        gates[i].wait(5.0)
        return {"loss": float(i)}

    f = _MetricsFetch(fetch)
    t0 = time.perf_counter()
    first, second = f.submit(0), f.submit(1)
    assert time.perf_counter() - t0 < 0.1                         # submitting never waits for a fetch or a thread
    time.sleep(0.2)
    assert not first.done() and not second.done()                 # the caller is free while the step runs
    gates[1].set()
    time.sleep(0.2)
    assert not second.done()                                      # one thread, in order: step N before N + 1
    t1 = time.time()
    gates[0].set()
    (out0, t_arrived0), (out1, t_arrived1) = first.result(timeout=5.0), second.result(timeout=5.0)
    assert (out0, out1) == ({"loss": 0.0}, {"loss": 1.0})
    assert t1 <= t_arrived0 <= t_arrived1 <= time.time()
    assert f.thread.daemon                                        # a step that never ends cannot hold the exit


def test_metrics_fetch_raises_the_fetch_error_in_the_caller_and_keeps_serving():
    def fetch(x):
        if x == "lost":
            raise ValueError("device lost")
        return x

    f = _MetricsFetch(fetch)
    with pytest.raises(ValueError, match="device lost"):
        f.submit("lost").result(timeout=5.0)
    assert f.submit("ok").result(timeout=5.0)[0] == "ok"


# ----------------------------------------------------------------------------------------------- the A/B tools
def test_host_split_and_compare_metrics_take_the_hidden_host_time_out():
    from openembed.tools import compare_metrics as CM
    from openembed.tools import host_split as HS

    old = {"step": 0, "dataset": "d", "geometry": "g", "data_s": 0.25, "put_s": 0.5, "step_s": 3.0}
    new = dict(old, ahead_s=0.5)                     # 0.5 s of its batch + dispatch ran while the step before still did
    (a,), (b,) = HS.split([[old]]), HS.split([[new]])
    assert (a["wall"], a["host_crit"], a["device"]) == (3.75, 0.75, 3.0)           # a record without the field
    assert (b["wall"], b["host_crit"], b["device"]) == (3.25, 0.25, 3.0)
    assert (CM.wall(old), CM.wall(new)) == (3.75, 3.25)


# ---------------------------------------------------------------------------------------------- the trainer, end to end
# Fields that are timings or host state, not values of the step: they may differ between two runs of anything.
TIMING = {"run_id", "step_s", "data_s", "put_s", "tokens_per_s", "pairs_per_s", "compile_plus_step_s", "hbm_peak_gib",
          "duty_peak", "data_wait_s", "host_build_s", "pack_timing", "producer", "host_mem", "gc_s", "gc2_n", "gc2_s",
          "gc_max_pause_s", "gc_manual_s", "gc_frozen", "host_rss_gib", "malloc_release_s", "malloc_release_n",
          "between_s", "dispatch_ahead", "ahead_s"}

# short text rows (those of tests/test_train_step.py), and a second text kind with its own geometry, so the run has
# two programs and a first call while a step is in flight; TEST_FAIL_AT_STEP = the step whose batch cannot be built
# (a loader that dies mid-run). replicate_tree gets a copy of the host tree: on XLA:CPU its arrays share memory with
# that tree and the train step writes the donated state in place, so the regression check's reference
# (lora_init_host, np.asarray of the same tree) can follow the live state (lora_B_changed_frac 0.0 or 1.0 from run to
# run of the same code). On a TPU np.asarray copies to the host, as the copy does here. host_batch_signature (called
# between t_prep and t_step0) waits 5 ms: with prefetched batches data_s + put_s were 0.3-4.5 ms here, and the record
# rounds ahead_s to 0.1 ms, so on a faster host an overlapped step could read ahead_s 0.0.
RUNNER = """
import os, sys, time
sys.path[:0] = [{src!r}, {conv!r}]
import jax
import numpy as np
from openembed import train_step as TS
_replicate = TS.replicate_tree
TS.replicate_tree = lambda tree, mesh: _replicate(jax.tree_util.tree_map(np.array, tree), mesh)
_signature = TS.host_batch_signature
def host_batch_signature(arrays):
    time.sleep(0.005)
    return _signature(arrays)
TS.host_batch_signature = host_batch_signature
from openembed import smoke_data as SD
SD.LADDER_SPECS["t2t"] = SD.SynthSpec("t2t", query_len=(8, 24), pos_len=(8, 24), n_neg=2, neg_len=(8, 24))
SD.LADDER_SPECS["t2t_s"] = SD.LADDER_SPECS["t2t"]
fail = int(os.environ.get("TEST_FAIL_AT_STEP", "-1"))
rows = SD.synthetic_rows
def synthetic_rows(spec, n_rows, *, step, **kw):
    if step == fail:
        print("[test] building the batch of step %d fails" % step, flush=True)
        raise RuntimeError("injected: the batch of step %d cannot be built" % step)
    return rows(spec, n_rows, step=step, **kw)
SD.synthetic_rows = synthetic_rows
from openembed import trainer
trainer.main(sys.argv[1:])
"""


def _tiny_setup(root):
    """The tiny Qwen3.5 of tests/test_train_step.py (real token ids; its config keeps the vision tower, whose
    depth the trainer reads) with LLM weights only (text kinds never run the tower), and two text geometries."""
    import jax
    from convert_qwen35_hf_to_flax import save_params
    from models.configuration_qwen3_5 import Qwen35Config
    from models.modeling_qwen3_5 import init_qwen35_params
    from test_model_tpu import TINY, _randomize

    os.makedirs(root, exist_ok=True)
    cfg = json.loads(json.dumps(TINY))
    cfg.update(image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
               vision_end_token_id=248054, embedding_token_id=248077)
    cfg["text_config"]["vocab_size"] = 248320
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump(cfg, f)
    text_only = {k: v for k, v in cfg.items() if k != "vision_config"}
    params = jax.tree_util.tree_map(np.asarray, _randomize(init_qwen35_params(Qwen35Config.from_dict(text_only),
                                                                              jax.random.PRNGKey(0)), 0))
    save_params(dict(params, visual={}), os.path.join(root, "params.msgpack"))
    geo = {gid: {"geometry_id": gid, "rows": 4, "cols": 16, "n_bins": nb, "bin_len": L, "max_docs": 24, "n_shards": 1}
           for gid, nb, L in (("t2t", 4, 256), ("t2t_s", 2, 512))}             # 4 rows of 3 documents fit either
    with open(os.path.join(root, "geo.json"), "w") as f:
        json.dump({"geometries": geo}, f)
    with open(os.path.join(root, "runner.py"), "w") as f:
        f.write(RUNNER.format(src=os.path.join(_REPO, "src"), conv=os.path.join(_REPO, "conversion")))


def _train(root, name, *extra, fail_at=-1):
    """One trainer process: 8 steps alternating the two geometries, the regression check after 3 updates and a
    checkpoint every 4, the programs from the jit and no persistent cache (on the conda-forge jaxlib of macOS x86_64,
    a process that ran exported programs or loaded executables another process had cached died with SIGSEGV or SIGABRT
    in some runs, at origin/main too)."""
    out = os.path.join(root, name)
    argv = ["--run_id", name, "--out_dir", out, "--weights", os.path.join(root, "params.msgpack"),
            "--hf_config", os.path.join(root, "config.json"), "--geometry_table", os.path.join(root, "geo.json"),
            "--data", "synthetic", "--kinds", "t2t,t2t_s", "--steps", "8", "--total_steps", "8", "--lora_rank", "4",
            "--lora_alpha", "4", "--mrl_dims", "8,32", "--regress_at", "3", "--ckpt_dir", os.path.join(out, "ckpt"),
            "--ckpt_every", "4", "--ckpt_keep", "5", "--hbm_python", os.path.join(root, "no_python"), *extra]
    env = dict(os.environ, TEST_FAIL_AT_STEP=str(fail_at), PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run([sys.executable, os.path.join(root, "runner.py"), *argv], capture_output=True, text=True,
                       timeout=1500, env=env)
    with open(os.path.join(root, f"{name}.log"), "a") as f:
        f.write(r.stdout + r.stderr)
    path = os.path.join(out, "metrics.jsonl")
    recs = []
    if os.path.exists(path):
        with open(path) as f:
            recs = [json.loads(line) for line in f if line.strip()]
    return r, recs, out, (r.stdout + r.stderr).splitlines()


def _values(rec):
    return {k: v for k, v in rec.items() if k not in TIMING}


def _events(lines):
    """The log lines that say what the loop did, in order, without their times."""
    keep = ("PROGRAM step=", "] step ", "REGRESSION CHECK", "] checkpoint step", "] DONE ")
    out = []
    for line in lines:
        if any(k in line for k in keep):
            body = line.split("] ", 1)[1]
            if body.startswith("step "):
                body = " ".join(w for w in body.split() if not w.endswith("s") or not w[:-1].replace(".", "").isdigit())
            if body.startswith("checkpoint step"):
                body = body.split(" (")[0]
            if body.startswith("DONE "):
                d = json.loads(body[5:])
                keys = ("end_step", "pairs_seen", "regress", "compiled_programs")
                body = "DONE " + json.dumps({k: d[k] for k in keys}, sort_keys=True)
            out.append(body)
    return out


def _checkpoint(directory, step):
    import orbax.checkpoint as ocp
    mngr = ocp.CheckpointManager(directory, options=ocp.CheckpointManagerOptions(read_only=True, create=False),
                                 item_names=("state", "meta"))
    try:
        r = mngr.restore(step, args=ocp.args.Composite(state=ocp.args.StandardRestore(), meta=ocp.args.JsonRestore()))
    finally:
        mngr.close()
    import jax
    leaves = jax.tree_util.tree_flatten_with_path(r["state"])[0]
    arrays = {jax.tree_util.keystr(p): np.asarray(x) for p, x in leaves}
    meta = {k: v for k, v in dict(r["meta"]).items() if k not in ("saved_unix", "run_id")}
    return arrays, meta


def _same_checkpoint(dir_a, dir_b, step):
    a, meta_a = _checkpoint(dir_a, step)
    b, meta_b = _checkpoint(dir_b, step)
    assert sorted(a) == sorted(b)
    differ = [k for k in a if a[k].dtype != b[k].dtype or a[k].tobytes() != b[k].tobytes()]
    assert not differ, (step, differ[:5])
    assert meta_a == meta_b, step
    return len(a)


def test_trainer_dispatch_ahead_is_bit_identical_end_to_end(tmp_path):
    root = str(tmp_path)
    _tiny_setup(root)
    prefetch = ("--prep_prefetch", "2", "--device_prefetch", "1")
    # the flag's run first: it pays the two first calls (export + compile) with a step in flight before the second
    r1, ahead, d1, log1 = _train(root, "ahead", *prefetch, "--dispatch_ahead", "1")
    assert r1.returncode == 0, "\n".join(log1[-40:])
    r0, base, d0, log0 = _train(root, "base", *prefetch, "--dispatch_ahead", "0")
    assert r0.returncode == 0, "\n".join(log0[-40:])

    # every value of every step, bit for bit (JSON floats round-trip exactly)
    assert [r["step"] for r in base] == list(range(8)) == [r["step"] for r in ahead]
    for a, b in zip(base, ahead):
        assert _values(a) == _values(b), a["step"]
    assert [r["first_call_for_geometry"] for r in base] == [True, True] + [False] * 6
    assert all("dispatch_ahead" not in r and "ahead_s" not in r for r in base)
    assert all(r["dispatch_ahead"] == 1 and r["ahead_s"] >= 0 for r in ahead)
    # the loop finishes step 0 before step 1's first call, step 2 for the regression check (3 updates), step 3 for the
    # checkpoint of 4 and step 7, the last: steps 2, 5, 6 and 7 were dispatched while the step before them still ran
    hidden = [r["ahead_s"] > 0 for r in ahead]
    assert hidden[2:] == [True, False, False, True, True, True], [r["ahead_s"] for r in ahead]
    for r in ahead[1:]:
        assert r["ahead_s"] <= r["data_s"] + r["put_s"] + 1e-3
    # the same log lines in the same order: PROGRAM lines, steps, the regression check, checkpoints, DONE
    assert _events(log0) == _events(log1)
    assert sum("REGRESSION CHECK" in e for e in _events(log1)) == 1
    assert "dispatch ahead ON" in "\n".join(log1) and "dispatch ahead ON" not in "\n".join(log0)
    for step in (4, 8):
        assert _same_checkpoint(os.path.join(d0, "ckpt"), os.path.join(d1, "ckpt"), step) > 0
    with open(os.path.join(d0, "summary_base.json")) as f0, open(os.path.join(d1, "summary_ahead.json")) as f1:
        s0, s1 = json.load(f0), json.load(f1)
    for k in ("end_step", "pairs_seen", "regress", "compiled_programs", "start_step", "frozen_digest"):
        assert s0[k] == s1[k], k
    assert s1["regress"]["passed"] and s1["end_step"] == 8

    # a loader that dies while step 4 is in flight (inline batches, no prefetch): step 4 is still recorded,
    # the run ends with the error, and the checkpoint of 4 updates is the one of the run without the flag
    r2, crash, d2, log2 = _train(root, "crash", "--dispatch_ahead", "1", fail_at=5)
    assert r2.returncode != 0 and "injected: the batch of step 5 cannot be built" in "\n".join(log2)
    assert [r["step"] for r in crash] == [0, 1, 2, 3, 4]
    for a, b in zip(base, crash):
        assert _values(a) == {**_values(b), "prep_prefetch": a["prep_prefetch"]}, a["step"]
    # step 4 was in flight when step 5's batch failed: its line comes after the failure (without the flag, before it)
    fails_at = next(i for i, line in enumerate(log2) if "building the batch of step 5 fails" in line)
    assert fails_at < next(i for i, line in enumerate(log2) if "] step 4 " in line)
    assert _same_checkpoint(os.path.join(d0, "ckpt"), os.path.join(d2, "ckpt"), 4) > 0
    # the launcher's restart: --resume from that checkpoint, with the flag, to the end
    r3, resumed, d3, log3 = _train(root, "crash", "--dispatch_ahead", "1", "--resume")
    assert r3.returncode == 0, "\n".join(log3[-40:])
    assert any("RESUMED from step 4" in line for line in log3)
    assert [r["step"] for r in resumed] == [0, 1, 2, 3, 4, 4, 5, 6, 7]     # metrics.jsonl is appended to
    for a, b in zip(base[4:], resumed[5:]):                 # a new process: steps 4 and 5 are its first calls
        assert _values(a) == {**_values(b), "prep_prefetch": a["prep_prefetch"],
                              "first_call_for_geometry": a["first_call_for_geometry"]}, a["step"]
    assert _same_checkpoint(os.path.join(d0, "ckpt"), os.path.join(d3, "ckpt"), 8) > 0
