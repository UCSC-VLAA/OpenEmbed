"""End-to-end CPU runs of the trainer with ``--fsdp 1`` (step 4 of the FSDP plan):
``python -m openembed.trainer`` on 4 host devices, synthetic t2t batches, the tiny Qwen3.5 config of the train-step tests,
every leaf that can be split split (``--fsdp_min_elements 1``).

Pinned:
  * the FSDP run's loss and gradient norm equal the whole-copy run's at every step (the same synthetic batches); its
    regress check passes (the frozen tree's device checksums unchanged, LoRA moved) and its checkpoints are written
  * resume across layouts: step 3 of an FSDP run resumed with FSDP, step 3 of a whole-copy run resumed with FSDP, and
    the FSDP checkpoint resumed without FSDP all continue exactly as the uninterrupted FSDP run (steps 3-5)
  * the trainer refuses --fsdp 1 with the GradCache pass-1 stash
  * the program store: an FSDP program exported by one launch is installed by the next and runs the same steps
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_REPO, "src")
for _p in (_SRC, os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

FSDP = ("--fsdp", "1", "--fsdp_min_elements", "1")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import jax
    import numpy as np
    from flax import serialization
    import test_train_step as T

    d = tmp_path_factory.mktemp("tiny")
    (d / "config.json").write_text(json.dumps(T.TINY_REAL))
    (d / "params.msgpack").write_bytes(serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray,
                                                                                               T.base_params())))
    return d


def _run(tiny, work, name, ckpt, steps, *extra):
    out = work / f"out_{name}"
    cmd = [sys.executable, "-m", "openembed.trainer", "--run_id", name, "--out_dir", str(out),
           "--weights", str(tiny / "params.msgpack"), "--hf_config", str(tiny / "config.json"), "--data", "synthetic",
           "--kinds", "t2t", "--steps", str(steps), "--total_steps", "6", "--rows", "8", "--lora_rank", "4",
           "--lora_alpha", "4", "--gdn_chunk_size", "4", "--mrl_dims", "8,32", "--regress_at", "2",
           "--ckpt_dir", str(work / ckpt), "--ckpt_every", "3", "--loader_workers", "2", *extra]
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu")
    r = subprocess.run(cmd, cwd=_SRC, env=env, capture_output=True, text=True, timeout=1200)
    log = r.stdout + r.stderr
    path = out / "metrics.jsonl"
    metrics = {int(m["step"]): m for m in (json.loads(x) for x in open(path))} if path.exists() else {}
    return r.returncode, metrics, log


@pytest.fixture(scope="module")
def runs(tiny, tmp_path_factory):
    work = tmp_path_factory.mktemp("runs")
    res = {"fsdp": _run(tiny, work, "fsdp", "ck_fsdp", 6, *FSDP),
           "whole": _run(tiny, work, "whole", "ck_whole", 6),
           "fsdp3": _run(tiny, work, "fsdp3", "ck_f3", 3, *FSDP),
           "whole3": _run(tiny, work, "whole3", "ck_w3", 3)}
    shutil.copytree(work / "ck_f3", work / "ck_f3_again")       # two resumes start from the same FSDP checkpoint
    res["fsdp_from_fsdp"] = _run(tiny, work, "fsdp_from_fsdp", "ck_f3", 6, *FSDP, "--resume")
    res["fsdp_from_whole"] = _run(tiny, work, "fsdp_from_whole", "ck_w3", 6, *FSDP, "--resume")
    res["whole_from_fsdp"] = _run(tiny, work, "whole_from_fsdp", "ck_f3_again", 6, "--resume")
    res["work"] = work
    return res


def _close(a, b, rel):
    return abs(a - b) <= rel * max(1.0, abs(b))


def test_fsdp_run_matches_the_whole_copy_run(runs):
    rc_f, mf, log_f = runs["fsdp"]
    rc_w, mw, log_w = runs["whole"]
    assert rc_f == 0 and rc_w == 0, (log_f[-3000:], log_w[-3000:])
    assert sorted(mf) == sorted(mw) == list(range(6))
    for s in range(6):
        assert _close(mf[s]["loss"], mw[s]["loss"], 1e-5), (s, mf[s]["loss"], mw[s]["loss"])
        assert _close(mf[s]["grad_norm"], mw[s]["grad_norm"], 2e-4), (s, mf[s]["grad_norm"], mw[s]["grad_norm"])
    assert "FSDP: mesh {'data': 4}" in log_f and "FSDP:" not in log_w
    line = [x for x in log_f.splitlines() if "REGRESSION CHECK" in x]
    assert line and "'frozen_bitwise_unchanged': True" in line[0] and "'passed': True" in line[0], line
    assert (runs["work"] / "ck_fsdp" / "3").exists() and (runs["work"] / "ck_fsdp" / "6").exists()


@pytest.mark.parametrize("name", ["fsdp_from_fsdp", "fsdp_from_whole", "whole_from_fsdp"])
def test_resume_across_layouts_continues_the_run(runs, name):
    _, ref, _ = runs["fsdp"]
    rc, m, log = runs[name]
    assert rc == 0 and "RESUMED from step 3" in log, log[-3000:]
    assert sorted(m) == [3, 4, 5], sorted(m)
    for s in (3, 4, 5):
        assert _close(m[s]["loss"], ref[s]["loss"], 1e-5), (name, s, m[s]["loss"], ref[s]["loss"])
        assert _close(m[s]["grad_norm"], ref[s]["grad_norm"], 2e-4), (name, s)


def test_fsdp_refuses_the_stash(tiny, tmp_path):
    rc, _, log = _run(tiny, tmp_path, "stash", "ck", 2, *FSDP, "--gradcache_stash", "-1")
    assert rc != 0 and "--fsdp 1: the GradCache pass-1 stash is not supported" in log, log[-2000:]


def test_fsdp_programs_round_trip_through_the_program_store(tiny, tmp_path, runs):
    """Production launches export each train program to the store and later launches install it: under FSDP the
    exported program carries the split input layout, and the installed one runs the same steps."""
    store = tmp_path / "programs"
    rc1, m1, log1 = _run(tiny, tmp_path, "store1", "ck1", 3, *FSDP, "--program_cache_dir", str(store))
    rc2, m2, log2 = _run(tiny, tmp_path, "store2", "ck2", 3, *FSDP, "--program_cache_dir", str(store))
    assert rc1 == 0 and rc2 == 0, (log1[-2000:], log2[-2000:])
    assert "program store: 0/1 programs installed" in log1 and "program store: exported" in log1, log1[-3000:]
    assert "program store: 1/1 programs installed" in log2, log2[-3000:]
    ref = runs["fsdp"][1]
    for s in range(3):
        assert m1[s]["loss"] == m2[s]["loss"] and _close(m1[s]["loss"], ref[s]["loss"], 1e-5), (s, m1[s], m2[s])
