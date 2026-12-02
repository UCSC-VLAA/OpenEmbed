"""TPU regression tests for the packing deviation (GDN conv miscompile at row positions 688 / 1376 of 2,048-token rows).

Run ON A TPU HOST (single-host isolation env) with real weights:
    OPENEMBED_TPU_PARAMS=~/openembed_train/models/WeMM-Embedding-2B-flax/params.msgpack \
    OPENEMBED_TPU_CONFIG=~/openembed_train/models/WeMM-Embedding-2B/config.json  pytest -q tests/test_tpu_numerics.py
Skipped when the default JAX device is not a TPU or the weights are not given. Each test compares a TPU program with the
same program on the host CPU (subprocess, JAX_PLATFORMS=cpu; 4 virtual devices for the sharded train forward):
  * reference module (24 layers, all hidden states) on 4 rows: hidden states after layers 0 and 3 and the final norm agree
    at every live position (rel <= 1e-3; the deviation was 0.2-0.4 from position 688);
  * production TRAIN forward (sharded vision + LLM + readout, LoRA B=0): every document's <embedding> of the packing-gate
    batch and of dense 8 x 2048 text / 8 x 4096 image+text batches agrees (cos >= 0.99999; was 0.98 - 0.998).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_TOOLS = os.path.join(_REPO, "src", "openembed", "tools")
PARAMS = os.path.expanduser(os.environ.get("OPENEMBED_TPU_PARAMS", ""))
CONFIG = os.path.expanduser(os.environ.get("OPENEMBED_TPU_CONFIG", ""))


def _on_tpu() -> bool:
    try:
        import jax
        return "TPU" in str(jax.devices()[0])
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(not (PARAMS and CONFIG and os.path.exists(PARAMS) and _on_tpu()),
                                reason="needs a TPU host and OPENEMBED_TPU_PARAMS / OPENEMBED_TPU_CONFIG")


def _cpu_env():
    env = dict(os.environ, JAX_PLATFORMS="cpu")
    for k in ("TPU_PROCESS_BOUNDS", "TPU_CHIPS_PER_PROCESS_BOUNDS", "TPU_VISIBLE_DEVICES"):
        env.pop(k, None)
    return env


def _run(args, env=None):
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True, env=env, cwd=_REPO)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-4000:]
    return r.stdout


def test_reference_module_hidden_states_match_cpu(tmp_path):
    tpu, cpu, cmp = (str(tmp_path / f) for f in ("tpu.npz", "cpu.npz", "cmp.json"))
    tool = os.path.join(_TOOLS, "tpu_cpu_crosscheck.py")
    _run([tool, "dump", "--params", PARAMS, "--config", CONFIG, "--out", tpu])
    _run([tool, "dump", "--params", PARAMS, "--config", CONFIG, "--out", cpu], env=_cpu_env())
    _run([tool, "compare", "--a", tpu, "--b", cpu, "--out", cmp], env=_cpu_env())
    rep = json.load(open(cmp))
    assert "TPU" in rep["a"] and "CPU" in rep["b"]
    worst = {k: v["max_rel"] for k, v in rep["tensors"].items()}
    assert all(v["n_bad"] == 0 for v in rep["tensors"].values()), worst


def test_train_forward_embeddings_match_cpu(tmp_path):
    tpu, cpu, cmp = (str(tmp_path / f) for f in ("xtpu.npz", "xcpu.npz", "xcmp.json"))
    tool = os.path.join(_TOOLS, "train_xplat_check.py")
    _run([tool, "dump", "--params", PARAMS, "--config", CONFIG, "--out", tpu])
    _run([tool, "dump", "--params", PARAMS, "--config", CONFIG, "--out", cpu, "--cpu_devices"], env=_cpu_env())
    _run([tool, "compare", "--a", tpu, "--b", cpu, "--out", cmp], env=_cpu_env())
    rep = json.load(open(cmp))
    mins = {k: v["min_cos"] for k, v in rep["layouts"].items()}
    assert set(mins) == {"gate", "t2t_dense", "it2t_dense"}, mins
    assert all(v >= 0.99999 for v in mins.values()), rep["layouts"]
