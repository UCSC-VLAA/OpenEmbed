"""The per-layer remat barrier (``TrainModelConfig.remat_barrier``, ``--remat_barrier``, ``REMAT_BARRIER``; 2026-10-18):
``prevent_cse=True`` on each layer's recompute inside a scanned superblock.

Pinned:
  * off (the default) keeps the fingerprint record every run so far had (no key in ``to_json``) and the scan's per-layer
    remat without a barrier (``text_config.remat_prevent_cse`` False); on records itself and turns the barrier on; the
    layer list without a scan keeps its barrier either way
  * the same math: one GradCache step (2 micro-batches) of the tiny model, text and image geometries, gives the same
    loss, gradient norm and new LoRA with the barrier on as off
  * the barrier is in the program: the lowered step with it on has more optimization barriers than with it off
  * the trainer flag defaults to 0, and the launcher adds ``--remat_barrier 1`` only for REMAT_BARRIER=1
"""
from __future__ import annotations

import os
import re
import sys

import jax
import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import test_train_step as T  # noqa: E402
from models.configuration_qwen3_5 import Qwen35Config  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402


def _ctx(barrier: bool):
    base = Qwen35Config.from_dict(T.TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl="xla_sdpa", gdn_chunk_size=4, lora_rank=4, lora_alpha=4.0,
                             vision_precision="f32", vision_group=2, remat_barrier=barrier)
    qcfg = MT.training_qwen35_config(base, mc)
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg)
    ctx = dict(qcfg=qcfg, mc=mc, frozen_host={"llm": llm, "visual": params["visual"]}, tx=tx, ocfg=ocfg,
               mesh=TS.make_mesh(), state=ST.init_train_state(lora, ocfg, tx))
    ctx["factory"] = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=ctx["mesh"])
    ctx["state"] = T._perturbed_state(ctx)              # LoRA-B non-zero: both adapter matrices get gradients
    return ctx


def _step(ctx, kind):
    g = T.geometry(kind)
    arrays, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=2)
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    st = TS.replicate_tree(ctx["state"], ctx["mesh"])
    hlo = fn.lower(st, frozen, dev).as_text()
    new, m = fn(st, frozen, dev)
    return jax.tree_util.tree_map(np.asarray, new.trainable["lora"]), TS.metrics_to_host(m), hlo


def test_off_keeps_the_record_and_the_scan_without_a_barrier():
    off, on = MT.TrainModelConfig(), MT.TrainModelConfig(remat_barrier=True)
    assert "remat_barrier" not in off.to_json()
    assert on.to_json()["remat_barrier"] is True
    base = Qwen35Config.from_dict(T.TINY_REAL)
    assert MT.training_qwen35_config(base, off).text_config.remat_prevent_cse is False
    assert MT.training_qwen35_config(base, on).text_config.remat_prevent_cse is True
    no_scan = MT.TrainModelConfig(scan_layers=False)
    assert MT.training_qwen35_config(base, no_scan).text_config.remat_prevent_cse is True


@pytest.fixture(scope="module")
def steps():
    out = {}
    for barrier in (False, True):
        ctx = _ctx(barrier)
        out[barrier] = {k: _step(ctx, k) for k in ("t2t", "it2t")}
    return out


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_same_math(steps, kind):
    (lo0, m0, _), (lo1, m1, _) = steps[False][kind], steps[True][kind]
    np.testing.assert_allclose(m1["loss"], m0["loss"], rtol=1e-5)
    np.testing.assert_allclose(m1["grad_norm"], m0["grad_norm"], rtol=1e-4)
    for a, b in zip(jax.tree_util.tree_leaves(lo1), jax.tree_util.tree_leaves(lo0)):
        np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_the_barrier_is_in_the_program(steps, kind):
    count = lambda h: len(re.findall(r"optimization_barrier", h))       # noqa: E731
    assert count(steps[True][kind][2]) > count(steps[False][kind][2])


def test_flag_and_launcher():
    from openembed import trainer as TW
    base = ["--run_id", "t", "--out_dir", "/tmp/remat_barrier_test", "--weights", "/nonexistent",
            "--hf_config", "/nonexistent/config.json"]
    assert TW.build_parser().parse_args(base).remat_barrier == 0
    assert TW.build_parser().parse_args(base + ["--remat_barrier", "1"]).remat_barrier == 1
    sh = open(os.path.join(_REPO, "scripts", "train_multihost.sh")).read()
    assert "REMAT_BARRIER=${REMAT_BARRIER:-0}" in sh
    assert '$([ "$REMAT_BARRIER" = 1 ] && echo --remat_barrier 1)' in sh
    assert "barrier_ab)" in sh
