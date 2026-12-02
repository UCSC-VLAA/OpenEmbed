"""CPU tests for per-task-group temperatures (2026-10-19, --logit_scale_groups).

Pinned: with every group's entry equal to the scalar, the loss and the LoRA gradient equal the scalar run's and only the
batch's group receives the scale gradient (equal to the scalar's); GradCache equals the single pass; the jitted train step
updates only that group's entry and reports its scale; init_train_state shapes; trainer.scale_group_of's rule.
"""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402


def _ctx_and_arrays(kind="t2t"):
    import test_train_step as T
    from openembed import model_tpu as MT
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry(kind)
    arrays = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)[0]
    return ctx, arrays


def _vector_state(ctx, state, n=4):
    from openembed import state as ST
    st = jax.tree_util.tree_map(np.asarray, state)
    s0 = float(np.asarray(st.trainable["log_logit_scale"]))
    trainable = dict(st.trainable, log_logit_scale=np.full((n,), s0, np.float32))
    return ST.OpenEmbedTrainState(step=st.step, trainable=trainable, opt_state=ctx["tx"].init(trainable), hparams=st.hparams)


def _flat(g):
    return np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(g["lora"])]).astype(np.float64)


def test_vector_scale_equals_scalar_and_only_the_group_learns():
    import test_train_step as T
    from openembed import train_step as TS
    ctx, arrays = _ctx_and_arrays()
    state = T._perturbed_state(ctx)
    m0, _, _, g0 = T._grads_for(ctx, arrays, 1, state)
    vstate = _vector_state(ctx, state)
    arr = dict(arrays, **{TS.SCALE_GROUP_KEY: np.full((1,), 2, np.int32)})
    m1, _, _, g1 = T._grads_for(ctx, arr, 1, vstate)
    assert abs(m1["loss"] - m0["loss"]) <= 1e-6 * abs(m0["loss"])
    np.testing.assert_allclose(_flat(g1), _flat(g0), rtol=1e-5, atol=1e-8)
    gs = np.asarray(g1["log_logit_scale"])
    assert gs.shape == (4,) and gs[0] == gs[1] == gs[3] == 0.0
    np.testing.assert_allclose(gs[2], np.asarray(g0["log_logit_scale"]), rtol=1e-5)
    for n_micro in (2, 3):                                   # GradCache equals the single pass with the vector scale
        m2, _, _, g2 = T._grads_for(ctx, TS.pad_bins_for_micro(arr, n_micro, pad_id=248044), n_micro, vstate)
        assert abs(m2["loss"] - m1["loss"]) <= 1e-5 * abs(m1["loss"])
        gs2 = np.asarray(g2["log_logit_scale"])
        assert gs2[0] == gs2[1] == gs2[3] == 0.0
        np.testing.assert_allclose(gs2[2], gs[2], rtol=1e-4)


def test_train_step_updates_only_the_batch_group():
    import test_train_step as T
    from openembed import train_step as TS
    ctx, arrays = _ctx_and_arrays()
    vstate = _vector_state(ctx, T._perturbed_state(ctx))
    arr = dict(arrays, **{TS.SCALE_GROUP_KEY: np.full((1,), 1, np.int32)})
    fn = ctx["factory"].train_step(TS.host_batch_signature(arr), arr.keys())
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    new = TS.replicate_tree(vstate, ctx["mesh"])
    for _ in range(2):                                       # step 0 has LR 0 (one warmup step): take two
        new, m = fn(new, frozen, TS.put_host_batch(arr, ctx["mesh"]))
    m = TS.metrics_to_host(m)
    before = np.asarray(vstate.trainable["log_logit_scale"])
    after = np.asarray(new.trainable["log_logit_scale"])
    assert after[1] != before[1] and np.array_equal(after[[0, 2, 3]], before[[0, 2, 3]])
    assert m["task_group"] == 1 and len(m["logit_scale_groups"]) == 4
    assert abs(m["logit_scale"] - float(np.exp(after[1]))) <= 1e-5 * m["logit_scale"]


def test_init_state_shapes_and_group_rule():
    from openembed import state as ST
    from openembed.trainer import scale_group_of
    ocfg = ST.OptimConfig(peak_lr=1e-3, warmup_frac=0.0, total_steps=10)
    tx = ST.make_optimizer(ocfg)
    lora = {"a": np.zeros((2, 2), np.float32)}
    assert np.asarray(ST.init_train_state(lora, ocfg, tx).trainable["log_logit_scale"]).shape == ()
    v = ST.init_train_state(lora, ocfg, tx, n_scale_groups=4).trainable["log_logit_scale"]
    assert np.asarray(v).shape == (4,) and np.allclose(np.asarray(v), ocfg.log_logit_scale_init)
    lp = {"c_is_label_pool": np.array([False, True, False])}
    none = {"c_is_label_pool": np.zeros(3, bool)}
    assert scale_group_of("it2t_s", lp) == 0
    assert scale_group_of("t2i_neg_doc", none) == 1 and scale_group_of("it2t_doc", none) == 1
    assert scale_group_of("t2t", none) == 2 and scale_group_of("t2t_s__b256", none) == 2
    assert scale_group_of("it2i_large", none) == 3 and scale_group_of("t2i_s", none) == 3
