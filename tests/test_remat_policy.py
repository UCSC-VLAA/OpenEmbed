"""Per-layer remat policy of the training LLM (2026-09-23).

Until 2026-09-23 ``model_tpu._SuperBlock`` hard-coded ``nothing_saveable`` and ``--remat_policy`` did nothing (the
2026-09-21 three-arm "remat policy" comparison ran one program three times). What must hold now:
  * the policy reaches the compiled program: other policies lower to other programs, and saving more residuals
    shows up as more temporary memory in the compiled program;
  * a policy changes only WHAT the backward recomputes, never the result: loss and LoRA gradients equal the
    nothing_saveable ones (single pass and GradCache, text and image bins);
  * unknown names are refused.
"""
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import test_train_step as T  # noqa: E402  (also puts src/ on sys.path)
from openembed import model_tpu as MT  # noqa: E402
from openembed import train_step as TS  # noqa: E402

POLICIES = ("nothing_saveable", "save_mlp", "save_proj", "dots_with_no_batch_dims_saveable")


def _arrays(ctx, kind, n_micro):
    g = T.geometry(kind, n_shards=1)
    arrays, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
    return TS.pad_bins_for_micro(arrays, n_micro, 0) if n_micro > 1 else arrays


def _grads(ctx, arrays, n_micro, state, policy):
    fac = ctx["factory"]
    n_buckets = TS._n_buckets(set(arrays.keys()))
    prec = ctx["mc"].vision_precision
    llm = fac.llm_for(policy)

    @jax.jit
    def fn(st, frozen, batch):
        if n_micro == 1:
            return fac._grads_single_pass(st, frozen, batch, n_buckets, prec, llm)
        return fac._grads_gradcache(st, frozen, batch, n_buckets, prec, n_micro, llm)

    m, _, _, grads = fn(TS.replicate_tree(state, ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                        TS.put_host_batch(arrays, ctx["mesh"]))
    return float(m["loss"]), jax.tree_util.tree_map(np.asarray, grads)


def test_unknown_policy_is_refused():
    with pytest.raises(ValueError, match="remat_policy"):
        MT.TrainModelConfig(remat_policy="save_everything_please")
    ctx = T.make_ctx()
    with pytest.raises(ValueError, match="remat_policy"):
        ctx["factory"].llm_for("bogus")


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_policy_reaches_the_compiled_program(kind):
    ctx = T.make_ctx()
    arrays = _arrays(ctx, kind, 1)
    st = TS.replicate_tree(ctx["state"], ctx["mesh"])
    fz = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    texts, temp = {}, {}
    for pol in ("nothing_saveable", "save_mlp", "save_proj"):
        fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=1, remat_policy=pol)
        low = fn.lower(st, fz, dev)
        texts[pol] = low.as_text()
        temp[pol] = low.compile().memory_analysis().temp_size_in_bytes
    assert len(set(texts.values())) == 3, "a policy did not change the program"
    # more saved residuals -> more live temporaries between the forward and the backward
    assert temp["nothing_saveable"] < temp["save_mlp"] < temp["save_proj"], temp


@pytest.mark.parametrize("kind,n_micro", [("t2t", 1), ("t2t", 2), ("it2t", 1), ("it2t", 2)])
def test_policies_do_not_change_loss_or_gradients(kind, n_micro):
    ctx = T.make_ctx(dtype=jnp.float32)
    state = T._perturbed_state(ctx)
    arrays = _arrays(ctx, kind, n_micro)
    ref_loss, ref = _grads(ctx, arrays, n_micro, state, "nothing_saveable")
    ref_leaves = jax.tree_util.tree_leaves(ref)
    for pol in POLICIES[1:]:
        loss, g = _grads(ctx, arrays, n_micro, state, pol)
        assert loss == pytest.approx(ref_loss, rel=1e-6, abs=1e-7), (pol, loss, ref_loss)
        for a, b in zip(jax.tree_util.tree_leaves(g), ref_leaves):
            scale = max(float(np.max(np.abs(b))), 1e-12)
            assert np.max(np.abs(a - b)) <= 1e-5 * scale, (pol, float(np.max(np.abs(a - b))), scale)


def test_train_step_runs_with_a_saving_policy_in_bf16():
    ctx = T.make_ctx()
    arrays = _arrays(ctx, "it2t", 2)
    fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=2, remat_policy="save_proj")
    new, m = fn(TS.replicate_tree(ctx["state"], ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                TS.put_host_batch(arrays, ctx["mesh"]))
    m = TS.metrics_to_host(m)
    assert np.isfinite(m["loss"]) and m["grads_finite"] and int(m["opt_step"]) == 1
