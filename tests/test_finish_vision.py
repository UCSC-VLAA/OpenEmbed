"""CPU tests for the finishing stage of the clean recipe (2026-10-08): the language model's adapters widened (r -> R) on
top of a stage-1 checkpoint that has adapters in the vision tower, and adapters in the tower that take part in the
forward without being trained (``TrainModelConfig.vision_lora_freeze``).

Pinned:
  * read_init_weights_expanded: a source WITH the tower's adapters gives them back bitwise and widens only the
    language model's (A's first columns and B's first rows are the source's, B's new rows zero); a source WITHOUT
    gives this run's fresh ones (fresh_vision); a source with them cannot feed a run without
  * frozen adapters: the gradient of the language model's adapters equals the one of the trained-adapter program
    (single pass and GradCache), the tower's gradient is exactly zero, two optimizer steps leave them bitwise
    unchanged while the language model's move, and they do shape the forward (zeroing their B changes the loss)
  * the model config records the freeze only when it is on, and refuses it without adapters
"""
from __future__ import annotations

import dataclasses
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402
import test_vision_lora_step as VL  # noqa: E402


def frozen_ctx(**kw):
    """VL.make_ctx with the tower's adapters frozen (same trees, same seeds: only the model config differs)."""
    ctx = VL.make_ctx(**kw)
    mc = dataclasses.replace(ctx["mc"], vision_lora_freeze=True)
    ctx = dict(ctx, mc=mc)
    ctx["factory"] = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=mc, loss_cfg=T.LOSS, ocfg=ctx["ocfg"], tx=ctx["tx"],
                                    mesh=ctx["mesh"], compute_dtype=kw.get("dtype", jnp.float32))
    return ctx


def test_model_config_records_the_freeze_only_when_on():
    mc = MT.TrainModelConfig(vision_lora_rank=4)
    assert "vision_lora_freeze" not in mc.to_json()
    assert mc.to_json() == MT.TrainModelConfig(vision_lora_rank=4, vision_lora_freeze=False).to_json()
    assert MT.TrainModelConfig(vision_lora_rank=4, vision_lora_freeze=True).to_json()["vision_lora_freeze"] is True
    assert "vision_lora_freeze" not in MT.TrainModelConfig().to_json()
    with pytest.raises(ValueError, match="vision_lora_freeze"):
        MT.TrainModelConfig(vision_lora_freeze=True)


@pytest.mark.parametrize("n_micro", [1, 2])
def test_frozen_adapters_give_the_llm_the_same_gradient_and_the_tower_none(n_micro):
    train, frz = VL.make_ctx(dtype=jnp.float32), frozen_ctx(dtype=jnp.float32)
    assert frz["factory"].vision_lora_freeze and not train["factory"].vision_lora_freeze
    g = T.geometry("it2t")
    arrays, _ = MT.prepare_host_batch(T.host_batch("it2t", g), g, vision_config=train["qcfg"].vision_config)
    if n_micro > 1:
        arrays = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
    state = train["state"]
    _, ok_t, _, g_t = VL.grads(train, arrays, n_micro, state, "f32")
    _, ok_f, _, g_f = VL.grads(frz, arrays, n_micro, state, "f32")
    assert ok_t and ok_f
    assert jax.tree_util.tree_structure(g_t) == jax.tree_util.tree_structure(g_f)
    for (p, a), (_, b) in zip(LO.tree_paths(g_t["lora"]["blocks"]), LO.tree_paths(g_f["lora"]["blocks"])):
        np.testing.assert_allclose(b, a, rtol=2e-4, atol=1e-6, err_msg="/".join(p))
    np.testing.assert_allclose(g_f["log_logit_scale"], g_t["log_logit_scale"], rtol=2e-4, atol=1e-7)
    assert max(float(np.abs(x).max()) for x in jax.tree_util.tree_leaves(g_t["lora"]["visual"])) > 0
    assert all(float(np.abs(x).max()) == 0.0 for x in jax.tree_util.tree_leaves(g_f["lora"]["visual"]))


def test_frozen_adapters_stay_bitwise_and_shape_the_forward():
    ctx = frozen_ctx(dtype=jnp.float32)
    before = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable)
    after, m = VL.two_steps(ctx, "it2t")
    assert np.isfinite(m["loss"]) and bool(m["grads_finite"]) and m["lr"] > 0
    assert float(m["grad_norm_vision_lora"]) == 0.0 and float(m["vision_lora_update_norm"]) == 0.0
    got, want = dict(LO.tree_paths(after["lora"]["visual"])), dict(LO.tree_paths(before["lora"]["visual"]))
    assert set(got) == set(want) and all(np.array_equal(got[p], want[p]) for p in want)
    assert any(not np.array_equal(a, b) for (_, a), (_, b) in zip(LO.tree_paths(after["lora"]["blocks"]),
                                                                   LO.tree_paths(before["lora"]["blocks"])))
    # the adapters are in the forward: the same step with their B zeroed sees another loss
    g = T.geometry("it2t")
    batch = T.host_batch("it2t", g)
    _, m1, _, _ = T.run_step(ctx, g, batch)
    zeroed = jax.tree_util.tree_map_with_path(
        lambda p, x: np.zeros_like(x) if str(getattr(p[-1], "key", p[-1])) == "lora_B" else np.asarray(x),
        before["lora"]["visual"])
    st0 = ctx["state"].replace(trainable=dict(before, lora=dict(before["lora"], visual=zeroed)))
    _, m0, _, _ = T.run_step(ctx, g, batch, state=st0)
    assert abs(float(m1["loss"]) - float(m0["loss"])) > 1e-6


def _save(state, path, fingerprint):
    from openembed.checkpointing import CheckpointIO
    io = CheckpointIO(path, max_to_keep=2)
    io.save(jax.tree_util.tree_map(np.asarray, state), pairs_seen=16, loader_state=None, fingerprint=fingerprint,
            extra={"run_id": os.path.basename(path)})
    io.close()


def _wider_lora(ctx, rank, visual):
    """This run's fresh adapters at ``rank`` for the language model, with ``visual`` as the tower's (or none)."""
    mc = dataclasses.replace(ctx["mc"], lora_rank=rank, lora_alpha=float(rank))
    from models.configuration_qwen3_5 import Qwen35Config
    qcfg = MT.training_qwen35_config(Qwen35Config.from_dict(T.TINY_REAL), mc)
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(11), scan_layers=True)
    return dict(lora, visual=visual) if visual is not None else lora


def test_expanded_read_keeps_the_towers_adapters_and_widens_the_llms(tmp_path):
    from openembed.checkpointing import read_init_weights_expanded
    src_ctx = VL.make_ctx(dtype=jnp.float32)
    g = T.geometry("it2t")
    s1, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=0))
    s2, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=1), state=s1)
    s2 = jax.tree_util.tree_map(np.asarray, s2)
    src = str(tmp_path / "stage1_with_tower")
    _save(s2, src, {"lora": {"rank": 4, "vision": {"rank": VL.VRANK}}})
    fresh_visual = LO.init_vision_lora_params(src_ctx["qcfg"].vision_config, jax.random.PRNGKey(99), rank=VL.VRANK,
                                              alpha=2.0 * VL.VRANK, init_scale=0.2)
    own = _wider_lora(src_ctx, 8, fresh_visual)
    trainable, meta, step, fresh = read_init_weights_expanded(src, src_ctx["state"], own)
    assert not fresh and step == 2 and meta["run_id"] == "stage1_with_tower"
    got, want = dict(LO.tree_paths(trainable["lora"]["visual"])), dict(LO.tree_paths(s2.trainable["lora"]["visual"]))
    assert set(got) == set(want) and all(np.array_equal(got[p], want[p]) for p in want)
    src_llm = dict(LO.tree_paths(s2.trainable["lora"]["blocks"]))
    for p, a in LO.tree_paths(trainable["lora"]["blocks"]):
        s = src_llm[p]
        if p[-1] == "lora_A":
            assert a.shape[-1] >= s.shape[-1] and np.array_equal(a[..., :s.shape[-1]], s)
        else:
            assert np.array_equal(a[..., :s.shape[-2], :], s) and not np.any(a[..., s.shape[-2]:, :])
    assert np.array_equal(trainable["log_logit_scale"], s2.trainable["log_logit_scale"])
    # a source WITHOUT the tower's adapters: this run's fresh ones are attached
    plain = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    p1, _, _, _ = T.run_step(plain, g, T.host_batch("it2t", g, step=0))
    src2 = str(tmp_path / "stage1_frozen_tower")
    _save(p1, src2, {"lora": {"rank": 4}})
    tr2, _, _, fresh2 = read_init_weights_expanded(src2, plain["state"], own)
    assert fresh2
    want = dict(LO.tree_paths(fresh_visual))          # compare by path: tree_map re-sorts dict keys
    got = dict(LO.tree_paths(tr2["lora"]["visual"]))
    assert set(got) == set(want) and all(np.array_equal(got[p], np.asarray(want[p])) for p in want)
    # a source with them cannot feed a run without
    with pytest.raises(ValueError, match="vision tower"):
        read_init_weights_expanded(src, src_ctx["state"], _wider_lora(src_ctx, 8, None))


def test_frozen_adapters_never_trace_the_towers_jvp(monkeypatch):
    """The production tower attention (vflash2) is a Pallas kernel without a JVP rule. Every tower block is wrapped here
    in a function whose JVP raises: the gradient of a run with frozen adapters must not trace the tower's JVP, in
    the single-pass program (inside the differentiated loss; the TPU pre-flight of 2026-10-08 failed there with
    NotImplementedError) or in GradCache; the tower's gradient is zero and the language model's is not."""
    @jax.custom_jvp
    def no_jvp(x):
        return x

    @no_jvp.defjvp
    def _no_jvp_rule(primals, tangents):
        raise NotImplementedError("the tower's JVP was traced")

    orig = MT._vision_block
    monkeypatch.setattr(MT, "_vision_block", lambda *a, **k: no_jvp(orig(*a, **k)))
    ctx = frozen_ctx(dtype=jnp.float32)
    g = T.geometry("it2t")
    arrays, _ = MT.prepare_host_batch(T.host_batch("it2t", g), g, vision_config=ctx["qcfg"].vision_config)
    for n_micro in (1, 2):
        arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044) if n_micro > 1 else arrays
        _, ok, _, got = VL.grads(ctx, arr, n_micro, ctx["state"], "f32")
        assert ok
        assert all(float(np.abs(x).max()) == 0.0 for x in jax.tree_util.tree_leaves(got["lora"]["visual"]))
        assert max(float(np.abs(x).max()) for x in jax.tree_util.tree_leaves(got["lora"]["blocks"])) > 0
