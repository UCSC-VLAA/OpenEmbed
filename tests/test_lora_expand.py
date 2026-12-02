"""CPU tests for widening a LoRA checkpoint to a larger rank (--init_from_expand_lora, 2026-10-02).

Pinned:
  * expand_lora_rank keeps A_src @ B_src exactly (A's new columns fresh, B's new rows zero) and refuses shapes that
    cannot widen
  * lora_expansion_problems accepts r4/alpha 4 -> r8/alpha 8 and names every reason it cannot (scale, rank, targets)
  * end to end: a rank-4 checkpoint read into a rank-8 run gives the SAME loss on the same batch (step 0 = the source
    model), and the run then trains
"""
from __future__ import annotations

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
import test_train_step as T  # noqa: E402

rng = np.random.default_rng(0)


def _tree(rank, lead=(3,), in_dim=6, out_dim=5, b_zero=False):
    return {"blocks": {"layer_0": {"mlp": {"up_proj": {
        "lora_A": rng.standard_normal(lead + (in_dim, rank)).astype(np.float32),
        "lora_B": (np.zeros if b_zero else (lambda s, d: rng.standard_normal(s).astype(d)))(lead + (rank, out_dim),
                                                                                         np.float32)}}}}}


def test_expand_keeps_the_product_exactly():
    src, fresh = _tree(4), _tree(8, b_zero=True)
    out = LO.expand_lora_rank(src, fresh)
    s = src["blocks"]["layer_0"]["mlp"]["up_proj"]
    f = fresh["blocks"]["layer_0"]["mlp"]["up_proj"]
    o = out["blocks"]["layer_0"]["mlp"]["up_proj"]
    assert o["lora_A"].shape == (3, 6, 8) and o["lora_B"].shape == (3, 8, 5)
    assert np.array_equal(o["lora_A"][..., :4], s["lora_A"]) and np.array_equal(o["lora_A"][..., 4:], f["lora_A"][..., 4:])
    assert np.array_equal(o["lora_B"][..., :4, :], s["lora_B"]) and not np.any(o["lora_B"][..., 4:, :])
    assert np.allclose(o["lora_A"] @ o["lora_B"], s["lora_A"] @ s["lora_B"], rtol=1e-6, atol=1e-6)


def test_expand_copies_an_unchanged_rank_and_refuses_bad_shapes():
    src = _tree(4)
    out = LO.expand_lora_rank(src, _tree(4, b_zero=True))
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(LO.tree_paths(out), LO.tree_paths(src)))
    with pytest.raises(ValueError, match="cannot widen"):
        LO.expand_lora_rank(_tree(8), _tree(4, b_zero=True))            # narrowing
    with pytest.raises(ValueError, match="cannot widen"):
        LO.expand_lora_rank(_tree(4, in_dim=7), _tree(8, b_zero=True))  # another module shape
    other = {"blocks": {"layer_0": {"mlp": {"down_proj": _tree(8)["blocks"]["layer_0"]["mlp"]["up_proj"]}}}}
    with pytest.raises(ValueError, match="other modules"):
        LO.expand_lora_rank(_tree(4), other)


def test_expansion_problems():
    src = {"rank": 64, "alpha": 64.0, "targets": ["q_proj", "up_proj"], "init_scale": 0.01, "rank_table": [1]}
    own = {"rank": 256, "alpha": 256.0, "targets": ("q_proj", "up_proj"), "init_scale": 0.01, "rank_table": [2]}
    assert LO.lora_expansion_problems(src, own) == []
    assert any("scale" in p for p in LO.lora_expansion_problems(src, dict(own, alpha=64.0)))
    assert any("exceeds" in p for p in LO.lora_expansion_problems(own, src))
    assert any("targets" in p for p in LO.lora_expansion_problems(src, dict(own, targets=["q_proj"])))
    assert any("init_scale" in p for p in LO.lora_expansion_problems(src, dict(own, init_scale=0.02)))
    # 2026-10-08: the tower's adapters are not widened: a run with them may start from a source without (fresh ones),
    # the same ones pass through, other ones or a source with them feeding a run without are refused
    vis = {"rank": 4, "alpha": 2.0, "blocks": [0, 1], "targets": ["attn/qkv"]}
    assert LO.lora_expansion_problems(src, dict(own, vision=vis)) == []
    assert LO.lora_expansion_problems(dict(src, vision=vis), dict(own, vision=vis)) == []
    assert any("vision rank" in p for p in LO.lora_expansion_problems(dict(src, vision=vis),
                                                                        dict(own, vision=dict(vis, rank=8))))
    assert any("vision alpha" in p for p in LO.lora_expansion_problems(dict(src, vision=vis),
                                                                         dict(own, vision=dict(vis, alpha=8.0))))
    assert any("has none" in p for p in LO.lora_expansion_problems(dict(src, vision=vis), own))


def test_a_rank4_checkpoint_widened_to_rank8_gives_the_same_loss(tmp_path):
    from openembed.checkpointing import CheckpointIO, read_init_weights_expanded

    src_ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry("it2t")
    s1, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=0))
    s2, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=1), state=s1)
    s2 = jax.tree_util.tree_map(np.asarray, s2)
    assert any(np.any(b) for p, b in LO.tree_paths(s2.trainable["lora"]) if p[-1] == "lora_B")   # a trained adapter
    src = str(tmp_path / "rank4")
    io = CheckpointIO(src, max_to_keep=3)
    io.save(s2, pairs_seen=16, loader_state=None, fingerprint={"lora": {"rank": 4, "alpha": 4.0}},
            extra={"run_id": "rank4"})
    io.close()

    own_ctx = T.make_ctx(lora_rank=8, dtype=jnp.float32)              # alpha 8: the same scale 1
    own = own_ctx["state"]
    trainable, meta, step, fresh_vision = read_init_weights_expanded(src, src_ctx["state"], own.trainable["lora"])
    assert not fresh_vision
    assert step == 2 and meta["run_id"] == "rank4"
    assert jax.tree_util.tree_structure(trainable) == jax.tree_util.tree_structure(
        jax.tree_util.tree_map(np.asarray, own.trainable))
    assert np.array_equal(trainable["log_logit_scale"], np.asarray(s2.trainable["log_logit_scale"]))
    widened = [p for (p, a), (_, b) in zip(LO.tree_paths(trainable["lora"]), LO.tree_paths(s2.trainable["lora"]))
               if a.shape != b.shape]
    assert widened, "the tiny config must have modules whose rank grows from 4 to 8"

    batch = T.host_batch("it2t", g, step=2)
    _, m_src, _, _ = T.run_step(src_ctx, g, batch, state=s2)
    st = own.replace(trainable=trainable)
    st, m_own, _, _ = T.run_step(own_ctx, g, batch, state=st)
    assert np.isclose(float(m_own["loss"]), float(m_src["loss"]), rtol=1e-5, atol=1e-6), (m_own["loss"], m_src["loss"])
    st = jax.tree_util.tree_map(np.asarray, st)
    st, m2, _, _ = T.run_step(own_ctx, g, T.host_batch("it2t", g, step=3), state=st)
    assert np.isfinite(float(m2["loss"]))
    moved = [p for p, b in LO.tree_paths(jax.tree_util.tree_map(np.asarray, st.trainable["lora"]))
             if p[-1] == "lora_B" and b.shape[-2] == 8 and np.any(b[..., 4:, :])]
    assert moved, "B's new rows must start learning"
