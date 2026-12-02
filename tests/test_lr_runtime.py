"""The LR schedule as a RUNTIME input (2026-09-23, openembed.state).

Before: ``optax.adamw(make_lr_schedule(cfg))`` closed over warmup / total steps / peak / end LR as Python constants, so
the compiled train step changed with the run length and the persistent compilation cache could not be shared across
runs. Now the numbers ride in ``OpenEmbedTrainState.hparams`` and ``lr_at`` evaluates the same schedule from them. What must
hold, and is checked here against the pre-change optimizer kept verbatim below:
  * ``lr_at`` == optax's schedule BIT FOR BIT at every step when both are compiled alike (warmup, cosine, join, tail);
  * the optimizer-state layout is unchanged (checkpoints written before the change restore leaf for leaf);
  * one update agrees with the old optimizer's to 1e-6 of the tensor scale (mostly bit-identical; last-bit LR
    differences come from XLA rewriting the old program's constants), moments exactly, over warmup + decay;
  * the lowered program is the SAME for different total steps / warmup / peak / end LR / logit-scale multiplier.
"""
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

from openembed import state as ST  # noqa: E402
from openembed.losses import project_log_logit_scale  # noqa: E402

@pytest.fixture(autouse=True)
def _float32_as_in_training():
    """Training runs with jax_enable_x64 OFF, and so must this comparison: tests/test_losses.py turns x64 on for
    the whole pytest session at import, which would make optax's Python-float constants float64 here."""
    from jax.experimental import disable_x64
    with disable_x64():
        yield


CONFIGS = [
    ST.OptimConfig(peak_lr=3e-5, warmup_frac=0.10, total_steps=2000),                   # production shape
    ST.OptimConfig(peak_lr=3e-5, warmup_frac=0.10, total_steps=84, min_lr=1e-6),        # min LR > 0 (alpha != 0)
    ST.OptimConfig(peak_lr=1e-3, warmup_frac=0.0, total_steps=10, logit_scale_lr_mult=5.0),
    ST.OptimConfig(peak_lr=7e-4, warmup_frac=0.5, total_steps=37, min_lr=3e-5, logit_scale_lr_mult=10.0),
]


def legacy_optimizer(cfg: ST.OptimConfig) -> optax.GradientTransformation:
    """make_optimizer as it was before 2026-09-23 (schedules as optax closures)."""
    lora_tx = optax.adamw(ST.make_lr_schedule(cfg), b1=cfg.b1, b2=cfg.b2, eps=cfg.eps, weight_decay=cfg.weight_decay,
                          mask=lambda p: jax.tree_util.tree_map(lambda x: x.ndim >= 2, p))
    scale_tx = optax.adam(ST.make_lr_schedule(cfg, cfg.logit_scale_lr_mult), b1=cfg.b1, b2=cfg.b2, eps=cfg.eps)
    parts = [optax.clip_by_global_norm(cfg.grad_clip)] if cfg.grad_clip and cfg.grad_clip > 0 else []
    parts.append(optax.multi_transform({"lora": lora_tx, "scale": scale_tx}, ST.trainable_labels))
    return optax.chain(*parts)


def legacy_update(trainable, opt_state, grads, tx, cfg):
    updates, opt_state = tx.update(grads, opt_state, trainable)
    new = dict(optax.apply_updates(trainable, updates))
    new["log_logit_scale"] = project_log_logit_scale(new["log_logit_scale"], cfg.log_logit_scale_min,
                                                     cfg.log_logit_scale_max)
    return new, opt_state


def small_trainable(seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 3)
    return {"lora": {"q": {"lora_A": jax.random.normal(k[0], (8, 4), jnp.float32) * 0.1,
                           "lora_B": jax.random.normal(k[1], (4, 8), jnp.float32) * 0.1},
                     "gate": {"bias": jax.random.normal(k[2], (8,), jnp.float32) * 0.1}},     # 1-D: no weight decay
            "log_logit_scale": jnp.asarray(ST.LOG_LOGIT_SCALE_INIT, jnp.float32)}


def bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"T{c.total_steps}_w{c.warmup_frac}_min{c.min_lr}")
def test_lr_at_is_optax_schedule_bit_for_bit(cfg):
    hp = ST.schedule_hparams(cfg)
    steps = jnp.arange(0, cfg.total_steps + 12, dtype=jnp.int32)
    for name, mult in (("lora", 1.0), ("scale", cfg.logit_scale_lr_mult)):
        ref = jax.jit(jax.vmap(ST.make_lr_schedule(cfg, mult)))(steps)
        got = jax.jit(jax.vmap(lambda c: ST.lr_at(c, hp, name)))(steps)
        np.testing.assert_array_equal(bits(got), bits(ref), err_msg=f"{name}")
        for c in (0, cfg.warmup_steps - 1, cfg.warmup_steps, cfg.total_steps - 1, cfg.total_steps + 3):   # scalar path
            c = max(c, 0)
            a = jax.jit(ST.make_lr_schedule(cfg, mult))(jnp.int32(c))
            b = jax.jit(lambda x: ST.lr_at(x, hp, name))(jnp.int32(c))
            assert bits(a) == bits(b), (name, c, float(a), float(b))


@pytest.mark.parametrize("cfg", CONFIGS[:2], ids=["prod", "min_lr"])
def test_optimizer_state_layout_is_unchanged(cfg):
    tr = small_trainable()
    old, new = legacy_optimizer(cfg).init(tr), ST.make_optimizer(cfg).init(tr)
    assert jax.tree_util.tree_structure(old) == jax.tree_util.tree_structure(new)
    for a, b in zip(jax.tree_util.tree_leaves(old), jax.tree_util.tree_leaves(new)):
        assert (np.shape(a), np.asarray(a).dtype) == (np.shape(b), np.asarray(b).dtype)


@pytest.mark.parametrize("cfg", [ST.OptimConfig(peak_lr=3e-5, warmup_frac=0.1, total_steps=200),
                                 ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.2, total_steps=60, weight_decay=0.1,
                                                grad_clip=1.0, min_lr=1e-3)], ids=["prod", "wd_clip"])
def test_updates_match_the_legacy_optimizer(cfg):
    """One update per step from the SAME state, new program vs old program. Same formula, but the old program had the
    schedule's numbers as constants, which XLA rewrites (e.g. x / warmup -> x * (1 / warmup)); with runtime values it
    divides. So the LR can differ in the last bits (measured at 2000 steps: 1946 / 2003 steps bit-identical, <= 11 ulp,
    LR within 1.2e-7 of the peak) -- far below the bf16 noise of the step. Checked here: most steps are bit-identical,
    every step's parameters agree to 1e-6 of the tensor's scale, the optimizer moments exactly."""
    tr = small_trainable(1)
    tx_old, tx_new = legacy_optimizer(cfg), ST.make_optimizer(cfg)
    st = ST.init_train_state(tr["lora"], cfg, tx_new)
    step_new = jax.jit(lambda s, g: ST.apply_update(s, g, tx_new, cfg))
    step_old = jax.jit(lambda t, o, g: legacy_update(t, o, g, tx_old, cfg))
    key = jax.random.PRNGKey(7)
    exact = 0
    n = cfg.total_steps + 3                                     # warmup, cosine, and past the end
    for i in range(n):
        key, sub = jax.random.split(key)
        scale = 5.0 if i % 3 == 0 else 0.05                     # some steps trip the global-norm clip
        grads = jax.tree_util.tree_map(lambda x: jax.random.normal(sub, x.shape, x.dtype) * scale, st.trainable)
        new_st, info = step_new(st, grads)
        old_tr, old_opt = step_old(st.trainable, st.opt_state, grads)
        same = True
        for a, b in zip(jax.tree_util.tree_leaves(new_st.trainable), jax.tree_util.tree_leaves(old_tr)):
            a, b = np.asarray(a), np.asarray(b)
            same &= bool(np.array_equal(bits(a), bits(b)))
            assert np.max(np.abs(a - b)) <= 1e-6 * max(float(np.max(np.abs(b))), 1e-12), i
        for a, b in zip(jax.tree_util.tree_leaves(new_st.opt_state), jax.tree_util.tree_leaves(old_opt)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))           # moments do not see the LR
        ref = float(jax.jit(ST.make_lr_schedule(cfg))(jnp.int32(i)))
        assert abs(float(info["lr"]) - ref) <= 1e-6 * cfg.peak_lr, (i, float(info["lr"]), ref)
        exact += same
        st = new_st
    assert exact >= 0.5 * n, (exact, n)


def test_program_does_not_depend_on_run_length_or_lr():
    base = dict(b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.01, grad_clip=1.0)
    a = ST.OptimConfig(peak_lr=3e-5, warmup_frac=0.10, total_steps=84, **base)
    b = ST.OptimConfig(peak_lr=1e-4, warmup_frac=0.05, total_steps=150, min_lr=1e-6, logit_scale_lr_mult=5.0, **base)
    texts = []
    for cfg in (a, b):
        tx = ST.make_optimizer(cfg)
        st = ST.init_train_state(small_trainable()["lora"], cfg, tx)
        g = jax.tree_util.tree_map(jnp.ones_like, st.trainable)
        texts.append(jax.jit(lambda s, g_, tx=tx, cfg=cfg: ST.apply_update(s, g_, tx, cfg)).lower(st, g).as_text())
    assert texts[0] == texts[1]
    # and the old optimizer did depend on it (the reason for the change)
    olds = []
    for cfg in (a, b):
        tx = legacy_optimizer(cfg)
        tr = small_trainable()
        olds.append(jax.jit(lambda t, o, g_, tx=tx, cfg=cfg: legacy_update(t, o, g_, tx, cfg))
                    .lower(tr, tx.init(tr), jax.tree_util.tree_map(jnp.ones_like, tr)).as_text())
    assert olds[0] != olds[1]


def test_logit_scale_upper_bound_is_configurable():
    """2026-10-02: the scale sat at the default bound 50 (tau 0.02) since round 1; a higher bound lets it grow."""
    import math
    lora = small_trainable()["lora"]
    grads = {"lora": jax.tree_util.tree_map(jnp.zeros_like, lora),
             "log_logit_scale": jnp.asarray(-1.0, jnp.float32)}       # pushes the scale up
    out = {}
    for bound in (50.0, 100.0):
        cfg = ST.OptimConfig(peak_lr=1e-2, warmup_frac=0.0, total_steps=10, logit_scale_lr_mult=10.0,
                             log_logit_scale_init=math.log(50.0), log_logit_scale_max=math.log(bound))
        tx = ST.make_optimizer(cfg)
        state = ST.init_train_state(lora, cfg, tx)
        for _ in range(3):
            state, _info = ST.apply_update(state, grads, tx, cfg)
        out[bound] = float(np.exp(np.asarray(state.trainable["log_logit_scale"])))
    assert out[50.0] == pytest.approx(50.0, rel=1e-6)                 # clamped at the default bound
    assert 50.0 < out[100.0] <= 100.0 + 1e-3
