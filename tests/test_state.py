"""CPU tests for src/openembed/state.py (dtype policy, optimizer, train state) - the historical bug #1 regressions.

Pinned: frozen policy keeps bf16 and the checkpoint's F32 leaves, casts any other float to bf16, never upcasts;
trainable leaves and Adam moments are float32; a 1e-5 Adam step on a 0.01-magnitude float32 weight changes it
(and the same step on a bf16 master weight is lost - the bug the new stack fixes); weight decay touches LoRA matrices
only; the logit scale gets 10x the LR, no weight decay, and is projected into [ln 10, ln 50]; warmup + cosine;
gradient clipping by global norm over all trainables; apply_update reports the LoRA update ratio.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
if os.path.join(_REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import optax  # noqa: E402

from openembed import state as ST  # noqa: E402


def small_lora():
    return {"layers_0": {"mlp": {"up_proj": {"lora_A": jnp.full((4, 2), 0.01, jnp.float32),
                                             "lora_B": jnp.zeros((2, 3), jnp.float32)}}}}


def test_frozen_dtype_policy():
    tree = {"layers_0": {"linear_attn": {"A_log": np.ones(4, np.float32), "norm": {"weight": np.ones(4, np.float32)},
                                         "dt_bias": np.ones(4, np.float32),
                                         "in_proj_z": {"kernel": np.ones((2, 2), jnp.bfloat16)}}},
            "embed_tokens": {"embedding": np.ones((3, 2), np.float32)}, "ids": np.arange(3)}
    stats = {}
    out = ST.frozen_dtype_policy(tree, stats=stats)
    la = out["layers_0"]["linear_attn"]
    assert la["A_log"].dtype == np.float32 and la["norm"]["weight"].dtype == np.float32
    assert np.dtype(la["dt_bias"].dtype).name == "bfloat16"            # stored F32 elsewhere -> bf16
    assert np.dtype(la["in_proj_z"]["kernel"].dtype).name == "bfloat16"
    assert np.dtype(out["embed_tokens"]["embedding"].dtype).name == "bfloat16"
    assert out["ids"].dtype.kind == "i"
    assert stats == {"bf16": 1, "f32_kept": 2, "cast_to_bf16": 2, "other": 1}


def test_train_state_float32_everywhere():
    cfg = ST.OptimConfig(total_steps=100)
    tx = ST.make_optimizer(cfg)
    st = ST.init_train_state(small_lora(), cfg, tx)
    assert all(x.dtype == jnp.float32 for x in jax.tree_util.tree_leaves(st.trainable))
    floats = [x for x in jax.tree_util.tree_leaves(st.opt_state) if jnp.issubdtype(x.dtype, jnp.floating)]
    assert floats and all(x.dtype == jnp.float32 for x in floats)
    assert abs(float(st.trainable["log_logit_scale"]) - math.log(20.0)) < 1e-6
    up = ST.init_train_state({"a": {"lora_A": jnp.zeros((2, 2), jnp.bfloat16)}}, cfg, tx)
    assert up.trainable["lora"]["a"]["lora_A"].dtype == jnp.float32          # masters are always float32


def test_small_adam_step_changes_f32_weight_not_bf16():
    w32 = jnp.asarray(0.01, jnp.float32)
    g = jnp.asarray(1.0, jnp.float32)
    tx = optax.adam(1e-5)
    upd, _ = tx.update(g, tx.init(w32), w32)
    new32 = optax.apply_updates(w32, upd)
    assert new32.dtype == jnp.float32 and float(new32) != 0.01 and abs(float(new32) - (0.01 - 1e-5)) < 1e-9
    w16 = jnp.asarray(0.01, jnp.bfloat16)                     # bf16 master weight (historical bug #1)
    upd16, _ = tx.update(g.astype(jnp.bfloat16), tx.init(w16), w16)
    new16 = optax.apply_updates(w16, upd16)
    assert new16.dtype == jnp.bfloat16 and float(new16) == float(w16)   # the update is rounded away


def test_weight_decay_only_on_lora_and_scale_lr_mult_and_projection():
    cfg = ST.OptimConfig(peak_lr=1e-3, warmup_frac=0.0, total_steps=10, weight_decay=0.1, grad_clip=0.0,
                         logit_scale_lr_mult=10.0)
    tx = ST.make_optimizer(cfg)
    st = ST.init_train_state(small_lora(), cfg, tx)
    zero = jax.tree_util.tree_map(jnp.zeros_like, st.trainable)
    st, _ = ST.apply_update(st, zero, tx, cfg)             # optax warmup schedule: lr(count=0) == 0
    new, info = ST.apply_update(st, zero, tx, cfg)
    a0 = np.asarray(st.trainable["lora"]["layers_0"]["mlp"]["up_proj"]["lora_A"])
    a1 = np.asarray(new.trainable["lora"]["layers_0"]["mlp"]["up_proj"]["lora_A"])
    assert np.all(a1 < a0)                                               # decoupled weight decay on the matrix
    assert float(new.trainable["log_logit_scale"]) == float(st.trainable["log_logit_scale"])  # no decay on scale
    assert int(new.step) == 2 and info["lora_update_ratio"] > 0
    # LR multiplier: unit gradients -> Adam's first step is ~lr per element (x10 for the scale)
    cfg2 = ST.OptimConfig(peak_lr=1e-3, warmup_frac=0.0, total_steps=10, weight_decay=0.0, grad_clip=0.0)
    tx2 = ST.make_optimizer(cfg2)
    st2 = ST.init_train_state(small_lora(), cfg2, tx2)
    ones = jax.tree_util.tree_map(jnp.ones_like, st2.trainable)
    st2, _ = ST.apply_update(st2, ones, tx2, cfg2)         # lr(count=0) == 0: moments only
    new2, _ = ST.apply_update(st2, ones, tx2, cfg2)
    db = float(np.abs(np.asarray(new2.trainable["lora"]["layers_0"]["mlp"]["up_proj"]["lora_B"])).max())
    ds = abs(float(new2.trainable["log_logit_scale"]) - float(st2.trainable["log_logit_scale"]))
    assert abs(ds / db - 10.0) < 1e-3, (ds, db)
    # projection into [ln 10, ln 50]
    big = dict(st2.trainable)
    big["log_logit_scale"] = jnp.asarray(10.0, jnp.float32)
    st3 = ST.OpenEmbedTrainState(step=st2.step, trainable=big, opt_state=tx2.init(big), hparams=st2.hparams)
    new3, _ = ST.apply_update(st3, jax.tree_util.tree_map(jnp.zeros_like, big), tx2, cfg2)
    assert abs(float(new3.trainable["log_logit_scale"]) - math.log(50.0)) < 1e-6


def test_schedule_and_clipping():
    cfg = ST.OptimConfig(peak_lr=3e-5, warmup_frac=0.1, total_steps=100)
    sched = ST.make_lr_schedule(cfg)
    assert float(sched(0)) == 0.0 and abs(float(sched(10)) - 3e-5) < 1e-12
    assert float(sched(55)) < 3e-5 and float(sched(100)) < 1e-9
    tx = ST.make_optimizer(ST.OptimConfig(peak_lr=1.0, warmup_frac=0.0, total_steps=10, grad_clip=1.0,
                                          weight_decay=0.0))
    st = ST.init_train_state(small_lora(), ST.OptimConfig(), tx)
    g = jax.tree_util.tree_map(lambda x: jnp.full_like(x, 100.0), st.trainable)
    clip = optax.clip_by_global_norm(1.0)
    clipped, _ = clip.update(g, clip.init(g))
    assert abs(float(ST.global_norm(clipped)) - 1.0) < 1e-5
