"""Train state, dtype policy and optimizer for OpenEmbed Stage-1 LoRA training (coordinator decisions 8-10).

Dtypes (fixes historical bug #1, bf16 master weights):
  * trainable = {"lora": LoRA tree, "log_logit_scale": scalar} - float32 master weights, float32 Adam moments.
  * frozen base = the converted checkpoint with its STORED dtypes: bf16 everywhere, except the leaves the checkpoint
    stores as float32 (Qwen3.5-2B-Base: every GDN ``A_log`` and ``linear_attn/norm/weight``). Any other float32 leaf
    (e.g. a float32 re-conversion) is cast to bf16 by :func:`frozen_dtype_policy`; nothing is ever upcast.
  * activations bf16; ``<embedding>`` hidden states gathered then L2 in float32; similarity/loss math float32
    (``openembed.losses``).
Optimizer: AdamW(peak LR, cosine, warmup fraction, clip by global norm) on the LoRA tree with decoupled weight decay on
the LoRA matrices; Adam with ``logit_scale_lr_mult`` x LR and NO weight decay on ``log_logit_scale``; the logit scale is
projected into [ln 10, ln 50] after every update (``openembed.losses.project_log_logit_scale``). Gradients are taken with
respect to ``trainable`` only.

Feature distillation (2026-10-05, ``KDConfig.feat_weight`` > 0): ``trainable["kd_head"] = {"w": [D, Dt]}``, the
linear head of ``openembed.losses.feat_distill_loss``. Its own Adam (no weight decay) at ``hparams["head_lr_mult"]`` x the
adapters' learning rate; :func:`make_optimizer` adds that transform only when asked, so a run without the head has
the optimizer state it always had. The export reads ``trainable["lora"]`` alone: the head stays behind.

LR schedule = a RUNTIME input (2026-09-23). ``optax.adamw(schedule)`` closes over warmup / total steps / peak / end LR as
Python constants, so every run length compiled its own programs and the persistent compilation cache could not be
shared across runs (tier_hbm at 84 steps vs tier_ab at 150: the same shapes, all recompiled). Now the schedule's numbers
live in ``OpenEmbedTrainState.hparams`` (arrays; :func:`schedule_hparams`), :func:`lr_at` evaluates
``optax.warmup_cosine_decay_schedule`` from them op for op, and the optax chain keeps its exact structure with a unit
learning rate (``_UNIT_LR``), so checkpoints written before the change restore unchanged. Numerics
(tests/test_lr_runtime.py): the schedule is bit-identical to optax's when both are compiled alike; inside the train
step the OLD program had its numbers as constants, which XLA rewrites (x / warmup -> x * (1 / warmup)), so the LR can
differ in the last bits -- measured over a 2000-step schedule: 1946 / 2003 steps bit-identical, LR within 1.2e-7 of the
peak, updates within ~1e-6 of the tensor scale, Adam moments identical. ``hparams`` is NOT saved in checkpoints: a resume rebuilds it from the run's ``OptimConfig``, as the
schedule always came from the run's flags. b1 / b2 / eps / weight decay / clip stay compile-time constants.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Sequence, Any, Dict, Mapping, Optional, Tuple

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax

from openembed.losses import project_log_logit_scale

__all__ = ["OptimConfig", "OpenEmbedTrainState", "frozen_dtype_policy", "F32_FROZEN_SUFFIXES", "make_lr_schedule",
           "schedule_hparams", "lr_at", "make_optimizer", "init_train_state", "trainable_labels", "tree_dtype_counts",
           "global_norm", "LOG_LOGIT_SCALE_INIT", "LOG_LOGIT_SCALE_BOUNDS", "LLM_DELTA_GROUP", "DELTA_LEAF",
           "ADAPTER_LEAVES", "lora_group_mask", "llm_delta_leaves"]

# 2026-10-29 (full fine-tuning of the LLM): the full-rank ``delta`` leaves under lora["blocks"] are a clipping group of
# their own (LLM_DELTA_GROUP in make_optimizer) and take hparams["llm_lr_mult"] x the LoRA LR; the adapters' leaves
# can be kept frozen (apply_update freeze_lora).
DELTA_LEAF = "delta"
ADAPTER_LEAVES = ("lora_A", "lora_B")
LLM_DELTA_GROUP = "llm_delta"

LOG_LOGIT_SCALE_INIT = math.log(20.0)                        # tau = 0.05
LOG_LOGIT_SCALE_BOUNDS = (math.log(10.0), math.log(50.0))    # tau in [0.02, 0.1]
F32_FROZEN_SUFFIXES = ("linear_attn/A_log", "linear_attn/norm/weight")


@dataclasses.dataclass(frozen=True)
class OptimConfig:
    peak_lr: float = 3e-5
    warmup_frac: float = 0.10
    min_lr: float = 0.0
    total_steps: int = 1000
    b1: float = 0.9
    b2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01          # LoRA matrices only
    grad_clip: float = 1.0
    logit_scale_lr_mult: float = 10.0
    log_logit_scale_init: float = LOG_LOGIT_SCALE_INIT
    log_logit_scale_min: float = LOG_LOGIT_SCALE_BOUNDS[0]
    log_logit_scale_max: float = LOG_LOGIT_SCALE_BOUNDS[1]

    @property
    def warmup_steps(self) -> int:
        return max(1, int(round(self.warmup_frac * self.total_steps)))

    def to_json(self) -> dict:
        return dataclasses.asdict(self)


@flax.struct.dataclass
class OpenEmbedTrainState:
    step: jax.Array                     # int32 scalar: optimizer updates applied
    trainable: Dict[str, Any]           # {"lora": tree, "log_logit_scale": f32 scalar}
    opt_state: Any
    hparams: Dict[str, Any]             # LR schedule as arrays (schedule_hparams); NOT checkpointed, rebuilt on resume


def _leaf_name(path) -> str:
    """The last key of a jax key path (a dict key, an attribute name or a sequence index) as a string."""
    k = path[-1]
    for attr in ("key", "name", "idx"):
        if hasattr(k, attr):
            return str(getattr(k, attr))
    return str(k)


def llm_delta_leaves(lora: Mapping) -> bool:
    """Whether the LLM part of a LoRA tree (``lora["blocks"]``) holds full-rank ``delta`` leaves."""
    blocks = lora.get("blocks") if isinstance(lora, Mapping) else None
    if blocks is None:
        return False
    return any(_leaf_name(p) == DELTA_LEAF for p, _ in jax.tree_util.tree_leaves_with_path(blocks))


def _path_str(path) -> str:
    return "/".join(str(getattr(k, "key", k)) for k in path)


def frozen_dtype_policy(tree, *, stats: dict | None = None):
    """Keep bf16 leaves; keep float32 leaves whose path ends with ``F32_FROZEN_SUFFIXES`` (the checkpoint's F32
    leaves); cast any other float leaf to bf16. Integer leaves untouched. Returns the new tree (numpy or jax leaves)."""
    counts = {"bf16": 0, "f32_kept": 0, "cast_to_bf16": 0, "other": 0}

    def one(path, x):
        name = _path_str(path)
        dt = np.dtype(x.dtype)
        if dt.name == "bfloat16":
            counts["bf16"] += 1
            return x
        if dt.kind == "f":
            if dt == np.float32 and name.endswith(F32_FROZEN_SUFFIXES):
                counts["f32_kept"] += 1
                return x
            counts["cast_to_bf16"] += 1
            return x.astype(jnp.bfloat16)
        counts["other"] += 1
        return x

    out = jax.tree_util.tree_map_with_path(one, tree)
    if stats is not None:
        stats.update(counts)
    return out


def tree_dtype_counts(tree) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for x in jax.tree_util.tree_leaves(tree):
        k = np.dtype(x.dtype).name
        out[k] = out.get(k, 0) + 1
    return out


def global_norm(tree):
    leaves = [jnp.asarray(x, jnp.float32) for x in jax.tree_util.tree_leaves(tree)]
    return jnp.sqrt(sum(jnp.sum(jnp.square(x)) for x in leaves)) if leaves else jnp.float32(0.0)


def make_lr_schedule(cfg: OptimConfig, mult: float = 1.0):
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0, peak_value=cfg.peak_lr * mult, warmup_steps=cfg.warmup_steps,
        decay_steps=max(cfg.total_steps, cfg.warmup_steps + 1), end_value=cfg.min_lr * mult)


def schedule_hparams(cfg: OptimConfig) -> dict:
    """The numbers :func:`make_lr_schedule` closes over, as arrays for ``OpenEmbedTrainState.hparams``.

    Each float is computed in Python (float64) and rounded to float32 exactly as jax rounds the weakly typed Python
    constants inside the optax closure, so :func:`lr_at` sees the same float32 operands."""
    warm = cfg.warmup_steps
    decay = max(cfg.total_steps, warm + 1)
    out = {"warmup": np.asarray(warm, np.int32), "cos_steps": np.asarray(float(decay - warm), np.float32)}
    for name, mult in (("lora", 1.0), ("scale", cfg.logit_scale_lr_mult)):
        peak, end = cfg.peak_lr * mult, cfg.min_lr * mult
        alpha = 0.0 if peak == 0.0 else end / peak
        out[f"{name}_peak"] = np.asarray(peak, np.float32)                  # init of the cosine, end of the ramp
        out[f"{name}_ramp"] = np.asarray(0.0 - peak, np.float32)            # ramp's init_value - end_value
        out[f"{name}_alpha"] = np.asarray(alpha, np.float32)
        out[f"{name}_one_minus_alpha"] = np.asarray(1 - alpha, np.float32)
    return {k: jnp.asarray(v) for k, v in out.items()}


def lr_at(count, hp: Mapping, name: str = "lora"):
    """``optax.warmup_cosine_decay_schedule(0, peak, warmup, decay, end)(count)`` from TRACED parameters (``hp`` =
    :func:`schedule_hparams`, ``name`` = "lora" | "scale"). Mirrors optax 0.2.6 op for op -- polynomial ramp (power 1),
    cosine decay (exponent 1.0, float decay steps), join at ``warmup`` -- so it equals optax's schedule compiled the same
    way, while the compiled program no longer depends on the run length or the LR (module docstring: last-bit caveat)."""
    warm = hp["warmup"]
    # linear_schedule(init=0, end=peak, transition_steps=warm) == polynomial_schedule(power=1, transition_begin=0)
    c = jnp.clip(count - 0, 0, warm)
    frac = 1 - c / warm
    ramp = hp[f"{name}_ramp"] * (frac ** 1) + hp[f"{name}_peak"]
    # cosine_decay_schedule(init=peak, decay_steps=decay - warm, alpha, exponent=1.0) on count - warm
    t = jnp.minimum(count - warm, hp["cos_steps"])
    cosine_decay = 0.5 * (1 + jnp.cos(jnp.pi * t / hp["cos_steps"]))
    decayed = hp[f"{name}_one_minus_alpha"] * cosine_decay ** 1.0 + hp[f"{name}_alpha"]
    cos = hp[f"{name}_peak"] * decayed
    return jnp.where(count < warm, ramp, cos)


def _unit_lr(count):
    """Learning rate 1 for the optax chain: its scale_by_learning_rate turns the update into -u (exact), and
    apply_update multiplies by lr_at(step): lr * (-u) == (-lr) * u bit for bit for the same lr."""
    del count
    return 1.0


_UNIT_LR = _unit_lr


def trainable_labels(trainable: Mapping) -> dict:
    out = {"lora": jax.tree_util.tree_map(lambda _: "lora", trainable["lora"]), "log_logit_scale": "scale"}
    if "kd_head" in trainable:
        out["kd_head"] = jax.tree_util.tree_map(lambda _: "head", trainable["kd_head"])
    return out


def vision_delta_mask(trainable: Mapping, vision: bool) -> dict:
    """A boolean tree over ``trainable``: True on the vision tower's leaves (``lora["visual"]``) when ``vision``, True
    on every other leaf otherwise (the two clipping groups of a full fine-tuning of the tower)."""
    def sub(t, is_vis):
        return jax.tree_util.tree_map(lambda _: bool(is_vis == vision), t)
    out = {"lora": {k: sub(v, k == "visual") for k, v in trainable["lora"].items()},
           "log_logit_scale": bool(not vision)}
    if "kd_head" in trainable:
        out["kd_head"] = sub(trainable["kd_head"], False)
    return out


def lora_group_mask(trainable: Mapping, *, only: Optional[str] = None, exclude: Sequence[str] = ()) -> dict:
    """A boolean tree over ``trainable`` for one clipping group: with ``only``, True on the leaves of
    ``lora[only]`` and False everywhere else; with ``exclude``, True on every leaf outside ``lora[k]`` for the k in
    ``exclude`` (the logit scale and the distillation head included). ``only="visual"`` / ``exclude=("visual",)`` are
    :func:`vision_delta_mask`'s two trees."""
    def sub(t, flag):
        return jax.tree_util.tree_map(lambda _: bool(flag), t)

    def blocks_mask(t, delta_flag, other_flag):     # 2026-10-29: the LLM's deltas apart from its adapters
        return jax.tree_util.tree_map_with_path(
            lambda p, _: bool(delta_flag if _leaf_name(p) == DELTA_LEAF else other_flag), t)
    if only is not None:
        if only == LLM_DELTA_GROUP:
            out = {"lora": {k: (blocks_mask(v, True, False) if k == "blocks" else sub(v, False))
                            for k, v in trainable["lora"].items()}, "log_logit_scale": False}
        else:
            out = {"lora": {k: sub(v, k == only) for k, v in trainable["lora"].items()}, "log_logit_scale": False}
        if "kd_head" in trainable:
            out["kd_head"] = sub(trainable["kd_head"], False)
        return out
    out = {"lora": {k: (blocks_mask(v, False, True) if k == "blocks" and LLM_DELTA_GROUP in exclude
                       else sub(v, k not in exclude)) for k, v in trainable["lora"].items()},
           "log_logit_scale": True}
    if "kd_head" in trainable:
        out["kd_head"] = sub(trainable["kd_head"], True)
    return out


def make_optimizer(cfg: OptimConfig, kd_head: bool = False, vision_full: bool = False,
                   pool_head: bool = False, llm_full: bool = False) -> optax.GradientTransformation:
    """clip_by_global_norm(grad_clip) over ALL trainable grads -> {lora: AdamW(wd on matrices), scale: Adam(x mult)}.

    The optax transforms carry a UNIT learning rate (their state layout is unchanged); the schedule is applied in
    :func:`apply_update` from ``OpenEmbedTrainState.hparams`` (see the module docstring). ``kd_head``: also an Adam for
    ``trainable["kd_head"]`` (feature distillation); without it the chain and its state are exactly the old ones.
    ``vision_full`` (2026-10-21, the tower's full-rank deltas): the deltas' gradients are clipped as a group of their
    own at the same threshold, the rest as before without them. A full kernel's gradient is some hundred times an
    adapter's (dL/dB = scale A^T dL/dW with A ~ 0.01), so one global norm over both would scale the LLM's updates
    down by that factor on every step. The chain then has one more part (another state layout: a vision_full run
    resumes / starts from vision_full checkpoints only). ``pool_head`` (2026-10-22, ``lora["pool"]``): the pooling
    head's gradients are likewise a clipping group of their own, so the adapters' clip factor, and with a zero head
    their every update, stay bitwise those of the run without the head (the head acts only through its output);
    one more part again, after the tower's when both are on. ``llm_full`` (2026-10-29, the LLM's full-rank deltas
    under lora["blocks"]): likewise a clipping group of their own, after the pool's (the LLM's adapters, when any,
    stay in the first group with the logit scale); AdamW's decoupled weight decay applies to the deltas as to the
    adapter matrices (ndim >= 2), i.e. it pulls them back towards the base kernels."""
    lora_tx = optax.adamw(_UNIT_LR, b1=cfg.b1, b2=cfg.b2, eps=cfg.eps, weight_decay=cfg.weight_decay,
                          mask=lambda p: jax.tree_util.tree_map(lambda x: x.ndim >= 2, p))
    scale_tx = optax.adam(_UNIT_LR, b1=cfg.b1, b2=cfg.b2, eps=cfg.eps)
    txs = {"lora": lora_tx, "scale": scale_tx}
    if kd_head:
        txs["head"] = optax.adam(_UNIT_LR, b1=cfg.b1, b2=cfg.b2, eps=cfg.eps)
    parts = []
    if cfg.grad_clip and cfg.grad_clip > 0:
        own_group = [k for k, on in (("visual", vision_full), ("pool", pool_head), (LLM_DELTA_GROUP, llm_full)) if on]
        if own_group:                   # the rest first (the layout vision_full runs have), then each group in turn
            parts.append(optax.masked(optax.clip_by_global_norm(cfg.grad_clip),
                                      lambda t, ex=tuple(own_group): lora_group_mask(t, exclude=ex)))
            for k in own_group:
                parts.append(optax.masked(optax.clip_by_global_norm(cfg.grad_clip),
                                          lambda t, k=k: lora_group_mask(t, only=k)))
        else:
            parts.append(optax.clip_by_global_norm(cfg.grad_clip))
    parts.append(optax.multi_transform(txs, trainable_labels))
    return optax.chain(*parts)


def init_train_state(lora: Mapping, cfg: OptimConfig, tx: optax.GradientTransformation, kd_head: Mapping = None,
                     head_lr_mult: float = 1.0, vision_lr_mult: Optional[float] = None,
                     pool_lr_mult: Optional[float] = None, n_scale_groups: int = 0,
                     llm_lr_mult: Optional[float] = None) -> OpenEmbedTrainState:
    """``kd_head`` ({"w": [D, Dt]}; ``tx`` from ``make_optimizer(cfg, kd_head=True)``): the feature-distillation head,
    with its learning-rate multiplier as the runtime input ``hparams["head_lr_mult"]``. ``vision_lr_mult`` (2026-10-21,
    the tower's full fine-tuning): the runtime input ``hparams["vision_lr_mult"]``, the multiple of the LoRA LR that
    ``trainable["lora"]["visual"]`` takes in :func:`apply_update`; None (every other run) adds nothing. ``n_scale_groups`` > 0
    (2026-10-19, per-task-group temperatures): ``log_logit_scale`` is a vector, one entry per task group (the train step
    uses the batch's group; Adam, the LR multiplier and the [ln 10, ln max] projection act per entry); 0 = the scalar.
    ``llm_lr_mult`` (2026-10-29, the LLM's full fine-tuning): the runtime input ``hparams["llm_lr_mult"]``, the multiple
    of the LoRA LR that the full-rank ``delta`` leaves under ``lora["blocks"]`` take; None adds nothing."""
    lls = jnp.asarray(cfg.log_logit_scale_init, jnp.float32)
    if n_scale_groups:
        lls = jnp.full((int(n_scale_groups),), cfg.log_logit_scale_init, jnp.float32)
    trainable = {"lora": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dict(lora)),
                 "log_logit_scale": lls}
    if kd_head is not None:
        trainable["kd_head"] = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dict(kd_head))
    for x in jax.tree_util.tree_leaves(trainable):
        if x.dtype != jnp.float32:
            raise TypeError(f"trainable leaf dtype {x.dtype} (must be float32)")
    opt_state = tx.init(trainable)
    for x in jax.tree_util.tree_leaves(opt_state):
        if jnp.issubdtype(x.dtype, jnp.floating) and x.dtype != jnp.float32:
            raise TypeError(f"optimizer state leaf dtype {x.dtype} (must be float32)")
    hparams = schedule_hparams(cfg)
    if kd_head is not None:
        hparams["head_lr_mult"] = jnp.asarray(head_lr_mult, jnp.float32)
    if vision_lr_mult is not None:
        hparams["vision_lr_mult"] = jnp.asarray(float(vision_lr_mult), jnp.float32)
    if pool_lr_mult is not None:                 # 2026-10-22: the pooling head's multiple of the LR
        hparams["pool_lr_mult"] = jnp.asarray(float(pool_lr_mult), jnp.float32)
    if llm_lr_mult is not None:                  # 2026-10-29: the LLM deltas' multiple of the LR
        hparams["llm_lr_mult"] = jnp.asarray(float(llm_lr_mult), jnp.float32)
    return OpenEmbedTrainState(step=jnp.asarray(0, jnp.int32), trainable=trainable, opt_state=opt_state, hparams=hparams)


def apply_update(state: OpenEmbedTrainState, grads, tx: optax.GradientTransformation, cfg: OptimConfig,
                 freeze_vision: bool = False, freeze_lora: bool = False):
    """One optimizer step (jittable). Returns (new_state, info). ``tx`` from :func:`make_optimizer` yields -u (unit LR);
    the LR of this step is applied here from ``state.hparams`` exactly as optax's scale_by_schedule would.
    ``freeze_vision`` (2026-10-08): the tower's adapters ``trainable["lora"]["visual"]`` are kept bitwise as they were
    (their gradient is zero anyway; this also keeps AdamW's decoupled weight decay off them). ``freeze_lora``
    (2026-10-29): the LLM's adapter leaves (``lora_A`` / ``lora_B`` under ``lora["blocks"]``) are kept bitwise the same
    way (the train step zeroes their gradient); the deltas next to them learn."""
    updates, opt_state = tx.update(grads, state.opt_state, state.trainable)
    lr = {"lora": lr_at(state.step, state.hparams, "lora"), "scale": lr_at(state.step, state.hparams, "scale")}
    lora_upd = updates["lora"]
    mults = {}                                           # subtrees of lora with their own multiple of the LR
    if "vision_lr_mult" in state.hparams and "visual" in lora_upd:   # 2026-10-21: the tower's own multiple of the LR
        mults["visual"] = state.hparams["vision_lr_mult"]
    if "pool_lr_mult" in state.hparams and "pool" in lora_upd:       # 2026-10-22: the pooling head's
        mults["pool"] = state.hparams["pool_lr_mult"]
    llm_mult = state.hparams["llm_lr_mult"] if "llm_lr_mult" in state.hparams and "blocks" in lora_upd else None
    if llm_mult is not None:                                          # 2026-10-29: the LLM deltas' own multiple
        def scale_blocks(p, g):
            m_ = llm_mult if _leaf_name(p) == DELTA_LEAF else 1.0
            return jnp.array(lr["lora"] * m_, dtype=g.dtype) * g
        lora_upd = {k: (jax.tree_util.tree_map_with_path(scale_blocks, v) if k == "blocks" else
                        jax.tree_util.tree_map(lambda g, m_=mults.get(k, 1.0): jnp.array(lr["lora"] * m_, dtype=g.dtype) * g, v))
                    for k, v in lora_upd.items()}
    elif mults:
        lora_upd = {k: jax.tree_util.tree_map(lambda g, m_=mults.get(k, 1.0): jnp.array(lr["lora"] * m_, dtype=g.dtype) * g,
                                              v)
                    for k, v in lora_upd.items()}
    else:
        lora_upd = jax.tree_util.tree_map(lambda g: jnp.array(lr["lora"], dtype=g.dtype) * g, lora_upd)
    scaled = {"lora": lora_upd,
              "log_logit_scale": jnp.array(lr["scale"], dtype=updates["log_logit_scale"].dtype)
              * updates["log_logit_scale"]}
    if "kd_head" in state.trainable:                 # the head of the feature distillation: its own multiple of the LR
        lr_head = lr["lora"] * state.hparams["head_lr_mult"]
        scaled["kd_head"] = jax.tree_util.tree_map(lambda g: jnp.array(lr_head, dtype=g.dtype) * g, updates["kd_head"])
    updates = scaled
    new = optax.apply_updates(state.trainable, updates)
    new = dict(new)
    if freeze_vision and "visual" in state.trainable["lora"]:
        new["lora"] = dict(new["lora"], visual=state.trainable["lora"]["visual"])
    if freeze_lora and "blocks" in state.trainable["lora"]:         # 2026-10-29: the LLM's adapters stay as they were
        old_b = state.trainable["lora"]["blocks"]
        new_b = jax.tree_util.tree_map_with_path(lambda p, n_, o_: o_ if _leaf_name(p) in ADAPTER_LEAVES else n_,
                                                 new["lora"]["blocks"], old_b)
        new["lora"] = dict(new["lora"], blocks=new_b)
    new["log_logit_scale"] = project_log_logit_scale(new["log_logit_scale"], cfg.log_logit_scale_min,
                                                     cfg.log_logit_scale_max)
    lora_old_norm = global_norm(state.trainable["lora"])
    delta_norm = global_norm(jax.tree_util.tree_map(lambda a, b: a - b, new["lora"], state.trainable["lora"]))
    info = {"lora_update_norm": delta_norm, "lora_param_norm": lora_old_norm,
            "lora_update_ratio": delta_norm / jnp.maximum(lora_old_norm, 1e-12), "lr": lr["lora"]}
    if "visual" in state.trainable["lora"]:          # adapters of the vision tower (2026-09-29): their own numbers
        v_old = global_norm(state.trainable["lora"]["visual"])
        v_delta = global_norm(jax.tree_util.tree_map(lambda a, b: a - b, new["lora"]["visual"],
                                                     state.trainable["lora"]["visual"]))
        info.update(vision_lora_update_norm=v_delta, vision_lora_param_norm=v_old,
                    vision_lora_update_ratio=v_delta / jnp.maximum(v_old, 1e-12))
    if "pool" in state.trainable["lora"]:            # the pooling head (2026-10-22): its own numbers
        p_old = global_norm(state.trainable["lora"]["pool"])
        p_delta = global_norm(jax.tree_util.tree_map(lambda a, b: a - b, new["lora"]["pool"],
                                                     state.trainable["lora"]["pool"]))
        info.update(pool_update_norm=p_delta, pool_param_norm=global_norm(new["lora"]["pool"]),
                    pool_update_ratio=p_delta / jnp.maximum(p_old, 1e-12))
    if "kd_head" in state.trainable:
        info.update(kd_head_norm=global_norm(new["kd_head"]))
    if llm_delta_leaves(state.trainable["lora"]):    # 2026-10-29: the LLM's full-rank deltas: their own numbers
        pick = lambda t: [v for p, v in jax.tree_util.tree_leaves_with_path(t["blocks"]) if _leaf_name(p) == DELTA_LEAF]
        d_old = global_norm(pick(state.trainable["lora"]))
        d_delta = global_norm([a - b for a, b in zip(pick(new["lora"]), pick(state.trainable["lora"]))])
        info.update(llm_delta_update_norm=d_delta, llm_delta_param_norm=global_norm(pick(new["lora"])),
                    llm_delta_update_ratio=d_delta / jnp.maximum(d_old, 1e-12))
    return OpenEmbedTrainState(step=state.step + 1, trainable=new, opt_state=opt_state, hparams=state.hparams), info
