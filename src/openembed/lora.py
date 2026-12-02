"""LoRA adapters for the Qwen3.5 LLM (OpenEmbed Stage-1, coordinator decision 7).

Targets: every LLM Linear - full attention q/k/v/o_proj, GDN in_proj_qkv/in_proj_z/in_proj_b/in_proj_a/out_proj,
MLP gate/up/down_proj (``models.configuration_qwen3_5.LORA_TARGETS_ALL``). Never: vision, embeddings, norms, conv1d,
A_log, dt_bias (and so never the frozen ``<embedding>`` row 248077).

Rank ``min(r, in, out)`` per module (GDN in_proj_a/b are 2048 -> 16, so rank 16 at r=64); scale ``alpha / r`` for
every module (``models.modeling_qwen3_5.lora_rank_for`` passes ``alpha * r_eff / r`` to LoRADense). Init: ``lora_A ~
N(0, init_scale)`` (small random), ``lora_B = 0`` => the adapted model is EXACTLY the base model at step 0. Leaves are
float32 master weights. LoRADense computes ``y = x @ W + (x @ A) @ B * scale`` in the compute dtype (bf16).

The LoRA tree is SEPARATE from the frozen base and has the same nesting as the model params, with only
``lora_A``/``lora_B`` leaves; :func:`merge_trees` joins them inside the loss function, so ``value_and_grad`` over the
LoRA tree touches nothing else.

numpy + jax.
"""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Iterator, List, Mapping, Tuple

import jax
import jax.numpy as jnp
import math
import numpy as np

from models.configuration_qwen3_5 import FULL_ATTENTION, LINEAR_ATTENTION
from models.modeling_qwen3_5 import lora_rank_for

__all__ = ["LoraModule", "lora_modules", "lora_rank_table", "init_lora_params", "merge_trees", "split_lora",
           "lora_expansion_problems", "expand_lora_rank",
           "lora_param_count", "check_lora_tree", "merged_kernels_f32", "tree_paths",
           "VISION_LORA_TARGETS", "vision_lora_modules", "vision_lora_blocks", "vision_lora_rank_table",
           "init_vision_lora_params", "check_vision_lora_tree", "merged_vision_kernels_f32",
           "VISION_DELTA_LEAF", "init_vision_delta_params", "check_vision_delta_tree",
           "DELTA_LEAF", "llm_linear_specs", "init_llm_delta_params", "llm_delta_param_count", "strip_leaves",
           "has_leaf"]


@dataclasses.dataclass(frozen=True)
class LoraModule:
    path: Tuple[str, ...]        # path of the LoRADense module inside ONE layer (e.g. ("linear_attn", "in_proj_z"))
    name: str
    in_dim: int
    out_dim: int
    rank: int
    scale: float


def llm_linear_specs(text_config, layer_type: str) -> List[Tuple[Tuple[str, ...], int, int]]:
    """(path inside one layer, in_dim, out_dim) of every Linear that LoRA / the full-rank deltas can target in a
    decoder layer of ``layer_type``, in the model's order (whatever lora_rank and lora_targets say)."""
    c = text_config
    kd = c.linear_key_head_dim * c.linear_num_key_heads
    vd = c.linear_value_head_dim * c.linear_num_value_heads
    H = c.hidden_size
    spec: List[Tuple[Tuple[str, ...], int, int]] = []
    if layer_type == LINEAR_ATTENTION:
        spec += [(("linear_attn", "in_proj_qkv"), H, 2 * kd + vd), (("linear_attn", "in_proj_z"), H, vd),
                 (("linear_attn", "in_proj_b"), H, c.linear_num_value_heads),
                 (("linear_attn", "in_proj_a"), H, c.linear_num_value_heads), (("linear_attn", "out_proj"), vd, H)]
    elif layer_type == FULL_ATTENTION:
        hq = c.num_attention_heads * c.head_dim
        hkv = c.num_key_value_heads * c.head_dim
        spec += [(("self_attn", "q_proj"), H, 2 * hq), (("self_attn", "k_proj"), H, hkv),
                 (("self_attn", "v_proj"), H, hkv), (("self_attn", "o_proj"), hq, H)]
    else:
        raise ValueError(layer_type)
    spec += [(("mlp", "gate_proj"), H, c.intermediate_size), (("mlp", "up_proj"), H, c.intermediate_size),
             (("mlp", "down_proj"), c.intermediate_size, H)]
    return spec


def lora_modules(text_config, layer_type: str) -> List[LoraModule]:
    """The adapted Linears of one decoder layer of ``layer_type`` (rank 0 modules omitted)."""
    c = text_config
    out = []
    for path, i, o in llm_linear_specs(text_config, layer_type):
        r, alpha = lora_rank_for(c, path[-1], i, o)
        if r > 0:
            out.append(LoraModule(path, path[-1], i, o, r, alpha / r))
    return out


def lora_rank_table(text_config) -> List[dict]:
    """Per-module rank/scale record (for the fingerprint and the report)."""
    rows = []
    for lt in sorted(set(text_config.layer_types)):
        n_layers = sum(1 for x in text_config.layer_types if x == lt)
        for m in lora_modules(text_config, lt):
            rows.append(dict(layer_type=lt, module="/".join(m.path), in_dim=m.in_dim, out_dim=m.out_dim,
                             rank=m.rank, scale=m.scale, n_layers=n_layers,
                             params_per_layer=m.rank * (m.in_dim + m.out_dim)))
    return rows


def _layer_keys(text_config, scan_layers: bool, period: Tuple[str, ...]) -> Iterator[Tuple[Tuple[str, ...], str, int]]:
    """(key path to a layer subtree, layer type, leading stack size or 0)."""
    if scan_layers:
        n_super = len(text_config.layer_types) // len(period)
        for k, lt in enumerate(period):
            yield ("blocks", f"layer_{k}"), lt, n_super
    else:
        for i, lt in enumerate(text_config.layer_types):
            yield (f"layers_{i}",), lt, 0


def init_lora_params(text_config, rng, *, scan_layers: bool = True, period: Tuple[str, ...] = None) -> dict:
    """Fresh float32 LoRA tree: lora_A ~ N(0, lora_init_scale), lora_B = 0. Deterministic in ``rng``."""
    from openembed.model_tpu import superblock_period

    period = period or superblock_period(text_config)
    tree: Dict[str, Any] = {}
    std = float(text_config.lora_init_scale)
    for layer_path, lt, n in _layer_keys(text_config, scan_layers, period):
        for m in lora_modules(text_config, lt):
            rng, sub = jax.random.split(rng)
            lead = (n,) if n else ()
            a = jax.random.normal(sub, lead + (m.in_dim, m.rank), dtype=jnp.float32) * std
            b = jnp.zeros(lead + (m.rank, m.out_dim), dtype=jnp.float32)
            node = tree
            for k in layer_path + m.path:
                node = node.setdefault(k, {})
            node["lora_A"] = a
            node["lora_B"] = b
    return tree


def lora_expansion_problems(src: Mapping, own: Mapping) -> List[str]:
    """Why a run whose LoRA fingerprint block is ``own`` cannot start from a checkpoint with ``src`` by widening each
    adapter (:func:`expand_lora_rank`); [] = it can. The adapted modules (targets) and the init scale must be equal,
    the source rank must not exceed this run's, and every module must keep its scale ``alpha / rank`` (e.g. r64 /
    alpha 64 -> r256 / alpha 256): with B's new rows at zero the adapted model is then the source exactly."""
    out = []
    for k in ("targets", "init_scale"):
        if json_like(src.get(k)) != json_like(own.get(k)):
            out.append(f"{k} {src.get(k)} != {own.get(k)}")
    try:
        rs, ro = int(src["rank"]), int(own["rank"])
        as_, ao = float(src["alpha"]), float(own["alpha"])
    except (KeyError, TypeError, ValueError):
        return out + [f"rank / alpha missing: source {src.get('rank')}/{src.get('alpha')}, "
                      f"this run {own.get('rank')}/{own.get('alpha')}"]
    if rs > ro:
        out.append(f"the source rank {rs} exceeds this run's {ro}")
    if abs(as_ / rs - ao / ro) > 1e-9 * max(1.0, abs(ao / ro)):
        out.append(f"scale alpha/rank differs: source {as_}/{rs} = {as_ / rs:g}, this run {ao}/{ro} = {ao / ro:g}")
    # 2026-10-08: adapters in the vision tower are not widened. A source with them needs a run with the same ones (same
    # rank, alpha, blocks and targets; they are copied as they are); a run with them may start from a source without
    # (its tower's adapters are then its fresh ones); a source with them cannot feed a run without (refused).
    sv, ov = src.get("vision"), own.get("vision")
    if sv and not ov:
        out.append("the source has vision-tower adapters and this run has none")
    elif sv and ov:
        for k in ("rank", "alpha", "blocks", "targets"):
            if json_like(sv.get(k)) != json_like(ov.get(k)):
                out.append(f"vision {k} {sv.get(k)} != {ov.get(k)}")
    return out


def json_like(x):
    """Lists and tuples compare equal (a fingerprint read back from JSON has lists)."""
    return [json_like(v) for v in x] if isinstance(x, (list, tuple)) else x


def expand_lora_rank(src: Mapping, fresh: Mapping) -> dict:
    """Widen every adapter of ``src`` to the rank of ``fresh`` (this run's freshly initialised tree, same nesting):
    ``lora_A = [src columns | fresh columns beyond them]``, ``lora_B = [src rows ; zeros]``. Then
    ``A_new @ B_new = A_src @ B_src`` exactly, so with an unchanged scale the adapted model is the source's, and the
    new directions start learning from B's gradient (A's new columns are the usual small random init). Modules whose
    rank did not grow (e.g. GDN in_proj_a/b, clipped to 16 at any rank >= 16) are copied. numpy float32 leaves."""
    src_leaves = dict(tree_paths(src))
    fresh_leaves = dict(tree_paths(fresh))
    if set(src_leaves) != set(fresh_leaves):
        diff = sorted(set(src_leaves) ^ set(fresh_leaves))
        raise ValueError(f"the source and this run adapt other modules: {diff[:4]}")
    out: Dict[str, Any] = {}
    for path, f in fresh_leaves.items():
        s = np.asarray(src_leaves[path], np.float32)
        f = np.asarray(f, np.float32)
        if path[-1] == "lora_A":                 # (..., in, r)
            if s.shape[:-1] != f.shape[:-1] or s.shape[-1] > f.shape[-1]:
                raise ValueError(f"{'/'.join(path)}: source {s.shape} cannot widen to {f.shape}")
            new = np.concatenate([s, f[..., s.shape[-1]:]], axis=-1)
        elif path[-1] == "lora_B":               # (..., r, out)
            if s.shape[:-2] != f.shape[:-2] or s.shape[-1] != f.shape[-1] or s.shape[-2] > f.shape[-2]:
                raise ValueError(f"{'/'.join(path)}: source {s.shape} cannot widen to {f.shape}")
            pad = np.zeros(s.shape[:-2] + (f.shape[-2] - s.shape[-2], s.shape[-1]), np.float32)
            new = np.concatenate([s, pad], axis=-2)
        elif path[-1] == VISION_DELTA_LEAF:      # 2026-10-21: the tower's full-rank deltas have no rank; copied as they are
            if s.shape != f.shape:
                raise ValueError(f"{'/'.join(path)}: source {s.shape} != this run's {f.shape}")
            new = s
        elif path[0] == POOL_KEY and path[-1] in POOL_LEAVES:   # 2026-10-22: the pooling head has no rank; copied
            if s.shape != f.shape:
                raise ValueError(f"{'/'.join(path)}: source {s.shape} != this run's {f.shape}")
            new = s
        else:
            raise ValueError(f"unexpected leaf {'/'.join(path)} in a LoRA tree")
        node = out
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = new
    return out


def merge_trees(base: Mapping, extra: Mapping) -> dict:
    """Deep merge of two nested dicts with disjoint leaves (raises on a leaf collision)."""
    out = dict(base)
    for k, v in extra.items():
        if k in out:
            if isinstance(out[k], Mapping) and isinstance(v, Mapping):
                out[k] = merge_trees(out[k], v)
            else:
                raise ValueError(f"leaf collision at {k!r}")
        else:
            out[k] = v
    return out


def init_pool_head_params(hidden: int, rng, *, latents: int, dim: int, init_scale: float = 0.02) -> dict:
    """Fresh float32 pooling head: latents ~ N(0, init_scale) [K, Dq], k_proj ~ N(0, 1/sqrt(H)) [H, Dq], v_proj = 0
    [H, H]. Deterministic in ``rng``. With v_proj = 0 the head's output is 0 (the readout stays the <embedding>
    token's); v_proj's gradient is non-zero from the first step, the latents' and k_proj's once v_proj is."""
    if latents <= 0 or dim <= 0:
        raise ValueError(f"pool head: latents {latents} and dim {dim} must be positive")
    k1, k2 = jax.random.split(jax.random.PRNGKey(rng) if isinstance(rng, int) else rng)
    return {"latents": np.asarray(jax.random.normal(k1, (int(latents), int(dim)), jnp.float32) * init_scale),
            "k_proj": np.asarray(jax.random.normal(k2, (int(hidden), int(dim)), jnp.float32)
                                 * (1.0 / math.sqrt(float(hidden)))),
            "v_proj": np.zeros((int(hidden), int(hidden)), np.float32)}


def check_pool_head_tree(pool: Mapping, hidden: int, *, latents: int, dim: int) -> dict:
    """Leaf names, shapes and float32 dtype of a pooling head; raises on any deviation. Returns counts."""
    want = {"latents": (int(latents), int(dim)), "k_proj": (int(hidden), int(dim)), "v_proj": (int(hidden), int(hidden))}
    got = {k: tuple(np.shape(v)) for k, v in pool.items()}
    if set(got) != set(want):
        raise ValueError(f"pool head leaves {sorted(got)} != {sorted(want)}")
    bad = [f"{k} {got[k]} != {want[k]}" for k in want if got[k] != want[k]]
    bad += [f"{k} dtype {np.dtype(np.asarray(v).dtype)}" for k, v in pool.items() if np.dtype(v.dtype) != np.float32]
    if bad:
        raise ValueError(f"pool head mismatch: {bad}")
    return {"n_leaves": len(got), "n_params": int(sum(int(np.prod(sh)) for sh in got.values()))}


def split_lora(tree: Mapping) -> Tuple[dict, dict]:
    """(frozen, lora) from a merged tree: every ``lora_A``/``lora_B`` leaf goes to the second."""
    frozen, lora = {}, {}
    for k, v in tree.items():
        if isinstance(v, Mapping):
            f, l = split_lora(v)
            if f:
                frozen[k] = f
            if l:
                lora[k] = l
        elif k in ("lora_A", "lora_B", "delta"):
            lora[k] = v
        else:
            frozen[k] = v
    return frozen, lora


def tree_paths(tree: Mapping, prefix: Tuple[str, ...] = ()) -> Iterator[Tuple[Tuple[str, ...], Any]]:
    for k, v in tree.items():
        if isinstance(v, Mapping):
            yield from tree_paths(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def lora_param_count(tree: Mapping) -> int:
    return int(sum(int(np.prod(np.shape(v))) for _, v in tree_paths(tree)))


def check_lora_tree(lora: Mapping, text_config, *, scan_layers: bool = True, period: Tuple[str, ...] = None,
                    llm_full: bool = False) -> dict:
    """Shapes + float32 dtype of every adapter (and, with ``llm_full``, of every full-rank ``delta`` leaf,
    2026-10-29); raises on any deviation, extra leaves included. Returns counts."""
    from openembed.model_tpu import superblock_period

    period = period or superblock_period(text_config)
    want = {}
    targets = set(text_config.lora_targets)
    for layer_path, lt, n in _layer_keys(text_config, scan_layers, period):
        lead = (n,) if n else ()
        for m in lora_modules(text_config, lt):
            want[layer_path + m.path + ("lora_A",)] = lead + (m.in_dim, m.rank)
            want[layer_path + m.path + ("lora_B",)] = lead + (m.rank, m.out_dim)
        if llm_full:
            for path, i, o in llm_linear_specs(text_config, lt):
                if path[-1] in targets:
                    want[layer_path + path + (DELTA_LEAF,)] = lead + (i, o)
    got = dict(tree_paths(lora))
    missing = sorted("/".join(p) for p in want if p not in got)
    extra = sorted("/".join(p) for p in got if p not in want)
    bad_shape = sorted(f"{'/'.join(p)} {np.shape(got[p])} != {s}" for p, s in want.items()
                       if p in got and tuple(np.shape(got[p])) != tuple(s))
    bad_dtype = sorted("/".join(p) for p, v in got.items() if np.dtype(v.dtype) != np.float32)
    if missing or extra or bad_shape or bad_dtype:
        raise ValueError(f"LoRA tree mismatch: missing={missing[:5]} ({len(missing)}) extra={extra[:5]} "
                         f"shape={bad_shape[:5]} dtype={bad_dtype[:5]}")
    return {"n_leaves": len(got), "n_params": lora_param_count(lora)}


def merged_kernels_f32(frozen: Mapping, lora: Mapping, text_config, *, scan_layers: bool = True,
                       period: Tuple[str, ...] = None) -> dict:
    """``kernel + (A @ B) * scale [+ delta]`` in float32 for every trained Linear (export / zero-init checks).
    Returns {path: merged float32 kernel} with the frozen tree's paths. Every module LoRA adapts (``lora_modules``,
    rank > 0) must carry its adapter leaves, as before; a full-rank ``delta`` leaf (2026-10-29, llm_full) is added
    wherever the tree holds one, next to adapters or on a module without them (rank 0); a module with neither is
    not in the result."""
    from openembed.model_tpu import superblock_period

    period = period or superblock_period(text_config)
    out = {}
    for layer_path, lt, n in _layer_keys(text_config, scan_layers, period):
        node_layer = lora
        for k in layer_path:
            node_layer = node_layer.get(k, {}) if isinstance(node_layer, Mapping) else {}
        done = set()
        for m in lora_modules(text_config, lt):
            node_f = frozen
            node_l = lora
            for k in layer_path + m.path:
                node_f = node_f[k]
                node_l = node_l[k]
            W = np.asarray(node_f["kernel"], np.float32)
            A = np.asarray(node_l["lora_A"], np.float32)
            Bm = np.asarray(node_l["lora_B"], np.float32)
            W = W + np.matmul(A, Bm) * np.float32(m.scale)
            if DELTA_LEAF in node_l:
                W = W + np.asarray(node_l[DELTA_LEAF], np.float32)
            out[layer_path + m.path + ("kernel",)] = W
            done.add(m.path)
        for sub, leaf in tree_paths(node_layer):              # deltas of modules the adapters do not cover
            if sub[-1] != DELTA_LEAF or sub[:-1] in done:
                continue
            node_f = frozen
            for k in layer_path + sub[:-1]:
                node_f = node_f[k]
            out[layer_path + sub[:-1] + ("kernel",)] = np.asarray(node_f["kernel"], np.float32) + np.asarray(leaf, np.float32)
    return out


# ======================================================================================================================
# full fine-tuning of the LLM (2026-10-29, TrainModelConfig.llm_full): the same Linears LoRA targets carry a float32
# full-rank ``delta`` leaf of the kernel's shape (stacked like the adapters: [n_super, in, out] under blocks/layer_k),
# next to the adapters when lora_rank > 0 or alone when it is 0. The leaves live in trainable["lora"]["blocks"], so
# the backward, FSDP (split like any blocks leaf), the checkpoint and the export treat them like the adapters'.
# ======================================================================================================================
DELTA_LEAF = "delta"


def init_llm_delta_params(text_config, *, scan_layers: bool = True, period: Tuple[str, ...] = None) -> dict:
    """Full-rank float32 deltas (zeros) of every LoRA-target Linear of every decoder layer, in the LoRA tree's
    nesting: ``{"blocks": {"layer_k": {<module path>: {"delta": [n_super, in, out]}}}}`` (or ``layers_i`` without
    scan). At zero the model is the frozen base (plus its adapters) exactly. Targets = ``text_config.lora_targets``."""
    from openembed.model_tpu import superblock_period

    period = period or superblock_period(text_config)
    tree: Dict[str, Any] = {}
    targets = set(text_config.lora_targets)
    for layer_path, lt, n in _layer_keys(text_config, scan_layers, period):
        lead = (n,) if n else ()
        for path, i, o in llm_linear_specs(text_config, lt):
            if path[-1] not in targets:
                continue
            node = tree
            for k in layer_path + path:
                node = node.setdefault(k, {})
            node[DELTA_LEAF] = jnp.zeros(lead + (i, o), dtype=jnp.float32)
    return tree


def llm_delta_param_count(text_config) -> int:
    """Parameters of :func:`init_llm_delta_params` without building it (the record, the FSDP guard)."""
    targets = set(text_config.lora_targets)
    total = 0
    for lt in text_config.layer_types:
        total += sum(i * o for path, i, o in llm_linear_specs(text_config, lt) if path[-1] in targets)
    return int(total)


def strip_leaves(tree: Mapping, name: str) -> dict:
    """The tree without its leaves called ``name`` (empty subtrees dropped); the input is not changed."""
    out = {}
    for k, v in tree.items():
        if isinstance(v, Mapping):
            sub = strip_leaves(v, name)
            if sub:
                out[k] = sub
        elif k != name:
            out[k] = v
    return out


def has_leaf(tree: Mapping, name: str) -> bool:
    return any(p[-1] == name for p, _ in tree_paths(tree))


# ======================================================================================================================
# vision tower (2026-09-29, E5 of the at-scale recipe). Off unless TrainModelConfig.vision_lora_rank > 0.
# ======================================================================================================================
# The adapted Linears of ONE vision block, as paths inside the block's param subtree (``visual/<j>/...``). The patch
# embedding, the position table, the norms and the merger stay frozen. The tree of the vision adapters has the nesting
# of the frozen ``visual`` tree (``{"<j>": {"attn": {"qkv": {"lora_A", "lora_B"}, ...}, "mlp": {...}}}``) and lives
# in the trainable tree next to the LLM's: ``trainable["lora"] = {"blocks": <LLM>, "visual": <this>}``, so the
# optimizer, the checkpoint and the update statistics treat both alike.
VISION_LORA_TARGETS = (("attn", "qkv"), ("attn", "proj"), ("mlp", "linear_fc1"), ("mlp", "linear_fc2"))
# Full fine-tuning of the tower (2026-10-21, TrainModelConfig.vision_full): the same Linears carry a float32 full-rank
# ``delta`` leaf of the kernel's shape instead of (lora_A, lora_B); the tree has the same nesting and the same place in
# the trainable tree, so the backward, the optimizer, the checkpoint and the export treat it like the adapters'.
VISION_DELTA_LEAF = "delta"

# ---------------------------------------------------------------------------------------------------------------------
# latent attention pooling head (2026-10-22, --pool_latents): trainable["lora"]["pool"] = {"latents": [K, Dq],
# "k_proj": [H, Dq], "v_proj": [H, H]} float32, applied by model_tpu.attention_pool in the readout. v_proj starts at
# zero, so the head adds nothing at step 0 (the embeddings are the <embedding> token's, bitwise) and a finishing run can
# start from a stage 1 without the head (trainer --init_from attaches the fresh head).
POOL_KEY = "pool"
POOL_LEAVES = ("latents", "k_proj", "v_proj")


def vision_lora_modules(vision_config, rank: int, alpha: float) -> List[LoraModule]:
    """The adapted Linears of one vision block; rank ``min(rank, in, out)``, scale ``alpha / rank`` for every module."""
    if rank <= 0:
        return []
    D, I = int(vision_config.hidden_size), int(vision_config.intermediate_size)
    dims = {("attn", "qkv"): (D, 3 * D), ("attn", "proj"): (D, D), ("mlp", "linear_fc1"): (D, I),
            ("mlp", "linear_fc2"): (I, D)}
    return [LoraModule(path, "/".join(path), dims[path][0], dims[path][1], int(min(rank, *dims[path])),
                       float(alpha) / float(rank)) for path in VISION_LORA_TARGETS]


def vision_lora_blocks(vision_config, last_blocks: int = 0) -> range:
    """The blocks that carry adapters: the LAST ``last_blocks`` of the tower (0 = every block). The tower's backward
    ends at the first adapted block, so adapters in the last blocks cost a fraction of the backward of all of them.
    Given as a count from the end because the depth differs between towers (Qwen3.5-2B: 24 blocks)."""
    depth = int(vision_config.depth)
    if not 0 <= int(last_blocks) <= depth:
        raise ValueError(f"vision LoRA in the last {last_blocks} blocks of a tower of {depth}")
    return range(depth - int(last_blocks) if last_blocks else 0, depth)


def vision_lora_rank_table(vision_config, rank: int, alpha: float, last_blocks: int = 0) -> List[dict]:
    n = len(vision_lora_blocks(vision_config, last_blocks))
    return [dict(layer_type="vision_block", module=m.name, in_dim=m.in_dim, out_dim=m.out_dim, rank=m.rank,
                 scale=m.scale, n_layers=n, params_per_layer=m.rank * (m.in_dim + m.out_dim))
            for m in vision_lora_modules(vision_config, rank, alpha)]


def init_vision_lora_params(vision_config, rng, *, rank: int, alpha: float, init_scale: float = 0.01,
                            last_blocks: int = 0) -> dict:
    """Fresh float32 adapters of the last ``last_blocks`` vision blocks (0 = all): lora_A ~ N(0, init_scale),
    lora_B = 0 (the adapted tower IS the frozen tower at step 0). Deterministic in ``rng``; a block's adapters are the
    same numbers however many blocks carry them (the keys of the blocks left out are drawn and dropped)."""
    tree: Dict[str, Any] = {}
    keep = vision_lora_blocks(vision_config, last_blocks)
    for j in range(int(vision_config.depth)):
        for m in vision_lora_modules(vision_config, rank, alpha):
            rng, sub = jax.random.split(rng)
            if j not in keep:
                continue
            node = tree.setdefault(str(j), {})
            for k in m.path:
                node = node.setdefault(k, {})
            node["lora_A"] = jax.random.normal(sub, (m.in_dim, m.rank), dtype=jnp.float32) * float(init_scale)
            node["lora_B"] = jnp.zeros((m.rank, m.out_dim), dtype=jnp.float32)
    return tree


def check_vision_lora_tree(vlora: Mapping, vision_config, *, rank: int, alpha: float, last_blocks: int = 0) -> dict:
    """Shapes + float32 dtype of every vision adapter; raises on any deviation. Returns counts."""
    want = {}
    for j in vision_lora_blocks(vision_config, last_blocks):
        for m in vision_lora_modules(vision_config, rank, alpha):
            want[(str(j),) + m.path + ("lora_A",)] = (m.in_dim, m.rank)
            want[(str(j),) + m.path + ("lora_B",)] = (m.rank, m.out_dim)
    got = dict(tree_paths(vlora))
    missing = sorted("/".join(p) for p in want if p not in got)
    extra = sorted("/".join(p) for p in got if p not in want)
    bad_shape = sorted(f"{'/'.join(p)} {np.shape(got[p])} != {s}" for p, s in want.items()
                       if p in got and tuple(np.shape(got[p])) != tuple(s))
    bad_dtype = sorted("/".join(p) for p, v in got.items() if np.dtype(v.dtype) != np.float32)
    if missing or extra or bad_shape or bad_dtype:
        raise ValueError(f"vision LoRA tree mismatch: missing={missing[:5]} ({len(missing)}) extra={extra[:5]} "
                         f"shape={bad_shape[:5]} dtype={bad_dtype[:5]}")
    return {"n_leaves": len(got), "n_params": lora_param_count(vlora)}


def init_vision_delta_params(vision_config, *, last_blocks: int = 0) -> dict:
    """Full-rank float32 deltas (zeros) of every trained vision Linear of the last ``last_blocks`` blocks (0 = all):
    ``{"<j>": {"attn": {"qkv": {"delta": [in, out]}, ...}, "mlp": {...}}}``. At zero the tower is the frozen tower."""
    tree: Dict[str, Any] = {}
    for j in vision_lora_blocks(vision_config, last_blocks):
        for m in vision_lora_modules(vision_config, 1, 1.0):            # the modules and their dims; rank unused
            node = tree.setdefault(str(j), {})
            for k in m.path:
                node = node.setdefault(k, {})
            node[VISION_DELTA_LEAF] = jnp.zeros((m.in_dim, m.out_dim), dtype=jnp.float32)
    return tree


def check_vision_delta_tree(vdelta: Mapping, vision_config, *, last_blocks: int = 0) -> dict:
    """Shapes + float32 dtype of every vision delta; raises on any deviation. Returns counts."""
    want = {}
    for j in vision_lora_blocks(vision_config, last_blocks):
        for m in vision_lora_modules(vision_config, 1, 1.0):
            want[(str(j),) + m.path + (VISION_DELTA_LEAF,)] = (m.in_dim, m.out_dim)
    got = dict(tree_paths(vdelta))
    missing = sorted("/".join(p) for p in want if p not in got)
    extra = sorted("/".join(p) for p in got if p not in want)
    bad_shape = sorted(f"{'/'.join(p)} {np.shape(got[p])} != {s}" for p, s in want.items()
                       if p in got and tuple(np.shape(got[p])) != tuple(s))
    bad_dtype = sorted("/".join(p) for p, v in got.items() if np.dtype(v.dtype) != np.float32)
    if missing or extra or bad_shape or bad_dtype:
        raise ValueError(f"vision delta tree mismatch: missing={missing[:5]} ({len(missing)}) extra={extra[:5]} "
                         f"shape={bad_shape[:5]} dtype={bad_dtype[:5]}")
    return {"n_leaves": len(got), "n_params": lora_param_count(vdelta)}


def merged_vision_kernels_f32(visual: Mapping, vlora: Mapping, vision_config, *, rank: int = 0,
                              alpha: float = 0.0) -> dict:
    """``kernel + (A @ B) * scale + delta`` in float32 for every trained vision Linear (export): the adapters
    (``lora_A`` / ``lora_B``, scale alpha / rank) and / or the full-rank ``delta`` of vision_full, whichever leaves the
    tree holds. {path: merged kernel} with the frozen ``visual`` tree's paths. The trained blocks are the ones the
    tree holds; a module without either kind of leaf is refused (nothing is dropped in silence)."""
    out = {}
    blocks = sorted((int(j) for j in vlora), key=int)
    if not blocks or blocks[0] < 0 or blocks[-1] >= int(vision_config.depth):
        raise ValueError(f"vision adapters of blocks {blocks[:3]}..{blocks[-3:]} for a tower of "
                         f"{int(vision_config.depth)} blocks")
    scale = float(alpha) / float(rank) if rank else None
    for j in blocks:
        for path in VISION_LORA_TARGETS:
            node_f, node_l = visual[str(j)], vlora[str(j)]
            for k in path:
                node_f, node_l = node_f[k], node_l[k]
            W = np.asarray(node_f["kernel"], np.float32)
            if "lora_A" in node_l:
                if scale is None:
                    raise ValueError(f"block {j} {'/'.join(path)}: adapter leaves but no rank / alpha to scale them")
                W = W + np.matmul(np.asarray(node_l["lora_A"], np.float32),
                                  np.asarray(node_l["lora_B"], np.float32)) * np.float32(scale)
            if VISION_DELTA_LEAF in node_l:
                W = W + np.asarray(node_l[VISION_DELTA_LEAF], np.float32)
            if "lora_A" not in node_l and VISION_DELTA_LEAF not in node_l:
                raise ValueError(f"block {j} {'/'.join(path)}: neither adapter nor delta leaves")
            out[(str(j),) + path + ("kernel",)] = W
    return out
