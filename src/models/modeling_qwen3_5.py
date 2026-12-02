"""Qwen3.5 (hybrid Gated-DeltaNet / gated full attention, Qwen3-VL vision tower) in Flax linen, as an embedding model.

Reference semantics: HuggingFace transformers v5.2.0 ``models/qwen3_5/modeling_qwen3_5.py`` (eager attention,
torch GDN fallback), proven by conversion/parity_qwen35_*.py:
  * decoder: ``[linear_attention x3, full_attention] x6`` (config.layer_types); pre-norm residual blocks;
    RMSNorm with a ``(1 + w)`` weight computed in float32; MLP ``down(silu(gate(x)) * up(x))``.
  * GDN layer: in_proj_qkv / in_proj_z / in_proj_b / in_proj_a -> ``gated_delta_rule.gdn_mixer_core``
    (segment-aware conv + gates + delta rule + gated RMSNorm, HF-exact) -> out_proj.
  * full attention: q_proj -> [B, L, H, 2*hd] -> (query | gate); (1+w) q_norm/k_norm BEFORE RoPE; partial rotary on
    the first ``head_dim * partial_rotary_factor`` dims with HF half-half ``rotate_half``; interleaved M-RoPE
    frequencies (T/H/W); GQA; softmax in >= float32; ``out * sigmoid(gate)`` -> o_proj.
  * vision: the legacy ``modeling_qwen3_vl.FlaxQwen3VLVisionTransformer`` (imported, never edited) with
    ``deepstack_visual_indexes=()`` and ``merger_gelu_approximate=False`` (HF merger: exact GELU). Position-embedding
    interpolation indices/weights and rotary cos/sin are built on the host (``build_vision_inputs``); the
    interpolation itself gathers from the ``visual/pos_embed`` param in-graph, so everything is jittable with static
    shapes and pos_embed stays trainable.
  * vision features replace the ``<|image_pad|>`` embeddings in row-major order (HF ``masked_scatter``).

Two attention layouts, one param tree:
  * unpacked: one document per row, RIGHT padding, ``attention_mask [B, L]``; causal & key-not-pad bias;
    GDN ``seg = attention_mask``.
  * packed: ``segment_ids [B, L]`` (<= 0 pad, maximal runs of equal ids = documents, packer writes 1..K
    contiguously); causal & same-run bias; GDN ``seg = segment_ids``; ``position_ids`` from
    ``qwen35_positions.packed_position_ids`` (per-document restart).
  Contract (tested): a document packed with others == the same document alone (unpacked).

Embedding (``FlaxQwen35ForEmbedding``): post-final-norm hidden state at the ``<embedding>`` position, L2 in float32.
Unpacked: ``attention_mask.sum(1) - 1`` (WeMM ``embedding()``); packed: explicit ``doc_emb_pos [B, M]`` (-1 = empty).

Dtype policy: activations in ``dtype`` (compute); params keep whatever dtype they are stored in (``param_dtype``
only matters for fresh init) and are cast at use; RMSNorm (1+w), gated RMSNorm, A_log / dt_bias gates, the delta
rule, RoPE tables, attention softmax and the final L2 run in ``promote_types(dtype, float32)``: float32 for bf16 /
f32 compute (HF), float64 for float64 parity runs (no hard float32 casts in this file). The only float32-valued
constants in every dtype are HF's: ``inv_freq`` tables and the vision pos-embed interpolation weights.
NOTE: the imported legacy vision attention calls ``jax.nn.dot_product_attention``, whose softmax is always float32;
float64 parity runs override it (conversion/parity_qwen35_dump_flax.py ``--dtype float64``).

Param tree (see conversion/convert_qwen35_hf_to_flax.py for the HF key map):
  embed_tokens/embedding
  layers_{i}/{input_layernorm,post_attention_layernorm}/weight, layers_{i}/mlp/{gate,up,down}_proj/kernel
  layers_{i}/linear_attn/{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}/kernel,
      layers_{i}/linear_attn/conv1d/kernel [K, C], layers_{i}/linear_attn/{A_log,dt_bias}, .../norm/weight
  layers_{i}/self_attn/{q,k,v,o}_proj/kernel, layers_{i}/self_attn/{q,k}_norm/weight
  norm/weight
  visual/...  (legacy Qwen3-VL vision names: patch_embed/proj, pos_embed/embedding, {j}/attn/qkv, merger/...)

Training-path options (defaults keep the CPU-parity behaviour; see src/openembed/model_tpu.py for the TPU train model):
  * ``text_config.attention_impl``: "xla" (default) | "xla_sdpa" (jax.nn.dot_product_attention + boolean segment mask)
    | "flash_bf16ctx" (Pallas flash, explicit SegmentIds, causal, bf16 precision context).
  * ``text_config.remat`` / ``remat_policy`` / ``remat_prevent_cse`` (False only inside a scan).
  * LoRA: ``lora_rank`` (0 = plain Dense, bit-identical), ``lora_alpha`` (scale alpha/rank for every target),
    ``lora_targets`` (module names), per-module rank ``min(lora_rank, in, out)`` (``lora_rank_for``).
"""
from __future__ import annotations

import dataclasses
from functools import lru_cache, partial
from typing import Any, Dict, Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.ad_checkpoint import checkpoint_name

from .configuration_qwen3_5 import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    Qwen35Config,
    Qwen35TextConfig,
    Qwen35VisionConfig,
)
from .gated_delta_rule import gated_rms_norm, gdn_mixer_core, segment_runs
from .lora import LoRADense

__all__ = [
    "rms_norm_one_plus",
    "rope_inv_freq",
    "mrope_frequency_select",
    "mrope_cos_sin",
    "rotate_half",
    "apply_partial_rotary",
    "build_attention_bias",
    "build_attention_mask",
    "attention_run_ids",
    "build_attention_aux",
    "flash_attention_bf16ctx",
    "gqa_attention_dense",
    "qwen35_attention",
    "lora_rank_for",
    "insert_modal_features",
    "torch_linspace_f32",
    "build_vision_inputs",
    "l2_normalize_f32",
    "FlaxQwen35RMSNorm",
    "FlaxQwen35RMSNormGated",
    "FlaxQwen35GatedDeltaNet",
    "FlaxQwen35Attention",
    "FlaxQwen35MLP",
    "FlaxQwen35DecoderLayer",
    "FlaxQwen35ModelModule",
    "FlaxQwen35ForEmbedding",
    "init_qwen35_params",
    "cast_floating",
]


# ======================================================================================================================
# functional pieces
# ======================================================================================================================
def rms_norm_one_plus(x, weight, eps=1e-6):
    """HF ``Qwen3_5RMSNorm``: ``(x32 * rsqrt(mean(x32^2) + eps) * (1 + w32)).astype(x.dtype)``."""
    fdt = jnp.promote_types(x.dtype, jnp.float32)
    x32 = x.astype(fdt)
    y = x32 * lax.rsqrt(jnp.mean(x32 * x32, axis=-1, keepdims=True) + eps)
    y = y * (1.0 + weight.astype(fdt))
    return y.astype(x.dtype)


def _f32_inv_freq(theta: float, dim: int) -> np.ndarray:
    """``1 / theta ** (arange(0, dim, 2) / dim)`` with HF's float32 op order (exponent, pow and division in f32)."""
    exps = np.arange(0, dim, 2, dtype=np.int64).astype(np.float32) / np.float32(dim)
    return (np.float32(1.0) / np.power(np.float32(theta), exps)).astype(np.float32)


@lru_cache(maxsize=None)
def rope_inv_freq(text_config: Qwen35TextConfig) -> np.ndarray:
    """Text RoPE inverse frequencies over ``rotary_dim = head_dim * partial_rotary_factor`` dims (float32 [dim/2])."""
    return _f32_inv_freq(text_config.rope_theta, text_config.rotary_dim)


@lru_cache(maxsize=None)
def mrope_frequency_select(text_config: Qwen35TextConfig) -> np.ndarray:
    """HF ``apply_interleaved_mrope``: frequency index i takes H when ``i % 3 == 1 and i < 3*sec[1]``, W when
    ``i % 3 == 2 and i < 3*sec[2]``, else T. Returns int32 [dim/2] with values 0 (T), 1 (H), 2 (W)."""
    half = text_config.rotary_dim // 2
    sel = np.zeros(half, dtype=np.int32)
    for axis, offset in ((1, 1), (2, 2)):
        sel[offset: text_config.mrope_section[axis] * 3: 3] = axis
    return sel


def mrope_cos_sin(position_ids, text_config: Qwen35TextConfig, dtype):
    """position_ids [3, B, L] -> (cos, sin) [B, L, rotary_dim] in ``dtype``.

    The tables are computed in ``promote_types(dtype, float32)`` (HF: float32 under disabled autocast, then
    ``.to(x.dtype)``), so float64 parity runs get float64 tables. ``inv_freq`` keeps HF's float32 values."""
    fdt = jnp.promote_types(dtype, jnp.float32)
    inv = jnp.asarray(rope_inv_freq(text_config)).astype(fdt)
    sel = jnp.asarray(mrope_frequency_select(text_config))
    freqs = jnp.asarray(position_ids).astype(fdt)[..., None] * inv  # [3, B, L, half]
    f = jnp.where(sel == 1, freqs[1], jnp.where(sel == 2, freqs[2], freqs[0]))  # [B, L, half]
    emb = jnp.concatenate([f, f], axis=-1)
    return jnp.cos(emb).astype(dtype), jnp.sin(emb).astype(dtype)


def rotate_half(x):
    """HF ``rotate_half``: ``cat(-x[..., d/2:], x[..., :d/2])`` (half-half pairing, NOT even/odd)."""
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def apply_partial_rotary(q, k, cos, sin):
    """HF ``apply_rotary_pos_emb`` on [B, L, H, hd] tensors with cos/sin [B, L, rot]; dims >= rot pass through."""
    rot = cos.shape[-1]
    cos = cos[:, :, None, :]
    sin = sin[:, :, None, :]

    def one(x):
        x_rot, x_pass = x[..., :rot], x[..., rot:]
        return jnp.concatenate([x_rot * cos + rotate_half(x_rot) * sin, x_pass], axis=-1)

    return one(q), one(k)


def build_attention_bias(batch_size: int, seq_len: int, attention_mask=None, segment_ids=None):
    """Additive float32 bias [B, 1, L, L]: 0 where allowed, ``finfo(float32).min`` elsewhere (HF eager mask).

    unpacked: causal & ``attention_mask[k] > 0``;  packed: causal & ``run[q] == run[k]`` (``segment_runs``; pads
    form their own runs, so no row is ever fully masked).
    """
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))[None]
    if segment_ids is not None:
        run, _, _ = segment_runs(segment_ids)
        allowed = causal & (run[:, :, None] == run[:, None, :])
    elif attention_mask is not None:
        allowed = causal & (jnp.asarray(attention_mask)[:, None, :] > 0)
    else:
        allowed = jnp.broadcast_to(causal, (batch_size, seq_len, seq_len))
    return jnp.where(allowed, jnp.float32(0.0), jnp.finfo(jnp.float32).min)[:, None, :, :]


def gqa_attention_dense(q, k, v, bias):
    """HF ``eager_attention_forward`` semantics without materialising ``repeat_kv``.

    q [B, L, H, hd], k/v [B, L, KV, hd], bias [B, 1, L, L] (additive). Logits and softmax run in
    ``promote_types(q.dtype, float32)`` (HF: ``softmax(..., dtype=float32)``; float64 stays float64, unlike
    ``jax.nn.dot_product_attention`` which always casts the softmax to float32), probabilities are cast back to
    ``v.dtype`` before the value mix (HF: ``.to(query.dtype)``). Query head ``kv * G + g`` attends with key/value
    head ``kv`` (== ``repeat_kv``).
    """
    B, L, H, hd = q.shape
    KV = k.shape[2]
    if H % KV:
        raise ValueError(f"num heads {H} not a multiple of kv heads {KV}")
    G = H // KV
    fdt = jnp.promote_types(q.dtype, jnp.float32)
    qg = q.reshape(B, L, KV, G, hd).astype(fdt)
    logits = jnp.einsum("bqkgd,bskd->bkgqs", qg, k.astype(fdt)) * jnp.asarray(hd ** -0.5, fdt)
    if bias is not None:
        logits = logits + jnp.asarray(bias)[:, :, None].astype(fdt)  # [B, 1, 1, L, L]
    probs = jax.nn.softmax(logits, axis=-1).astype(v.dtype)
    out = jnp.einsum("bkgqs,bskd->bqkgd", probs, v)
    return out.reshape(B, L, H, hd)


def build_attention_mask(batch_size: int, seq_len: int, attention_mask=None, segment_ids=None):
    """Boolean mask [B, 1, L, L] (True = attend): ``tril & run[q] == run[k]`` with canonical runs of ``segment_ids``
    (packed) or of ``attention_mask`` (unpacked: the valid prefix is one run, trailing pads another). Explicit
    segments only - never inferred from a dense bias. Valid tokens see exactly what ``build_attention_bias`` allows."""
    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=bool))[None]
    seg = segment_ids if segment_ids is not None else attention_mask
    if seg is None:
        return jnp.broadcast_to(causal, (batch_size, seq_len, seq_len))[:, None]
    run, _, _ = segment_runs(jnp.asarray(seg))
    return (causal & (run[:, :, None] == run[:, None, :]))[:, None, :, :]


def attention_run_ids(batch_size: int, seq_len: int, attention_mask=None, segment_ids=None):
    """Canonical 1-based run ids [B, L] (int32) for the flash path (same runs as ``build_attention_mask``)."""
    seg = segment_ids if segment_ids is not None else attention_mask
    if seg is None:
        return jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    run, _, _ = segment_runs(jnp.asarray(seg))
    return run


def build_attention_aux(impl: str, batch_size: int, seq_len: int, attention_mask=None, segment_ids=None):
    """What ``qwen35_attention(impl)`` consumes as its ``bias`` argument: the float32 additive bias ("xla"), the boolean
    mask ("xla_sdpa") or the run ids ("flash_bf16ctx")."""
    if impl == "xla" or impl == "flash_tpu":
        return build_attention_bias(batch_size, seq_len, attention_mask=attention_mask, segment_ids=segment_ids)
    if impl == "xla_sdpa":
        return build_attention_mask(batch_size, seq_len, attention_mask=attention_mask, segment_ids=segment_ids)
    if impl in ("flash_bf16ctx", "splash_bf16ctx"):
        return attention_run_ids(batch_size, seq_len, attention_mask=attention_mask, segment_ids=segment_ids)
    raise ValueError(f"unknown attention impl {impl!r}")


_FLASH_CTX_CACHE: Dict[Tuple, Any] = {}


def _flash_under_bf16_precision(sm_scale: float, causal: bool = True):
    """Pallas flash whose forward AND backward kernels are traced under ``jax.default_matmul_precision("bfloat16")``
    (from benchmarks/tpu_attn_segment_bench.py ``_flash_under_precision``). A plain ``with`` block is not enough:
    custom_vjp backward rules are traced after the primal returns, so the VJP is taken and replayed inside the context.
    bf16 q/k/v under the process-wide float32 hint otherwise fail to compile (MosaicError "Bad lhs type")."""
    key = (float(sm_scale), bool(causal))
    if key in _FLASH_CTX_CACHE:
        return _FLASH_CTX_CACHE[key]
    from jax.experimental.pallas.ops.tpu.flash_attention import SegmentIds, flash_attention

    def call(q, k, v, run):
        return flash_attention(q, k, v, ab=None, segment_ids=SegmentIds(q=run, kv=run), causal=causal,
                               sm_scale=sm_scale)

    @jax.custom_vjp
    def f(q, k, v, run):
        with jax.default_matmul_precision("bfloat16"):
            return call(q, k, v, run)

    def fwd(q, k, v, run):
        with jax.default_matmul_precision("bfloat16"):
            out, vjp_fn = jax.vjp(lambda a, b, c: call(a, b, c, run), q, k, v)
        return out, vjp_fn

    def bwd(vjp_fn, ct):
        with jax.default_matmul_precision("bfloat16"):
            dq, dk, dv = vjp_fn(ct)
        return dq, dk, dv, None

    f.defvjp(fwd, bwd)
    _FLASH_CTX_CACHE[key] = f
    return f


def flash_attention_bf16ctx(q, k, v, run, *, pad_multiple: int = 128):
    """Segment-causal GQA flash attention (single device; call it inside shard_map). q [B, L, H, hd] bf16, k/v
    [B, L, KV, hd], run [B, L] canonical run ids (``attention_run_ids``) -> [B, L, H, hd] in q's dtype.
    k/v are repeated to H heads; time is padded to ``pad_multiple`` with run id 0 (a run of its own)."""
    B, L, H, hd = q.shape
    KV = k.shape[2]
    in_dtype = q.dtype
    if H != KV:
        k = jnp.repeat(k, H // KV, axis=2)
        v = jnp.repeat(v, H // KV, axis=2)
    Lp = -(-L // pad_multiple) * pad_multiple
    pad = Lp - L
    q, k, v = (jnp.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
    run = jnp.asarray(run, jnp.int32)
    if pad:
        widths = ((0, 0), (0, 0), (0, pad), (0, 0))
        q, k, v = (jnp.pad(t, widths) for t in (q, k, v))
        run = jnp.pad(run, ((0, 0), (0, pad)), constant_values=0)
    out = _flash_under_bf16_precision(float(hd) ** -0.5, causal=True)(q, k, v, run)
    out = out[:, :, :L, :]
    return jnp.transpose(out, (0, 2, 1, 3)).astype(in_dtype)


_SPLASH_CACHE: Dict[Tuple, Any] = {}


def _splash_settings(block=None, fused_bwd=None):
    """Block size / fused-backward switch (env overrides exist for benchmarking; they change the program)."""
    import os
    b = int(block if block is not None else os.environ.get("OPENEMBED_SPLASH_BLOCK", "512"))
    f = bool(int(fused_bwd if fused_bwd is not None else os.environ.get("OPENEMBED_SPLASH_FUSED_BWD", "1")))   # fused: 21.3 vs 26.2 ms (2026-09-23)
    return b, f


def _splash_under_bf16_precision(seq_len: int, n_rep: int, block: int, fused_bwd: bool, interpret: bool = False):
    """Causal splash MQA kernel for one KV head and its ``n_rep`` query heads, vmapped over (bins, KV heads), with
    forward AND backward traced under a local bfloat16 matmul precision (same reason as the flash wrapper: bf16
    operands do not compile under the process-wide float32 hint). Cached by shape."""
    key = (int(seq_len), int(n_rep), int(block), bool(fused_bwd), bool(interpret))
    if key in _SPLASH_CACHE:
        return _SPLASH_CACHE[key]
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as SK
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as SM

    b = int(min(block, seq_len))
    mask = SM.MultiHeadMask([SM.CausalMask((seq_len, seq_len)) for _ in range(n_rep)])
    sizes = SK.BlockSizes(block_q=b, block_kv=b, block_kv_compute=b, block_q_dkv=b, block_kv_dkv=b,
                          block_kv_dkv_compute=b, block_q_dq=None if fused_bwd else b,
                          block_kv_dq=None if fused_bwd else b, use_fused_bwd_kernel=fused_bwd)
    # The kernel object holds its block-mask metadata as arrays. Built inside a jit trace those would be tracers,
    # and caching them leaks them into the next trace (UnexpectedTracerError, 2026-09-23): build them eagerly.
    with jax.ensure_compile_time_eval():
        kernel = SK.make_splash_mqa_single_device(mask, block_sizes=sizes, interpret=interpret)

    def call(q, k, v, run):                      # q [B, KV, rep, L, hd]; k/v [B, KV, L, hd]; run [B, L]
        def one(qg, kg, vg, r):
            return kernel(qg, kg, vg, segment_ids=SK.SegmentIds(q=r, kv=r))
        per_kv = jax.vmap(one, in_axes=(0, 0, 0, None))
        return jax.vmap(per_kv, in_axes=(0, 0, 0, 0))(q, k, v, run)

    @jax.custom_vjp
    def f(q, k, v, run):
        with jax.default_matmul_precision("bfloat16"):
            return call(q, k, v, run)

    def fwd(q, k, v, run):
        with jax.default_matmul_precision("bfloat16"):
            out, vjp_fn = jax.vjp(lambda a, b_, c: call(a, b_, c, run), q, k, v)
        return out, vjp_fn

    def bwd(vjp_fn, ct):
        with jax.default_matmul_precision("bfloat16"):
            dq, dk, dv = vjp_fn(ct)
        return dq, dk, dv, None

    f.defvjp(fwd, bwd)
    _SPLASH_CACHE[key] = f
    return f


def splash_attention_bf16ctx(q, k, v, run, *, block=None, fused_bwd=None, interpret=None):
    """Segment-causal GQA attention with the Pallas SPLASH kernel (single device; call it inside shard_map).
    q [B, L, H, hd], k/v [B, L, KV, hd], run [B, L] canonical run ids (``attention_run_ids``) -> [B, L, H, hd] in q's
    dtype. Native GQA: each KV head is shared by its H/KV query heads through the MQA kernel (no repeat of k/v);
    query head h uses KV head h // (H/KV), exactly HF ``repeat_kv``. Splash takes no softmax scale, so q is scaled
    by hd**-0.5 first (a power of two for hd=256: exact). Time is padded to the block with run id 0 (its own run)."""
    import os
    if interpret is None:                                   # CPU tests: OPENEMBED_PALLAS_INTERPRET=1
        interpret = os.environ.get("OPENEMBED_PALLAS_INTERPRET", "0") == "1"
    B, L, H, hd = q.shape
    KV = k.shape[2]
    rep = H // KV
    block, fused_bwd = _splash_settings(block, fused_bwd)
    in_dtype = q.dtype
    q = q * jnp.asarray(float(hd) ** -0.5, q.dtype)
    blk = max(128, min(block, -(-L // 128) * 128))
    Lp = -(-L // blk) * blk
    pad = Lp - L
    q = jnp.transpose(q, (0, 2, 1, 3)).reshape(B, KV, rep, L, hd)
    k, v = (jnp.transpose(t, (0, 2, 1, 3)) for t in (k, v))       # [B, KV, L, hd]
    run = jnp.asarray(run, jnp.int32)
    if pad:
        q = jnp.pad(q, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
        k, v = (jnp.pad(t, ((0, 0), (0, 0), (0, pad), (0, 0))) for t in (k, v))
        run = jnp.pad(run, ((0, 0), (0, pad)), constant_values=0)
    out = _splash_under_bf16_precision(Lp, rep, blk, fused_bwd, interpret)(q, k, v, run)   # [B, KV, rep, Lp, hd]
    out = out[..., :L, :].reshape(B, H, L, hd)
    return jnp.transpose(out, (0, 2, 1, 3)).astype(in_dtype)


def qwen35_attention(q, k, v, bias, *, segment_ids=None, attention_mask=None, impl: str = "xla"):
    """Causal GQA attention. q [B, L, H, hd], k/v [B, L, KV, hd] -> [B, L, H, hd].

    ``bias`` is ``build_attention_aux(impl, ...)``:
    ``impl="xla"``: ``gqa_attention_dense`` (logits + softmax in >= float32, GQA grouping identical to HF
    ``repeat_kv``) with the dense bias from ``build_attention_bias``.
    ``impl="xla_sdpa"``: ``jax.nn.dot_product_attention(q, k, v, mask=tril & same_run, implementation="xla")`` on the
    compute-dtype q/k/v with native GQA (its softmax runs in float32); ``bias`` is the boolean mask.
    ``impl="flash_bf16ctx"``: ``flash_attention_bf16ctx`` (Pallas, explicit SegmentIds, causal); ``bias`` is run ids.
    ``impl="splash_bf16ctx"``: ``splash_attention_bf16ctx`` (Pallas splash MQA per KV head, SegmentIds, causal).
    ``impl="flash_tpu"``: legacy hook name, not implemented.
    """
    if impl == "xla":
        return gqa_attention_dense(q, k, v, bias)
    if impl == "xla_sdpa":
        return jax.nn.dot_product_attention(q, k, v, mask=bias, implementation="xla")
    if impl == "flash_bf16ctx":
        return flash_attention_bf16ctx(q, k, v, bias)
    if impl == "splash_bf16ctx":
        return splash_attention_bf16ctx(q, k, v, bias)
    if impl == "flash_tpu":
        raise NotImplementedError(
            "attention_impl='flash_tpu' is the legacy hook name; use 'flash_bf16ctx' (Pallas flash with explicit "
            "SegmentIds, causal=True, bf16 precision context) or 'xla_sdpa'")
    raise ValueError(f"unknown attention impl {impl!r}")


def insert_modal_features(hidden, input_ids, features, token_id: int):
    """Replace the embeddings of ``token_id`` tokens with ``features [N, D]`` in row-major order (HF masked_scatter).

    With concrete (numpy) ``input_ids`` the token count is checked like HF; under jit the data pipeline must
    guarantee ``count(token_id) == N``.
    """
    B, L, D = hidden.shape
    N = features.shape[0]
    if isinstance(input_ids, np.ndarray):
        n_tok = int((input_ids == token_id).sum())
        if n_tok != N:
            raise ValueError(f"Image features and image tokens do not match, tokens: {n_tok}, features: {N}")
    if N == 0:
        return hidden
    mask = input_ids.reshape(-1) == token_id
    idx = jnp.clip(jnp.cumsum(mask.astype(jnp.int32)) - 1, 0, N - 1)
    gathered = features.astype(hidden.dtype)[idx]
    return jnp.where(mask[:, None], gathered, hidden.reshape(B * L, D)).reshape(B, L, D)


def torch_linspace_f32(start: float, end: float, steps: int) -> np.ndarray:
    """Bit-exact numpy emulation of ``torch.linspace(start, end, steps)`` (default float32, CPU, torch 2.8).

    torch fills the first ``steps // 2`` entries as ``start + step * i`` and the rest as ``end - step * (steps-1-i)``
    with ``step = float32((end - start) / (steps - 1))``, each entry rounded to float32 ONCE (fused arithmetic).
    ``np.linspace(..., dtype=float32)`` differs by 1 ulp at ~40% of (grid, steps) pairs, which shows up as ~2e-6
    in the interpolated vision position embeddings. Verified bitwise against torch 2.8.0 for grid sides
    {12, 32, 48, 60} x steps 1..599 (conversion/parity_qwen35_check_hf.py ``linspace-check``).
    """
    steps = int(steps)
    if steps < 1:
        return np.zeros((0,), np.float32)
    if steps == 1:
        return np.asarray([start], dtype=np.float32)
    i = np.arange(steps, dtype=np.float64)
    step = np.float64(np.float32((float(end) - float(start)) / (steps - 1)))
    lo = np.float64(start) + step * i  # exact in float64 (24-bit mantissa x small int)
    hi = np.float64(end) - step * (steps - 1 - i)
    return np.where(np.arange(steps) < steps // 2, lo, hi).astype(np.float32)


def build_vision_inputs(image_grid_thw, vision_config: Qwen35VisionConfig, dtype=np.float32) -> Dict[str, np.ndarray]:
    """Host-side, param-free vision inputs for ``[N_patches]`` patches of all images/videos in ``image_grid_thw``.

    Mirrors HF v5.2.0 ``Qwen3_5VisionModel.fast_pos_embed_interpolate`` / ``rot_pos_emb`` / ``cu_seqlens``:
      pos_idx  int32   [4, N]   bilinear corner indices into ``visual/pos_embed/embedding`` (merge-block order)
      pos_w    float32 [4, N]   matching weights (HF float32 arithmetic in every dtype: torch.linspace, .int(), 1 - d)
      rot_cos, rot_sin [N, head_dim] in ``promote_types(dtype, float32)`` (HF: ``outer(arange, inv_freq)`` in the
                                vision rotary buffer dtype; ``inv_freq`` itself keeps its float32 values)
      seg      int32   [N]      1-based attention segment per (image, frame) (HF cu_seqlens: one per frame)
    """
    vc = vision_config
    fdt = np.dtype(np.float64) if np.dtype(dtype) == np.float64 else np.dtype(np.float32)  # bf16/f16/f32 -> f32
    grid = np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    g = int(vc.num_position_embeddings ** 0.5)
    m = int(vc.spatial_merge_size)
    head_dim = vc.hidden_size // vc.num_heads
    inv = _f32_inv_freq(10000.0, head_dim // 2)
    one = np.float32(1.0)
    idx_parts, w_parts, rot_parts, seg_parts = [], [], [], []
    seg_id = 0
    for t, h, w in (tuple(int(x) for x in row) for row in grid):
        if h % m or w % m:
            raise ValueError(f"grid {t, h, w} not divisible by spatial_merge_size {m}")
        h_idxs = torch_linspace_f32(0, g - 1, h)
        w_idxs = torch_linspace_f32(0, g - 1, w)
        hf, wf = h_idxs.astype(np.int32), w_idxs.astype(np.int32)  # torch .int(): truncation
        hc, wc = np.minimum(hf + 1, g - 1), np.minimum(wf + 1, g - 1)
        dh, dw = h_idxs - hf.astype(np.float32), w_idxs - wf.astype(np.float32)
        bh, bhc = hf * g, hc * g
        idx = np.stack([(bh[:, None] + wf[None]).ravel(), (bh[:, None] + wc[None]).ravel(),
                        (bhc[:, None] + wf[None]).ravel(), (bhc[:, None] + wc[None]).ravel()])
        wts = np.stack([((one - dh)[:, None] * (one - dw)[None]).ravel(), ((one - dh)[:, None] * dw[None]).ravel(),
                        (dh[:, None] * (one - dw)[None]).ravel(), (dh[:, None] * dw[None]).ravel()]).astype(np.float32)

        def to_blocks(a):  # [4, h*w] raster -> repeat t -> (t, h/m, w/m, m, m) order
            a = np.tile(a, (1, t)).reshape(a.shape[0], t, h // m, m, w // m, m)
            return a.transpose(0, 1, 2, 4, 3, 5).reshape(a.shape[0], -1)

        idx_parts.append(to_blocks(idx).astype(np.int32))
        w_parts.append(to_blocks(wts))
        br, bc, ir, ic = np.meshgrid(np.arange(h // m), np.arange(w // m), np.arange(m), np.arange(m), indexing="ij")
        coords = np.stack([(br * m + ir).ravel(), (bc * m + ic).ravel()], axis=-1)
        coords = np.tile(coords, (t, 1))
        table = np.arange(max(h, w)).astype(fdt)[:, None] * inv.astype(fdt)[None, :]
        rot_parts.append(table[coords].reshape(coords.shape[0], -1))
        for _ in range(t):
            seg_id += 1
            seg_parts.append(np.full(h * w, seg_id, dtype=np.int32))
    if not idx_parts:
        raise ValueError("empty image_grid_thw")
    rot = np.concatenate(rot_parts, axis=0)
    emb = np.concatenate([rot, rot], axis=-1)
    return dict(pos_idx=np.concatenate(idx_parts, axis=1), pos_w=np.concatenate(w_parts, axis=1),
                rot_cos=np.cos(emb).astype(fdt), rot_sin=np.sin(emb).astype(fdt),
                seg=np.concatenate(seg_parts))


def l2_normalize_f32(x, eps=1e-12):
    """``F.normalize`` in ``promote_types(x.dtype, float32)`` (float32 for bf16/f32 compute, float64 in float64
    parity runs) with the max INSIDE the sqrt (finite gradient at 0)."""
    x = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    return x / jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), eps * eps))


def cast_floating(tree, dtype):
    """Cast every floating leaf of a param tree (e.g. bf16-stored params -> float32 for CPU parity)."""
    return jax.tree_util.tree_map(
        lambda a: a.astype(dtype) if jnp.issubdtype(jnp.asarray(a).dtype, jnp.floating) else a, tree)


def lora_rank_for(text_config: Qwen35TextConfig, name: str, in_dim: int, out_dim: int) -> Tuple[int, float]:
    """LoRA (rank, alpha) for one Linear: rank ``min(lora_rank, in, out)`` if ``name`` is a target (else 0), and an
    alpha that keeps ``alpha / rank == lora_alpha / lora_rank`` for rank-clipped modules (GDN in_proj_a/b: 2048->16)."""
    r = int(text_config.lora_rank)
    if r <= 0 or name not in text_config.lora_targets:
        return 0, float(text_config.lora_alpha)
    r_eff = int(min(r, in_dim, out_dim))
    return r_eff, float(text_config.lora_alpha) * r_eff / r


def _lora_dense(text_config: Qwen35TextConfig, name: str, in_dim: int, out_dim: int, **kw):
    rank, alpha = lora_rank_for(text_config, name, in_dim, out_dim)
    return LoRADense(out_dim, lora_rank=rank, lora_alpha=alpha, lora_init_scale=text_config.lora_init_scale,
                     full_delta=bool(getattr(text_config, "llm_full", False)), name=name, **kw)


# Named per-layer residuals (``checkpoint_name``; identity ops, nothing in the lowered program unless a policy saves
# them). Saving a projection output lets the backward skip re-running that matmul; the frozen-weight backward itself
# (dX = dY W^T) never needs the forward activations, so what a layer recomputes under a policy is only what is NOT
# saved. Bytes per token per layer (bf16, Qwen3.5-2B): mlp_gate / mlp_up 12,288 each; attn_q 8,192, attn_k / attn_v
# 1,024; gdn_qkv 12,288, gdn_z 4,096, gdn_a / gdn_b 32.
REMAT_NAMES_MLP = ("mlp_gate", "mlp_up")
REMAT_NAMES_PROJ = REMAT_NAMES_MLP + ("attn_q", "attn_k", "attn_v", "gdn_qkv", "gdn_z", "gdn_a", "gdn_b")
REMAT_POLICIES = ("nothing_saveable", "dots_saveable", "dots_with_no_batch_dims_saveable", "save_mlp", "save_proj")


def _remat_policy(name: str):
    name = str(name).lower()
    if name in ("none", "full", ""):
        return None
    if name == "nothing_saveable":
        return jax.checkpoint_policies.nothing_saveable
    if name == "dots_saveable":
        return jax.checkpoint_policies.dots_saveable
    if name == "dots_with_no_batch_dims_saveable":
        return jax.checkpoint_policies.dots_with_no_batch_dims_saveable
    if name == "save_mlp":
        return jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES_MLP)
    if name == "save_proj":
        return jax.checkpoint_policies.save_only_these_names(*REMAT_NAMES_PROJ)
    raise ValueError(f"unknown remat_policy {name!r}")


# ======================================================================================================================
# modules
# ======================================================================================================================
class FlaxQwen35RMSNorm(nn.Module):
    """HF ``Qwen3_5RMSNorm`` (``1 + weight``, weight init 0, math in float32)."""
    dim: int
    eps: float = 1e-6
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        w = self.param("weight", nn.initializers.zeros, (self.dim,), self.param_dtype)
        return rms_norm_one_plus(x, w, self.eps)


class FlaxQwen35RMSNormGated(nn.Module):
    """HF ``Qwen3_5RMSNormGated`` (plain ``weight``, norm-before-gate, silu gate) via the kernel's ``gated_rms_norm``.
    Inside the GDN layer the same weight is consumed by ``gdn_mixer_core``."""
    dim: int
    eps: float = 1e-6
    param_dtype: Any = jnp.float32

    def setup(self):
        self.weight = self.param("weight", nn.initializers.ones, (self.dim,), self.param_dtype)

    def __call__(self, x, gate):
        return gated_rms_norm(x, gate, self.weight, eps=self.eps)


class _ConvKernel(nn.Module):
    """Holds the depthwise causal conv weight in the kernel layout ``[K, C]`` (``hf_conv_weight_to_jax``)."""
    kernel_size: int
    channels: int
    param_dtype: Any = jnp.float32

    def setup(self):
        self.kernel = self.param("kernel", nn.initializers.lecun_normal(), (self.kernel_size, self.channels),
                                 self.param_dtype)

    def __call__(self):
        return self.kernel


def _a_log_init(rng, shape, dtype=jnp.float32):
    return jnp.log(jax.random.uniform(rng, shape, jnp.float32, 1.0, 16.0)).astype(dtype)


class FlaxQwen35GatedDeltaNet(nn.Module):
    """HF ``Qwen3_5GatedDeltaNet`` (no cache): projections here, everything in between in ``gdn_mixer_core``."""
    config: Qwen35TextConfig
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    def setup(self):
        c = self.config
        key_dim = c.linear_key_head_dim * c.linear_num_key_heads
        value_dim = c.linear_value_head_dim * c.linear_num_value_heads
        dense = partial(_lora_dense, c, use_bias=False, dtype=self.dtype, param_dtype=self.param_dtype)
        self.in_proj_qkv = dense("in_proj_qkv", c.hidden_size, 2 * key_dim + value_dim)
        self.in_proj_z = dense("in_proj_z", c.hidden_size, value_dim)
        self.in_proj_b = dense("in_proj_b", c.hidden_size, c.linear_num_value_heads)
        self.in_proj_a = dense("in_proj_a", c.hidden_size, c.linear_num_value_heads)
        self.conv1d = _ConvKernel(c.linear_conv_kernel_dim, 2 * key_dim + value_dim, self.param_dtype, name="conv1d")
        self.dt_bias = self.param("dt_bias", nn.initializers.ones, (c.linear_num_value_heads,), self.param_dtype)
        self.A_log = self.param("A_log", _a_log_init, (c.linear_num_value_heads,), self.param_dtype)
        self.norm = FlaxQwen35RMSNormGated(c.linear_value_head_dim, c.rms_norm_eps, self.param_dtype, name="norm")
        self.out_proj = dense("out_proj", value_dim, c.hidden_size)

    def __call__(self, hidden_states, seg):
        c = self.config
        x = hidden_states.astype(self.dtype)
        core = gdn_mixer_core(
            checkpoint_name(self.in_proj_qkv(x), "gdn_qkv"), checkpoint_name(self.in_proj_z(x), "gdn_z"),
            checkpoint_name(self.in_proj_a(x), "gdn_a"), checkpoint_name(self.in_proj_b(x), "gdn_b"),
            self.conv1d.kernel.astype(self.dtype), self.A_log, self.dt_bias, self.norm.weight, seg,
            impl=c.gdn_impl, chunk_size=c.gdn_chunk_size, num_k_heads=c.linear_num_key_heads,
            norm_eps=c.rms_norm_eps, skip_dead=c.gdn_skip_dead,
        )
        # TODO(TPU): wrap gdn_mixer_core in shard_map over the batch axis (the chunked kernel is per-row).
        return self.out_proj(core.astype(self.dtype))


class FlaxQwen35Attention(nn.Module):
    """HF ``Qwen3_5Attention`` (gated output, (1+w) q/k norms before partial M-RoPE, GQA)."""
    config: Qwen35TextConfig
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    def setup(self):
        c = self.config
        dense = partial(_lora_dense, c, use_bias=c.attention_bias, dtype=self.dtype, param_dtype=self.param_dtype)
        self.q_proj = dense("q_proj", c.hidden_size, c.num_attention_heads * c.head_dim * 2)
        self.k_proj = dense("k_proj", c.hidden_size, c.num_key_value_heads * c.head_dim)
        self.v_proj = dense("v_proj", c.hidden_size, c.num_key_value_heads * c.head_dim)
        self.o_proj = dense("o_proj", c.num_attention_heads * c.head_dim, c.hidden_size)
        self.q_norm = FlaxQwen35RMSNorm(c.head_dim, c.rms_norm_eps, self.param_dtype, name="q_norm")
        self.k_norm = FlaxQwen35RMSNorm(c.head_dim, c.rms_norm_eps, self.param_dtype, name="k_norm")

    def __call__(self, hidden_states, cos, sin, attn_bias, segment_ids=None, attention_mask=None):
        c = self.config
        x = hidden_states.astype(self.dtype)
        B, L, _ = x.shape
        H, KV, hd = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        qg = checkpoint_name(self.q_proj(x), "attn_q").reshape(B, L, H, 2 * hd)
        query, gate = qg[..., :hd], qg[..., hd:].reshape(B, L, H * hd)
        query = self.q_norm(query)
        key = self.k_norm(checkpoint_name(self.k_proj(x), "attn_k").reshape(B, L, KV, hd))
        value = checkpoint_name(self.v_proj(x), "attn_v").reshape(B, L, KV, hd)
        query, key = apply_partial_rotary(query, key, cos, sin)
        out = qwen35_attention(query, key, value, attn_bias, segment_ids=segment_ids, attention_mask=attention_mask,
                               impl=c.attention_impl)
        out = out.astype(self.dtype).reshape(B, L, H * hd) * jax.nn.sigmoid(gate)
        return self.o_proj(out)


class FlaxQwen35MLP(nn.Module):
    config: Qwen35TextConfig
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    def setup(self):
        c = self.config
        dense = partial(_lora_dense, c, use_bias=False, dtype=self.dtype, param_dtype=self.param_dtype)
        self.gate_proj = dense("gate_proj", c.hidden_size, c.intermediate_size)
        self.up_proj = dense("up_proj", c.hidden_size, c.intermediate_size)
        self.down_proj = dense("down_proj", c.intermediate_size, c.hidden_size)

    def __call__(self, x):
        x = x.astype(self.dtype)
        act = nn.silu(checkpoint_name(self.gate_proj(x), "mlp_gate"))     # same op order as before the names
        return self.down_proj(act * checkpoint_name(self.up_proj(x), "mlp_up"))


class FlaxQwen35DecoderLayer(nn.Module):
    config: Qwen35TextConfig
    layer_type: str = LINEAR_ATTENTION
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    def setup(self):
        c = self.config
        if self.layer_type == LINEAR_ATTENTION:
            self.linear_attn = FlaxQwen35GatedDeltaNet(c, self.dtype, self.param_dtype, name="linear_attn")
        elif self.layer_type == FULL_ATTENTION:
            self.self_attn = FlaxQwen35Attention(c, self.dtype, self.param_dtype, name="self_attn")
        else:
            raise ValueError(f"unknown layer_type {self.layer_type!r}")
        self.mlp = FlaxQwen35MLP(c, self.dtype, self.param_dtype, name="mlp")
        self.input_layernorm = FlaxQwen35RMSNorm(c.hidden_size, c.rms_norm_eps, self.param_dtype, name="input_layernorm")
        self.post_attention_layernorm = FlaxQwen35RMSNorm(c.hidden_size, c.rms_norm_eps, self.param_dtype,
                                                          name="post_attention_layernorm")

    def __call__(self, hidden_states, cos, sin, attn_bias, gdn_seg, segment_ids=None, attention_mask=None):
        hidden_states = hidden_states.astype(self.dtype)
        x = self.input_layernorm(hidden_states)
        if self.layer_type == LINEAR_ATTENTION:
            x = self.linear_attn(x, gdn_seg)
        else:
            x = self.self_attn(x, cos, sin, attn_bias, segment_ids, attention_mask)
        hidden_states = hidden_states + x
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


def _vision_tower_cls():
    """The legacy Qwen3-VL vision transformer, after checking it honours ``merger_gelu_approximate``."""
    from . import modeling_qwen3_vl as legacy  # heavy import (transformers.utils), only when vision is used

    merger_fields = {f.name for f in dataclasses.fields(legacy.FlaxQwen3VLPatchMerger)}
    if "gelu_approximate" not in merger_fields:
        raise ImportError("modeling_qwen3_vl.FlaxQwen3VLPatchMerger has no `gelu_approximate` field: the HF-exact "
                          "merger GELU is unavailable, Qwen3.5 vision parity would silently break")
    return legacy.FlaxQwen3VLVisionTransformer


class FlaxQwen35ModelModule(nn.Module):
    """Embeddings, vision insertion, decoder stack, final norm. Returns a dict (see ``__call__``)."""
    config: Qwen35Config
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    def setup(self):
        c = self.config
        t = c.text_config
        self.embed_tokens = nn.Embed(t.vocab_size, t.hidden_size, dtype=self.dtype, param_dtype=self.param_dtype,
                                     embedding_init=nn.initializers.normal(0.02), name="embed_tokens")
        layer_cls = FlaxQwen35DecoderLayer
        if t.remat:
            layer_cls = nn.remat(FlaxQwen35DecoderLayer, prevent_cse=t.remat_prevent_cse,
                                 policy=_remat_policy(t.remat_policy))
        self.layers = [layer_cls(t, t.layer_types[i], self.dtype, self.param_dtype, name=f"layers_{i}")
                       for i in range(t.num_hidden_layers)]
        self.norm = FlaxQwen35RMSNorm(t.hidden_size, t.rms_norm_eps, self.param_dtype, name="norm")
        if c.vision_config is not None:
            self.visual = _vision_tower_cls()(c.vision_config, dtype=self.dtype, name="visual")

    # ------------------------------------------------------------------------------------------------------ vision
    def encode_vision(self, pixel_values, vision_inputs=None, image_grid_thw=None):
        """pixel_values: HF layout ``[N, C*T*P*P]`` (processor output) with ``vision_inputs`` from
        ``build_vision_inputs`` (arrays; jittable), or a static numpy ``image_grid_thw`` (built here, eager only).
        A 5-D ``[1, T, H, W, C]`` single image is also accepted (grid ``(1, H/P, W/P)``).
        Returns merged features ``[N / merge**2, out_hidden_size]`` in ``dtype``."""
        vc = self.config.vision_config
        if vision_inputs is None:
            if image_grid_thw is None:
                raise ValueError("pass vision_inputs=build_vision_inputs(grid, vision_config) or image_grid_thw")
            vision_inputs = build_vision_inputs(np.asarray(image_grid_thw), vc, dtype=self.dtype)
        pv = pixel_values.astype(self.dtype)
        if pv.ndim == 2:
            pv = pv[None]
        table = self.visual.pos_embed.embedding.astype(self.dtype)
        idx, w = vision_inputs["pos_idx"], vision_inputs["pos_w"].astype(self.dtype)
        p = [table[idx[i]] * w[i][:, None] for i in range(4)]
        pos = (p[0] + p[1] + p[2] + p[3])[None]
        rot = (jnp.asarray(vision_inputs["rot_cos"])[None], jnp.asarray(vision_inputs["rot_sin"])[None])
        seg = vision_inputs.get("seg")
        seg = None if seg is None else jnp.asarray(seg)[None]
        if isinstance(vision_inputs.get("seg"), np.ndarray) and int(np.max(vision_inputs["seg"])) == 1:
            seg = None  # single segment: no bias needed
        feats, deepstack = self.visual(pv, external_pos_embeds=pos, external_rotary_emb=rot, vision_segment_ids=seg)
        if deepstack:
            raise AssertionError("Qwen3.5 vision tower must not produce deepstack features")
        return feats[0]

    # ------------------------------------------------------------------------------------------------------ forward
    def __call__(self, input_ids, attention_mask=None, position_ids=None, *, segment_ids=None, pixel_values=None,
                 vision_inputs=None, image_grid_thw=None, image_embeds=None, output_hidden_states: bool = False,
                 deterministic: bool = True):
        """
        input_ids [B, L]; attention_mask [B, L] (unpacked, right padding) or segment_ids [B, L] (packed);
        position_ids [3, B, L] (``qwen35_positions``; default: arange for unpacked, per-run arange for packed -
        correct for text-only rows only); pixel_values + vision_inputs/image_grid_thw, or precomputed image_embeds.

        Returns dict(last_hidden_state [B, L, D] (post final norm),
                     hidden_states (embeddings-after-vision, layer_0, ..., layer_{n-1}) pre-norm, if requested,
                     image_embeds [N, D] or None).
        """
        c = self.config
        t = c.text_config
        B, L = input_ids.shape
        h = self.embed_tokens(input_ids)
        if image_embeds is None and pixel_values is not None:
            image_embeds = self.encode_vision(pixel_values, vision_inputs, image_grid_thw)
        if image_embeds is not None:
            h = insert_modal_features(h, input_ids, image_embeds, c.image_token_id)

        if segment_ids is not None:
            gdn_seg = jnp.asarray(segment_ids)
        elif attention_mask is not None:
            gdn_seg = jnp.asarray(attention_mask)
        else:
            gdn_seg = jnp.ones((B, L), dtype=jnp.int32)
        bias = build_attention_aux(t.attention_impl, B, L, attention_mask=attention_mask, segment_ids=segment_ids)
        if position_ids is None:
            if segment_ids is None:
                position_ids = jnp.broadcast_to(jnp.arange(L, dtype=jnp.int32)[None, None], (3, B, L))
            else:
                _, _, start = segment_runs(segment_ids)
                ar = jnp.broadcast_to(jnp.arange(L, dtype=jnp.int32)[None], (B, L))
                first = lax.cummax(jnp.where(start, ar, 0), axis=1)
                position_ids = jnp.broadcast_to((ar - first)[None], (3, B, L))
        cos, sin = mrope_cos_sin(jnp.asarray(position_ids), t, self.dtype)

        hidden_states = (h,) if output_hidden_states else None
        for layer in self.layers:
            h = layer(h, cos, sin, bias, gdn_seg, segment_ids, attention_mask)
            if output_hidden_states:
                hidden_states = hidden_states + (h,)
        return dict(last_hidden_state=self.norm(h), hidden_states=hidden_states, image_embeds=image_embeds)


class FlaxQwen35ForEmbedding(FlaxQwen35ModelModule):
    """Same params as ``FlaxQwen35ModelModule``; adds the ``<embedding>``-token readout.

    unpacked: ``pos = attention_mask.sum(1) - 1`` (clamped at 0; L-1 without a mask) -> embeddings [B, D];
    packed:   ``doc_emb_pos [B, M]`` (-1 = empty slot; ``qwen35_positions.packed_doc_last_positions``)
              -> embeddings [B, M, D], empty slots are exactly 0.
    Adds ``embeddings`` (float32, L2-normalised), ``embedding_valid`` and ``embedding_token_ok`` (gathered token is
    ``<embedding>`` or the slot is empty) to the output dict.
    """

    def __call__(self, input_ids, attention_mask=None, position_ids=None, *, segment_ids=None, doc_emb_pos=None,
                 **kwargs):
        out = super().__call__(input_ids, attention_mask, position_ids, segment_ids=segment_ids, **kwargs)
        h = out["last_hidden_state"]
        B, L = input_ids.shape
        emb_id = self.config.embedding_token_id
        if segment_ids is None:
            if attention_mask is None:
                pos = jnp.full((B,), L - 1, dtype=jnp.int32)
            else:
                pos = jnp.maximum(jnp.sum(jnp.asarray(attention_mask), axis=1).astype(jnp.int32) - 1, 0)
            emb = h[jnp.arange(B), pos]
            valid = jnp.ones((B,), dtype=bool)
            tok_ok = input_ids[jnp.arange(B), pos] == emb_id
        else:
            if doc_emb_pos is None:
                raise ValueError("packed embedding readout needs doc_emb_pos [B, M]")
            dpos = jnp.asarray(doc_emb_pos)
            safe = jnp.clip(dpos, 0, L - 1)
            valid = dpos >= 0
            emb = jnp.take_along_axis(h, safe[..., None], axis=1)
            emb = jnp.where(valid[..., None], emb, 0)
            tok_ok = (jnp.take_along_axis(input_ids, safe, axis=1) == emb_id) | ~valid
        out.update(embeddings=l2_normalize_f32(emb), embedding_valid=valid, embedding_token_ok=tok_ok)
        return out


# ======================================================================================================================
# init helper
# ======================================================================================================================
def init_qwen35_params(config: Qwen35Config, rng=None, *, dtype=jnp.float32, param_dtype=jnp.float32,
                       abstract: bool = False):
    """Random params (or their abstract shapes/dtypes with ``abstract=True``) for ``FlaxQwen35ModelModule``.

    Uses a 1-image dummy input so every vision param (incl. ``patch_embed/proj``, created only by the 5-D conv
    path of the legacy patch embed) exists.
    """
    rng = jax.random.PRNGKey(0) if rng is None else rng
    module = FlaxQwen35ModelModule(config, dtype=dtype, param_dtype=param_dtype)
    vc = config.vision_config
    kwargs = {}
    if vc is not None:
        m = vc.spatial_merge_size
        ids = np.asarray([[config.vision_start_token_id, config.image_token_id, config.vision_end_token_id, 0]],
                         dtype=np.int32)
        pix = np.zeros((1, vc.temporal_patch_size, vc.patch_size * m, vc.patch_size * m, vc.in_channels), np.float32)
        kwargs = dict(pixel_values=pix, vision_inputs=build_vision_inputs([[1, m, m]], vc))
    else:
        ids = np.zeros((1, 4), dtype=np.int32)

    def _init(r):
        return module.init(r, jnp.asarray(ids), None, **kwargs)["params"]

    if abstract:
        return jax.eval_shape(_init, rng)
    return _init(rng)
