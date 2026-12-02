# src/models/modeling_qwen3_vl.py

import jax
import jax.numpy as jnp
from jax import checkpoint_policies as cp
from jax.ad_checkpoint import checkpoint_name
import flax.linen as nn
from flax.core import FrozenDict, freeze, unfreeze
from typing import Optional, Tuple, List, Any
from transformers.utils import ModelOutput
from dataclasses import dataclass
import math
import os
import numpy as np

_tpu_flash_available = False
try:
    from jax.experimental.pallas.ops.tpu.flash_attention import (
        flash_attention as _tpu_flash_fn,
        SegmentIds as _tpu_flash_segment_ids,
    )
    _tpu_flash_available = True
except Exception:
    _tpu_flash_fn = None
    _tpu_flash_segment_ids = None

from jax.experimental.shard_map import shard_map
from jax.sharding import PartitionSpec as P

from .configuration_qwen3_vl import Qwen3VLConfig
from .lora import LoRADense

def _get_active_mesh():
    try:
        from jax._src import mesh as _jax_mesh_internal
        m = _jax_mesh_internal.thread_resources.env.physical_mesh
        if getattr(m, "empty", True):
            return None
        return m
    except Exception:
        return None

# Optional precision override. Do not force "highest" by default on TPU.
_matmul_precision = os.environ.get("OMNI_MATMUL_PRECISION", "").strip().lower()
if _matmul_precision in {"default", "high", "highest"}:
    jax.config.update("jax_default_matmul_precision", _matmul_precision)

# Enable gradient checkpointing (remat) by default for training memory savings.
# Set OMNI_GRAD_CHECKPOINTING=0 to disable.
_enable_grad_checkpoint = os.environ.get("OMNI_GRAD_CHECKPOINTING", "1").strip().lower() not in {
    "0", "false", "no", "off"
}

def _resolve_text_remat_policy(text_cfg):
    remat_enabled = bool(getattr(text_cfg, "remat", _enable_grad_checkpoint))
    raw_policy = str(getattr(text_cfg, "remat_policy", "save_qkv_proj")).strip().lower()
    if not remat_enabled or raw_policy in {"none", "off", "false", "0"}:
        return False, None

    if raw_policy == "save_qkv_proj":
        # Cover both qwen-style and generic proj names.
        policy = cp.save_only_these_names(
            "q_proj", "k_proj", "v_proj",
            "query_proj", "key_proj", "value_proj", "qkv_proj",
        )
    elif raw_policy == "save_dot_except_mlp":
        policy = cp.save_only_these_names(
            "q_proj", "k_proj", "v_proj", "o_proj",
            "query_proj", "key_proj", "value_proj", "qkv_proj", "out_proj"
        )
    elif raw_policy == "save_out_proj":
        policy = cp.save_only_these_names("o_proj", "out_proj")
    elif raw_policy == "full":
        policy = None
    elif raw_policy == "nothing_saveable":
        policy = cp.nothing_saveable
    else:
        raise ValueError(
            "Unsupported text remat_policy. "
            "Expected one of: none, save_qkv_proj, save_out_proj, full, nothing_saveable; "
            f"got: {raw_policy}"
        )
    return True, policy

def convert_params_to_scan_format(params, config):
    """
    Convert text decoder params between:
      - non-scan format: params[str(i)]... (legacy also accepts params['text_layers'][str(i)])
      - scan format:     params['layers'][... stacked on axis 0]
    based on config.text_config.scan_layers.
    """
    if params is None:
        return params

    text_cfg = getattr(config, "text_config", None)
    if text_cfg is None:
        return params

    target_scan = bool(getattr(text_cfg, "scan_layers", False))
    num_layers = int(getattr(text_cfg, "num_hidden_layers", 0))
    if num_layers <= 0:
        return params

    is_frozen = isinstance(params, FrozenDict)
    params_mut = unfreeze(params) if is_frozen else params

    has_scan = isinstance(params_mut.get("layers", None), dict)
    has_non_scan = isinstance(params_mut.get("text_layers", None), dict)

    if target_scan and (not has_scan):
        if has_non_scan:
            layer_dict = params_mut["text_layers"]
            source_name = "text_layers"
        else:
            layer_keys = [str(i) for i in range(num_layers)]
            has_top_level_layers = all(k in params_mut for k in layer_keys)
            if not has_top_level_layers:
                raise ValueError(
                    "Cannot convert params to scan format: expected either "
                    "params['text_layers'][str(i)] or top-level numeric layer keys."
                )
            layer_dict = {k: params_mut[k] for k in layer_keys}
            source_name = "top_level_numeric"

        missing = [str(i) for i in range(num_layers) if str(i) not in layer_dict]
        if missing:
            raise ValueError(
                "Cannot convert non-scan params to scan format: "
                f"missing text layers {missing[:8]}"
            )

        per_layer_trees = [layer_dict[str(i)] for i in range(num_layers)]
        params_mut["layers"] = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs, axis=0), *per_layer_trees)

        if source_name == "text_layers":
            del params_mut["text_layers"]
        else:
            for i in range(num_layers):
                del params_mut[str(i)]
    elif (not target_scan) and has_scan:
        scan_tree = params_mut["layers"]
        for i in range(num_layers):
            params_mut[str(i)] = jax.tree_util.tree_map(lambda x, idx=i: x[idx], scan_tree)
        del params_mut["layers"]

    return freeze(params_mut) if is_frozen else params_mut

# ============================================================================
# Helpers
# ============================================================================
@jax.tree_util.register_pytree_node_class
@dataclass
class FlaxBaseModelOutput(ModelOutput):
    last_hidden_state: jax.Array = None
    hidden_states: Optional[Tuple[jax.Array]] = None
    attentions: Optional[Tuple[jax.Array]] = None
    deepstack_features: Optional[List[jax.Array]] = None

    def tree_flatten(self):
        return (self.last_hidden_state, self.hidden_states, self.attentions, self.deepstack_features), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(last_hidden_state=children[0], hidden_states=children[1], attentions=children[2], deepstack_features=children[3])

def rotate_half(x, interleaved: bool = False):
    if not interleaved:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return jnp.concatenate((-x2, x1), axis=-1)
    # Some Qwen3 checkpoints use interleaved mRoPE layout.
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    rotated = jnp.stack((-x2, x1), axis=-1)
    return rotated.reshape(x.shape)

def _compute_additive_injection_delta(input_ids, modal_features, token_id, dtype):
    """Additive delta for deepstack feature injection via Gather (O(B*L*D))."""
    B, N, D = modal_features.shape
    token_mask = jnp.equal(input_ids, jnp.array(token_id, dtype=input_ids.dtype))
    feat_idx = jnp.cumsum(token_mask.astype(jnp.int32), axis=1) - 1
    valid_idx = token_mask & (feat_idx >= 0) & (feat_idx < N)
    safe_idx = jnp.clip(feat_idx, 0, max(N - 1, 0))

    modal_f = modal_features.astype(dtype)
    gathered = jax.vmap(lambda f, i: f[i])(modal_f, safe_idx)
    gathered = jnp.where(valid_idx[..., None], gathered, 0)
    gathered = nn.with_logical_constraint(gathered, ('batch', 'seq', 'embed'))
    return gathered

# ============================================================================
# Vision Components (Qwen3-VL)
# ============================================================================

class FlaxQwen3VLVisionRotaryEmbedding(nn.Module):
    dim: int
    theta: float = 10000.0
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        # Keep internal computation in float32 for numerical stability
        inv_freq = 1.0 / (self.theta ** (jnp.arange(0, self.dim, 2, dtype=jnp.float32) / self.dim))
        self.inv_freq = inv_freq

    def __call__(self, seq_len):
        seq = jnp.arange(seq_len, dtype=jnp.float32) # Keep seq as float32 before outer product
        freqs = jnp.outer(seq, self.inv_freq)
        emb = jnp.concatenate((freqs, freqs), axis=-1)
        return jnp.cos(emb).astype(self.dtype), jnp.sin(emb).astype(self.dtype)

class FlaxQwen3VLVisionPatchEmbed(nn.Module):
    embed_dim: int
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    in_channels: int = 3
    patch_flatten_order: str = "cthw"
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        kernel_size = (self.temporal_patch_size, self.patch_size, self.patch_size)
        strides = (self.temporal_patch_size, self.patch_size, self.patch_size)
        self.proj = nn.Conv(
            features=self.embed_dim,
            kernel_size=kernel_size,
            strides=strides,
            padding='VALID',
            use_bias=True,
            dtype=self.dtype,
            name="proj"
        )

    def __call__(self, pixel_values):
        patch_vec_dim = self.temporal_patch_size * self.patch_size * self.patch_size * self.in_channels

        if pixel_values.ndim in (2, 3) and pixel_values.shape[-1] == patch_vec_dim:
            x = pixel_values
            if x.ndim == 2:
                x = x[None, ...]  # [1, N, D]
            params = self.variables.get("params", {})
            kernel = params["proj"]["kernel"]  # [T, P, P, C, Out]
            bias = params["proj"]["bias"]      # [Out]
            order = str(self.patch_flatten_order).lower()
            if order == "thwc":
                kernel_flat = kernel.reshape(patch_vec_dim, self.embed_dim)  # [D, Out]
            elif order == "tchw":
                kernel_flat = jnp.transpose(kernel, (0, 3, 1, 2, 4)).reshape(patch_vec_dim, self.embed_dim)
            elif order == "cthw":
                kernel_flat = jnp.transpose(kernel, (3, 0, 1, 2, 4)).reshape(patch_vec_dim, self.embed_dim)
            else:
                raise ValueError(f"Unsupported patch_flatten_order: {self.patch_flatten_order}")
            embeddings = jnp.einsum("bnd,do->bno", x, kernel_flat.astype(self.dtype))
            embeddings = embeddings + bias.astype(self.dtype)[None, None, :]
            return nn.with_logical_constraint(embeddings, ('batch', 'seq', 'embed'))

        embeddings = self.proj(pixel_values) # .astype(self.dtype) removed
        b, t, h, w, c = embeddings.shape
        merge = int(self.spatial_merge_size)
        if merge > 1:
            if (h % merge) != 0 or (w % merge) != 0:
                raise ValueError(
                    "Vision patch grid must be divisible by spatial_merge_size. "
                    f"Got h={h}, w={w}, merge={merge}."
                )
            # Match the official processor sequence order: (t, bh, bw, ih, iw).
            embeddings = embeddings.reshape(b, t, h // merge, merge, w // merge, merge, c)
            embeddings = jnp.transpose(embeddings, (0, 1, 2, 4, 3, 5, 6))
        embeddings = embeddings.reshape(b, t * h * w, c)
        return nn.with_logical_constraint(embeddings, ('batch', 'seq', 'embed'))

class FlaxQwen3VLVisionAttention(nn.Module):
    embed_dim: int
    num_heads: int
    attention_impl: str = "xla"
    flash_pad_multiple: int = 128
    dtype: jnp.dtype = jnp.bfloat16

    def setup(self):
        self.head_dim = self.embed_dim // self.num_heads
        self.qkv = nn.Dense(self.embed_dim * 3, use_bias=True, dtype=self.dtype, name="qkv")
        self.proj = nn.Dense(self.embed_dim, use_bias=True, dtype=self.dtype, name="proj")

    def _flash_tpu_attention(self, q, k, v, bias, seg_ids_explicit=None):
        """TPU Pallas flash attention with seq padding for non-aligned lengths.

        seg_ids_explicit [B, L] (optional): per-token segment ids (0 = padding, 1..K = docs).
        When given, flash does BLOCK-DIAGONAL attention via its native SegmentIds — tokens
        attend only within their segment — WITHOUT ever materializing the dense [B,H,L,L] mask
        (the whole point: for packed hi-res images that dense mask is the 34GB HBM hog). The
        caller passes the raw patch_segment_ids instead of a dense seg-equality bias.
        """
        B, L, H, D = q.shape
        pad_mul = self.flash_pad_multiple
        L_pad = ((L + pad_mul - 1) // pad_mul) * pad_mul
        pad_len = L_pad - L

        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        if pad_len > 0:
            pad_seq = ((0, 0), (0, 0), (0, pad_len), (0, 0))
            q = jnp.pad(q, pad_seq)
            k = jnp.pad(k, pad_seq)
            v = jnp.pad(v, pad_seq)

        ab = None
        seg_q = None
        seg_kv = None

        # EXPLICIT per-doc segment ids (block-diagonal packing): use flash's native SegmentIds,
        # NEVER build the dense [L,L] mask. seg 0 = padding. Pad-extended positions get 0 too
        # (query outputs for them are sliced off below; keys at seg 0 only attend seg-0 pads).
        if seg_ids_explicit is not None:
            seg_q = seg_ids_explicit.astype(jnp.int32)
            seg_kv = seg_ids_explicit.astype(jnp.int32)
            if pad_len > 0:
                seg_q = jnp.pad(seg_q, ((0, 0), (0, pad_len)), constant_values=0)
                seg_kv = jnp.pad(seg_kv, ((0, 0), (0, pad_len)), constant_values=0)
            sm_scale = 1.0 / math.sqrt(D)
            mesh = _get_active_mesh()
            if mesh is None:
                out = _tpu_flash_fn(q, k, v, ab=None,
                                    segment_ids=_tpu_flash_segment_ids(q=seg_q, kv=seg_kv),
                                    causal=False, sm_scale=sm_scale)
            else:
                batch_axis = (("dp", "fsdp") if ("dp" in mesh.axis_names and "fsdp" in mesh.axis_names)
                              else ("fsdp" if "fsdp" in mesh.axis_names
                                    else ("dp" if "dp" in mesh.axis_names else None)))
                head_axis = "tp" if "tp" in mesh.axis_names else None
                q_spec = P(batch_axis, head_axis, None, None)
                seg_spec = P(batch_axis, None)
                flash = shard_map(
                    lambda q_, k_, v_, sq_, sk_: _tpu_flash_fn(
                        q_, k_, v_, ab=None,
                        segment_ids=_tpu_flash_segment_ids(q=sq_, kv=sk_),
                        causal=False, sm_scale=sm_scale),
                    mesh=mesh, in_specs=(q_spec, q_spec, q_spec, seg_spec, seg_spec),
                    out_specs=q_spec, check_rep=False)
                out = flash(q, k, v, seg_q, seg_kv)
            if pad_len > 0:
                out = out[:, :, :L, :]
            return jnp.transpose(out, (0, 2, 1, 3))

        # For key-padding masks [B,1,1,L], use segment_ids to avoid materializing
        # dense [B,H,L,L] bias tensors that dominate HBM.
        if bias is not None:
            key_only = False
            key_bias = None
            if bias.ndim >= 4 and bias.shape[-2] == 1:
                key_bias = bias[..., 0, :]
                if key_bias.ndim == 3 and key_bias.shape[1] == 1:
                    key_bias = key_bias[:, 0, :]
                key_only = key_bias.ndim == 2

            if key_only:
                valid = key_bias > jnp.asarray(-1e3, dtype=key_bias.dtype)
                seg_q = jnp.ones((B, L), dtype=jnp.int32)
                seg_kv = valid.astype(jnp.int32)
            else:
                kp = L_pad - bias.shape[-1]
                qp = (L_pad - bias.shape[-2]) if bias.shape[-2] > 1 else 0
                pw = [(0, 0)] * (bias.ndim - 2) + [(0, qp), (0, kp)]
                ab = jnp.pad(bias, pw, constant_values=-1e4).astype(q.dtype)
                ab = jnp.broadcast_to(ab, (B, H, L_pad, L_pad))
        elif pad_len > 0:
            seg_q = jnp.ones((B, L), dtype=jnp.int32)
            seg_kv = jnp.ones((B, L), dtype=jnp.int32)

        if seg_q is not None and pad_len > 0:
            seg_q = jnp.pad(seg_q, ((0, 0), (0, pad_len)), constant_values=1)
            seg_kv = jnp.pad(seg_kv, ((0, 0), (0, pad_len)), constant_values=0)

        sm_scale = 1.0 / math.sqrt(D)
        mesh = _get_active_mesh()

        if mesh is None:
            if seg_q is None:
                out = _tpu_flash_fn(q, k, v, ab=ab, causal=False, sm_scale=sm_scale)
            else:
                seg_ids = _tpu_flash_segment_ids(q=seg_q, kv=seg_kv)
                out = _tpu_flash_fn(
                    q, k, v, ab=None, segment_ids=seg_ids, causal=False, sm_scale=sm_scale
                )
        else:
            if "dp" in mesh.axis_names and "fsdp" in mesh.axis_names:
                batch_axis = ("dp", "fsdp")
            elif "fsdp" in mesh.axis_names:
                batch_axis = "fsdp"
            elif "dp" in mesh.axis_names:
                batch_axis = "dp"
            else:
                batch_axis = None

            head_axis = "tp" if "tp" in mesh.axis_names else None
            q_spec = P(batch_axis, head_axis, None, None)

            if seg_q is not None:
                seg_spec = P(batch_axis, None)
                flash = shard_map(
                    lambda q_, k_, v_, sq_, sk_: _tpu_flash_fn(
                        q_,
                        k_,
                        v_,
                        ab=None,
                        segment_ids=_tpu_flash_segment_ids(q=sq_, kv=sk_),
                        causal=False,
                        sm_scale=sm_scale,
                    ),
                    mesh=mesh,
                    in_specs=(q_spec, q_spec, q_spec, seg_spec, seg_spec),
                    out_specs=q_spec,
                    check_rep=False,
                )
                out = flash(q, k, v, seg_q, seg_kv)
            elif ab is None:
                flash = shard_map(
                    lambda q_, k_, v_: _tpu_flash_fn(
                        q_, k_, v_, ab=None, causal=False, sm_scale=sm_scale,
                    ),
                    mesh=mesh,
                    in_specs=(q_spec, q_spec, q_spec),
                    out_specs=q_spec,
                    check_rep=False,
                )
                out = flash(q, k, v)
            else:
                ab_spec = P(batch_axis, head_axis, None, None)
                flash = shard_map(
                    lambda q_, k_, v_, ab_: _tpu_flash_fn(
                        q_, k_, v_, ab=ab_, causal=False, sm_scale=sm_scale,
                    ),
                    mesh=mesh,
                    in_specs=(q_spec, q_spec, q_spec, ab_spec),
                    out_specs=q_spec,
                    check_rep=False,
                )
                out = flash(q, k, v, ab)

        if pad_len > 0:
            out = out[:, :, :L, :]
        return jnp.transpose(out, (0, 2, 1, 3))

    def __call__(self, hidden_states, rotary_pos_emb=None, attention_mask=None,
                 vision_segment_ids=None):
        B, L, D = hidden_states.shape
        qkv = self.qkv(hidden_states)
        qkv = nn.with_logical_constraint(qkv, ('batch', 'seq', 'embed'))
        
        qkv = qkv.reshape(B, L, 3, self.num_heads, self.head_dim)
        qkv = nn.with_logical_constraint(qkv, ('batch', 'seq', 'qkv', 'heads', 'head_dim'))
        q, k, v = qkv[..., 0, :, :], qkv[..., 1, :, :], qkv[..., 2, :, :]
        
        if rotary_pos_emb is not None:
            cos, sin = rotary_pos_emb
            cos = cos[:, :, None, :].astype(q.dtype)
            sin = sin[:, :, None, :].astype(q.dtype)
            q = (q * cos) + (rotate_half(q) * sin)
            k = (k * cos) + (rotate_half(k) * sin)

        use_flash = (self.attention_impl == "flash_tpu") and _tpu_flash_available
        if use_flash:
            # Block-diagonal packing: pass raw segment ids so flash does it natively (no dense
            # [L,L] mask). When absent, fall back to the (dense) attention_mask path.
            attn_output = self._flash_tpu_attention(
                q, k, v, attention_mask if vision_segment_ids is None else None,
                seg_ids_explicit=vision_segment_ids,
            )
        else:
            bias = attention_mask
            if vision_segment_ids is not None:
                # xla fallback: build the block-diagonal additive bias from segment ids — EXACTLY
                # the old trainer-side dense mask ((1 - seg_eq) * -10000). Only materialized when
                # NOT using flash (i.e. at resolutions where the dense [L,L] still fits).
                _seg = vision_segment_ids
                _eq = (_seg[:, :, None] == _seg[:, None, :])[:, None, :, :].astype(q.dtype)  # [B,1,L,L]
                bias = (1.0 - _eq) * jnp.asarray(-10000.0, dtype=q.dtype)
            attn_output = jax.nn.dot_product_attention(q, k, v, bias=bias)

        attn_output = attn_output.astype(self.dtype)
        attn_output = nn.with_logical_constraint(attn_output, ('batch', 'seq', 'heads', 'head_dim'))
        
        out = self.proj(attn_output.reshape(B, L, D))
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLVisionMLP(nn.Module):
    embed_dim: int
    intermediate_size: int
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        self.linear_fc1 = nn.Dense(self.intermediate_size, use_bias=True, dtype=self.dtype, name="linear_fc1")
        self.linear_fc2 = nn.Dense(self.embed_dim, use_bias=True, dtype=self.dtype, name="linear_fc2")
        self.act_fn = nn.gelu

    def __call__(self, x):
        h1 = self.linear_fc1(x)
        h1 = nn.with_logical_constraint(h1, ('batch', 'seq', 'mlp'))
        out = self.linear_fc2(self.act_fn(h1))
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLVisionBlock(nn.Module):
    embed_dim: int
    num_heads: int
    intermediate_size: int
    attention_impl: str = "xla"
    flash_pad_multiple: int = 128
    dtype: jnp.dtype = jnp.bfloat16

    def setup(self):
        self.norm1 = nn.LayerNorm(epsilon=1e-6, dtype=self.dtype, name="norm1")
        self.attn = FlaxQwen3VLVisionAttention(
            self.embed_dim, self.num_heads,
            attention_impl=self.attention_impl,
            flash_pad_multiple=self.flash_pad_multiple,
            dtype=self.dtype, name="attn",
        )
        self.norm2 = nn.LayerNorm(epsilon=1e-6, dtype=self.dtype, name="norm2")
        self.mlp = FlaxQwen3VLVisionMLP(self.embed_dim, self.intermediate_size, dtype=self.dtype, name="mlp")

    def __call__(self, hidden_states, rotary_pos_emb=None, attention_mask=None,
                 vision_segment_ids=None):
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))

        res = hidden_states
        hidden_states = self.norm1(hidden_states)
        hidden_states = self.attn(hidden_states, rotary_pos_emb, attention_mask,
                                  vision_segment_ids=vision_segment_ids)
        hidden_states = res + hidden_states
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        
        res = hidden_states
        hidden_states = self.norm2(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = res + hidden_states
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        
        return hidden_states

def _gelu_exact(x):
    return nn.gelu(x, approximate=False)


class FlaxQwen3VLPatchMerger(nn.Module):
    hidden_size: int  
    out_hidden_size: int
    use_postshuffle_norm: bool = False  
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16
    # Opt-in HF parity (vision_config.merger_gelu_approximate): HF merger uses exact
    # nn.GELU(); True (default) keeps the legacy tanh-approximate GELU.
    gelu_approximate: bool = True

    def setup(self):
        norm_dim = self.hidden_size if self.use_postshuffle_norm else (self.hidden_size // 4)  
        self.norm = nn.LayerNorm(epsilon=1e-6, dtype=self.dtype, name="norm")
        self.linear_fc1 = nn.Dense(self.hidden_size, dtype=self.dtype, name="linear_fc1")
        self.act_fn = nn.gelu if self.gelu_approximate else _gelu_exact
        self.linear_fc2 = nn.Dense(self.out_hidden_size, dtype=self.dtype, name="linear_fc2")
        self._norm_dim = norm_dim

    def __call__(self, x):
        B = x.shape[0]
        if self.use_postshuffle_norm:
            x = x.reshape(B, -1, self.hidden_size)
            x = self.norm(x)
        else:
            x = self.norm(x)
            x = x.reshape(B, -1, self.hidden_size)
            
        h1 = self.linear_fc1(x)
        h1 = nn.with_logical_constraint(h1, ('batch', 'seq', 'mlp'))
        out = self.linear_fc2(self.act_fn(h1))
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLVisionTransformer(nn.Module):
    config: Any 
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        cfg = self.config
        self.embed_dim = cfg.hidden_size
        self.patch_size = cfg.patch_size
        self.spatial_merge_size = cfg.spatial_merge_size
        
        self.patch_embed = FlaxQwen3VLVisionPatchEmbed(
            self.embed_dim,
            self.patch_size,
            cfg.temporal_patch_size,
            cfg.spatial_merge_size,
            patch_flatten_order=str(getattr(cfg, "patch_flatten_order", "cthw")),
            dtype=self.dtype,
            name="patch_embed",
        )
        
        self.pos_embed = nn.Embed(cfg.num_position_embeddings, self.embed_dim, dtype=self.dtype, name="pos_embed")
        self.num_grid_per_side = int(math.sqrt(cfg.num_position_embeddings))
        self.rotary_pos_emb = FlaxQwen3VLVisionRotaryEmbedding(
            (self.embed_dim // cfg.num_heads) // 2, dtype=self.dtype, name="rotary_pos_emb"
        )
        
        self._vis_depth = cfg.depth
        self._attention_impl = str(getattr(cfg, "attention_impl", "xla"))
        self._flash_pad_multiple = int(getattr(cfg, "flash_pad_multiple", 128))

        if self._attention_impl == "flash_tpu" and not _tpu_flash_available:
            import warnings
            warnings.warn(
                "vision_attention_impl='flash_tpu' requested but Pallas flash_attention "
                "not available; falling back to XLA dot_product_attention.",
                stacklevel=2,
            )

        _remat_vision = getattr(cfg, "remat", _enable_grad_checkpoint)
        Block_Remat = nn.remat(
            FlaxQwen3VLVisionBlock, 
            prevent_cse=True
        ) if _remat_vision else FlaxQwen3VLVisionBlock

        self.blocks = [
            Block_Remat(
                self.embed_dim, cfg.num_heads, cfg.intermediate_size,
                attention_impl=self._attention_impl,
                flash_pad_multiple=self._flash_pad_multiple,
                dtype=self.dtype, name=str(i),
            )
            for i in range(self._vis_depth)
        ]
        
        merge_in_dim = self.embed_dim * (self.spatial_merge_size ** 2)
        merger_gelu_approximate = bool(getattr(cfg, "merger_gelu_approximate", True))
        self.merger = FlaxQwen3VLPatchMerger(
            merge_in_dim, cfg.out_hidden_size, use_postshuffle_norm=False, dtype=self.dtype, name="merger",
            gelu_approximate=merger_gelu_approximate,
        )
        self.deepstack_visual_indexes = cfg.deepstack_visual_indexes
        self.deepstack_merger_list = [
            FlaxQwen3VLPatchMerger(
                merge_in_dim, cfg.out_hidden_size, use_postshuffle_norm=True, dtype=self.dtype, name=f"deepstack_merger_list.{i}",
                gelu_approximate=merger_gelu_approximate,
            )
            for i in range(len(self.deepstack_visual_indexes))
        ]

    def _get_pos_embed(self, seq_len):
        ids = jnp.arange(seq_len)
        return self.pos_embed(ids)

    def _fast_pos_embed_interpolate(self, grid_thw):
        g = self.num_grid_per_side
        merge = self.spatial_merge_size
        base = self.pos_embed(jnp.arange(g * g)).reshape(g, g, self.embed_dim) 
        base_np = np.array(base, dtype=np.float32)

        out_list = []
        for thw in np.array(grid_thw):
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            h_idxs = np.linspace(0, g - 1, h, dtype=np.float32)
            w_idxs = np.linspace(0, g - 1, w, dtype=np.float32)
            h_floor = np.floor(h_idxs).astype(np.int32)
            w_floor = np.floor(w_idxs).astype(np.int32)
            h_ceil = np.clip(h_floor + 1, 0, g - 1)
            w_ceil = np.clip(w_floor + 1, 0, g - 1)
            dh = h_idxs - h_floor.astype(np.float32)
            dw = w_idxs - w_floor.astype(np.float32)

            v00 = base_np[h_floor[:, None], w_floor[None, :], :]  
            v01 = base_np[h_floor[:, None], w_ceil[None, :], :]
            v10 = base_np[h_ceil[:, None], w_floor[None, :], :]
            v11 = base_np[h_ceil[:, None], w_ceil[None, :], :]
            w00 = (1.0 - dh)[:, None] * (1.0 - dw)[None, :]
            w01 = (1.0 - dh)[:, None] * dw[None, :]
            w10 = dh[:, None] * (1.0 - dw)[None, :]
            w11 = dh[:, None] * dw[None, :]
            pos_hw = (
                v00 * w00[..., None]
                + v01 * w01[..., None]
                + v10 * w10[..., None]
                + v11 * w11[..., None]
            )  

            pos = np.repeat(pos_hw.reshape(1, h, w, self.embed_dim), t, axis=0)  
            pos = pos.reshape(t, h // merge, merge, w // merge, merge, self.embed_dim)
            pos = np.transpose(pos, (0, 1, 3, 2, 4, 5)).reshape(t * h * w, self.embed_dim)
            out_list.append(pos)

        if not out_list:
            return jnp.zeros((0, self.embed_dim), dtype=self.dtype)
        return jnp.array(np.concatenate(out_list, axis=0), dtype=self.dtype)

    def _rot_pos_emb(self, grid_thw):
        merge = self.spatial_merge_size
        head_dim = self.embed_dim // self.config.num_heads
        max_hw = int(np.max(np.array(grid_thw)[:, 1:]))
        seq = jnp.arange(max_hw, dtype=jnp.float32)
        freq_table = jnp.outer(seq, self.rotary_pos_emb.inv_freq)  

        # Vectorized equivalent of:
        #   for thw in grid_thw:
        #     t, h, w = thw
        #     for bh in range(h//merge):
        #       for bw in range(w//merge):
        #         for ih in range(merge):
        #           for iw in range(merge):
        #             coords.append((bh*merge+ih, bw*merge+iw))
        #     coords = coords * t   (temporal replication)
        # Runs once per JIT specialization; the any-res stage has one spec
        # per bucket, so shrinking this loop pays back N_buckets × each
        # compile. np.meshgrid(indexing="ij") preserves the outer-to-inner
        # (bh, bw, ih, iw) iteration order.
        coords_parts = []
        for thw in np.asarray(grid_thw, dtype=np.int32):
            t, h, w = int(thw[0]), int(thw[1]), int(thw[2])
            mh, mw = h // merge, w // merge
            if mh == 0 or mw == 0:
                continue
            bh_g, bw_g, ih_g, iw_g = np.meshgrid(
                np.arange(mh, dtype=np.int32),
                np.arange(mw, dtype=np.int32),
                np.arange(merge, dtype=np.int32),
                np.arange(merge, dtype=np.int32),
                indexing="ij",
            )
            rows = (bh_g * merge + ih_g).reshape(-1)
            cols = (bw_g * merge + iw_g).reshape(-1)
            one = np.stack([rows, cols], axis=-1)  # [mh*mw*merge*merge, 2]
            if t > 1:
                one = np.tile(one, (t, 1))
            coords_parts.append(one)
        if not coords_parts:
            return jnp.zeros((0, head_dim // 2), dtype=jnp.float32)
        coords = np.concatenate(coords_parts, axis=0).astype(np.int32)
        emb = freq_table[coords]
        return emb.reshape(emb.shape[0], -1)

    def _extract_token_mask(self, attention_mask, seq_len):
        if attention_mask is None:
            return None

        if attention_mask.ndim == 2:
            token_mask = attention_mask
        elif attention_mask.ndim == 3 and attention_mask.shape[1] == 1:
            token_mask = attention_mask[:, 0, :]
        elif attention_mask.ndim >= 4 and attention_mask.shape[-2] == 1:
            token_mask = attention_mask[:, 0, 0, :]
        else:
            return None

        if token_mask.shape[-1] != seq_len:
            raise ValueError(
                "Vision attention mask length must match visual token length. "
                f"Got mask_len={token_mask.shape[-1]}, seq_len={seq_len}."
            )

        if jnp.issubdtype(token_mask.dtype, jnp.bool_):
            return token_mask.astype(self.dtype)

        is_bias_mask = jnp.any(token_mask < 0)
        visible_from_bias = token_mask > jnp.asarray(-1e3, dtype=token_mask.dtype)
        visible_from_binary = token_mask > jnp.asarray(0, dtype=token_mask.dtype)
        visible = jnp.where(is_bias_mask, visible_from_bias, visible_from_binary)
        return visible.astype(self.dtype)

    def _merge_token_mask(self, token_mask):
        if token_mask is None:
            return None

        merge_factor = int(self.spatial_merge_size) ** 2
        if merge_factor <= 1:
            return token_mask
        if token_mask.shape[-1] % merge_factor != 0:
            raise ValueError(
                "Visual token mask length must be divisible by the spatial merge factor. "
                f"Got seq_len={token_mask.shape[-1]}, merge_factor={merge_factor}."
            )

        grouped = token_mask.reshape(token_mask.shape[0], -1, merge_factor)
        return jnp.max(grouped, axis=-1)

    def __call__(
        self,
        pixel_values,
        image_grid_thw=None,
        external_pos_embeds=None,
        external_rotary_emb=None,
        attention_mask=None,
        vision_segment_ids=None,
    ):
        hidden_states = self.patch_embed(pixel_values)

        if external_pos_embeds is not None and external_rotary_emb is not None:
            external_pos_embeds = external_pos_embeds.astype(hidden_states.dtype)
            hidden_states = hidden_states + external_pos_embeds
            rotary_pos_emb = external_rotary_emb
        elif image_grid_thw is not None and hidden_states.ndim == 3:
            grid = np.array(image_grid_thw)
            pos_embeds = self._fast_pos_embed_interpolate(grid)  
            bsz, l_vis, _ = hidden_states.shape
            if pos_embeds.shape[0] == bsz * l_vis:
                pos_embeds = pos_embeds.reshape(bsz, l_vis, -1)
                hidden_states = hidden_states + pos_embeds
            elif bsz == 1 and pos_embeds.shape[0] == l_vis:
                hidden_states = hidden_states + pos_embeds[None, :, :]
            else:
                raise ValueError("Vision pos_embeds shape mismatch")
            rot = self._rot_pos_emb(grid)  
            emb = jnp.concatenate((rot, rot), axis=-1)  
            if emb.shape[0] == bsz * l_vis:
                emb = emb.reshape(bsz, l_vis, -1)
                rotary_pos_emb = (jnp.cos(emb).astype(self.dtype), jnp.sin(emb).astype(self.dtype))
            elif bsz == 1 and emb.shape[0] == l_vis:
                rotary_pos_emb = (jnp.cos(emb).astype(self.dtype)[None, :, :], jnp.sin(emb).astype(self.dtype)[None, :, :])
            else:
                raise ValueError("Vision rotary shape mismatch")
        else:
            seq_len = hidden_states.shape[1]
            pos_embeds = self._get_pos_embed(seq_len)
            hidden_states = hidden_states + pos_embeds[None, :, :]
            cos, sin = self.rotary_pos_emb(seq_len)
            head_dim = self.embed_dim // self.config.num_heads
            if cos.shape[-1] != head_dim:
                if cos.shape[-1] * 2 == head_dim:
                    cos = jnp.concatenate((cos, cos), axis=-1)
                    sin = jnp.concatenate((sin, sin), axis=-1)
                else:
                    raise ValueError("Vision rotary fallback dim mismatch")
            rotary_pos_emb = (cos[None, :, :], sin[None, :, :])
            
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        token_mask = self._extract_token_mask(attention_mask, hidden_states.shape[1])
        merged_token_mask = self._merge_token_mask(token_mask)

        # run the blocks in a Python loop and take the Deepstack features on the way
        deepstack_features = []
        for i, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                rotary_pos_emb=rotary_pos_emb,
                attention_mask=attention_mask,
                vision_segment_ids=vision_segment_ids,
            )
            if token_mask is not None:
                hidden_states = hidden_states * token_mask[..., None]
            
            # at a Deepstack layer, hand the reference to its merger directly (no extra accumulation buffer)
            if i in self.deepstack_visual_indexes:
                ds_idx = self.deepstack_visual_indexes.index(i)
                ds_feat = self.deepstack_merger_list[ds_idx](hidden_states)
                if merged_token_mask is not None:
                    ds_feat = ds_feat * merged_token_mask[..., None]
                deepstack_features.append(ds_feat)

        final_hidden = hidden_states
        pooler_output = self.merger(final_hidden)
        if merged_token_mask is not None:
            pooler_output = pooler_output * merged_token_mask[..., None]
        
        return pooler_output, deepstack_features

# ============================================================================
# Text Components (Qwen3-VL)
# ============================================================================

class FlaxQwen3VLTextRMSNorm(nn.Module):
    dim: int
    eps: float = 1e-6
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        self.weight = self.param("weight", nn.initializers.ones, (self.dim,), self.dtype)

    def __call__(self, x):
        variance = jnp.mean(jnp.square(x).astype(jnp.float32), axis=-1, keepdims=True)
        scale = jax.lax.rsqrt(variance + self.eps).astype(x.dtype)
        out = x * scale * self.weight.astype(x.dtype)
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLTextRotaryEmbedding(nn.Module):
    dim: int
    base: float = 1000000.0
    mrope_section: list = None
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        inv_freq = 1.0 / (self.base ** (jnp.arange(0, self.dim, 2, dtype=jnp.float32) / self.dim))
        self.inv_freq = jnp.array(inv_freq, dtype=jnp.float32)

    def __call__(self, position_ids):
        pid = position_ids.astype(jnp.float32)
        inv = self.inv_freq
        freqs = jnp.einsum("tbl,d->tbld", pid, inv)
        freqs = nn.with_logical_constraint(freqs, (None, 'batch', 'seq', None))
        sec = self.mrope_section or [24, 20, 20]
        freqs_t = freqs[0]
        half_dim = self.dim // 2
        idx = jnp.arange(half_dim, dtype=jnp.int32)

        if len(sec) >= 3:
            h_len = int(sec[1]) * 3
            w_len = int(sec[2]) * 3
            mask_h = (idx >= 1) & (idx < h_len) & ((idx % 3) == 1)
            mask_w = (idx >= 2) & (idx < w_len) & ((idx % 3) == 2)
            freqs_t = jnp.where(mask_h[None, None, :], freqs[1], freqs_t)
            freqs_t = jnp.where(mask_w[None, None, :], freqs[2], freqs_t)

        emb = jnp.concatenate((freqs_t, freqs_t), axis=-1)
        cos_out = jnp.cos(emb).astype(self.dtype)
        sin_out = jnp.sin(emb).astype(self.dtype)
        return nn.with_logical_constraint(cos_out, ('batch', 'seq', 'embed')), \
               nn.with_logical_constraint(sin_out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLTextAttention(nn.Module):
    config: Any
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        cfg = self.config
        self.hidden_size = cfg.hidden_size
        self.num_heads = cfg.num_attention_heads
        self.head_dim = cfg.head_dim
        self.num_key_value_heads = cfg.num_key_value_heads
        if self.num_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        
        _get = lambda k, d=None: cfg.get(k, d) if isinstance(cfg, dict) else getattr(cfg, k, d)
        use_bias_attn = _get("attention_bias", True)
        self.q_proj = LoRADense(self.num_heads * self.head_dim, use_bias=use_bias_attn, dtype=self.dtype, name="q_proj", lora_rank=_get("lora_rank", 0), lora_alpha=_get("lora_alpha", 16.0))
        self.k_proj = LoRADense(self.num_key_value_heads * self.head_dim, use_bias=use_bias_attn, dtype=self.dtype, name="k_proj", lora_rank=_get("lora_rank", 0), lora_alpha=_get("lora_alpha", 16.0))
        self.v_proj = LoRADense(self.num_key_value_heads * self.head_dim, use_bias=use_bias_attn, dtype=self.dtype, name="v_proj", lora_rank=_get("lora_rank", 0), lora_alpha=_get("lora_alpha", 16.0))
        self.o_proj = LoRADense(self.hidden_size, use_bias=use_bias_attn, dtype=self.dtype, name="o_proj", lora_rank=_get("lora_rank", 0), lora_alpha=_get("lora_alpha", 16.0))
        
        self.q_norm = FlaxQwen3VLTextRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=self.dtype)
        self.k_norm = FlaxQwen3VLTextRMSNorm(self.head_dim, eps=cfg.rms_norm_eps, dtype=self.dtype)

        rope_theta = _get("rope_theta") or 5000000.0
        rope_params = _get("raw_rope_parameters") or _get("rope_scaling") or _get("rope_parameters") or {}
        if isinstance(rope_params, dict):
            mrope_section = _get("mrope_section", rope_params.get("mrope_section", [24, 20, 20]))
            self.mrope_interleaved = bool(_get("mrope_interleaved", rope_params.get("mrope_interleaved", False)))
        else:
            mrope_section = _get("mrope_section", [24, 20, 20])
            self.mrope_interleaved = bool(_get("mrope_interleaved", False))

        # Opt-in HF parity (text_config.rope_pairing). "legacy_even_odd" (default):
        # rotate_half(interleaved=mrope_interleaved) -> EVEN/ODD channel pairs when the
        # config says mrope_interleaved. "hf_half": always half-half pairs, like HF
        # (whose mrope_interleaved only sets the T/H/W frequency layout, shared by both).
        rope_pairing = str(_get("rope_pairing", "legacy_even_odd"))
        if rope_pairing == "legacy_even_odd":
            self._rope_rotate_interleaved = self.mrope_interleaved
        elif rope_pairing == "hf_half":
            self._rope_rotate_interleaved = False
        else:
            raise ValueError(f"text_config.rope_pairing must be 'legacy_even_odd' or 'hf_half', got {rope_pairing!r}")

        self.rotary_emb = FlaxQwen3VLTextRotaryEmbedding(
            dim=self.head_dim,
            base=float(rope_theta),
            mrope_section=mrope_section,
            dtype=self.dtype,
        )

        self._attention_impl = str(_get("attention_impl", "xla"))
        self._flash_pad_multiple = int(_get("flash_pad_multiple", 128))

    def _flash_tpu_attention(self, q, k, v, attention_mask):
        """TPU Pallas flash attention with GQA and causal/non-causal support.

        Automatically detects causal vs non-causal from the bias shape:
          - [B, 1, 1, L]  → key-only padding mask, non-causal (embedding)
          - [B, 1, L, L]  → full mask with causal component
        """
        B, L, H, D = q.shape
        H_kv = k.shape[2]
        pad_mul = self._flash_pad_multiple
        L_pad = ((L + pad_mul - 1) // pad_mul) * pad_mul
        pad_len = L_pad - L

        n_rep = H // H_kv
        if n_rep > 1:
            k = jnp.repeat(k, n_rep, axis=2)
            v = jnp.repeat(v, n_rep, axis=2)

        q = jnp.transpose(q, (0, 2, 1, 3))
        k = jnp.transpose(k, (0, 2, 1, 3))
        v = jnp.transpose(v, (0, 2, 1, 3))

        if pad_len > 0:
            pad_seq = ((0, 0), (0, 0), (0, pad_len), (0, 0))
            q = jnp.pad(q, pad_seq)
            k = jnp.pad(k, pad_seq)
            v = jnp.pad(v, pad_seq)

        is_causal = False
        seg_q = None
        seg_kv = None

        if attention_mask is not None:
            if attention_mask.ndim >= 4 and attention_mask.shape[-2] == 1:
                key_bias = attention_mask[:, 0, 0, :]
                valid = key_bias > jnp.asarray(-1e3, dtype=key_bias.dtype)
                seg_q = valid.astype(jnp.int32)
                seg_kv = valid.astype(jnp.int32)
            else:
                is_causal = True
                idx = jnp.arange(L)
                diag = attention_mask[:, 0, idx, idx]
                valid = diag > jnp.asarray(-1e3, dtype=diag.dtype)
                seg_q = valid.astype(jnp.int32)
                seg_kv = valid.astype(jnp.int32)
        elif pad_len > 0:
            seg_q = jnp.ones((B, L), dtype=jnp.int32)
            seg_kv = jnp.ones((B, L), dtype=jnp.int32)

        if seg_q is not None and pad_len > 0:
            seg_q = jnp.pad(seg_q, ((0, 0), (0, pad_len)), constant_values=0)
            seg_kv = jnp.pad(seg_kv, ((0, 0), (0, pad_len)), constant_values=0)

        sm_scale = 1.0 / math.sqrt(D)
        mesh = _get_active_mesh()

        if mesh is None:
            if seg_q is None:
                out = _tpu_flash_fn(q, k, v, ab=None, causal=is_causal, sm_scale=sm_scale)
            else:
                seg_ids = _tpu_flash_segment_ids(q=seg_q, kv=seg_kv)
                out = _tpu_flash_fn(
                    q, k, v, ab=None, segment_ids=seg_ids,
                    causal=is_causal, sm_scale=sm_scale,
                )
        else:
            if "dp" in mesh.axis_names and "fsdp" in mesh.axis_names:
                batch_axis = ("dp", "fsdp")
            elif "fsdp" in mesh.axis_names:
                batch_axis = "fsdp"
            elif "dp" in mesh.axis_names:
                batch_axis = "dp"
            else:
                batch_axis = None

            head_axis = "tp" if "tp" in mesh.axis_names else None
            q_spec = P(batch_axis, head_axis, None, None)

            if seg_q is not None:
                seg_spec = P(batch_axis, None)
                flash = shard_map(
                    lambda q_, k_, v_, sq_, sk_: _tpu_flash_fn(
                        q_, k_, v_,
                        ab=None,
                        segment_ids=_tpu_flash_segment_ids(q=sq_, kv=sk_),
                        causal=is_causal,
                        sm_scale=sm_scale,
                    ),
                    mesh=mesh,
                    in_specs=(q_spec, q_spec, q_spec, seg_spec, seg_spec),
                    out_specs=q_spec,
                    check_rep=False,
                )
                out = flash(q, k, v, seg_q, seg_kv)
            else:
                flash = shard_map(
                    lambda q_, k_, v_: _tpu_flash_fn(
                        q_, k_, v_, ab=None, causal=is_causal, sm_scale=sm_scale,
                    ),
                    mesh=mesh,
                    in_specs=(q_spec, q_spec, q_spec),
                    out_specs=q_spec,
                    check_rep=False,
                )
                out = flash(q, k, v)

        if pad_len > 0:
            out = out[:, :, :L, :]
        return jnp.transpose(out, (0, 2, 1, 3))

    def __call__(self, hidden_states, position_ids, attention_mask=None):
        B, L, _ = hidden_states.shape
        
        q = self.q_proj(hidden_states)
        q = nn.with_logical_constraint(q, ('batch', 'seq', 'embed'))
        q = checkpoint_name(q, "q_proj")
        q = q.reshape(B, L, self.num_heads, self.head_dim)
        q = nn.with_logical_constraint(q, ('batch', 'seq', 'heads', 'head_dim'))
        
        k = self.k_proj(hidden_states)
        k = nn.with_logical_constraint(k, ('batch', 'seq', 'embed'))
        k = checkpoint_name(k, "k_proj")
        k = k.reshape(B, L, self.num_key_value_heads, self.head_dim)
        k = nn.with_logical_constraint(k, ('batch', 'seq', 'kv_heads', 'head_dim'))
        
        v = self.v_proj(hidden_states)
        v = nn.with_logical_constraint(v, ('batch', 'seq', 'embed'))
        v = checkpoint_name(v, "v_proj")
        v = v.reshape(B, L, self.num_key_value_heads, self.head_dim)
        v = nn.with_logical_constraint(v, ('batch', 'seq', 'kv_heads', 'head_dim'))
        
        q = self.q_norm(q)
        k = self.k_norm(k)

        cos, sin = self.rotary_emb(position_ids)
        cos, sin = cos[:, :, None, :], sin[:, :, None, :]

        q = (q * cos) + (rotate_half(q, interleaved=self._rope_rotate_interleaved) * sin)
        k = (k * cos) + (rotate_half(k, interleaved=self._rope_rotate_interleaved) * sin)

        use_flash = (self._attention_impl == "flash_tpu") and _tpu_flash_available
        if use_flash:
            out = self._flash_tpu_attention(q, k, v, attention_mask)
        else:
            out = jax.nn.dot_product_attention(
                q, k, v, bias=attention_mask,
            )

        out = out.astype(self.dtype)
        out = nn.with_logical_constraint(out, ('batch', 'seq', 'heads', 'head_dim'))
        
        out = self.o_proj(out.reshape(B, L, self.hidden_size))
        out = checkpoint_name(out, "o_proj")
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLTextMLP(nn.Module):
    config: Any
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16
    
    def setup(self):
        self.gate_proj = LoRADense(self.config.intermediate_size, use_bias=False, dtype=self.dtype, name="gate_proj", lora_rank=getattr(self.config, "lora_rank", 0), lora_alpha=getattr(self.config, "lora_alpha", 16.0))
        self.up_proj = LoRADense(self.config.intermediate_size, use_bias=False, dtype=self.dtype, name="up_proj", lora_rank=getattr(self.config, "lora_rank", 0), lora_alpha=getattr(self.config, "lora_alpha", 16.0))
        self.down_proj = LoRADense(self.config.hidden_size, use_bias=False, dtype=self.dtype, name="down_proj", lora_rank=getattr(self.config, "lora_rank", 0), lora_alpha=getattr(self.config, "lora_alpha", 16.0))
        
    def __call__(self, x):
        gate = self.gate_proj(x)
        gate = nn.with_logical_constraint(gate, ('batch', 'seq', 'mlp'))
        
        up = self.up_proj(x)
        up = nn.with_logical_constraint(up, ('batch', 'seq', 'mlp'))
        
        out = self.down_proj(nn.silu(gate) * up)
        return nn.with_logical_constraint(out, ('batch', 'seq', 'embed'))

class FlaxQwen3VLTextDecoderLayer(nn.Module):
    config: Any
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16
    
    def setup(self):
        self.self_attn = FlaxQwen3VLTextAttention(self.config, dtype=self.dtype)
        self.mlp = FlaxQwen3VLTextMLP(self.config, dtype=self.dtype)
        self.input_layernorm = FlaxQwen3VLTextRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps, dtype=self.dtype)
        self.post_attention_layernorm = FlaxQwen3VLTextRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps, dtype=self.dtype)
        
    def __call__(self, carry, position_ids, attention_bias, ds_layer_ids, ds_values, layer_idx, input_ids):
        hidden_states = carry
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states),
            position_ids,
            attention_bias,
        )
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        
        if ds_values is not None and ds_layer_ids is not None:
            image_token_id = int(getattr(self.config, "image_token_id", 151655))
            layer_idx = jnp.asarray(layer_idx, dtype=jnp.int32)
            ds_match = jnp.equal(ds_layer_ids, layer_idx)
            ds_exists = jnp.any(ds_match)
            ds_match_idx = jnp.argmax(ds_match.astype(jnp.int32))

            def _inject_ds(h):
                layer_raw_ds = ds_values[ds_match_idx]
                layer_ds = _compute_additive_injection_delta(input_ids, layer_raw_ds, image_token_id, h.dtype)
                h = h + layer_ds
                return nn.with_logical_constraint(h, ('batch', 'seq', 'embed'))

            hidden_states = jax.lax.cond(
                ds_exists,
                _inject_ds,
                lambda h: h,
                hidden_states,
            )
        
        return hidden_states, None

class FlaxAttentionPool(nn.Module):
    """Segment-aware multi-head attention pooling (MAP head; NV-Embed / CoCa style).

    A learnable per-head probe query attends — PER DOCUMENT SEGMENT — to that
    segment's token hidden states and returns one pooled vector per doc
    ``[B, max_docs, D]``. Replaces uniform mean / last-token pooling with a LEARNED,
    query-conditioned pool so the embedding can focus on the answer-relevant tokens
    that VQA-retrieval needs, while still serving retrieval / classification from the
    same vector. ``member`` ``[B, L, M]`` is the one-hot doc mask (already scope-
    restricted upstream, e.g. to <image> tokens); empty doc slots pool to the zero
    vector (masked out), which the downstream max-inside-sqrt L2-norm handles safely.
    """
    hidden_size: int
    num_heads: int = 8
    dtype: jnp.dtype = jnp.float32

    def setup(self):
        self.k_proj = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype, name="k_proj")
        self.v_proj = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype, name="v_proj")
        self.o_proj = nn.Dense(self.hidden_size, use_bias=False, dtype=self.dtype, name="o_proj")
        self.probe = self.param(
            "probe", nn.initializers.normal(0.02),
            (self.num_heads, self.hidden_size // self.num_heads))

    def __call__(self, hidden, member):
        B, L, D = hidden.shape
        M = member.shape[-1]
        H = self.num_heads
        Dh = D // H
        probe = self.probe.astype(self.dtype)                            # [H, Dh]
        k = self.k_proj(hidden).reshape(B, L, H, Dh)                     # [B, L, H, Dh]
        v = self.v_proj(hidden).reshape(B, L, H, Dh)                     # [B, L, H, Dh]
        scores = jnp.einsum("blhd,hd->blh", k, probe) * (Dh ** -0.5)     # [B, L, H]
        # per-document masked softmax over the L token axis (float32 for stability)
        neg = jnp.finfo(jnp.float32).min
        s = jnp.where(member[..., None] > 0,
                      scores[:, :, None, :].astype(jnp.float32), neg)    # [B, L, M, H]
        w = jax.nn.softmax(s, axis=1).astype(self.dtype)                 # over L
        pooled = jnp.einsum("blmh,blhd->bmhd", w, v).reshape(B, M, D)    # [B, M, D]
        out = self.o_proj(pooled)                                       # [B, M, D]
        has = (member.sum(axis=1) > 0)[..., None].astype(self.dtype)     # [B, M, 1]
        return out * has


class FlaxQwen3VLModelModule(nn.Module):
    config: Qwen3VLConfig
    dtype: jnp.dtype = jnp.bfloat16 # <--- Changed to bfloat16

    def setup(self):
        text_cfg = self.config.text_config
        vis_cfg = self.config.vision_config

        _text_attn_impl = str(getattr(text_cfg, "attention_impl", "xla"))
        if _text_attn_impl == "flash_tpu" and not _tpu_flash_available:
            import warnings
            warnings.warn(
                "text_attention_impl='flash_tpu' requested but Pallas flash_attention "
                "not available; falling back to XLA dot_product_attention.",
                stacklevel=2,
            )
        
        self.embed_tokens = nn.Embed(text_cfg.vocab_size, text_cfg.hidden_size, dtype=self.dtype, name="embed_tokens")

        # CP (MoCa modality-aware continual-pretrain) heads — present ONLY when the
        # matching flag is set, so the contrastive/embedding path never carries them (the
        # lm_head alone is ~311M params). See the moca-cp-recipe memory. Both heads are
        # DROPPED at the CP→contrastive handoff (weights forward, heads off).
        #   * cp_lm_head → lm_head: MoCa L_MLM / LLM2Vec MNTP. Reused verbatim from the BASE
        #     Qwen3-VL lm_head (tie_word_embeddings=False → a separate matrix) so a masked
        #     token is predicted from the PREVIOUS position's hidden state, zero new params.
        #   * cp_mae → mae_decoder (added in the MAE build step): reconstructs the original
        #     pre-noise image patch FEATURES at masked positions (feature MSE).
        self._cp_lm_head = bool(getattr(text_cfg, "cp_lm_head", False))
        if self._cp_lm_head:
            self.lm_head = nn.Dense(text_cfg.vocab_size, use_bias=False,
                                    dtype=self.dtype, name="lm_head")

        # Learned attention-pooling head (used only when pooling_type=="latent"; the
        # params are dead weight for mean/last runs). num_heads from config, default 8.
        self.attention_pool = FlaxAttentionPool(
            hidden_size=text_cfg.hidden_size,
            num_heads=int(getattr(text_cfg, "pool_num_heads", 8)),
            dtype=self.dtype, name="attention_pool")

        self._num_text_layers = text_cfg.num_hidden_layers
        self._scan_text_layers = bool(getattr(text_cfg, "scan_layers", False))
        self._scan_fallback_on_deepstack = bool(getattr(text_cfg, "scan_fallback_on_deepstack", False))
        
        _remat_text, _text_remat_policy = _resolve_text_remat_policy(text_cfg)
        Layer_Cls = nn.remat(
            FlaxQwen3VLTextDecoderLayer,
            prevent_cse=not self._scan_text_layers,
            policy=_text_remat_policy,
        ) if _remat_text else FlaxQwen3VLTextDecoderLayer

        if self._scan_text_layers:
            partition_name_key = getattr(nn, "PARTITION_NAME", "partition_name")
            ScannedLayer_Cls = nn.scan(
                Layer_Cls,
                variable_axes={"params": 0},
                split_rngs={"params": True},
                in_axes=(nn.broadcast, nn.broadcast, nn.broadcast, nn.broadcast, 0, nn.broadcast),
                length=self._num_text_layers,
                metadata_params={partition_name_key: "layers"},
            )
            self.text_layers = ScannedLayer_Cls(text_cfg, dtype=self.dtype, name="layers")
        else:
            self.text_layers = [
                Layer_Cls(text_cfg, dtype=self.dtype, name=str(i))
                for i in range(self._num_text_layers)
            ]

        self.norm = FlaxQwen3VLTextRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps, dtype=self.dtype, name="norm")
        self.visual = FlaxQwen3VLVisionTransformer(vis_cfg, dtype=self.dtype, name="visual")

    def _inject_modal_features(self, hidden_states, input_ids, modal_features, token_id, source_tag="vision", mode="replace"):
        if modal_features is None:
            return hidden_states
        if modal_features.ndim != 3:
            raise ValueError(f"Expected 3D modal_features [B, N, D], got {modal_features.shape}")

        B, N, D = modal_features.shape
        if N == 0:
            return hidden_states

        # NOTE: token-count validation is done in the data pipeline
        # (_assert_image_placeholder_count_np in fast_dataloader.py).
        # Do NOT add jax.debug.callback here — it forces a TPU→host sync
        # every step and destroys async dispatch.

        gathered = _compute_additive_injection_delta(input_ids, modal_features, token_id, hidden_states.dtype)
        token_mask = jnp.equal(input_ids, jnp.array(token_id, dtype=input_ids.dtype))[..., None]

        if mode == "replace":
            hidden_states = jnp.where(token_mask, gathered, hidden_states)
        elif mode == "add":
            hidden_states = hidden_states + gathered
        else:
            raise ValueError(f"Unsupported inject mode: {mode}")

        return nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))

    def _prepare_sparse_deepstack_inputs(self, hidden_states, ds_map):
        bsz = hidden_states.shape[0]
        hidden_dim = hidden_states.shape[-1]
        if not ds_map:
            # Keep K>=1 to avoid shape-0 gather/index edge cases under JIT.
            ds_layer_ids = jnp.array([-1], dtype=jnp.int32)
            ds_values = jnp.zeros((1, bsz, 1, hidden_dim), dtype=hidden_states.dtype)
            ds_values = nn.with_logical_constraint(ds_values, ('num_ds', 'batch', 'seq', 'embed'))
            return ds_layer_ids, ds_values

        ds_items = sorted(ds_map.items(), key=lambda kv: int(kv[0]))
        ds_tokens = int(ds_items[0][1].shape[1])
        layer_ids = []
        values = []
        for layer_i, feat in ds_items:
            layer_i = int(layer_i)
            if feat.shape[-1] != hidden_dim:
                raise ValueError(
                    f"Deepstack hidden dim mismatch at layer {layer_i}: "
                    f"expected {hidden_dim}, got {feat.shape[-1]}"
                )
            if feat.shape[1] != ds_tokens:
                raise ValueError(
                    "All deepstack features must share the same token length for sparse deepstack. "
                    f"Expected {ds_tokens}, got {feat.shape[1]} at layer {layer_i}."
                )
            values.append(nn.with_logical_constraint(feat.astype(hidden_states.dtype), ('batch', 'seq', 'embed')))
            layer_ids.append(layer_i)

        ds_layer_ids = jnp.asarray(layer_ids, dtype=jnp.int32)
        ds_values = jnp.stack(values, axis=0)
        ds_values = nn.with_logical_constraint(ds_values, ('num_ds', 'batch', 'seq', 'embed'))
        return ds_layer_ids, ds_values

    def _run_text_layers_loop_from_scan_params(
        self,
        hidden_states,
        position_ids,
        attention_bias,
        ds_layer_ids,
        ds_values,
        input_ids,
    ):
        # Stability fallback: execute per-layer apply from stacked scan params.
        scan_params = self.variables["params"]["layers"]
        layer_mod = FlaxQwen3VLTextDecoderLayer(self.config.text_config, dtype=self.dtype)
        for i in range(self._num_text_layers):
            layer_params = jax.tree_util.tree_map(lambda x, idx=i: x[idx], scan_params)
            hidden_states, _ = layer_mod.apply(
                {"params": layer_params},
                hidden_states,
                position_ids,
                attention_bias,
                ds_layer_ids,
                ds_values,
                jnp.asarray(i, dtype=jnp.int32),
                input_ids,
            )
        return hidden_states

    def __call__(self, input_ids, attention_mask, pixel_values, position_ids=None, image_grid_thw=None, deterministic=True, return_dict=True, **kwargs):
        # 1. Text Embeds
        hidden_states = self.embed_tokens(input_ids)
        hidden_states = nn.with_logical_constraint(hidden_states, ('batch', 'seq', 'embed'))
        disable_vision = bool(kwargs.get("disable_vision", False))

        vision_pooling_mask = None
        if disable_vision:
            deepstack_features = []
        else:
            vision_attention_mask = kwargs.get("vision_attention_mask", None)

            if vision_attention_mask is not None and vision_attention_mask.ndim == 2:
                merge_factor = int(self.config.vision_config.spatial_merge_size) ** 2
                n_pre = vision_attention_mask.shape[-1]
                if merge_factor > 1 and n_pre % merge_factor == 0:
                    grouped = vision_attention_mask.reshape(
                        vision_attention_mask.shape[0], -1, merge_factor
                    )
                    vision_pooling_mask = jnp.mean(
                        grouped.astype(jnp.float32), axis=-1
                    )

            if vision_attention_mask is not None:
                if vision_attention_mask.ndim == 2:
                    vision_attention_mask = jnp.expand_dims(vision_attention_mask, axis=(1, 2))
                elif vision_attention_mask.ndim == 3:
                    vision_attention_mask = jnp.expand_dims(vision_attention_mask, axis=1)
                vision_attention_mask = (
                    (1.0 - vision_attention_mask.astype(self.dtype)) * -10000.0
                ).astype(self.dtype)

            vision_embeds, deepstack_features = self.visual(
                pixel_values.astype(self.dtype), # <--- Ensure pixel values enter as bf16
                image_grid_thw=image_grid_thw,
                external_pos_embeds=kwargs.get("external_pos_embeds", None),
                external_rotary_emb=kwargs.get("external_rotary_emb", None),
                attention_mask=vision_attention_mask,
                # Packed block-diagonal via native flash SegmentIds (avoids the dense [L,L] mask).
                vision_segment_ids=kwargs.get("vision_segment_ids", None),
            )

            # 🟢 Removed optimization barriers

            hidden_states = self._inject_modal_features(
                hidden_states,
                input_ids,
                vision_embeds,
                int(getattr(self.config, "image_token_id", 151655)),
                source_tag="vision_init",
                mode="replace",
            )
        
        B, L = input_ids.shape
        if attention_mask is not None:
            key_mask = jnp.expand_dims(attention_mask.astype(self.dtype), axis=(1, 2))  
        else:
            key_mask = jnp.ones((B, 1, 1, L), dtype=self.dtype)
            
        use_causal_mask = kwargs.get("use_causal_mask", True)
        bidirectional_readout = kwargs.get("bidirectional_readout", False)
        # PACKING: per-doc segment ids [B, L] (0=pad, 1..K docs). When present the
        # attention is made BLOCK-DIAGONAL — a token attends only tokens in the SAME
        # document — so several docs packed into one sequence stay independent.
        # Backward-compatible: segment_ids=None reproduces the original bias exactly.
        segment_ids = kwargs.get("segment_ids", None)

        if use_causal_mask:
            # changed: dtype="bool").astype(self.dtype)
            causal_mask = nn.make_causal_mask(jnp.ones((1, L), dtype=jnp.int32), dtype="bool").astype(self.dtype)
            combined_mask = key_mask * causal_mask

            if bidirectional_readout:
                if attention_mask is not None:
                    lengths = jnp.sum(attention_mask, axis=1, dtype=jnp.int32)
                    valid = lengths > 0
                    last_idx = jnp.clip(lengths - 1, 0, L - 1)
                else:
                    valid = jnp.ones((B,), dtype=bool)
                    last_idx = jnp.full((B,), L - 1, dtype=jnp.int32)

                # changed: dtype=self.dtype
                row_selector = jax.nn.one_hot(last_idx, L, dtype=self.dtype)
                row_selector = row_selector * valid.astype(self.dtype)[:, None]
                row_gate = row_selector[:, None, :, None]
                key_mask_2d = jnp.broadcast_to(key_mask, (B, 1, L, L))
                combined_mask = combined_mask * (1.0 - row_gate) + key_mask_2d * row_gate
        else:
            combined_mask = key_mask  # [B,1,1,L] — fully bidirectional (padding only)

        if segment_ids is not None:
            seg_eq = (segment_ids[:, :, None] == segment_ids[:, None, :])[:, None, :, :].astype(self.dtype)  # [B,1,L,L]
            combined_mask = jnp.broadcast_to(combined_mask, (B, 1, L, L)) * seg_eq

        # changed: astype(self.dtype)
        attention_bias = ((1.0 - combined_mask) * -10000.0).astype(self.dtype)

        # tell XLA to shard only the batch; every later dimension is None (not sharded)
        attention_bias = nn.with_logical_constraint(
            attention_bias, 
            ('batch',) + (None,) * (attention_bias.ndim - 1)
        )
        
        if position_ids is None:
            # zeros_like inherits the FSDP sharding of input_ids, so the position ids are sharded the same way
            # (input_ids is [B, L] and already spread over the TPU cores)
            base_zeros = jnp.zeros_like(input_ids, dtype=jnp.int32) 
            
            # a 1-D sequence plus base_zeros, which forces a data dependency
            seq = jnp.arange(L, dtype=jnp.int32)
            pos_2d = base_zeros + seq[None, :]  # shape: [B, L], already sharded here
            
            # broadcast to 3-D
            position_ids = jnp.broadcast_to(pos_2d[None, :, :], (3, B, L))

        position_ids = nn.with_logical_constraint(position_ids, (None, 'batch', 'seq'))

        num_layers = self._num_text_layers
        targets = tuple(int(i) for i in self.config.vision_config.deepstack_visual_indexes)
        # Opt-in HF parity (text_config.deepstack_inject_layers). "legacy_vision_index"
        # (default): feature k is added after LLM layer deepstack_visual_indexes[k].
        # "hf_first_n": after LLM layer k (HF Qwen3VLTextModel: layer_idx < len(embeds)).
        deepstack_inject_layers = str(getattr(self.config.text_config, "deepstack_inject_layers", "legacy_vision_index"))
        if deepstack_inject_layers == "hf_first_n":
            targets = tuple(range(len(targets)))
        elif deepstack_inject_layers != "legacy_vision_index":
            raise ValueError(
                "text_config.deepstack_inject_layers must be 'legacy_vision_index' or 'hf_first_n', "
                f"got {deepstack_inject_layers!r}"
            )
        if len(deepstack_features) > 0 and len(deepstack_features) != len(targets):
            raise ValueError(
                f"deepstack_features count ({len(deepstack_features)}) != "
                f"deepstack_visual_indexes count ({len(targets)})"
            )
        ds_map = {layer_i: feat for layer_i, feat in zip(targets, deepstack_features) if 0 <= layer_i < num_layers}
        ds_layer_ids, ds_values = self._prepare_sparse_deepstack_inputs(hidden_states, ds_map)

        scan_fallback_on_deepstack = bool(
            kwargs.get("scan_fallback_on_deepstack", self._scan_fallback_on_deepstack)
        )
        use_deepstack = len(ds_map) > 0
        fallback_to_loop_from_scan = (
            self._scan_text_layers
            and use_deepstack
            and scan_fallback_on_deepstack
            and (not self.is_mutable_collection("params"))
        )

        if fallback_to_loop_from_scan:
            hidden_states = self._run_text_layers_loop_from_scan_params(
                hidden_states,
                position_ids,
                attention_bias,
                ds_layer_ids,
                ds_values,
                input_ids,
            )
        elif self._scan_text_layers:
            layer_indices = jnp.arange(self._num_text_layers, dtype=jnp.int32)
            hidden_states, _ = self.text_layers(
                hidden_states,
                position_ids,
                attention_bias,
                ds_layer_ids,
                ds_values,
                layer_indices,
                input_ids,
            )
        else:
            for i, layer_module in enumerate(self.text_layers):
                hidden_states, _ = layer_module(
                    hidden_states,
                    position_ids,
                    attention_bias,
                    ds_layer_ids,
                    ds_values,
                    jnp.asarray(i, dtype=jnp.int32),
                    input_ids,
                )

        final_hidden = hidden_states
        hidden_states = self.norm(final_hidden)

        # CP MNTP hook: per-token vocab logits = lm_head over the post-norm hidden states.
        # The i-1 label shift + masked-position cross-entropy live in the CP loss
        # (src/training/mntp.py); the data pipeline supplies masked input_ids + labels.
        # Additive kwarg, default off — no existing path changes.
        if kwargs.get("return_logits", False):
            logits = self.lm_head(hidden_states)
            if not return_dict:
                return (logits,)
            return FlaxBaseModelOutput(last_hidden_state=logits, hidden_states=None)

        # DEBUG/parity hook: return the raw per-token hidden states (post final
        # norm, pre pooling). Additive kwarg, default off — no existing path changes.
        if kwargs.get("return_unpooled", False):
            if not return_dict:
                return (hidden_states,)
            return FlaxBaseModelOutput(last_hidden_state=hidden_states, hidden_states=None)

        pooling_type = str(kwargs.get("pooling_type", "mean")).lower()
        pooling_scope = str(kwargs.get("pooling_scope", "all")).lower()

        # PACKING: one L2-normalized embedding per document segment -> [B, max_docs, D].
        # (Empty doc slots pool to 0; mask them out downstream via doc_valid.)
        max_docs = kwargs.get("max_docs", None)
        if segment_ids is not None and max_docs is not None:
            slots = jnp.arange(1, int(max_docs) + 1)
            member = (segment_ids[:, :, None] == slots[None, None, :]).astype(hidden_states.dtype)  # [B,L,M]
            # Respect the image-side pooling scope (config default "image_tokens"):
            # restrict each doc's pool to its <image> placeholder tokens, matching the
            # unpacked path's scoped pooling (and stage1 checkpoint semantics). Docs
            # with no image tokens fall back to the whole segment (mirrors the
            # has_visible_image_token fallback of the unpacked path).
            if pooling_scope == "image_tokens" and input_ids is not None:
                img_tok = (input_ids == self.config.image_token_id).astype(hidden_states.dtype)  # [B,L]
                member_scoped = member * img_tok[:, :, None]
                has_img = member_scoped.sum(axis=1, keepdims=True) > 0                            # [B,1,M]
                member = jnp.where(has_img, member_scoped, member)
            if pooling_type == "dual":
                # concat unit-norm MEAN (retrieval) + unit-norm LATENT (VQA) -> [B,M,2D];
                # the final L2-norm below makes sim = 0.5*(cos_mean + cos_latent). Trained
                # end-to-end so the backbone serves BOTH readouts (mean is param-free).
                _sum = jnp.einsum("bld,blm->bmd", hidden_states, member)
                _mean = _sum / jnp.maximum(member.sum(axis=1)[..., None], 1.0)          # [B,M,D]
                _lat = self.attention_pool(hidden_states, member)                       # [B,M,D]
                _mean = _mean / jnp.sqrt(jnp.maximum(jnp.sum(_mean * _mean, -1, keepdims=True), 1e-24))
                _lat = _lat / jnp.sqrt(jnp.maximum(jnp.sum(_lat * _lat, -1, keepdims=True), 1e-24))
                doc_emb = jnp.concatenate([_mean, _lat], axis=-1)                       # [B,M,2D]
            elif pooling_type == "latent":
                doc_emb = self.attention_pool(hidden_states, member)  # [B,M,D] learned MAP
            elif pooling_type == "last":
                pos = jnp.arange(L)
                last = jnp.where(member > 0, pos[None, :, None] + 1, 0).max(axis=1) - 1  # [B,M]
                safe = jnp.clip(last, 0, L - 1)
                doc_emb = jnp.take_along_axis(hidden_states, safe[:, :, None], axis=1)  # [B,M,D]
                doc_emb = doc_emb * (last >= 0)[..., None].astype(hidden_states.dtype)
            else:
                summed = jnp.einsum("bld,blm->bmd", hidden_states, member)  # [B,M,D]
                doc_emb = summed / jnp.maximum(member.sum(axis=1)[..., None], 1.0)
            # L2-normalize with the maximum INSIDE the sqrt. Empty doc slots pool to
            # the ZERO vector; sqrt(sum(x^2)) has a NaN gradient at x=0 (d||x||/dx =
            # x/||x|| = 0/0) even when the forward is guarded by maximum(norm, eps),
            # and 0-cotangent * NaN = NaN — one empty slot poisons ALL grads/params
            # (live run: step-1 loss finite, params NaN after the first update).
            # maximum BEFORE sqrt keeps the gradient exactly 0 at zero vectors.
            _sq = jnp.sum(doc_emb * doc_emb, axis=-1, keepdims=True)
            doc_emb = doc_emb / jnp.sqrt(jnp.maximum(_sq, 1e-24))
            if not return_dict:
                return (doc_emb,)
            return FlaxBaseModelOutput(last_hidden_state=doc_emb, hidden_states=None)

        if pooling_type == "mean":
            embeddings = self._pooling_mean(
                hidden_states,
                attention_mask,
                input_ids=input_ids,
                pooling_scope=pooling_scope,
                vision_pooling_mask=vision_pooling_mask,
            )
        elif pooling_type == "last":
            embeddings = self._pooling_last(
                hidden_states,
                attention_mask,
                input_ids=input_ids,
                pooling_scope=pooling_scope,
                vision_pooling_mask=vision_pooling_mask,
            )
        else:
            raise ValueError(f"Unsupported pooling_type: {pooling_type}. Expected 'mean' or 'last'.")
        
        embeddings = embeddings / jnp.linalg.norm(embeddings, axis=-1, keepdims=True)
        embeddings = nn.with_logical_constraint(embeddings, ('batch', 'embed'))
        
        if not return_dict: return (embeddings,)
        return FlaxBaseModelOutput(last_hidden_state=embeddings, hidden_states=None)

    def _build_pooling_mask(
        self,
        hidden_states,
        attention_mask,
        input_ids=None,
        pooling_scope: str = "all",
        vision_pooling_mask=None,
    ):
        if attention_mask is None:
            base_mask = jnp.ones(hidden_states.shape[:2], dtype=hidden_states.dtype)
        else:
            base_mask = attention_mask.astype(hidden_states.dtype)

        if pooling_scope == "all":
            return base_mask
        if pooling_scope != "image_tokens":
            raise ValueError(
                f"Unsupported pooling_scope: {pooling_scope}. Expected 'all' or 'image_tokens'."
            )
        if input_ids is None:
            return base_mask

        image_token_id = int(getattr(self.config, "image_token_id", 151655))
        image_mask = jnp.equal(
            input_ids,
            jnp.asarray(image_token_id, dtype=input_ids.dtype),
        ).astype(hidden_states.dtype)
        scoped_mask = image_mask * base_mask

        if vision_pooling_mask is not None:
            feat_idx = jnp.cumsum(image_mask.astype(jnp.int32), axis=1) - 1
            safe_idx = jnp.clip(feat_idx, 0, vision_pooling_mask.shape[1] - 1)
            vis_weights = jnp.take_along_axis(
                vision_pooling_mask.astype(hidden_states.dtype), safe_idx, axis=1
            )
            scoped_mask = scoped_mask * vis_weights

        has_visible_image_token = jnp.sum(scoped_mask, axis=1, keepdims=True) > 0
        return jnp.where(has_visible_image_token, scoped_mask, base_mask)

    def _pooling_last(self, hidden_states, attention_mask, input_ids=None, pooling_scope: str = "all", vision_pooling_mask=None):
        pool_mask = self._build_pooling_mask(
            hidden_states,
            attention_mask,
            input_ids=input_ids,
            pooling_scope=pooling_scope,
            vision_pooling_mask=vision_pooling_mask,
        )
        idx = jnp.arange(hidden_states.shape[1], dtype=jnp.int32)[None, :]
        masked_idx = jnp.where(pool_mask > 0, idx, jnp.full_like(idx, -1))
        last_idx = jnp.max(masked_idx, axis=1)

        if attention_mask is None:
            fallback_lengths = jnp.full((hidden_states.shape[0],), hidden_states.shape[1], dtype=jnp.int32)
        else:
            fallback_lengths = jnp.sum(attention_mask, axis=1, dtype=jnp.int32)
        fallback_idx = jnp.maximum(fallback_lengths - 1, 0)
        last_idx = jnp.where(last_idx >= 0, last_idx, fallback_idx)
        return jnp.take_along_axis(hidden_states, last_idx[:, None, None], axis=1).squeeze(1)

    def _pooling_mean(self, hidden_states, attention_mask, input_ids=None, pooling_scope: str = "all", vision_pooling_mask=None):
        pool_mask = self._build_pooling_mask(
            hidden_states,
            attention_mask,
            input_ids=input_ids,
            pooling_scope=pooling_scope,
            vision_pooling_mask=vision_pooling_mask,
        )
        mask = pool_mask[..., None]
        hidden_masked = hidden_states * mask
        sum_embeddings = jnp.sum(hidden_masked, axis=1)
        sum_mask = jnp.sum(mask, axis=1)
        sum_mask = jnp.maximum(sum_mask, jnp.asarray(1.0, dtype=hidden_states.dtype))
        return sum_embeddings / sum_mask

class FlaxQwen3VLForEmbedding:
    def __init__(self, config: Qwen3VLConfig, _do_init=False, dtype=jnp.bfloat16, **kwargs): # <--- Changed to bfloat16
        self.config = config
        self.module = FlaxQwen3VLModelModule(config, dtype=dtype)
        self.params = None
        if _do_init:
            print("Init random params...")
            rng = jax.random.PRNGKey(0)
            ids = jnp.ones((1, 10), dtype=jnp.int32)
            mask = jnp.ones((1, 10), dtype=jnp.int32)
            pix = jnp.ones((1, 2, 448, 448, 3), dtype=jnp.float32)
            grid = jnp.array([[1, 28, 28]], dtype=jnp.int32)
            self.params = self.module.init(rng, ids, mask, pix, image_grid_thw=grid)['params']

    def __call__(self, *args, **kwargs):
        return self.module.apply({'params': self.params}, *args, **kwargs)
