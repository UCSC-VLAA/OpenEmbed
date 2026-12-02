"""Qwen3.5-2B embedding model for TPU TRAINING: packed bins, frozen bf16 base + float32 LoRA, frozen vision per image.

Pieces (all proven modules are reused, nothing numerically new except the bf16 vision attention):

* LLM (``OpenEmbedQwen35LLM``): ``modeling_qwen3_5.FlaxQwen35DecoderLayer`` x 24 with the training options of
  ``Qwen35TextConfig`` - ``attention_impl`` "xla_sdpa" (default) or "flash_bf16ctx", ``gdn_impl="chunked"``
  ``gdn_chunk_size=32``, LoRADense adapters (rank ``min(r, in, out)``, uniform scale alpha/r). Layers run as 6
  superblocks [lin, lin, lin, full] under ``nn.scan`` with per-layer ``nn.remat(policy=<remat_policy>,
  prevent_cse=False)`` (True with ``remat_barrier``) (``scan_layers=True``; params stacked with ``stack_superblocks``), or as the plain 24-layer
  list (``scan_layers=False``, the converter's ``layers_{i}`` tree, remat with prevent_cse=True).
  Inputs are ONE shard's packed bins (the batch contract of ``openembed.packer``): ``input_ids/segment_ids [B, L]``,
  per-document 3-D ``position_ids [3, B, L]``, ``vision_token_index [B, L]`` into this shard's vision features, and
  ``doc_pos [D]`` (flat ``bin * L + pos`` of each document's ``<embedding>``, -1 empty). Output: float32 L2
  embeddings [D, 2048] (empty slots exactly 0) + the gathered-token check.
* Vision (``vision_tower_bins``): a functional re-implementation of the frozen Qwen3-VL tower of
  ``modeling_qwen3_vl.FlaxQwen3VLVisionTransformer`` as configured by Qwen3.5 (no deepstack, exact merger GELU), on
  the SAME param tree (``visual/...``). One image per bin; a bin holds ``Nb`` patches, the valid prefix is the image
  (``n_patches``), the rest is masked on the key side and discarded. ``precision="bf16"`` (training): bf16 weights and
  activations, attention logits AND softmax in bf16, LayerNorm math in float32 (flax LayerNorm semantics). ``"f32"``:
  float32 everything with ``jax.nn.dot_product_attention`` (float32 logits/softmax) == the legacy module in float32.
  Bins of one bucket run in groups under ``lax.map`` (memory cap); a group with no valid bin is skipped by
  ``lax.cond``.
* Host input preparation (``prepare_host_batch``): batch contract v2 (``openembed.packer``, one image per vision slot,
  per-shard document / slot regions) -> ``packer.split_by_shard`` arrays with a leading shard axis (sharded on
  ``data``) + per-slot position tables built from ``vis{k}_grid_thw``; the global document index used by the loss is
  ``host * D + doc`` and the loss arrays get multi-host offsets (``pos_cid + host * C``, ``c_owner + host * R``).

numpy + jax + flax. The float32 matmul precision flag is the CALLER's job (``trainer`` asserts it).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from models.configuration_qwen3_5 import FULL_ATTENTION, LINEAR_ATTENTION, LORA_TARGETS_ALL, Qwen35Config
from openembed.lora import POOL_KEY, merge_trees as merge_lora_trees
from models.modeling_qwen3_5 import (
    REMAT_POLICIES,
    FlaxQwen35DecoderLayer,
    FlaxQwen35RMSNorm,
    _f32_inv_freq,
    _remat_policy,
    build_attention_aux,
    build_vision_inputs,
    l2_normalize_f32,
    mrope_cos_sin,
)

__all__ = [
    "TrainModelConfig", "training_qwen35_config", "superblock_period", "stack_superblocks", "unstack_superblocks",
    "OpenEmbedQwen35LLM", "layer_side_inputs", "superblock_layers", "llm_forward_collect", "llm_lora_grad_from_stash",
    "vision_tower_bins", "vision_features_for_shard", "prepare_host_batch", "vision_slot_key",
    "VISION_SLOT_FIELDS", "HOST_SHARDED_KEYS", "HOST_ROW_KEYS", "HOST_COL_KEYS", "HOST_TEACHER_ROW_KEYS",
    "HOST_TEACHER_COL_KEYS",
]

VISION_PRECISIONS = ("bf16", "f32")
PATCHES_PER_TOKEN = 4
PATCH_DIM_U8 = 768
VISION_FLASH_OPTS = ("bq512",)     # TrainModelConfig.vision_flash_opts ("lean" removed 2026-10-20)


def vision_flash_options(spec: str) -> Tuple[str, ...]:
    """``"bq512:bq512"`` -> ("bq512",): sorted, without repeats (one program, one record per set);
    raises on an unknown name."""
    names = tuple(sorted({s.strip() for s in str(spec or "").split(":") if s.strip()}))
    bad = [s for s in names if s not in VISION_FLASH_OPTS]
    if bad:
        raise ValueError(f"vision_flash_opts: {bad} not in {VISION_FLASH_OPTS}")
    return names


# ======================================================================================================================
# config
# ======================================================================================================================
@dataclass(frozen=True)
class TrainModelConfig:
    """Training-path model knobs (coordinator decisions 2-7). Hashable: part of the compiled-program identity."""
    attention_impl: str = "xla_sdpa"      # 6 full-attention layers: "xla_sdpa" | "flash_bf16ctx" | "splash_bf16ctx"
    gdn_chunk_size: int = 32              # every bin type (A-M5: C=32 fastest for "chunked"; trsm cliff above 32).
    # "pallas" uses the same chunk (time block = 8 chunks): C=128 fastest there (fwd 4.08 vs 5.30 ms at C=64)
    # "chunked": gated_delta_rule.gdr_packed_chunked in XLA; "pallas": models.gdn_pallas fused kernels (2026-09-23,
    # v5p 4 x 4096 x 16 heads: fwd 4.08 vs 7.08 ms, fwd+bwd 9.73 vs 18.28 ms, outputs 1e-6 / grads 1.6e-7 relative)
    gdn_impl: str = "chunked"
    # 2026-10-13: "chunk" | "block" = the Pallas GDN kernels skip each row's trailing dead chunks (bin tail padding and
    # the time padding to the 1024-token block), "" = off (today's program). Bitwise the same loss and gradients
    # (tests/test_gdn_skip_dead.py), so it is NOT in to_json (the run fingerprint): a run resumes with it on or off.
    # It is in the program-store key (the dataclass itself). Timed on one v6e host only: the branch README's C08.
    gdn_skip_dead: str = ""
    remat: bool = True                    # per decoder layer
    # Per-layer remat policy (models.modeling_qwen3_5._remat_policy). "nothing_saveable" recomputes the whole layer
    # forward in the backward pass. "save_mlp" keeps the MLP gate/up projection outputs (24.6 KB/token/layer), so the
    # backward re-runs no MLP matmul; "save_proj" also keeps the attention q/k/v and GDN qkv/z/a/b projection outputs
    # (~40 KB/token/layer). Until 2026-09-23 this field was IGNORED: _SuperBlock hard-coded nothing_saveable, so the
    # 2026-09-21 "dots_saveable / three-arm" comparisons ran one and the same program (identical HBM peaks) and say
    # nothing about the policy. A geometry changes policy only after its HBM is measured (tools/hbm_probe.py).
    remat_policy: str = "nothing_saveable"
    # 2026-10-18: an optimization barrier on each layer's recompute inside a scanned superblock (nn.remat with
    # prevent_cse=True). Without it XLA may run the recomputes of a superblock's four layers side by side in the
    # backward, so their activations are alive together. 2B synthetic A/B (same batches,
    # production micro-batches, stash off): runtime HBM peak 57.2 -> 41.1 GiB, step -0.6% to -2.1%, loss within bf16
    # noise (3.9e-3); 9B with FSDP 25-36 GiB smaller at compile time. Other programs and, when on, another fingerprint.
    # False = every run so far.
    remat_barrier: bool = False
    scan_layers: bool = True              # 6 x [lin, lin, lin, full] superblocks under nn.scan
    lora_rank: int = 64
    lora_alpha: float = 64.0              # alpha == r -> scale 1
    lora_targets: Tuple[str, ...] = LORA_TARGETS_ALL
    lora_init_scale: float = 0.01
    vision_precision: str = "bf16"        # "bf16" (training) | "f32" (parity)
    # "arith" replaces the 256-entry normalisation table gather with (x - 127.5) * (1/127.5). Measured
    # 2026-09-22 on a real it2t_s step: the gather was 790 ms of a 5062 ms step (0.4 GB/s -- a random-access
    # gather has no fast path on this TPU); the step went to 4203 ms, -17.0%, with the LLM scans unchanged to
    # within 1 ms. Bit-identical for all 256 codes after the bf16 round (tests/test_pixels_norm_arith.py).
    # "lut" keeps the table: the A/B arm, and the only correct choice at float32 precision.
    patch_norm: str = "arith"             # "arith" | "lut"
    vision_group: int = 4                 # vision bins per lax.map element (memory cap)
    # frozen-tower attention: "dense" (bf16 logits + bf16 softmax einsum, production) | "splash" (Pallas, float32
    # logits/softmax in-kernel; changes the tower's numerics slightly -- check embeddings before switching) |
    # "flash" (the older Pallas TPU flash kernel: head_dim 64 without zero padding, float32 logits/softmax) |
    # "vflash" (models/vision_flash.py: head_dim 64, float32 softmax, blocks past each image's valid prefix skipped;
    # padding query rows come out 0 instead of attending, which the tower discards anyway) | "vflash2"
    # (models/vision_flash2.py: two heads per 128 lanes; with adapters in the tower its gradient path runs the
    # kernel's Pallas backward, 2026-10-06) | "vflash2d" (the same forward; the gradient path differentiates a dense
    # float32 attention instead -- the pre-10-06 behaviour, kept as the A/B arm) | "vflash2dh" (as "vflash2d" with the
    # dense gradient path at HIGHEST matmul precision: the numerics reference of the A/B benches, not for training)
    vision_attention: str = "dense"
    # 2026-10-13, opt-in options of the "vflash2" kernels (models/vision_flash2_lean.py), ':'-separated; "" = the kernels
    # of vision_flash2.py as they were (the same programs, byte for byte). "bq512": forward query blocks of 512 for
    # buckets of at most 2048 patches (1024 otherwise). It keeps every bit (CPU, Pallas interpret mode, on a matmul
    # that computes each row on its own as the MXU does: tests/test_vision_flash2_lean.py; and on v6e and v5p train
    # steps). Removed after train steps on a chip: "mxusum" (2026-10-17, v6e: less precise), "fusedbwd" (2026-10-18,
    # v6e: one backward kernel, not bitwise in the step, its largest-leaf errors against float32 larger than without
    # it) and "lean" (2026-10-20, v5p: q scaled by 1/8 before the kernel; not bitwise in the document families'
    # step, and against float32 not shown not less precise).
    # src/openembed/tools/vis_attn_lean_bench.py times them, --bench_ab arms vision_flash_opts=... the step.
    vision_flash_opts: str = ""
    vision_skip_empty_groups: bool = True
    # GradCache pass-1 stash (2026-09-24): how many of a step's micro-batches keep every layer's INPUT from the pass-1
    # forward (0 = none, -1 = all). Pass 2 then runs each stashed micro-batch as per-layer recompute + backward from
    # those inputs (llm_lora_grad_from_stash) instead of forward + recompute + backward -- the pass-2 forward was
    # 15.6-18.9% of device time in every GradCache geometry of a production trace. Costs HBM: 25 x bins x bin_len
    # x hidden x 2 bytes per stashed micro-batch (bf16; it2i_large__b400: 7.8 GiB). Same loss / gradient up to
    # floating-point program noise (tests/test_gradcache_stash.py). Single-pass programs (n_micro 1) ignore it.
    gradcache_stash: int = 0
    # LoRA in the vision tower (2026-09-29, E5 of the at-scale recipe). 0 = the tower is frozen and runs outside the
    # gradient, as in every run so far. r > 0 = every block's attn.qkv / attn.proj / mlp.linear_fc1 / linear_fc2
    # carries an adapter (openembed.lora.vision_lora_modules); the tower still runs ONCE per step without gradients, and
    # after the LLM's backward the cotangent of the vision features is pulled back through the tower, one group of
    # images at a time (vision_lora_grad_for_shard). alpha 0 = alpha == rank (scale 1).
    vision_lora_rank: int = 0
    vision_lora_alpha: float = 0.0
    vision_lora_group: int = 1            # images per group of the tower's BACKWARD (memory cap; with "vflash2d" the
                                          # dense attention vjp of one 4096-patch image is 16 x 4096 x 4096 float32 =
                                          # 1.07 GiB a tensor; the "vflash2" backward keeps no N x N tensor)
    vision_lora_blocks: int = 0           # adapters in the LAST n blocks of the tower (0 = all; the tower of
                                          # Qwen3.5-2B has 24). The backward ends at the first adapted block and the
                                          # blocks before it run the forward kernel
    vision_lora_freeze: bool = False      # 2026-10-08: the tower's adapters take part in the forward (from --init_from)
                                          # but are not trained: no backward through the tower, their gradient is zero
                                          # and the update leaves them bitwise unchanged (the frozen-vision finishing
                                          # counterpart of the clean recipe)
    vision_lora_keep_mid: bool = True     # with adapters in the last n blocks only: the step's forward keeps the
                                          # activations that enter the first adapted block ([slots, patches, 1024]
                                          # bf16 per bucket: 3.5-3.8 GiB a chip in the largest geometries) and the
                                          # gradient starts from them instead of running the blocks before it again
    vision_full: bool = False             # 2026-10-21: FULL fine-tuning of the tower. Every block's attn.qkv / attn.proj /
                                          # mlp.linear_fc1 / linear_fc2 kernel carries a float32 full-rank ``delta`` leaf
                                          # (the forward uses W + delta, rounded once to the compute dtype; delta is zero
                                          # at start, so step 0 is the frozen tower); the deltas live where the adapters
                                          # would (trainable["lora"]["visual"]) and take the adapters' backward path
                                          # (group by group; vision_lora_group / _blocks / _keep_mid apply).
                                          # vision_lora_rank must be 0: the tower is trained one way or the other.
    pool_latents: int = 0                 # 2026-10-22: K > 0 = latent attention pooling in the readout (attention_pool):
                                          # K learned queries attend over each document's own tokens (after the final
                                          # norm), the mean of their outputs is ADDED to the <embedding> token's state
                                          # before the L2. Head = trainable["lora"]["pool"] (lora.init_pool_head_params;
                                          # v_proj zero at start = today's embeddings bitwise). 0 = no head (every run
                                          # so far); then neither field is in to_json.
    pool_dim: int = 256                   # the latents' / keys' width Dq
    llm_full: bool = False                # 2026-10-29: FULL fine-tuning of the LLM. Every LoRA-target Linear of every
                                          # decoder layer carries a float32 full-rank ``delta`` leaf (the forward uses
                                          # W + delta, rounded once to the compute dtype; zero at start, so step 0 is
                                          # the base model with its adapters). The deltas live next to the adapters in
                                          # trainable["lora"]["blocks"] (lora.init_llm_delta_params), with lora_rank 0
                                          # alone. Their own clipping group and LR multiple (trainer --llm_lr_mult).
                                          # FSDP splits them like any blocks leaf. Not in to_json when off.
    lora_freeze: bool = False             # 2026-10-29: the LLM's adapters (from --init_from) shape the forward but are not
                                          # trained: their gradient is zeroed and their leaves kept bitwise (no weight
                                          # decay). For a full fine-tuning on top of a LoRA checkpoint without merging.
                                          # Needs lora_rank > 0. Not in to_json when off.

    def __post_init__(self):
        if self.attention_impl not in ("xla_sdpa", "flash_bf16ctx", "splash_bf16ctx", "xla"):
            raise ValueError(f"attention_impl {self.attention_impl!r}")
        if self.patch_norm not in ("arith", "lut"):
            raise ValueError(f"patch_norm {self.patch_norm!r}")
        if self.vision_precision not in VISION_PRECISIONS:
            raise ValueError(f"vision_precision {self.vision_precision!r}")
        if self.vision_attention not in ("dense", "splash", "flash", "vflash", "vflash2", "vflash2d", "vflash2dh"):
            raise ValueError(f"vision_attention {self.vision_attention!r}")
        object.__setattr__(self, "vision_flash_opts", ":".join(vision_flash_options(self.vision_flash_opts)))
        if self.vision_flash_opts and self.vision_attention != "vflash2":
            raise ValueError(f"vision_flash_opts {self.vision_flash_opts!r} are options of vision_attention 'vflash2', "
                             f"not of {self.vision_attention!r}")
        if self.gdn_impl not in ("chunked", "pallas", "pallas_bf16", "pallas_hi3"):
            raise ValueError(f"gdn_impl {self.gdn_impl!r}")
        if self.gdn_skip_dead not in ("", "chunk", "block"):
            raise ValueError(f"gdn_skip_dead {self.gdn_skip_dead!r} (\"\" = off, \"chunk\" or \"block\")")
        if self.gdn_skip_dead and self.gdn_impl == "chunked":
            raise ValueError(f"gdn_skip_dead {self.gdn_skip_dead!r} needs a pallas gdn_impl, got {self.gdn_impl!r}")
        if self.remat_policy not in REMAT_POLICIES:
            raise ValueError(f"remat_policy {self.remat_policy!r} not in {REMAT_POLICIES}")
        if self.gradcache_stash < -1:
            raise ValueError(f"gradcache_stash {self.gradcache_stash} (0 = off, -1 = all, k = first k micro-batches)")
        if self.gdn_chunk_size < 1 or self.vision_group < 1 or self.lora_rank < 0:
            raise ValueError("gdn_chunk_size / vision_group must be >= 1, lora_rank >= 0")
        if self.vision_lora_rank < 0 or self.vision_lora_alpha < 0 or self.vision_lora_group < 1:
            raise ValueError("vision_lora_rank / vision_lora_alpha must be >= 0, vision_lora_group >= 1")
        if self.vision_lora_blocks < 0:
            raise ValueError("vision_lora_blocks must be >= 0")
        if self.vision_lora_freeze and not self.vision_lora_rank:
            raise ValueError("vision_lora_freeze needs adapters in the tower (vision_lora_rank > 0)")
        if self.vision_full and self.vision_lora_rank:
            raise ValueError("vision_full and vision_lora_rank > 0: the tower is trained with full-rank deltas OR adapters")
        if self.pool_latents < 0 or self.pool_dim <= 0:
            raise ValueError(f"pool_latents {self.pool_latents} (0 = off) and pool_dim {self.pool_dim} (> 0)")
        if self.lora_freeze and not self.lora_rank:
            raise ValueError("lora_freeze needs adapters in the LLM (lora_rank > 0)")
        object.__setattr__(self, "lora_targets", tuple(self.lora_targets))

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["lora_targets"] = list(self.lora_targets)
        d.pop("gdn_skip_dead")                        # 2026-10-13: bitwise the same, never part of the fingerprint
        if not self.pool_latents:                     # 2026-10-22: runs without the pooling head keep the record they had
            d.pop("pool_latents")
            d.pop("pool_dim")
        for k_, default in (("gdn_impl", "chunked"), ("vision_attention", "dense"),   # added 2026-09-23/24: defaults
                            ("gradcache_stash", 0), ("remat_barrier", False),         # stay out, fingerprints match
                            ("vision_flash_opts", "")):
            if d.get(k_) == default:
                d.pop(k_)
        if not self.vision_lora_rank and not self.vision_full:   # 2026-09-29: a frozen tower keeps the record it always had
            for k_ in ("vision_lora_rank", "vision_lora_alpha", "vision_lora_group", "vision_lora_blocks",
                       "vision_lora_keep_mid", "vision_lora_freeze"):
                d.pop(k_)
        elif self.vision_full:                        # 2026-10-21: full-rank deltas: rank / alpha / freeze do not apply
            for k_ in ("vision_lora_rank", "vision_lora_alpha", "vision_lora_freeze"):
                d.pop(k_)
        elif not self.vision_lora_freeze:             # 2026-10-08: trained adapters keep the record they had
            d.pop("vision_lora_freeze")
        if not self.vision_full:                      # runs without the deltas keep the record they had
            d.pop("vision_full")
        if not self.llm_full:                         # 2026-10-29: runs without the LLM's deltas keep the record they had
            d.pop("llm_full")
        if not self.lora_freeze:
            d.pop("lora_freeze")
        return d

    def vision_mid_block(self, depth: int):
        """The block whose input the step's forward keeps for the tower's gradient: the first adapted block when
        the adapters sit in the last blocks only and ``vision_lora_keep_mid``; else None (nothing is kept)."""
        if not (self.vision_lora_rank or self.vision_full) or not self.vision_lora_keep_mid or not self.vision_lora_blocks:
            return None
        first = int(depth) - int(self.vision_lora_blocks)
        return first if first > 0 else None

    @property
    def vision_lora_scale(self) -> float:
        """alpha / rank of the vision adapters (1 when alpha is left at 0), 1 with the full-rank deltas (vision_full),
        0 when the tower is frozen: every path that asks "is the tower trained" asks for a non-zero scale."""
        if self.vision_full:
            return 1.0
        if not self.vision_lora_rank:
            return 0.0
        return float(self.vision_lora_alpha or self.vision_lora_rank) / float(self.vision_lora_rank)


def training_qwen35_config(base: Qwen35Config, mc: TrainModelConfig) -> Qwen35Config:
    """The HF-derived config with the training options applied to ``text_config``."""
    return base.replace(text=dict(
        attention_impl=mc.attention_impl, gdn_impl=mc.gdn_impl, gdn_chunk_size=mc.gdn_chunk_size,
        gdn_skip_dead=mc.gdn_skip_dead, remat=mc.remat, remat_policy=mc.remat_policy,
        remat_prevent_cse=(not mc.scan_layers) or mc.remat_barrier,
        lora_rank=mc.lora_rank, lora_alpha=mc.lora_alpha, lora_targets=mc.lora_targets,
        lora_init_scale=mc.lora_init_scale, llm_full=bool(mc.llm_full)))


# ======================================================================================================================
# superblock param layout
# ======================================================================================================================
def superblock_period(text_config) -> Tuple[str, ...]:
    """The repeating layer-type pattern (Qwen3.5: [lin, lin, lin, full]); raises if layer_types is not periodic."""
    lt = tuple(text_config.layer_types)
    for p in range(1, len(lt) + 1):
        if len(lt) % p == 0 and lt == lt[:p] * (len(lt) // p):
            return lt[:p]
    return lt


def stack_superblocks(params: Mapping, text_config) -> dict:
    """``layers_{i}`` subtrees -> ``blocks/layer_{k}`` with a leading axis of length n_super (numpy or jax leaves).
    Other top-level keys are kept. The exact inverse is :func:`unstack_superblocks`."""
    period = superblock_period(text_config)
    n = len(text_config.layer_types)
    p = len(period)
    n_super = n // p
    out = {k: v for k, v in params.items() if not str(k).startswith("layers_")}
    blocks = {}
    for k in range(p):
        subtrees = [params[f"layers_{j * p + k}"] for j in range(n_super)]
        stack = np.stack if all(isinstance(x, np.ndarray) for x in jax.tree_util.tree_leaves(subtrees)) else jnp.stack
        blocks[f"layer_{k}"] = jax.tree_util.tree_map(lambda *xs: stack(xs), *subtrees)
    out["blocks"] = blocks
    return out


def unstack_superblocks(params: Mapping, text_config) -> dict:
    period = superblock_period(text_config)
    n = len(text_config.layer_types)
    p = len(period)
    n_super = n // p
    out = {k: v for k, v in params.items() if k != "blocks"}
    for k in range(p):
        sub = params["blocks"][f"layer_{k}"]
        for j in range(n_super):
            out[f"layers_{j * p + k}"] = jax.tree_util.tree_map(lambda x: x[j], sub)
    return out


# ======================================================================================================================
# LLM (one shard)
# ======================================================================================================================
class _SuperBlock(nn.Module):
    config: Any                   # Qwen35TextConfig with training options
    period: Tuple[str, ...]
    dtype: Any = jnp.bfloat16

    @nn.compact
    def __call__(self, h, cos, sin, attn_aux, gdn_seg):
        t = self.config
        layer_cls = FlaxQwen35DecoderLayer
        if t.remat:
            # prevent_cse: False in a scan (the default), True with TrainModelConfig.remat_barrier
            layer_cls = nn.remat(FlaxQwen35DecoderLayer, prevent_cse=bool(t.remat_prevent_cse),
                                 policy=_remat_policy(t.remat_policy))
        for k, lt in enumerate(self.period):
            h = layer_cls(t, lt, self.dtype, jnp.float32, name=f"layer_{k}")(h, cos, sin, attn_aux, gdn_seg, None, None)
        return h, None


class OpenEmbedQwen35LLM(nn.Module):
    """Packed-bin LLM forward of ONE shard -> float32 L2 ``<embedding>`` vectors per document slot.

    Param tree: ``embed_tokens``, ``norm`` and ``blocks/layer_{k}`` (scan) or ``layers_{i}`` (no scan); LoRA leaves
    (``lora_A``/``lora_B``) live inside the projection subtrees exactly like ``FlaxQwen35ModelModule``'s."""
    config: Qwen35Config          # training_qwen35_config(...)
    scan_layers: bool = True
    dtype: Any = jnp.bfloat16

    def setup(self):
        t = self.config.text_config
        self.embed_tokens = nn.Embed(t.vocab_size, t.hidden_size, dtype=self.dtype, name="embed_tokens")
        if self.scan_layers:
            period = superblock_period(t)
            n_super = len(t.layer_types) // len(period)
            scanned = nn.scan(_SuperBlock, variable_axes={"params": 0}, split_rngs={"params": False},
                              in_axes=(nn.broadcast, nn.broadcast, nn.broadcast, nn.broadcast), length=n_super)
            self.blocks = scanned(t, period, self.dtype, name="blocks")
        else:
            layer_cls = FlaxQwen35DecoderLayer
            if t.remat:
                layer_cls = nn.remat(FlaxQwen35DecoderLayer, prevent_cse=True, policy=_remat_policy(t.remat_policy))
            self.layers = [layer_cls(t, t.layer_types[i], self.dtype, jnp.float32, name=f"layers_{i}")
                           for i in range(t.num_hidden_layers)]
        self.norm = FlaxQwen35RMSNorm(t.hidden_size, t.rms_norm_eps, name="norm")

    def __call__(self, input_ids, segment_ids, position_ids, doc_pos, vision_features=None, vision_token_index=None,
                 pool=None):
        """input_ids/segment_ids/vision_token_index [B, L] int32; position_ids [3, B, L]; doc_pos [D] (-1 empty);
        vision_features [F, 2048] (index space of ``vision_token_index``) or None; ``pool``: the pooling head's
        parameters (2026-10-22, :func:`attention_pool`) or None.
        Returns (embeddings float32 [D, H], valid [D] bool, token_ok [D] bool, n_tokens int32)."""
        t = self.config.text_config
        h = self.embed_inputs(input_ids, vision_features, vision_token_index)
        aux, cos, sin = layer_side_inputs(t, segment_ids, position_ids, self.dtype)
        if self.scan_layers:
            h, _ = self.blocks(h, cos, sin, aux, segment_ids)
        else:
            for layer in self.layers:
                h = layer(h, cos, sin, aux, segment_ids, None, None)
        return self.readout(h, input_ids, segment_ids, doc_pos, pool)

    def embed_inputs(self, input_ids, vision_features=None, vision_token_index=None):
        """The first layer's input [B, L, H]: token embeddings with this shard's vision features in place of the image
        tokens. Frozen (no LoRA leaf), so the GradCache stash never differentiates it."""
        h = self.embed_tokens(input_ids)
        if vision_features is not None:
            F = vision_features.shape[0]
            vti = jnp.asarray(vision_token_index)
            gathered = vision_features[jnp.clip(vti, 0, F - 1)].astype(h.dtype)
            h = jnp.where((vti >= 0)[..., None], gathered, h)
        return h

    def readout(self, h, input_ids, segment_ids, doc_pos, pool=None):
        """Final norm + ``<embedding>`` gather + float32 L2 of the last layer's output ``h`` [B, L, H]. ``pool``
        (2026-10-22): the latent attention pooling head's parameters; each document's pooled vector
        (:func:`attention_pool`) is added to its ``<embedding>`` token's state before the L2. None = the readout every
        run so far had."""
        c = self.config
        B, L = input_ids.shape
        h = self.norm(h)
        flat = h.reshape(B * L, -1)
        dpos = jnp.asarray(doc_pos)
        valid = dpos >= 0
        safe = jnp.clip(dpos, 0, B * L - 1)
        emb = jnp.where(valid[:, None], flat[safe], 0)
        if pool is not None:
            emb = emb.astype(jnp.promote_types(emb.dtype, jnp.float32)) + attention_pool(h, segment_ids, dpos, pool)
        tok_ok = (input_ids.reshape(-1)[safe] == c.embedding_token_id) | ~valid
        n_tokens = jnp.sum(segment_ids > 0, dtype=jnp.int32)
        return l2_normalize_f32(emb), valid, tok_ok, n_tokens


POOL_DOC_BLOCK = 256        # documents per one-hot block of attention_pool's weighted sums (memory cap)


def attention_pool(h, segment_ids, doc_pos, pool, *, precision=lax.Precision.HIGHEST):
    """Latent attention pooling of each document's tokens (2026-10-22, ``TrainModelConfig.pool_latents``).

    ``h`` [B, L, H]: the last layer's output after the final norm (compute dtype); ``segment_ids`` [B, L] (0 = padding,
    else the document's segment within its bin); ``doc_pos`` [D] (flat ``bin * L + pos`` of each document's
    ``<embedding>`` token, -1 = empty slot); ``pool`` = {"latents": [K, Dq], "k_proj": [H, Dq], "v_proj": [H, H]}
    float32. Returns [D, H] float32: for document d, the mean over its K latents of
    ``softmax_t(latent_k . (h_t k_proj) / sqrt(Dq)) (h_t v_proj)`` over the tokens t of d's segment in d's bin
    (padding and the other documents of the bin masked out); 0 for an empty slot. Float32 at HIGHEST precision, the
    math of the export's PyTorch readout (openembed.eval.pool_head), so a packed bin gives each document what it gets alone
    (tests/test_pool_head.py); in a float64 parity run the head runs in float64 too. With ``v_proj`` = 0 the
    result is exactly 0 and the readout is the <embedding> token's, bitwise."""
    B, L, H = h.shape
    T = B * L
    f32 = jnp.promote_types(h.dtype, jnp.float32)        # float32 in production (bf16 h); float64 in parity runs
    flat = h.reshape(T, H).astype(f32)
    seg = jnp.asarray(segment_ids).reshape(T).astype(jnp.int32)
    dpos = jnp.asarray(doc_pos).astype(jnp.int32)
    D = dpos.shape[0]
    valid = dpos >= 0
    safe = jnp.clip(dpos, 0, T - 1)
    # token -> owning document: the one whose <embedding> token shares the token's (bin, segment). A padding token
    # (segment 0) or a segment without a document maps to -1; an empty slot writes nowhere (index T).
    key_tok = (jnp.arange(T, dtype=jnp.int32) // L) * L + seg
    key_doc = (safe // L) * L + seg[safe]
    table = jnp.full((T + 1,), -1, jnp.int32).at[jnp.where(valid, key_doc, T)].set(
        jnp.where(valid, jnp.arange(D, dtype=jnp.int32), -1))
    tok_doc = jnp.where(seg > 0, table[key_tok], -1)
    own = tok_doc >= 0
    sid = jnp.where(own, tok_doc, D)                                 # segment D: the tokens of no document
    K, Dq = pool["latents"].shape
    k = jnp.dot(flat, pool["k_proj"].astype(f32), precision=precision)                           # [T, Dq]
    scores = jnp.dot(k, pool["latents"].astype(f32).T, precision=precision) / jnp.sqrt(jnp.asarray(Dq, f32))
    scores = jnp.where(own[:, None], scores, -jnp.inf)
    mx = jax.ops.segment_max(scores, sid, num_segments=D + 1)                                      # [D+1, K]
    mx = jnp.where(jnp.isfinite(mx), mx, 0.0)
    e = jnp.where(own[:, None], jnp.exp(scores - mx[sid]), 0.0)                                     # [T, K]
    z = jax.ops.segment_sum(e, sid, num_segments=D + 1)                                             # [D+1, K]
    w = e / jnp.maximum(z[sid], jnp.finfo(f32).tiny)                                                # [T, K]
    v = jnp.dot(flat, pool["v_proj"].astype(f32), precision=precision)                             # [T, H]
    # the weighted sums as one-hot matmuls, POOL_DOC_BLOCK documents at a time (a t2t micro-batch has ~1,300 documents
    # over ~180k tokens per chip: the whole [D, T] one-hot would be 0.9 GiB float32, a block is 0.2 GiB) and the
    # block recomputed in the backward (jax.checkpoint: its residual is the comparison's input, not the one-hot)
    n_blocks = -(-(D + 1) // POOL_DOC_BLOCK)

    def block(b):
        ids = b * POOL_DOC_BLOCK + jnp.arange(POOL_DOC_BLOCK, dtype=jnp.int32)
        onehot = (sid[None, :] == ids[:, None]).astype(f32)                                        # [Db, T]
        acc = jnp.zeros((POOL_DOC_BLOCK, H), f32)
        for kk in range(int(K)):
            acc = acc + jnp.dot(onehot * w[:, kk][None, :], v, precision=precision)
        return acc

    out = lax.map(jax.checkpoint(block), jnp.arange(n_blocks, dtype=jnp.int32)).reshape(-1, H)[:D]
    out = out / jnp.asarray(K, f32)
    return jnp.where(valid[:, None], out, 0.0)


def layer_side_inputs(text_config, segment_ids, position_ids, dtype):
    """(attention aux, rope cos, rope sin) every decoder layer of one shard receives -- from segment ids [B, L] and
    3-D position ids [3, B, L]; no parameters."""
    B, L = segment_ids.shape
    aux = build_attention_aux(text_config.attention_impl, B, L, segment_ids=segment_ids)
    cos, sin = mrope_cos_sin(position_ids, text_config, dtype)
    return aux, cos, sin


def superblock_layers(text_config, dtype) -> list:
    """Unbound decoder layers of one superblock (the ``[lin, lin, lin, full]`` period), WITHOUT remat: applied one at
    a time with a ``blocks/layer_{k}`` param slice by the GradCache stash functions below."""
    return [FlaxQwen35DecoderLayer(text_config, lt, dtype, jnp.float32) for lt in superblock_period(text_config)]


def llm_forward_collect(llm: "OpenEmbedQwen35LLM", params, input_ids, segment_ids, position_ids, doc_pos,
                        vision_features, vision_token_index, stash_ins, stash_h, m, pool=None):
    """``llm(...)`` for ONE shard that also records what pass 2 of GradCache needs to skip its own forward: every
    decoder layer's INPUT goes to ``stash_ins[m]`` (``stash_ins`` = this shard's ``[k, n_super, period, B, L, H]``
    block of the step's stash) and the last layer's output (the readout's input) to ``stash_h[m]`` (``[k, B, L, H]``),
    in the compute dtype. Written IN PLACE (dynamic update slices on loop carries): collecting a micro-batch's layer
    inputs into a stacked array first and copying that into the stash kept one extra micro-batch of stash alive
    (hbm_probe buffer dump 2026-09-24, t2i_doc: a 5.25 GiB staging buffer). Same layers in the same order as the
    module's scan; not for differentiation. Returns (emb, valid, tok_ok, n_tokens, stash_ins, stash_h)."""
    if not llm.scan_layers:
        raise NotImplementedError("the GradCache stash needs scan_layers=True (stacked superblock params)")
    t = llm.config.text_config
    h = llm.apply({"params": params}, input_ids, vision_features, vision_token_index,
                  method=OpenEmbedQwen35LLM.embed_inputs)
    aux, cos, sin = layer_side_inputs(t, segment_ids, position_ids, llm.dtype)
    layers = superblock_layers(t, llm.dtype)
    n_super = len(t.layer_types) // len(layers)

    def superblock(carry, xs):
        h, buf = carry
        p_blk, j = xs
        for k, layer in enumerate(layers):
            buf = lax.dynamic_update_slice(buf, h.astype(buf.dtype)[None, None, None], (m, j, k, 0, 0, 0))
            h = layer.apply({"params": p_blk[f"layer_{k}"]}, h, cos, sin, aux, segment_ids, None, None)
        return (h, buf), None

    (h, stash_ins), _ = lax.scan(superblock, (h, stash_ins), (params["blocks"], jnp.arange(n_super)))
    stash_h = lax.dynamic_update_slice(stash_h, h.astype(stash_h.dtype)[None], (m, 0, 0, 0))
    emb, valid, tok_ok, n_tokens = llm.apply({"params": params}, h, input_ids, segment_ids, doc_pos, pool,
                                             method=OpenEmbedQwen35LLM.readout)
    return emb, valid, tok_ok, n_tokens, stash_ins, stash_h


def llm_lora_grad_from_stash(llm: "OpenEmbedQwen35LLM", frozen_llm, lora, stash_ins, stash_h, m, ct, input_ids,
                             segment_ids, position_ids, doc_pos, with_input_ct: bool = False):
    """Gradient of ``<ct, emb(lora)>`` w.r.t. the LoRA tree for ONE shard and micro-batch ``m`` of a
    :func:`llm_forward_collect` stash: the readout's vjp at ``stash_h[m]``, then the superblocks in reverse, each
    layer's vjp at its stored input -- i.e. the recompute + backward of a remat'd layer, with no forward of the whole
    stack in front of it. Each layer input is read straight from the stash (no per-micro-batch slice copy). The
    optimization barrier makes each layer's recompute wait for the cotangent of the layer above, so only one layer's
    activations are alive at a time (the same peak as the recompute of a remat'd layer).

    ``with_input_ct``: also return the cotangent of layer 0's INPUT [B, L, H] (the backward computes it anyway): what
    the vision features of this micro-batch receive (:func:`vision_feature_cotangent`). Returns (grads, input ct)."""
    t = llm.config.text_config
    pool = lora.get(POOL_KEY)                # 2026-10-22: the pooling head is read out with h; its gradient comes with g
    lora = {k: v for k, v in lora.items() if k != POOL_KEY}
    if set(lora) != {"blocks"}:
        raise NotImplementedError(f"LoRA outside the decoder blocks: {sorted(lora)}")
    aux, cos, sin = layer_side_inputs(t, segment_ids, position_ids, llm.dtype)
    layers = superblock_layers(t, llm.dtype)
    n_super = len(t.layer_types) // len(layers)
    B, L = input_ids.shape
    H = stash_ins.shape[-1]
    h_last = lax.dynamic_index_in_dim(stash_h, m, 0, keepdims=False)

    def readout(h, pool_):
        return llm.apply({"params": frozen_llm}, h, input_ids, segment_ids, doc_pos, pool_,
                         method=OpenEmbedQwen35LLM.readout)[0]

    emb, readout_vjp = jax.vjp(readout, h_last, pool)
    g_h, g_pool = readout_vjp(ct.astype(emb.dtype))

    def superblock_bwd(g_h, xs):
        fz_blk, lo_blk, j = xs
        g_blk = {}
        for k in reversed(range(len(layers))):
            h_in = lax.dynamic_slice(stash_ins, (m, j, k, 0, 0, 0), (1, 1, 1, B, L, H))[0, 0, 0]
            h_in, g_h = lax.optimization_barrier((h_in, g_h))

            def layer_fn(lo_k, h, k=k):
                return layers[k].apply({"params": merge_lora_trees(fz_blk[f"layer_{k}"], lo_k)}, h, cos, sin, aux,
                                       segment_ids, None, None)
            _, vjp = jax.vjp(layer_fn, lo_blk[f"layer_{k}"], h_in)
            g_blk[f"layer_{k}"], g_h = vjp(g_h)
        return g_h, g_blk

    g_h0, g_blocks = lax.scan(superblock_bwd, g_h, (frozen_llm["blocks"], lora["blocks"], jnp.arange(n_super)),
                              reverse=True)
    grads = {"blocks": g_blocks}
    if pool is not None:
        grads[POOL_KEY] = g_pool
    if with_input_ct:
        return grads, g_h0
    return grads


def vision_feature_cotangent(g_h0, vision_token_index, n_features: int, dtype=None):
    """Cotangent of layer 0's input [B, L, H] -> cotangent of this shard's vision features [F, H]: the transpose of
    ``OpenEmbedQwen35LLM.embed_inputs``' gather (an image token reads feature row ``vision_token_index``; a feature row
    read by several tokens -- one image in several documents -- receives their sum). Summed in ``dtype`` (default:
    float32, or float64 when the cotangent is float64): a bf16 sum of many terms would lose the small ones."""
    dtype = dtype or jnp.promote_types(g_h0.dtype, jnp.float32)
    vti = jnp.asarray(vision_token_index).reshape(-1)
    g = g_h0.reshape(vti.shape[0], -1).astype(dtype)
    g = jnp.where((vti >= 0)[:, None], g, 0)
    out = jnp.zeros((int(n_features), g.shape[-1]), dtype)
    return out.at[jnp.clip(vti, 0, int(n_features) - 1)].add(g)


# ======================================================================================================================
# vision tower (functional, frozen)
# ======================================================================================================================
def _layer_norm(x, scale, bias, eps=1e-6):
    """flax ``nn.LayerNorm`` (use_fast_variance) with the math in promote_types(x, float32), output in x's dtype."""
    fdt = jnp.promote_types(x.dtype, jnp.float32)
    x32 = x.astype(fdt)
    mu = jnp.mean(x32, axis=-1, keepdims=True)
    mu2 = jnp.mean(x32 * x32, axis=-1, keepdims=True)
    var = jnp.maximum(0.0, mu2 - mu * mu)
    y = (x32 - mu) * (lax.rsqrt(var + eps) * scale.astype(fdt))
    y = y + bias.astype(fdt)
    return y.astype(x.dtype)


def _module_adapted(p) -> bool:
    """A vision Linear's param subtree carries trained leaves: adapters (``lora_A``) or a full-rank ``delta``."""
    return "lora_A" in p or "delta" in p


def _eff_kernel(p, dtype):
    """The Linear's kernel in the compute dtype. With a full-rank ``delta`` leaf (TrainModelConfig.vision_full) it is
    ``W + delta``, added at float32 (or the wider of the two dtypes) and rounded ONCE to the compute dtype: the delta is a
    float32 master weight, as in any mixed-precision training, and the forward sees a change once it exceeds the
    kernel's bf16 step (the gradient reaches the delta through the cast whatever its size)."""
    w = p["kernel"]
    if "delta" in p:
        fdt = jnp.promote_types(jnp.promote_types(w.dtype, p["delta"].dtype), jnp.float32)
        return (w.astype(fdt) + p["delta"].astype(fdt)).astype(dtype)
    return w.astype(dtype)


def _dense(x, p, dtype, lora_scale: float = 0.0):
    """``x @ W + b``; with adapter leaves in ``p`` and ``lora_scale`` != 0 also ``+ (x @ A) @ B * scale``, as a path
    of its own in the compute dtype (LoRADense does the same in the LLM): a merged kernel ``W + A B`` rounded to bf16
    would swallow every delta below W's bf16 step, which is where an adapter starts. A full-rank ``delta`` leaf
    (vision_full) is added to W instead (:func:`_eff_kernel`)."""
    y = x @ _eff_kernel(p, dtype) + p["bias"].astype(dtype)
    if lora_scale and "lora_A" in p:
        y = y + ((x @ p["lora_A"].astype(dtype)) @ p["lora_B"].astype(dtype)) * jnp.asarray(lora_scale, dtype)
    return y


def _rotate_half(x):
    half = x.shape[-1] // 2
    return jnp.concatenate([-x[..., half:], x[..., :half]], axis=-1)


def _vision_rotary(rc, head_dim: int, dtype):
    """rc [..., N, 2] int (row, col) of every patch -> (cos, sin) [..., N, head_dim] (== build_vision_inputs)."""
    fdt = jnp.promote_types(dtype, jnp.float32)
    inv = jnp.asarray(_f32_inv_freq(10000.0, head_dim // 2)).astype(fdt)      # [head_dim / 4]
    rot = rc.astype(fdt)[..., None] * inv                                      # [..., N, 2, head_dim / 4]
    rot = rot.reshape(rot.shape[:-2] + (-1,))
    emb = jnp.concatenate([rot, rot], axis=-1)
    return jnp.cos(emb), jnp.sin(emb)


def _vision_splash(q, k, v, key_mask, block: int = 1024):
    """Non-causal attention of one-image bins with the Pallas splash kernel (MHA), pads as their own segment.
    q/k/v [B, N, H, hd] (q NOT yet scaled) -> [B, N, H, hd]. Logits and softmax in float32 inside the kernel."""
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_kernel as SK
    from jax.experimental.pallas.ops.tpu.splash_attention import splash_attention_mask as SM
    import os
    interpret = os.environ.get("OPENEMBED_PALLAS_INTERPRET", "0") == "1"     # CPU tests
    B, N, H, hd = q.shape
    b = min(block, N)
    key = (N, H, b, interpret)
    kern = _VIS_SPLASH.get(key)
    if kern is None:
        mask = SM.MultiHeadMask([SM.FullMask((N, N)) for _ in range(H)])
        with jax.ensure_compile_time_eval():           # block-mask metadata must not be tracers (cached)
            kern = SK.make_splash_mha(mask, block_sizes=SK.BlockSizes(block_q=b, block_kv=b, block_kv_compute=b),
                                      head_shards=1, q_seq_shards=1, interpret=interpret)
        _VIS_SPLASH[key] = kern
    seg = key_mask.astype(jnp.int32)
    qs = q * jnp.asarray(hd ** -0.5, q.dtype)
    hp = -(-hd // 128) * 128                           # splash needs head_dim % 128 == 0: zero-pad (exact), slice back
    qh, kh, vh = (jnp.transpose(t, (0, 2, 1, 3)) for t in (qs, k, v))
    if hp != hd:
        qh, kh, vh = (jnp.pad(t, ((0, 0), (0, 0), (0, 0), (0, hp - hd))) for t in (qh, kh, vh))
    with jax.default_matmul_precision("bfloat16"):     # forward only (the tower is frozen): no custom_vjp needed
        o = jax.vmap(lambda a_, b_, c_, s_: kern(a_, b_, c_, segment_ids=SK.SegmentIds(q=s_, kv=s_)))(qh, kh, vh, seg)
    return jnp.transpose(o[..., :hd], (0, 2, 1, 3))


_VIS_SPLASH: Dict[Tuple, Any] = {}


def _vision_flash(q, k, v, key_mask, block_q: int = 1024, block_k: int = 1024):
    """Non-causal attention of one-image bins with jax.experimental.pallas.ops.tpu.flash_attention, which takes
    head_dim 64 natively (splash needs %128, i.e. zero-padding that doubles the work). Pads are their own segment.
    q/k/v [B, N, H, hd] (q NOT yet scaled) -> [B, N, H, hd]. Logits and softmax in float32 inside the kernel
    (production dense: bf16 logits AND bf16 softmax) -- changes the tower's numerics slightly."""
    from jax.experimental.pallas.ops.tpu import flash_attention as FA
    B, N, H, hd = q.shape
    bq, bk = min(block_q, N), min(block_k, N)
    sizes = FA.BlockSizes(block_q=bq, block_k_major=bk, block_k=bk, block_b=1)
    seg = key_mask.astype(jnp.int32)
    qh, kh, vh = (jnp.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))
    with jax.default_matmul_precision("bfloat16"):     # forward only (the tower is frozen)
        o = FA.flash_attention(qh, kh, vh, segment_ids=FA.SegmentIds(q=seg, kv=seg), causal=False,
                               sm_scale=float(hd) ** -0.5, block_sizes=sizes)
    return jnp.transpose(o, (0, 2, 1, 3))


def _packed_attention_dense(q, k, v, n_valid, highest: bool = False):
    """The packed attention as a DENSE float32 formula that JAX differentiates: what the gradient path of a tower with
    adapters ran before 2026-10-06 (kept as ``vision_attention="vflash2d"``, the A/B arm of the kernel's own Pallas
    backward, models.vision_flash2.packed_flash_attention_vjp). Same math as
    the kernel -- float32 logits and softmax per 64-lane head, keys past ``n_valid`` masked, query rows past it zero --
    up to the order of the sums. q, k, v [B, HP, N, 128] -> [B, HP, N, 128] in q's dtype. One group holds
    heads x N x N logits per image: 16 x 4096 x 4096 float32 = 1.07 GiB.

    The two matmuls (and, through the transpose rules, the four of their backward) are traced under
    ``jax.default_matmul_precision("bfloat16")``, as the kernel is: one pass of the matrix unit on float32 operands
    instead of the six of the run's default ("float32" = HIGHEST). The first run on a v5p
    (HIGHEST) spent 3.4 / 37 / 49 s per step in the tower's gradient on steps that
    take 2.1 / 13.1 / 21.7 s with a frozen tower."""
    from models.vision_flash2 import MASK_VALUE, pack_heads, unpack_heads
    fdt = jnp.promote_types(q.dtype, jnp.float32)
    qu, ku, vu = (unpack_heads(t.astype(fdt)) for t in (q, k, v))                       # [B, N, H, 64]
    N, D = qu.shape[1], qu.shape[-1]
    kmask = jnp.arange(N)[None, :] < n_valid[:, None]
    with jax.default_matmul_precision("float32" if highest else "bfloat16"):
        logits = jnp.einsum("bqhd,bkhd->bhqk", qu, ku) * jnp.asarray(D ** -0.5, fdt)
        logits = jnp.where(kmask[:, None, None, :], logits, jnp.asarray(MASK_VALUE, fdt))
        o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), vu)
    o = jnp.where(kmask[:, :, None, None], o, 0)
    return pack_heads(o).astype(q.dtype)


def _vision_block_packed(x, p, cos, sin, key_mask, n_heads: int, lora_scale: float = 0.0,
                         differentiable: bool = False, dense_bwd: bool = False, dense_highest: bool = False,
                         flash_opts: str = ""):
    """The attention sub-block for ``vision_attention="vflash2"`` (models/vision_flash2.py): heads 2p, 2p+1 packed
    into one 128-lane row, [B, HP, N, 128] from the projection to the output projection. The qkv einsum emits that
    layout directly and the out-proj einsum consumes it (both contractions absorb the head axes), so no transpose
    sits between them (trace8: the [B, N, H, 64] <-> [B, H, N, 64] transposes and the un-fused rotary ops around
    vision_flash.py cost more than the kernel saved). Same math as the dense path up to the kernel's float32
    softmax; rotary is applied per 64-lane head.

    ``lora_scale`` != 0 with adapter leaves in ``p`` (vision LoRA): every adapted Linear adds ``(x @ A) @ B * scale``
    through einsums of the same layouts. ``differentiable``: the gradient path -- the attention is the kernel with
    its Pallas backward (:func:`models.vision_flash2.packed_flash_attention_vjp`; the forward also writes the rows'
    log-sum-exp), or with ``dense_bwd`` the dense formula (:func:`_packed_attention_dense`, "vflash2d"); the forward
    that feeds the LLM keeps the plain kernel. ``flash_opts`` (TrainModelConfig.vision_flash_opts, not with
    ``dense_bwd``): the kernels of models/vision_flash2_lean.py with those options; "" = vision_flash2's."""
    dtype = x.dtype
    B, N, D = x.shape
    hd = D // n_heads
    HP = n_heads // 2
    from models.vision_flash2 import packed_flash_attention, packed_flash_attention_vjp
    adapted = bool(lora_scale) and "lora_A" in p["attn"]["qkv"]
    sc = jnp.asarray(lora_scale, dtype)
    h = _layer_norm(x, p["norm1"]["scale"], p["norm1"]["bias"])
    w = _eff_kernel(p["attn"]["qkv"], dtype).reshape(D, 3, HP, 2 * hd)         # column t*D + (2p)*hd + j
    bias = p["attn"]["qkv"]["bias"].astype(dtype).reshape(3, HP, 1, 2 * hd)
    qkv = jnp.einsum("bnd,dtpk->btpnk", h, w) + bias                           # [B, 3, HP, N, 128]
    if adapted:
        lb = p["attn"]["qkv"]["lora_B"].astype(dtype)
        qkv = qkv + jnp.einsum("bnr,rtpk->btpnk", h @ p["attn"]["qkv"]["lora_A"].astype(dtype),
                               lb.reshape(lb.shape[0], 3, HP, 2 * hd)) * sc
    q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
    c = jnp.concatenate([cos, cos], axis=-1)[:, None].astype(dtype)             # [B, 1, N, 128]
    s = jnp.concatenate([sin, sin], axis=-1)[:, None].astype(dtype)

    def rot(t):                                                                 # _rotate_half within each head
        t2 = t.reshape(t.shape[:-1] + (2, hd))
        return jnp.concatenate([-t2[..., hd // 2:], t2[..., :hd // 2]], axis=-1).reshape(t.shape)

    q = q * c + rot(q) * s
    k = k * c + rot(k) * s
    n_valid = jnp.sum(key_mask, axis=1, dtype=jnp.int32)
    opts = vision_flash_options(flash_opts)
    if differentiable and dense_bwd:
        o = _packed_attention_dense(q, k, v, n_valid, highest=dense_highest)
    elif opts:                                                                  # TrainModelConfig.vision_flash_opts
        from models import vision_flash2_lean
        o = vision_flash2_lean.attention(q, k, v, n_valid, opts, differentiable=differentiable)
    elif differentiable:
        with jax.default_matmul_precision("bfloat16"):                          # kernel forward + Pallas backward
            o = packed_flash_attention_vjp(q, k, v, n_valid)
    else:
        with jax.default_matmul_precision("bfloat16"):                          # forward only
            o = packed_flash_attention(q, k, v, n_valid)
    o = o.astype(dtype)
    wo = _eff_kernel(p["attn"]["proj"], dtype).reshape(HP, 2 * hd, D)          # row (2p)*hd + j
    y = jnp.einsum("bpnk,pkd->bnd", o, wo) + p["attn"]["proj"]["bias"].astype(dtype)
    if adapted:
        la = p["attn"]["proj"]["lora_A"].astype(dtype)
        y = y + (jnp.einsum("bpnk,pkr->bnr", o, la.reshape(HP, 2 * hd, la.shape[-1]))
                 @ p["attn"]["proj"]["lora_B"].astype(dtype)) * sc
    x = x + y
    h = _layer_norm(x, p["norm2"]["scale"], p["norm2"]["bias"])
    h = _dense(jax.nn.gelu(_dense(h, p["mlp"]["linear_fc1"], dtype, lora_scale), approximate=True),
               p["mlp"]["linear_fc2"], dtype, lora_scale)
    return x + h


def _vision_block(x, p, cos, sin, key_mask, n_heads: int, precision: str, attention: str = "dense",
                  lora_scale: float = 0.0, differentiable: bool = False, flash_opts: str = ""):
    """``differentiable``: this call is differentiated (the gradient path of a tower with adapters): "vflash2" runs
    its kernel's Pallas backward, "vflash2d" differentiates a dense formula, the older kernels are refused.
    ``flash_opts``: TrainModelConfig.vision_flash_opts (the packed kernels only)."""
    if attention in ("vflash2", "vflash2d", "vflash2dh") and precision in ("bf16", "f32"):   # f32: exactness tests
        return _vision_block_packed(x, p, cos, sin, key_mask, n_heads, lora_scale, differentiable,
                                    dense_bwd=attention != "vflash2", dense_highest=attention == "vflash2dh",
                                    flash_opts=flash_opts)
    if differentiable and attention in ("splash", "flash", "vflash") and precision == "bf16":
        raise NotImplementedError(f"vision LoRA with vision_attention={attention!r}: that kernel has no backward "
                                  "(use 'vflash2' or 'dense')")
    dtype = x.dtype
    B, N, D = x.shape
    hd = D // n_heads
    h = _layer_norm(x, p["norm1"]["scale"], p["norm1"]["bias"])
    qkv = _dense(h, p["attn"]["qkv"], dtype, lora_scale).reshape(B, N, 3, n_heads, hd)
    q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
    c = cos[:, :, None, :].astype(dtype)
    s = sin[:, :, None, :].astype(dtype)
    q = q * c + _rotate_half(q) * s
    k = k * c + _rotate_half(k) * s
    if attention == "splash" and precision == "bf16":
        o = _vision_splash(q, k, v, key_mask)
    elif attention == "flash" and precision == "bf16":
        o = _vision_flash(q, k, v, key_mask)
    elif attention == "vflash" and precision == "bf16":
        from models.vision_flash import vision_flash_attention
        qh, kh, vh = (jnp.transpose(t, (0, 2, 1, 3)) for t in (q, k, v))           # [B, H, N, hd]
        with jax.default_matmul_precision("bfloat16"):                          # forward only (frozen tower)
            o = vision_flash_attention(qh, kh, vh, jnp.sum(key_mask, axis=1, dtype=jnp.int32))
        o = jnp.transpose(o, (0, 2, 1, 3))
    elif precision in ("bf16", "f64"):
        # bf16: logits AND softmax in bf16 (training); f64: the same formula in float64 (exactness tests only)
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) * jnp.asarray(hd ** -0.5, dtype)
        fill = -3e4 if precision == "bf16" else float(jnp.finfo(dtype).min)
        logits = jnp.where(key_mask[:, None, None, :], logits, jnp.asarray(fill, dtype))
        probs = jax.nn.softmax(logits, axis=-1)
        o = jnp.einsum("bhqk,bkhd->bqhd", probs, v)
    else:
        mask = jnp.broadcast_to(key_mask[:, None, None, :], (B, 1, N, N))
        o = jax.nn.dot_product_attention(q, k, v, mask=mask, implementation="xla")
    x = x + _dense(o.astype(dtype).reshape(B, N, D), p["attn"]["proj"], dtype, lora_scale)
    h = _layer_norm(x, p["norm2"]["scale"], p["norm2"]["bias"])
    h = _dense(jax.nn.gelu(_dense(h, p["mlp"]["linear_fc1"], dtype, lora_scale), approximate=True),
               p["mlp"]["linear_fc2"], dtype, lora_scale)
    return x + h


def vision_tower_bins(vparams: Mapping, pixel_values, pos_idx, pos_w, rc, valid, *, vision_config,
                      precision: str = "bf16", attention: str = "dense", lora_scale: float = 0.0,
                      remat: bool = False, mid_block=None, x_mid=None, flash_opts: str = ""):
    """The tower on bins with ONE image each. pixel_values float32 [nb, N, 1536] (HF layout), pos_idx int32
    [nb, 4, N], pos_w float32 [nb, 4, N], rc int32 [nb, N, 2], valid bool [nb, N] (image prefix).
    Returns merged features [nb, N / 4, out_hidden] in the tower dtype (bf16 or float32).

    ``lora_scale`` != 0: the blocks' adapter leaves in ``vparams`` (openembed.lora.init_vision_lora_params, merged into the
    frozen tree) take part. ``remat`` = the gradient path: from the FIRST block that carries adapters on, every block
    is a ``jax.checkpoint`` (a backward keeps those blocks' inputs and one block's activations) and the attention is
    one that has a backward; the blocks before it have nothing to differentiate and run as in the forward, behind a
    ``stop_gradient``.

    ``mid_block`` = j without ``x_mid``: returns (features, the activations that enter block j [nb, N, D], tower
    dtype). With ``x_mid`` (what such a call returned): the tower starts at block j from them; ``pixel_values`` and
    the position inputs are not read (pass None). ``flash_opts``: TrainModelConfig.vision_flash_opts."""
    vc = vision_config
    dtype = {"bf16": jnp.bfloat16, "f32": jnp.float32, "f64": jnp.float64}[precision]
    P = vparams
    start = 0
    if x_mid is not None:
        if mid_block is None or not 0 <= int(mid_block) < vc.depth:
            raise ValueError(f"x_mid needs the block it enters (mid_block={mid_block!r})")
        x, start = x_mid.astype(dtype), int(mid_block)
    else:
        kernel = P["patch_embed"]["proj"]["kernel"]                                    # [T, P, P, C, O]
        k_flat = jnp.transpose(kernel, (3, 0, 1, 2, 4)).reshape(-1, kernel.shape[-1])   # cthw
        x = jnp.einsum("bnd,do->bno", pixel_values.astype(dtype), k_flat.astype(dtype))
        x = x + P["patch_embed"]["proj"]["bias"].astype(dtype)
        table = P["pos_embed"]["embedding"].astype(dtype)
        w = pos_w.astype(dtype)
        pe = (table[pos_idx[:, 0]] * w[:, 0, :, None] + table[pos_idx[:, 1]] * w[:, 1, :, None]
              + table[pos_idx[:, 2]] * w[:, 2, :, None] + table[pos_idx[:, 3]] * w[:, 3, :, None])
        x = x + pe.astype(dtype)
    head_dim = vc.hidden_size // vc.num_heads
    cos, sin = _vision_rotary(rc, head_dim, dtype)
    keep = mid_block is not None and x_mid is None
    mid = None
    fo = {"flash_opts": flash_opts} if flash_opts else {}     # none: the calls as before (tests spy on _vision_block)
    def block(x_, p_):
        return _vision_block(x_, p_, cos, sin, valid, vc.num_heads, precision, attention, lora_scale,
                             differentiable=remat, **fo)

    def plain(x_, p_):
        return _vision_block(x_, p_, cos, sin, valid, vc.num_heads, precision, attention, lora_scale, **fo)

    first = 0
    if remat:
        block = jax.checkpoint(block, prevent_cse=True)
        adapted = [j for j in range(vc.depth) if bool(lora_scale) and _module_adapted(P[str(j)]["attn"]["qkv"])]
        first = adapted[0] if adapted else vc.depth
    if keep and not 0 <= int(mid_block) < vc.depth:
        raise ValueError(f"mid_block {mid_block} outside the tower's blocks 0..{vc.depth - 1}")
    for j in range(start, vc.depth):
        if keep and j == int(mid_block):
            mid = x
        if j < first:
            x = plain(x, P[str(j)])
            if j == first - 1:
                x = lax.stop_gradient(x)
        else:
            x = block(x, P[str(j)])
    m = P["merger"]
    h = _layer_norm(x, m["norm"]["scale"], m["norm"]["bias"])
    nb, N, D = h.shape
    h = h.reshape(nb, N // (vc.spatial_merge_size ** 2), D * vc.spatial_merge_size ** 2)
    h = _dense(h, m["linear_fc1"], dtype)
    h = jax.nn.gelu(h, approximate=False) if not vc.merger_gelu_approximate else jax.nn.gelu(h, approximate=True)
    out = _dense(h, m["linear_fc2"], dtype)
    return (out, mid) if keep else out


VISION_SLOT_FIELDS = ("u8", "npatch", "pos_idx", "pos_w", "rc")


def _vision_group_inputs(bk: Mapping, group: int):
    """One bucket's slot arrays grouped for ``lax.map``: (arrays [n_groups, g, ...] in VISION_SLOT_FIELDS order, nb, Nb,
    g, n_groups); the slots are padded with empty ones to a multiple of ``g``."""
    u8 = bk["u8"]
    nb, Nb = int(u8.shape[0]), int(u8.shape[1])
    g = max(1, min(group, nb))
    n_groups = -(-nb // g)
    pad = n_groups * g - nb
    arrs = [jnp.asarray(bk[k]) for k in VISION_SLOT_FIELDS]
    if pad:
        arrs = [jnp.concatenate([a, jnp.zeros((pad,) + a.shape[1:], a.dtype)]) for a in arrs]
    return [a.reshape((n_groups, g) + a.shape[1:]) for a in arrs], nb, Nb, g, n_groups


def _vision_run_group(vparams, xs, Nb: int, *, vision_config, precision: str, patch_norm: str, attention: str,
                      lora_scale: float = 0.0, remat: bool = False, mid_block=None, x_mid=None,
                      flash_opts: str = ""):
    """Merged features [g, Nb / 4, H] of one group of slots (``xs`` = one element of :func:`_vision_group_inputs`).
    ``mid_block`` / ``x_mid``: as in :func:`vision_tower_bins` (``x_mid`` [g, Nb, D] of this group)."""
    from openembed.pixels import normalize_patches_jax

    dtype = {"bf16": jnp.bfloat16, "f32": jnp.float32, "f64": jnp.float64}[precision]
    u8_, n_, pidx_, pw_, rc_ = xs
    valid = jnp.arange(Nb, dtype=jnp.int32)[None, :] < n_[:, None]          # [g, Nb]
    if x_mid is not None:
        return vision_tower_bins(vparams, None, None, None, rc_, valid, vision_config=vision_config,
                                 precision=precision, attention=attention, lora_scale=lora_scale, remat=remat,
                                 mid_block=mid_block, x_mid=x_mid, flash_opts=flash_opts)
    pix = (normalize_patches_jax(u8_, dtype=dtype, method="arith") if patch_norm == "arith"
           and dtype == jnp.bfloat16 else
           normalize_patches_jax(u8_, method="lut").astype(dtype))          # [g, Nb, 1536]
    return vision_tower_bins(vparams, pix, jnp.transpose(pidx_, (0, 2, 1)), jnp.transpose(pw_, (0, 2, 1)),
                             rc_, valid, vision_config=vision_config, precision=precision,
                             attention=attention, lora_scale=lora_scale, remat=remat, mid_block=mid_block,
                             flash_opts=flash_opts)


def vision_lora_grad_for_shard(vparams: Mapping, vlora: Mapping, buckets: Sequence[Mapping], g_feats, *,
                               vision_config, precision: str = "bf16", patch_norm: str = "arith", group: int = 1,
                               skip_empty: bool = True, attention: str = "dense", lora_scale: float = 1.0,
                               mids: Optional[Sequence] = None, mid_block=None, flash_opts: str = ""):
    """Gradient of ``<g_feats, features(vlora)>`` w.r.t. the vision adapters for ONE shard. ``g_feats`` [F, H] is the
    cotangent of :func:`vision_features_for_shard`'s output (same row order: bucket, slot, token).

    The tower is recomputed group by group (``group`` slots at a time, a ``lax.scan`` that carries the running sum of
    the gradients), every block a checkpoint: what is alive is the inputs of the blocks of ONE group and one block's
    activations. Groups without an image are skipped, as in the forward. The features this differentiates are the
    ones of the pass-1 forward up to the rounding of a different grouping of the slots.

    Only the rows of REAL tokens count: the cotangent of an empty slot and of a slot's padding tokens is set to zero
    here (no document reads those rows, so the LLM hands in zeros anyway; but what the tower computes there is
    whatever attention does without a valid key, and it depends on the grouping).

    ``group`` is the number of images per group of the bucket with the LARGEST images; a bucket of smaller images
    takes proportionally more (the same number of patches per group), so that its groups are not tiny programs:
    with group 1 and buckets of 1024 / 2048 / 4096 patches the groups hold 4 / 2 / 1 images.

    ``mids`` (one array [nb, Nb, D] per bucket) with ``mid_block``: the activations that enter block ``mid_block``,
    kept by the step's forward (:func:`vision_features_for_shard` with ``mid_block``); the tower then starts there
    and the blocks before it are not run again. ``mid_block`` must not lie behind the first adapted block."""
    dtype = {"bf16": jnp.bfloat16, "f32": jnp.float32, "f64": jnp.float64}[precision]
    H = int(vision_config.out_hidden_size)
    acc = jax.tree_util.tree_map(lambda a: jnp.zeros(a.shape, a.dtype), vlora)
    offset = 0
    longest = max(int(bk["u8"].shape[1]) for bk in buckets)
    if mids is not None:
        if mid_block is None or len(mids) != len(buckets):
            raise ValueError("mids: one array per bucket and the block they enter")
        if int(mid_block) > min(int(j) for j in vlora):
            raise ValueError(f"the kept activations enter block {mid_block}, behind the first adapted block "
                             f"{min(int(j) for j in vlora)}")
    for b, bk in enumerate(buckets):
        arrs, nb, Nb, g, n_groups = _vision_group_inputs(bk, max(1, int(group)) * max(1, longest // int(bk["u8"].shape[1])))
        T = Nb // PATCHES_PER_TOKEN
        ct = g_feats[offset:offset + nb * T].reshape(nb, T, H)
        offset += nb * T
        if n_groups * g != nb:
            ct = jnp.concatenate([ct, jnp.zeros((n_groups * g - nb, T, H), ct.dtype)])
        ct = ct.reshape(n_groups, g, T, H)
        extra = (ct,)
        if mids is not None:
            xm = mids[b]
            if n_groups * g != nb:
                xm = jnp.concatenate([xm, jnp.zeros((n_groups * g - nb,) + xm.shape[1:], xm.dtype)])
            extra = (ct, xm.reshape((n_groups, g) + xm.shape[1:]))

        def grad_group(xs, Nb=Nb, T=T):
            slot, c = xs[:len(VISION_SLOT_FIELDS)], xs[len(VISION_SLOT_FIELDS)]
            xm_ = xs[len(VISION_SLOT_FIELDS) + 1] if mids is not None else None
            real = jnp.arange(T, dtype=jnp.int32)[None, :] < (slot[1] // PATCHES_PER_TOKEN)[:, None]   # [g, T]
            c = jnp.where(real[..., None], c, 0)

            def feats(lo):
                return _vision_run_group(merge_lora_trees(vparams, lo), tuple(slot), Nb, vision_config=vision_config,
                                         precision=precision, patch_norm=patch_norm, attention=attention,
                                         lora_scale=lora_scale, remat=True,
                                         mid_block=mid_block if mids is not None else None, x_mid=xm_,
                                         flash_opts=flash_opts)
            _, vjp = jax.vjp(feats, vlora)
            return vjp(c.astype(dtype))[0]

        def body(acc_, xs):
            if skip_empty:
                gr = lax.cond(jnp.any(xs[1] > 0), grad_group,
                              lambda _: jax.tree_util.tree_map(lambda a: jnp.zeros(a.shape, a.dtype), vlora), xs)
            else:
                gr = grad_group(xs)
            return jax.tree_util.tree_map(jnp.add, acc_, gr), None

        acc, _ = lax.scan(body, acc, tuple(arrs) + extra)
    return acc


def vision_features_for_shard(vparams: Mapping, buckets: Sequence[Mapping], *, vision_config, precision: str = "bf16",
                              patch_norm: str = "arith", group: int = 4, skip_empty: bool = True,
                              attention: str = "dense", lora_scale: float = 0.0, mid_block=None, flash_opts: str = ""):
    """All vision slots of one shard -> concatenated merged features [sum_b nb_b * Nb_b / 4, out_hidden] (bucket order,
    slot order; the index space of the device ``vision_token_index``).

    buckets[b] (one image per slot, valid prefix = the image): ``u8`` uint8 [nb, Nb, 768], ``npatch`` int32 [nb]
    (0 = empty slot), ``pos_idx`` int32 [nb, Nb, 4], ``pos_w`` float32 [nb, Nb, 4], ``rc`` int32 [nb, Nb, 2].

    ``lora_scale`` != 0: ``vparams`` carries the vision adapters (the forward of a tower with LoRA).

    ``mid_block`` = j: returns (features, [the activations that enter block j, [nb, Nb, D] in the tower dtype, one
    array per bucket]) -- what the tower's gradient starts from (:func:`vision_lora_grad_for_shard`); zeros for the
    slots of skipped groups."""
    dtype = {"bf16": jnp.bfloat16, "f32": jnp.float32, "f64": jnp.float64}[precision]
    outs, mids = [], []
    for bk in buckets:
        arrs, nb, Nb, g, n_groups = _vision_group_inputs(bk, group)

        def run_group(xs, Nb=Nb):
            return _vision_run_group(vparams, xs, Nb, vision_config=vision_config, precision=precision,
                                     patch_norm=patch_norm, attention=attention, lora_scale=lora_scale,
                                     mid_block=mid_block, flash_opts=flash_opts)

        out_shape = (g, Nb // PATCHES_PER_TOKEN, vision_config.out_hidden_size)
        mid_shape = (g, Nb, int(vision_config.hidden_size))

        def nothing(_, out_shape=out_shape, mid_shape=mid_shape):
            z = jnp.zeros(out_shape, dtype)
            return (z, jnp.zeros(mid_shape, dtype)) if mid_block is not None else z

        def body(xs):
            if not skip_empty:
                return run_group(xs)
            return lax.cond(jnp.any(xs[1] > 0), run_group, nothing, xs)

        res = lax.map(body, tuple(arrs))                                        # [n_groups, g, Nb/4, H] (, mid)
        feats, mid = res if mid_block is not None else (res, None)
        feats = feats.reshape(n_groups * g, Nb // PATCHES_PER_TOKEN, -1)[:nb]
        outs.append(feats.reshape(nb * (Nb // PATCHES_PER_TOKEN), -1))
        if mid is not None:
            mids.append(mid.reshape((n_groups * g,) + mid.shape[2:])[:nb])
    feats = jnp.concatenate(outs, axis=0)
    return (feats, mids) if mid_block is not None else feats


# ======================================================================================================================
# host side: batch contract v2 -> per-shard device arrays
# ======================================================================================================================
HOST_SHARDED_KEYS = ("input_ids", "segment_ids", "position_ids", "vision_token_index", "doc_pos")
HOST_ROW_KEYS = ("row_valid", "pos_cid", "q_key", "q_doc_g")
HOST_COL_KEYS = ("c_valid", "c_key", "c_is_explicit", "c_owner", "c_is_label_pool", "c_doc_g")
# distillation (2026-10-01): teacher embeddings per row / column, present only when the loader has a teacher store
HOST_TEACHER_ROW_KEYS = ("t_row", "t_row_ok")
HOST_TEACHER_COL_KEYS = ("t_col", "t_col_ok")


def vision_slot_key(b: int, field_name: str) -> str:
    """Device array names of vision bucket b (distinct from the contract's ``vis{k}_patches_u8`` names)."""
    return f"vis{b}_{field_name}"


def _grid_aux(grid, vision_config, cache):
    """Per-patch position-interpolation indices / weights and (row, col) of one (1, gh, gw) image (cached)."""
    grid = tuple(int(x) for x in grid)
    vi = cache.get(grid)
    if vi is None:
        raw = build_vision_inputs([list(grid)], vision_config)
        m = vision_config.spatial_merge_size
        _, gh, gw = grid
        br, bc, ir, ic = np.meshgrid(np.arange(gh // m), np.arange(gw // m), np.arange(m), np.arange(m), indexing="ij")
        vi = {"pos_idx": np.ascontiguousarray(raw["pos_idx"].T).astype(np.int32),
              "pos_w": np.ascontiguousarray(raw["pos_w"].T).astype(np.float32),
              "rc": np.stack([(br * m + ir).ravel(), (bc * m + ic).ravel()], axis=-1).astype(np.int32)}
        cache[grid] = vi
    return vi


_GRID_CACHE: Dict[Tuple[int, int, int], dict] = {}


def _fill_vision_aux(pos_idx, pos_w, rc, grids, valid, npatch, vision_config, cache=None) -> None:
    """Write each valid slot's per-patch position indices / weights / (row, col) prefix. One bulk assignment per
    distinct grid instead of three per image (2026-09-26: ~1000 images per batch cost the producer thread 0.2-0.3 s
    in the per-image loop); the values are exactly the per-image ones."""
    cache = _GRID_CACHE if cache is None else cache
    by_grid: Dict[Tuple[int, int, int], list] = {}
    for j in np.flatnonzero(valid):
        by_grid.setdefault((int(grids[j, 0]), int(grids[j, 1]), int(grids[j, 2])), []).append(int(j))
    for grid, js in by_grid.items():
        aux = _grid_aux(grid, vision_config, cache)
        m = int(npatch[js[0]])
        pos_idx[js, :m] = aux["pos_idx"]
        pos_w[js, :m] = aux["pos_w"]
        rc[js, :m] = aux["rc"]


def prepare_host_batch(batch: Mapping[str, Any], geometry, *, vision_config=None, host_index: int = 0,
                       n_hosts: int = 1) -> Tuple[dict, dict]:
    """One host's batch (contract v2, ``openembed.packer``) -> (device arrays, stats).

    Sharded arrays (leading axis = local shard = chip), from ``packer.split_by_shard`` (indices shard-local):
    input_ids / segment_ids / vision_token_index [S, B/S, L], position_ids [S, 3, B/S, L], doc_pos [S, D/S]; per
    vision bucket k (one image per slot, valid prefix): ``vis{k}_u8`` uint8 [S, N_k/S, P_k, 768], ``vis{k}_npatch``
    int32 [S, N_k/S] (0 = empty slot), ``vis{k}_pos_idx`` int32 [S, N_k/S, P_k, 4], ``vis{k}_pos_w`` float32
    [S, N_k/S, P_k, 4], ``vis{k}_rc`` int32 [S, N_k/S, P_k, 2]; ``vision_token_index`` indexes the shard's merged
    feature table (bucket order, slot order) == ``vision_features_for_shard``.
    Row / column arrays [R] / [C] (loss inputs with multi-host offsets): row_valid, pos_cid (+ host*C), q_key [R, 2],
    q_doc_g, c_valid, c_key [C, 2], c_is_explicit, c_owner (+ host*R), c_is_label_pool, c_doc_g, where q_doc_g /
    c_doc_g index the GLOBAL document array [n_hosts * S * D/S, H] = host-major, shard-major (``host * D + doc``).
    """
    from openembed.packer import split_by_shard, vision_keys

    g = geometry
    S = int(g.n_shards)
    sh = split_by_shard(batch, g)
    out: Dict[str, np.ndarray] = {
        "input_ids": sh["input_ids"].astype(np.int32), "segment_ids": sh["segment_ids"].astype(np.int32),
        "position_ids": sh["position_ids"].astype(np.int32),
        "vision_token_index": sh["vision_token_index"].astype(np.int32),
        "doc_pos": np.where(sh["doc_valid"], sh["doc_emb_pos"], -1).astype(np.int32)}
    D = int(g.max_docs)
    R = batch["row_valid"].shape[0]
    C = batch["c_valid"].shape[0]
    rv = np.asarray(batch["row_valid"], bool)
    cv = np.asarray(batch["c_valid"], bool)
    dv = np.asarray(batch["doc_valid"], bool)
    q_doc = np.asarray(batch["q_doc"], np.int64)
    c_doc = np.asarray(batch["c_doc"], np.int64)
    if np.any(rv & ~dv[np.clip(q_doc, 0, D - 1)]) or np.any(cv & ~dv[np.clip(c_doc, 0, D - 1)]):
        raise ValueError("a valid row/column references an invalid document slot")
    pos_cid = np.asarray(batch["pos_cid"], np.int64)
    owner = np.asarray(batch["c_owner"], np.int64)
    out.update(
        row_valid=rv, pos_cid=np.where(pos_cid >= 0, pos_cid + host_index * C, -1).astype(np.int32),
        q_key=np.asarray(batch["q_key"], np.int32), q_doc_g=np.where(rv, q_doc + host_index * D, 0).astype(np.int32),
        c_valid=cv, c_key=np.asarray(batch["c_key"], np.int32), c_is_explicit=np.asarray(batch["c_is_explicit"], bool),
        c_owner=np.where(owner >= 0, owner + host_index * R, -1).astype(np.int32),
        c_is_label_pool=np.asarray(batch["c_is_label_pool"], bool),
        c_doc_g=np.where(cv, c_doc + host_index * D, 0).astype(np.int32))
    if "t_row" in batch:                       # teacher embeddings (values, no index offsets); float16 on the wire
        out.update(t_row=np.asarray(batch["t_row"], np.float16), t_row_ok=np.asarray(batch["t_row_ok"], bool) & rv,
                   t_col=np.asarray(batch["t_col"], np.float16), t_col_ok=np.asarray(batch["t_col_ok"], bool) & cv)
    stats = {"docs_per_shard": dv.reshape(S, -1).sum(1).tolist(), "docs_per_shard_capacity": D // S}
    buckets = tuple(getattr(g, "vision_buckets", ()) or ())
    if not buckets:
        if np.any(out["vision_token_index"] >= 0):
            raise ValueError("vision_token_index set in a geometry without vision buckets")
        return out, stats
    if vision_config is None:
        raise ValueError("vision_config is required for geometries with vision buckets")
    used = []
    for k, (P_k, N_k) in enumerate(buckets):
        kp, kg, kv = vision_keys(k)
        grids = sh[kg].reshape(-1, 3)
        valid = sh[kv].reshape(-1)
        n = N_k // S
        npatch = np.where(valid, grids.prod(axis=1), 0).astype(np.int32)
        if np.any(npatch > P_k):
            raise ValueError(f"bucket {k}: an image has more than {P_k} patches")
        pos_idx = np.zeros((S * n, P_k, 4), np.int32)
        pos_w = np.zeros((S * n, P_k, 4), np.float32)
        rc = np.zeros((S * n, P_k, 2), np.int32)
        _fill_vision_aux(pos_idx, pos_w, rc, grids, valid, npatch, vision_config)
        out[vision_slot_key(k, "u8")] = sh[kp]
        out[vision_slot_key(k, "npatch")] = npatch.reshape(S, n)
        out[vision_slot_key(k, "pos_idx")] = pos_idx.reshape(S, n, P_k, 4)
        out[vision_slot_key(k, "pos_w")] = pos_w.reshape(S, n, P_k, 4)
        out[vision_slot_key(k, "rc")] = rc.reshape(S, n, P_k, 2)
        used.append(valid.reshape(S, n).sum(1).tolist())
    F = sum((n // S) * (p // PATCHES_PER_TOKEN) for p, n in buckets)
    if np.any(out["vision_token_index"] >= F):
        raise ValueError(f"vision_token_index beyond the shard feature table ({F})")
    stats.update(vision_slots_used=used, vision_slots_per_shard=[n // S for _, n in buckets],
                 vision_rows_per_shard=F)
    return out, stats
