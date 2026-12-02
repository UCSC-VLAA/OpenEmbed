"""Qwen3.5 (text + vision) configuration for the Flax embedding model.

Built from the raw HF ``config.json`` dict (no ``AutoConfig``, no transformers import), so it works with any
transformers version installed next to JAX. Reference semantics: transformers v5.2.0
``models/qwen3_5/configuration_qwen3_5.py`` + ``modeling_qwen3_5.py``.

Frozen dataclasses (hashable, so they can be Flax module attributes). Besides the architecture fields read from
the JSON, each config carries a few Flax runtime knobs (``attention_impl``, ``gdn_impl``, ``remat`` ...) that are
NOT part of the HF file and default to the CPU-parity settings.

Normalisations applied to the JSON (all mirror what HF does at runtime):
  * RoPE: 5.x ``text_config.rope_parameters{rope_theta, partial_rotary_factor, mrope_section}`` or 4.57-style
    ``rope_theta`` + ``rope_scaling``; ``partial_rotary_factor`` may also sit at the text_config top level
    (HF: ``kwargs.setdefault("partial_rotary_factor", 0.25)``).
  * ``layer_types`` missing -> derived from ``full_attention_interval`` (default 4) like HF.
  * ``mrope_interleaved`` is recorded but, like HF ``Qwen3_5TextRotaryEmbedding``, the interleaved T/H/W layout is
    ALWAYS used.
  * ``vision_config.deepstack_visual_indexes`` is forced to ``()``: HF Qwen3.5 has no deepstack (the legacy
    Qwen3-VL config class would default it to [8, 16, 24]).
  * MTP (``mtp_num_hidden_layers``) is recorded and dropped: the embedding model never runs it.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

LINEAR_ATTENTION = "linear_attention"
FULL_ATTENTION = "full_attention"

# Attention implementations of the 6 full-attention layers (``Qwen35TextConfig.attention_impl``):
#   "xla"           einsum GQA + additive float32 bias, logits/softmax in >= float32 (HF eager; CPU parity default)
#   "xla_sdpa"      ``jax.nn.dot_product_attention(implementation="xla")`` with a boolean ``tril & same_run`` mask
#                   (TPU training default)
#   "flash_bf16ctx" Pallas TPU flash attention, explicit ``SegmentIds(run, run)``, ``causal=True``, time padded to 128,
#                   forward+backward traced under a local bfloat16 matmul precision (bf16 q/k/v do not compile under
#                   the float32 hint otherwise); for image-bin loads above ~24 x 4096 tokens per chip
#   "flash_tpu"     legacy hook name (not implemented)
#   "splash_bf16ctx" Pallas TPU splash attention (MQA kernel per KV head: native GQA), SegmentIds + causal mask,
#                   bf16 precision context; 2026-09-23: flash_bf16ctx measured at ~9% of MXU peak in production
ATTENTION_IMPLS = ("xla", "xla_sdpa", "flash_bf16ctx", "splash_bf16ctx", "flash_tpu")
# Every LLM Linear that can carry a LoRA adapter (vision, embeddings, norms, conv1d, A_log, dt_bias never do).
LORA_TARGETS_ALL = ("q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
                    "gate_proj", "up_proj", "down_proj")

# Qwen3.5 special tokens (tokenizer of Qwen3.5-2B-Base / WeMM-Embedding-2B).
IMAGE_TOKEN_ID = 248056
VIDEO_TOKEN_ID = 248057
VISION_START_TOKEN_ID = 248053
VISION_END_TOKEN_ID = 248054
EMBEDDING_TOKEN_ID = 248077  # "<embedding>", appended by the WeMM tokenizer post-processor


def _as_tuple(x):
    return tuple(x) if x is not None else None


@dataclass(frozen=True)
class Qwen35TextConfig:
    vocab_size: int = 248320
    hidden_size: int = 2048
    intermediate_size: int = 6144
    num_hidden_layers: int = 24
    num_attention_heads: int = 8
    num_key_value_heads: int = 2
    head_dim: int = 256
    hidden_act: str = "silu"
    rms_norm_eps: float = 1e-6
    attention_bias: bool = False
    attn_output_gate: bool = True
    layer_types: Tuple[str, ...] = tuple(([LINEAR_ATTENTION] * 3 + [FULL_ATTENTION]) * 6)
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 16
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_section: Tuple[int, ...] = (11, 11, 10)
    mrope_interleaved: bool = True
    rope_type: str = "default"
    max_position_embeddings: int = 262144
    tie_word_embeddings: bool = True
    mtp_num_hidden_layers: int = 0
    # ---- Flax runtime knobs (not in the HF json) ----
    attention_impl: str = "xla"        # one of ATTENTION_IMPLS (see the module header)
    gdn_impl: str = "chunked"          # gated_delta_rule.gdn_mixer_core impl: "chunked" (XLA) | "pallas" (fused TPU
    #                                    kernels, models.gdn_pallas; float32-exact vs chunked) | "scan" (reference)
    gdn_chunk_size: int = 64
    gdn_skip_dead: str = ""            # pallas impls: "chunk" | "block" = the kernels skip each row's trailing dead
    #                                    chunks (bitwise the same; models.gdn_pallas.SKIP_MODES); "" = off
    remat: bool = False                # nn.remat per decoder layer
    remat_policy: str = "nothing_saveable"
    remat_prevent_cse: bool = True     # False only when the remat'd layers run inside a scan (training superblocks)
    lora_rank: int = 0                 # LoRADense adapters on the projections (0 == plain Dense, bit-identical)
    lora_alpha: float = 16.0           # scale = lora_alpha / lora_rank for EVERY target (also rank-clipped ones)
    lora_targets: Tuple[str, ...] = LORA_TARGETS_ALL  # module names that get adapters when lora_rank > 0
    lora_init_scale: float = 0.01      # std of the fresh lora_A init (lora_B = 0)
    # 2026-10-29: FULL fine-tuning of the LLM's Linears. Every LoRA target (lora_targets, whatever lora_rank) carries a
    # float32 full-rank ``delta`` param of the kernel's shape; the forward uses W + delta, added at float32 and rounded
    # once to the compute dtype (the vision tower's vision_full does the same). Zero at start = the base model bitwise.
    llm_full: bool = False

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    def __post_init__(self):
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(f"layer_types has {len(self.layer_types)} entries, num_hidden_layers={self.num_hidden_layers}")
        bad = set(self.layer_types) - {LINEAR_ATTENTION, FULL_ATTENTION}
        if bad:
            raise ValueError(f"unsupported layer types {bad}")
        if self.hidden_act != "silu":
            raise NotImplementedError(f"hidden_act={self.hidden_act!r} (only silu is implemented)")
        if self.rope_type != "default":
            raise NotImplementedError(f"rope_type={self.rope_type!r} (only 'default' is implemented)")
        if self.rotary_dim % 2 or self.rotary_dim // 2 != sum(self.mrope_section):
            raise ValueError(f"rotary_dim {self.rotary_dim} must be even and equal 2*sum(mrope_section={self.mrope_section})")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")
        if self.linear_num_value_heads % self.linear_num_key_heads:
            raise ValueError("linear_num_value_heads must be a multiple of linear_num_key_heads")
        if self.attention_impl not in ATTENTION_IMPLS:
            raise ValueError(f"attention_impl={self.attention_impl!r}")
        object.__setattr__(self, "lora_targets", tuple(self.lora_targets))  # hashable (module attribute)
        bad_targets = set(self.lora_targets) - set(LORA_TARGETS_ALL)
        if bad_targets:
            raise ValueError(f"unknown lora_targets {sorted(bad_targets)} (known: {LORA_TARGETS_ALL})")
        if self.lora_rank < 0:
            raise ValueError(f"lora_rank must be >= 0, got {self.lora_rank}")
        if self.gdn_impl not in ("chunked", "scan", "pallas", "pallas_bf16", "pallas_hi3"):
            raise ValueError(f"gdn_impl={self.gdn_impl!r}")
        if self.gdn_skip_dead not in ("", "chunk", "block"):
            raise ValueError(f"gdn_skip_dead={self.gdn_skip_dead!r}")
        if self.gdn_skip_dead and not self.gdn_impl.startswith("pallas"):
            raise ValueError(f"gdn_skip_dead={self.gdn_skip_dead!r} needs a pallas gdn_impl, got {self.gdn_impl!r}")


@dataclass(frozen=True)
class Qwen35VisionConfig:
    """Attribute names follow what ``modeling_qwen3_vl.FlaxQwen3VLVisionTransformer`` reads."""
    depth: int = 24
    hidden_size: int = 1024
    hidden_act: str = "gelu_pytorch_tanh"
    intermediate_size: int = 4096
    num_heads: int = 16
    in_channels: int = 3
    patch_size: int = 16
    spatial_merge_size: int = 2
    temporal_patch_size: int = 2
    out_hidden_size: int = 2048
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: Tuple[int, ...] = ()
    # ---- legacy-module knobs ----
    patch_flatten_order: str = "cthw"      # HF processor flattening: [C, T, P, P]
    merger_gelu_approximate: bool = False  # HF Qwen3_5VisionPatchMerger uses exact nn.GELU()
    attention_impl: str = "xla"
    flash_pad_multiple: int = 128
    remat: bool = False

    def __post_init__(self):
        if self.hidden_act != "gelu_pytorch_tanh":
            # The legacy vision MLP hard-codes tanh-approximate GELU (== gelu_pytorch_tanh).
            raise NotImplementedError(f"vision hidden_act={self.hidden_act!r}")
        if self.deepstack_visual_indexes:
            raise ValueError("Qwen3.5 has no deepstack; deepstack_visual_indexes must be empty")
        if self.hidden_size % self.num_heads:
            raise ValueError("vision hidden_size must be divisible by num_heads")


@dataclass(frozen=True)
class Qwen35Config:
    text_config: Qwen35TextConfig = field(default_factory=Qwen35TextConfig)
    vision_config: Optional[Qwen35VisionConfig] = field(default_factory=Qwen35VisionConfig)
    image_token_id: int = IMAGE_TOKEN_ID
    video_token_id: int = VIDEO_TOKEN_ID
    vision_start_token_id: int = VISION_START_TOKEN_ID
    vision_end_token_id: int = VISION_END_TOKEN_ID
    embedding_token_id: int = EMBEDDING_TOKEN_ID
    tie_word_embeddings: bool = True
    model_type: str = "qwen3_5"

    # ------------------------------------------------------------------ io
    @classmethod
    def from_dict(cls, d: Dict[str, Any], *, text_overrides: Optional[Dict[str, Any]] = None,
                  vision_overrides: Optional[Dict[str, Any]] = None, **top_overrides) -> "Qwen35Config":
        d = json.loads(json.dumps(d))  # deep copy, JSON types only
        mt = d.get("model_type", "qwen3_5")
        if mt not in ("qwen3_5", "qwen3_5_text"):
            raise ValueError(f"not a Qwen3.5 config (model_type={mt!r})")
        t = d.get("text_config", d if mt == "qwen3_5_text" else None)
        if t is None:
            raise ValueError("config has no text_config")
        text = _text_from_dict(t, text_overrides or {})
        v = d.get("vision_config")
        vision = _vision_from_dict(v, vision_overrides or {}) if v is not None else None
        kw = dict(
            text_config=text,
            vision_config=vision,
            image_token_id=int(d.get("image_token_id", IMAGE_TOKEN_ID)),
            video_token_id=int(d.get("video_token_id", VIDEO_TOKEN_ID)),
            vision_start_token_id=int(d.get("vision_start_token_id", VISION_START_TOKEN_ID)),
            vision_end_token_id=int(d.get("vision_end_token_id", VISION_END_TOKEN_ID)),
            embedding_token_id=int(d.get("embedding_token_id", EMBEDDING_TOKEN_ID)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", t.get("tie_word_embeddings", True))),
            model_type=mt,
        )
        kw.update(top_overrides)
        return cls(**kw)

    @classmethod
    def from_json_file(cls, path: str, **overrides) -> "Qwen35Config":
        with open(path) as f:
            return cls.from_dict(json.load(f), **overrides)

    def replace(self, *, text: Optional[Dict[str, Any]] = None, vision: Optional[Dict[str, Any]] = None,
                **top) -> "Qwen35Config":
        """Copy with field overrides, e.g. ``cfg.replace(text=dict(remat=True), vision=dict(remat=True))``."""
        kw = dict(top)
        if text:
            kw["text_config"] = dataclasses.replace(self.text_config, **text)
        if vision:
            kw["vision_config"] = dataclasses.replace(self.vision_config, **vision)
        return dataclasses.replace(self, **kw)

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _text_from_dict(t: Dict[str, Any], overrides: Dict[str, Any]) -> Qwen35TextConfig:
    rope = dict(t.get("rope_parameters") or t.get("rope_scaling") or {})
    theta = rope.get("rope_theta", t.get("rope_theta"))
    if theta is None:
        raise ValueError("text_config has no rope_theta (neither rope_parameters.rope_theta nor rope_theta)")
    prf = rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 0.25))
    n_layers = int(t["num_hidden_layers"])
    layer_types = t.get("layer_types")
    if layer_types is None:
        interval = int(t.get("full_attention_interval", 4))
        layer_types = [LINEAR_ATTENTION if (i + 1) % interval else FULL_ATTENTION for i in range(n_layers)]
    if t.get("mlp_only_layers"):
        raise NotImplementedError(f"mlp_only_layers={t['mlp_only_layers']} is not supported")
    kw = dict(
        vocab_size=int(t["vocab_size"]),
        hidden_size=int(t["hidden_size"]),
        intermediate_size=int(t["intermediate_size"]),
        num_hidden_layers=n_layers,
        num_attention_heads=int(t["num_attention_heads"]),
        num_key_value_heads=int(t["num_key_value_heads"]),
        head_dim=int(t.get("head_dim") or int(t["hidden_size"]) // int(t["num_attention_heads"])),
        hidden_act=str(t.get("hidden_act", "silu")),
        rms_norm_eps=float(t.get("rms_norm_eps", 1e-6)),
        attention_bias=bool(t.get("attention_bias", False)),
        attn_output_gate=bool(t.get("attn_output_gate", True)),
        layer_types=tuple(layer_types),
        linear_conv_kernel_dim=int(t.get("linear_conv_kernel_dim", 4)),
        linear_key_head_dim=int(t.get("linear_key_head_dim", 128)),
        linear_value_head_dim=int(t.get("linear_value_head_dim", 128)),
        linear_num_key_heads=int(t.get("linear_num_key_heads", 16)),
        linear_num_value_heads=int(t.get("linear_num_value_heads", 32)),
        rope_theta=float(theta),
        partial_rotary_factor=float(prf),
        mrope_section=tuple(int(x) for x in rope.get("mrope_section", (11, 11, 10))),
        mrope_interleaved=bool(rope.get("mrope_interleaved", True)),
        rope_type=str(rope.get("rope_type", rope.get("type", "default"))),
        max_position_embeddings=int(t.get("max_position_embeddings", 262144)),
        tie_word_embeddings=bool(t.get("tie_word_embeddings", True)),
        mtp_num_hidden_layers=int(t.get("mtp_num_hidden_layers", 0) or 0),
    )
    if not bool(t.get("attn_output_gate", True)):
        raise NotImplementedError("attn_output_gate=False is not implemented (HF Qwen3.5 always gates)")
    kw.update(overrides)
    return Qwen35TextConfig(**kw)


def _vision_from_dict(v: Dict[str, Any], overrides: Dict[str, Any]) -> Qwen35VisionConfig:
    ds = v.get("deepstack_visual_indexes") or []
    kw = dict(
        depth=int(v["depth"]),
        hidden_size=int(v["hidden_size"]),
        hidden_act=str(v.get("hidden_act", "gelu_pytorch_tanh")),
        intermediate_size=int(v["intermediate_size"]),
        num_heads=int(v["num_heads"]),
        in_channels=int(v.get("in_channels", 3)),
        patch_size=int(v.get("patch_size", 16)),
        spatial_merge_size=int(v.get("spatial_merge_size", 2)),
        temporal_patch_size=int(v.get("temporal_patch_size", 2)),
        out_hidden_size=int(v["out_hidden_size"]),
        num_position_embeddings=int(v.get("num_position_embeddings", 2304)),
        deepstack_visual_indexes=tuple(int(x) for x in ds),
    )
    kw.update(overrides)
    return Qwen35VisionConfig(**kw)
