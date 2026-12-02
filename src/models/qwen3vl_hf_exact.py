"""HF-exact helpers for running the OFFICIAL Qwen3-VL(-Embedding) checkpoints with our
Flax Qwen3-VL (`models.modeling_qwen3_vl`).

Our Flax model has documented deviations from HuggingFace Qwen3-VL that old OpenEmbed
checkpoints were TRAINED with, so they stay the defaults. HF-exact behaviour is opt-in
via config flags that `apply_hf_exact_flags` sets (all read with `getattr` + legacy
default inside the model, so an unflagged config is bit-identical to before):

  text_config.rope_pairing            "legacy_even_odd" -> "hf_half"
      legacy: rotate_half(interleaved=mrope_interleaved) pairs EVEN/ODD channels against a
      half-half cos/sin layout; HF always pairs half-half (mrope_interleaved only controls
      the T/H/W *frequency* layout, which both implementations already share).
  text_config.deepstack_inject_layers "legacy_vision_index" -> "hf_first_n"
      legacy: deepstack feature k is added after LLM layer deepstack_visual_indexes[k]
      (e.g. 5/11/17); HF adds it after LLM layer k (0/1/2).
  vision_config.merger_gelu_approximate  True -> False
      legacy: merger + deepstack mergers use tanh-approximate GELU; HF uses exact
      (erf) nn.GELU(). (Vision-block MLPs use gelu_pytorch_tanh in HF == approximate
      in Flax, which is NOT a deviation.)
  + causal attention: pass `use_causal_mask=True` (the model kwarg; unchanged).

Also here (pure numpy, jit-friendly inputs for TPU):
  * `get_rope_index_hf`     literal port of HF 5.1.0 `Qwen3VLModel.get_rope_index` (images).
  * `build_external_vision_features` host-side pos-embed interpolation + vision rotary,
    for the static-shape `external_pos_embeds` / `external_rotary_emb` path under jit.
  * `last_token_pool_l2`    the official embedder's pooling (last attended token, L2).
Verified by tests/test_qwen3vl_legacy_default_unchanged.py (defaults) and
conversion/parity_qwen3vl_hf_exact*.py (tiny random-weight parity vs unpatched HF).
"""
from __future__ import annotations

import copy
from typing import Any, Dict, Optional

import numpy as np

ROPE_PAIRING_LEGACY = "legacy_even_odd"
ROPE_PAIRING_HF = "hf_half"
DEEPSTACK_LEGACY = "legacy_vision_index"
DEEPSTACK_HF = "hf_first_n"

HF_EXACT_TEXT_FLAGS = {
    "rope_pairing": ROPE_PAIRING_HF,
    "deepstack_inject_layers": DEEPSTACK_HF,
}
HF_EXACT_VISION_FLAGS = {
    "merger_gelu_approximate": False,
}
# Forward kwargs that must accompany the flags for HF-exact behaviour.
HF_EXACT_CALL_KWARGS = {
    "use_causal_mask": True,
    "bidirectional_readout": False,
}


def apply_hf_exact_flags(config, *, inplace: bool = False):
    """Return `config` (our Qwen3VLConfig) with every HF-exact flag set.

    The flags are plain attributes read by the model with getattr + legacy default.
    """
    cfg = config if inplace else copy.deepcopy(config)
    for k, v in HF_EXACT_TEXT_FLAGS.items():
        setattr(cfg.text_config, k, v)
    for k, v in HF_EXACT_VISION_FLAGS.items():
        setattr(cfg.vision_config, k, v)
    return cfg


def describe_flags(config) -> Dict[str, Any]:
    t, v = config.text_config, config.vision_config
    return {
        "rope_pairing": getattr(t, "rope_pairing", ROPE_PAIRING_LEGACY),
        "deepstack_inject_layers": getattr(t, "deepstack_inject_layers", DEEPSTACK_LEGACY),
        "merger_gelu_approximate": bool(getattr(v, "merger_gelu_approximate", True)),
        "mrope_interleaved": bool(getattr(t, "mrope_interleaved", False)),
        "rope_theta": getattr(t, "rope_theta", None),
    }


def build_flax_config_from_hf_dict(hf_cfg: Dict[str, Any], *, hf_exact: bool = True,
                                   scan_layers: bool = False, remat: bool = False,
                                   attention_impl: str = "xla"):
    """Our Flax `Qwen3VLConfig` from an HF Qwen3-VL config.json dict (4.57 or 5.x style).

    Normalises the RoPE fields that moved between transformers versions:
    4.57 has top-level `text_config.rope_theta` + `rope_scaling{mrope_*}`; 5.x has
    `rope_parameters{rope_theta, mrope_*}`. The Flax attention reads `rope_theta`
    (falling back to a hardcoded 5e6 when absent), so we always set it explicitly.
    """
    from models.configuration_qwen3_vl import Qwen3VLConfig

    text = dict(hf_cfg.get("text_config", {}))
    vis = dict(hf_cfg.get("vision_config", {}))
    rope = dict(text.get("rope_parameters") or text.get("rope_scaling") or {})
    theta = text.get("rope_theta", rope.get("rope_theta"))
    if theta is None:
        raise ValueError("HF config has no rope_theta (neither text_config.rope_theta nor "
                         "rope_parameters.rope_theta); refusing to guess.")
    text["rope_theta"] = float(theta)
    text["rope_scaling"] = rope
    text.pop("rope_parameters", None)
    text.update(scan_layers=bool(scan_layers), remat=bool(remat), attention_impl=attention_impl)
    vis.update(remat=bool(remat), attention_impl=attention_impl)
    cfg = Qwen3VLConfig(
        text_config=text,
        vision_config=vis,
        image_token_id=hf_cfg.get("image_token_id", 151655),
        video_token_id=hf_cfg.get("video_token_id", 151656),
        vision_start_token_id=hf_cfg.get("vision_start_token_id", 151652),
        vision_end_token_id=hf_cfg.get("vision_end_token_id", 151653),
    )
    # Set explicitly AFTER construction: some transformers versions re-standardise rope
    # kwargs inside PreTrainedConfig.__init__.
    cfg.text_config.rope_theta = float(theta)
    # The decoder layer reads image_token_id from TEXT config (default 151655) for the
    # deepstack scatter; keep it consistent with the top-level id.
    cfg.text_config.image_token_id = int(cfg.image_token_id)
    if hf_exact:
        apply_hf_exact_flags(cfg, inplace=True)
    return cfg


# ----------------------------------------------------------------------------------------
# mRoPE position ids (HF 5.1.0 Qwen3VLModel.get_rope_index, image-only literal port)
# ----------------------------------------------------------------------------------------
def get_rope_index_hf(input_ids, attention_mask=None, image_grid_thw=None, *,
                      spatial_merge_size: int = 2, image_token_id: int = 151655,
                      video_token_id: int = 151656, vision_start_token_id: int = 151652):
    """Returns int64 position_ids [3, B, L] exactly as HF `get_rope_index` (images only).

    Images are located via `<|vision_start|>` followed by an image token (HF semantics),
    grids are consumed in row-major order, padded positions are filled with 1.
    """
    input_ids = np.asarray(input_ids)
    bsz, seq_len = input_ids.shape
    if image_grid_thw is None:
        if attention_mask is not None:
            am = np.asarray(attention_mask).astype(np.int64)
            pos = np.cumsum(am, axis=-1) - 1
            pos[am == 0] = 1
            return np.broadcast_to(pos[None], (3, bsz, seq_len)).astype(np.int64).copy()
        pos = np.arange(seq_len, dtype=np.int64)
        return np.broadcast_to(pos[None, None], (3, bsz, seq_len)).copy()

    grids = np.asarray(image_grid_thw, dtype=np.int64)
    am = (np.ones_like(input_ids) if attention_mask is None
          else np.asarray(attention_mask)).astype(np.int64)
    position_ids = np.ones((3, bsz, seq_len), dtype=np.int64)
    image_index = 0
    m = int(spatial_merge_size)
    for i in range(bsz):
        valid = am[i] == 1
        ids = input_ids[i][valid]
        vs = np.nonzero(ids == vision_start_token_id)[0]
        vision_tokens = ids[vs + 1]
        image_nums = int((vision_tokens == image_token_id).sum())
        if int((vision_tokens == video_token_id).sum()) > 0:
            raise NotImplementedError("video tokens are not supported by this port")
        tokens = ids.tolist()
        parts = []
        st = 0
        for _ in range(image_nums):
            ed = tokens.index(image_token_id, st)
            t, h, w = (int(x) for x in grids[image_index])
            image_index += 1
            llm_t, llm_h, llm_w = t, h // m, w // m
            text_len = ed - st
            st_idx = int(parts[-1].max()) + 1 if parts else 0
            parts.append(np.broadcast_to(np.arange(text_len, dtype=np.int64)[None], (3, text_len)) + st_idx)
            t_index = np.repeat(np.arange(llm_t, dtype=np.int64), llm_h * llm_w)
            h_index = np.tile(np.repeat(np.arange(llm_h, dtype=np.int64), llm_w), llm_t)
            w_index = np.tile(np.arange(llm_w, dtype=np.int64), llm_t * llm_h)
            parts.append(np.stack([t_index, h_index, w_index]) + text_len + st_idx)
            st = ed + llm_t * llm_h * llm_w
        if st < len(tokens):
            st_idx = int(parts[-1].max()) + 1 if parts else 0
            text_len = len(tokens) - st
            parts.append(np.broadcast_to(np.arange(text_len, dtype=np.int64)[None], (3, text_len)) + st_idx)
        llm_positions = np.concatenate(parts, axis=1).reshape(3, -1)
        position_ids[:, i, valid] = llm_positions
    return position_ids


# ----------------------------------------------------------------------------------------
# Host-side vision positional features (for jit with static per-bucket shapes)
# ----------------------------------------------------------------------------------------
def build_external_vision_features(pos_embed_table, vision_config, grid_thw, batch_size: int):
    """numpy float32 (pos_embeds [B,N,Dv], rot_cos [B,N,hd], rot_sin [B,N,hd]) for ONE grid.

    Same arithmetic as FlaxQwen3VLVisionTransformer._fast_pos_embed_interpolate /
    _rot_pos_emb (and HF fast_pos_embed_interpolate / rot_pos_emb). For a frozen teacher
    this is computed ONCE per resolution bucket and fed as a constant-shape input.
    """
    tbl = np.asarray(pos_embed_table, dtype=np.float32)
    dv = tbl.shape[1]
    g = int(np.sqrt(tbl.shape[0]))
    merge = int(vision_config.spatial_merge_size)
    t, h, w = (int(x) for x in np.asarray(grid_thw).reshape(-1)[:3])
    base = tbl[: g * g].reshape(g, g, dv)
    h_idxs = np.linspace(0, g - 1, h, dtype=np.float32)
    w_idxs = np.linspace(0, g - 1, w, dtype=np.float32)
    h_floor = np.floor(h_idxs).astype(np.int32)
    w_floor = np.floor(w_idxs).astype(np.int32)
    h_ceil = np.clip(h_floor + 1, 0, g - 1)
    w_ceil = np.clip(w_floor + 1, 0, g - 1)
    dh = h_idxs - h_floor.astype(np.float32)
    dw = w_idxs - w_floor.astype(np.float32)
    v00 = base[h_floor[:, None], w_floor[None, :], :]
    v01 = base[h_floor[:, None], w_ceil[None, :], :]
    v10 = base[h_ceil[:, None], w_floor[None, :], :]
    v11 = base[h_ceil[:, None], w_ceil[None, :], :]
    w00 = (1.0 - dh)[:, None] * (1.0 - dw)[None, :]
    w01 = (1.0 - dh)[:, None] * dw[None, :]
    w10 = dh[:, None] * (1.0 - dw)[None, :]
    w11 = dh[:, None] * dw[None, :]
    pos_hw = v00 * w00[..., None] + v01 * w01[..., None] + v10 * w10[..., None] + v11 * w11[..., None]
    pos = np.repeat(pos_hw.reshape(1, h, w, dv), t, axis=0)
    pos = pos.reshape(t, h // merge, merge, w // merge, merge, dv)
    pos = np.transpose(pos, (0, 1, 3, 2, 4, 5)).reshape(t * h * w, dv).astype(np.float32)

    head_dim = dv // int(vision_config.num_heads)
    rot_dim = head_dim // 2
    inv_freq = 1.0 / (10000.0 ** (np.arange(0, rot_dim, 2, dtype=np.float32) / rot_dim))
    freq_table = np.outer(np.arange(max(h, w), dtype=np.float32), inv_freq)
    mh, mw = h // merge, w // merge
    bh, bw, ih, iw = np.meshgrid(np.arange(mh), np.arange(mw), np.arange(merge), np.arange(merge),
                                 indexing="ij")
    coords = np.stack([(bh * merge + ih).reshape(-1), (bw * merge + iw).reshape(-1)], axis=-1)
    if t > 1:
        coords = np.tile(coords, (t, 1))
    rot = freq_table[coords].reshape(coords.shape[0], -1)
    emb = np.concatenate((rot, rot), axis=-1)
    cos = np.cos(emb).astype(np.float32)
    sin = np.sin(emb).astype(np.float32)
    tile = lambda a: np.ascontiguousarray(np.broadcast_to(a[None], (batch_size,) + a.shape))
    return tile(pos), tile(cos), tile(sin)


def last_token_pool_l2(hidden, attention_mask, normalize: bool = True):
    """Official Qwen3VLEmbedder._pooling_last + F.normalize (numpy reference)."""
    hidden = np.asarray(hidden)
    am = np.asarray(attention_mask)
    col = am.shape[1] - np.argmax(am[:, ::-1], axis=1) - 1
    out = hidden[np.arange(hidden.shape[0]), col]
    if normalize:
        out = out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)
    return out
