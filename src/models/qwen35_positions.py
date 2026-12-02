"""Host-side (numpy) 3-D M-RoPE position ids for Qwen3.5, unpacked and packed.

Reference: transformers v5.2.0 ``models/qwen3_5/modeling_qwen3_5.py``
  * ``Qwen3_5Model.get_rope_index``         -> ``get_rope_index`` (literal port, images AND videos)
  * ``Qwen3_5Model.compute_3d_position_ids`` + ``Qwen3_5TextModel.forward`` fallback, for a fresh forward
    (``rope_deltas is None``, no KV cache)   -> ``hf_position_ids``

HF semantics worth knowing (all reproduced here):
  * No grids at all (text-only call): HF does NOT call ``get_rope_index``; the text model uses
    ``cache_position`` = ``arange(L)`` for every row, INCLUDING right-padding tokens.
  * With any grid: ``get_rope_index`` over the attended tokens of every row; padding positions are 0
    (``torch.zeros`` init). Text before an image gets ``arange + st_idx``; the image's merged tokens get
    ``(t, h, w)`` grid indices + ``s`` with ``s = st_idx + text_len``; text after it starts at
    ``s + max(llm_t, llm_h, llm_w)`` (== ``s + max(lh, lw)`` for t = 1).
  * Videos: ``video_grid_thw`` rows are split into ``t`` rows of ``t = 1`` (timestamps separate frames), one per
    ``<|vision_start|><|video_pad|>`` occurrence. Grid rows are consumed in order across the WHOLE batch.
  * Image/video counts come from tokens that directly follow ``<|vision_start|>``.

Packed rows (``segment_ids [B, L]``, ``<= 0`` = pad, maximal runs of equal positive ids = documents, the same
contract as ``gated_delta_rule.segment_runs``): every document gets the positions it would get ALONE, i.e.
restarting at 0; grids are consumed document by document in row-major order; pads get 0.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .configuration_qwen3_5 import (
    EMBEDDING_TOKEN_ID,
    IMAGE_TOKEN_ID,
    VIDEO_TOKEN_ID,
    VISION_START_TOKEN_ID,
)

__all__ = [
    "get_rope_index",
    "hf_position_ids",
    "text_position_ids",
    "split_video_grids",
    "segment_run_bounds",
    "packed_position_ids",
    "packed_doc_last_positions",
    "unpacked_embedding_positions",
]


def split_video_grids(video_grid_thw):
    """HF: ``repeat_interleave(video_grid_thw, t, dim=0)`` then ``t := 1`` (one row per frame)."""
    if video_grid_thw is None:
        return None
    g = np.asarray(video_grid_thw, dtype=np.int64).reshape(-1, 3)
    g = np.repeat(g, g[:, 0], axis=0)
    g[:, 0] = 1
    return g


def get_rope_index(input_ids, image_grid_thw=None, video_grid_thw=None, attention_mask=None, *,
                   spatial_merge_size: int = 2, image_token_id: int = IMAGE_TOKEN_ID,
                   video_token_id: int = VIDEO_TOKEN_ID,
                   vision_start_token_id: int = VISION_START_TOKEN_ID) -> Tuple[np.ndarray, np.ndarray]:
    """Literal numpy port of HF v5.2.0 ``Qwen3_5Model.get_rope_index``.

    Returns ``(position_ids int64 [3, B, L], mrope_position_deltas int64 [B, 1])``.
    Only deviation: a row with no attended token (HF raises on ``torch.cat([])``) keeps all-zero positions.
    """
    input_ids = np.asarray(input_ids)
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must be [B, L], got {input_ids.shape}")
    video_grid_thw = split_video_grids(video_grid_thw)
    image_grid = None if image_grid_thw is None else np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    B, L = input_ids.shape
    am = np.ones_like(input_ids) if attention_mask is None else np.asarray(attention_mask)
    position_ids = np.zeros((3, B, L), dtype=np.int64)
    deltas = []
    image_index, video_index = 0, 0
    m = int(spatial_merge_size)
    for i in range(B):
        valid = am[i] == 1
        ids = input_ids[i][valid]
        if ids.size == 0:
            deltas.append(-L)
            continue
        vs = np.nonzero(ids == vision_start_token_id)[0]
        vision_tokens = ids[vs + 1]  # (HF raises IndexError too if <|vision_start|> is the last attended token)
        image_nums = int((vision_tokens == image_token_id).sum())
        video_nums = int((vision_tokens == video_token_id).sum())
        tokens = ids.tolist()
        parts: List[np.ndarray] = []
        st = 0
        remain_images, remain_videos = image_nums, video_nums
        for _ in range(image_nums + video_nums):
            if image_token_id in tokens and remain_images > 0:
                ed_image = tokens.index(image_token_id, st)
            else:
                ed_image = len(tokens) + 1
            if video_token_id in tokens and remain_videos > 0:
                ed_video = tokens.index(video_token_id, st)
            else:
                ed_video = len(tokens) + 1
            if ed_image < ed_video:
                t, h, w = (int(x) for x in image_grid[image_index])
                image_index += 1
                remain_images -= 1
                ed = ed_image
            else:
                t, h, w = (int(x) for x in video_grid_thw[video_index])
                video_index += 1
                remain_videos -= 1
                ed = ed_video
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
        deltas.append(int(llm_positions.max()) + 1 - L)
    return position_ids, np.asarray(deltas, dtype=np.int64).reshape(B, 1)


def text_position_ids(batch_size: int, seq_len: int) -> np.ndarray:
    """``arange(L)`` broadcast to ``[3, B, L]`` (HF text-only fallback)."""
    return np.broadcast_to(np.arange(seq_len, dtype=np.int64)[None, None], (3, batch_size, seq_len)).copy()


def hf_position_ids(input_ids, attention_mask=None, image_grid_thw=None, video_grid_thw=None, *,
                    spatial_merge_size: int = 2, image_token_id: int = IMAGE_TOKEN_ID,
                    video_token_id: int = VIDEO_TOKEN_ID,
                    vision_start_token_id: int = VISION_START_TOKEN_ID) -> np.ndarray:
    """The ``[3, B, L]`` positions a FRESH HF v5.2.0 ``Qwen3_5Model.forward(position_ids=None)`` uses."""
    input_ids = np.asarray(input_ids)
    if image_grid_thw is None and video_grid_thw is None:
        return text_position_ids(*input_ids.shape)
    return get_rope_index(input_ids, image_grid_thw, video_grid_thw, attention_mask,
                          spatial_merge_size=spatial_merge_size, image_token_id=image_token_id,
                          video_token_id=video_token_id, vision_start_token_id=vision_start_token_id)[0]


def segment_run_bounds(seg_row) -> List[Tuple[int, int, int]]:
    """Maximal runs of equal ``seg > 0`` in one row -> ``[(start, end_exclusive, seg_value), ...]``."""
    seg_row = np.asarray(seg_row)
    out = []
    L = seg_row.shape[0]
    s = 0
    while s < L:
        e = s + 1
        while e < L and seg_row[e] == seg_row[s]:
            e += 1
        if seg_row[s] > 0:
            out.append((s, e, int(seg_row[s])))
        s = e
    return out


def _count_vision(ids, token_id, vision_start_token_id):
    vs = np.nonzero(ids == vision_start_token_id)[0]
    vs = vs[vs + 1 < ids.shape[0]]
    return int((ids[vs + 1] == token_id).sum())


def packed_position_ids(input_ids, segment_ids, image_grid_thw=None, video_grid_thw=None, *,
                        spatial_merge_size: int = 2, image_token_id: int = IMAGE_TOKEN_ID,
                        video_token_id: int = VIDEO_TOKEN_ID,
                        vision_start_token_id: int = VISION_START_TOKEN_ID) -> np.ndarray:
    """``[3, B, L]`` int64: each document's positions computed ALONE (``hf_position_ids`` of the unpadded doc).

    ``image_grid_thw`` / ``video_grid_thw`` list every image / video of the batch in row-major document order
    (the same order the vision features are inserted in). Pads (``seg <= 0``) get 0.
    """
    input_ids = np.asarray(input_ids)
    seg = np.asarray(segment_ids)
    if input_ids.shape != seg.shape or input_ids.ndim != 2:
        raise ValueError(f"input_ids {input_ids.shape} and segment_ids {seg.shape} must both be [B, L]")
    img = None if image_grid_thw is None else np.asarray(image_grid_thw, dtype=np.int64).reshape(-1, 3)
    vid = split_video_grids(video_grid_thw)
    B, L = input_ids.shape
    out = np.zeros((3, B, L), dtype=np.int64)
    ii = vi = 0
    kw = dict(spatial_merge_size=spatial_merge_size, image_token_id=image_token_id,
              video_token_id=video_token_id, vision_start_token_id=vision_start_token_id)
    for b in range(B):
        for s, e, _ in segment_run_bounds(seg[b]):
            ids = input_ids[b, s:e]
            n_img = _count_vision(ids, image_token_id, vision_start_token_id)
            n_vid = _count_vision(ids, video_token_id, vision_start_token_id)
            g_img = img[ii:ii + n_img] if (n_img and img is not None) else None
            g_vid = vid[vi:vi + n_vid] if (n_vid and vid is not None) else None
            if (n_img and (g_img is None or g_img.shape[0] != n_img)) or (n_vid and (g_vid is None or g_vid.shape[0] != n_vid)):
                raise ValueError(f"row {b} doc [{s}:{e}] needs {n_img} image / {n_vid} video grids; not enough given")
            ii += n_img
            vi += n_vid
            out[:, b, s:e] = hf_position_ids(ids[None], None, g_img, g_vid, **kw)[:, 0]
    if img is not None and ii != img.shape[0]:
        raise ValueError(f"{img.shape[0]} image grids given, {ii} consumed")
    if vid is not None and vi != vid.shape[0]:
        raise ValueError(f"{vid.shape[0]} video frame grids given, {vi} consumed")
    return out


def packed_doc_last_positions(segment_ids, max_docs: int) -> np.ndarray:
    """``doc_emb_pos [B, max_docs]`` int32: index of the LAST token of document slot ``j`` (``seg == j + 1``),
    -1 when the slot is empty. With the WeMM tokenizer that last token is ``<embedding>``."""
    seg = np.asarray(segment_ids)
    B, L = seg.shape
    out = np.full((B, int(max_docs)), -1, dtype=np.int32)
    idx = np.arange(L)
    for j in range(int(max_docs)):
        hit = seg == (j + 1)
        last = np.where(hit, idx[None, :], -1).max(axis=1)
        out[:, j] = last
    return out


def unpacked_embedding_positions(attention_mask) -> np.ndarray:
    """WeMM ``embedding()``: ``attention_mask.sum(1) - 1`` clamped at 0 (right padding)."""
    am = np.asarray(attention_mask)
    return np.maximum(am.sum(axis=1) - 1, 0).astype(np.int32)


def check_embedding_tokens(input_ids, positions, embedding_token_id: int = EMBEDDING_TOKEN_ID) -> np.ndarray:
    """Boolean mask of which gathered positions hold ``<embedding>`` (``positions`` [B] or [B, M]; -1 = empty)."""
    ids = np.asarray(input_ids)
    pos = np.asarray(positions)
    if pos.ndim == 1:
        return ids[np.arange(ids.shape[0]), pos] == embedding_token_id
    safe = np.clip(pos, 0, ids.shape[1] - 1)
    return (np.take_along_axis(ids, safe, axis=1) == embedding_token_id) | (pos < 0)
