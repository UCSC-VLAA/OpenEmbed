"""The latent attention pooling head of an export (2026-10-22), for the evaluation side.

Training (``--pool_latents K``, ``openembed.model_tpu.attention_pool``) reads each document out as

    emb = h[<embedding>] + mean_k softmax_t( latent_k . (h_t k_proj) / sqrt(dim) ) (h_t v_proj),    then L2,

over the document's own tokens ``t`` (``h`` = the last layer's output after the final norm, float32 math). The export
(``conversion/convert_qwen35_flax_to_hf.py``) writes the head as ``wemm_pool_head.safetensors`` next to
``model.safetensors`` and records it under ``config.json`` -> ``wemm_stage1_export.pool_head``. The official harness
pools the last attended token (``_pooling_last``); with ``OPENEMBED_POOL=1`` ``openembed.eval.harness_patch`` replaces that by
:func:`pooled_readout` below, which adds this head's output to the last token's state. Pure PyTorch; no JAX here.
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, Optional

POOL_HEAD_FILE = "wemm_pool_head.safetensors"
LEAVES = ("latents", "k_proj", "v_proj")


def head_file(model_dir: str) -> Optional[str]:
    """Path of the head in an export dir, or None when the export has none (last-token readout)."""
    path = os.path.join(model_dir, POOL_HEAD_FILE)
    cfg = os.path.join(model_dir, "config.json")
    recorded = None
    if os.path.exists(cfg):
        with open(cfg, encoding="utf-8") as fh:
            recorded = ((json.load(fh).get("wemm_stage1_export") or {}).get("pool_head") or {}).get("file")
    if recorded and not os.path.exists(os.path.join(model_dir, recorded)):
        raise FileNotFoundError(f"{cfg} records a pooling head {recorded!r} that is not in {model_dir}")
    if recorded:
        return os.path.join(model_dir, recorded)
    return path if os.path.exists(path) else None


def load_head(model_dir: str, device=None) -> Dict[str, Any]:
    """The head's float32 tensors {latents [K, Dq], k_proj [H, Dq], v_proj [H, H]} (raises when the export has none)."""
    import torch
    from safetensors.torch import load_file

    path = head_file(model_dir)
    if path is None:
        raise FileNotFoundError(f"no {POOL_HEAD_FILE} in {model_dir}: this export was trained without a pooling head")
    t = load_file(path)
    missing = [k for k in LEAVES if k not in t]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    head = {k: t[k].to(torch.float32) for k in LEAVES}
    if device is not None:
        head = {k: v.to(device) for k, v in head.items()}
    K, Dq = head["latents"].shape
    H = head["v_proj"].shape[0]
    if tuple(head["k_proj"].shape) != (H, Dq) or tuple(head["v_proj"].shape) != (H, H):
        raise ValueError(f"{path}: shapes latents {tuple(head['latents'].shape)} k_proj {tuple(head['k_proj'].shape)} "
                         f"v_proj {tuple(head['v_proj'].shape)} do not fit together")
    return head


def attention_pool(hidden_state, attention_mask, head) -> "Any":
    """[B, L, H] hidden states (any float dtype) + [B, L] attention mask -> [B, H] float32: the head's pooled vector
    of every sequence over its attended tokens (the training math, float32)."""
    import torch

    h = hidden_state.to(torch.float32)
    mask = attention_mask.to(torch.bool)
    lat, wk, wv = (head[k].to(h.device, torch.float32) for k in LEAVES)
    K, Dq = lat.shape
    k = h @ wk                                                                    # [B, L, Dq]
    scores = torch.einsum("bld,kd->bkl", k, lat) / math.sqrt(float(Dq))          # [B, K, L]
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    p = torch.softmax(scores, dim=-1)                                             # [B, K, L]
    p = torch.nan_to_num(p, nan=0.0)                                              # a sequence with no token
    v = h @ wv                                                                    # [B, L, H]
    return torch.einsum("bkl,blh->bkh", p, v).mean(dim=1)                         # [B, H]


def pooled_readout(last_token, hidden_state, attention_mask, head):
    """What training reads out: the last attended token's state (``last_token`` [B, H], the harness's
    ``_pooling_last``) plus the head's pooled vector, float32; the caller L2-normalises."""
    import torch

    return last_token.to(torch.float32) + attention_pool(hidden_state, attention_mask, head)
