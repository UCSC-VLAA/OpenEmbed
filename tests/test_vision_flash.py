"""CPU (Pallas interpret mode) tests for models/vision_flash.py: the forward-only vision flash attention with a valid
prefix per image equals float32 dense attention with the same masking (rows >= n are zero), for prefix lengths at and
around block boundaries, several block shapes, bf16 and float32 inputs."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models import vision_flash as VF  # noqa: E402


def _inputs(B, H, N, D, dtype, seed=0):
    rng = np.random.default_rng(seed)
    q, k, v = (jnp.asarray(rng.standard_normal((B, H, N, D)) * 2.0, dtype) for _ in range(3))
    return q, k, v


@pytest.mark.parametrize("bq,bk", [(256, 256), (512, 256), (256, 512)])
def test_matches_dense_reference(bq, bk):
    B, H, N, D = 6, 2, 1024, 64
    q, k, v = _inputs(B, H, N, D, jnp.float32)
    n = jnp.asarray([1024, 1, 256, 257, 700, 100], jnp.int32)            # full, 1, one block, block+1, ragged, < bq
    out = VF.vision_flash_attention(q, k, v, n, block_q=bq, block_k=bk, interpret=True)
    ref = VF.reference(q, k, v, n)
    err = float(jnp.max(jnp.abs(out - ref)))
    assert err < 2e-5 * float(jnp.max(jnp.abs(ref))), err
    rows = np.arange(N)[None, :] >= np.asarray(n)[:, None]
    assert float(jnp.max(jnp.abs(jnp.where(rows[:, None, :, None], out, 0)))) == 0.0     # padding rows exactly 0


def test_bf16_inputs_close_to_float32_reference():
    B, H, N, D = 3, 2, 512, 64
    q, k, v = _inputs(B, H, N, D, jnp.bfloat16, seed=1)
    n = jnp.asarray([512, 300, 129], jnp.int32)
    out = VF.vision_flash_attention(q, k, v, n, block_q=256, block_k=256, interpret=True)
    assert out.dtype == jnp.bfloat16
    ref = VF.reference(q, k, v, n)
    err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
    assert err < 2e-2 * float(jnp.max(jnp.abs(ref))), err


def test_rejects_bad_blocks():
    q, k, v = _inputs(1, 1, 384, 64, jnp.float32)
    with pytest.raises(ValueError):
        VF.vision_flash_attention(q, k, v, jnp.asarray([384]), block_q=256, block_k=256, interpret=True)
