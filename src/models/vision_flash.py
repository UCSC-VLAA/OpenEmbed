"""Forward-only flash attention for the frozen vision tower: one image per bin, valid PREFIX of n patches.

Why a kernel of our own (2026-09-24): the production tower attention is a dense einsum with bf16 logits that
materialises [imgs, 16, N, N] in HBM (~22% of MXU peak; ~half of the tower's time in a production trace), the
stock Pallas kernels either need head_dim % 128 (splash: zero-pad 64 -> 128 = twice the work) or compute every block
(flash_attention with segment ids), and a bucket is only ~70% image on average (buckets are 1024/2048/4096/5120
patches), so ~half of all query x key blocks are padding x something. Here:
  * head_dim 64 as is; logits and softmax in float32 (online softmax), bf16 matmul inputs, float32 accumulation;
  * the valid length of every image is a scalar-prefetch argument: key blocks at or past n are not computed and,
    because the key/value index_map clamps them to the last valid block, not even fetched again; query blocks past n
    compute nothing and write zeros (their rows are padding and are discarded by the tower).
Masking inside the boundary block uses a large finite negative (like the stock kernels), so a row never sees 0/0.

    o = vision_flash_attention(q, k, v, n_valid)      # q, k, v [B, H, N, D] (q NOT scaled), n_valid [B] int32
"""
from __future__ import annotations

import functools
import os

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu

LANES = 128
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)


def reference(q, k, v, n_valid):
    """float32 dense attention with the same prefix masking; rows >= n are zero."""
    B, H, N, D = q.shape
    qf, kf, vf = (t.astype(jnp.float32) for t in (q, k, v))
    s = jnp.einsum("bhqd,bhkd->bhqk", qf, kf, precision=lax.Precision.HIGHEST) * D ** -0.5
    kmask = jnp.arange(N)[None, :] < n_valid[:, None]                                   # [B, N]
    s = jnp.where(kmask[:, None, None, :], s, MASK_VALUE)
    o = jnp.einsum("bhqk,bhkd->bhqd", jax.nn.softmax(s, axis=-1), vf, precision=lax.Precision.HIGHEST)
    return jnp.where(kmask[:, None, :, None], o, 0.0)


def _kernel(n_ref, q_ref, k_ref, v_ref, o_ref, m_sc, l_sc, acc_sc, *, bq, bk, nk, scale, head_dim):
    b, iq, ik = pl.program_id(0), pl.program_id(2), pl.program_id(3)
    n = n_ref[b]
    q_start = iq * bq
    k_start = ik * bk

    @pl.when(ik == 0)
    def _init():
        m_sc[...] = jnp.full(m_sc.shape, -jnp.inf, jnp.float32)
        l_sc[...] = jnp.zeros(l_sc.shape, jnp.float32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    @pl.when((k_start < n) & (q_start < n))
    def _compute():
        qb = q_ref[0, 0]                                                                # [bq, D]
        kb = k_ref[0, 0]                                                                # [bk, D]
        s = lax.dot_general(qb, kb, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32) * scale
        kidx = k_start + lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
        s = jnp.where(kidx < n, s, MASK_VALUE)                                          # [bq, bk]
        m_prev = m_sc[...]                                                              # [bq, 128] (lanes equal)
        m_cur = jnp.max(s, axis=1)[:, None]                                             # [bq, 1]
        m_next = jnp.maximum(m_prev, m_cur)                                             # [bq, 128]
        p = jnp.exp(s - pltpu.repeat(m_next, bk // LANES, 1))                           # [bq, bk]
        alpha = jnp.exp(m_prev - m_next)                                                # [bq, 128]
        l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1)[:, None]
        pv = lax.dot_general(p.astype(v_ref.dtype), v_ref[0, 0], (((1,), (0,)), ((), ())),
                             preferred_element_type=jnp.float32)                         # [bq, D]
        a = alpha[:, :head_dim] if head_dim <= LANES else pltpu.repeat(alpha, head_dim // LANES, 1)
        acc_sc[...] = acc_sc[...] * a + pv
        m_sc[...] = m_next

    @pl.when(ik == nk - 1)
    def _write():
        l = l_sc[...]
        lb = l[:, :head_dim] if head_dim <= LANES else pltpu.repeat(l, head_dim // LANES, 1)
        rows = q_start + lax.broadcasted_iota(jnp.int32, (bq, head_dim), 0)
        live = (rows < n) & (lb > 0)
        o_ref[0, 0] = jnp.where(live, acc_sc[...] / jnp.where(live, lb, 1.0), 0.0).astype(o_ref.dtype)


def vision_flash_attention(q, k, v, n_valid, *, block_q: int = 512, block_k: int = 512, interpret=None):
    """q, k, v [B, H, N, D] (q NOT scaled), n_valid [B] int32 valid prefix per image -> [B, H, N, D] in q's dtype.
    Rows >= n_valid are zero; blocks past n_valid are skipped (no compute, no refetch)."""
    if interpret is None:
        interpret = os.environ.get("OPENEMBED_PALLAS_INTERPRET", "0") == "1"
    B, H, N, D = q.shape
    bq, bk = min(block_q, N), min(block_k, N)
    if N % bq or N % bk or bk % LANES:
        raise ValueError(f"N={N} must be divisible by block_q={bq} and block_k={bk} (block_k % 128 == 0)")
    nq, nk = N // bq, N // bk
    n_valid = jnp.asarray(n_valid, jnp.int32)

    def kv_index(b, h, iq, ik, n_ref):
        last = jnp.maximum((n_ref[b] + bk - 1) // bk - 1, 0)          # last key block holding a valid key
        return b, h, jnp.minimum(ik, last), 0

    kern = functools.partial(_kernel, bq=bq, bk=bk, nk=nk, scale=float(D) ** -0.5, head_dim=D)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(B, H, nq, nk),
        in_specs=[pl.BlockSpec((1, 1, bq, D), lambda b, h, iq, ik, n_ref: (b, h, iq, 0)),
                  pl.BlockSpec((1, 1, bk, D), kv_index),
                  pl.BlockSpec((1, 1, bk, D), kv_index)],
        out_specs=pl.BlockSpec((1, 1, bq, D), lambda b, h, iq, ik, n_ref: (b, h, iq, 0)),
        scratch_shapes=[pltpu.VMEM((bq, LANES), jnp.float32), pltpu.VMEM((bq, LANES), jnp.float32),
                        pltpu.VMEM((bq, D), jnp.float32)])
    return pl.pallas_call(
        kern, grid_spec=grid_spec, out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=pltpu.TPUCompilerParams(dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret)(n_valid, q, k, v)
