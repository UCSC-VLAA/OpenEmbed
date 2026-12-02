"""Flash attention for the vision tower with TWO HEADS PACKED PER 128 LANES (forward 2026-09-25, backward 2026-10-06).

Why a second kernel after models/vision_flash.py: that one is 1.38x faster than the dense einsum on the big buckets
but the model lost most of it around the kernel (a production trace): four [B, N, H, 64] <-> [B, H, N, 64] layout
transposes per layer and the rotary ops that could no longer fuse into the attention cost 0.5-1.0 s/step, and every
tile with a 64-wide minor dim (Q/K/V/O blocks, the accumulator) fills only half of the 128 lanes. Here head_dim 64
is handled by packing heads 2p and 2p+1 into one 128-lane row:

    q, k, v, o : [B, HP, N, 128]      HP = H / 2,  lanes [0, 64) = head 2p,  lanes [64, 128) = head 2p + 1

so every VMEM tile and DMA is lane-dense, and the layout is a free reshape of the projection's [B, N, H, 64] followed
by a major-dim transpose XLA can fold into the projection dot. Inside the kernel each head still gets its own
softmax: logits of head a = (q masked to the low lanes) @ k^T, of head b = (q masked to the high lanes) @ k^T, and
P_a @ (v masked low) + P_b @ (v masked high) lands directly in the packed output row. The MXU does the same work as
with head_dim zero-padded to 128 (contraction depth 64 cannot use the 128-deep MXU anyway); what changes is the
VPU / DMA side. Valid-prefix block skipping and the float32 online softmax are as in vision_flash.py.

    o = packed_flash_attention(q, k, v, n_valid)      # q NOT scaled; n_valid [B] int32 valid prefix per image
    pack_heads / unpack_heads convert [B, N, H, 64] <-> [B, H/2, N, 128] (for tests and the bench).

Backward (2026-10-06, for a tower with adapters): ``packed_flash_attention_vjp`` is the same forward under a
``jax.custom_vjp``. Its forward also writes each row's log-sum-exp per head (``lse`` [B, HP, 2, N, 128], lanes
equal); its backward is the FlashAttention-2 recipe in two Pallas kernels that never materialize the N x N
probabilities: one accumulates dK and dV over the query blocks of each key block, the other dQ over the key blocks
of each query block, both recomputing P = exp(S - lse) blockwise, with delta = rowsum(dO * O) per head. Before it,
the gradient path ran a dense float32 attention that JAX differentiated (``openembed.model_tpu._packed_attention_dense``):
16 x 4096 x 4096 float32 logits, probabilities, dP and dS per image and block, which made an adapted block cost
6-7x the forward kernel (memory bound). Gradients are exactly those of the kernel's forward (rows >= n_valid and keys
>= n_valid get zero). One v5p chip, 4096-patch images, bf16 (src/openembed/tools/vis_attn_bwd_bench.py, 2026-10-06):
forward + backward of 4 full images 15.7 ms dense vs 6.7 ms here (1 image 3.9 vs 1.2; 8 images 31.3 vs 13.3), the
same gradient error against a float32 reference (0.45% of its max, from the bf16 inputs).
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
HALF = 64
MASK_VALUE = -0.7 * float(jnp.finfo(jnp.float32).max)
_NT = (((1,), (1,)), ((), ()))          # a @ b^T
_PREC = lax.Precision.DEFAULT           # one pass of the matrix unit in every kernel matmul, whatever the ambient
                                        # jax_default_matmul_precision (the trainer sets "float32" = HIGHEST globally;
                                        # a custom_vjp's backward is traced outside the model's bfloat16 block, and
                                        # Mosaic refuses bf16 operands at fp32 contract precision: "Bad lhs type")
# Backward block sizes and scoped VMEM (2026-10-06): 1024 x 1024 blocks with a 64 MiB scoped-VMEM limit were the fastest
# on a v5p chip in isolation, but inside the training step (the tower's gradient runs in a loop over image groups) the
# TPU compiler aborted in its memory-bound loop optimizer ("Check failed: chunks.HasValues()", libtpu of JAX 0.5.3),
# so the defaults stay within the compiler's default scoped VMEM: 512 x 512 blocks (eight 1 MiB float32 tiles) and no
# explicit limit, 8-15% slower than 1024 x 1024 in isolation. ``vmem_limit_bytes`` is a parameter for experiments.


def pack_heads(x):
    """[B, N, H, 64] -> [B, H/2, N, 128] (heads 2p, 2p+1 side by side in the lanes)."""
    B, N, H, D = x.shape
    assert D == HALF and H % 2 == 0, x.shape
    return jnp.transpose(x.reshape(B, N, H // 2, LANES), (0, 2, 1, 3))


def unpack_heads(x):
    """[B, H/2, N, 128] -> [B, N, H, 64]."""
    B, HP, N, L = x.shape
    assert L == LANES, x.shape
    return jnp.transpose(x, (0, 2, 1, 3)).reshape(B, N, 2 * HP, HALF)


def reference(q, k, v, n_valid):
    """float32 dense attention on packed inputs (per head), rows >= n zero. Returns [B, HP, N, 128]."""
    qu, ku, vu = (unpack_heads(t.astype(jnp.float32)) for t in (q, k, v))               # [B, N, H, 64]
    B, N, H, D = qu.shape
    s = jnp.einsum("bqhd,bkhd->bhqk", qu, ku, precision=lax.Precision.HIGHEST) * D ** -0.5
    kmask = jnp.arange(N)[None, :] < n_valid[:, None]
    s = jnp.where(kmask[:, None, None, :], s, MASK_VALUE)
    o = jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(s, axis=-1), vu, precision=lax.Precision.HIGHEST)
    o = jnp.where(kmask[:, :, None, None], o, 0.0)
    return pack_heads(o)


def _interpret(flag):
    return os.environ.get("OPENEMBED_PALLAS_INTERPRET", "0") == "1" if flag is None else bool(flag)


def _blocks(N, block_q, block_k):
    bq, bk = min(block_q, N), min(block_k, N)
    if N % bq or N % bk or bk % LANES:
        raise ValueError(f"N={N} must be divisible by block_q={bq} and block_k={bk} (block_k % 128 == 0)")
    return bq, bk


def _lo(rows):
    return lax.broadcasted_iota(jnp.int32, (rows, LANES), 1) < HALF


# ------------------------------------------------------------------------------------------------------- forward

def _kernel(n_ref, q_ref, k_ref, v_ref, o_ref, *rest, bq, bk, nk, scale, with_lse):
    if with_lse:
        lse_ref, o32_ref, ma_sc, la_sc, mb_sc, lb_sc, acc_sc = rest
    else:
        ma_sc, la_sc, mb_sc, lb_sc, acc_sc = rest
    b, iq, ik = pl.program_id(0), pl.program_id(2), pl.program_id(3)
    n = n_ref[b]
    q_start = iq * bq
    k_start = ik * bk

    @pl.when(ik == 0)
    def _init():
        ma_sc[...] = jnp.full(ma_sc.shape, -jnp.inf, jnp.float32)
        mb_sc[...] = jnp.full(mb_sc.shape, -jnp.inf, jnp.float32)
        la_sc[...] = jnp.zeros(la_sc.shape, jnp.float32)
        lb_sc[...] = jnp.zeros(lb_sc.shape, jnp.float32)
        acc_sc[...] = jnp.zeros(acc_sc.shape, jnp.float32)

    @pl.when((k_start < n) & (q_start < n))
    def _compute():
        qb = q_ref[0, 0]                                                                # [bq, 128]
        kb = k_ref[0, 0]                                                                # [bk, 128]
        vb = v_ref[0, 0]                                                                # [bk, 128]
        lo_q = _lo(bq)
        lo_k = _lo(bk)
        zq = jnp.zeros_like(qb)
        zv = jnp.zeros_like(vb)
        s_a = lax.dot_general(jnp.where(lo_q, qb, zq), kb, _NT, preferred_element_type=jnp.float32, precision=_PREC) * scale
        s_b = lax.dot_general(jnp.where(lo_q, zq, qb), kb, _NT, preferred_element_type=jnp.float32, precision=_PREC) * scale
        kidx = k_start + lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
        live_k = kidx < n
        s_a = jnp.where(live_k, s_a, MASK_VALUE)
        s_b = jnp.where(live_k, s_b, MASK_VALUE)

        def online(s, m_sc, l_sc):
            m_prev = m_sc[...]                                                          # [bq, 128] lanes equal
            m_next = jnp.maximum(m_prev, jnp.max(s, axis=1)[:, None])
            p = jnp.exp(s - pltpu.repeat(m_next, bk // LANES, 1))                       # [bq, bk]
            alpha = jnp.exp(m_prev - m_next)                                            # [bq, 128]
            l_sc[...] = alpha * l_sc[...] + jnp.sum(p, axis=1)[:, None]
            m_sc[...] = m_next
            return p, alpha

        p_a, alpha_a = online(s_a, ma_sc, la_sc)
        p_b, alpha_b = online(s_b, mb_sc, lb_sc)
        pv_dims = (((1,), (0,)), ((), ()))
        pv = lax.dot_general(p_a.astype(vb.dtype), jnp.where(lo_k, vb, zv), pv_dims,
                             preferred_element_type=jnp.float32, precision=_PREC)                        # [bq, 128], lanes < 64 live
        pv = pv + lax.dot_general(p_b.astype(vb.dtype), jnp.where(lo_k, zv, vb), pv_dims,
                                  preferred_element_type=jnp.float32, precision=_PREC)                   # lanes >= 64 live
        acc_sc[...] = acc_sc[...] * jnp.where(lo_q, alpha_a, alpha_b) + pv

    @pl.when(ik == nk - 1)
    def _write():
        lo_q = _lo(bq)
        l = jnp.where(lo_q, la_sc[...], lb_sc[...])
        rows = q_start + lax.broadcasted_iota(jnp.int32, (bq, LANES), 0)
        live = (rows < n) & (l > 0)
        out = jnp.where(live, acc_sc[...] / jnp.where(live, l, 1.0), 0.0)
        o_ref[0, 0] = out.astype(o_ref.dtype)
        if with_lse:                                   # per head, lanes equal (m and l scratches are lane-equal)
            o32_ref[0, 0] = out                        # float32 copy of the output for the backward's delta
            for j, (m_sc, l_sc) in enumerate(((ma_sc, la_sc), (mb_sc, lb_sc))):
                lv = (rows < n) & (l_sc[...] > 0)
                lse_ref[0, 0, j] = jnp.where(lv, m_sc[...] + jnp.log(jnp.where(lv, l_sc[...], 1.0)), 0.0)


def _forward(q, k, v, n_valid, block_q, block_k, interpret, with_lse):
    B, HP, N, L = q.shape
    if L != LANES:
        raise ValueError(f"packed heads need a 128-lane last dim, got {q.shape}")
    bq, bk = _blocks(N, block_q, block_k)
    nq, nk = N // bq, N // bk
    n_valid = jnp.asarray(n_valid, jnp.int32)

    def kv_index(b, h, iq, ik, n_ref):
        last = jnp.maximum((n_ref[b] + bk - 1) // bk - 1, 0)          # last key block holding a valid key
        return b, h, jnp.minimum(ik, last), 0

    kern = functools.partial(_kernel, bq=bq, bk=bk, nk=nk, scale=float(HALF) ** -0.5, with_lse=with_lse)
    q_spec = pl.BlockSpec((1, 1, bq, LANES), lambda b, h, iq, ik, n_ref: (b, h, iq, 0))
    out_specs = [q_spec]
    out_shape = [jax.ShapeDtypeStruct(q.shape, q.dtype)]
    if with_lse:
        out_specs.append(pl.BlockSpec((1, 1, 2, bq, LANES), lambda b, h, iq, ik, n_ref: (b, h, 0, iq, 0)))
        out_shape.append(jax.ShapeDtypeStruct((B, HP, 2, N, LANES), jnp.float32))
        out_specs.append(q_spec)
        out_shape.append(jax.ShapeDtypeStruct(q.shape, jnp.float32))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(B, HP, nq, nk),
        in_specs=[q_spec,
                  pl.BlockSpec((1, 1, bk, LANES), kv_index),
                  pl.BlockSpec((1, 1, bk, LANES), kv_index)],
        out_specs=out_specs,
        scratch_shapes=[pltpu.VMEM((bq, LANES), jnp.float32) for _ in range(5)])
    out = pl.pallas_call(
        kern, grid_spec=grid_spec, out_shape=out_shape,
        compiler_params=pltpu.TPUCompilerParams(dimension_semantics=("parallel", "parallel", "parallel", "arbitrary")),
        interpret=interpret)(n_valid, q, k, v)
    return tuple(out) if with_lse else out[0]


def packed_flash_attention(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512, interpret=None):
    """q, k, v [B, HP, N, 128] packed heads (q NOT scaled), n_valid [B] int32 -> [B, HP, N, 128] in q's dtype.
    Rows >= n_valid are zero; key/query blocks past n_valid are neither computed nor re-fetched."""
    return _forward(q, k, v, n_valid, block_q, block_k, _interpret(interpret), with_lse=False)


def packed_flash_attention_with_lse(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512, interpret=None,
                                    return_o32: bool = False):
    """As :func:`packed_flash_attention`, also returning ``lse`` float32 [B, HP, 2, N, 128]: per row, the
    log-sum-exp of the scaled, masked logits of head 2p (index 0) and head 2p+1 (index 1), equal across the lanes,
    0 on rows >= n_valid. ``return_o32``: a third output, the float32 output before the cast to q's dtype (the
    backward's delta = rowsum(dO * O) is formed from it; with the bf16 output the gradients of the first blocks of a
    24-block tower drifted far from the dense path's, 2026-10-06)."""
    o, lse, o32 = _forward(q, k, v, n_valid, block_q, block_k, _interpret(interpret), with_lse=True)
    return (o, lse, o32) if return_o32 else (o, lse)


# ------------------------------------------------------------------------------------------------------ backward

def _probs_and_ds(qb, kb, vb, ob, dob, lse_a, lse_b, n, q_start, k_start, bq, bk, scale):
    """Blockwise P and dS of both packed heads (float32 [bq, bk] each), zero on dead rows and keys."""
    lo_q = _lo(bq)
    zq = jnp.zeros_like(qb)
    zdo = jnp.zeros_like(dob)
    q_lo, q_hi = jnp.where(lo_q, qb, zq), jnp.where(lo_q, zq, qb)
    do_lo, do_hi = jnp.where(lo_q, dob, zdo), jnp.where(lo_q, zdo, dob)
    s_a = lax.dot_general(q_lo, kb, _NT, preferred_element_type=jnp.float32, precision=_PREC) * scale
    s_b = lax.dot_general(q_hi, kb, _NT, preferred_element_type=jnp.float32, precision=_PREC) * scale
    kidx = k_start + lax.broadcasted_iota(jnp.int32, (bq, bk), 1)
    qidx = q_start + lax.broadcasted_iota(jnp.int32, (bq, bk), 0)
    live = (kidx < n) & (qidx < n)
    rep = lambda t: pltpu.repeat(t, bk // LANES, 1)                                     # [bq, 128] -> [bq, bk]
    p_a = jnp.where(live, jnp.exp(s_a - rep(lse_a)), 0.0)
    p_b = jnp.where(live, jnp.exp(s_b - rep(lse_b)), 0.0)
    of = ob.astype(jnp.float32)
    d_a = jnp.sum(do_lo.astype(jnp.float32) * of, axis=1)[:, None] + jnp.zeros((bq, LANES), jnp.float32)
    d_b = jnp.sum(do_hi.astype(jnp.float32) * of, axis=1)[:, None] + jnp.zeros((bq, LANES), jnp.float32)
    dp_a = lax.dot_general(do_lo, vb, _NT, preferred_element_type=jnp.float32, precision=_PREC)          # [bq, bk]
    dp_b = lax.dot_general(do_hi, vb, _NT, preferred_element_type=jnp.float32, precision=_PREC)
    ds_a = p_a * (dp_a - rep(d_a))
    ds_b = p_b * (dp_b - rep(d_b))
    return p_a, p_b, ds_a, ds_b, q_lo, q_hi, do_lo, do_hi


def _bwd_dkv_kernel(n_ref, q_ref, k_ref, v_ref, o_ref, do_ref, lse_ref, dk_ref, dv_ref, dk_sc, dv_sc,
                    *, bq, bk, nq, scale):
    b, ik, iq = pl.program_id(0), pl.program_id(2), pl.program_id(3)
    n = n_ref[b]
    q_start = iq * bq
    k_start = ik * bk

    @pl.when(iq == 0)
    def _init():
        dk_sc[...] = jnp.zeros(dk_sc.shape, jnp.float32)
        dv_sc[...] = jnp.zeros(dv_sc.shape, jnp.float32)

    @pl.when((k_start < n) & (q_start < n))
    def _compute():
        qb, kb, vb, ob, dob = q_ref[0, 0], k_ref[0, 0], v_ref[0, 0], o_ref[0, 0], do_ref[0, 0]
        p_a, p_b, ds_a, ds_b, q_lo, q_hi, do_lo, do_hi = _probs_and_ds(
            qb, kb, vb, ob, dob, lse_ref[0, 0, 0], lse_ref[0, 0, 1], n, q_start, k_start, bq, bk, scale)
        cdt = dob.dtype
        dv_sc[...] += (lax.dot(p_a.T.astype(cdt), do_lo, preferred_element_type=jnp.float32, precision=_PREC)
                       + lax.dot(p_b.T.astype(cdt), do_hi, preferred_element_type=jnp.float32, precision=_PREC))
        dk_sc[...] += (lax.dot(ds_a.T.astype(cdt), q_lo, preferred_element_type=jnp.float32, precision=_PREC)
                       + lax.dot(ds_b.T.astype(cdt), q_hi, preferred_element_type=jnp.float32, precision=_PREC)) * scale

    @pl.when(iq == nq - 1)
    def _write():
        dk_ref[0, 0] = dk_sc[...].astype(dk_ref.dtype)
        dv_ref[0, 0] = dv_sc[...].astype(dv_ref.dtype)


def _bwd_dq_kernel(n_ref, q_ref, k_ref, v_ref, o_ref, do_ref, lse_ref, dq_ref, dq_sc, *, bq, bk, nk, scale):
    b, iq, ik = pl.program_id(0), pl.program_id(2), pl.program_id(3)
    n = n_ref[b]
    q_start = iq * bq
    k_start = ik * bk

    @pl.when(ik == 0)
    def _init():
        dq_sc[...] = jnp.zeros(dq_sc.shape, jnp.float32)

    @pl.when((k_start < n) & (q_start < n))
    def _compute():
        qb, kb, vb, ob, dob = q_ref[0, 0], k_ref[0, 0], v_ref[0, 0], o_ref[0, 0], do_ref[0, 0]
        p_a, p_b, ds_a, ds_b, q_lo, q_hi, do_lo, do_hi = _probs_and_ds(
            qb, kb, vb, ob, dob, lse_ref[0, 0, 0], lse_ref[0, 0, 1], n, q_start, k_start, bq, bk, scale)
        lo_k = _lo(bk)
        zk = jnp.zeros_like(kb)
        cdt = kb.dtype
        dq_sc[...] += (lax.dot(ds_a.astype(cdt), jnp.where(lo_k, kb, zk), preferred_element_type=jnp.float32, precision=_PREC)
                       + lax.dot(ds_b.astype(cdt), jnp.where(lo_k, zk, kb), preferred_element_type=jnp.float32, precision=_PREC)) * scale

    @pl.when(ik == nk - 1)
    def _write():
        dq_ref[0, 0] = dq_sc[...].astype(dq_ref.dtype)


def packed_flash_attention_backward(q, k, v, n_valid, o, lse, do, *, block_q: int = 512, block_k: int = 512,
                                    vmem_limit_bytes=None, interpret=None):
    """dq, dk, dv (in q's / k's / v's dtype) of ``<do, packed_flash_attention(q, k, v, n_valid)>`` from the forward's
    output ``o`` (preferably its float32 form, ``return_o32``) and ``lse`` (:func:`packed_flash_attention_with_lse`).
    Two Pallas kernels: dK/dV over the query blocks of each key block, dQ over the key blocks of each query block;
    P is recomputed blockwise and delta = rowsum(dO * O) per head."""
    interpret = _interpret(interpret)
    B, HP, N, L = q.shape
    if L != LANES or lse.shape != (B, HP, 2, N, LANES):
        raise ValueError(f"packed heads need a 128-lane last dim and lse [B, HP, 2, N, 128], got {q.shape} {lse.shape}")
    bq, bk = _blocks(N, block_q, block_k)
    nq, nk = N // bq, N // bk
    n_valid = jnp.asarray(n_valid, jnp.int32)
    scale = float(HALF) ** -0.5
    sem = ("parallel", "parallel", "parallel", "arbitrary")
    params = (pltpu.TPUCompilerParams(dimension_semantics=sem, vmem_limit_bytes=int(vmem_limit_bytes))
              if vmem_limit_bytes else pltpu.TPUCompilerParams(dimension_semantics=sem))

    def last_block(n_ref, b, size):
        return jnp.maximum((n_ref[b] + size - 1) // size - 1, 0)

    # dK, dV: grid (B, HP, key block, query block); query-side blocks past n_valid are not re-fetched
    def q_index_kv(b, h, ik, iq, n_ref):
        return b, h, jnp.minimum(iq, last_block(n_ref, b, bq)), 0

    def lse_index_kv(b, h, ik, iq, n_ref):
        return b, h, 0, jnp.minimum(iq, last_block(n_ref, b, bq)), 0

    def k_index_kv(b, h, ik, iq, n_ref):
        return b, h, ik, 0

    kv_grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(B, HP, nk, nq),
        in_specs=[pl.BlockSpec((1, 1, bq, LANES), q_index_kv),
                  pl.BlockSpec((1, 1, bk, LANES), k_index_kv),
                  pl.BlockSpec((1, 1, bk, LANES), k_index_kv),
                  pl.BlockSpec((1, 1, bq, LANES), q_index_kv),
                  pl.BlockSpec((1, 1, bq, LANES), q_index_kv),
                  pl.BlockSpec((1, 1, 2, bq, LANES), lse_index_kv)],
        out_specs=[pl.BlockSpec((1, 1, bk, LANES), k_index_kv), pl.BlockSpec((1, 1, bk, LANES), k_index_kv)],
        scratch_shapes=[pltpu.VMEM((bk, LANES), jnp.float32) for _ in range(2)])
    dk, dv = pl.pallas_call(
        functools.partial(_bwd_dkv_kernel, bq=bq, bk=bk, nq=nq, scale=scale), grid_spec=kv_grid,
        out_shape=[jax.ShapeDtypeStruct(k.shape, k.dtype), jax.ShapeDtypeStruct(v.shape, v.dtype)],
        compiler_params=params, interpret=interpret)(n_valid, q, k, v, o, do, lse)

    # dQ: grid (B, HP, query block, key block); key blocks past n_valid are not re-fetched
    def q_index_q(b, h, iq, ik, n_ref):
        return b, h, iq, 0

    def lse_index_q(b, h, iq, ik, n_ref):
        return b, h, 0, iq, 0

    def k_index_q(b, h, iq, ik, n_ref):
        return b, h, jnp.minimum(ik, last_block(n_ref, b, bk)), 0

    q_grid = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1, grid=(B, HP, nq, nk),
        in_specs=[pl.BlockSpec((1, 1, bq, LANES), q_index_q),
                  pl.BlockSpec((1, 1, bk, LANES), k_index_q),
                  pl.BlockSpec((1, 1, bk, LANES), k_index_q),
                  pl.BlockSpec((1, 1, bq, LANES), q_index_q),
                  pl.BlockSpec((1, 1, bq, LANES), q_index_q),
                  pl.BlockSpec((1, 1, 2, bq, LANES), lse_index_q)],
        out_specs=pl.BlockSpec((1, 1, bq, LANES), q_index_q),
        scratch_shapes=[pltpu.VMEM((bq, LANES), jnp.float32)])
    dq = pl.pallas_call(
        functools.partial(_bwd_dq_kernel, bq=bq, bk=bk, nk=nk, scale=scale), grid_spec=q_grid,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        compiler_params=params, interpret=interpret)(n_valid, q, k, v, o, do, lse)
    return dq, dk, dv


# ---------------------------------------------------------------------------------------------------- custom_vjp

@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8, 9))
def _pfa(q, k, v, n_valid, block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret):
    return _forward(q, k, v, n_valid, block_q, block_k, interpret, with_lse=False)


def _pfa_fwd(q, k, v, n_valid, block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret):
    o, lse, o32 = _forward(q, k, v, n_valid, block_q, block_k, interpret, with_lse=True)
    return o, (q, k, v, n_valid, o32, lse)


def _pfa_bwd(block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret, res, do):
    q, k, v, n_valid, o, lse = res
    dq, dk, dv = packed_flash_attention_backward(q, k, v, n_valid, o, lse, do.astype(o.dtype), block_q=bwd_block_q,
                                                 block_k=bwd_block_k, vmem_limit_bytes=bwd_vmem, interpret=interpret)
    return dq, dk, dv, jnp.zeros(n_valid.shape, jax.dtypes.float0)


_pfa.defvjp(_pfa_fwd, _pfa_bwd)


def packed_flash_attention_vjp(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512,
                               bwd_block_q: int = 512, bwd_block_k: int = 512, bwd_vmem_limit_bytes=None,
                               interpret=None):
    """:func:`packed_flash_attention` with a backward (``jax.custom_vjp``): the forward kernel also writes the
    per-row log-sum-exp, and the backward runs :func:`packed_flash_attention_backward`. ``n_valid`` carries no
    gradient. Use this in the gradient path of a tower with adapters; the frozen forward keeps the plain kernel."""
    return _pfa(q, k, v, jnp.asarray(n_valid, jnp.int32), int(block_q), int(block_k), int(bwd_block_q),
                int(bwd_block_k), int(bwd_vmem_limit_bytes) if bwd_vmem_limit_bytes else None, _interpret(interpret))
