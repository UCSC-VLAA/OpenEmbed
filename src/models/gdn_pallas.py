"""Fused chunk kernel for the segment-aware gated delta rule (Qwen3.5 GDN) -- the math, then the TPU kernel.

WHY (a production trace, src/openembed/tools/xplane_ops.py): ``gdr_packed_chunked`` is ~31% of device time in every
production geometry while doing ~2% of the FLOPs. 52-56% of that is its "parallel" part ([B, H, N, C, C] float32
masks, decays, cumsums, transposes and pads round-tripping HBM), 36-41% the chunk ``lax.scan`` (tiny batched
[32x128]@[128x128] float32 dots at ~27 us each) and 7-8% the ``triangular_solve`` custom call. A fused kernel does
the whole chunk in VMEM: one pass over the chunks of a (bin, head) row, the state S resident across chunks.

This module first states the per-chunk math as plain JAX (``chunk_math``, ``gdr_chunk_reference``), written the
way the kernel computes it, so the kernel can be checked against it and it against ``gdr_packed_chunked``:
  * decays by SAME-SIGN sums (g <= 0): Gm = (tril(incl) * g) @ triu(strict) -- a matmul, no G_i - G_j cancellation,
    the property ``gdr_packed_chunked`` protects with its reverse cumsum;
  * the unit-lower solve by a BLOCKED INVERSE: 16x16 diagonal blocks by forward substitution, merged by matmuls
    (stable: 'trtri' 3.7e-8 vs float64, same as trsm).
Notation and derivation: ``gated_delta_rule.gdr_packed_chunked``.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax

LEAF = 16          # diagonal block size of the blocked unit-lower inverse
# Benchmark-only switches read at TRACE time (wrong results when set): which part of a chunk costs what.
#   GDN_DEBUG=skip_inverse  -> X = I;  skip_state -> no state products;  skip_masks -> D = 1 on the lower triangle
import os as _os
_DEBUG = set(filter(None, _os.environ.get("GDN_DEBUG", "").split(",")))
# 0 = exact blocked inverse at the kernel precision; n > 0 = bf16 blocked inverse + n Newton steps (trace-time env)
_INV_NEWTON = int(_os.environ.get("GDN_INV_NEWTON", "0"))


def _dot(a, b, precision):
    return jnp.matmul(a, b, precision=precision)


def unit_lower_inverse(N_strict, precision=lax.Precision.HIGHEST, leaf: int = LEAF):
    """Inverse of A = I + N (N strictly lower triangular, [..., C, C], C a power-of-two multiple of ``leaf``).

    Leaves: forward substitution on each leaf x leaf diagonal block (rows of the inverse of a unit-lower matrix:
    X_i = e_i - sum_{j<i} N_ij X_j). Merge: inv([[A11, 0], [A21, A22]]) = [[X11, 0], [-X22 A21 X11, X22]]."""
    C = N_strict.shape[-1]
    if C % leaf or (C // leaf) & (C // leaf - 1):
        raise ValueError(f"C={C} must be a power-of-two multiple of {leaf}")
    batch = N_strict.shape[:-2]
    nb = C // leaf
    # leaf inverses, all diagonal blocks at once: [..., nb, leaf, leaf]
    blocks = jnp.stack([N_strict[..., i * leaf:(i + 1) * leaf, i * leaf:(i + 1) * leaf] for i in range(nb)], axis=-3)
    eye = jnp.eye(leaf, dtype=N_strict.dtype)
    X = jnp.broadcast_to(eye, blocks.shape)
    for i in range(1, leaf):                             # row i depends on rows < i (already final)
        row = eye[i] - jnp.einsum("...j,...jk->...k", blocks[..., i, :i], X[..., :i, :],
                                  precision=precision)
        X = X.at[..., i, :].set(row)
    inv = [X[..., b, :, :] for b in range(nb)]           # list of [..., leaf, leaf]
    size = leaf
    while len(inv) > 1:
        merged = []
        for p in range(0, len(inv), 2):
            lo = (p // 2) * 2 * size                     # top-left corner of this 2size x 2size block
            A21 = N_strict[..., lo + size:lo + 2 * size, lo:lo + size]
            X11, X22 = inv[p], inv[p + 1]
            X21 = -_dot(_dot(X22, A21, precision), X11, precision)
            top = jnp.concatenate([X11, jnp.zeros(batch + (size, size), N_strict.dtype)], axis=-1)
            bot = jnp.concatenate([X21, X22], axis=-1)
            merged.append(jnp.concatenate([top, bot], axis=-2))
        inv = merged
        size *= 2
    return inv[0]


def chunk_math(Q, K, V, G, Bt, s, s_prev, S, precision=lax.Precision.HIGHEST):
    """ONE chunk of ONE (bin, head) row: Q/K [C, dk] (l2-normalized, Q scaled), V [C, dv], G/Bt [C] (g <= 0, beta),
    s [C] run ids (0 = dead), s_prev = run id of the token before the chunk (-1 at a row start), S [dk, dv] carried.
    Returns (O [C, dv], S_next [dk, dv]) -- identical math to one step of ``gdr_packed_chunked``."""
    C = Q.shape[0]
    dt = Q.dtype
    ii = lax.broadcasted_iota(jnp.int32, (C, C), 0)
    jj = lax.broadcasted_iota(jnp.int32, (C, C), 1)
    low = ii >= jj
    slow = ii > jj
    same = s[:, None] == s[None, :]
    c = (s == s_prev).astype(dt)                         # continues the carried document
    e = (s == s[C - 1]).astype(dt)                       # belongs to the chunk's last document
    # Gm[i, j] = sum_{j < t <= i} g_t (0 on / above the diagonal): same-sign sum as a matmul,
    # (tril_incl * g)[i, t] @ strict_lower[t, j] = sum_t g_t [t <= i] [t > j]
    Gm = _dot(jnp.where(low, G[None, :], 0), slow.astype(dt), precision)
    cs = jnp.sum(jnp.where(low, G[None, :], 0), axis=-1)  # cs_i = sum_{t <= i} g_t
    D = jnp.where(low & same, jnp.exp(Gm), 0)
    ecum_c = jnp.exp(cs) * c
    eend = jnp.exp(Gm[C - 1, :])                          # sum_{j < t <= C-1} g_t
    Kb = K * Bt[:, None]
    Vb = V * Bt[:, None]
    A_strict = jnp.where(slow, _dot(Kb, K.T, precision) * D, 0)
    Ainv = unit_lower_inverse(A_strict, precision)
    W = _dot(Ainv, Vb, precision)
    U = _dot(Ainv, Kb * ecum_c[:, None], precision)
    QKD = _dot(Q, K.T, precision) * D
    Delta = W - _dot(U, S, precision)
    O = _dot(Q * ecum_c[:, None], S, precision) + _dot(QKD, Delta, precision)
    S_next = S * ecum_c[C - 1] + _dot((K * (e * eend)[:, None]).T, Delta, precision)
    return O, S_next


def gdr_core_reference(q, k, v, g, beta, run, chunk_size: int = 64, precision=lax.Precision.HIGHEST):
    """The chunk recurrence on PREPPED inputs (after ``_prep``; L a multiple of chunk_size): what the kernels compute.
    run [B, L] (0 = dead). Returns [B, L, H, dv] (dead tokens not masked)."""
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    N = L // C

    def row(qh, kh, vh, gh, bh, rh):
        def step(carry, n):
            S, s_prev = carry
            sl = lambda t: lax.dynamic_slice_in_dim(t, n * C, C, axis=0)
            s = sl(rh)
            O, S = chunk_math(sl(qh), sl(kh), sl(vh), sl(gh), sl(bh), s, s_prev, S, precision)
            return (S, s[C - 1]), O
        _, O = lax.scan(step, (jnp.zeros((dk, dv), q.dtype), jnp.asarray(-1, rh.dtype)), jnp.arange(N))
        return O.reshape(N * C, dv)

    per_head = jax.vmap(row, in_axes=(1, 1, 1, 1, 1, None), out_axes=1)
    return jax.vmap(per_head, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0)(q, k, v, g, beta, run)


def gdr_chunk_reference(q, k, v, g, beta, seg, chunk_size: int = 64, use_qk_l2norm: bool = True,
                        precision=lax.Precision.HIGHEST):
    """``gdr_packed_chunked`` recomputed chunk by chunk with ``chunk_math`` (the kernel's formulation).
    Same inputs / output: q, k [B, L, H, dk], v [B, L, H, dv], g, beta [B, L, H], seg [B, L] -> [B, L, H, dv]."""
    from models.gated_delta_rule import _pad_time, _prep
    q, k, v, g, beta, run, live, _start, dtype = _prep(q, k, v, g, beta, seg, use_qk_l2norm)
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    N = -(-L // C)
    pad = N * C - L
    q, k, v, g, beta = (_pad_time(t, pad) for t in (q, k, v, g, beta))
    run = _pad_time(run, pad, 0)

    def row(qh, kh, vh, gh, bh, rh):                     # one (bin, head): [L', d] / [L']
        def step(carry, n):
            S, s_prev = carry
            sl = lambda t: lax.dynamic_slice_in_dim(t, n * C, C, axis=0)
            s = sl(rh)
            O, S = chunk_math(sl(qh), sl(kh), sl(vh), sl(gh), sl(bh), s, s_prev, S, precision)
            return (S, s[C - 1]), O
        S0 = jnp.zeros((dk, dv), dtype)
        _, O = lax.scan(step, (S0, jnp.asarray(-1, rh.dtype)), jnp.arange(N))
        return O.reshape(N * C, dv)

    per_head = jax.vmap(row, in_axes=(1, 1, 1, 1, 1, None), out_axes=1)          # over H
    out = jax.vmap(per_head, in_axes=(0, 0, 0, 0, 0, 0), out_axes=0)(q, k, v, g, beta, run)   # over B
    out = out[:, :L]
    return jnp.where(live[:, :, None, None], out, 0)


# ======================================================================================================================
# kernel helpers (layout-friendly blocked inverse)
# ======================================================================================================================
BF16X3 = "bf16x3"   # kernel "precision": float32 operands split into bf16 hi + lo, three one-pass bf16 matmuls


def _pmm(a, b, precision, dims=None):
    """Every matmul of the kernels. ``precision`` is a lax.Precision (HIGHEST = float32 via six bf16 passes on the
    MXU, DEFAULT = one bf16 pass) or ``BF16X3``: a = a_hi + a_lo, b = b_hi + b_lo in bf16, result a_hi b_hi + a_hi b_lo +
    a_lo b_hi with float32 accumulation -- ~16 mantissa bits (the dropped a_lo b_lo is ~2^-16 relative) at half the
    passes of HIGHEST. Mosaic has no Precision.HIGH, hence the explicit split."""
    dims = dims or (((a.ndim - 1,), (0,)), ((), ()))
    if isinstance(precision, str):
        if precision != BF16X3:
            raise ValueError(f"kernel precision {precision!r}")
        a_hi = a.astype(jnp.bfloat16)
        b_hi = b.astype(jnp.bfloat16)
        a_lo = (a - a_hi.astype(a.dtype)).astype(jnp.bfloat16)
        b_lo = (b - b_hi.astype(b.dtype)).astype(jnp.bfloat16)
        dg = lambda x, y: lax.dot_general(x, y, dims, precision=lax.Precision.DEFAULT,
                                          preferred_element_type=jnp.float32)
        return (dg(a_hi, b_hi) + (dg(a_hi, b_lo) + dg(a_lo, b_hi))).astype(a.dtype)
    return lax.dot_general(a, b, dims, precision=precision, preferred_element_type=a.dtype)


def _leaf_inverse_rows(N, leaf: int, precision):
    """Block-diagonal leaf inverses of I + N (N strictly lower, [C, C]) by forward substitution, all leaves at once:
    row r = b*leaf + i of the inverse is e_r - N_bd[r, :] @ X (N_bd = N restricted to the diagonal leaf blocks)."""
    C = N.shape[0]
    ii = lax.broadcasted_iota(jnp.int32, (C, C), 0)
    jj = lax.broadcasted_iota(jnp.int32, (C, C), 1)
    Nbd = jnp.where((ii // leaf) == (jj // leaf), N, 0)
    X = jnp.where(ii == jj, 1.0, 0.0).astype(N.dtype)
    for i in range(1, leaf):                                   # rows i, leaf+i, 2 leaf+i, ... of every leaf
        rows = (ii % leaf) == i                                 # [C, C] mask of the rows being finalised
        upd = jnp.where(ii == jj, 1.0, 0.0).astype(N.dtype) - _pmm(Nbd, X, precision)
        X = jnp.where(rows, upd, X)
    return X


def _merge_inverse(N, X, leaf: int, precision):
    """Merge block-diagonal leaf inverses X of I + N into the full inverse: at level size s, every 2s x 2s diagonal
    block gets its lower-left s x s block  -X22 A21 X11  (A21 = N's block there)."""
    C = N.shape[0]
    ii = lax.broadcasted_iota(jnp.int32, (C, C), 0)
    jj = lax.broadcasted_iota(jnp.int32, (C, C), 1)
    s = leaf
    while s < C:
        blk = (ii // (2 * s)) == (jj // (2 * s))
        lower_left = blk & ((ii % (2 * s)) >= s) & ((jj % (2 * s)) < s)
        diag = blk & ~lower_left & ~(((ii % (2 * s)) < s) & ((jj % (2 * s)) >= s))
        Xd = jnp.where(diag, X, 0)                              # the current inverse restricted to its blocks
        A21 = jnp.where(lower_left, N, 0)
        X21 = -_pmm(_pmm(Xd, A21, precision), Xd, precision)
        X = jnp.where(lower_left, X21, Xd)
        s *= 2
    return X


# ======================================================================================================================
# backward math of one chunk (what the backward kernel computes), checked against jax.vjp(chunk_math)
# ======================================================================================================================
def chunk_bwd_math(Q, K, V, G, Bt, s, s_prev, S, dO, dS_next, precision=lax.Precision.HIGHEST):
    """Cotangents of ``chunk_math`` for one chunk: given dO [C, dv] and dS_next [dk, dv] (the gradient flowing into
    the state after this chunk) -> (dQ, dK, dV, dG, dBt, dS). Recomputes the chunk's forward intermediates.

    Forward (chunk_math):  Gm = (L*g) @ SL,  cs = rowsum(L*g),  D = [low & same] exp(Gm),  ecum_c = c exp(cs),
    eend = exp(tail) (tail_j = sum_{t>j} g_t),  Kb = b K,  Vb = b V,  N = SL * (Kb K^T) * D,  X = (I+N)^-1,
    W = X Vb,  U = X (Kb ecum_c),  QKD = (Q K^T) * D,  Delta = W - U S,  O = (Q ecum_c) S + QKD Delta,
    S' = cend S + Ke^T Delta  with Ke = K (e eend), cend = ecum_c[C-1]."""
    C = Q.shape[0]
    dt = Q.dtype
    mm = lambda a, b: jnp.matmul(a, b, precision=precision)
    ii = lax.broadcasted_iota(jnp.int32, (C, C), 0)
    jj = lax.broadcasted_iota(jnp.int32, (C, C), 1)
    low, slow = ii >= jj, ii > jj
    same = s[:, None] == s[None, :]
    c = (s == s_prev).astype(dt)
    e = (s == s[C - 1]).astype(dt)
    gl = jnp.where(low, G[None, :], 0)
    Gm = mm(gl, slow.astype(dt))
    cs = jnp.sum(gl, axis=-1)
    tail = jnp.sum(jnp.where(jj > ii, G[None, :], 0), axis=-1)
    Dm = low & same
    D = jnp.where(Dm, jnp.exp(Gm), 0)
    ecum_c = jnp.exp(cs) * c
    eend = jnp.exp(tail)
    Kb, Vb = K * Bt[:, None], V * Bt[:, None]
    KbKt = mm(Kb, K.T)
    N = jnp.where(slow, KbKt * D, 0)
    X = unit_lower_inverse(N, precision)
    R2 = Kb * ecum_c[:, None]
    W, U = mm(X, Vb), mm(X, R2)
    QKt = mm(Q, K.T)
    QKD = QKt * D
    Delta = W - mm(U, S)
    QE = Q * ecum_c[:, None]
    ee = e * eend
    Ke = K * ee[:, None]
    cend = ecum_c[C - 1]

    # --- the state recurrence and output
    dDelta = mm(QKD.T, dO) + mm(Ke, dS_next)
    dS = mm(QE.T, dO) + cend * dS_next - mm(U.T, dDelta)
    dQKD = mm(dO, Delta.T)
    dQE = mm(dO, S.T)
    dKe = mm(Delta, dS_next.T)
    dcend = jnp.sum(dS_next * S)
    dW, dU = dDelta, -mm(dDelta, S.T)
    # --- W = X Vb, U = X R2, X = (I + N)^-1:  dVb = X^T dW, dR2 = X^T dU, dN = -(X^T dW) W^T - (X^T dU) U^T (strict lower)
    dVb = mm(X.T, dW)
    dR2 = mm(X.T, dU)
    dN = jnp.where(slow, -(mm(dVb, W.T) + mm(dR2, U.T)), 0)
    # --- N = SL * KbKt * D
    dKbKt = dN * D
    dD = dN * KbKt
    # --- QKD = QKt * D
    dQK = dQKD * D
    dD = dD + dQKD * QKt
    dQ = mm(dQK, K) + dQE * ecum_c[:, None]
    dKb = mm(dKbKt, K) + dR2 * ecum_c[:, None]
    dK = mm(dKbKt.T, Kb) + mm(dQK.T, Q) + dKe * ee[:, None]
    decum_c = jnp.sum(dQE * Q, axis=-1) + jnp.sum(dR2 * Kb, axis=-1)
    decum_c = decum_c.at[C - 1].add(dcend)
    dee = jnp.sum(dKe * K, axis=-1)
    dK = dK + dKb * Bt[:, None]
    dV = dVb * Bt[:, None]
    dBt = jnp.sum(dKb * K, axis=-1) + jnp.sum(dVb * V, axis=-1)
    # --- decays: D = Dm exp(Gm), ecum_c = c exp(cs), eend = exp(tail) (e masks eend)
    dGm = jnp.where(Dm, dD * D, 0)
    dcs = decum_c * ecum_c
    dtail = dee * e * eend
    # Gm[i,j] = sum_t g_t [t<=i][t>j]:  dg_t = sum_{i>=t} sum_{j<t} dGm[i,j] = colsum(low * (dGm @ SL^T))[t]
    M = mm(dGm, jnp.where(ii < jj, 1.0, 0.0).astype(dt))          # M[i, t] = sum_j dGm[i, j] [j < t]
    dG = jnp.sum(jnp.where(low, M, 0), axis=0)                     # sum over i >= t
    dG = dG + jnp.sum(jnp.where(low, dcs[:, None], 0), axis=0)     # cs_i = sum_{t<=i} g_t
    dG = dG + jnp.sum(jnp.where(jj > ii, dtail[:, None], 0), axis=0)   # tail_j = sum_{t>j} g_t
    return dQ, dK, dV, dG, dBt, dS


# ======================================================================================================================
# the TPU kernels, forward with states + backward
# ======================================================================================================================
_NT = (((1,), (1,)), ((), ()))      # a @ b^T
_TN = (((0,), (0,)), ((), ()))      # a^T @ b


def _kmm(a, b, precision, dims=None):
    return _pmm(a, b, precision, dims or (((1,), (0,)), ((), ())))


def _chunk_fwd_parts(Q, K, V, gcol, bcol, scol, grow, srow, s_prev, s_last, precision, leaf, X=None):
    """Everything of a chunk that does not depend on the carried state (kernel layouts). ``s_prev`` / ``s_last``
    are SCALARS (SMEM): Mosaic cannot broadcast a [1, 1] vector to a full tile ("Broadcast in both sublanes and
    lanes", 2026-09-23), so per-chunk scalars come in through SMEM. ``X`` = the chunk's (I + N)^-1 saved by the
    forward kernel (2026-09-25): the backward then skips the blocked inverse, 46-55% of the kernel's time
    (suite2 ablation), and gets bitwise the same X."""
    C = Q.shape[0]
    dt = Q.dtype
    ii = lax.broadcasted_iota(jnp.int32, (C, C), 0)
    jj = lax.broadcasted_iota(jnp.int32, (C, C), 1)
    low, slow = ii >= jj, ii > jj
    Dm = low & (scol == srow)
    c = jnp.where(scol == s_prev, 1.0, 0.0).astype(dt)
    e = jnp.where(scol == s_last, 1.0, 0.0).astype(dt)
    gl = jnp.where(low, grow, 0.0)
    Gm = _kmm(gl, jnp.where(slow, 1.0, 0.0).astype(dt), precision)
    cs = jnp.sum(gl, axis=1, keepdims=True)
    tail = jnp.sum(jnp.where(jj > ii, grow, 0.0), axis=1, keepdims=True)
    D = jnp.where(Dm, jnp.exp(Gm), 0.0)
    ecum_c = jnp.exp(cs) * c
    eend = jnp.exp(tail)
    Kb, Vb = K * bcol, V * bcol
    KbKt = _kmm(Kb, K, precision, _NT)
    N = jnp.where(slow, KbKt * D, 0.0)
    if X is not None and "recompute_x" not in _DEBUG:
        pass                                                    # the forward kernel's X, passed in by the backward
    elif "skip_inverse" in _DEBUG:
        X = jnp.where(ii == jj, 1.0, 0.0).astype(dt)
    elif _INV_NEWTON:
        # cheap bf16 (1-pass) blocked inverse, then Newton  X <- X + X (I - A X)  in full precision: the error
        # squares each step (bf16 ~1e-2 -> 1e-4 -> 1e-8); triangularity is preserved
        lo = lax.Precision.DEFAULT
        X = _merge_inverse(N, _leaf_inverse_rows(N, leaf, lo), leaf, lo)
        eye = jnp.where(ii == jj, 1.0, 0.0).astype(dt)
        A = eye + N
        for _ in range(_INV_NEWTON):
            X = X + _kmm(X, eye - _kmm(A, X, precision), precision)
    else:
        X = _merge_inverse(N, _leaf_inverse_rows(N, leaf, precision), leaf, precision)
    R2 = Kb * ecum_c
    W, U = _kmm(X, Vb, precision), _kmm(X, R2, precision)
    QKt = _kmm(Q, K, precision, _NT)
    return dict(ii=ii, jj=jj, low=low, slow=slow, Dm=Dm, e=e, D=D, ecum_c=ecum_c, eend=eend, Kb=Kb, Vb=Vb,
                KbKt=KbKt, X=X, R2=R2, W=W, U=U, QKt=QKt, QKD=QKt * D, QE=Q * ecum_c, Ke=K * (e * eend))


def _chunk_fwd_state(P, S, cend, precision):
    """``cend`` a scalar (= ecum_c of the chunk's last token)."""
    if "skip_state" in _DEBUG:
        return _kmm(P["QKD"], P["W"], precision), S * cend, P["W"]
    Delta = P["W"] - _kmm(P["U"], S, precision)
    O = _kmm(P["QE"], S, precision) + _kmm(P["QKD"], Delta, precision)
    S_next = S * cend + _kmm(P["Ke"], Delta, precision, _TN)
    return O, S_next, Delta


def _chunk_bwd(Q, K, V, bcol, P, S, Delta, dO, dSn, cend, precision):
    """chunk_bwd_math in kernel layouts -> dQ, dK, dV [C, d], dbeta [C, 1], dg [1, C], dS [dk, dv]."""
    C = Q.shape[0]
    dt = Q.dtype
    ii, jj, low = P["ii"], P["jj"], P["low"]
    ecum_c, eend, e, D = P["ecum_c"], P["eend"], P["e"], P["D"]
    dDelta = _kmm(P["QKD"], dO, precision, _TN) + _kmm(P["Ke"], dSn, precision)
    dS = _kmm(P["QE"], dO, precision, _TN) + dSn * cend - _kmm(P["U"], dDelta, precision, _TN)
    dQKD = _kmm(dO, Delta, precision, _NT)
    dQE = _kmm(dO, S, precision, _NT)
    dKe = _kmm(Delta, dSn, precision, _NT)
    dcend_col = jnp.sum(dSn * S, axis=1, keepdims=True)                     # [dk, 1]; summed below
    dU = -_kmm(dDelta, S, precision, _NT)
    dVb = _kmm(P["X"], dDelta, precision, _TN)
    dR2 = _kmm(P["X"], dU, precision, _TN)
    dN = jnp.where(P["slow"], -(_kmm(dVb, P["W"], precision, _NT) + _kmm(dR2, P["U"], precision, _NT)), 0.0)
    dKbKt = dN * D
    dQK = dQKD * D
    dD = dN * P["KbKt"] + dQKD * P["QKt"]
    dQ = _kmm(dQK, K, precision) + dQE * ecum_c
    dKb = _kmm(dKbKt, K, precision) + dR2 * ecum_c
    dK = (_kmm(dKbKt, P["Kb"], precision, _TN) + _kmm(dQK, Q, precision, _TN) + dKe * (e * eend) + dKb * bcol)
    dV = dVb * bcol
    dbeta = jnp.sum(dKb * K, axis=1, keepdims=True) + jnp.sum(dVb * V, axis=1, keepdims=True)
    # dcend enters decum_c at the last token: a [C, 1] column that is sum(dcend_col) on row C-1, 0 elsewhere --
    # built as a matmul (ones[C, dk] @ dcend_col) masked to the last row, never a [1, 1] broadcast
    last = lax.broadcasted_iota(jnp.int32, (C, 1), 0) == C - 1
    dcend_last = jnp.where(last, _kmm(jnp.ones((C, dcend_col.shape[0]), dt), dcend_col, precision), 0.0)
    decum_c = jnp.sum(dQE * Q, axis=1, keepdims=True) + jnp.sum(dR2 * P["Kb"], axis=1, keepdims=True) + dcend_last
    dee = jnp.sum(dKe * K, axis=1, keepdims=True)
    dGm = jnp.where(P["Dm"], dD * D, 0.0)
    dcs = decum_c * ecum_c
    dtail = dee * e * eend
    M = _kmm(dGm, jnp.where(ii < jj, 1.0, 0.0).astype(dt), precision)
    dg = (jnp.sum(jnp.where(low, M, 0.0), axis=0, keepdims=True)
          + jnp.sum(jnp.where(low, dcs, 0.0), axis=0, keepdims=True)
          + jnp.sum(jnp.where(jj > ii, dtail, 0.0), axis=0, keepdims=True))
    return dQ, dK, dV, dbeta, dg, dS


def _layouts(q, k, v, g, beta, run, chunk):
    """Row-major kernel layouts + the per-chunk scalars (s_prev, s_last, cend) as [G, N] arrays for SMEM."""
    B, L, H, dk = q.shape
    dt = q.dtype
    Gn, N = B * H, L // chunk
    to_rows = lambda t: jnp.transpose(t, (0, 2, 1, 3)).reshape(Gn, L, t.shape[-1])
    runf = jnp.broadcast_to(run[:, None, :], (B, H, L)).reshape(Gn, L).astype(dt)
    gT = jnp.transpose(g, (0, 2, 1)).reshape(Gn, L)
    bT = jnp.transpose(beta, (0, 2, 1)).reshape(Gn, L)
    cols = jnp.stack([gT, bT, runf, jnp.zeros_like(gT)], axis=-1)                  # [G, L, 4]
    rows = jnp.stack([gT, runf], axis=1)                                            # [G, 2, L]
    rc = runf.reshape(Gn, N, chunk)
    s_last = rc[:, :, -1]
    s_prev = jnp.concatenate([jnp.full((Gn, 1), -1.0, dt), s_last[:, :-1]], axis=1)
    csum = jnp.sum(gT.reshape(Gn, N, chunk), axis=-1)                               # sum of g over the chunk
    cend = jnp.where(s_last == s_prev, jnp.exp(csum), 0.0)                          # ecum_c of the last token
    # one SMEM array per chunk: (s_prev, s_last, cend, 0) -- SMEM blocks obey the (8, 128)-or-full rule too, so the
    # chunk axis (8 chunks per block) is the second-to-last dim and the 4 scalars the (full) last one
    scal = jnp.stack([s_prev, s_last, cend, jnp.zeros_like(cend)], axis=-1)          # [G, N, 4]
    return to_rows(q), to_rows(k), to_rows(v), cols, rows, scal


def _unrows(x, B, H):
    Gn, L, d = x.shape
    return jnp.transpose(x.reshape(B, H, L, d), (0, 2, 1, 3))


# ======================================================================================================================
# trailing dead chunks (2026-10-13): a bin ends in pad tokens (token fill 0.708 / 0.856 / 0.946 on it2i_large__b304 /
# t2i_doc__b176 / t2t__b256 in the smoke logs) and the time padding to block_t adds more; both kernels ran every chunk
# ======================================================================================================================
SKIP_MODES = ("chunk", "block")
# "chunk": every chunk runs under its own branch on its live flag (lax.cond = pl.when with an else).
# "block": a grid step whose chunks are all live runs the unbranched code of the kernels without skipping (the
#          scheduler keeps its view across chunks), one whose chunks are all dead only writes zeros / passes the state
#          on, and only the time block holding a row's last live chunk branches chunk by chunk.


def _skip_mode(skip):
    """None / "" -> None (today's kernels); "chunk" | "block" -> the mode."""
    if not skip:
        return None
    if skip not in SKIP_MODES:
        raise ValueError(f"skip_dead {skip!r} (one of {SKIP_MODES}, or empty for no skipping)")
    return skip


def _live_flags(live, H, chunk):
    """live [B, L] (token mask, time padding False) -> int32 [B * H, N, 1]: 1 where chunk n of the (bin, head) row
    holds a live token or has one after it, 0 on the row's TRAILING dead chunks -- the only ones skipped, so every
    state a live chunk reads is computed as before. Integers: the branch is an integer compare on the scalar core."""
    B, L = live.shape
    N = L // chunk
    has = jnp.any(live.reshape(B, N, chunk), axis=-1).astype(jnp.int32)                 # [B, N]
    keep = lax.cummax(has, axis=1, reverse=True)                                        # live here or later
    return jnp.broadcast_to(keep[:, None, :], (B, H, N)).reshape(B * H, N, 1)


def skipped_chunks(live, chunk):
    """Host side (numpy), for logs and benchmarks: [B, ceil(L / chunk)] True on the chunks the skipping kernels skip
    in bins with token mask ``live`` [B, L] -- the rule of ``_live_flags`` (L padded with dead tokens)."""
    import numpy as np
    live = np.asarray(live, bool)
    B, L = live.shape
    N = -(-L // chunk)
    m = np.zeros((B, N * chunk), bool)
    m[:, :L] = live
    has = m.reshape(B, N, chunk).any(-1)
    return ~np.flip(np.logical_or.accumulate(np.flip(has, 1), axis=1), 1)


def _row_blocks(n_blocks, skip):
    """Grid row index -> block of (bin, head) rows. Unchanged without skipping. With it the first half of the grid
    takes the even blocks and the second half the odd ones: rows are bin-major (G = B x H) and the packer fills bins
    first-fit, so the dead chunks sit in the last bins; v5p's two TensorCores split the "parallel" row axis, and with
    this order either split (halves or alternate indices) gives each core half the heads of every bin (16 heads:
    rows_per_step 1, 2 or 4). Rows are independent, so the order changes no value. GDN_DEBUG=rows_in_order: bin-major."""
    if not skip or "rows_in_order" in _DEBUG:
        return lambda r: r
    half = (n_blocks + 1) // 2
    return lambda r: jnp.where(r < half, 2 * r, 2 * (r - half) + 1)


def _dead_state(S, cend):
    """The state after a dead chunk as today's kernel computes it: S * cend + Ke^T Delta with Ke = Delta = +0 there, so
    the sum is S * cend with -0 turned into +0 (``+ 0.0`` itself could be folded away)."""
    Sc = S * cend
    return jnp.where(Sc == 0.0, 0.0, Sc)


def _chunks(skip, lv_ref, order, hb, live_chunk, dead_chunk):
    """Run one grid step's chunks in ``order`` for its ``hb`` rows: ``live_chunk(n, h)`` is the kernel's chunk code,
    ``dead_chunk(n, h)`` what a skipped chunk writes. ``skip`` None = exactly today's unrolled loop."""
    order = list(order)

    def straight():
        for n in order:
            for h in range(hb):
                live_chunk(n, h)
    if skip is None:
        return straight()
    keep = lambda n, h: lv_ref[h, n, 0] != 0

    def guarded():
        for n in order:
            for h in range(hb):
                lax.cond(keep(n, h), lambda n=n, h=h: live_chunk(n, h), lambda n=n, h=h: dead_chunk(n, h))
    if skip == "chunk":
        return guarded()

    def all_dead():
        for n in order:
            for h in range(hb):
                dead_chunk(n, h)
    first, last = min(order), max(order)                 # flags only fall along a row: 1..1 0..0
    full, none = keep(last, 0), jnp.logical_not(keep(first, 0))
    for h in range(1, hb):
        full = jnp.logical_and(full, keep(last, h))
        none = jnp.logical_and(none, jnp.logical_not(keep(first, h)))
    lax.cond(full, straight, lambda: lax.cond(none, all_dead, guarded))


def gdn_fwd_states_pallas(q, k, v, g, beta, run, *, chunk=64, block_t=512, leaf=LEAF, rows_per_step=8,
                          precision=lax.Precision.HIGHEST, interpret=False, save_x=False, live=None, skip=None):
    """Forward kernel that also writes the state ENTERING every chunk: (out [B, L, H, dv], states [G, N, dk, dv]),
    and with ``save_x`` every chunk's (I + N)^-1 as well: (out, states, xinv [G, N, C, C]) for the backward kernel.

    ``rows_per_step`` (bin, head) rows share a grid step. The per-chunk work is a chain of ~25 dependent small
    matmuls (latency-bound: precision HIGHEST -> DEFAULT only gave 1.5x, 2026-09-23); independent rows in one step
    let the scheduler interleave their chains.

    ``skip`` ("chunk" | "block", see SKIP_MODES) with ``live`` [B, L] (the token mask; False on the time padding):
    a row's trailing dead chunks do no chunk work. Their inputs are all zero, so today's kernel writes O = +0 there
    and passes the state on as S * cend; the skipped chunk writes the same (out, states bitwise unchanged) and a zero
    xinv, which the skipping backward never reads."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    hb = int(rows_per_step)
    if L % block_t or block_t % chunk or (B * H) % hb:
        raise ValueError(f"L={L} / block_t={block_t} / chunk={chunk} / rows {B * H} % {hb}")
    skip = _skip_mode(skip)
    if skip and (live is None or tuple(live.shape) != (B, L)):
        raise ValueError(f"skip={skip!r} needs live [B={B}, L={L}], got {None if live is None else live.shape}")
    dt = q.dtype
    Gn, nc = B * H, block_t // chunk
    qg, kg, vg, cols, rows, scal = _layouts(q, k, v, g, beta, run, chunk)
    rb = _row_blocks(Gn // hb, skip)

    def kernel(q_ref, k_ref, v_ref, col_ref, row_ref, sc_ref, *rest):
        lv_ref, rest = (rest[0], rest[1:]) if skip else (None, rest)
        o_ref, st_ref = rest[:2]
        x_ref, S_ref = rest[2:] if save_x else (None, rest[2])

        @pl.when(pl.program_id(1) == 0)
        def _():
            S_ref[...] = jnp.zeros_like(S_ref)

        def live_chunk(n, h):
            sl = pl.ds(n * chunk, chunk)
            col = col_ref[h, sl, :]
            row = row_ref[h, :, sl]
            P = _chunk_fwd_parts(q_ref[h, sl, :], k_ref[h, sl, :], v_ref[h, sl, :], col[:, 0:1], col[:, 1:2],
                                 col[:, 2:3], row[0:1, :], row[1:2, :], sc_ref[h, n, 0], sc_ref[h, n, 1],
                                 precision, leaf)
            S = S_ref[h]
            st_ref[h, n] = S
            if x_ref is not None:
                x_ref[h, n] = P["X"]
            O, S_next, _ = _chunk_fwd_state(P, S, sc_ref[h, n, 2], precision)
            o_ref[h, sl, :] = O
            S_ref[h] = S_next

        def dead_chunk(n, h):
            S = S_ref[h]
            st_ref[h, n] = S
            if x_ref is not None:
                x_ref[h, n] = jnp.zeros((chunk, chunk), dt)
            o_ref[h, pl.ds(n * chunk, chunk), :] = jnp.zeros((chunk, dv), dt)
            S_ref[h] = _dead_state(S, sc_ref[h, n, 2])

        _chunks(skip, lv_ref, range(nc), hb, live_chunk, dead_chunk)

    blk = lambda d: pl.BlockSpec((hb, block_t, d), lambda r, tb: (rb(r), tb, 0))
    smem = pl.BlockSpec((hb, nc, 4), lambda r, tb: (rb(r), tb, 0), memory_space=pltpu.SMEM)
    out_specs = [blk(dv), pl.BlockSpec((hb, nc, dk, dv), lambda r, tb: (rb(r), tb, 0, 0))]
    out_shape = [jax.ShapeDtypeStruct((Gn, L, dv), dt), jax.ShapeDtypeStruct((Gn, L // chunk, dk, dv), dt)]
    if save_x:
        out_specs.append(pl.BlockSpec((hb, nc, chunk, chunk), lambda r, tb: (rb(r), tb, 0, 0)))
        out_shape.append(jax.ShapeDtypeStruct((Gn, L // chunk, chunk, chunk), dt))
    in_specs = [blk(dk), blk(dk), blk(dv), blk(4), pl.BlockSpec((hb, 2, block_t), lambda r, tb: (rb(r), 0, tb)), smem]
    args = [qg, kg, vg, cols, rows, scal]
    if skip:
        in_specs.append(pl.BlockSpec((hb, nc, 1), lambda r, tb: (rb(r), tb, 0), memory_space=pltpu.SMEM))
        args.append(_live_flags(live, H, chunk))
    outs = pl.pallas_call(
        kernel,
        grid=(Gn // hb, L // block_t),
        in_specs=in_specs,
        out_specs=out_specs,
        out_shape=out_shape,
        scratch_shapes=[pltpu.VMEM((hb, dk, dv), dt)],
        compiler_params=pltpu.TPUCompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                                vmem_limit_bytes=100 * 1024 * 1024),
        interpret=interpret,
    )(*args)
    out, states = outs[0], outs[1]
    return (_unrows(out, B, H), states, outs[2]) if save_x else (_unrows(out, B, H), states)


def gdn_bwd_pallas(q, k, v, g, beta, run, states, dout, *, chunk=64, block_t=512, leaf=LEAF, rows_per_step=8,
                   precision=lax.Precision.HIGHEST, interpret=False, xinv=None, live=None, skip=None):
    """Backward kernel: time reversed, dS resident in VMEM. Returns dq, dk, dv [B, L, H, d], dg, dbeta [B, L, H].
    ``xinv`` [G, N, C, C] = the forward kernel's per-chunk inverses (``save_x``): given, the backward does not
    recompute them (bitwise the same gradients); None = recompute (the pre-2026-09-25 path).

    ``skip`` / ``live`` as in ``gdn_fwd_states_pallas``: the backward starts at each row's last live chunk with dS = 0
    and writes zero gradients on the trailing dead chunks. With dO = 0 on dead tokens (the custom VJP masks it) today's
    kernel gets dS = +0 out of those chunks and +0 gradients in them; the gradients are bitwise unchanged."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    dt = q.dtype
    hb = int(rows_per_step)
    skip = _skip_mode(skip)
    if skip and (live is None or tuple(live.shape) != (B, L)):
        raise ValueError(f"skip={skip!r} needs live [B={B}, L={L}], got {None if live is None else live.shape}")
    Gn, nc, nt = B * H, block_t // chunk, L // block_t
    qg, kg, vg, cols, rows, scal = _layouts(q, k, v, g, beta, run, chunk)
    dog = jnp.transpose(dout, (0, 2, 1, 3)).reshape(Gn, L, dv)
    have_x = xinv is not None
    rb = _row_blocks(Gn // hb, skip)

    def kernel(q_ref, k_ref, v_ref, col_ref, row_ref, sc_ref, *rest):
        lv_ref, rest = (rest[0], rest[1:]) if skip else (None, rest)
        st_ref, rest = rest[0], rest[1:]
        x_ref, rest = (rest[0], rest[1:]) if have_x else (None, rest)
        do_ref, dq_ref, dk_ref, dv_ref, dcol_ref, drow_ref, dS_ref = rest

        @pl.when(pl.program_id(1) == 0)
        def _():
            dS_ref[...] = jnp.zeros_like(dS_ref)

        def live_chunk(n, h):
            sl = pl.ds(n * chunk, chunk)
            Q, K, V = q_ref[h, sl, :], k_ref[h, sl, :], v_ref[h, sl, :]
            col = col_ref[h, sl, :]
            row = row_ref[h, :, sl]
            bcol = col[:, 1:2]
            P = _chunk_fwd_parts(Q, K, V, col[:, 0:1], bcol, col[:, 2:3], row[0:1, :], row[1:2, :],
                                 sc_ref[h, n, 0], sc_ref[h, n, 1], precision, leaf,
                                 X=x_ref[h, n] if x_ref is not None else None)
            S = st_ref[h, n]
            cend_n = sc_ref[h, n, 2]
            _, _, Delta = _chunk_fwd_state(P, S, cend_n, precision)
            dQ, dK, dV, dbeta, dg, dS = _chunk_bwd(Q, K, V, bcol, P, S, Delta, do_ref[h, sl, :], dS_ref[h],
                                                  cend_n, precision)
            dq_ref[h, sl, :] = dQ
            dk_ref[h, sl, :] = dK
            dv_ref[h, sl, :] = dV
            dcol_ref[h, sl, :] = jnp.concatenate([dbeta, jnp.zeros((chunk, 3), dt)], axis=1)
            drow_ref[h, :, sl] = dg
            dS_ref[h] = dS

        def dead_chunk(n, h):                            # dS_ref stays as reset: 0 until the row's last live chunk
            sl = pl.ds(n * chunk, chunk)
            dq_ref[h, sl, :] = jnp.zeros((chunk, dk), dt)
            dk_ref[h, sl, :] = jnp.zeros((chunk, dk), dt)
            dv_ref[h, sl, :] = jnp.zeros((chunk, dv), dt)
            dcol_ref[h, sl, :] = jnp.zeros((chunk, 4), dt)
            drow_ref[h, :, sl] = jnp.zeros((1, chunk), dt)

        _chunks(skip, lv_ref, reversed(range(nc)), hb, live_chunk, dead_chunk)

    rev = lambda r, tb: (rb(r), nt - 1 - tb, 0)
    blk = lambda d: pl.BlockSpec((hb, block_t, d), rev)
    smem = pl.BlockSpec((hb, nc, 4), lambda r, tb: (rb(r), nt - 1 - tb, 0), memory_space=pltpu.SMEM)
    in_specs = [blk(dk), blk(dk), blk(dv), blk(4),
                pl.BlockSpec((hb, 2, block_t), lambda r, tb: (rb(r), 0, nt - 1 - tb)), smem]
    args = [qg, kg, vg, cols, rows, scal]
    if skip:
        in_specs.append(pl.BlockSpec((hb, nc, 1), lambda r, tb: (rb(r), nt - 1 - tb, 0), memory_space=pltpu.SMEM))
        args.append(_live_flags(live, H, chunk))
    in_specs.append(pl.BlockSpec((hb, nc, dk, dv), lambda r, tb: (rb(r), nt - 1 - tb, 0, 0)))
    args.append(states)
    if have_x:
        in_specs.append(pl.BlockSpec((hb, nc, chunk, chunk), lambda r, tb: (rb(r), nt - 1 - tb, 0, 0)))
        args.append(xinv)
    in_specs.append(blk(dv))
    args.append(dog)
    dq, dk_, dv_, dcol, drow = pl.pallas_call(
        kernel,
        grid=(Gn // hb, nt),
        in_specs=in_specs,
        out_specs=[blk(dk), blk(dk), blk(dv), blk(4),
                   pl.BlockSpec((hb, 1, block_t), lambda r, tb: (rb(r), 0, nt - 1 - tb))],
        out_shape=[jax.ShapeDtypeStruct((Gn, L, dk), dt), jax.ShapeDtypeStruct((Gn, L, dk), dt),
                   jax.ShapeDtypeStruct((Gn, L, dv), dt), jax.ShapeDtypeStruct((Gn, L, 4), dt),
                   jax.ShapeDtypeStruct((Gn, 1, L), dt)],
        scratch_shapes=[pltpu.VMEM((hb, dk, dv), dt)],
        compiler_params=pltpu.TPUCompilerParams(dimension_semantics=("parallel", "arbitrary"),
                                                vmem_limit_bytes=100 * 1024 * 1024),
        interpret=interpret,
    )(*args)
    unT = lambda x: jnp.transpose(x.reshape(B, H, L), (0, 2, 1))
    return (_unrows(dq, B, H), _unrows(dk_, B, H), _unrows(dv_, B, H), unT(drow[:, 0, :]), unT(dcol[:, :, 0]))


def gdn_chunk_fwd_pallas(q, k, v, g, beta, run, *, chunk: int = 64, block_t: int = 512, leaf: int = LEAF,
                         rows_per_step: int = 8, precision=lax.Precision.HIGHEST, interpret: bool = False,
                         live=None, skip=None):
    """Forward only (the benchmark entry point): ``gdn_fwd_states_pallas`` without the states."""
    return gdn_fwd_states_pallas(q, k, v, g, beta, run, chunk=chunk, block_t=block_t, leaf=leaf,
                                 rows_per_step=rows_per_step, precision=precision, interpret=interpret, live=live,
                                 skip=skip)[0]


# ======================================================================================================================
# the differentiable entry point (custom VJP around the two kernels)
# ======================================================================================================================
PALLAS_CHUNK = 128      # measured 2026-09-23 (v5p, 4 x 4096 x 16 heads): C=128 / leaf 2 fwd 4.08 ms, fwd+bwd 9.73 ms
PALLAS_BLOCK_T = 1024   # vs gdr_packed_chunked 7.08 / 18.28 ms; the SMEM scalar block needs 8 chunks per time block
PALLAS_LEAF = 2


def _interpret_default():
    return _os.environ.get("GDN_PALLAS_INTERPRET", "0") == "1"      # CPU tests run the kernels interpreted


def _make_core(chunk, block_t, leaf, interpret, precision="highest", skip=None):
    kw = dict(chunk=chunk, block_t=block_t, leaf=leaf, rows_per_step=1, interpret=interpret,
              precision={"highest": lax.Precision.HIGHEST, "default": lax.Precision.DEFAULT,
                         "bf16x3": BF16X3}[precision])
    # ``live`` (the [B, L] token mask) is a 7th input only when skipping: without it the core is today's, call for call
    sk = lambda live: {"live": live[0], "skip": skip} if skip else {}

    @jax.custom_vjp
    def core(q, k, v, g, beta, run, *live):
        return gdn_fwd_states_pallas(q, k, v, g, beta, run, **kw, **sk(live))[0]

    def fwd(q, k, v, g, beta, run, *live):
        # 2026-09-25: the per-chunk inverses are residuals too (one layer's worth at a time under remat), so the
        # backward kernel skips the blocked inverse -- 46-55% of the kernel's time -- with bitwise the same X
        out, states, xinv = gdn_fwd_states_pallas(q, k, v, g, beta, run, save_x=True, **kw, **sk(live))
        return out, (q, k, v, g, beta, run, states, xinv) + live

    def bwd(res, dout):
        (q, k, v, g, beta, run, states, xinv), live = res[:8], res[8:]
        dq, dk, dv, dg, dbeta = gdn_bwd_pallas(q, k, v, g, beta, run, states, dout, xinv=xinv, **kw, **sk(live))
        return (dq, dk, dv, dg, dbeta, None) + (None,) * len(live)

    core.defvjp(fwd, bwd)
    return core


_CORES = {}


def gdr_packed_pallas(q, k, v, g, beta, seg, use_qk_l2norm=True, *, chunk_size=PALLAS_CHUNK, block_t=PALLAS_BLOCK_T,
                      leaf=PALLAS_LEAF, interpret=None, precision=None, skip_dead=None):
    """Drop-in for ``gated_delta_rule.gdr_packed_chunked`` (same inputs, same output, float32-exact: 1e-6 relative
    to it on TPU, gradients 1.6e-7 relative to autodiff of the same recurrence) computed by the fused Pallas kernels.
    Time is padded to ``block_t`` with dead tokens.

    ``skip_dead`` ("chunk" | "block"; None / "" = off, today's program): both kernels skip each row's trailing dead
    chunks (bin tail padding and the time padding). Output and input gradients are bitwise the same
    (tests/test_gdn_skip_dead.py, Pallas interpret mode)."""
    from models.gated_delta_rule import _pad_time, _prep
    interpret = _interpret_default() if interpret is None else bool(interpret)
    skip = _skip_mode(skip_dead)
    q, k, v, g, beta, run, live, _start, dtype = _prep(q, k, v, g, beta, seg, use_qk_l2norm)
    L = q.shape[1]
    Lp = -(-L // block_t) * block_t
    pad = Lp - L
    if pad:
        q, k, v, g, beta = (_pad_time(t, pad) for t in (q, k, v, g, beta))
        run = _pad_time(run, pad, 0)
    prec = ("bf16x3" if precision == BF16X3 else
            "default" if precision == lax.Precision.DEFAULT else "highest")   # None / HIGHEST -> the exact kernel
    key = (int(chunk_size), int(block_t), int(leaf), interpret, prec) + ((skip,) if skip else ())
    if key not in _CORES:
        _CORES[key] = _make_core(*key)
    extra = (_pad_time(live, pad, False),) if skip else ()
    out = _CORES[key](q, k, v, g, beta, run.astype(jnp.int32), *extra)[:, :L]
    return jnp.where(live[:, :, None, None], out, 0)
