"""Pure-JAX Gated DeltaNet (GDN) kernels for PACKED sequences (Qwen3.5 linear-attention layers).

Reference semantics: HuggingFace transformers v5.2.0, models/qwen3_5/modeling_qwen3_5.py
(``l2norm``, ``torch_recurrent_gated_delta_rule``, ``torch_chunk_gated_delta_rule`` and the no-cache /
no-fla path of ``Qwen3_5GatedDeltaNet.forward``). HF has no packed path (its torch fallback ignores
cu_seqlens), so the contract implemented here is:

    kernel(packed row)  ==  HF run on EACH document separately (unpadded), scattered back into the row.

This is proven in float64 by tests/test_gated_delta_rule.py. Only jax + numpy are imported.

Packing contract
----------------
``seg [B, L]`` integer: ``seg <= 0`` is padding, ``seg > 0`` is a document slot. A *document* is a maximal
run of equal positive ids (our packer writes docs 1..K contiguously, then tail padding). Ids are canonicalised
to run ids internally (``segment_runs``), so two separate runs are never connected even if an id is reused.

* The recurrent state resets to zero at the first token of every run.
* Pad tokens (and the internal time padding added for chunking / remat blocks) are DEAD: their q, k, v are
  zeroed before the l2norm, beta = 0 and g = 0, so they neither read nor write (nor decay) any state a later
  document can see. Their outputs are defined as exactly 0 and their input gradients are exactly 0.

Recurrence (per row and head; state S in R^{dk x dv}; identical to HF's recurrent rule)
---------------------------------------------------------------------------------------
    q, k <- l2norm(q), l2norm(k)          # x * rsqrt(sum(x*x) + 1e-6)
    q    <- q * (1 / dk ** 0.5)
    S <- S * exp(g_t);  delta_t = beta_t * (v_t - S^T k_t);  S <- S + k_t delta_t^T;  o_t = S^T q_t

Shapes follow HF's kernel interface: q, k [B, L, H, dk]; v [B, L, H, dv]; g, beta [B, L, H]; out [B, L, H, dv].
Kernels compute in the promoted dtype of their float inputs (no forced upcast); ``gdn_mixer_core`` upcasts to
at least float32 like HF does.
"""
from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

__all__ = [
    "l2norm",
    "softplus_torch",
    "segment_runs",
    "segment_causal_conv1d",
    "hf_conv_weight_to_jax",
    "gdr_packed_scan",
    "gdr_packed_chunked",
    "gated_rms_norm",
    "gdn_mixer_core",
]


# --------------------------------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------------------------------
def l2norm(x, eps=1e-6):
    """HF / FLA l2norm: ``x * rsqrt(sum(x * x, -1) + eps)``.

    Note: eps is added to the SQUARED norm (not a ``max(||x||, eps)`` clamp as in F.normalize), so
    l2norm(0) == 0 with a finite gradient (1/sqrt(eps) * I).
    """
    return x * lax.rsqrt(jnp.sum(x * x, axis=-1, keepdims=True) + eps)


def softplus_torch(x, threshold=20.0):
    """``torch.nn.functional.softplus`` (beta=1, threshold=20): ``x`` if ``x > threshold`` else ``log1p(exp(x))``.

    Mirrors torch's formula (including the linear regime above the threshold) so the gate ``g`` follows HF;
    ``minimum`` keeps the unselected branch finite so gradients never see inf.
    """
    return jnp.where(x > threshold, x, jnp.log1p(jnp.exp(jnp.minimum(x, threshold))))


def segment_runs(seg):
    """Canonicalise ``seg [B, L]``.

    Returns ``(run, live, start)``:
      run   [B, L] int32  -- 1-based id of the maximal run of equal seg values the token belongs to
                             (a new id at every change of ``seg``; pads form their own runs);
      live  [B, L] bool   -- ``seg > 0``;
      start [B, L] bool   -- True at the first token of every run (always True at t = 0).
    """
    seg = jnp.asarray(seg)
    if seg.ndim != 2:
        raise ValueError(f"seg must be [B, L], got shape {seg.shape}")
    first = jnp.ones(seg.shape[:1] + (1,), dtype=bool)
    start = jnp.concatenate([first, seg[:, 1:] != seg[:, :-1]], axis=1)
    run = jnp.cumsum(start.astype(jnp.int32), axis=1, dtype=jnp.int32)
    return run, seg > 0, start


def hf_conv_weight_to_jax(w_hf):
    """HF depthwise ``conv1d.weight`` [C, 1, K]  ->  our ``w`` [K, C]  (``w[k, c] = w_hf[c, 0, k]``)."""
    w_hf = np.asarray(w_hf)
    if w_hf.ndim != 3 or w_hf.shape[1] != 1:
        raise ValueError(f"expected depthwise weight [C, 1, K], got {w_hf.shape}")
    return np.ascontiguousarray(np.transpose(w_hf[:, 0, :], (1, 0)))


def _pad_time(x, pad, value=0):
    """Right-pad axis 1 (time) by ``pad``."""
    if pad == 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[1] = (0, pad)
    return jnp.pad(x, widths, constant_values=value)


def _pad_left_time(x, pad, value=0):
    """Left-pad axis 1 (time) by ``pad``."""
    if pad == 0:
        return x
    widths = [(0, 0)] * x.ndim
    widths[1] = (pad, 0)
    return jnp.pad(x, widths, constant_values=value)


# --------------------------------------------------------------------------------------------------
# segment-aware causal depthwise conv
# --------------------------------------------------------------------------------------------------
# "lags" (default): one optimization_barrier per time-shifted copy (validated on TPU: fixes the miscompile);
# "output": one barrier on the conv output (does NOT fix it on TPU); "none": the TPU-miscompiled form (reproduction only).
# See segment_causal_conv1d.
CONV_FUSION_BARRIER = "lags"


@jax.custom_vjp
def _fusion_barrier(x):
    """``lax.optimization_barrier`` with a reverse-mode rule that also puts the barrier on the cotangent (older JAX
    releases have no differentiation rule for the primitive; 0.5.x does, with the same semantics)."""
    return lax.optimization_barrier(x)


def _fusion_barrier_fwd(x):
    return lax.optimization_barrier(x), None


def _fusion_barrier_bwd(_, g):
    return (lax.optimization_barrier(g),)


_fusion_barrier.defvjp(_fusion_barrier_fwd, _fusion_barrier_bwd)


@jax.custom_vjp
def _lag_barrier(x_d, r_d):
    """ONE optimization_barrier over a time-shifted copy and its shifted run ids (the form validated on TPU)."""
    return lax.optimization_barrier((x_d, r_d))


def _lag_barrier_fwd(x_d, r_d):
    return lax.optimization_barrier((x_d, r_d)), r_d.shape


def _lag_barrier_bwd(r_shape, g):
    return lax.optimization_barrier(g[0]), np.zeros(r_shape, dtype=jax.dtypes.float0)


_lag_barrier.defvjp(_lag_barrier_fwd, _lag_barrier_bwd)


def segment_causal_conv1d(x, w, seg, activation=True):
    """Causal depthwise conv1d that never mixes tokens of different documents.

    x [B, L, C]; w [K, C]; seg [B, L]. Weight mapping from HF ``nn.Conv1d(C, C, K, groups=C, padding=K-1)``:
    ``w = hf_weight[:, 0, :].T`` (see ``hf_conv_weight_to_jax``). PyTorch conv1d is a cross-correlation, so
    ``F.conv1d(x, w_hf, padding=K-1)[..., :L]`` at time t equals ``sum_k w_hf[:, 0, k] * x[t + k - (K-1)]``;
    i.e. lag ``d = K-1-k``: ``w[K-1]`` multiplies the CURRENT token, ``w[0]`` the token K-1 steps back.

        y_t = sum_{d=0}^{K-1} w[K-1-d] * x_{t-d} * [run_{t-d} == run_t]      (x_{<0} = 0)
        y_t = silu(y_t) if activation;   y_t = 0 for pad tokens (seg_t <= 0).

    Pad-token outputs are defined as 0 (HF would give the first K-1 pads after a document non-zero values
    from the document tail; those tokens are dead in every kernel here, so this choice is unobservable).

    TPU miscompile guard (2026-09-15): when XLA fuses the
    time-shifted copies below (``pad(slice(x))``) with the downstream q/k/v split + reshape + l2norm of the GDN
    kernel, the TPU compiler tiles the fused op along time (688-token tiles for a 2,048-token row) and reads the
    lagged inputs of the first K-1 tokens of every tile wrongly (q/k at tokens 688-690 and 1376-1378 corrupted; the
    chunked delta rule then corrupts every later token). ``CONV_FUSION_BARRIER="lags"`` puts an
    ``optimization_barrier`` on every shifted copy, which stops that fusion (a barrier on the conv output does not);
    numerically a no-op on every backend.
    """
    x = jnp.asarray(x)
    w = jnp.asarray(w)
    B, L, C = x.shape
    K = w.shape[0]
    if w.shape != (K, C):
        raise ValueError(f"w must be [K, C={C}], got {w.shape}")
    run, live, _ = segment_runs(seg)
    y = jnp.zeros((B, L, C), dtype=jnp.result_type(x, w))
    for d in range(min(K, L)):
        x_d = _pad_left_time(x[:, : L - d], d, 0)
        r_d = _pad_left_time(run[:, : L - d], d, -1)  # -1 never equals a run id (>= 1)
        if CONV_FUSION_BARRIER == "lags" and d > 0:
            x_d, r_d = _lag_barrier(x_d, r_d)
        y = y + w[K - 1 - d] * jnp.where((r_d == run)[..., None], x_d, 0)
    if activation:
        y = jax.nn.silu(y)
    y = jnp.where(live[..., None], y, 0)
    if CONV_FUSION_BARRIER == "output":
        y = _fusion_barrier(y)
    return y


# --------------------------------------------------------------------------------------------------
# shared kernel preprocessing
# --------------------------------------------------------------------------------------------------
def _prep(q, k, v, g, beta, seg, use_qk_l2norm):
    dtype = jnp.result_type(q, k, v, g, beta)
    if not jnp.issubdtype(dtype, jnp.floating):
        raise TypeError(f"GDN kernels need floating inputs, got {dtype}")
    q, k, v, g, beta = (jnp.asarray(t, dtype) for t in (q, k, v, g, beta))
    B, L, H, dk = q.shape
    if k.shape != (B, L, H, dk) or v.shape[:3] != (B, L, H) or g.shape != (B, L, H) or beta.shape != (B, L, H):
        raise ValueError(f"shape mismatch q{q.shape} k{k.shape} v{v.shape} g{g.shape} beta{beta.shape}")
    run, live, start = segment_runs(seg)
    if run.shape != (B, L):
        raise ValueError(f"seg must be [B={B}, L={L}], got {run.shape}")
    # Dead tokens: zero BEFORE l2norm so garbage pad inputs can never produce inf/nan (fwd or bwd).
    m3 = live[:, :, None]
    m4 = m3[..., None]
    q = jnp.where(m4, q, 0)
    k = jnp.where(m4, k, 0)
    v = jnp.where(m4, v, 0)
    g = jnp.where(m3, g, 0)
    beta = jnp.where(m3, beta, 0)
    if use_qk_l2norm:
        q = l2norm(q, eps=1e-6)
        k = l2norm(k, eps=1e-6)
    q = q * (1 / (dk ** 0.5))  # HF: scale = 1 / (query.shape[-1] ** 0.5)
    return q, k, v, g, beta, run, live, start, dtype


# --------------------------------------------------------------------------------------------------
# v1: exact per-token recurrence with nested sqrt-remat (correctness reference)
# --------------------------------------------------------------------------------------------------
def gdr_packed_scan(q, k, v, g, beta, seg, use_qk_l2norm=True, remat_chunk=64):
    """Exact per-token gated delta rule over packed rows.

    Outer ``lax.scan`` over blocks of ``remat_chunk`` tokens; each block is an inner ``lax.scan`` wrapped in
    ``jax.checkpoint`` (sqrt(L) remat: backward stores one state per block plus one block of per-token
    residuals). Time is right-padded to a multiple of ``remat_chunk`` with dead tokens.
    Returns [B, L, H, dv]; pad outputs are 0.
    """
    q, k, v, g, beta, _run, live, start, dtype = _prep(q, k, v, g, beta, seg, use_qk_l2norm)
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    R = int(remat_chunk)
    if R < 1:
        raise ValueError("remat_chunk must be >= 1")
    nb = -(-L // R)
    Lp = nb * R
    pad = Lp - L
    q, k, v, g, beta = (_pad_time(t, pad) for t in (q, k, v, g, beta))
    start = _pad_time(start, pad, False)

    def to_blocks(t):  # [B, Lp, ...] -> [nb, R, B, ...]
        t = jnp.moveaxis(t, 1, 0)
        return t.reshape((nb, R) + t.shape[1:])

    xs = tuple(to_blocks(t) for t in (q, k, v, g, beta, start))
    zero = jnp.zeros((), dtype)

    def step(S, x):
        q_t, k_t, v_t, g_t, b_t, st = x  # [B,H,dk] [B,H,dk] [B,H,dv] [B,H] [B,H] [B]
        S = jnp.where(st[:, None, None, None], zero, S)  # document start -> fresh state
        S = S * jnp.exp(g_t)[..., None, None]
        kv_mem = jnp.einsum("bhkv,bhk->bhv", S, k_t)
        delta = (v_t - kv_mem) * b_t[..., None]
        S = S + k_t[..., :, None] * delta[..., None, :]
        o = jnp.einsum("bhkv,bhk->bhv", S, q_t)
        return S, o

    @partial(jax.checkpoint, prevent_cse=False)
    def block(S, xb):
        return lax.scan(step, S, xb)

    S0 = jnp.zeros((B, H, dk, dv), dtype)
    _, out = lax.scan(block, S0, xs)  # [nb, R, B, H, dv]
    out = jnp.moveaxis(out.reshape((Lp, B, H, dv)), 0, 1)[:, :L]
    return jnp.where(live[:, :, None, None], out, 0)


# --------------------------------------------------------------------------------------------------
# v2: segment-aware chunked WY form (production)
# --------------------------------------------------------------------------------------------------
def gdr_packed_chunked(q, k, v, g, beta, seg, chunk_size=64, use_qk_l2norm=True):
    """Segment-aware chunked (WY / UT) gated delta rule. Mathematically identical to ``gdr_packed_scan``.

    Derivation. Chunk tokens i = 0..C-1, carried-in state S (state after the previous chunk's last token),
    run ids s_i, s_prev = run id of the token before the chunk (-1 for chunk 0), s_last = s_{C-1}.
      same_ij = [s_i == s_j],   c_i = [s_i == s_prev] (i continues the carried doc),   e_j = [s_j == s_last].
      Gm_ij = sum_{t=j+1..i} g_t (i >= j),  D = [lower & same] * exp(Gm),  ecum_i = exp(sum_{t<=i} g_t),
      eend_j = exp(Gm_{C-1,j}).
    Unrolling S_i = exp(g_i) S_{i-1} + k_i delta_i^T inside one document gives, for the state token i sees
    after its own decay,  exp(g_i) S_{i-1} = c_i ecum_i S + sum_{j<i} D_ij k_j delta_j^T  (only the leading run
    of a chunk can be the carried doc, so ecum never mixes documents). Substituting into
    delta_i = beta_i (v_i - (exp(g_i) S_{i-1})^T k_i):
      (I + strict_lower(Kb K^T * D)) Delta = Vb - (Kb * c ecum) S       =>  Delta = W - U S,
      [W | U] = A^{-1} [Vb | Kb * c ecum]   (A unit lower triangular; one batched triangular solve),
      O = (Q * c ecum) S + (Q K^T * D) Delta,
      S_out = (c_last ecum_last) S + (K * e eend)^T Delta.
    D is zero across documents, so the solve decouples per document; a document starting at the chunk's first
    token has c = 0 and ignores S; if the last document is not the carried one, cend = 0 and only its tokens
    (e = 1) build S_out. W, U, QKD, QE, KE, cend depend only on the chunk, so they are computed for all chunks
    in parallel; only the cheap S recurrence is scanned (body under jax.checkpoint).

    Numerics: Gm is a reverse cumsum of same-sign terms per row (no ``G_i - G_j`` cancellation, no -inf
    masking), the solve replaces HF's Python forward-substitution loop.
    Returns [B, L, H, dv]; pad outputs are 0.
    """
    q, k, v, g, beta, run, live, _start, dtype = _prep(q, k, v, g, beta, seg, use_qk_l2norm)
    B, L, H, dk = q.shape
    dv = v.shape[-1]
    C = int(chunk_size)
    if C < 1:
        raise ValueError("chunk_size must be >= 1")
    N = -(-L // C)
    Lp = N * C
    pad = Lp - L

    def chunk_tokens(t):  # [B, L, H, *d] -> [B, H, N, C, *d]
        t = jnp.swapaxes(_pad_time(t, pad), 1, 2)
        return t.reshape((B, H, N, C) + t.shape[3:])

    Q, K, V, G, Bt = (chunk_tokens(t) for t in (q, k, v, g, beta))
    s = _pad_time(run, pad, 0).reshape(B, N, C)  # time padding gets run id 0 (dead, never equals a real run)
    s_prev = jnp.concatenate([jnp.full((B, 1), -1, s.dtype), s[:, :-1, -1]], axis=1)  # [B, N]

    low = jnp.tril(jnp.ones((C, C), dtype=bool))
    slow = low & ~jnp.eye(C, dtype=bool)
    same = s[..., :, None] == s[..., None, :]  # [B, N, C, C]
    c = (s == s_prev[..., None])[:, None]  # [B, 1, N, C]
    e = (s == s[..., -1:])[:, None]  # [B, 1, N, C]

    # decays: Gm[i, j] = sum_{t=j+1..i} g_t  via a reverse cumsum over t of  g_t * [t <= i]
    Mg = jnp.where(low, G[..., None, :], 0)  # [B, H, N, C, C]
    rev = jnp.flip(jnp.cumsum(jnp.flip(Mg, -1), axis=-1), -1)  # rev[i, j] = sum_{t >= j, t <= i} g_t
    Gm = jnp.concatenate([rev[..., 1:], jnp.zeros_like(rev[..., :1])], axis=-1)
    D = jnp.where(low & same[:, None], jnp.exp(Gm), 0)
    ecum = jnp.exp(jnp.cumsum(G, axis=-1))  # [B, H, N, C]
    eend = jnp.exp(Gm[..., -1, :])  # [B, H, N, C]
    ecum_c = jnp.where(c, ecum, 0)

    Kt = jnp.swapaxes(K, -1, -2)
    Kb = K * Bt[..., None]
    Vb = V * Bt[..., None]
    A = jnp.where(slow, (Kb @ Kt) * D, 0) + jnp.eye(C, dtype=dtype)
    rhs = jnp.concatenate([Vb, Kb * ecum_c[..., None]], axis=-1)  # [B, H, N, C, dv + dk]
    X = lax.linalg.triangular_solve(A, rhs, left_side=True, lower=True, unit_diagonal=True)
    W, U = X[..., :dv], X[..., dv:]
    QKD = (Q @ Kt) * D
    QE = Q * ecum_c[..., None]
    KEt = jnp.swapaxes(K * jnp.where(e, eend, 0)[..., None], -1, -2)  # [B, H, N, dk, C]
    cend = ecum_c[..., -1]  # [B, H, N]

    xs = tuple(jnp.moveaxis(t, 2, 0) for t in (W, U, QKD, QE, KEt, cend))

    @partial(jax.checkpoint, prevent_cse=False)
    def body(S, x):
        W_n, U_n, QKD_n, QE_n, KEt_n, cend_n = x
        Delta = W_n - U_n @ S  # [B, H, C, dv]
        O = QE_n @ S + QKD_n @ Delta  # [B, H, C, dv]
        S = S * cend_n[..., None, None] + KEt_n @ Delta
        return S, O

    S0 = jnp.zeros((B, H, dk, dv), dtype)
    _, O = lax.scan(body, S0, xs)  # [N, B, H, C, dv]
    out = jnp.swapaxes(jnp.moveaxis(O, 0, 2).reshape(B, H, Lp, dv), 1, 2)[:, :L]
    return jnp.where(live[:, :, None, None], out, 0)


# --------------------------------------------------------------------------------------------------
# full mixer core (everything between in_proj_* and out_proj)
# --------------------------------------------------------------------------------------------------
def gated_rms_norm(x, gate, weight, eps=1e-6):
    """HF ``Qwen3_5RMSNormGated`` (plain ``weight``, NOT the ``1 + weight`` of Qwen3_5RMSNorm):
    ``(weight * (x32 * rsqrt(mean(x32^2) + eps)).to(in_dtype) * silu(gate32)).to(in_dtype)``,
    where ``*32`` means "at least float32".
    """
    in_dtype = x.dtype
    fdt = jnp.promote_types(in_dtype, jnp.float32)
    x32 = x.astype(fdt)
    variance = jnp.mean(x32 * x32, axis=-1, keepdims=True)
    h = weight * (x32 * lax.rsqrt(variance + eps)).astype(in_dtype)
    h = h * jax.nn.silu(gate.astype(fdt))
    return h.astype(in_dtype)


# GDN_COMPARE=1 (trace time): every pallas GDN call also runs gdr_packed_chunked and reports the difference from the
# device; calls whose worst token differs by more than GDN_COMPARE_DUMP (relative, default 1e-4) dump that bin's
# inputs to /tmp/gdn_compare/*.npz for offline reproduction. 2026-09-24: one document's embedding differed
# systematically (cos 0.983, identical at chunk 32 and 128) though every CPU edge case agrees to 1e-16.
import os as _os
_GDN_COMPARE = _os.environ.get("GDN_COMPARE", "0") == "1"
_COMPARE_N = [0]


def _compare_report(got, ref, args):
    q, k, v, g, beta, seg = args
    diff = jnp.abs(got.astype(jnp.float32) - ref.astype(jnp.float32))
    scale = jnp.max(jnp.abs(ref))
    per_tok = jnp.max(diff, axis=(2, 3))                                   # [B, L]
    worst = jnp.argmax(per_tok.reshape(-1))
    bi, ti = worst // per_tok.shape[1], worst % per_tok.shape[1]
    pick = lambda t: lax.dynamic_index_in_dim(t, bi, axis=0, keepdims=False)

    def cb(mx, sc, bi_, ti_, q_, k_, v_, g_, b_, s_, got_, ref_):
        import numpy as _np
        _COMPARE_N[0] += 1
        rel = float(mx) / max(float(sc), 1e-30)
        print(f"[GDN_COMPARE {_COMPARE_N[0]}] max_abs {float(mx):.3e} rel {rel:.3e} worst bin {int(bi_)} token {int(ti_)} "
              f"seg@tok {int(s_[int(ti_)])}", flush=True)
        if rel > float(_os.environ.get("GDN_COMPARE_DUMP", "1e-4")):
            _os.makedirs("/tmp/gdn_compare", exist_ok=True)
            _np.savez(f"/tmp/gdn_compare/{_os.getpid()}_{_COMPARE_N[0]}.npz", q=q_, k=k_, v=v_, g=g_, beta=b_, seg=s_,
                      got=got_, ref=ref_, token=int(ti_), rel=rel)

    jax.debug.callback(cb, jnp.max(diff), scale, bi, ti, pick(q), pick(k), pick(v), pick(g), pick(beta), pick(seg),
                       pick(got), pick(ref))


def gdn_mixer_core(qkv, z, a, b, conv_w, A_log, dt_bias, norm_w, seg, impl="chunked", chunk_size=64, *,
                   num_k_heads=None, norm_eps=1e-6, remat_chunk=64, skip_dead=""):
    """Qwen3.5 GatedDeltaNet mixer minus the in/out projections, for packed rows.

    Inputs (pre-projected, HF layout):
      qkv [B, L, 2*Hk*dk + Hv*dv]  -- ``in_proj_qkv`` output, contiguous [q | k | v]
      z   [B, L, Hv*dv]            -- ``in_proj_z`` output
      a, b [B, L, Hv]              -- ``in_proj_a`` / ``in_proj_b`` outputs
      conv_w [K, conv_dim]         -- ``hf_conv_weight_to_jax(conv1d.weight)``
      A_log, dt_bias [Hv]; norm_w [dv]; seg [B, L]
    ``num_k_heads`` defaults to Hv (Qwen3.5-2B: 16/16, no repeat). Returns [B, L, Hv*dv] (input to out_proj).

    Mirrors HF: pads are zeroed (HF multiplies hidden_states by the mask before the bias-free projections),
    conv + silu, split, reshape, beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias) in >= float32,
    repeat_interleave of q/k when Hv > Hk, kernel in >= float32 with l2norm, cast back, gated RMSNorm.
    Deviation: sigmoid(b) is evaluated after the upcast (HF evaluates it in the model dtype, then upcasts).
    ``skip_dead`` ("chunk" | "block", pallas impls only; "" = off): the Pallas kernels skip each row's trailing dead
    chunks, bitwise the same output and gradients (models.gdn_pallas.SKIP_MODES).
    """
    qkv = jnp.asarray(qkv)
    B, L, _ = qkv.shape
    Hv = int(A_log.shape[-1])
    dv = int(norm_w.shape[-1])
    Hk = Hv if num_k_heads is None else int(num_k_heads)
    value_dim = Hv * dv
    key_dim = (qkv.shape[-1] - value_dim) // 2
    if 2 * key_dim + value_dim != qkv.shape[-1] or key_dim % Hk or Hv % Hk:
        raise ValueError(f"inconsistent GDN dims: qkv {qkv.shape[-1]}, Hk {Hk}, Hv {Hv}, dv {dv}")
    if skip_dead and impl not in ("pallas", "pallas_bf16", "pallas_hi3"):
        raise ValueError(f"skip_dead={skip_dead!r} needs a pallas impl, got impl={impl!r}")
    dk = key_dim // Hk
    in_dtype = qkv.dtype
    kdt = jnp.promote_types(in_dtype, jnp.float32)

    live = jnp.asarray(seg) > 0
    qkv = jnp.where(live[..., None], qkv, 0)
    z = jnp.where(live[..., None], z, 0)
    a = jnp.where(live[..., None], a, 0)
    b = jnp.where(live[..., None], b, 0)

    x = segment_causal_conv1d(qkv, conv_w, seg, activation=True)
    query = x[..., :key_dim].reshape(B, L, Hk, dk)
    key = x[..., key_dim: 2 * key_dim].reshape(B, L, Hk, dk)
    value = x[..., 2 * key_dim:].reshape(B, L, Hv, dv)

    beta = jax.nn.sigmoid(b.astype(kdt))
    g = -jnp.exp(A_log.astype(kdt)) * softplus_torch(a.astype(kdt) + dt_bias.astype(kdt))
    if Hv // Hk > 1:
        query = jnp.repeat(query, Hv // Hk, axis=2)  # == torch.repeat_interleave(dim=2)
        key = jnp.repeat(key, Hv // Hk, axis=2)

    args = (query.astype(kdt), key.astype(kdt), value.astype(kdt), g, beta, seg)
    if impl == "chunked":
        core = gdr_packed_chunked(*args, chunk_size=chunk_size, use_qk_l2norm=True)
    elif impl == "scan":
        core = gdr_packed_scan(*args, use_qk_l2norm=True, remat_chunk=remat_chunk)
    elif impl in ("pallas", "pallas_bf16", "pallas_hi3"):  # fused TPU kernels (models.gdn_pallas); the time
        from models.gdn_pallas import gdr_packed_pallas      # block holds 8 chunks (SMEM scalar block rule)
        # "pallas_bf16": the kernels' matmuls at Precision.DEFAULT (one bf16 pass) instead of HIGHEST -- 2.1x on the
        # kernel (v5p, 4 x 4096 x 16 heads: fwd+bwd 9.64 -> 4.63 ms) for ~0.5% gradient error at the kernel level
        # "pallas_hi3": the kernels' matmuls as three bf16 passes on a hi/lo split (~16 mantissa bits, half of HIGHEST)
        from models.gdn_pallas import BF16X3
        prec = {"pallas_bf16": lax.Precision.DEFAULT, "pallas_hi3": BF16X3}.get(impl, lax.Precision.HIGHEST)
        core = gdr_packed_pallas(*args, use_qk_l2norm=True, chunk_size=chunk_size, block_t=8 * int(chunk_size),
                                 precision=prec, skip_dead=skip_dead or None)
        if _GDN_COMPARE:                    # DIAGNOSTIC ONLY (trace-time env): also run the XLA kernel, report the diff
            _compare_report(core, gdr_packed_chunked(*args, chunk_size=32, use_qk_l2norm=True), args)
    else:
        raise ValueError(f"impl must be 'chunked', 'scan', 'pallas', 'pallas_bf16' or 'pallas_hi3', got {impl!r}")
    core = core.astype(x.dtype)  # HF: core_attn_out.to(initial_dtype)
    out = gated_rms_norm(core, z.reshape(B, L, Hv, dv), norm_w, eps=norm_eps)
    return out.reshape(B, L, value_dim)
