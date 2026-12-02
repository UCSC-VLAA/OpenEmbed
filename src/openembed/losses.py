"""f32 InfoNCE with duplicate-aware masking, tau guards, MRL, and CoSENT (OpenEmbed Stage-1).

Precision
---------
A past bug computed a duplicate mask as ``cos >= 1 - 1e-4`` on bfloat16
embeddings. bf16 has 7 mantissa bits, so every cosine above ~0.998 rounds to
1.0 and was masked, which collapsed training. Every similarity, mask and loss
computation here therefore first upcasts to
``jnp.promote_types(dtype, float32)``: float32 for bf16/f16/f32 inputs,
float64 for f64 inputs. Gradients flow back through the cast, so cotangents
reach the caller in the input dtype.

Batch layout
------------
One global batch. Row ``i`` is a query and column ``k`` a candidate.
  rows:    z_q [R, D] (L2-normalized), row_valid [R] bool,
           pos_cid [R] int (column of the row's positive; -1 = invalid row),
           q_key [R] or [R, K] int (query content key)
  columns: z_c [C, D] (L2-normalized), c_valid [C] bool,
           c_key [C] or [C, K] int (candidate content key),
           c_is_explicit [C] bool (explicit hard negative, not any row's positive),
           c_owner [C] int (owner row of an explicit negative, -1 otherwise),
           c_is_label_pool [C] bool
A row is usable (``row_ok``) iff it is valid, its ``pos_cid`` is in range, and
that positive column is valid. Only usable rows define in-batch positives.

Masks
-----
Boolean [R, C], True = excluded from row i's softmax denominator. Masks are
computed once at full dimension under ``stop_gradient`` and reused for every
MRL dimension. A row's own positive column is never masked.
  (a) validity: column invalid, or row not usable.
  (b) exact target duplicate: ``c_key[k] == c_key[pos_cid[i]]``.
  (c) exact source duplicate: k is the positive of a usable row j != i with
      ``q_key[j] == q_key[i]``.
  (d) tau_src: k is the positive of a usable row j != i with
      ``cos(z_q[i], z_q[j]) > tau_src``. In-batch positive columns only; the
      explicit negatives of near-duplicate queries stay in.
  (e) tau_tgt: ``cos(z_c[pos_cid[i]], z_c[k]) > tau_tgt``, k != pos. Applies to
      in-batch positive columns; label-pool columns are always exempt and explicit-negative
      columns are exempt unless ``tau_tgt_explicit`` (the paper masks them too; our explicit
      negatives are constructed to be close to the positive -- edit source images cos ~0.99,
      referring-expression crops, mined near-miss answers,
      so the default keeps them).
  (f) private visibility: an explicit-negative column is visible only to its
      owner row.
Guards:
  * Row guard: if (d) | (e) would remove more than ``guard_row_frac`` of the
    negatives that survive (a)(b)(c)(f), the tau masks are dropped for that
    row. "More than" is a strict comparison, done exactly in integers (the
    fraction is taken as a rational with denominator <= 1000).
  * Batch guard: if the mean of ``cos(z_c[pos_i], z_c[k])``, over usable rows
    i and valid in-batch positive columns k != pos_i, exceeds
    ``guard_batch_cos``, tau masks are disabled for the whole batch.
  * Rows left with fewer than ``n_min_negs`` unmasked negatives are excluded
    from the loss.

Memory: no R x R x C tensor
---------------------------
Masks (c) and (d) say "k is the positive of some row j related to row i".
Instead of the R x R x C incidence (or an R x R x C matmul), each chunk of
B = ``chunk_rows`` rows builds the boolean relation dup[B, R] ("row j
duplicates row i") and maps rows to their positive columns with ONE
scatter-add: ``zeros([B, C]).at[:, pos_cid].add(dup) > 0``. Rows that share a
positive column (label pool) simply add twice. The float similarity blocks
used by the masks (``z_q[i] z_q^T`` for (d), ``z_c[pos_i] z_c^T`` for (e)) are
also built per chunk, so peak memory is O(B * (R + C)) floats plus the
boolean [R, C] masks. The loss runs chunk by chunk under ``jax.lax.map``, with
each chunk under ``jax.checkpoint``: one [B, C] logit block exists at a time
in the forward pass, and the backward pass recomputes it.

Dead slots
----------
Padding rows and columns may hold garbage, even NaN. They are handled like
this:
  * Their embeddings are replaced by zeros with ``jnp.where`` BEFORE any
    arithmetic. Their cotangent is then exactly 0, and ``0 * NaN`` can never
    leak into a valid row's gradient.
  * Gathers use clamped indices.
  * Masked logits use the finite ``mask_value``, never -inf, so a fully
    masked row stays finite in value and gradient.
  * Excluded rows are dropped with ``where``, not by multiplying with 0.
CoSENT does the same for ``z_g`` rows that no valid entry references.

Keys
----
Keys are compared exactly: all trailing components of [N, K] keys must match.
With ``jax_enable_x64`` off, JAX silently truncates int64 to int32. In that
case, pass 64-bit keys as [N, 2] int32 halves (``split_key64``, host side).

jit
---
``LossConfig`` is registered as a static pytree, so ``jax.jit(infonce_loss)``
works with ``cfg=`` passed directly. ``functools.partial`` also works.
"""

from __future__ import annotations

import dataclasses
import math
from fractions import Fraction
from typing import NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

__all__ = [
    "LossConfig",
    "MaskInfo",
    "compute_masks",
    "infonce_loss",
    "cosent_loss",
    "KDConfig",
    "kd_loss",
    "teacher_fn_gate",
    "QueueConfig",
    "queue_masks",
    "feat_distill_loss",
    "project_log_logit_scale",
    "split_key64",
]


@dataclasses.dataclass(frozen=True)
class LossConfig:
    tau_src: Optional[float] = None
    tau_tgt: Optional[float] = None
    tau_tgt_explicit: bool = False      # tau_tgt also masks explicit-negative columns (paper semantics)
    visibility: str = "shared"          # "shared" | "private"
    n_min_negs: int = 8
    guard_row_frac: float = 0.2
    guard_batch_cos: float = 0.9
    chunk_rows: int = 1024
    mrl_dims: Tuple[int, ...] = ()      # () = full dimension only
    mask_value: float = -1e9

    def __post_init__(self):
        if self.visibility not in ("shared", "private"):
            raise ValueError(f"visibility must be 'shared' or 'private', got {self.visibility!r}")
        for name in ("tau_src", "tau_tgt"):
            v = getattr(self, name)
            if v is not None:
                if isinstance(v, bool) or not math.isfinite(float(v)):
                    raise ValueError(f"{name} must be None or a finite float, got {v!r}")
                object.__setattr__(self, name, float(v))
        if isinstance(self.n_min_negs, bool) or int(self.n_min_negs) != self.n_min_negs \
                or self.n_min_negs < 0:
            raise ValueError(f"n_min_negs must be a non-negative int, got {self.n_min_negs!r}")
        object.__setattr__(self, "n_min_negs", int(self.n_min_negs))
        if not 0.0 <= float(self.guard_row_frac) <= 1.0:
            raise ValueError(f"guard_row_frac must be in [0, 1], got {self.guard_row_frac!r}")
        object.__setattr__(self, "guard_row_frac", float(self.guard_row_frac))
        if not math.isfinite(float(self.guard_batch_cos)):
            raise ValueError(f"guard_batch_cos must be finite, got {self.guard_batch_cos!r}")
        object.__setattr__(self, "guard_batch_cos", float(self.guard_batch_cos))
        if isinstance(self.chunk_rows, bool) or int(self.chunk_rows) != self.chunk_rows \
                or self.chunk_rows < 1:
            raise ValueError(f"chunk_rows must be a positive int, got {self.chunk_rows!r}")
        object.__setattr__(self, "chunk_rows", int(self.chunk_rows))
        dims = tuple(int(d) for d in self.mrl_dims)
        if any(d < 1 for d in dims) or len(set(dims)) != len(dims):
            raise ValueError(f"mrl_dims must be unique positive ints, got {self.mrl_dims!r}")
        object.__setattr__(self, "mrl_dims", dims)
        mv = float(self.mask_value)
        if not math.isfinite(mv) or mv >= 0:
            raise ValueError(f"mask_value must be finite and negative (never -inf), got {mv!r}")
        object.__setattr__(self, "mask_value", mv)


jax.tree_util.register_static(LossConfig)


class MaskInfo(NamedTuple):
    """Output of ``compute_masks``. Every field is a jax array (a pytree, so jit-friendly)."""
    mask: jax.Array                 # [R, C] bool, True = excluded (positive never True)
    include: jax.Array              # [R] bool, row contributes to the loss
    row_ok: jax.Array               # [R] bool, valid row with an in-range, valid positive
    pos_safe: jax.Array             # [R] int32, pos_cid clamped into [0, C)
    n_negs: jax.Array               # [R] int32, unmasked negatives per row
    row_guard: jax.Array            # [R] bool, row guard fired (tau masks dropped)
    tau_applied: jax.Array          # [R] bool, tau masks applied to this row
    batch_guard: jax.Array          # [] bool, batch guard fired (tau disabled)
    mean_pos_pair_cos: jax.Array    # [] mean cos(z_c[pos_i], z_c[k]) behind the batch guard
    frac_masked_exact: jax.Array    # [] (b)|(c) over (usable row, valid non-positive col) pairs
    frac_masked_tau_src: jax.Array  # [] applied (d) (not already masked) over the same pairs
    frac_masked_tau_tgt: jax.Array  # [] applied (e) (not already masked) over the same pairs


def split_key64(keys) -> np.ndarray:
    """Host-side: int64/uint64 keys [N] -> [N, 2] int32 (hi, lo); equality is preserved exactly."""
    k = np.asarray(keys)
    if k.dtype.kind not in "iu":
        raise TypeError(f"keys must be an integer array, got dtype {k.dtype}")
    u = k.astype(np.uint64) if k.dtype.kind == "u" else k.astype(np.int64).view(np.uint64)
    hi = (u >> np.uint64(32)).astype(np.uint32).view(np.int32)
    lo = (u & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    return np.stack([hi, lo], axis=-1)


def project_log_logit_scale(x, lo: float = math.log(10.0), hi: float = math.log(50.0)):
    """Project the (log) logit scale back into [lo, hi] after an optimizer update."""
    return jnp.clip(x, lo, hi)


# Internal helpers.
def _float_dtype(*arrays):
    dt = jnp.dtype(jnp.float32)
    for a in arrays:
        dt = jnp.promote_types(dt, a.dtype)
    if not jnp.issubdtype(dt, jnp.floating):
        raise TypeError(f"embeddings must be floating point, got {[a.dtype for a in arrays]}")
    return dt


def _l2_normalize(x):
    """NaN-safe: x / sqrt(max(sum(x^2), 1e-12))."""
    return x / jnp.sqrt(jnp.maximum(jnp.sum(x * x, axis=-1, keepdims=True), 1e-12))


def _as_keys(key, n: int, name: str):
    k = jnp.asarray(key)
    if k.ndim == 1:
        k = k[:, None]
    if k.ndim != 2 or k.shape[0] != n:
        raise ValueError(f"{name} must have shape [{n}] or [{n}, K], got {jnp.shape(key)}")
    return k


def _keys_equal(a, b):
    return jnp.all(a == b, axis=-1)


def _as_vec(x, n: int, name: str, dtype):
    v = jnp.asarray(x).astype(dtype)
    if v.shape != (n,):
        raise ValueError(f"{name} must have shape [{n}], got {v.shape}")
    return v


def _to_chunks(x, n_chunks: int, chunk: int, fill):
    pad = n_chunks * chunk - x.shape[0]
    if pad:
        x = jnp.concatenate([x, jnp.full((pad,) + x.shape[1:], fill, dtype=x.dtype)], axis=0)
    return x.reshape((n_chunks, chunk) + x.shape[1:])


def _from_chunks(x, n: int):
    return x.reshape((-1,) + x.shape[2:])[:n]


def compute_masks(z_q, z_c, *, row_valid, pos_cid, q_key, c_valid, c_key, c_is_explicit,
                  c_owner, c_is_label_pool, cfg: LossConfig = LossConfig()) -> MaskInfo:
    """Build the [R, C] exclusion mask, guards and inclusion set (no gradients)."""
    z_q = jnp.asarray(z_q)
    z_c = jnp.asarray(z_c)
    if z_q.ndim != 2 or z_c.ndim != 2 or z_q.shape[1] != z_c.shape[1]:
        raise ValueError(f"need z_q [R, D] and z_c [C, D], got {z_q.shape} and {z_c.shape}")
    R, _ = z_q.shape
    C = z_c.shape[0]
    dtype = _float_dtype(z_q, z_c)

    row_valid = _as_vec(row_valid, R, "row_valid", bool)
    pos = _as_vec(pos_cid, R, "pos_cid", jnp.int32)
    c_valid = _as_vec(c_valid, C, "c_valid", bool)
    c_is_explicit = _as_vec(c_is_explicit, C, "c_is_explicit", bool)
    c_owner = _as_vec(c_owner, C, "c_owner", jnp.int32)
    c_is_label_pool = _as_vec(c_is_label_pool, C, "c_is_label_pool", bool)
    q_key = _as_keys(q_key, R, "q_key")
    c_key = _as_keys(c_key, C, "c_key")   # q_key and c_key are never compared to each other

    in_range = (pos >= 0) & (pos < C)
    pos_safe = jnp.where(in_range, pos, 0)
    row_ok = row_valid & in_range & c_valid[pos_safe]

    sg = jax.lax.stop_gradient
    zq = jnp.where(row_ok[:, None], sg(z_q).astype(dtype), 0)     # upcast BEFORE any cosine
    zc = jnp.where(c_valid[:, None], sg(z_c).astype(dtype), 0)

    col_ids = jnp.arange(C, dtype=jnp.int32)
    row_ids = jnp.arange(R, dtype=jnp.int32)
    is_pos_col = jnp.zeros((C,), jnp.int32).at[pos_safe].add(row_ok.astype(jnp.int32)) > 0
    private = cfg.visibility == "private"
    tau_src, tau_tgt = cfg.tau_src, cfg.tau_tgt

    def rows_to_pos_cols(rel):
        """rel [B, R] bool ("row j related to row i", rows j already usable) -> [B, C] bool
        ("column k is the positive of some related j"). One scatter-add, no R x R x C."""
        hits = jnp.zeros((rel.shape[0], C), jnp.int32).at[:, pos_safe].add(rel.astype(jnp.int32))
        return hits > 0

    def body(xs):
        zq_b, ok_b, pos_b, qk_b, ids_b = xs
        n_b = zq_b.shape[0]
        is_pos = ok_b[:, None] & (col_ids[None, :] == pos_b[:, None])               # [B, C]
        pair_valid = ok_b[:, None] & c_valid[None, :]                                # not (a)
        other = ok_b[:, None] & row_ok[None, :] & (ids_b[:, None] != row_ids[None, :])  # [B, R]

        exact_tgt = _keys_equal(c_key[None, :, :], c_key[pos_b][:, None, :])        # (b)
        exact_src = rows_to_pos_cols(other & _keys_equal(qk_b[:, None, :], q_key[None, :, :]))  # (c)
        base = ~pair_valid | exact_tgt | exact_src
        if private:                                                                  # (f)
            base = base | (c_is_explicit[None, :] & (c_owner[None, :] != ids_b[:, None]))
        base = base & ~is_pos
        live = ~base & ~is_pos            # negatives surviving (a)(b)(c)(f)

        cos_tgt = zc[pos_b] @ zc.T                                                   # [B, C]
        if tau_src is not None:                                                      # (d)
            m_src = rows_to_pos_cols(other & ((zq_b @ zq.T) > tau_src))
        else:
            m_src = jnp.zeros((n_b, C), bool)
        if tau_tgt is not None:                                                      # (e)
            m_tgt = ok_b[:, None] & ~c_is_label_pool[None, :] & (cos_tgt > tau_tgt)
            if not cfg.tau_tgt_explicit:
                m_tgt = m_tgt & ~c_is_explicit[None, :]
        else:
            m_tgt = jnp.zeros((n_b, C), bool)
        src_new = m_src & live
        tgt_new = m_tgt & live
        tau = src_new | tgt_new

        cand = pair_valid & ~is_pos
        pos_pairs = ok_b[:, None] & is_pos_col[None, :] & c_valid[None, :] & ~is_pos
        i32 = jnp.int32
        stats = (
            jnp.sum(cand, axis=-1, dtype=i32),
            jnp.sum((exact_tgt | exact_src) & cand, axis=-1, dtype=i32),
            jnp.sum(live, axis=-1, dtype=i32),
            jnp.sum(src_new, axis=-1, dtype=i32),
            jnp.sum(tgt_new, axis=-1, dtype=i32),
            jnp.sum(tau, axis=-1, dtype=i32),
            jnp.sum(jnp.where(pos_pairs, cos_tgt, 0), axis=-1),
            jnp.sum(pos_pairs, axis=-1, dtype=i32),
        )
        return base, tau, stats

    chunk = max(1, min(cfg.chunk_rows, R))
    n_chunks = -(-R // chunk)
    xs = (
        _to_chunks(zq, n_chunks, chunk, 0),
        _to_chunks(row_ok, n_chunks, chunk, False),
        _to_chunks(pos_safe, n_chunks, chunk, 0),
        _to_chunks(q_key, n_chunks, chunk, 0),
        _to_chunks(row_ids, n_chunks, chunk, -1),
    )
    base, tau, stats = jax.lax.map(body, xs)
    base = _from_chunks(base, R)
    tau = _from_chunks(tau, R)
    n_cand, n_exact, n_live, n_src, n_tgt, n_tau, pp_sum, pp_cnt = (
        _from_chunks(s, R) for s in stats)

    pp_total = jnp.sum(pp_cnt)
    mean_pos_pair_cos = jnp.sum(pp_sum) / jnp.maximum(pp_total, 1).astype(dtype)
    batch_guard = (pp_total > 0) & (mean_pos_pair_cos > cfg.guard_batch_cos)

    frac = Fraction(cfg.guard_row_frac).limit_denominator(1000)
    row_guard = row_ok & ~batch_guard & (n_tau * frac.denominator > n_live * frac.numerator)
    tau_applied = row_ok & ~batch_guard & ~row_guard
    mask = base | (tau & tau_applied[:, None])
    n_negs = n_live - jnp.where(tau_applied, n_tau, 0)
    include = row_ok & (n_negs >= cfg.n_min_negs)

    denom = jnp.maximum(jnp.sum(n_cand), 1).astype(dtype)
    return MaskInfo(
        mask=mask,
        include=include,
        row_ok=row_ok,
        pos_safe=pos_safe,
        n_negs=n_negs,
        row_guard=row_guard,
        tau_applied=tau_applied,
        batch_guard=batch_guard,
        mean_pos_pair_cos=mean_pos_pair_cos,
        frac_masked_exact=jnp.sum(n_exact) / denom,
        frac_masked_tau_src=jnp.sum(jnp.where(tau_applied, n_src, 0)) / denom,
        frac_masked_tau_tgt=jnp.sum(jnp.where(tau_applied, n_tgt, 0)) / denom,
    )


def _infonce_rows_extra(zq, zc, scale, mask, pos_safe, chunk: int, mask_value, xz, xmask):
    """``_infonce_rows`` with extra negative-only columns ``xz`` [Q, D] (masked by ``xmask`` [R, Q]; constants, no
    gradient) after the C batch columns. Returns (loss, top1_col over C + Q, pos_cos, top1_neg_cos, top1_neg_cos over
    the batch columns alone)."""
    R = zq.shape[0]
    C = zc.shape[0]
    col_ids = jnp.arange(C, dtype=jnp.int32)
    mask_value = jnp.asarray(mask_value, zq.dtype)
    neg_inf = jnp.asarray(-jnp.inf, zq.dtype)
    xz = jax.lax.stop_gradient(xz)
    hi = jax.lax.Precision.HIGHEST

    def body(xs):
        zq_b, m_b, mx_b, pos_b = xs
        sims = jax.lax.dot_general(zq_b, zc, (((1,), (1,)), ((), ())), precision=hi)            # [B, C]
        sims_x = jax.lax.dot_general(zq_b, xz, (((1,), (1,)), ((), ())), precision=hi)          # [B, Q]
        logits = jnp.where(m_b, mask_value, scale * sims)
        logits_x = jnp.where(mx_b, mask_value, scale * sims_x)
        lse = jax.nn.logsumexp(jnp.concatenate([logits, logits_x], axis=-1), axis=-1)
        pos_logit = jnp.take_along_axis(logits, pos_b[:, None], axis=-1)[:, 0]
        loss = lse - pos_logit
        s = jax.lax.stop_gradient(sims)
        sx = jax.lax.stop_gradient(sims_x)
        s_unmasked = jnp.where(m_b, neg_inf, s)
        sx_unmasked = jnp.where(mx_b, neg_inf, sx)
        top1 = jnp.argmax(jnp.concatenate([s_unmasked, sx_unmasked], axis=-1), axis=-1).astype(jnp.int32)
        pos_cos = jnp.take_along_axis(s, pos_b[:, None], axis=-1)[:, 0]
        is_pos = col_ids[None, :] == pos_b[:, None]
        top1_neg_in = jnp.max(jnp.where(is_pos, neg_inf, s_unmasked), axis=-1)
        top1_neg = jnp.maximum(top1_neg_in, jnp.max(sx_unmasked, axis=-1))
        return loss, top1, pos_cos, top1_neg, top1_neg_in

    body = jax.checkpoint(body, prevent_cse=False)
    n_chunks = -(-R // chunk)
    xs = (
        _to_chunks(zq, n_chunks, chunk, 0),
        _to_chunks(mask, n_chunks, chunk, True),
        _to_chunks(xmask, n_chunks, chunk, True),
        _to_chunks(pos_safe, n_chunks, chunk, 0),
    )
    outs = jax.lax.map(body, xs)
    return tuple(_from_chunks(o, R) for o in outs)


def _infonce_rows(zq, zc, scale, mask, pos_safe, chunk: int, mask_value):
    """Per-row InfoNCE loss plus no-grad row stats, in checkpointed row chunks.

    Returns (loss [R], top1_col [R], pos_cos [R], top1_neg_cos [R]; -inf if no negative).
    """
    R = zq.shape[0]
    C = zc.shape[0]
    col_ids = jnp.arange(C, dtype=jnp.int32)
    mask_value = jnp.asarray(mask_value, zq.dtype)
    neg_inf = jnp.asarray(-jnp.inf, zq.dtype)

    def body(xs):
        zq_b, m_b, pos_b = xs
        # PIN the precision. zq/zc are float32 here, so HIGHEST is a real 6-pass bf16 decomposition and buys
        # real accuracy on the similarity matrix the whole objective is built from. Leaving it to the global
        # default was safe only while that default was "float32": the 2026-09-22 measurement wants the LLM's
        # bf16 dots to drop to DEFAULT (where HIGHEST buys nothing, both operands being bf16) and this matmul
        # must not follow them down. A no-op under the old global setting.
        sims = jax.lax.dot_general(zq_b, zc, (((zq_b.ndim - 1,), (1,)), ((), ())),
                                   precision=jax.lax.Precision.HIGHEST)       # [B, C]
        logits = jnp.where(m_b, mask_value, scale * sims)
        lse = jax.nn.logsumexp(logits, axis=-1)
        pos_logit = jnp.take_along_axis(logits, pos_b[:, None], axis=-1)[:, 0]
        loss = lse - pos_logit
        s = jax.lax.stop_gradient(sims)
        s_unmasked = jnp.where(m_b, neg_inf, s)
        top1 = jnp.argmax(s_unmasked, axis=-1).astype(jnp.int32)             # scale > 0: same argmax
        pos_cos = jnp.take_along_axis(s, pos_b[:, None], axis=-1)[:, 0]
        is_pos = col_ids[None, :] == pos_b[:, None]
        top1_neg = jnp.max(jnp.where(is_pos, neg_inf, s_unmasked), axis=-1)
        return loss, top1, pos_cos, top1_neg

    body = jax.checkpoint(body, prevent_cse=False)
    n_chunks = -(-R // chunk)
    xs = (
        _to_chunks(zq, n_chunks, chunk, 0),
        _to_chunks(mask, n_chunks, chunk, True),
        _to_chunks(pos_safe, n_chunks, chunk, 0),
    )
    outs = jax.lax.map(body, xs)
    return tuple(_from_chunks(o, R) for o in outs)


def infonce_loss(z_q, z_c, logit_scale, *, row_valid, pos_cid, q_key, c_valid, c_key,
                 c_is_explicit, c_owner, c_is_label_pool, cfg: LossConfig = LossConfig(),
                 masks: Optional[MaskInfo] = None, extra=None):
    """Masked InfoNCE over one global batch, with optional MRL.

    ``logit_scale``: positive scalar (already exponentiated); gradients flow to it.
    ``masks``: optionally a precomputed ``compute_masks`` result for the same batch
    (masks are always a full-dimension, no-gradient quantity).
    For each d in ``cfg.mrl_dims`` (or just D when empty) the loss is
      loss_d = sum_{included i} [logsumexp(logits_i) - logits_i[pos_i]] / max(n_included, 1)
    with ``logits = logit_scale * z_q z_c^T``, masked entries set to ``mask_value``, and
    MRL dims truncated to d and renormalized NaN-safely. Total = mean over dims.
    ``extra`` = (x_z [Q, D], x_mask [R, Q] bool, x_valid [Q] bool) or None: negative-only columns appended to every
    row's denominator (the cross-batch queue, ``queue_masks``); constants, no gradient; MRL truncates them like the
    batch columns. None (default) = the loss and metrics are exactly what they were.
    Returns ``(loss, metrics)``. Metrics are measured at the full dimension.
    """
    z_q = jnp.asarray(z_q)
    z_c = jnp.asarray(z_c)
    if z_q.ndim != 2 or z_c.ndim != 2 or z_q.shape[1] != z_c.shape[1]:
        raise ValueError(f"need z_q [R, D] and z_c [C, D], got {z_q.shape} and {z_c.shape}")
    R, D = z_q.shape
    C = z_c.shape[0]
    dtype = _float_dtype(z_q, z_c)
    dims = cfg.mrl_dims if cfg.mrl_dims else (D,)
    for d in dims:
        if not 1 <= d <= D:
            raise ValueError(f"mrl_dims entry {d} outside [1, {D}]")

    if masks is None:
        masks = compute_masks(z_q, z_c, row_valid=row_valid, pos_cid=pos_cid, q_key=q_key,
                              c_valid=c_valid, c_key=c_key, c_is_explicit=c_is_explicit,
                              c_owner=c_owner, c_is_label_pool=c_is_label_pool, cfg=cfg)
    if masks.mask.shape != (R, C):
        raise ValueError(f"masks.mask has shape {masks.mask.shape}, expected {(R, C)}")
    masks = jax.tree_util.tree_map(jax.lax.stop_gradient, masks)
    c_valid_b = _as_vec(c_valid, C, "c_valid", bool)

    # Upcast, then zero dead slots before any arithmetic (keeps NaN garbage out of gradients).
    zq = jnp.where(masks.row_ok[:, None], z_q.astype(dtype), 0)
    zc = jnp.where(c_valid_b[:, None], z_c.astype(dtype), 0)
    scale = jnp.reshape(jnp.asarray(logit_scale), ()).astype(dtype)

    include = masks.include
    n_inc = jnp.sum(include, dtype=jnp.int32)
    n_inc_f = jnp.maximum(n_inc, 1).astype(dtype)
    chunk = max(1, min(cfg.chunk_rows, R))
    renorm = bool(cfg.mrl_dims)
    if extra is not None:
        x_z, x_mask, x_valid = extra
        x_z = jnp.asarray(x_z)
        Q = x_z.shape[0]
        if x_z.ndim != 2 or x_z.shape[1] != D:
            raise ValueError(f"extra columns must be [Q, {D}], got {x_z.shape}")
        x_mask = jax.lax.stop_gradient(jnp.asarray(x_mask, bool))
        if x_mask.shape != (R, Q):
            raise ValueError(f"extra mask has shape {x_mask.shape}, expected {(R, Q)}")
        x_valid_b = _as_vec(x_valid, Q, "x_valid", bool)
        xz = jnp.where(x_valid_b[:, None], jax.lax.stop_gradient(x_z).astype(dtype), 0)   # dead slots: zeros first
        x_mask = x_mask | ~x_valid_b[None, :]

    def rows(zq_d, zc_d, scale_d, d):
        if extra is None:
            return _infonce_rows(zq_d, zc_d, scale_d, masks.mask, masks.pos_safe, chunk, cfg.mask_value)
        xz_d = _l2_normalize(xz[:, :d]) if renorm else xz
        return _infonce_rows_extra(zq_d, zc_d, scale_d, masks.mask, masks.pos_safe, chunk, cfg.mask_value, xz_d,
                                   x_mask)

    per_dim = []
    full_stats = None
    for d in dims:
        if renorm:
            zq_d, zc_d = _l2_normalize(zq[:, :d]), _l2_normalize(zc[:, :d])
        else:
            zq_d, zc_d = zq, zc
        row_loss, *stats = rows(zq_d, zc_d, scale, d)
        per_dim.append(jnp.sum(jnp.where(include, row_loss, 0)) / n_inc_f)
        if d == D and full_stats is None:
            full_stats = tuple(stats)
    loss = jnp.mean(jnp.stack(per_dim))

    sg = jax.lax.stop_gradient
    if full_stats is None:  # MRL without the full dimension: one extra no-grad pass for metrics
        _, *stats = rows(sg(zq), sg(zc), sg(scale), D)
        full_stats = tuple(stats)
    top1, pos_cos, top1_neg = full_stats[:3]
    has_neg = include & (masks.n_negs > 0)
    metrics = {
        "loss": loss,
        "loss_per_dim": jnp.stack(per_dim),
        "n_rows_included": n_inc,
        "n_rows_excluded": jnp.sum(masks.row_ok & ~include, dtype=jnp.int32),
        "frac_masked_exact": masks.frac_masked_exact,
        "frac_masked_tau_src": masks.frac_masked_tau_src,
        "frac_masked_tau_tgt": masks.frac_masked_tau_tgt,
        "n_guard_rows": jnp.sum(masks.row_guard, dtype=jnp.int32),
        "batch_guard_triggered": masks.batch_guard,
        "acc_at_1": jnp.sum(include & (top1 == masks.pos_safe)) / n_inc_f,
        "mean_pos_cos": jnp.sum(jnp.where(include, pos_cos, 0)) / n_inc_f,
        "mean_top1_neg_cos": jnp.sum(jnp.where(has_neg, top1_neg, 0))
        / jnp.maximum(jnp.sum(has_neg), 1).astype(dtype),
        "mean_pos_pair_cos": masks.mean_pos_pair_cos,
    }
    if extra is not None:
        top1_neg_in = full_stats[3]
        x_live = jnp.sum(~x_mask, axis=-1, dtype=jnp.int32)
        n_xv = jnp.sum(x_valid_b, dtype=jnp.int32)
        live_sum = jnp.sum(jnp.where(include, x_live, 0))
        pairs = n_inc * n_xv
        metrics.update({
            "queue_valid": n_xv,                                                      # filled entries this step
            "queue_live": live_sum / n_inc_f,                                         # visible entries per row
            "queue_frac_masked": (pairs - live_sum) / jnp.maximum(pairs, 1).astype(dtype),
            # rows whose hardest negative is a queue entry
            "queue_hardest": jnp.sum(include & (x_live > 0) & (top1_neg > top1_neg_in)) / n_inc_f,
        })
    metrics = {k: (v if k == "loss" else sg(v)) for k, v in metrics.items()}
    return loss, metrics


@dataclasses.dataclass(frozen=True)
class KDConfig:
    """Distillation of a teacher's in-batch similarity distribution (``kd_loss``); total = InfoNCE + weight * KD.

    ``feat_weight`` > 0 adds feature distillation through a linear head (``feat_distill_loss``, 2026-10-05):
    total += feat_weight * FD. 0 (default) = off: no head, the programs and the loss are what they were.

    ``dkd`` (2026-10-09) decouples each KL as in Decoupled KD (Zhao et al., CVPR 2022): the classical KL is exactly
    TCKD + (1 - p(pos)) * NCKD, where TCKD compares the positive-vs-rest split and NCKD the distributions over the
    negatives alone, so the teacher's ranking of the negatives is scaled down whenever it is confident about the
    positive. With ``dkd`` the term is dkd_alpha * TCKD + dkd_beta * NCKD instead (per direction; see kd_loss).
    False (default) = the classical KL: the loss is what it was.

    ``fn_gate`` (2026-10-17) uses the same teacher vectors for teacher-gated false negatives (``teacher_fn_gate``): a
    column the teacher scores at least as high as the row's labelled positive (minus ``fn_margin``) leaves that row's
    InfoNCE denominator; the distillation term keeps it. ``fn_row_frac`` is the row guard. False (default) = off: the
    masks and the loss are what they were."""
    weight: float = 0.5
    tau_teacher: float = 0.02       # teacher logits = cos_teacher / tau_teacher
    mode: str = "sym"               # "fwd": KL(p_t || p_s); "sym": KL(p_t || p_s) + KL(p_s || p_t)
    min_cols: int = 2               # a row needs at least this many visible teacher-covered columns
    chunk_rows: int = 1024
    mask_value: float = -1e9
    feat_weight: float = 0.0        # weight of the feature-distillation term; 0 = off
    feat_grad_scale: float = 0.01   # factor on the gradient that reaches the head (see feat_distill_loss)
    feat_gate: bool = True          # the embeddings follow the head only as far as it matches the teacher (ditto)
    dkd: bool = False               # decoupled KD; False = the classical KL
    dkd_alpha: float = 1.0          # weight of TCKD (positive vs the rest) when dkd
    dkd_beta: float = 1.0           # weight of NCKD (the negatives alone) when dkd; the classical KL has 1 - p(pos)
    fn_gate: bool = False           # teacher-gated false negatives in the InfoNCE masks; False = off
    fn_margin: float = 0.0          # gate column k of row i when cos_t(q_i, k) >= cos_t(q_i, pos_i) - fn_margin
    fn_row_frac: float = 0.2        # row guard: no gate for a row where it would remove more than this fraction

    def __post_init__(self):
        if self.mode not in ("fwd", "sym"):
            raise ValueError(f"mode must be 'fwd' or 'sym', got {self.mode!r}")
        for name in ("weight", "tau_teacher", "mask_value"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v!r}")
            object.__setattr__(self, name, v)
        if self.weight < 0 or self.tau_teacher <= 0 or self.mask_value >= 0:
            raise ValueError(f"need weight >= 0, tau_teacher > 0, mask_value < 0: {self}")
        for name in ("feat_weight", "feat_grad_scale"):
            v = float(getattr(self, name))
            if not math.isfinite(v):
                raise ValueError(f"{name} must be finite, got {v!r}")
            object.__setattr__(self, name, v)
        if self.feat_weight < 0 or not 0 < self.feat_grad_scale <= 1:
            raise ValueError(f"need feat_weight >= 0 and 0 < feat_grad_scale <= 1: {self}")
        if not isinstance(self.dkd, bool):
            raise ValueError(f"dkd must be a bool, got {self.dkd!r}")
        for name in ("dkd_alpha", "dkd_beta"):
            v = float(getattr(self, name))
            if not math.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and >= 0, got {v!r}")
            object.__setattr__(self, name, v)
        if not isinstance(self.fn_gate, bool):
            raise ValueError(f"fn_gate must be a bool, got {self.fn_gate!r}")
        v = float(self.fn_margin)
        if not math.isfinite(v):
            raise ValueError(f"fn_margin must be finite, got {self.fn_margin!r}")
        object.__setattr__(self, "fn_margin", v)
        v = float(self.fn_row_frac)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"fn_row_frac must be in [0, 1], got {self.fn_row_frac!r}")
        object.__setattr__(self, "fn_row_frac", v)
        for name in ("min_cols", "chunk_rows"):
            v = getattr(self, name)
            if isinstance(v, bool) or int(v) != v or int(v) < 1:
                raise ValueError(f"{name} must be a positive int, got {v!r}")
            object.__setattr__(self, name, int(v))


jax.tree_util.register_static(KDConfig)


def _dkd_terms(s, t, vis, pos, mask_value):
    """The two parts of KL(p_t || p_s) and of KL(p_s || p_t) per row (Decoupled KD, Zhao et al. 2022).

    ``s`` / ``t`` [n, C]: student / teacher logits, already ``mask_value`` outside ``vis``; ``pos`` [n] the positive
    column. With b = (p(pos), 1 - p(pos)) and p^ = p renormalised over the visible negatives:
      TCKD = KL(b_t || b_s),  NCKD = KL(p^_t || p^_s)   (forward),  and the same with s and t swapped (reverse),
    so that KL(p_t || p_s) = TCKD_fwd + (1 - p_t(pos)) * NCKD_fwd and KL(p_s || p_t) = TCKD_rev + (1 - p_s(pos)) *
    NCKD_rev. Everything stays finite when a row has no visible negative (its NCKD is 0); the teacher side carries
    no gradient. Returns (tckd_fwd, nckd_fwd, tckd_rev, nckd_rev), each [n]."""
    sg = jax.lax.stop_gradient
    t = sg(t)
    neg = vis & (jnp.arange(s.shape[-1])[None, :] != pos[:, None])
    s_neg = jnp.where(neg, s, mask_value)
    t_neg = jnp.where(neg, t, mask_value)
    lse_s = jax.nn.logsumexp(s, axis=-1)
    lse_t = jax.nn.logsumexp(t, axis=-1)
    lse_sn = jax.nn.logsumexp(s_neg, axis=-1)
    lse_tn = jax.nn.logsumexp(t_neg, axis=-1)
    ls_pos = jnp.take_along_axis(s, pos[:, None], axis=-1)[:, 0] - lse_s       # log p_s(pos)
    lt_pos = jnp.take_along_axis(t, pos[:, None], axis=-1)[:, 0] - lse_t
    ls_rest = lse_sn - lse_s                                                   # log (1 - p_s(pos))
    lt_rest = lse_tn - lse_t
    ps_pos, ps_rest, pt_pos, pt_rest = (jnp.exp(x) for x in (ls_pos, ls_rest, lt_pos, lt_rest))
    tckd_fwd = pt_pos * (lt_pos - ls_pos) + pt_rest * (lt_rest - ls_rest)
    tckd_rev = ps_pos * (ls_pos - lt_pos) + ps_rest * (ls_rest - lt_rest)
    lsn = s_neg - lse_sn[:, None]
    ltn = t_neg - lse_tn[:, None]
    nckd_fwd = jnp.sum(jnp.where(neg, jnp.exp(ltn) * (ltn - lsn), 0), axis=-1)
    nckd_rev = jnp.sum(jnp.where(neg, jnp.exp(lsn) * (lsn - ltn), 0), axis=-1)
    return tckd_fwd, nckd_fwd, tckd_rev, nckd_rev


def kd_loss(z_q, z_c, logit_scale, t_q, t_c, *, masks: MaskInfo, t_row_ok, t_col_ok, c_valid,
            cfg: KDConfig = KDConfig()):
    """Distillation of the teacher's in-batch distribution, at the full dimension, inside the InfoNCE masks.

    ``t_q`` [R, Dt] / ``t_c`` [C, Dt]: teacher embeddings of the rows' queries and of the columns (zeros where
    ``t_row_ok`` / ``t_col_ok`` is False; re-normalised here in float32). Row i takes part iff InfoNCE includes it,
    its teacher query exists and its positive column has a teacher embedding. Its candidate set K_i = the columns
    visible to it in InfoNCE (``~masks.mask``) that have a teacher embedding (at least ``cfg.min_cols``):
      p_t(i, .) = softmax_{K_i}(cos(t_q[i], t_c[k]) / tau_teacher)          (no gradient)
      p_s(i, .) = softmax_{K_i}(logit_scale * cos(z_q[i], z_c[k]))
      kd_i      = KL(p_t || p_s)  [+ KL(p_s || p_t) for mode "sym"]
    With ``cfg.dkd`` each KL is replaced by its decoupled form (``_dkd_terms``):
      kd_i      = a * TCKD_fwd + b * NCKD_fwd  [+ a * TCKD_rev + b * NCKD_rev for mode "sym"],  a / b = dkd_alpha / beta
    loss = mean of kd_i over the rows that take part. Returns ``(loss, metrics)``; the metrics carry no gradient.
    """
    z_q = jnp.asarray(z_q)
    z_c = jnp.asarray(z_c)
    R, C = z_q.shape[0], z_c.shape[0]
    if t_q.shape[0] != R or t_c.shape[0] != C or t_q.shape[1] != t_c.shape[1]:
        raise ValueError(f"teacher shapes {t_q.shape} / {t_c.shape} do not match R={R}, C={C}")
    dtype = _float_dtype(z_q, z_c)
    masks = jax.tree_util.tree_map(jax.lax.stop_gradient, masks)
    c_valid_b = _as_vec(c_valid, C, "c_valid", bool)
    t_row_b = _as_vec(t_row_ok, R, "t_row_ok", bool)
    t_col_b = _as_vec(t_col_ok, C, "t_col_ok", bool) & c_valid_b
    zq = jnp.where(masks.row_ok[:, None], z_q.astype(dtype), 0)
    zc = jnp.where(c_valid_b[:, None], z_c.astype(dtype), 0)
    sg = jax.lax.stop_gradient
    tq = sg(_l2_normalize(jnp.where(t_row_b[:, None], jnp.asarray(t_q).astype(dtype), 0)))
    tc = sg(_l2_normalize(jnp.where(t_col_b[:, None], jnp.asarray(t_c).astype(dtype), 0)))
    scale = jnp.reshape(jnp.asarray(logit_scale), ()).astype(dtype)
    inv_tau = jnp.asarray(1.0 / cfg.tau_teacher, dtype)
    mask_value = jnp.asarray(cfg.mask_value, dtype)
    vis = (~masks.mask) & t_col_b[None, :]                                       # [R, C] bool, no gradient
    n_vis = jnp.sum(vis, axis=1, dtype=jnp.int32)
    part = masks.include & t_row_b & t_col_b[masks.pos_safe] & (n_vis >= cfg.min_cols)
    sym = cfg.mode == "sym"
    hi = jax.lax.Precision.HIGHEST

    def body(xs):
        zq_b, tq_b, vis_b, pos_b = xs
        s = scale * jax.lax.dot_general(zq_b, zc, (((1,), (1,)), ((), ())), precision=hi)
        t = inv_tau * jax.lax.dot_general(tq_b, tc, (((1,), (1,)), ((), ())), precision=hi)
        s = jnp.where(vis_b, s, mask_value)
        t = jnp.where(vis_b, t, mask_value)
        log_ps = s - jax.nn.logsumexp(s, axis=-1, keepdims=True)
        log_pt = sg(t - jax.nn.logsumexp(t, axis=-1, keepdims=True))
        pt = jnp.exp(log_pt)
        ps = jnp.exp(log_ps)
        if cfg.dkd:
            tc_f, nc_f, tc_r, nc_r = _dkd_terms(s, t, vis_b, pos_b, mask_value)
            kd = cfg.dkd_alpha * tc_f + cfg.dkd_beta * nc_f
            if sym:
                kd = kd + cfg.dkd_alpha * tc_r + cfg.dkd_beta * nc_r
        else:
            kd = jnp.sum(jnp.where(vis_b, pt * (log_pt - log_ps), 0), axis=-1)
            if sym:
                kd = kd + jnp.sum(jnp.where(vis_b, ps * (log_ps - log_pt), 0), axis=-1)
        agree = jnp.argmax(sg(s), axis=-1) == jnp.argmax(t, axis=-1)
        pt_pos = jnp.take_along_axis(pt, pos_b[:, None], axis=-1)[:, 0]
        ps_pos = jnp.take_along_axis(sg(ps), pos_b[:, None], axis=-1)[:, 0]
        return kd, agree, pt_pos, ps_pos, jnp.max(pt, axis=-1)

    body = jax.checkpoint(body, prevent_cse=False)
    chunk = max(1, min(cfg.chunk_rows, R))
    n_chunks = -(-R // chunk)
    xs = (_to_chunks(zq, n_chunks, chunk, 0), _to_chunks(tq, n_chunks, chunk, 0),
          _to_chunks(vis, n_chunks, chunk, False), _to_chunks(masks.pos_safe, n_chunks, chunk, 0))
    kd, agree, pt_pos, ps_pos, pt_max = (_from_chunks(o, R) for o in jax.lax.map(body, xs))
    n = jnp.sum(part, dtype=jnp.int32)
    n_f = jnp.maximum(n, 1).astype(dtype)
    loss = jnp.sum(jnp.where(part, kd, 0)) / n_f
    metrics = {
        "kd": loss,
        "kd_rows": n,
        "kd_agree": jnp.sum(part & agree) / n_f,               # student top-1 == teacher top-1 over K_i
        "kd_t_pos": jnp.sum(jnp.where(part, pt_pos, 0)) / n_f,  # teacher probability of the labelled positive
        "kd_s_pos": jnp.sum(jnp.where(part, ps_pos, 0)) / n_f,
        "kd_t_max": jnp.sum(jnp.where(part, pt_max, 0)) / n_f,
        "kd_cols": jnp.sum(jnp.where(part, n_vis, 0)) / n_f,
    }
    return loss, {k: sg(v) for k, v in metrics.items()}


def teacher_fn_gate(masks: MaskInfo, t_q, t_c, *, t_row_ok, t_col_ok, c_valid, c_fn_ok, cfg: KDConfig,
                    n_min_negs: int):
    """Teacher-gated false negatives (2026-10-17): drop from row i's InfoNCE denominator every column the teacher scores
    at least as high as row i's labelled positive.

    Row i is eligible iff InfoNCE includes it (``masks.include``), its teacher query exists and its positive column has a
    teacher vector. Column k != pos_i is gated for an eligible row iff it is still visible (``~masks.mask``), has a
    teacher vector, may be gated at all (``c_fn_ok``; the train step exempts label-pool columns, which are exact, and
    explicit negatives, which the packer gives no teacher vector anyway) and
      cos(t_q[i], t_c[k]) >= cos(t_q[i], t_c[pos_i]) - cfg.fn_margin        (teacher vectors L2-normalised here).
    Row guard: when the gate would remove more than ``cfg.fn_row_frac`` of the row's visible negatives (a strict
    comparison, exact in integers as in ``compute_masks``), the teacher is taken to have failed on that row and nothing
    is gated for it. Rows left with fewer than ``n_min_negs`` negatives leave the loss, as in ``compute_masks``.

    Returns ``(gated MaskInfo, metrics)``: the gate folded into ``mask`` / ``n_negs`` / ``include``, every other field
    unchanged. Nothing here carries a gradient. ``kd_loss`` should keep the UNGATED masks: the teacher's view of these
    columns (close to the positive) is exactly what distillation transfers."""
    sg = jax.lax.stop_gradient
    masks = jax.tree_util.tree_map(sg, masks)
    R, C = masks.mask.shape
    t_q = jnp.asarray(t_q)
    t_c = jnp.asarray(t_c)
    if t_q.shape[0] != R or t_c.shape[0] != C or t_q.shape[1] != t_c.shape[1]:
        raise ValueError(f"teacher shapes {t_q.shape} / {t_c.shape} do not match R={R}, C={C}")
    dtype = _float_dtype(t_q, t_c)
    c_valid_b = _as_vec(c_valid, C, "c_valid", bool)
    t_row_b = _as_vec(t_row_ok, R, "t_row_ok", bool)
    t_col_b = _as_vec(t_col_ok, C, "t_col_ok", bool) & c_valid_b
    gate_ok = _as_vec(c_fn_ok, C, "c_fn_ok", bool) & t_col_b
    tq = sg(_l2_normalize(jnp.where(t_row_b[:, None], t_q.astype(dtype), 0)))
    tc = sg(_l2_normalize(jnp.where(t_col_b[:, None], t_c.astype(dtype), 0)))
    pos = masks.pos_safe
    elig = masks.include & t_row_b & t_col_b[pos]
    col_ids = jnp.arange(C, dtype=jnp.int32)
    margin = jnp.asarray(cfg.fn_margin, dtype)
    hi = jax.lax.Precision.HIGHEST

    def body(xs):
        tq_b, m_b, pos_b, el_b = xs
        t = jax.lax.dot_general(tq_b, tc, (((1,), (1,)), ((), ())), precision=hi)             # [B, C]
        t_pos = jnp.take_along_axis(t, pos_b[:, None], axis=-1)[:, 0]
        gate = (el_b[:, None] & gate_ok[None, :] & ~m_b & (col_ids[None, :] != pos_b[:, None])
                & (t >= (t_pos - margin)[:, None]))
        return gate, jnp.sum(gate, axis=-1, dtype=jnp.int32)

    chunk = max(1, min(cfg.chunk_rows, R))
    n_chunks = -(-R // chunk)
    xs = (_to_chunks(tq, n_chunks, chunk, 0), _to_chunks(masks.mask, n_chunks, chunk, True),
          _to_chunks(pos, n_chunks, chunk, 0), _to_chunks(elig, n_chunks, chunk, False))
    gate, n_gate = (_from_chunks(o, R) for o in jax.lax.map(body, xs))

    frac = Fraction(cfg.fn_row_frac).limit_denominator(1000)
    guard = elig & (n_gate * frac.denominator > masks.n_negs * frac.numerator)
    applied = elig & ~guard
    n_cut = jnp.where(applied, n_gate, 0)
    n_negs = masks.n_negs - n_cut
    include = masks.include & (n_negs >= n_min_negs)
    gated = masks._replace(mask=masks.mask | (gate & applied[:, None]), n_negs=n_negs, include=include)

    hit = applied & (n_gate > 0)
    n_hit = jnp.sum(hit, dtype=jnp.int32)
    n_live = jnp.sum(jnp.where(elig, masks.n_negs, 0))
    metrics = {
        "fn_rows": jnp.sum(elig, dtype=jnp.int32),                     # rows the gate looked at
        "fn_rows_hit": n_hit,                                          # rows that lost at least one column
        "fn_rows_guarded": jnp.sum(guard, dtype=jnp.int32),            # rows where the guard switched the gate off
        "fn_rows_dropped": jnp.sum(masks.include & ~include, dtype=jnp.int32),
        "fn_frac_masked": jnp.sum(n_cut) / jnp.maximum(n_live, 1).astype(dtype),
        "fn_cols_per_hit_row": jnp.sum(n_cut) / jnp.maximum(n_hit, 1).astype(dtype),
    }
    return gated, {k: sg(v) for k, v in metrics.items()}


@dataclasses.dataclass(frozen=True)
class QueueConfig:
    """Cross-batch negative queue (2026-10-17; the cross-batch memory of Wang et al., CVPR 2020, without a momentum
    encoder): the positives of earlier steps of the SAME dataset, with their query vectors and content keys, join every
    row's InfoNCE denominator as extra negative-only columns (no gradient into them). ``size`` = entries over the whole
    job (each host holds size / n_hosts of them, the rows it contributed itself); 0 = off. The masks of the entries are
    ``queue_masks``; the distillation term never sees them."""
    size: int = 0

    def __post_init__(self):
        if isinstance(self.size, bool) or int(self.size) != self.size or int(self.size) < 0:
            raise ValueError(f"size must be a non-negative int, got {self.size!r}")
        object.__setattr__(self, "size", int(self.size))


jax.tree_util.register_static(QueueConfig)


def queue_masks(z_q, z_c, masks: MaskInfo, *, q_key, c_key, c_valid, x_zq, x_zc, x_ck, x_qk, x_valid,
                cfg: LossConfig = LossConfig()):
    """[R, Q] exclusion mask (True = excluded) of the queue columns of one batch (``QueueConfig``).

    Entry k is the positive of a row of an earlier step: its embedding ``x_zc[k]``, its content key ``x_ck[k]``, that
    row's query embedding ``x_zq[k]`` and query key ``x_qk[k]``. The in-batch rules (b)-(e) of ``compute_masks`` apply
    with the entry standing in for another row's positive. For a usable row i (``masks.row_ok``) entry k is excluded
    when it is invalid (``~x_valid[k]``) or
      (b) x_ck[k] == c_key[pos_i]                      the same target content as row i's positive,
      (c) x_qk[k] == q_key[i]                          the same query content (its positive answers row i too),
      (d) cos(z_q[i], x_zq[k]) > tau_src               a near-duplicate query  } only where the in-batch tau masks
      (e) cos(z_c[pos_i], x_zc[k]) > tau_tgt           a near-duplicate target } were applied (masks.tau_applied)
    and a row that is not usable sees no entry. Every item counts once (small datasets come round again within a
    few steps): for ALL rows an entry is excluded when
      (g) x_ck[k] equals the key of a valid batch column     (the item is in this batch already), or
      (h) x_ck[k] equals the key of a valid entry k' < k     (another host's ring holds it too; the first one stays).
    No gradient. Returns ``(mask [R, Q] bool, n_live [R] int32)``."""
    sg = jax.lax.stop_gradient
    z_q = jnp.asarray(z_q)
    z_c = jnp.asarray(z_c)
    R, C = z_q.shape[0], z_c.shape[0]
    x_zq = jnp.asarray(x_zq)
    x_zc = jnp.asarray(x_zc)
    Q = x_zc.shape[0]
    if x_zq.shape != x_zc.shape or x_zc.shape[1] != z_c.shape[1]:
        raise ValueError(f"queue vectors {x_zq.shape} / {x_zc.shape} do not match the embeddings {z_c.shape}")
    dtype = _float_dtype(z_q, z_c, x_zq, x_zc)
    x_filled = _as_vec(x_valid, Q, "x_valid", bool)
    x_ck = _as_keys(x_ck, Q, "x_ck")
    x_qk = _as_keys(x_qk, Q, "x_qk")
    q_key = _as_keys(q_key, R, "q_key")
    c_key = _as_keys(c_key, C, "c_key")
    c_valid_b = _as_vec(c_valid, C, "c_valid", bool)
    q_ids = jnp.arange(Q, dtype=jnp.int32)

    def dup_body(xs):                                                       # (g) | (h), Q entries in chunks
        ck_b, id_b = xs
        in_batch = jnp.any(_keys_equal(ck_b[:, None, :], c_key[None, :, :]) & c_valid_b[None, :], axis=1)
        earlier = jnp.any(_keys_equal(ck_b[:, None, :], x_ck[None, :, :]) & x_filled[None, :]
                          & (q_ids[None, :] < id_b[:, None]), axis=1)
        return in_batch | earlier

    q_chunk = max(1, min(cfg.chunk_rows, Q))
    n_q_chunks = -(-Q // q_chunk)
    dup = _from_chunks(jax.lax.map(dup_body, (_to_chunks(x_ck, n_q_chunks, q_chunk, 0),
                                              _to_chunks(q_ids, n_q_chunks, q_chunk, -1))), Q)
    x_ok = x_filled & ~dup
    row_ok = masks.row_ok
    pos = masks.pos_safe
    zq = jnp.where(row_ok[:, None], sg(z_q).astype(dtype), 0)
    zp = jnp.where(row_ok[:, None], sg(z_c).astype(dtype)[pos], 0)
    xq = jnp.where(x_ok[:, None], sg(x_zq).astype(dtype), 0)
    xc = jnp.where(x_ok[:, None], sg(x_zc).astype(dtype), 0)
    ck_pos = c_key[pos]
    hi = jax.lax.Precision.HIGHEST
    dot = lambda a, b: jax.lax.dot_general(a, b, (((1,), (1,)), ((), ())), precision=hi)    # noqa: E731

    def body(xs):
        zq_b, zp_b, ok_b, tau_b, qk_b, ckp_b = xs
        m = ~ok_b[:, None] | ~x_ok[None, :]
        m = m | _keys_equal(x_ck[None, :, :], ckp_b[:, None, :]) | _keys_equal(x_qk[None, :, :], qk_b[:, None, :])
        if cfg.tau_src is not None:
            m = m | (tau_b[:, None] & (dot(zq_b, xq) > cfg.tau_src))
        if cfg.tau_tgt is not None:
            m = m | (tau_b[:, None] & (dot(zp_b, xc) > cfg.tau_tgt))
        return m, jnp.sum(~m, axis=-1, dtype=jnp.int32)

    chunk = max(1, min(cfg.chunk_rows, R))
    n_chunks = -(-R // chunk)
    xs = (_to_chunks(zq, n_chunks, chunk, 0), _to_chunks(zp, n_chunks, chunk, 0),
          _to_chunks(row_ok, n_chunks, chunk, False), _to_chunks(masks.tau_applied, n_chunks, chunk, False),
          _to_chunks(q_key, n_chunks, chunk, 0), _to_chunks(ck_pos, n_chunks, chunk, 0))
    mask, n_live = (_from_chunks(o, R) for o in jax.lax.map(body, xs))
    return mask, n_live


def feat_distill_loss(z_q, z_c, head_w, t_q, t_c, *, row_ok, t_row_ok, t_col_ok, c_valid, grad_scale: float = 1.0,
                      gate: bool = False):
    """Feature distillation (2026-10-05): a linear head maps the student's embedding into the teacher's space.

      p    = l2n(z) @ W                W [D, Dt] float32: zero-initialised, trained with the adapters, not exported
      FD   = 0.5 * (mean over rows with a teacher query of ||p_q - t_q||^2
                    + mean over valid columns with a teacher vector of ||p_c - t_c||^2)

    ``z`` is the full-width embedding, L2-normalised here; ``t`` the teacher vectors, L2-normalised here in float32
    and without gradient; the squared norm is summed over the Dt dimensions (1 per term at W = 0). ``row_ok`` = the
    rows InfoNCE may use (``MaskInfo.row_ok``). Unlike ``kd_loss`` the term does not depend on which candidates
    share the batch: every query and every teacher-covered column has its own target.

    At W = 0 the embeddings get exactly zero gradient (dFD/dz = 2 (p - t) W^T up to the normalisation), so the
    backbone only starts to follow the term as the head is fitted: no warm-up schedule is needed.

    ``grad_scale`` multiplies the gradient that reaches W and nothing else (the value and the gradient of the
    embeddings are unchanged). Adam normalises a constant factor away, so W learns as before, while its gradient
    (about 2 * feat_weight at W = 0) no longer takes the budget of the global-norm clip it shares with the adapters.

    ``gate``: the gradient that reaches the embeddings is multiplied by clip(mean cos(p, t), 0, 1)^2, separately for
    the queries and the columns (the factor itself has no gradient; the value and W's gradient are unchanged). Adam
    moves every entry of a zero head by a full step whatever its gradient, so for its first steps W is partly noise:
    with the gate the backbone follows the head only as far as the head already matches the teacher.
    Returns ``(loss, metrics)``; the metrics carry no gradient."""
    z_q = jnp.asarray(z_q)
    z_c = jnp.asarray(z_c)
    w = jnp.asarray(head_w)
    t_q = jnp.asarray(t_q)
    t_c = jnp.asarray(t_c)
    R, C = z_q.shape[0], z_c.shape[0]
    if w.ndim != 2 or w.shape[0] != z_q.shape[1] or z_c.shape[1] != z_q.shape[1]:
        raise ValueError(f"head {w.shape} does not map embeddings of width {z_q.shape[1]} / {z_c.shape[1]}")
    if t_q.shape != (R, w.shape[1]) or t_c.shape != (C, w.shape[1]):
        raise ValueError(f"teacher shapes {t_q.shape} / {t_c.shape} do not match R={R}, C={C}, Dt={w.shape[1]}")
    dtype = _float_dtype(z_q, z_c)
    sg = jax.lax.stop_gradient
    w = w.astype(dtype)
    if grad_scale != 1.0:
        w = sg(w) + jnp.asarray(grad_scale, dtype) * (w - sg(w))
    row_b = _as_vec(row_ok, R, "row_ok", bool) & _as_vec(t_row_ok, R, "t_row_ok", bool)
    col_b = _as_vec(c_valid, C, "c_valid", bool) & _as_vec(t_col_ok, C, "t_col_ok", bool)
    zq = _l2_normalize(jnp.where(row_b[:, None], z_q.astype(dtype), 0))
    zc = _l2_normalize(jnp.where(col_b[:, None], z_c.astype(dtype), 0))
    tq = sg(_l2_normalize(jnp.where(row_b[:, None], t_q.astype(dtype), 0)))
    tc = sg(_l2_normalize(jnp.where(col_b[:, None], t_c.astype(dtype), 0)))
    hi = jax.lax.Precision.HIGHEST
    proj = lambda z_: jax.lax.dot_general(z_, w, (((1,), (0,)), ((), ())), precision=hi)
    n_q = jnp.sum(row_b, dtype=jnp.int32)
    n_c = jnp.sum(col_b, dtype=jnp.int32)
    nq_f = jnp.maximum(n_q, 1).astype(dtype)
    nc_f = jnp.maximum(n_c, 1).astype(dtype)
    cos_q = sg(jnp.sum(jnp.where(row_b, jnp.sum(_l2_normalize(proj(zq)) * tq, axis=-1), 0)) / nq_f)
    cos_c = sg(jnp.sum(jnp.where(col_b, jnp.sum(_l2_normalize(proj(zc)) * tc, axis=-1), 0)) / nc_f)
    one = jnp.ones((), dtype)
    g_q = jnp.square(jnp.clip(cos_q, 0.0, 1.0)) if gate else one
    g_c = jnp.square(jnp.clip(cos_c, 0.0, 1.0)) if gate else one
    if gate:                                     # same values; only the embeddings' share of the gradient is scaled
        zq = sg(zq) + g_q * (zq - sg(zq))
        zc = sg(zc) + g_c * (zc - sg(zc))
    pq, pc = proj(zq), proj(zc)
    l_q = jnp.sum(jnp.where(row_b, jnp.sum(jnp.square(pq - tq), axis=-1), 0)) / nq_f
    l_c = jnp.sum(jnp.where(col_b, jnp.sum(jnp.square(pc - tc), axis=-1), 0)) / nc_f
    loss = 0.5 * (l_q + l_c)
    metrics = {"fd": loss, "fd_q": l_q, "fd_c": l_c, "fd_cos_q": cos_q, "fd_cos_c": cos_c, "fd_rows": n_q,
               "fd_cols": n_c, "fd_gate_q": g_q, "fd_gate_c": g_c}
    return loss, {k: sg(v) for k, v in metrics.items()}


def cosent_loss(z_q, z_g, g_idx, g_y, lam: float = 20.0, eps: float = 1e-6):
    """Score-weighted CoSENT over graded candidates.

    z_q [R, D] queries; z_g [M, D] graded candidates; g_idx [R, K] indices into z_g (-1 invalid);
    g_y [R, K] graded scores (exactly -1 = unscored; NaN/inf also treated as unscored).
      s_ik = cos(q_i, g[g_idx[i, k]])
      L_i  = logsumexp([0] U {lam * (s_ib - s_ia) + log(y_ia - y_ib) : y_ia > y_ib + eps, both valid})
    Averaged over rows with at least one pair. Invariant to adding a constant to every scored y.
    Returns ``(loss, metrics)``.
    """
    z_q = jnp.asarray(z_q)
    z_g = jnp.asarray(z_g)
    if z_q.ndim != 2 or z_g.ndim != 2 or z_q.shape[1] != z_g.shape[1]:
        raise ValueError(f"need z_q [R, D] and z_g [M, D], got {z_q.shape} and {z_g.shape}")
    R = z_q.shape[0]
    M = z_g.shape[0]
    g_idx = jnp.asarray(g_idx).astype(jnp.int32)
    if g_idx.ndim != 2 or g_idx.shape[0] != R:
        raise ValueError(f"g_idx must be [R, K], got {g_idx.shape}")
    dtype = _float_dtype(z_q, z_g)
    y = jnp.asarray(g_y).astype(dtype)
    if y.shape != g_idx.shape:
        raise ValueError(f"g_y shape {y.shape} != g_idx shape {g_idx.shape}")

    valid = (g_idx >= 0) & (g_idx < M) & (y != -1) & jnp.isfinite(y)
    idx = jnp.where(valid, g_idx, 0)
    referenced = jnp.zeros((M,), jnp.int32).at[idx].add(valid.astype(jnp.int32)) > 0
    q = _l2_normalize(z_q.astype(dtype))
    g = _l2_normalize(jnp.where(referenced[:, None], z_g.astype(dtype), 0))
    g_sel = jnp.where(valid[..., None], g[idx], 0)                              # [R, K, D]
    s = jnp.einsum("rd,rkd->rk", q, g_sel)                                     # [R, K]

    y_safe = jnp.where(valid, y, 0)
    pair = valid[:, :, None] & valid[:, None, :] & (y_safe[:, :, None] > y_safe[:, None, :] + eps)
    gap = jnp.where(pair, y_safe[:, :, None] - y_safe[:, None, :], 1)            # [R, a, b]
    terms = lam * (s[:, None, :] - s[:, :, None]) + jnp.log(gap)                 # s_b - s_a
    terms = jnp.where(pair, terms, jnp.asarray(-1e9, dtype)).reshape(R, -1)
    row_loss = jax.nn.logsumexp(jnp.concatenate([jnp.zeros((R, 1), dtype), terms], axis=-1), axis=-1)
    has_pair = jnp.any(pair, axis=(1, 2))
    n_rows = jnp.sum(has_pair, dtype=jnp.int32)
    loss = jnp.sum(jnp.where(has_pair, row_loss, 0)) / jnp.maximum(n_rows, 1).astype(dtype)
    metrics = {
        "loss": loss,
        "n_rows_with_pairs": n_rows,
        "n_pairs": jnp.sum(pair, dtype=jnp.int32),
    }
    return loss, metrics
