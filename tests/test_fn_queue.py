"""CPU tests for the two 2026-10-17 options: teacher-gated false negatives and the cross-batch negative queue.

Pinned:
  * ``teacher_fn_gate`` equals a numpy loop reference (which columns, the row guard, eligibility, exemptions through
    ``c_fn_ok``, the updated n_negs / include) for several chunk sizes; the positive is never gated; no-teacher = no-op
  * ``queue_masks`` equals a numpy loop reference (validity, exact target / source keys, tau masks only where the
    in-batch tau masks were applied, unusable rows see nothing)
  * ``infonce_loss(extra=...)`` equals InfoNCE over the batch columns concatenated with the queue columns (value and
    gradients, full dimension and MRL), equals a numpy reference, ignores garbage in dead entries, and an all-invalid
    queue gives the in-batch loss
  * ``QueueStore``: per-dataset rings, wrap-around keeps the newest, copies out, unusable rows never enter
  * train step: with the gate, GradCache equals the single pass, InfoNCE moves and the KD term does not; with the
    queue, GradCache equals the single pass, the step hands back exactly its usable positives, an empty queue is the
    in-batch loss, a filled one changes it, a label-pool batch yields no entries; options off = the old programs' loss
"""
from __future__ import annotations

import math
import os
import sys
from fractions import Fraction

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from openembed.losses import (KDConfig, LossConfig, QueueConfig, compute_masks, infonce_loss, queue_masks,  # noqa: E402
                         split_key64, teacher_fn_gate)
from openembed.xqueue import QueueStore  # noqa: E402


def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _unit_safe(x):
    x = np.asarray(x, np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-6)


def _keq(a, b):
    return np.array_equal(np.atleast_1d(a), np.atleast_1d(b))


# =========================================================================== a batch with planted cases
def _batch(seed=0, D=16, Dt=6):
    """rows 0..8 usable (positives = columns 0..8), row 9 invalid; columns 9, 10 explicit negatives, 11 a label-pool
    column, 12 dead. Teacher: row 0's query sits on column 3 (gated), row 1's on explicit column 9 (exempt through
    c_fn_ok), row 2's on columns 4..8 (five of ten negatives: the row guard), row 4 has no teacher query, row 5's
    positive has no teacher vector, column 7 shares row 6's positive teacher vector exactly (a tie: gated)."""
    rng = np.random.default_rng(seed)
    R, C = 10, 13
    zq, zc = _unit(rng.normal(size=(R, D))), _unit(rng.normal(size=(C, D)))
    zq[9] = np.nan
    zc[12] = np.nan
    tq, tc = _unit(rng.normal(size=(R, Dt))), _unit(rng.normal(size=(C, Dt)))
    tq[0] = _unit(tc[3] + 0.01 * rng.normal(size=Dt))
    tq[1] = _unit(tc[9] + 0.01 * rng.normal(size=Dt))
    tq[2] = _unit(tc[4:9].mean(axis=0))
    tc[2] = _unit(-tq[2])                                 # row 2's positive is the teacher's worst column
    tc[7] = tc[6]
    tq[6] = tc[6]
    pos = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, -1])
    row_valid = np.ones(R, bool)
    row_valid[9] = False
    c_valid = np.ones(C, bool)
    c_valid[12] = False
    expl = np.zeros(C, bool)
    expl[9:11] = True
    owner = np.full(C, -1)
    owner[9:11] = [1, 3]
    label = np.zeros(C, bool)
    label[11] = True
    t_row_ok = np.ones(R, bool)
    t_row_ok[4] = False
    t_col_ok = np.ones(C, bool)
    t_col_ok[5] = False
    args = dict(row_valid=row_valid, pos_cid=pos, q_key=split_key64(np.arange(R) + 100), c_valid=c_valid,
                c_key=split_key64(np.arange(C) + 1000), c_is_explicit=expl, c_owner=owner, c_is_label_pool=label)
    return dict(zq=zq, zc=zc, tq=tq, tc=tc, t_row_ok=t_row_ok, t_col_ok=t_col_ok, args=args,
                fn_ok=~label & ~expl)


def _gate_ref(masks, tq, tc, t_row_ok, t_col_ok, c_valid, c_fn_ok, margin, row_frac, n_min_negs):
    mask, inc = np.asarray(masks.mask), np.asarray(masks.include)
    pos, n_negs = np.asarray(masks.pos_safe), np.asarray(masks.n_negs)
    R, C = mask.shape
    tcol = t_col_ok & c_valid
    tq = np.where(t_row_ok[:, None], tq, 0)
    tc = np.where(tcol[:, None], tc, 0)
    tq = tq / np.maximum(np.linalg.norm(tq, axis=1, keepdims=True), 1e-6)
    tc = tc / np.maximum(np.linalg.norm(tc, axis=1, keepdims=True), 1e-6)
    out, n_out = mask.copy(), n_negs.copy()
    hit, guard = set(), set()
    for i in range(R):
        if not (inc[i] and t_row_ok[i] and tcol[pos[i]]):
            continue
        tp = float(tq[i] @ tc[pos[i]])
        g = [k for k in range(C) if k != pos[i] and not mask[i, k] and c_fn_ok[k] and tcol[k]
             and float(tq[i] @ tc[k]) >= tp - margin]
        if Fraction(len(g)) > Fraction(str(row_frac)) * int(n_negs[i]):
            guard.add(i)
            continue
        for k in g:
            out[i, k] = True
        n_out[i] -= len(g)
        if g:
            hit.add(i)
    include = inc & (n_out >= n_min_negs)
    return out, n_out, include, hit, guard


@pytest.mark.parametrize("chunk", [1, 3, 1024])
def test_teacher_gate_matches_numpy(chunk):
    with jax.experimental.enable_x64():
        b = _batch()
        lcfg = LossConfig(n_min_negs=1, tau_src=None, tau_tgt=None)
        masks = compute_masks(b["zq"], b["zc"], cfg=lcfg, **b["args"])
        cfg = KDConfig(fn_gate=True, fn_margin=0.0, fn_row_frac=0.2, chunk_rows=chunk)
        gated, met = teacher_fn_gate(masks, b["tq"], b["tc"], t_row_ok=b["t_row_ok"], t_col_ok=b["t_col_ok"],
                                     c_valid=b["args"]["c_valid"], c_fn_ok=b["fn_ok"], cfg=cfg, n_min_negs=1)
        ref_mask, ref_n, ref_inc, hit, guard = _gate_ref(masks, b["tq"], b["tc"], b["t_row_ok"], b["t_col_ok"],
                                                         b["args"]["c_valid"], b["fn_ok"], 0.0, 0.2, 1)
        np.testing.assert_array_equal(np.asarray(gated.mask), ref_mask)
        np.testing.assert_array_equal(np.asarray(gated.n_negs), ref_n)
        np.testing.assert_array_equal(np.asarray(gated.include), ref_inc)
        # the planted cases really happened
        assert ref_mask[0, 3] and not np.asarray(masks.mask)[0, 3]                   # row 0 loses column 3
        assert not ref_mask[1, 9]                                                     # explicit column exempt
        assert 2 in guard and not (ref_mask[2] & ~np.asarray(masks.mask)[2]).any()    # guard: nothing gated
        assert ref_mask[6, 7]                                                         # an exact tie is gated
        assert not (ref_mask[4] ^ np.asarray(masks.mask)[4]).any()                    # no teacher query
        assert not (ref_mask[5] ^ np.asarray(masks.mask)[5]).any()                    # positive without a vector
        assert not ref_mask[:, 11].any() or np.asarray(masks.mask)[:, 11][ref_mask[:, 11]].all()   # label exempt
        ps = np.asarray(masks.pos_safe)
        for i in np.flatnonzero(np.asarray(masks.row_ok)):
            assert not np.asarray(gated.mask)[i, ps[i]]
        assert int(met["fn_rows_hit"]) == len(hit) and int(met["fn_rows_guarded"]) == len(guard)
        assert int(met["fn_rows"]) == int(np.sum(np.asarray(masks.include) & b["t_row_ok"]
                                                 & (b["t_col_ok"] & b["args"]["c_valid"])[ps]))
        # untouched fields
        for f in ("row_ok", "pos_safe", "row_guard", "tau_applied"):
            np.testing.assert_array_equal(np.asarray(getattr(gated, f)), np.asarray(getattr(masks, f)))


def test_teacher_gate_margin_guard_and_no_teacher():
    with jax.experimental.enable_x64():
        b = _batch(seed=1)
        lcfg = LossConfig(n_min_negs=1, tau_src=None, tau_tgt=None)
        masks = compute_masks(b["zq"], b["zc"], cfg=lcfg, **b["args"])
        kw = dict(t_row_ok=b["t_row_ok"], t_col_ok=b["t_col_ok"], c_valid=b["args"]["c_valid"], c_fn_ok=b["fn_ok"],
                  n_min_negs=1)
        for margin, frac in ((0.3, 1.0), (-0.05, 0.5), (0.0, 0.0)):
            g, _ = teacher_fn_gate(masks, b["tq"], b["tc"], cfg=KDConfig(fn_gate=True, fn_margin=margin,
                                                                         fn_row_frac=frac), **kw)
            ref = _gate_ref(masks, b["tq"], b["tc"], b["t_row_ok"], b["t_col_ok"], b["args"]["c_valid"], b["fn_ok"],
                            margin, frac, 1)
            np.testing.assert_array_equal(np.asarray(g.mask), ref[0])
        # a wide margin and no guard gates strictly more than the default
        g_wide, _ = teacher_fn_gate(masks, b["tq"], b["tc"], cfg=KDConfig(fn_gate=True, fn_margin=0.3, fn_row_frac=1.0),
                                    **kw)
        g_def, _ = teacher_fn_gate(masks, b["tq"], b["tc"], cfg=KDConfig(fn_gate=True), **kw)
        assert np.asarray(g_wide.mask).sum() > np.asarray(g_def.mask).sum()
        # no teacher vectors at all: the masks come back unchanged
        none_r, none_c = np.zeros(10, bool), np.zeros(13, bool)
        g0, m0 = teacher_fn_gate(masks, b["tq"], b["tc"], t_row_ok=none_r, t_col_ok=none_c,
                                 c_valid=b["args"]["c_valid"], c_fn_ok=b["fn_ok"], cfg=KDConfig(fn_gate=True),
                                 n_min_negs=1)
        np.testing.assert_array_equal(np.asarray(g0.mask), np.asarray(masks.mask))
        assert int(m0["fn_rows"]) == 0 and float(m0["fn_frac_masked"]) == 0.0


def test_teacher_gate_drops_a_row_left_without_negatives():
    """n_min_negs counts after the gate: a row whose every visible negative is gated leaves the loss."""
    with jax.experimental.enable_x64():
        rng = np.random.default_rng(5)
        R = C = 3
        zq, zc = _unit(rng.normal(size=(R, 8))), _unit(rng.normal(size=(C, 8)))
        tq = _unit(rng.normal(size=(R, 4)))
        tc = np.stack([_unit(-tq[0]), tq[0], tq[0]])            # row 0: both other columns beat its positive
        args = dict(row_valid=np.ones(R, bool), pos_cid=np.arange(R), q_key=split_key64(np.arange(R)),
                    c_valid=np.ones(C, bool), c_key=split_key64(np.arange(C) + 50), c_is_explicit=np.zeros(C, bool),
                    c_owner=np.full(C, -1), c_is_label_pool=np.zeros(C, bool))
        masks = compute_masks(zq, zc, cfg=LossConfig(n_min_negs=1, tau_src=None, tau_tgt=None), **args)
        g, m = teacher_fn_gate(masks, tq, tc, t_row_ok=np.ones(R, bool), t_col_ok=np.ones(C, bool),
                               c_valid=np.ones(C, bool), c_fn_ok=np.ones(C, bool),
                               cfg=KDConfig(fn_gate=True, fn_row_frac=1.0), n_min_negs=1)
        assert not bool(g.include[0]) and int(g.n_negs[0]) == 0 and int(m["fn_rows_dropped"]) == 1
        loss, _ = infonce_loss(zq, zc, 20.0, cfg=LossConfig(n_min_negs=1), masks=g, **args)
        assert np.isfinite(float(loss))


def test_kd_config_gate_fields_validate():
    for bad in (dict(fn_gate=1), dict(fn_margin=float("inf")), dict(fn_row_frac=1.5), dict(fn_row_frac=-0.1)):
        with pytest.raises(ValueError):
            KDConfig(**bad)
    with pytest.raises(ValueError):
        QueueConfig(size=-1)
    with pytest.raises(ValueError):
        QueueConfig(size=True)
    assert QueueConfig(size=8).size == 8


# =========================================================================== queue masks
def _queue(b, seed=3, Q=11):
    """Queue entries for _batch: entry 0 = row 2's positive content (in the batch: excluded for every row), entry 1 =
    row 4's query content (exact source), entry 2 near row 5's query (tau_src), entry 3 near row 6's positive
    (tau_tgt), entry 4 invalid (NaN garbage), entries 6 and 8 the same item (8 excluded for every row, 6 stays), the
    rest random."""
    rng = np.random.default_rng(seed)
    D = b["zq"].shape[1]
    xzq, xzc = _unit(rng.normal(size=(Q, D))), _unit(rng.normal(size=(Q, D)))
    ck = split_key64(np.arange(Q) + 9000)
    qk = split_key64(np.arange(Q) + 7000)
    a = b["args"]
    ck[0] = a["c_key"][2]
    qk[1] = a["q_key"][4]
    xzq[2] = _unit(b["zq"][5] + 0.01 * rng.normal(size=D))
    xzc[3] = _unit(b["zc"][6] + 0.01 * rng.normal(size=D))
    ck[8] = ck[6]
    valid = np.ones(Q, bool)
    valid[4] = False
    xzq[4] = np.nan
    xzc[4] = np.nan
    return dict(x_zq=xzq, x_zc=xzc, x_ck=ck, x_qk=qk, x_valid=valid)


def _queue_ref(masks, zq, zc, q_key, c_key, c_valid, q, cfg):
    row_ok, pos, tau_ok = (np.asarray(x) for x in (masks.row_ok, masks.pos_safe, masks.tau_applied))
    R, Q = len(row_ok), len(q["x_valid"])
    dup = [any(c_valid[c] and _keq(q["x_ck"][k], c_key[c]) for c in range(len(c_valid)))
           or any(q["x_valid"][j] and _keq(q["x_ck"][k], q["x_ck"][j]) for j in range(k)) for k in range(Q)]
    m = np.zeros((R, Q), bool)
    for i in range(R):
        for k in range(Q):
            if not row_ok[i] or not q["x_valid"][k] or dup[k]:
                m[i, k] = True
                continue
            m[i, k] = (_keq(q["x_ck"][k], c_key[pos[i]]) or _keq(q["x_qk"][k], q_key[i])
                       or (tau_ok[i] and cfg.tau_src is not None and float(zq[i] @ q["x_zq"][k]) > cfg.tau_src)
                       or (tau_ok[i] and cfg.tau_tgt is not None and float(zc[pos[i]] @ q["x_zc"][k]) > cfg.tau_tgt))
    return m


@pytest.mark.parametrize("chunk", [1, 4, 1024])
def test_queue_masks_match_numpy(chunk):
    with jax.experimental.enable_x64():
        b = _batch()
        q = _queue(b)
        cfg = LossConfig(n_min_negs=1, tau_src=0.97, tau_tgt=0.96, chunk_rows=chunk, guard_row_frac=1.0)
        masks = compute_masks(b["zq"], b["zc"], cfg=cfg, **b["args"])
        mask, n_live = queue_masks(b["zq"], b["zc"], masks, q_key=b["args"]["q_key"], c_key=b["args"]["c_key"],
                                   c_valid=b["args"]["c_valid"], cfg=cfg, **q)
        zq = np.where(np.asarray(masks.row_ok)[:, None], b["zq"], 0)
        ref = _queue_ref(masks, zq, b["zc"], b["args"]["q_key"], b["args"]["c_key"], b["args"]["c_valid"],
                         dict(q, x_zq=np.where(q["x_valid"][:, None], q["x_zq"], 0),
                              x_zc=np.where(q["x_valid"][:, None], q["x_zc"], 0)), cfg)
        np.testing.assert_array_equal(np.asarray(mask), ref)
        np.testing.assert_array_equal(np.asarray(n_live), (~ref).sum(axis=1))
        assert ref[:, 0].all() and ref[4, 1] and ref[5, 2] and ref[6, 3] and ref[:, 4].all() and ref[9].all()
        assert ref[:, 8].all() and not ref[0, 6]                 # the second copy of an item goes, the first stays
        assert not ref[0, 5] and not ref[0, 1] and not ref[0, 2]  # unrelated rows keep those entries


def test_queue_tau_masks_follow_the_in_batch_guards():
    """Where the in-batch tau masks were dropped (batch guard), the queue's tau masks are dropped too."""
    with jax.experimental.enable_x64():
        b = _batch()
        q = _queue(b)
        cfg = LossConfig(n_min_negs=1, tau_src=0.97, tau_tgt=0.96, guard_batch_cos=-2.0)   # always fires
        masks = compute_masks(b["zq"], b["zc"], cfg=cfg, **b["args"])
        assert bool(masks.batch_guard)
        mask, _ = queue_masks(b["zq"], b["zc"], masks, q_key=b["args"]["q_key"], c_key=b["args"]["c_key"],
                              c_valid=b["args"]["c_valid"], cfg=cfg, **q)
        mask = np.asarray(mask)
        assert mask[2, 0] and mask[4, 1]                        # exact keys still apply
        assert not mask[5, 2] and not mask[6, 3]                # near duplicates no longer masked


# =========================================================================== InfoNCE with queue columns
def _concat_loss(b, q, xmask, scale, cfg, masks):
    """InfoNCE over [batch columns | queue columns] as one wider batch: the reference for extra=."""
    a = b["args"]
    Q = len(q["x_valid"])
    zc_cat = np.concatenate([b["zc"], np.where(q["x_valid"][:, None], q["x_zc"], 0)])
    masks_cat = masks._replace(mask=jnp.concatenate([masks.mask, jnp.asarray(xmask)], axis=1))
    args = dict(a, c_valid=np.concatenate([a["c_valid"], q["x_valid"]]),
                c_key=np.concatenate([a["c_key"], q["x_ck"]]),
                c_is_explicit=np.concatenate([a["c_is_explicit"], np.zeros(Q, bool)]),
                c_owner=np.concatenate([a["c_owner"], np.full(Q, -1)]),
                c_is_label_pool=np.concatenate([a["c_is_label_pool"], np.zeros(Q, bool)]))
    return zc_cat, masks_cat, args


@pytest.mark.parametrize("mrl", [(), (4, 16), (4, 8)])
def test_infonce_with_queue_equals_the_concatenated_batch(mrl):
    with jax.experimental.enable_x64():
        b = _batch()
        q = _queue(b)
        cfg = LossConfig(n_min_negs=1, tau_src=0.97, tau_tgt=0.96, mrl_dims=mrl, chunk_rows=3)
        masks = compute_masks(b["zq"], b["zc"], cfg=cfg, **b["args"])
        xmask, _ = queue_masks(b["zq"], b["zc"], masks, q_key=b["args"]["q_key"], c_key=b["args"]["c_key"],
                               c_valid=b["args"]["c_valid"], cfg=cfg, **q)
        scale = 20.0
        D = b["zq"].shape[1]
        zc_cat, masks_cat, args_cat = _concat_loss(b, q, xmask, scale, cfg, masks)

        def f_extra(zq_, zc_, s_):
            return infonce_loss(zq_, zc_, s_, cfg=cfg, masks=masks, extra=(q["x_zc"], xmask, q["x_valid"]),
                                **b["args"])

        def f_cat(zq_, zc_, s_):
            full = jnp.concatenate([zc_, jnp.asarray(zc_cat[b["zc"].shape[0]:])], axis=0)
            return infonce_loss(zq_, full, s_, cfg=cfg, masks=masks_cat, **args_cat)

        l1, m1 = f_extra(b["zq"], b["zc"], scale)
        l2, m2 = f_cat(b["zq"], b["zc"], scale)
        assert abs(float(l1) - float(l2)) <= 1e-12 * max(1.0, abs(float(l2)))
        g1 = jax.grad(lambda a, c, s: f_extra(a, c, s)[0], argnums=(0, 1, 2))(jnp.asarray(b["zq"]),
                                                                              jnp.asarray(b["zc"]), scale)
        g2 = jax.grad(lambda a, c, s: f_cat(a, c, s)[0], argnums=(0, 1, 2))(jnp.asarray(b["zq"]),
                                                                            jnp.asarray(b["zc"]), scale)
        for x, y in zip(g1, g2):
            np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-10, atol=1e-12)
        for x in g1[:2]:
            assert np.isfinite(np.asarray(x)).all()              # NaN garbage in the dead entry never leaks
        assert float(m1["acc_at_1"]) == float(m2["acc_at_1"])
        assert int(m1["queue_valid"]) == int(q["x_valid"].sum())
        if not mrl or D in mrl:
            ref = _np_infonce(b, q, np.asarray(masks.mask), np.asarray(xmask), np.asarray(masks.include), scale, mrl, D)
            assert abs(float(l1) - ref) <= 1e-10 * max(1.0, abs(ref))


def _np_infonce(b, q, mask, xmask, include, scale, mrl, D):
    dims = mrl or (D,)
    pos = np.asarray(b["args"]["pos_cid"])
    xv = q["x_valid"]
    tot = 0.0
    for d in dims:
        zq = _unit_safe(np.nan_to_num(b["zq"][:, :d]))
        zc = _unit_safe(np.nan_to_num(b["zc"][:, :d]))
        xz = _unit_safe(np.where(xv[:, None], q["x_zc"], 0.0)[:, :d])
        s, n = 0.0, 0
        for i in range(len(zq)):
            if not include[i]:
                continue
            lg = [-1e9 if mask[i, k] else scale * float(zq[i] @ zc[k]) for k in range(len(zc))]
            lg += [-1e9 if (xmask[i, k] or not xv[k]) else scale * float(zq[i] @ xz[k]) for k in range(len(xz))]
            m = max(lg)
            s += m + math.log(sum(math.exp(v - m) for v in lg)) - lg[pos[i]]
            n += 1
        tot += s / max(n, 1)
    return tot / len(dims)


def test_empty_queue_is_the_in_batch_loss():
    with jax.experimental.enable_x64():
        b = _batch()
        cfg = LossConfig(n_min_negs=1, mrl_dims=(4, 16))
        masks = compute_masks(b["zq"], b["zc"], cfg=cfg, **b["args"])
        Q = 6
        empty = (np.full((Q, 16), np.nan), np.zeros((10, Q), bool), np.zeros(Q, bool))   # garbage, all invalid
        l0, _ = infonce_loss(b["zq"], b["zc"], 20.0, cfg=cfg, masks=masks, **b["args"])
        l1, m1 = infonce_loss(b["zq"], b["zc"], 20.0, cfg=cfg, masks=masks, extra=empty, **b["args"])
        assert abs(float(l0) - float(l1)) <= 1e-12 and int(m1["queue_valid"]) == 0
        assert float(m1["queue_live"]) == 0.0 and float(m1["queue_hardest"]) == 0.0


# =========================================================================== host ring buffer
def _out(n, d, ok, seed=0, key0=0):
    rng = np.random.default_rng(seed)
    return dict(zq=rng.normal(size=(n, d)).astype(np.float32), zc=rng.normal(size=(n, d)).astype(np.float32),
                ck=split_key64(np.arange(n) + key0), qk=split_key64(np.arange(n) + key0 + 10 ** 6),
                ok=np.asarray(ok, bool))


def test_queue_store_ring_semantics():
    st = QueueStore(size_host=5, dim=4)
    a0 = st.arrays("ds")
    assert set(a0) == {"queue_zq", "queue_zc", "queue_ck", "queue_qk", "queue_valid"}
    assert a0["queue_zq"].shape == (5, 4) and str(a0["queue_zq"].dtype) == "bfloat16" and not a0["queue_valid"].any()
    assert st.push("ds", _out(4, 4, [1, 0, 1, 1], key0=0)) == 3
    a = st.arrays("ds")
    assert a["queue_valid"].sum() == 3 and st.filled("ds") == 3
    np.testing.assert_array_equal(a["queue_ck"][:3], split_key64(np.array([0, 2, 3])))
    assert st.push("ds", _out(4, 4, [1, 1, 1, 1], key0=100)) == 4          # wraps: slots 3, 4, 0, 1
    a = st.arrays("ds")
    np.testing.assert_array_equal(a["queue_ck"], split_key64(np.array([102, 103, 3, 100, 101])))
    assert st.push("ds", _out(7, 4, [1] * 7, key0=200)) == 7                # more rows than slots: the newest five
    a = st.arrays("ds")
    assert sorted(int(x) for x in a["queue_ck"][:, 1]) == [202, 203, 204, 205, 206]
    out = _out(2, 4, [1, 1], seed=9, key0=300)
    st.push("other", out)
    b = st.arrays("other")
    np.testing.assert_allclose(b["queue_zq"][:2].astype(np.float32), out["zq"], rtol=1e-2)      # bf16
    assert st.arrays("ds")["queue_valid"].all() and st.filled("other") == 2
    a["queue_valid"][:] = False                                              # a copy: the ring is untouched
    assert st.arrays("ds")["queue_valid"].all()
    assert st.push("ds", _out(3, 4, [0, 0, 0])) == 0 and st.push("ds", {}) == 0
    with pytest.raises(ValueError):
        st.push("ds", _out(2, 3, [1, 1]))


def test_queue_store_refreshes_an_item_it_holds():
    st = QueueStore(size_host=4, dim=2)
    st.push("ds", _out(3, 2, [1, 1, 1], seed=1, key0=10))               # items 10, 11, 12 in slots 0..2
    again = _out(2, 2, [1, 1], seed=2, key0=11)                          # items 11 (held) and 12 (held)
    assert st.push("ds", again) == 2 and st.filled("ds") == 3            # refreshed in place, no second copy
    a = st.arrays("ds")
    np.testing.assert_array_equal(a["queue_ck"][:3], split_key64(np.array([10, 11, 12])))
    np.testing.assert_allclose(a["queue_zc"][1:3].astype(np.float32), again["zc"], rtol=1e-2)
    twice = _out(3, 2, [1, 1, 1], seed=3, key0=20)
    twice["ck"][2] = twice["ck"][0]                                      # item 20 twice in one push: the later row
    st.push("ds", twice)
    a = st.arrays("ds")
    keys = [int(x) for x in a["queue_ck"][:, 1]]
    assert sorted(keys) == [11, 12, 20, 21] and keys.count(20) == 1      # 10 was the oldest: evicted
    np.testing.assert_allclose(a["queue_zc"][keys.index(20)].astype(np.float32), twice["zc"][2], rtol=1e-2)


# =========================================================================== train step
def _ctx(kd_cfg=None, queue_cfg=None):
    import test_train_step as T
    from openembed import train_step as TS
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    ctx["factory"] = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=ctx["mc"], loss_cfg=T.LOSS, ocfg=ctx["ocfg"], tx=ctx["tx"],
                                    mesh=ctx["mesh"], compute_dtype=jnp.float32, kd_cfg=kd_cfg, queue_cfg=queue_cfg)
    return ctx


def _run(ctx, arrays, n_micro, state):
    """(metrics on the host, queue entries of the step on the host, grads) of one step's gradient pass."""
    from openembed import train_step as TS
    fac = ctx["factory"]
    n_buckets = TS._n_buckets(set(arrays.keys()))
    prec = ctx["mc"].vision_precision

    @jax.jit
    def fn(st, frozen, batch):
        if n_micro == 1:
            return fac._grads_single_pass(st, frozen, batch, n_buckets, prec)
        return fac._grads_gradcache(st, frozen, batch, n_buckets, prec, n_micro)

    m, _, _, grads = fn(TS.replicate_tree(state, ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                        TS.put_host_batch(arrays, ctx["mesh"]))
    m = dict(m)
    q = TS.pop_queue_outputs(m, ctx["mesh"])
    return TS.metrics_to_host(m), q, jax.tree_util.tree_map(np.asarray, grads)


def _flat(g):
    return np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(g["lora"])]).astype(np.float64)


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_train_step_gate_gradcache_matches_single_pass_and_keeps_kd():
    import test_distill as DT
    import test_train_step as T
    from openembed import train_step as TS
    kd_on = KDConfig(weight=0.5, tau_teacher=0.05, mode="sym", dkd=True, fn_gate=True, fn_row_frac=1.0)
    kd_off = KDConfig(weight=0.5, tau_teacher=0.05, mode="sym", dkd=True)
    ctx = _ctx(kd_cfg=kd_on)
    g, arrays = DT._kd_arrays(ctx, "t2t")
    state = T._perturbed_state(ctx)
    ref_m, _, ref_g = _run(ctx, arrays, 1, state)
    assert ref_m["fn_rows"] > 0 and ref_m["fn_rows_hit"] > 0, ref_m          # random teachers: some rows are hit
    for n_micro in (2, 3):
        m, _, gr = _run(ctx, TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044), n_micro, state)
        assert abs(m["loss"] - ref_m["loss"]) <= 1e-5 * max(1.0, abs(ref_m["loss"]))
        assert m["fn_rows_hit"] == ref_m["fn_rows_hit"]
        assert _cos(_flat(gr), _flat(ref_g)) >= 0.9999999
    off_m, _, off_g = _run(_ctx(kd_cfg=kd_off), arrays, 1, state)
    assert "fn_rows" not in off_m
    assert abs(off_m["kd"] - ref_m["kd"]) <= 1e-6 * max(1.0, abs(off_m["kd"]))   # distillation keeps the columns
    assert ref_m["loss_infonce"] < off_m["loss_infonce"]                         # fewer negatives, lower InfoNCE
    assert _cos(_flat(off_g), _flat(ref_g)) < 0.9999999


def test_train_step_queue_entries_gradcache_and_effect():
    import test_train_step as T
    from openembed import model_tpu as MT
    from openembed import train_step as TS
    g = T.geometry("t2t")
    Q = 12
    ctx = _ctx(queue_cfg=QueueConfig(size=Q))
    D = int(ctx["qcfg"].text_config.hidden_size)
    plain = _ctx()
    state = T._perturbed_state(ctx)
    store = QueueStore(size_host=Q, dim=D)
    a0 = MT.prepare_host_batch(T.host_batch("t2t", g, step=0), g, vision_config=ctx["qcfg"].vision_config)[0]
    a1 = MT.prepare_host_batch(T.host_batch("t2t", g, step=1), g, vision_config=ctx["qcfg"].vision_config)[0]

    # step 0 with an empty queue: the in-batch loss, and the step hands back its usable positives
    m0, q0, g0 = _run(ctx, dict(a0, **store.arrays("ds")), 1, state)
    p0, _, gp0 = _run(plain, a0, 1, state)
    assert abs(m0["loss"] - p0["loss"]) <= 1e-6 * abs(p0["loss"]) and m0["queue_valid"] == 0
    assert _cos(_flat(g0), _flat(gp0)) >= 0.9999999
    assert set(q0) == {"zq", "zc", "ck", "qk", "ok"} and q0["zq"].shape == (g.rows, D)
    rv = a0["row_valid"].astype(bool)
    np.testing.assert_array_equal(q0["ok"], rv)
    np.testing.assert_array_equal(q0["ck"][rv], a0["c_key"][a0["pos_cid"][rv]])
    np.testing.assert_array_equal(q0["qk"][rv], a0["q_key"][rv])
    assert store.push("ds", q0) == int(rv.sum())

    # step 1 with step 0's positives as extra negatives
    arr1 = dict(a1, **store.arrays("ds"))
    m1, q1, g1 = _run(ctx, arr1, 1, state)
    p1, _, gp1 = _run(plain, a1, 1, state)
    assert m1["queue_valid"] == int(rv.sum()) and m1["queue_live"] > 0
    assert m1["loss"] > p1["loss"]                                    # more negatives in the denominator
    assert _cos(_flat(g1), _flat(gp1)) < 0.9999999
    for n_micro in (2, 3):
        m, _, gr = _run(ctx, TS.pad_bins_for_micro(arr1, n_micro, pad_id=248044), n_micro, state)
        assert abs(m["loss"] - m1["loss"]) <= 1e-5 * max(1.0, abs(m1["loss"]))
        assert _cos(_flat(gr), _flat(g1)) >= 0.9999999

    # the same batch again: its own positives sit in the queue and are masked as exact target duplicates
    store2 = QueueStore(size_host=Q, dim=D)
    store2.push("ds", q0)
    m_same, _, _ = _run(ctx, dict(a0, **store2.arrays("ds")), 1, state)
    assert m_same["queue_live"] == 0.0 and abs(m_same["loss"] - p0["loss"]) <= 1e-6 * abs(p0["loss"])


def test_train_step_label_pool_batch_gives_no_queue_entries():
    import test_train_step as T
    from openembed import model_tpu as MT
    g = T.geometry("t2t")
    ctx = _ctx(queue_cfg=QueueConfig(size=8))
    D = int(ctx["qcfg"].text_config.hidden_size)
    a = MT.prepare_host_batch(T.host_batch("t2t", g, step=0), g, vision_config=ctx["qcfg"].vision_config)[0]
    a = dict(a)
    lp = a["c_is_label_pool"].copy()
    lp[0] = True                                                      # one label column marks the dataset
    a["c_is_label_pool"] = lp
    store = QueueStore(size_host=8, dim=D)
    _, q, _ = _run(ctx, dict(a, **store.arrays("ds")), 1, T._perturbed_state(ctx))
    assert not q["ok"].any() and store.push("ds", q) == 0
