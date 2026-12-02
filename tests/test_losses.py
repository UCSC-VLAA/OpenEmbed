"""CPU tests for openembed.losses: f32 InfoNCE with duplicate-aware masks, guards, MRL, CoSENT.

Everything is checked against brute-force numpy float64 references written with explicit
row/column loops.

Run either way:
  python3 tests/test_losses.py
  python3 -m pytest tests/test_losses.py
"""
import functools
import hashlib
import math
import os
import sys
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from openembed.losses import (  # noqa: E402
    LossConfig,
    compute_masks,
    cosent_loss,
    infonce_loss,
    project_log_logit_scale,
    split_key64,
)

SCALE = 20.0
CHUNKS = (1, 3, 1024)


# Brute-force references (numpy float64, explicit loops).
def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _skey(s):
    """Stable int64 content key for a string (e.g. an answer text)."""
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:8], "little", signed=True)


def _lse(xs):
    xs = np.asarray(xs, np.float64)
    m = xs.max()
    return m + math.log(np.exp(xs - m).sum())


def ref_masks(b, cfg):
    zq, zc = np.asarray(b["z_q"], np.float64), np.asarray(b["z_c"], np.float64)
    R, C = len(zq), len(zc)
    pos, rv, cv = b["pos_cid"], b["row_valid"], b["c_valid"]
    qk, ck = b["q_key"], b["c_key"]
    keq = lambda x, y: np.array_equal(np.atleast_1d(x), np.atleast_1d(y))  # noqa: E731
    row_ok = [bool(rv[i]) and 0 <= pos[i] < C and bool(cv[pos[i]]) for i in range(R)]
    is_pos_col = [any(row_ok[j] and pos[j] == k for j in range(R)) for k in range(C)]
    base = np.zeros((R, C), bool)
    src = np.zeros((R, C), bool)
    tgt = np.zeros((R, C), bool)
    exact = np.zeros((R, C), bool)
    cand = np.zeros((R, C), bool)
    for i in range(R):
        for k in range(C):
            if row_ok[i] and k == pos[i]:
                continue                                    # the positive is never masked
            a = (not cv[k]) or (not row_ok[i])
            bb = row_ok[i] and keq(ck[k], ck[pos[i]])
            c = row_ok[i] and any(row_ok[j] and j != i and keq(qk[j], qk[i]) and pos[j] == k
                                  for j in range(R))
            f = cfg.visibility == "private" and bool(b["c_is_explicit"][k]) and b["c_owner"][k] != i
            base[i, k] = a or bb or c or f
            exact[i, k] = (bb or c) and not a
            cand[i, k] = not a
            if cfg.tau_src is not None and row_ok[i]:
                src[i, k] = any(row_ok[j] and j != i and pos[j] == k
                                and float(zq[i] @ zq[j]) > cfg.tau_src for j in range(R))
            if cfg.tau_tgt is not None and row_ok[i]:
                tgt[i, k] = (not b["c_is_label_pool"][k]) and (cfg.tau_tgt_explicit or not bool(b["c_is_explicit"][k])) \
                    and float(zc[pos[i]] @ zc[k]) > cfg.tau_tgt
    pp = [float(zc[pos[i]] @ zc[k]) for i in range(R) if row_ok[i]
          for k in range(C) if is_pos_col[k] and cv[k] and k != pos[i]]
    mean_pp = float(np.mean(pp)) if pp else 0.0
    batch_guard = bool(pp) and mean_pp > cfg.guard_batch_cos
    mask = base.copy()
    row_guard = [False] * R
    n_src = n_tgt = 0
    for i in range(R):
        if not row_ok[i] or batch_guard:
            continue
        live = [k for k in range(C) if k != pos[i] and not base[i, k]]
        removed = [k for k in live if src[i, k] or tgt[i, k]]
        if Fraction(len(removed)) > Fraction(str(cfg.guard_row_frac)) * len(live):
            row_guard[i] = True
            continue
        for k in removed:
            mask[i, k] = True
        n_src += sum(bool(src[i, k]) for k in live)
        n_tgt += sum(bool(tgt[i, k]) for k in live)
    n_negs = [sum(1 for k in range(C) if not (row_ok[i] and k == pos[i]) and not mask[i, k])
              for i in range(R)]
    include = [row_ok[i] and n_negs[i] >= cfg.n_min_negs for i in range(R)]
    denom = max(int(cand.sum()), 1)
    return dict(mask=mask, include=np.array(include), row_ok=np.array(row_ok),
                n_negs=np.array(n_negs), row_guard=np.array(row_guard), batch_guard=batch_guard,
                mean_pp=mean_pp, frac_exact=exact.sum() / denom, frac_src=n_src / denom,
                frac_tgt=n_tgt / denom)


def ref_infonce(zq, zc, scale, mask, pos, include, mask_value=-1e9):
    zq, zc = np.asarray(zq, np.float64), np.asarray(zc, np.float64)
    total, n = 0.0, 0
    for i in range(len(zq)):
        if not include[i]:
            continue
        logits = [mask_value if mask[i, k] else scale * float(zq[i] @ zc[k]) for k in range(len(zc))]
        total += _lse(logits) - logits[pos[i]]
        n += 1
    return total / max(n, 1)


def ref_cosent(zq, zg, gidx, gy, lam=20.0, eps=1e-6):
    zq, zg = _unit(zq), _unit(zg)
    total, n = 0.0, 0
    R, K = gidx.shape
    for i in range(R):
        terms = [0.0]
        for a in range(K):
            for bb in range(K):
                va = gidx[i, a] >= 0 and gy[i, a] != -1
                vb = gidx[i, bb] >= 0 and gy[i, bb] != -1
                if va and vb and gy[i, a] > gy[i, bb] + eps:
                    sa = float(zq[i] @ zg[gidx[i, a]])
                    sb = float(zq[i] @ zg[gidx[i, bb]])
                    terms.append(lam * (sb - sa) + math.log(gy[i, a] - gy[i, bb]))
        if len(terms) > 1:
            total += _lse(terms)
            n += 1
    return total / max(n, 1)


# Batch builders.
_FIELDS = ("row_valid", "pos_cid", "q_key", "c_valid", "c_key", "c_is_explicit", "c_owner",
           "c_is_label_pool")


def _kw(b):
    return {k: b[k] for k in _FIELDS}


def _masks(b, cfg):
    return compute_masks(b["z_q"], b["z_c"], cfg=cfg, **_kw(b))


def _loss(b, cfg, zq=None, zc=None, scale=SCALE, **extra):
    return infonce_loss(b["z_q"] if zq is None else zq, b["z_c"] if zc is None else zc, scale,
                        cfg=cfg, **_kw(b), **extra)


def _simple_batch(R, C, D, seed, dtype=np.float64):
    """Row i's positive is column i; columns >= R are explicit negatives owned round-robin."""
    rng = np.random.default_rng(seed)
    expl = np.arange(C) >= R
    return dict(
        z_q=_unit(rng.normal(size=(R, D))).astype(dtype),
        z_c=_unit(rng.normal(size=(C, D))).astype(dtype),
        row_valid=np.ones(R, bool), pos_cid=np.arange(R), q_key=np.arange(R, dtype=np.int64) + 1000,
        c_valid=np.ones(C, bool), c_key=np.arange(C, dtype=np.int64) + 5000,
        c_is_explicit=expl, c_owner=np.where(expl, (np.arange(C) - R) % max(R, 1), -1),
        c_is_label_pool=np.zeros(C, bool))


def _planted_batch(seed=0, D=32):
    """A batch with every mask type planted, plus dead slots.

    rows 0..8; columns: 0..6 positives of rows 0..6, 7..8 label pool (rows 7,8 -> label col 7),
    9..14 explicit negatives, 15 dead column.
      q near-dup   : z_q[1] ~ z_q[0]            -> (d) row0 masks col1, row1 masks col0;
                     row1's explicit neg col 9 must stay visible to row0
      t near-dup   : z_c[3] ~ z_c[2]            -> (e) row2 masks col3, row3 masks col2
      label pool   : z_c[8] ~ z_c[4]            -> (e) exempt: row4 keeps col8
      explicit neg : z_c[10] ~ z_c[5]           -> (e) applies: row5 masks col10
      exact target : c_key[6] == c_key[11] == "White."  -> (b) row6 masks col11
      exact source : q_key[7] == q_key[8] (shared label col 7, so (c) has nothing extra to mask);
                     q_key[4] == q_key[6]       -> (c) row4 masks col6, row6 masks col4
      row 9 invalid (row_valid False, pos -1); column 15 invalid
    """
    rng = np.random.default_rng(seed)
    R, C = 10, 16
    zq = _unit(rng.normal(size=(R, D)))
    zc = _unit(rng.normal(size=(C, D)))
    zq[1] = _unit(zq[0] + 0.03 * rng.normal(size=D))
    zc[3] = _unit(zc[2] + 0.03 * rng.normal(size=D))
    zc[8] = _unit(zc[4] + 0.03 * rng.normal(size=D))
    zc[10] = _unit(zc[5] + 0.03 * rng.normal(size=D))
    zq[9] = np.nan                      # dead row garbage
    zc[15] = np.nan                     # dead column garbage
    pos = np.array([0, 1, 2, 3, 4, 5, 6, 7, 7, -1])
    q_key = np.array([_skey(f"q{i}") for i in range(R)], np.int64)
    q_key[8] = q_key[7]
    q_key[6] = q_key[4]
    c_key = np.array([_skey(f"c{k}") for k in range(C)], np.int64)
    c_key[6] = c_key[11] = _skey("White.")
    expl = np.zeros(C, bool)
    expl[9:15] = True
    owner = np.full(C, -1)
    owner[9:15] = [1, 5, 6, 0, 2, 3]
    label = np.zeros(C, bool)
    label[7:9] = True
    row_valid = np.ones(R, bool)
    row_valid[9] = False
    c_valid = np.ones(C, bool)
    c_valid[15] = False
    return dict(z_q=zq, z_c=zc, row_valid=row_valid, pos_cid=pos, q_key=q_key, c_valid=c_valid,
                c_key=c_key, c_is_explicit=expl, c_owner=owner, c_is_label_pool=label)


def _assert_masks_match(b, cfg, label):
    ref = ref_masks(b, cfg)
    for chunk in CHUNKS:
        c = LossConfig(**{**cfg.__dict__, "chunk_rows": chunk})
        m = _masks(b, c)
        got = np.asarray(m.mask)
        if not np.array_equal(got, ref["mask"]):
            diff = np.argwhere(got != ref["mask"])
            raise AssertionError(f"{label} chunk={chunk}: mask differs at {diff.tolist()}")
        np.testing.assert_array_equal(np.asarray(m.include), ref["include"])
        np.testing.assert_array_equal(np.asarray(m.row_ok), ref["row_ok"])
        np.testing.assert_array_equal(np.asarray(m.n_negs), ref["n_negs"])
        np.testing.assert_array_equal(np.asarray(m.row_guard), ref["row_guard"])
        assert bool(m.batch_guard) == ref["batch_guard"], label
        np.testing.assert_allclose(float(m.mean_pos_pair_cos), ref["mean_pp"], atol=1e-12)
        np.testing.assert_allclose(float(m.frac_masked_exact), ref["frac_exact"], atol=1e-12)
        np.testing.assert_allclose(float(m.frac_masked_tau_src), ref["frac_src"], atol=1e-12)
        np.testing.assert_allclose(float(m.frac_masked_tau_tgt), ref["frac_tgt"], atol=1e-12)
        pos = np.asarray(b["pos_cid"])
        for i in np.flatnonzero(ref["row_ok"]):
            assert not got[i, pos[i]], f"{label}: positive masked for row {i}"
    return ref


# Tests.
def test_plain_diagonal_infonce():
    """No masks, C == R, pos_cid = arange -> plain diagonal InfoNCE."""
    R, D = 7, 12
    b = _simple_batch(R, R, D, seed=1)
    cfg = LossConfig(n_min_negs=0)
    loss, m = _loss(b, cfg)
    zq, zc = b["z_q"], b["z_c"]
    expected = 0.0
    for i in range(R):
        row = [SCALE * float(zq[i] @ zc[k]) for k in range(R)]
        expected += _lse(row) - row[i]
    expected /= R
    np.testing.assert_allclose(float(loss), expected, rtol=0, atol=1e-12)
    assert int(m["n_rows_included"]) == R and float(m["frac_masked_exact"]) == 0.0
    assert not np.asarray(_masks(b, cfg).mask).any()
    print(f"PASS test_plain_diagonal_infonce (loss {float(loss):.6f} == ref {expected:.6f})")


def test_exact_target_key_mask():
    """Degenerate answers ("White." x3 + a mined "White." explicit negative): each row whose
    positive is "White." masks exactly the other "White." columns, never its own positive."""
    R, C, D = 5, 8, 16
    b = _simple_batch(R, C, D, seed=2)
    answers = ["White.", "One.", "White.", "Two cats.", "White.", "White.", "Blue.", "One."]
    b["c_key"] = np.array([_skey(s) for s in answers], np.int64)   # cols 5, 6, 7 explicit
    cfg = LossConfig(n_min_negs=0)
    ref = _assert_masks_match(b, cfg, "exact-target")
    white = [k for k, s in enumerate(answers) if s == "White."]
    one = [k for k, s in enumerate(answers) if s == "One."]
    expected = np.zeros((R, C), bool)
    for i in range(R):
        group = white if answers[i] == "White." else one if answers[i] == "One." else [i]
        for k in group:
            if k != i:
                expected[i, k] = True
    got = np.asarray(_masks(b, cfg).mask)
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_allclose(float(_masks(b, cfg).frac_masked_exact), expected.sum() / (R * (C - 1)))
    print(f"PASS test_exact_target_key_mask ({int(expected.sum())} entries masked, "
          f"n_negs={ref['n_negs'].tolist()})")


def test_exact_source_key_mask():
    """Rows 0 and 3 are the same query content: row 0 masks row 3's positive and vice versa.
    Their explicit negatives stay visible to each other under shared visibility."""
    R, C, D = 5, 9, 16
    b = _simple_batch(R, C, D, seed=3)
    b["q_key"] = np.array([_skey("img_A"), _skey("img_B"), _skey("img_C"), _skey("img_A"),
                           _skey("img_D")], np.int64)
    b["c_owner"] = np.array([-1] * R + [0, 3, 3, 1])
    cfg = LossConfig(n_min_negs=0)
    _assert_masks_match(b, cfg, "exact-source")
    got = np.asarray(_masks(b, cfg).mask)
    expected = np.zeros((R, C), bool)
    expected[0, 3] = expected[3, 0] = True
    np.testing.assert_array_equal(got, expected)
    # Key equality is over all components: [N, 2] int32 halves behave identically.
    b2 = dict(b, q_key=split_key64(b["q_key"]), c_key=split_key64(b["c_key"]))
    np.testing.assert_array_equal(np.asarray(_masks(b2, cfg).mask), expected)
    print("PASS test_exact_source_key_mask")


def test_split_key64_keeps_high_bits():
    """Keys equal in their low 32 bits but different overall must NOT be treated as duplicates."""
    keys = np.array([(1 << 33) + 5, 5, -1, (1 << 63) - 1], np.int64)
    halves = split_key64(keys)
    assert halves.dtype == np.int32 and halves.shape == (4, 2)
    eq = (halves[:, None, :] == halves[None, :, :]).all(-1)
    np.testing.assert_array_equal(eq, keys[:, None] == keys[None, :])
    R, C, D = 2, 4, 8
    b = _simple_batch(R, C, D, seed=4)
    b["c_key"] = np.array([(1 << 33) + 5, 5, 7, 9], np.int64)
    cfg = LossConfig(n_min_negs=0)
    for ck in (b["c_key"], split_key64(b["c_key"])):
        assert not np.asarray(_masks(dict(b, c_key=ck), cfg).mask).any()
    print("PASS test_split_key64_keeps_high_bits")


def test_tau_masks_vs_bruteforce():
    """Every mask type planted (see _planted_batch); module == brute force for chunk 1/3/dense,
    including the label-pool exemption for tau_tgt and the explicit-negative exemption for tau_src."""
    b = _planted_batch()
    for vis in ("shared", "private"):
        # default: explicit-negative columns are exempt from tau_tgt (calibration 2026-09-18); the paper's
        # "also mask explicit negatives" semantics is the tau_tgt_explicit=True switch
        for explicit_on in (False, True):
            cfg = LossConfig(tau_src=0.95, tau_tgt=0.95, visibility=vis, n_min_negs=3, tau_tgt_explicit=explicit_on)
            ref = _assert_masks_match(b, cfg, f"planted-{vis}-expl{int(explicit_on)}")
            m = np.asarray(_masks(b, cfg).mask)
            assert bool(m[5, 10]) == explicit_on, "tau_tgt on explicit negatives must follow tau_tgt_explicit"
        cfg = LossConfig(tau_src=0.95, tau_tgt=0.95, visibility=vis, n_min_negs=3)
        ref = _assert_masks_match(b, cfg, f"planted-{vis}")
        m = np.asarray(_masks(b, cfg).mask)
        assert not ref["batch_guard"] and not ref["row_guard"].any(), "guards should stay off here"
        assert m[0, 1] and m[1, 0], "tau_src near-duplicate queries must mask each other's positive"
        assert m[2, 3] and m[3, 2], "tau_tgt near-duplicate targets must be masked"
        assert not m[4, 8], "label-pool column must be exempt from tau_tgt"
        assert not m[5, 10], "explicit negatives are exempt from tau_tgt by default"
        assert m[6, 11], "exact target duplicate (White.) must be masked"
        assert m[4, 6] and m[6, 4], "exact source duplicate must mask the other row's positive"
        assert m[9].all(), "invalid row must be fully masked"
        assert m[:9, 15].all(), "invalid column must be masked for every row"
        if vis == "shared":
            assert not m[0, 9], "tau_src must not hide row 1's explicit negative from row 0"
        else:
            assert m[0, 9] and not m[1, 9], "private: explicit neg visible only to its owner"
    # Without taus the near-duplicates are live negatives again.
    m0 = np.asarray(_masks(b, LossConfig(n_min_negs=3)).mask)
    assert not m0[0, 1] and not m0[2, 3] and not m0[5, 10]
    print(f"PASS test_tau_masks_vs_bruteforce (frac exact/src/tgt = {ref['frac_exact']:.4f}/"
          f"{ref['frac_src']:.4f}/{ref['frac_tgt']:.4f})")


def test_bf16_regression_near_duplicate_not_masked():
    """REGRESSION: cos >= 1-1e-4 on bf16 masked everything with cos >~ 0.998. Inputs arrive as
    bf16; their float32 cosine is 0.998 but bf16 arithmetic rounds it to exactly 1.0. With
    tau = 0.999 the pair must NOT be masked (the function upcasts first); a 0.9996 pair must be."""
    D = 256
    rng = np.random.default_rng(0)
    a = np.full(D, 1.0 / 16.0)                         # exactly representable, unit norm

    def at_cos(target):
        u = rng.normal(size=D)
        u -= (u @ a) * a
        u /= np.linalg.norm(u)
        return target * a + math.sqrt(1 - target ** 2) * u

    b_near, c_dup = at_cos(0.9984), at_cos(0.99965)
    others = _unit(rng.normal(size=(5, D)))
    zc = np.stack([a, b_near, c_dup, others[0], others[1], others[2], others[3]])
    zq = np.stack([a, b_near, c_dup])                  # rows 1/2 exercise tau_src the same way
    zc16, zq16 = jnp.asarray(zc, jnp.bfloat16), jnp.asarray(zq, jnp.bfloat16)
    f32 = lambda x: x.astype(jnp.float32)              # noqa: E731

    cos_ab = float(f32(zc16[0]) @ f32(zc16[1]))
    cos_ac = float(f32(zc16[0]) @ f32(zc16[2]))
    naive_ab = zc16[0] @ zc16[1]                       # what the buggy code effectively did
    assert naive_ab.dtype == jnp.bfloat16
    assert 0.998 <= cos_ab < 0.999, cos_ab
    assert float(naive_ab) == 1.0, float(naive_ab)
    assert float(jnp.asarray(np.float32(cos_ab), jnp.bfloat16)) == 1.0
    assert float(naive_ab) >= 1 - 1e-4                 # the old rule WOULD have masked it
    assert cos_ac > 0.999, cos_ac

    R, C = 3, 7
    batch = dict(z_q=zq16, z_c=zc16, row_valid=np.ones(R, bool), pos_cid=np.array([0, 3, 4]),
                 q_key=np.arange(R, dtype=np.int64), c_valid=np.ones(C, bool),
                 c_key=np.arange(C, dtype=np.int64), c_is_explicit=np.array([0, 1, 1, 0, 0, 1, 1], bool),
                 c_owner=np.array([-1, 0, 0, -1, -1, 1, 2]), c_is_label_pool=np.zeros(C, bool))
    # Guards disabled so they cannot hide a wrong mask.
    cfg = LossConfig(tau_src=0.999, tau_tgt=0.999, n_min_negs=0, guard_row_frac=1.0,
                     guard_batch_cos=2.0, tau_tgt_explicit=True)   # the planted duplicates sit in explicit columns
    m = np.asarray(_masks(batch, cfg).mask)
    assert not m[0, 1], "bf16 near-duplicate (f32 cos 0.998) was masked by tau_tgt: no upcast?"
    assert m[0, 2], "genuine duplicate (cos 0.9996 > 0.999) must be masked by tau_tgt"
    assert not m[0, 3], "tau_src: row 1 (f32 cos 0.998 to row 0) must not mask its positive"
    assert m[0, 4], "tau_src: row 2 (cos 0.9996 to row 0) must mask its positive"
    loss, metrics = _loss(batch, cfg, scale=np.float32(SCALE))
    assert loss.dtype == jnp.float32 and np.isfinite(float(loss))
    grads = jax.grad(lambda q, c: _loss(batch, cfg, zq=q, zc=c, scale=np.float32(SCALE))[0],
                     argnums=(0, 1))(zq16, zc16)
    assert grads[0].dtype == jnp.bfloat16 and all(np.isfinite(np.asarray(g, np.float32)).all()
                                                  for g in grads)
    print(f"PASS test_bf16_regression_near_duplicate_not_masked (f32 cos {cos_ab:.6f}, "
          f"bf16 cos {float(naive_ab)}, NOT masked; cos {cos_ac:.6f} masked)")


def test_private_vs_shared_visibility():
    R, C, D = 3, 9, 16
    b = _simple_batch(R, C, D, seed=5)
    b["c_owner"] = np.array([-1, -1, -1, 0, 0, 1, 1, 2, 2])
    shared = LossConfig(n_min_negs=0, visibility="shared")
    private = LossConfig(n_min_negs=0, visibility="private")
    _assert_masks_match(b, shared, "shared")
    _assert_masks_match(b, private, "private")
    ms = np.asarray(_masks(b, shared).mask)
    mp = np.asarray(_masks(b, private).mask)
    assert not ms.any()
    expected = np.zeros((R, C), bool)
    for i in range(R):
        for k in range(R, C):
            expected[i, k] = b["c_owner"][k] != i
    np.testing.assert_array_equal(mp, expected)
    l_s, met_s = _loss(b, shared)
    l_p, met_p = _loss(b, private)
    zq, zc = b["z_q"], b["z_c"]
    np.testing.assert_allclose(float(l_s), ref_infonce(zq, zc, SCALE, ms, b["pos_cid"], [1] * R), atol=1e-12)
    np.testing.assert_allclose(float(l_p), ref_infonce(zq, zc, SCALE, mp, b["pos_cid"], [1] * R), atol=1e-12)
    assert float(l_p) < float(l_s)
    # mask_value is honoured: a mild -5 keeps visible mass on masked entries, matching the reference.
    l_mv, _ = _loss(b, LossConfig(n_min_negs=0, visibility="private", mask_value=-5.0))
    np.testing.assert_allclose(float(l_mv), ref_infonce(zq, zc, SCALE, mp, b["pos_cid"], [1] * R,
                                                        mask_value=-5.0), atol=1e-12)
    assert abs(float(l_mv) - float(l_p)) > 1e-4
    print(f"PASS test_private_vs_shared_visibility (shared {float(l_s):.4f} > private {float(l_p):.4f})")


def test_row_guard_triggers_above_20_percent():
    """Row 0: tau_tgt would remove 3 of 10 surviving negatives (30% > 20%) -> guard drops tau
    masks for row 0. Row 1: 2 of 10 (exactly 20%, not MORE) -> masks applied."""
    rng = np.random.default_rng(6)
    R, C, D = 2, 11, 32
    zc = _unit(rng.normal(size=(C, D)))
    for k in (2, 3, 4):
        zc[k] = _unit(zc[0] + 0.02 * rng.normal(size=D))
    for k in (5, 6):
        zc[k] = _unit(zc[1] + 0.02 * rng.normal(size=D))
    b = _simple_batch(R, C, D, seed=6)
    b["z_c"] = zc
    cfg = LossConfig(tau_tgt=0.95, n_min_negs=0, tau_tgt_explicit=True)   # planted duplicates are explicit columns
    ref = _assert_masks_match(b, cfg, "row-guard")
    m = _masks(b, cfg)
    mask = np.asarray(m.mask)
    assert np.asarray(m.row_guard).tolist() == [True, False]
    assert not mask[0].any(), "guarded row must keep its tau candidates"
    assert mask[1, 5] and mask[1, 6] and mask[1].sum() == 2
    _, metrics = _loss(b, cfg)
    assert int(metrics["n_guard_rows"]) == 1
    np.testing.assert_allclose(float(metrics["frac_masked_tau_tgt"]), 2 / 20)
    # Push row 1 over the line (3 of 10) -> both rows guarded.
    b["z_c"] = zc.copy()
    b["z_c"][7] = _unit(zc[1] + 0.02 * rng.normal(size=D))
    assert np.asarray(_masks(b, cfg).row_guard).tolist() == [True, True]
    _assert_masks_match(b, cfg, "row-guard-2")
    print(f"PASS test_row_guard_triggers_above_20_percent (n_negs {ref['n_negs'].tolist()})")


def test_batch_guard_triggers_when_mean_cos_exceeds_0_9():
    """Collapsed batch: all positives pairwise cos = 0.95 > 0.9 -> tau disabled for the batch
    (even though every pair is above tau_tgt). At pairwise cos 0.85 the guard stays off."""
    R, D = 6, 16
    rng = np.random.default_rng(7)
    q, _ = np.linalg.qr(rng.normal(size=(D, R + 1)))
    base, ortho = q[:, 0], q[:, 1:].T

    def collapsed(rho):
        return math.sqrt(rho) * base[None, :] + math.sqrt(1 - rho) * ortho

    b = _simple_batch(R, R, D, seed=7)
    for rho, expect in ((0.95, True), (0.85, False)):
        b["z_c"] = collapsed(rho)
        cfg = LossConfig(tau_tgt=0.8, n_min_negs=0, guard_row_frac=1.0)
        ref = _assert_masks_match(b, cfg, f"batch-guard-{rho}")
        m = _masks(b, cfg)
        assert bool(m.batch_guard) is expect, (rho, float(m.mean_pos_pair_cos))
        np.testing.assert_allclose(float(m.mean_pos_pair_cos), rho, atol=1e-12)
        mask = np.asarray(m.mask)
        if expect:
            assert not mask.any(), "batch guard must disable every tau mask"
        else:
            assert mask.sum() == R * (R - 1), "without the guard every non-positive is above tau"
        _, met = _loss(b, cfg)
        assert bool(met["batch_guard_triggered"]) is expect
    print("PASS test_batch_guard_triggers_when_mean_cos_exceeds_0_9")


def _grads(b, cfg, zq, zc, scale):
    f = lambda q, c, s: _loss(b, cfg, zq=q, zc=c, scale=s)[0]  # noqa: E731
    return jax.value_and_grad(f, argnums=(0, 1, 2))(jnp.asarray(zq), jnp.asarray(zc), jnp.asarray(scale))


def test_fully_masked_row_excluded_and_grads_finite():
    """Every in-batch answer is "White." (so (b) masks all other positives) and visibility is
    private; row 0 owns no explicit negatives -> row 0 has 0 negatives -> excluded, while rows
    1-3 keep their own explicit negatives. Dead row 4 / dead column 4 hold NaN garbage.
    Loss and all grads stay finite; excluded and dead slots get exactly zero gradient."""
    R, C, D = 5, 9, 16
    rng = np.random.default_rng(8)
    b = dict(
        z_q=_unit(rng.normal(size=(R, D))), z_c=_unit(rng.normal(size=(C, D))),
        row_valid=np.array([1, 1, 1, 1, 0], bool), pos_cid=np.array([0, 1, 2, 3, -1]),
        q_key=np.arange(R, dtype=np.int64),
        c_valid=np.array([1, 1, 1, 1, 0, 1, 1, 1, 1], bool),
        c_key=np.array([_skey("White.")] * 4 + [0] + [_skey(f"neg{k}") for k in range(5, C)], np.int64),
        c_is_explicit=np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], bool),
        c_owner=np.array([-1, -1, -1, -1, -1, 1, 2, 3, 3]),
        c_is_label_pool=np.zeros(C, bool))
    b["z_q"][4] = np.nan
    b["z_c"][4] = np.nan
    cfg = LossConfig(n_min_negs=1, tau_tgt=0.9, visibility="private")
    ref = _assert_masks_match(b, cfg, "fully-masked")
    m = _masks(b, cfg)
    assert np.asarray(m.n_negs)[0] == 0 and not bool(np.asarray(m.include)[0])
    assert np.asarray(m.include).tolist() == ref["include"].tolist()
    (loss, g) = _grads(b, cfg, b["z_q"], b["z_c"], SCALE)
    assert np.isfinite(float(loss))
    for name, arr in zip(("z_q", "z_c", "logit_scale"), g):
        assert np.isfinite(np.asarray(arr)).all(), f"non-finite grad for {name}"
    assert not np.asarray(g[0])[0].any(), "excluded row must receive zero gradient"
    assert not np.asarray(g[0])[4].any() and not np.asarray(g[1])[4].any(), "dead slots: zero grad"
    assert np.asarray(g[1])[5:].any(), "live explicit negatives must still receive gradient"
    np.testing.assert_allclose(
        float(loss), ref_infonce(np.nan_to_num(b["z_q"]), np.nan_to_num(b["z_c"]), SCALE, ref["mask"],
                                 b["pos_cid"], ref["include"]), atol=1e-12)
    # Every row excluded -> loss 0, grads 0, still finite.
    cfg_all = LossConfig(n_min_negs=10 ** 6)
    (loss0, g0) = _grads(b, cfg_all, b["z_q"], b["z_c"], SCALE)
    assert float(loss0) == 0.0 and all(np.isfinite(np.asarray(x)).all() for x in g0)
    _, met = _loss(b, cfg)
    print(f"PASS test_fully_masked_row_excluded_and_grads_finite (included {int(met['n_rows_included'])}, "
          f"excluded {int(met['n_rows_excluded'])}, loss {float(loss):.4f})")


def test_chunked_equals_dense_value_and_grads():
    """chunk_rows=1/3 vs dense in f64: identical masks, loss and grads (z_q, z_c, logit_scale)."""
    b = _planted_batch(seed=9)
    zq = np.nan_to_num(b["z_q"])
    zc = np.nan_to_num(b["z_c"])
    for vis in ("shared", "private"):
        dense_cfg = LossConfig(tau_src=0.95, tau_tgt=0.95, visibility=vis, n_min_negs=3,
                               chunk_rows=10 ** 4, mrl_dims=(8, 32))
        ref_m = ref_masks(dict(b, z_q=zq, z_c=zc), dense_cfg)
        (l_dense, g_dense) = _grads(b, dense_cfg, zq, zc, 17.0)
        ref = np.mean([ref_infonce(_unit_safe(zq[:, :d]), _unit_safe(zc[:, :d]), 17.0, ref_m["mask"],
                                   b["pos_cid"], ref_m["include"]) for d in (8, 32)])
        np.testing.assert_allclose(float(l_dense), ref, rtol=0, atol=1e-12)
        for chunk in (1, 3, 4):
            cfg = LossConfig(**{**dense_cfg.__dict__, "chunk_rows": chunk})
            (l_c, g_c) = _grads(b, cfg, zq, zc, 17.0)
            np.testing.assert_allclose(float(l_c), float(l_dense), rtol=0, atol=1e-13)
            for gc, gd in zip(g_c, g_dense):
                np.testing.assert_allclose(np.asarray(gc), np.asarray(gd), rtol=0, atol=1e-13)
    # The logit_scale gradient is non-trivial (it really flows).
    assert abs(float(g_dense[2])) > 1e-6
    print(f"PASS test_chunked_equals_dense_value_and_grads (loss {float(l_dense):.6f}, "
          f"dL/dscale {float(g_dense[2]):+.5f})")


def _unit_safe(x):
    x = np.asarray(x, np.float64)
    return x / np.sqrt(np.maximum((x * x).sum(-1, keepdims=True), 1e-12))


def test_mrl_is_mean_of_per_dim_losses_with_same_masks():
    b = _planted_batch(seed=10)
    zq, zc = np.nan_to_num(b["z_q"]), np.nan_to_num(b["z_c"])
    bb = dict(b, z_q=zq, z_c=zc)
    dims = (4, 12, 32)
    cfg = LossConfig(tau_src=0.95, tau_tgt=0.95, n_min_negs=3, mrl_dims=dims, chunk_rows=4)
    loss, met = _loss(bb, cfg)
    ref_m = ref_masks(bb, cfg)                     # full-dimension masks
    per_dim_ref = [ref_infonce(_unit_safe(zq[:, :d]), _unit_safe(zc[:, :d]), SCALE, ref_m["mask"],
                               b["pos_cid"], ref_m["include"]) for d in dims]
    np.testing.assert_allclose(np.asarray(met["loss_per_dim"]), per_dim_ref, rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(loss), np.mean(per_dim_ref), rtol=0, atol=1e-12)
    # Same thing through the module: single-dimension losses with the FULL-D masks injected.
    full_masks = _masks(bb, cfg)
    single = []
    for d in dims:
        l_d, _ = infonce_loss(_unit_safe(zq[:, :d]), _unit_safe(zc[:, :d]), SCALE,
                              cfg=LossConfig(**{**cfg.__dict__, "mrl_dims": ()}), masks=full_masks,
                              **_kw(bb))
        single.append(float(l_d))
    np.testing.assert_allclose(float(loss), np.mean(single), rtol=0, atol=1e-12)
    # Masks recomputed at a truncated dimension would differ; this batch shows it matters.
    trunc_masks = np.asarray(compute_masks(_unit_safe(zq[:, :4]), _unit_safe(zc[:, :4]), cfg=cfg,
                                           **_kw(bb)).mask)
    assert not np.array_equal(trunc_masks, np.asarray(full_masks.mask))
    # Metrics are measured at full D even when D is not an MRL dim.
    _, met2 = _loss(bb, LossConfig(**{**cfg.__dict__, "mrl_dims": (4, 12)}))
    np.testing.assert_allclose(float(met2["mean_pos_cos"]), float(met["mean_pos_cos"]), atol=1e-12)
    print(f"PASS test_mrl_is_mean_of_per_dim_losses_with_same_masks (per-dim "
          f"{[round(x, 4) for x in per_dim_ref]})")


def test_cosent_matches_bruteforce_and_properties():
    rng = np.random.default_rng(12)
    R, M, K, D = 6, 15, 5, 16
    zq = rng.normal(size=(R, D))
    zg = rng.normal(size=(M, D))
    gidx = rng.integers(0, M, size=(R, K))
    gy = rng.integers(0, 4, size=(R, K)).astype(np.float64) + rng.random((R, K)) * 0.5
    gidx[0, 1] = -1                        # invalid index
    gy[1, 2] = -1                          # unscored
    gy[2, :] = 2.0                         # all ties -> no pair -> row excluded from the average
    gidx[3, :] = -1                        # no valid entries
    loss, met = cosent_loss(zq, zg, gidx, gy)
    ref = ref_cosent(zq, zg, gidx, gy)
    np.testing.assert_allclose(float(loss), ref, rtol=0, atol=1e-12)
    assert int(met["n_rows_with_pairs"]) == 4, int(met["n_rows_with_pairs"])

    # Invariance to a constant shift of every scored y (the -1 sentinel is not a score).
    for shift in (3.7, -2.25):
        gy_s = np.where(gy == -1, -1.0, gy + shift)
        np.testing.assert_allclose(float(cosent_loss(zq, zg, gidx, gy_s)[0]), float(loss),
                                   rtol=0, atol=1e-12)
        np.testing.assert_allclose(ref_cosent(zq, zg, gidx, gy_s), ref, rtol=0, atol=1e-12)

    # Lower loss when similarities are ordered like the scores.
    q = np.zeros((1, 3))
    q[0, 0] = 1.0
    sims = np.array([0.9, 0.5, 0.1])
    g = np.stack([[s, math.sqrt(1 - s * s), 0.0] for s in sims])
    idx = np.array([[0, 1, 2]])
    l_conc = float(cosent_loss(q, g, idx, np.array([[3.0, 2.0, 1.0]]))[0])
    l_disc = float(cosent_loss(q, g, idx, np.array([[1.0, 2.0, 3.0]]))[0])
    assert l_conc < l_disc, (l_conc, l_disc)
    np.testing.assert_allclose(l_conc, ref_cosent(q, g, idx, np.array([[3.0, 2.0, 1.0]])), atol=1e-12)

    # Grads finite even with NaN garbage in unreferenced z_g rows; jit works.
    zg_nan = zg.copy()
    zg_nan[14] = np.nan
    gidx2 = np.where(gidx == 14, 0, gidx)
    f = lambda a, c: cosent_loss(a, c, gidx2, gy)[0]  # noqa: E731
    val, grads = jax.value_and_grad(f, argnums=(0, 1))(jnp.asarray(zq), jnp.asarray(zg_nan))
    assert np.isfinite(float(val)) and all(np.isfinite(np.asarray(x)).all() for x in grads)
    np.testing.assert_allclose(float(jax.jit(f)(jnp.asarray(zq), jnp.asarray(zg_nan))), float(val),
                               atol=1e-12)
    print(f"PASS test_cosent_matches_bruteforce_and_properties (loss {float(loss):.5f}; "
          f"concordant {l_conc:.4f} < discordant {l_disc:.4f})")


def test_metrics_sanity():
    R, C, D = 8, 12, 64
    b = _simple_batch(R, C, D, seed=13)
    b["z_c"] = b["z_c"].copy()
    b["z_c"][:R] = b["z_q"]                       # positives dominate
    cfg = LossConfig(n_min_negs=2)
    loss, met = _loss(b, cfg)
    assert float(met["acc_at_1"]) == 1.0
    np.testing.assert_allclose(float(met["mean_pos_cos"]), 1.0, atol=1e-12)
    zq, zc = b["z_q"], b["z_c"]
    top1 = np.mean([max(float(zq[i] @ zc[k]) for k in range(C) if k != i) for i in range(R)])
    np.testing.assert_allclose(float(met["mean_top1_neg_cos"]), top1, atol=1e-12)
    assert float(met["mean_top1_neg_cos"]) < 0.6
    assert int(met["n_rows_included"]) == R and int(met["n_rows_excluded"]) == 0
    assert int(met["n_guard_rows"]) == 0 and not bool(met["batch_guard_triggered"])
    assert set(met) >= {"loss", "loss_per_dim", "n_rows_included", "n_rows_excluded",
                        "frac_masked_exact", "frac_masked_tau_src", "frac_masked_tau_tgt",
                        "n_guard_rows", "batch_guard_triggered", "acc_at_1", "mean_pos_cos",
                        "mean_top1_neg_cos"}
    # Swap two rows' positives -> those rows are wrong at top-1.
    b2 = dict(b, pos_cid=np.array([1, 0] + list(range(2, R))))
    _, met2 = _loss(b2, cfg)
    np.testing.assert_allclose(float(met2["acc_at_1"]), (R - 2) / R)
    print(f"PASS test_metrics_sanity (acc 1.0, mean_top1_neg_cos {float(met['mean_top1_neg_cos']):.3f})")


def test_jit_compiles_whole_loss():
    b = _planted_batch(seed=14)
    zq = jnp.asarray(np.nan_to_num(b["z_q"]), jnp.float32)
    zc = jnp.asarray(np.nan_to_num(b["z_c"]), jnp.float32)
    cfg = LossConfig(tau_src=0.95, tau_tgt=0.95, visibility="private", n_min_negs=3, chunk_rows=4,
                     mrl_dims=(8, 16, 32))
    scale = jnp.asarray(SCALE, jnp.float32)
    eager, _ = infonce_loss(zq, zc, scale, cfg=cfg, **_kw(b))
    jitted, met = jax.jit(infonce_loss)(zq, zc, scale, cfg=cfg, **_kw(b))   # cfg is a static pytree
    np.testing.assert_allclose(float(jitted), float(eager), rtol=1e-6)
    step = jax.jit(jax.value_and_grad(
        functools.partial(lambda q, c, s, cfg: infonce_loss(q, c, s, cfg=cfg, **_kw(b)), cfg=cfg),
        argnums=(0, 1, 2), has_aux=True))
    (val, aux), grads = step(zq, zc, scale)
    assert val.dtype == jnp.float32 and np.isfinite(float(val))
    assert all(np.isfinite(np.asarray(g)).all() for g in grads)
    np.testing.assert_allclose(float(val), float(eager), rtol=1e-6)
    print(f"PASS test_jit_compiles_whole_loss (f32 loss {float(val):.5f}, "
          f"acc {float(aux['acc_at_1']):.3f})")


def test_backward_saves_no_float_logit_blocks():
    """Memory design: under reverse-mode AD the only saved residual with a candidate axis is the
    boolean mask; float logits are recomputed per chunk (jax.checkpoint inside jax.lax.map)."""
    import contextlib
    import io
    import re

    from jax.ad_checkpoint import print_saved_residuals

    R, C, D = 16, 37, 12                      # C is a unique size so it is recognizable
    b = _simple_batch(R, C, D, seed=16, dtype=np.float32)
    for chunk in (4, 10 ** 4):
        cfg = LossConfig(tau_src=0.9, tau_tgt=0.9, n_min_negs=1, chunk_rows=chunk, mrl_dims=(6, 12))
        f = lambda q, c, s: _loss(b, cfg, zq=q, zc=c, scale=s)[0]  # noqa: E731
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            print_saved_residuals(f, jnp.asarray(b["z_q"]), jnp.asarray(b["z_c"]),
                                  jnp.asarray(SCALE, jnp.float32))
        lines = buf.getvalue().splitlines()
        parsed = []                            # e.g. "f32[4,4,37] output of scan from ..."
        for ln in lines:
            mt = re.match(r"\s*([a-z]+\d*)\[([0-9,]*)\]", ln)
            if mt:
                parsed.append((mt.group(1), [int(x) for x in mt.group(2).split(",") if x]))
        assert len(parsed) == len(lines) > 0, f"unrecognized residual format: {lines[:3]}"
        c_axis = [(dt, dims) for dt, dims in parsed if dims and dims[-1] == C]
        # A float block with a candidate axis that covers all rows = saved [R, C] logits.
        logit_blocks = [(dt, dims) for dt, dims in c_axis
                        if dt.lstrip("b").startswith("f") and int(np.prod(dims)) >= R * C]
        assert not logit_blocks, f"chunk={chunk}: full logit-sized float residuals saved: {logit_blocks}"
        assert any(dt == "bool" for dt, _ in c_axis), "expected the boolean mask as the C-axis residual"
    print(f"PASS test_backward_saves_no_float_logit_blocks ({len(parsed)} residuals; C-axis: {c_axis})")


def test_project_log_logit_scale_and_config_validation():
    x = jnp.asarray([0.0, math.log(20.0), 10.0])
    y = np.asarray(project_log_logit_scale(x))
    np.testing.assert_allclose(y, [math.log(10.0), math.log(20.0), math.log(50.0)])
    for bad in (dict(visibility="public"), dict(mask_value=-math.inf), dict(mask_value=0.0),
                dict(chunk_rows=0), dict(mrl_dims=(0,)), dict(mrl_dims=(8, 8)),
                dict(guard_row_frac=1.5), dict(n_min_negs=-1), dict(tau_src=float("nan"))):
        try:
            LossConfig(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"LossConfig({bad}) did not raise")
    b = _simple_batch(3, 4, 8, seed=15)
    try:
        _loss(b, LossConfig(mrl_dims=(16,)))
    except ValueError:
        pass
    else:
        raise AssertionError("mrl dim > D did not raise")
    print("PASS test_project_log_logit_scale_and_config_validation")


if __name__ == "__main__":
    test_plain_diagonal_infonce()
    test_exact_target_key_mask()
    test_exact_source_key_mask()
    test_split_key64_keeps_high_bits()
    test_tau_masks_vs_bruteforce()
    test_bf16_regression_near_duplicate_not_masked()
    test_private_vs_shared_visibility()
    test_row_guard_triggers_above_20_percent()
    test_batch_guard_triggers_when_mean_cos_exceeds_0_9()
    test_fully_masked_row_excluded_and_grads_finite()
    test_chunked_equals_dense_value_and_grads()
    test_mrl_is_mean_of_per_dim_losses_with_same_masks()
    test_cosent_matches_bruteforce_and_properties()
    test_metrics_sanity()
    test_jit_compiles_whole_loss()
    test_backward_saves_no_float_logit_blocks()
    test_project_log_logit_scale_and_config_validation()
    print("\nALL WEMM LOSS TESTS PASSED")
