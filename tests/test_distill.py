"""CPU tests for distillation (2026-10-01): the KD loss, the teacher arrays of the packer, the teacher store, the
teacher_rows item contract and the train step with the KD term.

Pinned:
  * ``kd_loss`` equals a numpy reference (fwd and sym), its gradient equals central differences, dead rows /
    columns get exactly zero gradient, rows without a teacher vector or whose positive has none stay out
  * the packer's ``t_row`` / ``t_col``: a row's query vector on its row, its positive vector on its positive column
    (shared columns once), label columns from the label table, explicit negatives without a vector
  * ``TeacherStore``: attach by record_key (hits, misses, rows already attached untouched), label vectors, coverage,
    refusals on a registry / shard list / vocabulary mismatch (warnings with allow_mismatch)
  * ``teacher_rows``: teacher inputs per modality signature, identical inputs encoded once, parts keep only rows
    whose query and positive were both encoded
  * train step: batches without teacher arrays give the KD-free loss bitwise; with them, GradCache (2 / 3 micro-batches)
    equals the single pass; the KD term changes the gradient and reports its metrics
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from openembed import records as R  # noqa: E402
from openembed.losses import KDConfig, LossConfig, compute_masks, kd_loss, split_key64  # noqa: E402


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# =========================================================================== kd_loss
def _toy(seed=0, R_=6, C=9, D=8, Dt=5):
    rng = np.random.default_rng(seed)
    zq, zc = _unit(rng.normal(size=(R_, D))), _unit(rng.normal(size=(C, D)))
    tq, tc = _unit(rng.normal(size=(R_, Dt))), _unit(rng.normal(size=(C, Dt)))
    row_valid = np.array([1, 1, 1, 1, 1, 0], bool)
    pos = np.array([0, 1, 2, 3, 4, -1])
    q_key = split_key64(np.arange(R_) + 100)
    c_valid = np.array([1] * 8 + [0], bool)
    c_key = split_key64(np.arange(C) + 1000)
    c_key[5] = c_key[0]                                  # column 5 duplicates column 0 (exact target duplicate)
    c_expl = np.zeros(C, bool)
    c_expl[6] = True
    owner = np.full(C, -1)
    owner[6] = 2
    t_row_ok = np.array([1, 1, 1, 0, 1, 1], bool)
    t_col_ok = np.array([1, 1, 1, 1, 0, 1, 0, 1, 1], bool)
    args = dict(row_valid=row_valid, pos_cid=pos, q_key=q_key, c_valid=c_valid, c_key=c_key, c_is_explicit=c_expl,
                c_owner=owner, c_is_label_pool=np.zeros(C, bool))
    masks = compute_masks(zq, zc, cfg=LossConfig(n_min_negs=1), **args)
    return zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid


def _kd_ref(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, scale, tau, mode, min_cols=2):
    mask, inc, ps = np.asarray(masks.mask), np.asarray(masks.include), np.asarray(masks.pos_safe)
    tcol = t_col_ok & c_valid
    tot, n = 0.0, 0
    for i in range(zq.shape[0]):
        vis = (~mask[i]) & tcol
        if not (inc[i] and t_row_ok[i] and tcol[ps[i]] and vis.sum() >= min_cols):
            continue
        s = (scale * zq[i] @ zc.T)[vis]
        t = ((tq[i] @ tc.T) / tau)[vis]
        lps = s - np.log(np.sum(np.exp(s - s.max()))) - s.max()
        lpt = t - np.log(np.sum(np.exp(t - t.max()))) - t.max()
        kd = np.sum(np.exp(lpt) * (lpt - lps))
        if mode == "sym":
            kd += np.sum(np.exp(lps) * (lps - lpt))
        tot += kd
        n += 1
    return tot / max(n, 1), n


@pytest.mark.parametrize("mode", ["fwd", "sym"])
def test_kd_loss_matches_numpy_and_central_differences(mode):
    with jax.experimental.enable_x64():
        zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy()
        cfg = KDConfig(weight=1.0, tau_teacher=0.05, mode=mode, chunk_rows=4)
        scale = 20.0

        def f(a, b):
            return kd_loss(a, b, scale, tq, tc, masks=masks, t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid,
                           cfg=cfg)

        loss, met = f(zq, zc)
        ref, n = _kd_ref(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, scale, 0.05, mode)
        assert n == 3 and int(met["kd_rows"]) == n
        assert abs(float(loss) - ref) <= 1e-10 * max(1.0, abs(ref))
        gq, gc = jax.grad(lambda a, b: f(a, b)[0], argnums=(0, 1))(jnp.asarray(zq), jnp.asarray(zc))
        assert float(jnp.abs(gq[5]).sum()) == 0.0 and float(jnp.abs(gc[8]).sum()) == 0.0     # dead row / column
        assert float(jnp.abs(gq[3]).sum()) == 0.0              # row 3 has no teacher query vector
        for (i, j) in ((1, 2), (0, 5), (4, 7)):
            e = np.zeros_like(zq)
            e[i, j] = 1e-6
            fd = (float(f(zq + e, zc)[0]) - float(f(zq - e, zc)[0])) / 2e-6
            assert abs(fd - float(gq[i, j])) <= 1e-6 * max(1.0, abs(fd)), (i, j, fd, float(gq[i, j]))


def test_kd_loss_without_teacher_is_zero_and_finite():
    zq, zc, tq, tc, masks, _, _, c_valid = _toy()
    none = np.zeros(zq.shape[0], bool)
    loss, met = kd_loss(zq, zc, 20.0, tq, tc, masks=masks, t_row_ok=none, t_col_ok=np.zeros(zc.shape[0], bool),
                        c_valid=c_valid, cfg=KDConfig())
    assert float(loss) == 0.0 and int(met["kd_rows"]) == 0
    g = jax.grad(lambda a: kd_loss(a, zc, 20.0, tq, tc, masks=masks, t_row_ok=none,
                                   t_col_ok=np.zeros(zc.shape[0], bool), c_valid=c_valid, cfg=KDConfig())[0])(zq)
    assert bool(jnp.all(g == 0))


def test_kd_config_validation():
    with pytest.raises(ValueError):
        KDConfig(mode="rev")
    with pytest.raises(ValueError):
        KDConfig(tau_teacher=0.0)
    with pytest.raises(ValueError):
        KDConfig(min_cols=0)
    for bad in (dict(dkd=1), dict(dkd=True, dkd_alpha=-0.1), dict(dkd=True, dkd_beta=float("nan"))):
        with pytest.raises(ValueError):
            KDConfig(**bad)


# =========================================================================== decoupled KD (2026-10-09)
def _rows_logits(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, scale, tau, min_cols=2):
    """Masked student / teacher logits, visibility and positive of every row that takes part (numpy, as kd_loss)."""
    mask, inc, ps = np.asarray(masks.mask), np.asarray(masks.include), np.asarray(masks.pos_safe)
    tcol = t_col_ok & c_valid
    out = []
    for i in range(zq.shape[0]):
        vis = (~mask[i]) & tcol
        if not (inc[i] and t_row_ok[i] and tcol[ps[i]] and vis.sum() >= min_cols):
            continue
        out.append((np.where(vis, scale * zq[i] @ zc.T, -1e9), np.where(vis, (tq[i] @ tc.T) / tau, -1e9), vis, ps[i]))
    return out


def _lsm(x, keep):
    m = x[keep].max()
    return x - (np.log(np.sum(np.exp(x[keep] - m))) + m)


def _dkd_ref_row(s, t, vis, pos):
    lps, lpt = _lsm(s, vis), _lsm(t, vis)
    ps, pt = np.exp(lps), np.exp(lpt)
    b_s = np.array([ps[pos], ps[vis].sum() - ps[pos]])
    b_t = np.array([pt[pos], pt[vis].sum() - pt[pos]])
    neg = vis.copy()
    neg[pos] = False
    lsn, ltn = _lsm(s, neg), _lsm(t, neg)
    tc_f = float(np.sum(b_t * (np.log(b_t) - np.log(b_s))))
    tc_r = float(np.sum(b_s * (np.log(b_s) - np.log(b_t))))
    nc_f = float(np.sum(np.exp(ltn[neg]) * (ltn[neg] - lsn[neg])))
    nc_r = float(np.sum(np.exp(lsn[neg]) * (lsn[neg] - ltn[neg])))
    kl_f = float(np.sum(pt[vis] * (lpt[vis] - lps[vis])))
    kl_r = float(np.sum(ps[vis] * (lps[vis] - lpt[vis])))
    return tc_f, nc_f, tc_r, nc_r, kl_f, kl_r, float(pt[pos]), float(ps[pos])


def test_dkd_terms_decompose_the_classical_kl():
    """KL(p_t||p_s) = TCKD_fwd + (1 - p_t(pos)) NCKD_fwd and KL(p_s||p_t) = TCKD_rev + (1 - p_s(pos)) NCKD_rev, and the
    jax parts equal the numpy ones."""
    from openembed.losses import _dkd_terms
    with jax.experimental.enable_x64():
        for seed in range(3):
            zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy(seed)
            rows = _rows_logits(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, 20.0, 0.05)
            assert len(rows) >= 2
            for s, t, vis, pos in rows:
                tc_f, nc_f, tc_r, nc_r, kl_f, kl_r, pt_pos, ps_pos = _dkd_ref_row(s, t, vis, pos)
                assert abs(kl_f - (tc_f + (1 - pt_pos) * nc_f)) <= 1e-10 * max(1.0, kl_f)
                assert abs(kl_r - (tc_r + (1 - ps_pos) * nc_r)) <= 1e-10 * max(1.0, kl_r)
                got = _dkd_terms(jnp.asarray(s)[None], jnp.asarray(t)[None], jnp.asarray(vis)[None],
                                 jnp.asarray([pos]), jnp.asarray(-1e9))
                for g, r in zip(got, (tc_f, nc_f, tc_r, nc_r)):
                    assert abs(float(g[0]) - r) <= 1e-9 * max(1.0, abs(r)), (float(g[0]), r)
        # a row whose only visible column is the positive: NCKD is 0, everything finite
        s = jnp.asarray([[3.0, -1e9, -1e9]])
        got = _dkd_terms(s, s * 0.5, jnp.asarray([[True, False, False]]), jnp.asarray([0]), jnp.asarray(-1e9))
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in got) and float(got[1][0]) == 0.0


@pytest.mark.parametrize("mode", ["fwd", "sym"])
def test_kd_loss_dkd_matches_numpy_and_central_differences(mode):
    with jax.experimental.enable_x64():
        zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy()
        a_, b_ = 0.7, 2.0
        cfg = KDConfig(weight=1.0, tau_teacher=0.05, mode=mode, chunk_rows=4, dkd=True, dkd_alpha=a_, dkd_beta=b_)
        scale = 20.0

        def f(a, b):
            return kd_loss(a, b, scale, tq, tc, masks=masks, t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid,
                           cfg=cfg)

        loss, met = f(zq, zc)
        rows = _rows_logits(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, scale, 0.05)
        ref = 0.0
        for s, t, vis, pos in rows:
            tc_f, nc_f, tc_r, nc_r = _dkd_ref_row(s, t, vis, pos)[:4]
            ref += a_ * tc_f + b_ * nc_f + ((a_ * tc_r + b_ * nc_r) if mode == "sym" else 0.0)
        ref /= len(rows)
        assert int(met["kd_rows"]) == len(rows) == 3
        assert abs(float(loss) - ref) <= 1e-10 * max(1.0, abs(ref))
        classic, _ = kd_loss(zq, zc, scale, tq, tc, masks=masks, t_row_ok=t_row_ok, t_col_ok=t_col_ok,
                             c_valid=c_valid, cfg=KDConfig(weight=1.0, tau_teacher=0.05, mode=mode, chunk_rows=4))
        assert abs(float(classic) - _kd_ref(zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid, scale, 0.05,
                                            mode)[0]) <= 1e-10              # the default path is the classical KL
        gq, gc = jax.grad(lambda a, b: f(a, b)[0], argnums=(0, 1))(jnp.asarray(zq), jnp.asarray(zc))
        assert float(jnp.abs(gq[5]).sum()) == 0.0 and float(jnp.abs(gc[8]).sum()) == 0.0     # dead row / column
        assert float(jnp.abs(gq[3]).sum()) == 0.0              # row 3 has no teacher query vector
        assert bool(jnp.all(jnp.isfinite(gq))) and bool(jnp.all(jnp.isfinite(gc)))
        for (i, j) in ((1, 2), (0, 5), (4, 7)):
            e = np.zeros_like(zq)
            e[i, j] = 1e-6
            fd = (float(f(zq + e, zc)[0]) - float(f(zq - e, zc)[0])) / 2e-6
            assert abs(fd - float(gq[i, j])) <= 1e-6 * max(1.0, abs(fd)), (i, j, fd, float(gq[i, j]))
        for (i, j) in ((0, 1), (2, 3)):
            e = np.zeros_like(zc)
            e[i, j] = 1e-6
            fd = (float(f(zq, zc + e)[0]) - float(f(zq, zc - e)[0])) / 2e-6
            assert abs(fd - float(gc[i, j])) <= 1e-6 * max(1.0, abs(fd)), (i, j, fd, float(gc[i, j]))


def test_kd_loss_dkd_weighs_the_negatives_part_fully():
    """With dkd the negatives-only part has its own weight: at alpha = beta = 1 the loss exceeds the classical KL
    (whose NCKD weight is 1 - p_t(pos) < 1) whenever NCKD > 0."""
    zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy(1)
    kw = dict(masks=masks, t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid)
    classic, _ = kd_loss(zq, zc, 20.0, tq, tc, cfg=KDConfig(tau_teacher=0.05, mode="fwd"), **kw)
    dkd, _ = kd_loss(zq, zc, 20.0, tq, tc, cfg=KDConfig(tau_teacher=0.05, mode="fwd", dkd=True), **kw)
    assert float(dkd) > float(classic) > 0


# =========================================================================== packer
def _rows_with_teacher(kind, g, n, dim, seed=0, every=1):
    from openembed import smoke_data as SD
    import test_train_step as T
    rows = SD.synthetic_rows(T.SPECS[kind], n, seed=seed, step=0, dataset_id="synthetic")
    rng = np.random.default_rng(seed + 7)
    for i, r in enumerate(rows):
        if i % every == 0:
            r.teacher_q = _unit(rng.normal(size=(1, dim)))[0].astype(np.float16)
            r.teacher_p = _unit(rng.normal(size=(1, dim)))[0].astype(np.float16)
    return rows


def test_packer_teacher_arrays_follow_rows_and_columns():
    import test_train_step as T
    from openembed.packer import StepPacker, check_batch
    g = T.geometry("t2t")
    rows = _rows_with_teacher("t2t", g, 8, 16, every=2)        # rows 0, 2, 4, 6 have vectors
    res = StepPacker(g, teacher_dim=16).pack(step=0, dataset_id="synthetic", rows=rows)
    b = res.batch
    assert not check_batch(b, g) and not res.carried and not res.dropped
    assert b["t_row"].shape == (g.rows, 16) and b["t_col"].shape == (g.cols, 16) and b["t_row"].dtype == np.float16
    shipped = res.shipped
    by_uid = {r.uid: r for r in shipped}
    for i, uid in enumerate(b["meta"]["row_uids"]):
        r = by_uid[uid]
        pc = int(b["pos_cid"][i])
        assert bool(b["t_row_ok"][i]) == (r.teacher_q is not None)
        if r.teacher_q is not None:
            assert np.array_equal(b["t_row"][i], r.teacher_q)
            assert b["t_col_ok"][pc] and np.array_equal(b["t_col"][pc], r.teacher_p)
    assert not np.any(b["t_col_ok"] & b["c_is_explicit"])                  # explicit negatives carry no vector
    assert b["meta"]["counts"]["teacher_rows"] == 4
    plain = StepPacker(g).pack(step=0, dataset_id="synthetic", rows=_rows_with_teacher("t2t", g, 8, 16)).batch
    assert "t_row" not in plain                                              # teacher_dim 0: the old contract


def test_packer_label_columns_take_the_label_table():
    from openembed.packer import StepPacker, _State
    import test_train_step as T
    g = T.geometry("t2t")
    pk = StepPacker(g, teacher_dim=4)
    st = _State(g)
    st.cols = [[0, 11, False, -1, True], [1, 22, True, 0, False], [2, 33, False, -1, True]]
    labels = np.arange(12, dtype=np.float16).reshape(3, 4)
    out = pk._teacher_arrays(st, {11: 2, 33: 0}, labels)
    assert np.array_equal(out["t_col"][0], labels[2]) and np.array_equal(out["t_col"][2], labels[0])
    assert list(out["t_col_ok"][:3]) == [True, False, True]


# =========================================================================== teacher store
def _write_store(root, ds="mmeb/Toy", n=50, dim=8, registry="reg1", shards_fp="fp1", vocab=None, seed=0):
    rng = np.random.default_rng(seed)
    keys = rng.integers(-2 ** 62, 2 ** 62, size=n, dtype=np.int64)
    q, p = _unit(rng.normal(size=(n, dim))).astype(np.float16), _unit(rng.normal(size=(n, dim))).astype(np.float16)
    d = os.path.join(root, ds)
    os.makedirs(d, exist_ok=True)
    parts = []
    for i, sl in enumerate((slice(0, n // 2), slice(n // 2, n))):
        path = os.path.join(d, f"part-{i:05d}.npz")
        np.savez(path, record_key=keys[sl], q=q[sl], p=p[sl])
        parts.append(path)
    labels = None
    if vocab is not None:
        labels = os.path.join(d, "labels.npz")
        np.savez(labels, labels=np.eye(3, dim, dtype=np.float16), labels_full=np.eye(3, dim, dtype=np.float16),
                 vocab_sha256=np.asarray(vocab))
    comp = {"dataset_id": ds, "store_dim": dim, "registry_hash": registry, "shards_fingerprint": shards_fp,
            "encoded": n, "parts": parts, "labels": labels, "teacher_id": "t", "version": "v",
            "label_vocab": {"sha256": vocab, "n": 3} if vocab else None}
    with open(os.path.join(d, "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh)
    return keys, q, p


class _Row:
    def __init__(self, k):
        self.record_key, self.teacher_q, self.teacher_p = int(k), None, None


def test_teacher_store_attach_labels_coverage_and_refusals(tmp_path):
    from openembed.teacher_store import TeacherStore, TeacherStoreError
    root = str(tmp_path)
    keys, q, p = _write_store(root, vocab="v1")
    store = TeacherStore(root, ["mmeb/Toy"], dim=4, registry_hash="reg1", shards_fingerprints={"mmeb/Toy": "fp1"},
                         label_vocab_sha256={"mmeb/Toy": "v1"}, log=None)
    rows = [_Row(keys[3]), _Row(keys[40]), _Row(12345)]
    done = _Row(keys[7])
    done.teacher_q = np.zeros(4, np.float16)
    assert store.attach("mmeb/Toy", rows + [done]) == 2
    assert np.array_equal(rows[0].teacher_q, q[3, :4]) and np.array_equal(rows[1].teacher_p, p[40, :4])
    assert rows[2].teacher_q is None and not np.any(done.teacher_q)
    assert store.attach("other/Dataset", rows) == 0
    assert store.label_vectors("mmeb/Toy").shape == (3, 4)
    assert abs(store.coverage()["mmeb/Toy"] - 2 / 3) < 1e-12
    assert store.fingerprint()["datasets"]["mmeb/Toy"]["rows"] == 50
    for kw in ({"registry_hash": "reg2"}, {"shards_fingerprints": {"mmeb/Toy": "fp2"}},
               {"label_vocab_sha256": {"mmeb/Toy": "v2"}}):
        with pytest.raises(TeacherStoreError):
            TeacherStore(root, ["mmeb/Toy"], dim=4, log=None, **kw)
    msgs = []
    TeacherStore(root, ["mmeb/Toy"], dim=4, registry_hash="reg2", allow_mismatch=True, log=msgs.append)
    assert any("WARNING" in m for m in msgs)
    with pytest.raises(TeacherStoreError):
        TeacherStore(root, ["mmeb/Toy"], dim=16, log=None)              # wider than stored


def test_teacher_store_dataset_identity_wins_over_the_registry_hash(tmp_path):
    """A file with a dataset identity is judged by it alone: another whole-registry hash (e.g. OPENEMBED_BIN_TIERS) is
    fine when the identity matches, and a changed identity is refused even when the registry hash matches."""
    import dataclasses
    from openembed.registry import load_registry_module
    from openembed.teacher_store import TeacherStore, TeacherStoreError, dataset_identity
    root = str(tmp_path)
    _write_store(root, registry="reg_tiers_on")
    comp_path = os.path.join(root, "mmeb/Toy", "_COMPLETE.json")
    comp = json.load(open(comp_path))
    comp["dataset_identity"] = "abc123"
    json.dump(comp, open(comp_path, "w"))
    TeacherStore(root, ["mmeb/Toy"], dim=4, registry_hash="reg_tiers_off", dataset_identities={"mmeb/Toy": "abc123"},
                 log=None)
    with pytest.raises(TeacherStoreError):
        TeacherStore(root, ["mmeb/Toy"], dim=4, registry_hash="reg_tiers_on",
                     dataset_identities={"mmeb/Toy": "zzz999"}, log=None)
    m = load_registry_module(os.path.join(_REPO, "configs", "openembed", "stage1_registry.py"))
    spec = next(s for s in m.REGISTRY if s.name == "mmeb/MSCOCO_t2i")
    inst = dict(m.INSTRUCTIONS)
    base = dataset_identity(spec, inst)
    assert dataset_identity(dataclasses.replace(spec, geometry="x", target_share=9.0), inst) == base
    assert dataset_identity(dataclasses.replace(spec, sources=("gs://other/*.tfrecord",)), inst) != base


# =========================================================================== teacher_rows
def _rec(sig, **kw):
    r = R.RecordV2(dataset_id="mmeb/Toy", modality_sig=sig, **kw)
    return r


def test_teacher_rows_items_per_signature_and_dedup():
    from openembed.mining import teacher_rows as T
    img = b"\x89PNG-fake"
    q = T.query_item(_rec("it>t", query_image=img, query_text="what?", target_text="a"), "INST")
    assert q == {"instruction": "INST", "text": "what?", "image_bytes": img}
    assert T.query_item(_rec("t>i", query_image=img, query_text="cap", target_image=img), "I")["image_bytes"] is None
    assert T.target_item(_rec("t>i", query_text="cap", target_image=img, target_text="ignored")) == \
        {"instruction": None, "text": None, "image_bytes": img}
    assert T.target_item(_rec("t>it", query_text="c", target_image=img, target_text="head"))["text"] == "head"
    assert T.query_item(_rec("i>t", query_text="x", target_text="y"), "I") is None          # image side empty
    rows = [_rec("i>t", query_image=img, target_text="cat"), _rec("i>t", query_image=img, target_text="dog"),
            _rec("i>t", query_image=b"other", target_text="cat")]
    items, qu, pu = T.build_item_lists(rows, "INST")
    assert len(items) == 4 and qu[0] == qu[1] != qu[2] and pu[0] == pu[2] != pu[1]
    emb = {u: _unit(np.random.default_rng(u).normal(size=(1, 4096)))[0] for u in range(4) if u != pu[1]}
    rk, qa, pa, counts = T.assemble_part([10, 11, 12], qu, pu, emb, {int(pu[1]): "overflow"})
    assert list(rk) == [10, 12] and counts["encoded"] == 2 and counts["positive:overflow"] == 1
    m = T.mrl_prefix(qa)
    assert m.shape == (2, T.STORE_DIM) and np.allclose(np.linalg.norm(m, axis=1), 1.0)


def test_teacher_rows_released_work_and_read_only_listed_ordinals(tmp_path):
    """Middle policy: the released records of rewritten datasets are listed per scanned shard and read alone."""
    from openembed.mining import teacher_rows as T
    from openembed.registry import load_registry_module
    from openembed.tools import tfrecord_peek as tp
    mod = load_registry_module(os.path.join(_REPO, "configs", "openembed", "stage1_registry.py"))
    specs, inst = {s.name: s for s in mod.REGISTRY}, dict(mod.INSTRUCTIONS)
    plan = {"datasets": {
        "mmeb/ScienceQA": {"part-00000.tfrecord": {"uri": "gs://b/sqa/part-00000.tfrecord"},
                           "part-00001.tfrecord": {"uri": "gs://b/sqa/part-00001.tfrecord"}},
        "mmeb/EDIS": {"part-00000.tfrecord": {"uri": "gs://b/edis/part-00000.tfrecord"}}}}
    vd = tmp_path / "verdicts"
    vd.mkdir()
    rows = {"mmeb__ScienceQA": [("part-00000.tfrecord", 3, False), ("part-00000.tfrecord", 5, True),
                                ("part-00001.tfrecord", 7, False), ("part-00000.tfrecord", 1, False)],
            "mmeb__EDIS": [("part-00000.tfrecord", 1, False)]}
    for slug, vs in rows.items():
        (vd / f"{slug}.verdicts.jsonl").write_text("".join(
            json.dumps({"blocklist": b, "ordinal": o, "exact": e}) + "\n" for b, o, e in vs))
    work = T.released_work(plan, str(vd), specs, inst, rewritten=lambda d: d == "mmeb/ScienceQA")
    assert [d["dataset_id"] for d in work] == ["mmeb/ScienceQA"]        # in-place EDIS: the first pass has them
    d = work[0]
    assert d["rows"] == 3 and d["instruction"] == inst[specs["mmeb/ScienceQA"].instruction_key]
    assert [(s["uri"], s["ordinals"]) for s in d["shards"]] == [("gs://b/sqa/part-00000.tfrecord", [1, 3]),
                                                                ("gs://b/sqa/part-00001.tfrecord", [7])]
    (vd / "mmeb__ScienceQA.verdicts.jsonl").write_text(json.dumps({"ordinal": 1, "exact": False}) + "\n")
    with pytest.raises(SystemExit, match="without blocklist names"):
        T.released_work(plan, str(vd), specs, inst, rewritten=lambda d: True, datasets=["mmeb/ScienceQA"])
    # read_rows adapts only the listed records and refuses a list it cannot find
    path = str(tmp_path / "part-00000.tfrecord")
    recs = [R.RecordV2(dataset_id="text/nq", wemm_type="retrieval", task_subtype="t2t", modality_sig="t>t",
                       query_text=f"question {i}", target_text=f"answer {i}", license="cc", provenance=f"p{i}")
            for i in range(6)]
    with R.TFRecordShardWriter(path) as w:
        for rec in recs:
            R.assign_keys(rec)
            w.write(rec)
    spec = __import__("dataclasses").replace(specs["text/nq"], adapter="v2native", layout=None, legacy_prefix="",
                                             suffix_strip_regex="", label_map=None, group_key_field=None)
    got, stats = T.read_rows(spec, path, {}, inst, ordinals={1, 4})
    assert [r.query_text for r in got] == ["question 1", "question 4"] and stats["raw_records"] == 2
    assert [int(r.record_key) for r in got] == [int(recs[1].record_key), int(recs[4].record_key)]
    with pytest.raises(RuntimeError, match="listed records read"):
        T.read_rows(spec, path, {}, inst, ordinals={1, 9})
    del tp


def test_teacher_rows_merge_appends_released_parts_and_refuses_silent_changes(tmp_path, monkeypatch):
    from openembed import streams as S
    from openembed import teacher_store as TS
    from openembed.mining import teacher_rows as T
    base, rel, out = (str(tmp_path / x) for x in ("base", "released", "merged"))
    comp = {"mmeb/ScienceQA": {"dataset_id": "mmeb/ScienceQA", "parts": [f"{base}/mmeb/ScienceQA/part-00000.npz"],
                               "rows": 10, "encoded": 10, "coverage": 1.0, "shards_fingerprint": "fp_old",
                               "dataset_identity": "id_old", "labels": None},
            "mmeb/EDIS": {"dataset_id": "mmeb/EDIS", "parts": [f"{base}/mmeb/EDIS/part-00000.npz"], "rows": 5,
                          "encoded": 5, "coverage": 1.0, "shards_fingerprint": "fp_edis",
                          "dataset_identity": "id_edis", "labels": None}}
    for ds, c in comp.items():
        T.G.put_json(f"{base}/{ds}/_COMPLETE.json", c)
    T.G.put_json(f"{base}/MANIFEST.json", {"version": "v", "teacher_id": "t",
                                           "complete": [{"dataset_id": d} for d in comp]})
    T.G.put_json(f"{rel}/work.json", {"datasets": [{"dataset_id": "mmeb/ScienceQA", "shards": [{"index": 0}]}]})
    T.G.put_json(T.marker_uri(rel, "mmeb/ScienceQA", 0), {"rows": 3, "counts": {"encoded": 3}})
    new_fp = {"mmeb/ScienceQA": "fp_new", "mmeb/EDIS": "fp_edis"}
    new_id = {"mmeb/ScienceQA": "id_new", "mmeb/EDIS": "id_edis"}
    monkeypatch.setattr(S, "LocalGcloudLister", lambda: None)
    monkeypatch.setattr(S, "resolve_dataset_shards", lambda spec, lister: spec.name)
    monkeypatch.setattr(S, "shards_fingerprint", lambda name: new_fp[name])
    monkeypatch.setattr(TS, "dataset_identity", lambda spec, inst: new_id[spec.name])
    assert T.main(["merge", "--base-root", base, "--released-root", rel, "--out-root", out]) == 0
    sqa = T.G.read_json(f"{out}/mmeb/ScienceQA/_COMPLETE.json")
    assert sqa["parts"] == comp["mmeb/ScienceQA"]["parts"] + [T.part_uri(rel, "mmeb/ScienceQA", 0)]
    assert (sqa["rows"], sqa["encoded"], sqa["shards_fingerprint"], sqa["dataset_identity"]) == (13, 13, "fp_new", "id_new")
    edis = T.G.read_json(f"{out}/mmeb/EDIS/_COMPLETE.json")
    assert edis["parts"] == comp["mmeb/EDIS"]["parts"] and edis["encoded"] == 5
    assert T.G.read_json(f"{out}/MANIFEST.json")["problems"] == []
    new_fp["mmeb/EDIS"] = "fp_changed"                    # a changed shard list without released parts is refused
    assert T.main(["merge", "--base-root", base, "--released-root", rel, "--out-root", out + "2"]) == 1
    assert "mmeb/EDIS" in T.G.read_json(f"{out}2/MANIFEST.json")["problems"][0]
    new_fp["mmeb/EDIS"] = "fp_edis"
    # a dataset finalized in another pass (VisualNews) is added when it matches the registry
    extra = str(tmp_path / "extra")
    new_fp["ext/visualnews_t2i"], new_id["ext/visualnews_t2i"] = "fp_vn", "id_vn"
    T.G.put_json(f"{extra}/ext/visualnews_t2i/_COMPLETE.json",
                 {"dataset_id": "ext/visualnews_t2i", "parts": [f"{extra}/ext/visualnews_t2i/part-00000.npz"],
                  "rows": 7, "encoded": 7, "coverage": 1.0, "shards_fingerprint": "fp_vn",
                  "dataset_identity": "id_vn", "labels": None})
    T.G.put_json(f"{extra}/MANIFEST.json", {"complete": [{"dataset_id": "ext/visualnews_t2i"}]})
    assert T.main(["merge", "--base-root", base, "--released-root", rel, "--extra-root", extra,
                   "--out-root", out + "3"]) == 0
    m3 = T.G.read_json(f"{out}3/MANIFEST.json")
    assert [c["dataset_id"] for c in m3["complete"]][-1] == "ext/visualnews_t2i" and m3["problems"] == []
    assert T.G.read_json(f"{out}3/ext/visualnews_t2i/_COMPLETE.json")["extra_root"] == extra
    new_id["ext/visualnews_t2i"] = "id_other"            # the registry entry changed since that pass: refused
    assert T.main(["merge", "--base-root", base, "--released-root", rel, "--extra-root", extra,
                   "--out-root", out + "4"]) == 1


# =========================================================================== train step
def _kd_ctx(dtype, kd_cfg):
    import test_train_step as T
    from openembed import train_step as TS
    ctx = T.make_ctx(lora_rank=4, dtype=dtype)
    ctx["factory"] = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=ctx["mc"], loss_cfg=T.LOSS, ocfg=ctx["ocfg"], tx=ctx["tx"],
                                    mesh=ctx["mesh"], compute_dtype=dtype, kd_cfg=kd_cfg)
    return ctx


def _kd_arrays(ctx, kind, dim=16, every=1):
    import test_train_step as T
    from openembed import model_tpu as MT
    from openembed.packer import StepPacker
    g = T.geometry(kind)
    rows = _rows_with_teacher(kind, g, 8, dim, every=every)
    res = StepPacker(g, teacher_dim=dim).pack(step=0, dataset_id="synthetic", rows=rows)
    arrays, _ = MT.prepare_host_batch(res.batch, g, vision_config=ctx["qcfg"].vision_config)
    return g, arrays


@pytest.mark.parametrize("kind,dkd", [("t2t", False), ("it2t", False), ("t2t", True)])
def test_train_step_kd_gradcache_matches_single_pass(kind, dkd):
    import test_train_step as T
    from openembed import train_step as TS
    kd = KDConfig(weight=0.5, tau_teacher=0.05, mode="sym", dkd=dkd, dkd_beta=2.0)
    ctx = _kd_ctx(jnp.float32, kd)
    g, arrays = _kd_arrays(ctx, kind, every=2)
    assert {"t_row", "t_row_ok", "t_col", "t_col_ok"} <= set(arrays)
    state = T._perturbed_state(ctx)
    ref_m, ok, ntok, ref_g = T._grads_for(ctx, arrays, 1, state)
    assert ref_m["kd_rows"] > 0 and np.isfinite(ref_m["kd"]) and ref_m["kd"] > 0
    assert abs(ref_m["loss"] - (ref_m["loss_infonce"] + 0.5 * ref_m["kd"])) <= 1e-5 * abs(ref_m["loss"])
    flat_ref = np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(ref_g["lora"])]).astype(np.float64)
    for n_micro in (2, 3):
        arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
        m, ok2, ntok2, grads = T._grads_for(ctx, arr, n_micro, state)
        assert abs(m["loss"] - ref_m["loss"]) <= 1e-5 * max(1.0, abs(ref_m["loss"]))
        assert abs(m["kd"] - ref_m["kd"]) <= 1e-5 * max(1.0, abs(ref_m["kd"]))
        flat = np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(grads["lora"])]).astype(np.float64)
        cos = flat @ flat_ref / (np.linalg.norm(flat) * np.linalg.norm(flat_ref))
        assert cos >= 0.9999999, (n_micro, cos)


def test_train_step_kd_off_paths_and_effect():
    import test_train_step as T
    from openembed import model_tpu as MT
    ctx_kd = _kd_ctx(jnp.float32, KDConfig(weight=0.5, tau_teacher=0.05))
    ctx_plain = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    state = T._perturbed_state(ctx_plain)
    g = T.geometry("t2t")
    plain = MT.prepare_host_batch(T.host_batch("t2t", g), g, vision_config=ctx_plain["qcfg"].vision_config)[0]
    m0, _, _, g0 = T._grads_for(ctx_plain, plain, 1, state)
    m1, _, _, g1 = T._grads_for(ctx_kd, plain, 1, state)          # kd_cfg set, batch without teacher arrays
    assert m0["loss"] == m1["loss"] and "kd" not in m1
    for a, b in zip(jax.tree_util.tree_leaves(g0), jax.tree_util.tree_leaves(g1)):
        assert np.array_equal(a, b)
    _, arrays = _kd_arrays(ctx_kd, "t2t")
    m_kd, _, _, g_kd = T._grads_for(ctx_kd, arrays, 1, state)
    ctx_w0 = _kd_ctx(jnp.float32, KDConfig(weight=0.0, tau_teacher=0.05))
    m_w0, _, _, g_w0 = T._grads_for(ctx_w0, arrays, 1, state)
    no_t = {k: v for k, v in arrays.items() if not k.startswith("t_")}
    m_nt, _, _, g_nt = T._grads_for(ctx_plain, no_t, 1, state)
    assert abs(m_w0["loss"] - m_nt["loss"]) <= 1e-6 * abs(m_nt["loss"])          # weight 0 == InfoNCE alone
    diff = max(float(np.abs(a - b).max()) for a, b in zip(jax.tree_util.tree_leaves(g_kd["lora"]),
                                                            jax.tree_util.tree_leaves(g_w0["lora"])))
    assert diff > 1e-6                                                             # the KD term moves the gradient
    for k in ("kd", "kd_rows", "kd_agree", "kd_t_pos", "kd_s_pos", "kd_t_max", "kd_cols", "loss_infonce"):
        assert k in m_kd


# =========================================================================== feature distillation (2026-10-05)
def _fd_ref(zq, zc, w, tq, tc, row_ok, t_row_ok, t_col_ok, c_valid):
    rb, cb = row_ok & t_row_ok, c_valid & t_col_ok
    un = lambda x: x / np.sqrt(np.maximum(np.sum(x * x, axis=1, keepdims=True), 1e-12))
    eq = np.sum((un(zq) @ w - un(tq)) ** 2, axis=1)
    ec = np.sum((un(zc) @ w - un(tc)) ** 2, axis=1)
    lq = eq[rb].mean() if rb.any() else 0.0
    lc = ec[cb].mean() if cb.any() else 0.0
    return 0.5 * (lq + lc), int(rb.sum()), int(cb.sum())


def test_feat_distill_loss_matches_numpy_and_gradients():
    from openembed.losses import feat_distill_loss
    with jax.experimental.enable_x64():
        zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy()
        rng = np.random.default_rng(5)
        zq, zc = zq * 3.0, zc * 0.5                              # the loss normalises the embeddings itself
        w = rng.normal(size=(zq.shape[1], tq.shape[1])) * 0.3
        row_ok = np.asarray(masks.row_ok)
        kw = dict(row_ok=row_ok, t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid)
        loss, met = feat_distill_loss(zq, zc, w, tq, tc, **kw)
        ref, nq, nc = _fd_ref(zq, zc, w, tq, tc, row_ok, t_row_ok, t_col_ok, c_valid)
        assert abs(float(loss) - ref) <= 1e-12 * max(1.0, abs(ref))
        assert int(met["fd_rows"]) == nq == 4 and int(met["fd_cols"]) == nc == 6      # row 3 / cols 4, 6, 8 are out
        f = lambda a, b, c, s=1.0: feat_distill_loss(a, b, c, tq, tc, grad_scale=s, **kw)[0]
        gq, gc, gw = jax.grad(f, argnums=(0, 1, 2))(jnp.asarray(zq), jnp.asarray(zc), jnp.asarray(w))
        assert float(jnp.abs(gq[3]).sum()) == 0.0 and float(jnp.abs(gq[5]).sum()) == 0.0   # no teacher / dead row
        assert float(jnp.abs(gc[4]).sum()) == 0.0 and float(jnp.abs(gc[8]).sum()) == 0.0   # no teacher / dead column
        for (arr, g, i, j, which) in ((zq, gq, 1, 2, 0), (zc, gc, 5, 3, 1), (w, gw, 4, 2, 2)):
            e = np.zeros_like(arr)
            e[i, j] = 1e-6
            args = [zq, zc, w]
            args[which] = arr + e
            hi_ = float(f(*args))
            args[which] = arr - e
            fd = (hi_ - float(f(*args))) / 2e-6
            assert abs(fd - float(g[i, j])) <= 1e-6 * max(1.0, abs(fd)), (which, fd, float(g[i, j]))
        # grad_scale: the value and the embeddings' gradient are unchanged, the head's gradient is scaled
        l2, _ = feat_distill_loss(zq, zc, w, tq, tc, grad_scale=0.01, **kw)
        gq2, gc2, gw2 = jax.grad(lambda a, b, c: f(a, b, c, 0.01), argnums=(0, 1, 2))(
            jnp.asarray(zq), jnp.asarray(zc), jnp.asarray(w))
        assert float(l2) == float(loss)
        assert np.allclose(gq2, gq, rtol=1e-12, atol=0) and np.allclose(gc2, gc, rtol=1e-12, atol=0)
        assert np.allclose(gw2, 0.01 * np.asarray(gw), rtol=1e-10, atol=1e-18)


def test_feat_distill_zero_head_gates_the_backbone_and_no_teacher_is_zero():
    from openembed.losses import feat_distill_loss
    zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy()
    w0 = np.zeros((zq.shape[1], tq.shape[1]), np.float32)
    kw = dict(row_ok=np.asarray(masks.row_ok), t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid)
    loss, met = feat_distill_loss(zq, zc, w0, tq, tc, **kw)
    assert abs(float(loss) - 1.0) < 1e-6                         # unit teachers: 0.5 * (1 + 1) at W = 0
    gq, gc, gw = jax.grad(lambda a, b, c: feat_distill_loss(a, b, c, tq, tc, **kw)[0], argnums=(0, 1, 2))(
        jnp.asarray(zq, jnp.float32), jnp.asarray(zc, jnp.float32), jnp.asarray(w0))
    assert bool(jnp.all(gq == 0)) and bool(jnp.all(gc == 0))     # the backbone gets nothing until the head moves
    assert float(jnp.abs(gw).sum()) > 0
    none_r, none_c = np.zeros(zq.shape[0], bool), np.zeros(zc.shape[0], bool)
    l0, m0 = feat_distill_loss(zq, zc, w0 + 0.1, tq, tc, row_ok=np.asarray(masks.row_ok), t_row_ok=none_r,
                               t_col_ok=none_c, c_valid=c_valid)
    assert float(l0) == 0.0 and int(m0["fd_rows"]) == 0 and int(m0["fd_cols"]) == 0
    with pytest.raises(ValueError):
        feat_distill_loss(zq, zc, w0[:, :3], tq, tc, **kw)       # head width != teacher width
    with pytest.raises(ValueError):
        KDConfig(feat_weight=-1.0)
    with pytest.raises(ValueError):
        KDConfig(feat_grad_scale=0.0)


def test_feat_distill_gate_scales_only_the_embeddings_gradient():
    from openembed.losses import feat_distill_loss
    with jax.experimental.enable_x64():
        zq, zc, tq, tc, masks, t_row_ok, t_col_ok, c_valid = _toy()
        rng = np.random.default_rng(9)
        # a head that already points towards the teacher for the queries (a least-squares fit) and not for the columns
        rb = np.asarray(masks.row_ok) & t_row_ok
        w = np.linalg.lstsq(zq[rb], tq[rb], rcond=None)[0] + 0.05 * rng.normal(size=(zq.shape[1], tq.shape[1]))
        kw = dict(row_ok=np.asarray(masks.row_ok), t_row_ok=t_row_ok, t_col_ok=t_col_ok, c_valid=c_valid)
        f = lambda a, b, c, g: feat_distill_loss(a, b, c, tq, tc, gate=g, **kw)
        (l0, m0), (l1, m1) = f(zq, zc, w, False), f(zq, zc, w, True)
        assert float(l0) == float(l1) and float(m0["fd_gate_q"]) == 1.0
        gq, gc = float(m1["fd_gate_q"]), float(m1["fd_gate_c"])
        assert abs(gq - np.clip(float(m1["fd_cos_q"]), 0, 1) ** 2) < 1e-12 and 0.2 < gq <= 1.0
        assert abs(gc - np.clip(float(m1["fd_cos_c"]), 0, 1) ** 2) < 1e-12 and gc < gq
        d0 = jax.grad(lambda a, b, c: f(a, b, c, False)[0], argnums=(0, 1, 2))(*map(jnp.asarray, (zq, zc, w)))
        d1 = jax.grad(lambda a, b, c: f(a, b, c, True)[0], argnums=(0, 1, 2))(*map(jnp.asarray, (zq, zc, w)))
        assert np.allclose(d1[0], gq * np.asarray(d0[0]), rtol=1e-10, atol=1e-16)
        assert np.allclose(d1[1], gc * np.asarray(d0[1]), rtol=1e-10, atol=1e-16)
        assert np.allclose(d1[2], d0[2], rtol=1e-12, atol=0)             # the head's gradient is not gated


def _fd_ctx(dtype, kd_cfg, dim=16, head_scale=0.2):
    """A context whose optimizer and state carry the head (non-zero, so that the embeddings feel the term)."""
    import test_train_step as T
    from openembed import state as ST
    from openembed import train_step as TS
    ctx = T.make_ctx(lora_rank=4, dtype=dtype)
    H = ctx["qcfg"].text_config.hidden_size
    head = {"w": (np.random.default_rng(11).normal(size=(H, dim)) * head_scale).astype(np.float32)}
    tx = ST.make_optimizer(ctx["ocfg"], kd_head=True)
    lora = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable["lora"])
    ctx["tx"] = tx
    ctx["state"] = ST.init_train_state(lora, ctx["ocfg"], tx, kd_head=head, head_lr_mult=2.0)
    ctx["factory"] = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=ctx["mc"], loss_cfg=T.LOSS, ocfg=ctx["ocfg"], tx=tx,
                                    mesh=ctx["mesh"], compute_dtype=dtype, kd_cfg=kd_cfg)
    return ctx


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_train_step_feature_distillation_gradcache_matches_single_pass(kind):
    import test_train_step as T
    from openembed import train_step as TS
    kd = KDConfig(weight=0.5, tau_teacher=0.05, mode="sym", feat_weight=3.0, feat_grad_scale=0.01, feat_gate=False)
    ctx = _fd_ctx(jnp.float32, kd)
    g, arrays = _kd_arrays(ctx, kind, every=2)
    state = T._perturbed_state(ctx)
    assert "kd_head" in state.trainable and "head_lr_mult" in state.hparams
    ref_m, ok, ntok, ref_g = T._grads_for(ctx, arrays, 1, state)
    assert ref_m["fd_rows"] > 0 and ref_m["fd_cols"] > 0 and np.isfinite(ref_m["fd"]) and ref_m["fd"] > 0
    want = ref_m["loss_infonce"] + 0.5 * ref_m["kd"] + 3.0 * ref_m["fd"]
    assert abs(ref_m["loss"] - want) <= 1e-5 * abs(want)
    assert float(np.abs(ref_g["kd_head"]["w"]).sum()) > 0
    flat = lambda t: np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(t)]).astype(np.float64)
    for n_micro in (2, 3):
        arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
        m, ok2, ntok2, grads = T._grads_for(ctx, arr, n_micro, state)
        assert abs(m["loss"] - ref_m["loss"]) <= 1e-5 * max(1.0, abs(ref_m["loss"]))
        assert abs(m["fd"] - ref_m["fd"]) <= 1e-5 * max(1.0, abs(ref_m["fd"]))
        for key in ("lora", "kd_head"):
            a, b = flat(grads[key]), flat(ref_g[key])
            cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
            assert cos >= 0.9999999, (n_micro, key, cos)
        assert abs(float(grads["log_logit_scale"]) - float(ref_g["log_logit_scale"])) <= 1e-5 * max(
            1e-3, abs(float(ref_g["log_logit_scale"])))


def test_train_step_feature_distillation_effect_and_off_paths():
    import test_train_step as T
    from openembed import model_tpu as MT
    kd_on = KDConfig(weight=0.5, tau_teacher=0.05, feat_weight=3.0, feat_gate=False)
    ctx = _fd_ctx(jnp.float32, kd_on)
    state = T._perturbed_state(ctx)
    _, arrays = _kd_arrays(ctx, "t2t")
    m_on, _, _, g_on = T._grads_for(ctx, arrays, 1, state)
    # the same state under a config without the term: the loss is InfoNCE + KD, the head gets a zero gradient
    ctx_off = dict(ctx)
    from openembed import train_step as TS
    ctx_off["factory"] = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=ctx["mc"], loss_cfg=T.LOSS, ocfg=ctx["ocfg"],
                                        tx=ctx["tx"], mesh=ctx["mesh"], compute_dtype=jnp.float32,
                                        kd_cfg=KDConfig(weight=0.5, tau_teacher=0.05))
    m_off, _, _, g_off = T._grads_for(ctx_off, arrays, 1, state)
    assert "fd" not in m_off and abs(m_off["loss"] - (m_off["loss_infonce"] + 0.5 * m_off["kd"])) <= 1e-5
    assert float(np.abs(g_off["kd_head"]["w"]).sum()) == 0.0
    diff = max(float(np.abs(a - b).max()) for a, b in zip(jax.tree_util.tree_leaves(g_on["lora"]),
                                                            jax.tree_util.tree_leaves(g_off["lora"])))
    assert diff > 1e-6                                           # the term moves the adapters' gradient
    # a batch without teacher arrays: the plain loss, a zero gradient for the head (single pass and GradCache)
    g = T.geometry("t2t")
    plain = MT.prepare_host_batch(T.host_batch("t2t", g), g, vision_config=ctx["qcfg"].vision_config)[0]
    for n_micro in (1, 2):
        arr = TS.pad_bins_for_micro(plain, n_micro, pad_id=248044)
        m_p, _, _, g_p = T._grads_for(ctx, arr, n_micro, state)
        assert "fd" not in m_p and "kd" not in m_p
        assert float(np.abs(g_p["kd_head"]["w"]).sum()) == 0.0
    # with a zero head the adapters' gradient is that of InfoNCE + KD exactly (the term gates itself)
    st0 = T.ST.OpenEmbedTrainState(step=state.step, trainable=dict(state.trainable, kd_head={"w": np.zeros_like(
        np.asarray(state.trainable["kd_head"]["w"]))}), opt_state=state.opt_state, hparams=state.hparams)
    _, _, _, g_zero = T._grads_for(ctx, arrays, 1, st0)
    _, _, _, g_ref = T._grads_for(ctx_off, arrays, 1, st0)
    for a, b in zip(jax.tree_util.tree_leaves(g_zero["lora"]), jax.tree_util.tree_leaves(g_ref["lora"])):
        assert np.allclose(a, b, rtol=1e-5, atol=1e-8)
    assert float(np.abs(g_zero["kd_head"]["w"]).sum()) > 0


def test_optimizer_with_head_updates_it_and_leaves_the_old_layout_alone():
    import test_train_step as T
    from openembed import state as ST
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    lora = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable["lora"])
    ocfg = ST.OptimConfig(peak_lr=1e-2, warmup_frac=0.0, total_steps=10, weight_decay=0.0)
    tx0, tx1 = ST.make_optimizer(ocfg), ST.make_optimizer(ocfg, kd_head=True)
    s0 = ST.init_train_state(lora, ocfg, tx0)
    assert "kd_head" not in s0.trainable and "head_lr_mult" not in s0.hparams
    # make_optimizer() without the head: the state layout this code base always wrote (checkpoints restore by index)
    n_old = len(jax.tree_util.tree_leaves(ctx["tx"].init(ctx["state"].trainable)))
    assert len(jax.tree_util.tree_leaves(s0.opt_state)) == n_old
    head = {"w": np.zeros((6, 3), np.float32)}
    s1 = ST.init_train_state(lora, ocfg, tx1, kd_head=head, head_lr_mult=4.0)
    assert len(jax.tree_util.tree_leaves(s1.opt_state)) > n_old
    grads = jax.tree_util.tree_map(jnp.zeros_like, s1.trainable)
    grads["kd_head"] = {"w": jnp.full((6, 3), 1e-3, jnp.float32)}
    mid, _ = ST.apply_update(s1, grads, tx1, ocfg)               # step 0 of the schedule: learning rate 0
    assert float(np.abs(np.asarray(mid.trainable["kd_head"]["w"])).sum()) == 0.0
    new, info = ST.apply_update(mid, grads, tx1, ocfg)           # step 1: the peak
    w = np.asarray(new.trainable["kd_head"]["w"])
    assert np.allclose(w, -4.0 * 1e-2, rtol=1e-4)                # Adam with a constant gradient: -lr * mult * sign(g)
    assert abs(float(info["kd_head_norm"]) - np.linalg.norm(w)) < 1e-6
    for a, b in zip(jax.tree_util.tree_leaves(new.trainable["lora"]), jax.tree_util.tree_leaves(s1.trainable["lora"])):
        assert np.array_equal(a, b)                               # zero gradients, no weight decay: untouched


def test_checkpoint_roundtrip_with_head_and_init_from_a_source_without(tmp_path):
    import test_train_step as T
    from openembed import state as ST
    from openembed.checkpointing import CheckpointIO, read_init_weights
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    lora = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable["lora"])
    ocfg = ctx["ocfg"]
    tx0, tx1 = ST.make_optimizer(ocfg), ST.make_optimizer(ocfg, kd_head=True)
    head = {"w": np.arange(12, dtype=np.float32).reshape(4, 3)}
    s1 = ST.init_train_state(lora, ocfg, tx1, kd_head=head, head_lr_mult=1.0)
    io1 = CheckpointIO(str(tmp_path / "with_head"))
    io1.save(s1, pairs_seen=5, loader_state=None, fingerprint={"loss": {"kd_head": {"in": 4, "out": 3}}})
    tmpl = ST.init_train_state(lora, ocfg, tx1, kd_head={"w": np.zeros((4, 3), np.float32)})
    back, meta, _ = io1.restore(tmpl)
    assert np.array_equal(np.asarray(back.trainable["kd_head"]["w"]), head["w"]) and "head_lr_mult" in back.hparams
    io1.close()
    # a source written WITHOUT a head is read with a template without it (what trainer does for --init_from)
    s0 = ST.init_train_state(lora, ocfg, tx0)
    io0 = CheckpointIO(str(tmp_path / "no_head"))
    io0.save(s0, pairs_seen=1, loader_state=None, fingerprint={"loss": {}})
    io0.close()
    tr, meta0, step, fresh_vision = read_init_weights(str(tmp_path / "no_head"), ST.init_train_state(lora, ocfg, tx0))
    assert "kd_head" not in tr and not fresh_vision and step == 0
    with pytest.raises(Exception):                                # the head's template does not fit that source
        read_init_weights(str(tmp_path / "no_head"), tmpl)


def test_full_train_steps_with_feature_distillation_fit_the_head_from_zero():
    """The jitted step (gradients + optimizer) from a ZERO head: the head leaves zero, the term falls, the projected
    embeddings turn towards the teacher's, and the adapters keep training; then a step on a batch without teacher
    arrays (another program) leaves the head where it was."""
    import test_train_step as T
    from openembed import model_tpu as MT
    from openembed import state as ST
    from openembed import train_step as TS
    kd = KDConfig(weight=0.5, tau_teacher=0.05, feat_weight=5.0, feat_grad_scale=0.01)
    ctx = _fd_ctx(jnp.float32, kd, head_scale=0.0)
    ocfg = ST.OptimConfig(peak_lr=2e-2, warmup_frac=0.0, total_steps=200, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg, kd_head=True)
    lora = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable["lora"])
    H = ctx["qcfg"].text_config.hidden_size
    state = ST.init_train_state(lora, ocfg, tx, kd_head={"w": np.zeros((H, 16), np.float32)}, head_lr_mult=1.0)
    fac = TS.StepFactory(qcfg=ctx["qcfg"], mcfg=ctx["mc"], loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=ctx["mesh"],
                         compute_dtype=jnp.float32, kd_cfg=kd)
    _, arrays = _kd_arrays(ctx, "t2t")
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    fn = fac.train_step(TS.host_batch_signature(arrays), arrays.keys())
    st = TS.replicate_tree(state, ctx["mesh"])
    hist = []
    for _ in range(40):
        st, m = fn(st, frozen, dev)
        hist.append(TS.metrics_to_host(m))
    assert abs(hist[0]["fd"] - 1.0) < 1e-5 and hist[0]["kd_head_norm"] == 0.0     # step 0: zero head, learning rate 0
    assert hist[-1]["fd"] < 0.6 * hist[0]["fd"] and hist[-1]["fd_cos_q"] > 0.5 and hist[-1]["fd_cos_c"] > 0.5
    assert hist[-1]["kd_head_norm"] > 0.1 and all(h["grads_finite"] for h in hist)
    assert hist[-1]["grad_norm_kd_head"] > 0 and hist[-1]["lora_update_norm"] > 0
    g = T.geometry("t2t")
    plain = MT.prepare_host_batch(T.host_batch("t2t", g), g, vision_config=ctx["qcfg"].vision_config)[0]
    fn2 = fac.train_step(TS.host_batch_signature(plain), plain.keys())
    w_before = np.asarray(st.trainable["kd_head"]["w"]).copy()
    st2, m2 = fn2(st, frozen, TS.put_host_batch(plain, ctx["mesh"]))
    m2 = TS.metrics_to_host(m2)
    assert "fd" not in m2 and m2["grad_norm_kd_head"] == 0.0
    # Adam's momentum keeps moving the head for a step without its gradient (as it does for every parameter); the move
    # is the momentum term alone, far smaller than a step with the term
    step_wo = float(np.abs(np.asarray(st2.trainable["kd_head"]["w"]) - w_before).max())
    assert step_wo <= 2e-2 * 1.0 + 1e-6


def test_widened_source_without_a_head_starts_a_run_with_feature_distillation(tmp_path):
    """The start of a run with ``--init_from``, ``--init_from_expand_lora`` and ``--kd_feat_weight`` together (what
    trainer does): a rank-4 checkpoint written WITHOUT a head is read with its own structure and widened to rank 8,
    this run's zero head goes on top, and the state keeps this run's optimizer (with the head's leaves). Step 0 is the
    source model: its contrastive + distillation loss, plus feat_weight x 1 for a head that predicts nothing yet; then
    the head and the widened adapters train."""
    import test_train_step as T
    from openembed import lora as LO
    from openembed import state as ST
    from openembed import train_step as TS
    from openembed.checkpointing import CheckpointIO, read_init_weights_expanded
    kd_plain = KDConfig(weight=0.5, tau_teacher=0.05)
    kd = KDConfig(weight=0.5, tau_teacher=0.05, feat_weight=5.0, feat_grad_scale=0.01)
    src_ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry("it2t")
    s1, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=0))
    s2, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=1), state=s1)
    s2 = jax.tree_util.tree_map(np.asarray, s2)
    src = str(tmp_path / "rank4")
    io = CheckpointIO(src, max_to_keep=3)
    io.save(s2, pairs_seen=16, loader_state=None, fingerprint={"lora": {"rank": 4, "alpha": 4.0}, "loss": {}},
            extra={"run_id": "rank4"})
    io.close()

    own_ctx = T.make_ctx(lora_rank=8, dtype=jnp.float32)
    ocfg = ST.OptimConfig(peak_lr=2e-2, warmup_frac=0.0, total_steps=200, weight_decay=0.0)
    H = own_ctx["qcfg"].text_config.hidden_size
    tx = ST.make_optimizer(ocfg, kd_head=True)
    lora = jax.tree_util.tree_map(np.asarray, own_ctx["state"].trainable["lora"])
    head0 = {"w": np.zeros((H, 16), np.float32)}
    state_host = ST.init_train_state(lora, ocfg, tx, kd_head=head0, head_lr_mult=1.0)
    # the source is read with a template of ITS structure: rank 4, the optimizer without the head's leaves
    src_template = ST.init_train_state(jax.tree_util.tree_map(np.asarray, src_ctx["state"].trainable["lora"]), ocfg,
                                       ST.make_optimizer(ocfg))
    with pytest.raises(Exception):                 # this run's own structure does not fit the source
        read_init_weights_expanded(src, ST.init_train_state(
            jax.tree_util.tree_map(np.asarray, src_ctx["state"].trainable["lora"]), ocfg, tx, kd_head=head0), lora)
    trainable, meta, step, fresh_vision = read_init_weights_expanded(src, src_template, lora)
    assert not fresh_vision
    trainable = dict(trainable)
    assert step == 2 and "kd_head" not in trainable
    trainable["kd_head"] = {"w": np.zeros_like(head0["w"])}
    state_host = state_host.replace(trainable=trainable)
    assert jax.tree_util.tree_structure(jax.tree_util.tree_map(np.asarray, state_host.trainable)) == \
        jax.tree_util.tree_structure(jax.tree_util.tree_map(np.asarray, ST.init_train_state(
            lora, ocfg, tx, kd_head=head0).trainable))

    _, arrays = _kd_arrays(own_ctx, "it2t")
    mesh = own_ctx["mesh"]
    dev = TS.put_host_batch(arrays, mesh)
    frozen = TS.replicate_tree(own_ctx["frozen_host"], mesh)
    # the source model's loss on this batch (its own rank, no head)
    fac_src = TS.StepFactory(qcfg=src_ctx["qcfg"], mcfg=src_ctx["mc"], loss_cfg=T.LOSS, ocfg=ocfg,
                             tx=ST.make_optimizer(ocfg), mesh=mesh, compute_dtype=jnp.float32, kd_cfg=kd_plain)
    src_state = ST.init_train_state(jax.tree_util.tree_map(np.asarray, s2.trainable["lora"]), ocfg,
                                    ST.make_optimizer(ocfg)).replace(trainable=s2.trainable)
    _, m_src = fac_src.train_step(TS.host_batch_signature(arrays), arrays.keys())(
        TS.replicate_tree(src_state, mesh), frozen, dev)
    m_src = TS.metrics_to_host(m_src)
    fac = TS.StepFactory(qcfg=own_ctx["qcfg"], mcfg=own_ctx["mc"], loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=mesh,
                         compute_dtype=jnp.float32, kd_cfg=kd)
    fn = fac.train_step(TS.host_batch_signature(arrays), arrays.keys())
    st = TS.replicate_tree(state_host, mesh)
    hist = []
    for _ in range(30):
        st, m = fn(st, frozen, dev)
        hist.append(TS.metrics_to_host(m))
    assert abs(hist[0]["fd"] - 1.0) < 1e-5
    assert np.isclose(hist[0]["loss_infonce"], m_src["loss_infonce"], rtol=1e-5, atol=1e-6)
    assert np.isclose(hist[0]["kd"], m_src["kd"], rtol=1e-4, atol=1e-6)
    assert np.isclose(hist[0]["loss"], m_src["loss"] + 5.0 * 1.0, rtol=1e-5, atol=1e-5), (hist[0]["loss"], m_src["loss"])
    assert all(h["grads_finite"] for h in hist) and hist[-1]["kd_head_norm"] > 0.1 and hist[-1]["fd"] < 0.8
    out = jax.tree_util.tree_map(np.asarray, st.trainable["lora"])
    moved = [p for p, b in LO.tree_paths(out) if p[-1] == "lora_B" and b.shape[-2] == 8 and np.any(b[..., 4:, :])]
    assert moved, "B's new rows must start learning"
