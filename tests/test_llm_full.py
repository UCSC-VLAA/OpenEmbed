"""CPU tests for FULL fine-tuning of the LLM (2026-10-29, ``TrainModelConfig.llm_full``: a float32 full-rank
``delta`` leaf on every LoRA-target Linear of every decoder layer, ``W + delta`` in the forward, next to the adapters
in ``trainable["lora"]["blocks"]``; ``lora_freeze`` keeps the adapters fixed under it).

Pinned:
  * the config: ``llm_full`` / ``lora_freeze`` are recorded only when on; ``lora_freeze`` needs adapters; the delta
    tree has the kernels' (stacked) shapes, ``check_lora_tree`` accepts it only when told, rank 0 gives deltas alone
  * deltas at zero leave the step bit for bit what it is without them (loss and the adapters' gradients)
  * the step with deltas == the step with kernels ``W + delta`` (float64), and the deltas' gradients are the kernels'
  * under FSDP (4 host devices, every splittable leaf split) the losses, every gradient and one optimizer step equal
    the whole-copy run's, with frozen adapters next to the deltas
  * one train step: ``lora_freeze`` keeps the adapters bitwise while the deltas move; ``llm_lr_mult`` scales the
    deltas' update alone; the deltas are a clipping group of their own; weight decay pulls them towards zero
  * the export's merged kernels fold the deltas in (with or without adapters); a LoRA module without leaves is refused
  * the trainer end to end (subprocess): a LoRA run, a full fine-tuning on top of it with FSDP and without (same
    losses), a rank-0 run from the base, the rank check of --init_from, the checkpoint read by the exporter
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_SRC, _CONV = os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion")
for _p in (_SRC, _CONV, _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.experimental import enable_x64  # noqa: E402

from models.configuration_qwen3_5 import Qwen35Config  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------- helpers
def ctx_full(lora_rank=4, llm_full=True, lora_freeze=False, dtype=jnp.float32, mesh=None, llm_lr_mult=None,
             weight_decay=0.0, grad_clip=1.0):
    """``test_train_step.make_ctx`` with the LLM's full-rank deltas (and the frozen adapters when asked)."""
    base = Qwen35Config.from_dict(T.TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl="xla_sdpa", gdn_chunk_size=4, lora_rank=lora_rank,
                             lora_alpha=float(lora_rank or 1), vision_precision="f32", vision_group=2,
                             llm_full=llm_full, lora_freeze=lora_freeze)
    qcfg = MT.training_qwen35_config(base, mc)
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    frozen_host = {"llm": llm, "visual": params["visual"]}
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    if llm_full:
        lora = LO.merge_trees(lora, LO.init_llm_delta_params(qcfg.text_config, scan_layers=True))
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=weight_decay,
                          grad_clip=grad_clip)
    tx = ST.make_optimizer(ocfg, llm_full=llm_full)
    state = ST.init_train_state(lora, ocfg, tx, llm_lr_mult=llm_lr_mult)
    mesh = mesh or TS.make_mesh()
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=mesh, compute_dtype=dtype)
    return dict(qcfg=qcfg, mc=mc, params=params, frozen_host=frozen_host, state=state, tx=tx, ocfg=ocfg, mesh=mesh,
                factory=factory)


def _names(path):
    return tuple(str(getattr(k, "key", getattr(k, "name", getattr(k, "idx", k)))) for k in path)


def perturb(state, seed=3, scale=0.05, delta_scale=0.02, tx=None, step=1):
    """LoRA-B and the deltas non-zero (zero-init B gives exactly zero A gradients; zero deltas hide nothing). The
    state sits at ``step`` 1 by default: at step 0 the schedule's LR is 0 (a one-step ramp), so no update moves."""
    st = jax.tree_util.tree_map(np.asarray, state)
    rng = np.random.default_rng(seed)

    def one(path, x):
        n = _names(path)[-1]
        if n == "lora_B":
            return (rng.standard_normal(x.shape) * scale).astype(x.dtype)
        if n == ST.DELTA_LEAF and delta_scale:
            return (rng.standard_normal(x.shape) * delta_scale).astype(x.dtype)
        return x
    lora = jax.tree_util.tree_map_with_path(one, st.trainable["lora"])
    trainable = dict(st.trainable, lora=lora)
    return ST.OpenEmbedTrainState(step=np.asarray(step, np.int32), trainable=trainable,
                             opt_state=(tx.init(trainable) if tx is not None else None), hparams=st.hparams)


def f64(t):
    return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                  or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)


def rel(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-300))


def arrays_t2t(ctx, rows=8, n_shards=1):
    g = T.geometry("t2t", n_shards=n_shards, rows=rows)
    batch = T.host_batch("t2t", g, rows=rows)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    return arrays


def grads_of(ctx, state, arrays, frozen_host=None):
    fac = ctx["factory"]
    nb = TS._n_buckets(set(arrays))
    prec = ctx["mc"].vision_precision
    fn = jax.jit(lambda st, fr, b: fac._grads_single_pass(st, fr, b, nb, prec))
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    frozen = TS.replicate_tree(frozen_host if frozen_host is not None else ctx["frozen_host"], ctx["mesh"])
    m, tok_ok, ntok, grads = fn(TS.replicate_tree(state, ctx["mesh"]), frozen, dev)
    return TS.metrics_to_host(m), grads


def delta_leaves(tree):
    return {_names(p): v for p, v in jax.tree_util.tree_leaves_with_path(tree) if _names(p)[-1] == ST.DELTA_LEAF}


def adapter_leaves(tree):
    return {_names(p): v for p, v in jax.tree_util.tree_leaves_with_path(tree) if _names(p)[-1] in ST.ADAPTER_LEAVES}


# ---------------------------------------------------------------------------------------------------------------- config
def test_config_record_and_delta_tree_shapes():
    base = Qwen35Config.from_dict(T.TINY_REAL)
    off = MT.TrainModelConfig(lora_rank=4, lora_alpha=4.0)
    assert "llm_full" not in off.to_json() and "lora_freeze" not in off.to_json()
    on = MT.TrainModelConfig(lora_rank=4, lora_alpha=4.0, llm_full=True, lora_freeze=True)
    assert on.to_json()["llm_full"] is True and on.to_json()["lora_freeze"] is True
    with pytest.raises(ValueError, match="lora_freeze needs adapters"):
        MT.TrainModelConfig(lora_rank=0, lora_alpha=1.0, lora_freeze=True)
    tc = MT.training_qwen35_config(base, on).text_config
    assert tc.llm_full is True and MT.training_qwen35_config(base, off).text_config.llm_full is False
    # the delta tree: the stacked kernels' shapes of every target, float32, and nothing else
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, tc)
    deltas = LO.init_llm_delta_params(tc, scan_layers=True)
    got = dict(LO.tree_paths(deltas))
    assert got and all(p[-1] == LO.DELTA_LEAF and np.dtype(v.dtype) == np.float32 for p, v in got.items())
    for p, v in got.items():
        node = llm
        for k in p[:-1]:
            node = node[k]
        assert tuple(v.shape) == tuple(np.shape(node["kernel"])), p
    assert LO.llm_delta_param_count(tc) == LO.lora_param_count(deltas) == sum(int(np.prod(v.shape)) for v in got.values())
    lora = LO.init_lora_params(tc, jax.random.PRNGKey(0), scan_layers=True)
    both = LO.merge_trees(lora, deltas)
    assert LO.check_lora_tree(both, tc, scan_layers=True, llm_full=True)["n_leaves"] == len(got) + 2 * (len(got))
    with pytest.raises(ValueError, match="extra"):
        LO.check_lora_tree(both, tc, scan_layers=True)                       # not told about the deltas
    with pytest.raises(ValueError, match="missing"):
        LO.check_lora_tree(lora, tc, scan_layers=True, llm_full=True)       # told, but the tree has none
    assert LO.strip_leaves(both, LO.DELTA_LEAF) == lora and not LO.has_leaf(lora, LO.DELTA_LEAF)
    # rank 0: the deltas alone, every target still covered
    tc0 = MT.training_qwen35_config(base, MT.TrainModelConfig(lora_rank=0, lora_alpha=1.0, llm_full=True)).text_config
    alone = LO.init_llm_delta_params(tc0, scan_layers=True)
    assert LO.init_lora_params(tc0, jax.random.PRNGKey(0), scan_layers=True) == {}
    assert set(dict(LO.tree_paths(alone))) == set(got)
    assert LO.check_lora_tree(alone, tc0, scan_layers=True, llm_full=True)["n_leaves"] == len(got)


# ---------------------------------------------------------------------------------------------------------------- numerics
def test_zero_deltas_leave_the_step_unchanged():
    a = ctx_full(4, llm_full=True, dtype=jnp.bfloat16)
    b = ctx_full(4, llm_full=False, dtype=jnp.bfloat16)
    sa = perturb(a["state"], delta_scale=0.0)                           # the same adapters, deltas at zero
    sb = ST.OpenEmbedTrainState(step=sa.step, trainable=dict(sa.trainable, lora=LO.strip_leaves(sa.trainable["lora"],
                                                                                            LO.DELTA_LEAF)),
                           opt_state=None, hparams=sa.hparams)
    arrays = arrays_t2t(a)
    ma, ga = grads_of(a, sa, arrays)
    mb, gb = grads_of(b, sb, arrays)
    assert float(ma["loss"]) == float(mb["loss"])
    la, lb = adapter_leaves(ga["lora"]), adapter_leaves(gb["lora"])
    assert set(la) == set(lb) and all(np.array_equal(np.asarray(la[p]), np.asarray(lb[p])) for p in lb)
    assert np.array_equal(np.asarray(ga["log_logit_scale"]), np.asarray(gb["log_logit_scale"]))
    assert all(np.all(np.isfinite(np.asarray(v))) for v in delta_leaves(ga["lora"]).values())


def test_deltas_equal_merged_kernels_and_their_gradients_f64():
    with enable_x64():
        a = ctx_full(4, llm_full=True, dtype=jnp.float64)
        b = ctx_full(4, llm_full=False, dtype=jnp.float64)
        sa = f64(perturb(a["state"]))                                   # adapters and deltas non-zero
        lora_b = LO.strip_leaves(sa.trainable["lora"], LO.DELTA_LEAF)
        sb = ST.OpenEmbedTrainState(step=sa.step, trainable=dict(sa.trainable, lora=lora_b), opt_state=None,
                               hparams=sa.hparams)
        # the model whose kernels are W + delta
        frozen_b = f64(b["frozen_host"])
        blocks = jax.tree_util.tree_map(np.array, frozen_b["llm"]["blocks"])
        for p, d in delta_leaves(sa.trainable["lora"]).items():
            node = blocks
            for k in p[1:-1]:
                node = node[k]
            node["kernel"] = node["kernel"] + np.asarray(d, np.float64)
        frozen_b["llm"] = dict(frozen_b["llm"], blocks=blocks)
        arrays = arrays_t2t(a)
        ma, ga = grads_of(a, sa, arrays, frozen_host=f64(a["frozen_host"]))
        mb, gb = grads_of(b, sb, arrays, frozen_host=frozen_b)
        assert rel(ma["loss"], mb["loss"]) <= 1e-12, (ma["loss"], mb["loss"])
        la, lb = adapter_leaves(ga["lora"]), adapter_leaves(gb["lora"])
        assert max(rel(la[p], lb[p]) for p in lb) <= 1e-9
        # dL/d delta == dL/d kernel of the merged model
        fac = b["factory"]
        nb = TS._n_buckets(set(arrays))
        dev = TS.put_host_batch(arrays, b["mesh"])
        fr = TS.replicate_tree(frozen_b, b["mesh"])
        tr = TS.replicate_tree(sb.trainable, b["mesh"])

        def loss_of_blocks(blk):
            fz = dict(fr, llm=dict(fr["llm"], blocks=blk))
            emb, tok_ok, ntok = fac._embed_all(fz, tr["lora"], dev, nb, b["mc"].vision_precision)
            return fac._loss(emb, dev, tr["log_logit_scale"], None)[0]
        g_k = jax.jit(jax.grad(loss_of_blocks))(fr["llm"]["blocks"])
        g_d = delta_leaves(ga["lora"])
        worst = 0.0
        for p, gd in g_d.items():
            node = g_k
            for k in p[1:-1]:
                node = node[k]
            worst = max(worst, rel(gd, node["kernel"]))
        assert worst <= 1e-9, worst
        assert max(float(np.abs(np.asarray(v)).max()) for v in g_d.values()) > 0


_FSDP_CODE = textwrap.dedent("""
    import os, sys, json
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    sys.path[:0] = [{src!r}, {conv!r}, {tests!r}]
    import jax
    jax.config.update("jax_enable_x64", True)
    import numpy as np, jax.numpy as jnp, dataclasses
    import test_llm_full as L
    from openembed import train_step as TS, state as ST
    assert jax.device_count() == 4
    mesh = TS.make_mesh(jax.devices())
    ctx = L.ctx_full(4, llm_full=True, lora_freeze=True, dtype=jnp.float64, mesh=mesh, llm_lr_mult=0.5)
    fac = ctx["factory"]
    fac_fs = dataclasses.replace(fac, fsdp=True, fsdp_min_elements=1)
    st = L.f64(L.perturb(ctx["state"], tx=ctx["tx"]))
    frozen = L.f64(ctx["frozen_host"])
    arrays = L.arrays_t2t(ctx, n_shards=4)
    nb = TS._n_buckets(set(arrays)); prec = ctx["mc"].vision_precision
    dev = TS.put_host_batch(arrays, mesh)
    out = {{}}
    for name, f_, s_, z_ in (("whole", fac, TS.replicate_tree(st, mesh), TS.replicate_tree(frozen, mesh)),
                             ("fsdp", fac_fs, fac_fs.place(st), fac_fs.place(frozen))):
        m, ok, n, g = jax.jit(lambda a, b, c: f_.grads(a, b, c, nb, prec, 1))(s_, z_, dev)
        new, upd = jax.jit(lambda s, gr: ST.apply_update(s, gr, ctx["tx"], ctx["ocfg"], freeze_lora=True))(s_, g)
        out[name] = dict(loss=float(m["loss"]), ok=bool(ok) and int(n) > 0,
                         grads=[np.asarray(x, np.float64) for x in jax.tree_util.tree_leaves(g)],
                         new=[np.asarray(x, np.float64) for x in jax.tree_util.tree_leaves(new.trainable)],
                         upd=float(upd["llm_delta_update_norm"]))
    w, f = out["whole"], out["fsdp"]
    res = dict(ok=w["ok"] and f["ok"], loss_rel=L.rel(f["loss"], w["loss"]), n_leaves=len(w["grads"]),
               grad_rel=max(L.rel(b, a) for a, b in zip(w["grads"], f["grads"])),
               new_rel=max(L.rel(b, a) for a, b in zip(w["new"], f["new"])), upd=w["upd"], upd_fs=f["upd"])
    print("RESULT" + json.dumps(res))
""")


def test_fsdp_equals_the_whole_copy_with_frozen_adapters_and_deltas():
    code = _FSDP_CODE.format(src=_SRC, conv=_CONV, tests=_HERE)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=2400)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    res = json.loads(line[0][6:])
    assert res["ok"], res
    assert res["loss_rel"] <= 1e-12 and res["grad_rel"] <= 1e-9 and res["new_rel"] <= 1e-9, res
    assert res["upd"] > 0 and rel(res["upd_fs"], res["upd"]) <= 1e-9, res


# ---------------------------------------------------------------------------------------------------------------- optimizer
def test_one_train_step_freezes_the_adapters_and_moves_the_deltas():
    ctx = ctx_full(4, llm_full=True, lora_freeze=True, dtype=jnp.float32, llm_lr_mult=0.5, weight_decay=0.01)
    st = perturb(ctx["state"], tx=ctx["tx"])
    g = T.geometry("t2t")
    new, m, _, _ = T.run_step(ctx, g, T.host_batch("t2t", g), state=st)
    old_a, new_a = adapter_leaves(st.trainable["lora"]), adapter_leaves(new.trainable["lora"])
    assert all(np.array_equal(np.asarray(new_a[p]), np.asarray(old_a[p])) for p in old_a)     # bitwise, decay included
    old_d, new_d = delta_leaves(st.trainable["lora"]), delta_leaves(new.trainable["lora"])
    assert all(not np.array_equal(np.asarray(new_d[p]), np.asarray(old_d[p])) for p in old_d)
    assert m["grad_norm_llm_delta"] > 0 and m["llm_delta_update_norm"] > 0 and m["llm_delta_param_norm"] > 0
    assert abs(m["llm_delta_update_norm"] - m["lora_update_norm"]) <= 1e-6 * max(1.0, m["lora_update_norm"])
    assert float(new.trainable["log_logit_scale"]) != float(st.trainable["log_logit_scale"])


def _fake_grads(state, seed=5, delta_scale=1.0):
    rng = np.random.default_rng(seed)

    def one(path, x):
        n = _names(path)[-1]
        s = delta_scale if n == ST.DELTA_LEAF else 1.0
        return np.asarray(rng.standard_normal(np.shape(x)) * s, np.float32)      # 0-d stays an ndarray (optax)
    return jax.tree_util.tree_map_with_path(one, state.trainable)


def test_lr_multiple_clip_group_and_weight_decay():
    # (a) llm_lr_mult scales the deltas' update alone
    half = ctx_full(4, llm_full=True, llm_lr_mult=0.5)
    one = ctx_full(4, llm_full=True, llm_lr_mult=1.0)
    s_half, s_one = perturb(half["state"], tx=half["tx"]), perturb(one["state"], tx=one["tx"])
    g = _fake_grads(s_half)
    n_half, _ = ST.apply_update(s_half, g, half["tx"], half["ocfg"])
    n_one, _ = ST.apply_update(s_one, g, one["tx"], one["ocfg"])
    for p, v in adapter_leaves(n_half.trainable["lora"]).items():
        assert np.array_equal(np.asarray(v), np.asarray(adapter_leaves(n_one.trainable["lora"])[p]))
    d0 = delta_leaves(s_half.trainable["lora"])
    for p, v in delta_leaves(n_half.trainable["lora"]).items():
        u_half = np.asarray(v) - np.asarray(d0[p])
        u_one = np.asarray(delta_leaves(n_one.trainable["lora"])[p]) - np.asarray(d0[p])
        assert np.allclose(u_half, 0.5 * u_one, rtol=1e-5, atol=1e-9) and np.abs(u_one).max() > 0
    assert np.array_equal(np.asarray(n_half.trainable["log_logit_scale"]), np.asarray(n_one.trainable["log_logit_scale"]))
    # (b) the deltas are clipped as a group of their own: huge delta gradients leave the adapters' update untouched
    big = _fake_grads(s_one, delta_scale=1e6)
    n_big, _ = ST.apply_update(s_one, big, one["tx"], one["ocfg"])
    for p, v in adapter_leaves(n_big.trainable["lora"]).items():
        assert np.array_equal(np.asarray(v), np.asarray(adapter_leaves(n_one.trainable["lora"])[p]))
    assert np.array_equal(np.asarray(n_big.trainable["log_logit_scale"]), np.asarray(n_one.trainable["log_logit_scale"]))
    # (c) decoupled weight decay pulls the deltas towards zero even without a gradient; frozen adapters stay
    wd = ctx_full(4, llm_full=True, weight_decay=0.1)
    s_wd = perturb(wd["state"], tx=wd["tx"])
    zero = jax.tree_util.tree_map(lambda x: np.zeros_like(np.asarray(x)), s_wd.trainable)
    n_wd, _ = ST.apply_update(s_wd, zero, wd["tx"], wd["ocfg"], freeze_lora=True)
    for p, v in delta_leaves(n_wd.trainable["lora"]).items():
        before, after = np.asarray(delta_leaves(s_wd.trainable["lora"])[p]), np.asarray(v)
        assert np.abs(after).sum() < np.abs(before).sum() and np.all(np.sign(after) == np.sign(before))
    for p, v in adapter_leaves(n_wd.trainable["lora"]).items():
        assert np.array_equal(np.asarray(v), np.asarray(adapter_leaves(s_wd.trainable["lora"])[p]))


# ---------------------------------------------------------------------------------------------------------------- export
def test_export_merges_the_deltas():
    base = Qwen35Config.from_dict(T.TINY_REAL)
    params = T.base_params()
    for rank in (4, 0):
        tc = MT.training_qwen35_config(base, MT.TrainModelConfig(lora_rank=rank, lora_alpha=float(rank or 1),
                                                                 llm_full=True)).text_config
        llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, tc)
        lora = LO.merge_trees(LO.init_lora_params(tc, jax.random.PRNGKey(2), scan_layers=True),
                              LO.init_llm_delta_params(tc, scan_layers=True))
        st = perturb(ST.init_train_state(lora, ST.OptimConfig(), ST.make_optimizer(ST.OptimConfig(), llm_full=True)))
        lora = st.trainable["lora"]
        merged = LO.merged_kernels_f32(llm, lora, tc, scan_layers=True)
        n_delta = len(delta_leaves(lora))
        assert len(merged) == n_delta
        for path, W in merged.items():
            node_f, node_l = llm, lora
            for k in path[:-1]:
                node_f, node_l = node_f[k], node_l[k]
            want = np.asarray(node_f["kernel"], np.float32) + np.asarray(node_l["delta"], np.float32)
            if rank:
                m = next(m for lt in set(tc.layer_types) for m in LO.lora_modules(tc, lt) if m.path == path[2:-1])
                want = want + np.matmul(np.asarray(node_l["lora_A"], np.float32),
                                        np.asarray(node_l["lora_B"], np.float32)) * np.float32(m.scale)
            assert np.allclose(W, want, rtol=1e-6, atol=1e-6), path
        if rank:                                                        # an adapted module without its adapter leaves
            broken = jax.tree_util.tree_map(lambda x: x, lora)
            first = next(p for p in dict(LO.tree_paths(lora)) if p[-1] == "lora_A")
            node = broken
            for k in first[:-1]:
                node = node[k]
            node.pop("lora_A")
            node.pop("lora_B")
            with pytest.raises(KeyError):                                  # the missing lora_A leaf
                LO.merged_kernels_f32(llm, broken, tc, scan_layers=True)


# ---------------------------------------------------------------------------------------------------------------- trainer
FSDP = ("--fsdp", "1", "--fsdp_min_elements", "1")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from flax import serialization
    d = tmp_path_factory.mktemp("tiny")
    (d / "config.json").write_text(json.dumps(T.TINY_REAL))
    (d / "params.msgpack").write_bytes(serialization.msgpack_serialize(jax.tree_util.tree_map(np.asarray,
                                                                                               T.base_params())))
    return d


def _train(tiny, work, name, ckpt, steps, rank, *extra):
    out = work / f"out_{name}"
    cmd = [sys.executable, "-m", "openembed.trainer", "--run_id", name, "--out_dir", str(out),
           "--weights", str(tiny / "params.msgpack"), "--hf_config", str(tiny / "config.json"), "--data", "synthetic",
           "--kinds", "t2t", "--steps", str(steps), "--total_steps", "6", "--rows", "8", "--lora_rank", str(rank),
           "--lora_alpha", str(rank), "--gdn_chunk_size", "4", "--mrl_dims", "8,32", "--regress_at", "2",
           "--ckpt_dir", str(work / ckpt), "--ckpt_every", "3", "--loader_workers", "2", *extra]
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu",
               OPENEMBED_STRAY_MIN_BYTES="1024")        # 2026-10-30: every staged array of the tiny model counts
    r = subprocess.run(cmd, cwd=_SRC, env=env, capture_output=True, text=True, timeout=1500)
    path = out / "metrics.jsonl"
    metrics = {int(m["step"]): m for m in (json.loads(x) for x in open(path))} if path.exists() else {}
    fps = sorted(out.glob("fingerprint_*.json")) if out.exists() else []
    return r.returncode, metrics, r.stdout + r.stderr, (json.loads(fps[0].read_text()) if fps else {})


@pytest.fixture(scope="module")
def runs(tiny, tmp_path_factory):
    work = tmp_path_factory.mktemp("llm_full")
    res = {"src": _train(tiny, work, "src", "ck_src", 3, 4)}                       # rank 4, checkpoint at step 3
    start = f"{work / 'ck_src'}:3"
    full = ("--init_from", start, "--lora_freeze", "1", "--llm_full", "1", "--llm_lr_mult", "0.5")
    res["full_fsdp"] = _train(tiny, work, "full_fsdp", "ck_full", 3, 4, *full, *FSDP)
    res["full_whole"] = _train(tiny, work, "full_whole", "ck_whole", 3, 4, *full)
    res["rank0"] = _train(tiny, work, "rank0", "ck_r0", 2, 0, "--llm_full", "1")
    res["bad_rank"] = _train(tiny, work, "bad_rank", "ck_bad", 1, 0, "--init_from", start, "--llm_full", "1")
    res["work"] = work
    return res


_READ = textwrap.dedent("""
    import os, sys, json
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    sys.path[:0] = [{src!r}, {conv!r}, {tests!r}]
    import jax, numpy as np
    import convert_qwen35_flax_to_hf as EX
    from models.configuration_qwen3_5 import Qwen35Config
    from openembed.lora import tree_paths
    work, tiny = {work!r}, {tiny!r}
    cfg = Qwen35Config.from_json_file(tiny + "/config.json")
    meta, step = EX.read_checkpoint_meta(work + "/ck_full", None)
    tc = EX.training_text_config(cfg, meta["fingerprint"])
    lo_full = EX.load_lora_from_checkpoint(work + "/ck_full", step, tc)
    meta_s, step_s = EX.read_checkpoint_meta(work + "/ck_src", None)
    lo_src = EX.load_lora_from_checkpoint(work + "/ck_src", step_s, EX.training_text_config(cfg, meta_s["fingerprint"]))
    fl, sl = dict(tree_paths(lo_full["blocks"])), dict(tree_paths(lo_src["blocks"]))
    base = EX.load_base_params(tiny + "/params.msgpack")
    merged, stats = EX.merge_lora(base, lo_full, tc, scan_layers=True)
    print("RESULT" + json.dumps(dict(adapters_same=bool(all(np.array_equal(fl[p], sl[p]) for p in sl)),
        max_delta=max(float(np.abs(v).max()) for p, v in fl.items() if p[-1] == "delta"),
        n_delta=sum(1 for p in fl if p[-1] == "delta"), modules_merged=stats["modules_merged"],
        n_changed=stats["n_changed"], llm_delta_leaves=stats["llm_delta_leaves"])))
""")


def _close(a, b, rl):
    return abs(a - b) <= rl * max(1.0, abs(b))


def test_trainer_end_to_end(runs, tiny):
    for name in ("src", "full_fsdp", "full_whole", "rank0"):
        assert runs[name][0] == 0, (name, runs[name][2][-3000:])
    rc, _, log, _ = runs["bad_rank"]
    assert rc != 0 and "keeps its adapters (rank 4)" in log, log[-2000:]
    _, m_f, log_f, fp_f = runs["full_fsdp"]
    _, m_w, _, fp_w = runs["full_whole"]
    assert sorted(m_f) == sorted(m_w) == [0, 1, 2]
    for s in m_f:
        assert _close(m_f[s]["loss"], m_w[s]["loss"], 1e-5), (s, m_f[s]["loss"], m_w[s]["loss"])
        assert m_f[s]["grad_norm_llm_delta"] > 0
    assert m_f[1]["llm_delta_update_norm"] > 0 and _close(m_f[1]["llm_delta_update_norm"], m_f[1]["lora_update_norm"], 1e-6)
    assert "FSDP: mesh {'data': 4}" in log_f, log_f[-2000:]
    # 2026-10-30: the staged copies (deltas, Adam moments) are dropped after the placement: nothing of the state is
    # left on one device (on a pod, 77 GiB of them stayed resident on chip 0 of every host in the first 9B smoke).
    # Checked on the FSDP run only: with whole copies on the CPU backend, device_put of a full-slice view aliases the
    # staged host buffer (zero copy), so the report lists those pieces there; a TPU copies them and drops the host side.
    assert re.search(r"single-device arrays >= 1,024 B still alive: 0 \(0\.00 GiB\)", log_f), \
        [l for l in log_f.splitlines() if "single-device" in l]
    rec = fp_f["lora"]["llm_full"]
    assert rec["with_adapters"] and rec["lora_freeze"] and rec["lr_mult"] == 0.5 and rec["n_params"] > 0
    assert fp_f["model"]["llm_full"] is True and fp_f["model"]["lora_freeze"] is True
    assert fp_f["init_from"]["llm_deltas"].startswith("fresh")
    assert fp_f["optim"]["llm_lr_mult"] == 0.5
    rec0 = runs["rank0"][3]["lora"]["llm_full"]
    assert rec0["with_adapters"] is False and runs["rank0"][3]["lora"]["rank"] == 0
    # the exporter (in a process with the 4 devices the FSDP checkpoint was saved under, as the export on a pod): the
    # full run's adapters are bitwise the source's, its deltas moved, the merge folds them in
    code = _READ.format(src=_SRC, conv=_CONV, tests=_HERE, work=str(runs["work"]), tiny=str(tiny))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1200)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    res = json.loads(line[0][6:])
    assert res["adapters_same"] and res["max_delta"] > 0, res
    assert res["modules_merged"] == res["n_changed"] == res["llm_delta_leaves"] == res["n_delta"] > 0, res
