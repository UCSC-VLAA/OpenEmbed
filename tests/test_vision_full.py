"""CPU tests for FULL fine-tuning of the vision tower (2026-10-21, ``TrainModelConfig.vision_full``: a float32
full-rank ``delta`` leaf on every trained vision Linear, ``W + delta`` in the forward, the adapters' backward path).

Pinned:
  * the config: ``vision_full`` is recorded only when on, rank / alpha / freeze leave the record, the scale is 1, the
    kept block follows ``vision_lora_blocks``; deltas together with adapters are refused; the delta tree's shapes
  * deltas at zero leave the tower bit for bit what it is without them (float32 and the bf16 production dtype)
  * the tower with deltas == the tower with kernels ``W + delta`` (float64), and the export's merged kernels are those
  * ``vision_lora_grad_for_shard`` with deltas == ``jax.grad`` of ``<g, vision_features_for_shard>`` (float64), for
    several group sizes; rows that are not a real token carry no gradient
  * ``apply_update``: the vision LR multiplier scales the deltas' update and nothing else; without it the state and
    the update are the old ones
  * the export folds the deltas into the visual kernels (no delta leaf left) and reads the ``full`` record
"""
from __future__ import annotations

import copy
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
from jax.experimental import enable_x64  # noqa: E402

from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
import test_model_tpu as M  # noqa: E402
from test_vision_lora import buckets_and_images, as64  # noqa: E402


def deltas(vc, seed=3, scale=0.05, dtype=np.float32, last_blocks=0):
    """Non-zero full-rank deltas (a trained tower), N(0, scale) in every trained Linear."""
    rng = np.random.default_rng(seed)
    out = {}
    for path, v in LO.tree_paths(LO.init_vision_delta_params(vc, last_blocks=last_blocks)):
        node = out
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = jnp.asarray(rng.normal(0, scale, np.shape(v)).astype(dtype))
    return out


def feats(vis, bk, vc, precision="f32", lora_scale=0.0, group=2):
    return MT.vision_features_for_shard(vis, bk, vision_config=vc, precision=precision, group=group,
                                        lora_scale=lora_scale)


def test_config_record_scale_and_delta_tree():
    off = MT.TrainModelConfig()
    assert "vision_full" not in off.to_json() and off.vision_lora_scale == 0.0
    on = MT.TrainModelConfig(vision_full=True)
    d = on.to_json()
    assert d["vision_full"] is True and d["vision_lora_group"] == 1 and d["vision_lora_blocks"] == 0
    assert not any(k in d for k in ("vision_lora_rank", "vision_lora_alpha", "vision_lora_freeze"))
    assert on.vision_lora_scale == 1.0 and on.vision_mid_block(24) is None
    assert MT.TrainModelConfig(vision_full=True, vision_lora_blocks=8).vision_mid_block(24) == 16
    with pytest.raises(ValueError, match="vision_full and vision_lora_rank"):
        MT.TrainModelConfig(vision_full=True, vision_lora_rank=4)
    # the record of a LoRA tower is untouched
    assert "vision_full" not in MT.TrainModelConfig(vision_lora_rank=16).to_json()
    vc = M.tiny_config().vision_config
    tree = LO.init_vision_delta_params(vc)
    info = LO.check_vision_delta_tree(tree, vc)
    dims = {m.name: (m.in_dim, m.out_dim) for m in LO.vision_lora_modules(vc, 1, 1.0)}
    assert info == {"n_leaves": vc.depth * 4, "n_params": vc.depth * sum(i * o for i, o in dims.values())}
    assert all(float(np.abs(np.asarray(v)).max()) == 0 and np.asarray(v).dtype == np.float32
               for _, v in LO.tree_paths(tree))
    assert all(p[-1] == "delta" for p, _ in LO.tree_paths(tree))
    last = LO.init_vision_delta_params(vc, last_blocks=1)
    assert sorted(last) == [str(vc.depth - 1)]
    LO.check_vision_delta_tree(last, vc, last_blocks=1)
    with pytest.raises(ValueError, match="vision delta tree mismatch"):
        LO.check_vision_delta_tree(last, vc)
    bad = jax.tree_util.tree_map(lambda x: x[:, :1], tree)
    with pytest.raises(ValueError, match="vision delta tree mismatch"):
        LO.check_vision_delta_tree(bad, vc)
    # the generic split recognises the delta leaf
    frozen, trained = LO.split_lora(LO.merge_trees(M.tiny_params()["visual"], tree))
    assert jax.tree_util.tree_structure(trained) == jax.tree_util.tree_structure(tree)
    assert not any(p[-1] == "delta" for p, _ in LO.tree_paths(frozen))


@pytest.mark.parametrize("precision", ["f32", "bf16"])
def test_zero_deltas_leave_the_tower_unchanged(precision):
    p = M.tiny_params()
    vc = M.tiny_config().vision_config
    vis = p["visual"] if precision == "f32" else jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), p["visual"])
    bk = buckets_and_images(vc)
    ref = np.asarray(feats(vis, bk, vc, precision).astype(jnp.float32))
    merged = LO.merge_trees(vis, LO.init_vision_delta_params(vc))
    got = np.asarray(feats(merged, bk, vc, precision, lora_scale=1.0).astype(jnp.float32))
    assert np.array_equal(got, ref)
    # delta leaves in the tree with scale 0 (a frozen tower handed a merged tree) change nothing either
    got = np.asarray(feats(LO.merge_trees(vis, deltas(vc)), bk, vc, precision).astype(jnp.float32))
    assert float(np.max(np.abs(got - ref))) > 1e-3        # the deltas are there ...
    got0 = np.asarray(feats(LO.merge_trees(vis, LO.init_vision_delta_params(vc)), bk, vc, precision).astype(jnp.float32))
    assert np.array_equal(got0, ref)                         # ... and zeros are a no-op whatever the scale


def test_tower_with_deltas_equals_merged_kernels_f64():
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        dl = deltas(vc, dtype=np.float64)
        bk = buckets_and_images(vc)
        got = np.asarray(feats(LO.merge_trees(vis, dl), bk, vc, "f64", lora_scale=1.0))
        merged = jax.tree_util.tree_map(lambda x: x, vis)
        for j in range(vc.depth):
            for path in LO.VISION_LORA_TARGETS:
                node, lo = merged[str(j)], dl[str(j)]
                for k in path:
                    node, lo = node[k], lo[k]
                node["kernel"] = node["kernel"] + lo["delta"]
        ref = np.asarray(feats(merged, bk, vc, "f64"))
        assert got.dtype == np.float64 and float(np.abs(ref).max()) > 0.1
        assert float(np.max(np.abs(got - ref))) <= 1e-12 * float(np.max(np.abs(ref)))
        frozen = np.asarray(feats(vis, bk, vc, "f64"))
        assert float(np.max(np.abs(got - frozen))) > 1e-3                 # the deltas do something
        # the export's merged kernels are the same numbers, without rank / alpha
        k32 = LO.merged_vision_kernels_f32(jax.tree_util.tree_map(np.asarray, vis),
                                           jax.tree_util.tree_map(np.asarray, dl), vc)
        assert len(k32) == vc.depth * 4
        for path, w in k32.items():
            node = merged
            for k in path:
                node = node[k]
            assert np.allclose(w, np.asarray(node), rtol=1e-6, atol=1e-7)
        # a module without a trained leaf is refused, never exported as the frozen kernel
        broken = copy.deepcopy(jax.tree_util.tree_map(np.asarray, dl))
        del broken["0"]["attn"]["qkv"]["delta"]
        with pytest.raises(ValueError, match="neither adapter nor delta"):
            LO.merged_vision_kernels_f32(jax.tree_util.tree_map(np.asarray, vis), broken, vc)


@pytest.mark.parametrize("group", [1, 2, 3])
def test_grad_group_by_group_equals_autodiff_f64(group):
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        dl = deltas(vc, dtype=np.float64)
        bk = buckets_and_images(vc)
        n_rows = 4 * 4 + 3 * 6
        g = jnp.asarray(np.random.default_rng(5).normal(0, 1, (n_rows, vc.out_hidden_size)))
        real = np.zeros((n_rows, 1))
        for start, n_tok in ((0, 4), (4, 1), (16, 6), (22, 2)):
            real[start:start + n_tok] = 1.0

        def scalar(d):
            return jnp.sum(feats(LO.merge_trees(vis, d), bk, vc, "f64", lora_scale=1.0) * g * real)

        ref = jax.grad(scalar)(dl)
        got = jax.jit(lambda d, ct: MT.vision_lora_grad_for_shard(
            vis, d, bk, ct, vision_config=vc, precision="f64", group=group, lora_scale=1.0))(dl, g)
        assert jax.tree_util.tree_structure(got) == jax.tree_util.tree_structure(ref)
        worst = 0.0
        for (path, a), (_, b) in zip(LO.tree_paths(got), LO.tree_paths(ref)):
            a, b = np.asarray(a), np.asarray(b)
            assert a.dtype == np.float64 and float(np.abs(b).max()) > 0, path
            worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
        assert worst <= 1e-9, worst
        zero = MT.vision_lora_grad_for_shard(vis, dl, bk, g * (1.0 - real), vision_config=vc, precision="f64",
                                             group=group, lora_scale=1.0)
        assert all(float(np.abs(np.asarray(x)).max()) == 0.0 for x in jax.tree_util.tree_leaves(zero))


def test_vision_lr_multiplier_scales_the_deltas_update_only():
    vc = M.tiny_config().vision_config
    tcfg = MT.training_qwen35_config(M.tiny_config(), MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4,
                                                                           lora_rank=4, lora_alpha=4.0)).text_config
    lora = LO.init_lora_params(tcfg, jax.random.PRNGKey(1), scan_layers=True)
    lora = dict(lora, visual=deltas(vc, seed=4, scale=0.02))
    ocfg = ST.OptimConfig(peak_lr=1e-2, warmup_frac=0.0, total_steps=20)
    tx = ST.make_optimizer(ocfg, vision_full=True)
    plain = ST.init_train_state(lora, ocfg, tx)
    assert "vision_lr_mult" not in plain.hparams                         # every run without the multiplier: unchanged
    triple = ST.init_train_state(lora, ocfg, tx, vision_lr_mult=3.0)
    assert float(triple.hparams["vision_lr_mult"]) == 3.0
    one = jnp.asarray(1, jnp.int32)                                      # step 0 has LR 0 (the one warm-up step)
    plain, triple = plain.replace(step=one), triple.replace(step=one)
    rng = np.random.default_rng(9)
    grads = {"lora": jax.tree_util.tree_map(lambda x: jnp.asarray(rng.normal(0, 1, np.shape(x)).astype(np.float32)),
                                            lora),
             "log_logit_scale": jnp.asarray(0.3, jnp.float32)}
    new1, info1 = jax.jit(lambda s, g: ST.apply_update(s, g, tx, ocfg))(plain, grads)
    new3, info3 = jax.jit(lambda s, g: ST.apply_update(s, g, tx, ocfg))(triple, grads)
    old = {p_: np.asarray(v, np.float64) for p_, v in LO.tree_paths(lora)}
    got3 = {p_: np.asarray(v, np.float64) for p_, v in LO.tree_paths(new3.trainable["lora"])}
    for path, a in LO.tree_paths(new1.trainable["lora"]):
        a, b, o = np.asarray(a, np.float64), got3[path], old[path]
        assert float(np.abs(a - o).max()) > 0, path                      # everything moved
        if path[0] == "visual":
            np.testing.assert_allclose(b - o, 3.0 * (a - o), rtol=1e-5, atol=1e-7, err_msg="/".join(path))
        else:
            assert np.array_equal(a, b), path                            # the LLM's adapters: the same update
    assert float(new1.trainable["log_logit_scale"]) == float(new3.trainable["log_logit_scale"])
    np.testing.assert_allclose(float(info3["vision_lora_update_norm"]), 3.0 * float(info1["vision_lora_update_norm"]),
                               rtol=1e-5)


def test_export_merges_the_deltas_and_reads_the_record():
    from conversion import convert_qwen35_flax_to_hf as X

    cfg = M.tiny_config()
    vc = cfg.vision_config
    mc = MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4, lora_rank=4, lora_alpha=4.0)
    tcfg = MT.training_qwen35_config(cfg, mc).text_config
    base = jax.tree_util.tree_map(np.asarray, M.tiny_params())
    llm_lora = jax.tree_util.tree_map(np.asarray, LO.init_lora_params(tcfg, jax.random.PRNGKey(1), scan_layers=True))
    dl = jax.tree_util.tree_map(np.asarray, deltas(vc))
    lora = dict(llm_lora, visual=dl)
    settings = X.vision_lora_settings({"lora": {"rank": 4, "alpha": 4.0, "vision": {"full": True, "blocks": list(range(vc.depth))}}})
    assert settings == {"full": True, "rank": 0, "alpha": 0.0}
    assert X.vision_lora_settings({"lora": {"vision": {"rank": 8, "alpha": 16.0}}}) == {"rank": 8, "alpha": 16.0}
    out, stats = X.merge_lora(copy.deepcopy(base), lora, tcfg, scan_layers=True, vision_config=vc, vision=settings)
    assert stats["vision_modules_merged"] == vc.depth * 4 == stats["vision_n_changed"]
    assert not any(p[-1] in ("delta", "lora_A", "lora_B") for p, _ in LO.tree_paths(out))
    bk = buckets_and_images(vc)
    dev = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    want = np.asarray(feats(dev(LO.merge_trees(base["visual"], dl)), bk, vc, "f32", lora_scale=1.0))
    got = np.asarray(feats(dev(out["visual"]), bk, vc, "f32"))
    assert float(np.max(np.abs(got - want))) <= 2e-5 * float(np.max(np.abs(want)))
    # deltas in the checkpoint but no settings: refused, never dropped
    with pytest.raises(AssertionError, match="cannot be merged"):
        X.merge_lora(copy.deepcopy(base), lora, tcfg, scan_layers=True)


# ----------------------------------------------------------------------------------------------------- packed block
def packed_block_inputs_full(seed=0, **kw):
    """test_vision_lora.packed_block_inputs with the adapter leaves replaced by full-rank deltas."""
    from test_vision_lora import packed_block_inputs
    p, x, cos, sin, key_mask, heads = packed_block_inputs(seed=seed, **kw)
    rng = np.random.default_rng(seed + 11)
    q = {}
    for k, v in p.items():
        if k in ("attn", "mlp"):
            q[k] = {kk: {n: a for n, a in vv.items() if not n.startswith("lora_")} for kk, vv in v.items()}
            for kk in q[k]:
                q[k][kk]["delta"] = jnp.asarray(rng.normal(0, 0.05, np.shape(q[k][kk]["kernel"])).astype(np.float32))
        else:
            q[k] = v
    return q, x, cos, sin, key_mask, heads


def test_packed_block_with_deltas_equals_the_dense_block(monkeypatch):
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    p, x, cos, sin, key_mask, heads = packed_block_inputs_full()
    dense = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "dense", 1.0))
    packed = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", 1.0))
    valid = np.asarray(key_mask)[..., None]
    assert float(np.max(np.abs(np.where(valid, packed - dense, 0)))) <= 2e-5 * float(np.max(np.abs(dense)))
    no_leaves = {k: ({kk: {n: a for n, a in vv.items() if n != "delta"} for kk, vv in v.items()}
                     if k in ("attn", "mlp") else v) for k, v in p.items()}
    frozen = np.asarray(MT._vision_block(x, no_leaves, cos, sin, key_mask, heads, "f32", "vflash2", 0.0))
    assert float(np.max(np.abs(np.where(valid, packed - frozen, 0)))) > 1e-2     # the deltas do something
    # the delta is the kernel's change: its gradient IS the kernel's gradient (dense path, plain autodiff)
    ct = jnp.asarray(np.random.default_rng(2).normal(0, 1, x.shape).astype(np.float32)) * key_mask[..., None]
    g = jax.grad(lambda params: jnp.sum(MT._vision_block(x, params, cos, sin, key_mask, heads, "f32", "dense", 1.0)
                                        * ct))(p)
    for k, kk in (("attn", "qkv"), ("attn", "proj"), ("mlp", "linear_fc1"), ("mlp", "linear_fc2")):
        a, b = np.asarray(g[k][kk]["delta"]), np.asarray(g[k][kk]["kernel"])
        assert float(np.abs(b).max()) > 0 and np.allclose(a, b, rtol=1e-6, atol=1e-7), (k, kk)


def test_packed_block_gradient_with_deltas_equals_the_dense_blocks(monkeypatch):
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    p, x, cos, sin, key_mask, heads = packed_block_inputs_full(seed=1, N=128)
    ct = jnp.asarray(np.random.default_rng(2).normal(0, 1, x.shape).astype(np.float32)) * key_mask[..., None]
    valid = np.asarray(key_mask)[..., None]
    kernel = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", 1.0))
    dense_path = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", 1.0,
                                             differentiable=True))
    assert float(np.max(np.abs(np.where(valid, dense_path - kernel, 0)))) <= 2e-5 * float(np.max(np.abs(kernel)))

    def loss(params, x_, attention):
        return jnp.sum(MT._vision_block(x_, params, cos, sin, key_mask, heads, "f32", attention, 1.0,
                                        differentiable=True) * ct)

    g_dense, gx_dense = jax.grad(loss, argnums=(0, 1))(p, x, "dense")
    g_pack, gx_pack = jax.grad(loss, argnums=(0, 1))(p, x, "vflash2")
    for (path, a), (_, b) in zip(LO.tree_paths(g_pack), LO.tree_paths(g_dense)):
        a, b = np.asarray(a), np.asarray(b)
        assert float(np.abs(a - b).max()) <= 2e-4 * float(np.abs(b).max()), (path, float(np.abs(a - b).max()))
    assert float(np.abs(np.where(valid, np.asarray(gx_pack) - np.asarray(gx_dense), 0)).max()) <= 2e-4 * float(
        np.abs(np.asarray(gx_dense)).max())


# ------------------------------------------------------------------------------------------------------- train step
def make_ctx_full(dtype=jnp.float32, seed=5, b_scale=0.05, vision_lora_blocks=0, keep_mid=True, vision_lr_mult=None):
    """test_vision_lora_step.make_ctx with full-rank deltas in the tower (non-zero: a trained tower) instead of
    adapters; the LLM's lora_B non-zero as there."""
    import test_train_step as T
    from openembed import train_step as TS
    from models.configuration_qwen3_5 import Qwen35Config
    base = Qwen35Config.from_dict(T.TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl="xla_sdpa", gdn_chunk_size=4, lora_rank=4, lora_alpha=4.0,
                             vision_precision="f32", vision_group=2, vision_full=True, vision_lora_group=1,
                             vision_lora_blocks=vision_lora_blocks, vision_lora_keep_mid=keep_mid)
    qcfg = MT.training_qwen35_config(base, mc)
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    frozen_host = {"llm": llm, "visual": params["visual"]}
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    lora = dict(lora, visual=deltas(qcfg.vision_config, seed=2, scale=0.05, last_blocks=vision_lora_blocks))
    rng = np.random.default_rng(seed)

    def one(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        x = np.asarray(x)
        return (rng.standard_normal(x.shape) * b_scale).astype(x.dtype) if name.endswith("lora_B") else x
    lora = jax.tree_util.tree_map_with_path(one, lora)
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg, vision_full=True)
    state = ST.init_train_state(lora, ocfg, tx, vision_lr_mult=vision_lr_mult)
    mesh = TS.make_mesh()
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=mesh, compute_dtype=dtype)
    return dict(qcfg=qcfg, mc=mc, params=params, frozen_host=frozen_host, state=state, tx=tx, ocfg=ocfg, mesh=mesh,
                factory=factory)


def test_step_gradients_equal_one_differentiable_program_float64():
    """Subprocess: x64 is global. The step's gradients (single pass; GradCache unstashed / partly / fully stashed)
    equal the gradient of ONE differentiable program tower -> LLM -> loss, for the LLM's adapters, the deltas and the
    logit scale; a step without images gives the deltas exactly zero; the last-block variant with kept activations."""
    import json
    import subprocess
    import textwrap
    code = textwrap.dedent(f"""
        import sys, json
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np, jax.numpy as jnp
        import test_train_step as T
        import test_vision_lora_step as V
        import test_vision_full as F
        from openembed import model_tpu as MT, train_step as TS, state as ST, lora as LO

        def f64(t):
            return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                          or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
        out = {{}}
        for tag, blocks, keep, kinds, variants in (
                ("", 0, True, ("it2t", "t2t"), ((1, 0), (2, 0), (2, 1), (2, -1))),
                ("last1_keep/", 1, True, ("it2t",), ((1, 0), (2, 1)))):
          ctx = F.make_ctx_full(dtype=jnp.float64, vision_lora_blocks=blocks, keep_mid=keep)
          assert ctx["factory"].vision_mid_block == (1 if blocks and keep else None)
          ctx["frozen_host"] = f64(ctx["frozen_host"])
          st = ctx["state"]
          assert sorted(st.trainable["lora"]["visual"]) == (["1"] if blocks else ["0", "1"])
          assert all(p[-1] == "delta" for p, _ in LO.tree_paths(st.trainable["lora"]["visual"]))
          state = ST.OpenEmbedTrainState(step=np.asarray(st.step), trainable=f64(st.trainable), opt_state=None,
                                    hparams=jax.tree_util.tree_map(np.asarray, st.hparams))
          for kind in kinds:
            g = T.geometry(kind)
            arrays, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
            ref_loss, ref = V.reference_grads(ctx, arrays, state, "f64")
            ref_leaves = dict(LO.tree_paths(ref["lora"]))
            for n_micro, stash in variants:
                arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044) if n_micro > 1 else arrays
                m, ok, ntok, got = V.grads(ctx, arr, n_micro, state, "f64", stash=stash)
                leaves = dict(LO.tree_paths(got["lora"]))
                assert sorted(leaves) == sorted(ref_leaves)
                worst = {{"blocks": 0.0, "visual": 0.0}}
                biggest = {{"blocks": 0.0, "visual": 0.0}}
                for p, a in leaves.items():
                    b = ref_leaves[p]
                    biggest[p[0]] = max(biggest[p[0]], float(np.abs(b).max()))
                    worst[p[0]] = max(worst[p[0]], float(np.abs(np.asarray(a, np.float64) - b).max()))
                out[f"{{tag}}{{kind}}/m{{n_micro}}/s{{stash}}"] = dict(
                    ok=bool(ok), dtype=str(leaves[next(iter(leaves))].dtype),
                    loss_rel=abs(m["loss"] - ref_loss) / abs(ref_loss),
                    llm_rel=worst["blocks"] / biggest["blocks"],
                    vis_abs=worst["visual"], vis_max=biggest["visual"],
                    scale_rel=abs(float(got["log_logit_scale"]) - float(ref["log_logit_scale"]))
                    / abs(float(ref["log_logit_scale"])))
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=3000)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-6000:]
    out = json.loads(line[0][6:])
    assert len(out) == 10, sorted(out)
    for k, v in out.items():
        assert v["ok"] and v["dtype"] == "float64", (k, v)
        assert v["loss_rel"] <= 1e-12 and v["scale_rel"] <= 1e-9 and v["llm_rel"] <= 1e-9, (k, v)
        if "it2t" in k:
            assert v["vis_max"] > 1e-6 and v["vis_abs"] <= 1e-9 * v["vis_max"], (k, v)
        else:                                       # no image in the step: exactly zero for the deltas
            assert v["vis_max"] == 0.0 and v["vis_abs"] == 0.0, (k, v)


@pytest.mark.parametrize("vision_lr_mult", [None, 2.0])
def test_train_step_moves_the_deltas(vision_lr_mult):
    """The jitted production step with deltas: runs, reports the tower's gradient norm, moves the deltas (and twice
    as far per step with the multiplier 2, Adam's normalised update being the same)."""
    import test_train_step as T
    from openembed import train_step as TS
    ctx = make_ctx_full(vision_lr_mult=vision_lr_mult)
    g = T.geometry("it2t")
    arr = MT.prepare_host_batch(T.host_batch("it2t", g), g, vision_config=ctx["qcfg"].vision_config)[0]
    fn = ctx["factory"].train_step(TS.host_batch_signature(arr), arr.keys())
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    state = TS.replicate_tree(ctx["state"], ctx["mesh"])
    before = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable["lora"]["visual"])
    dev_batch = TS.put_host_batch(arr, ctx["mesh"])
    new = state
    for _ in range(2):                                                   # step 0 has LR 0 (one warm-up step): take two
        new, m = fn(new, frozen, dev_batch)
    m = TS.metrics_to_host(m)
    after = jax.tree_util.tree_map(np.asarray, new.trainable["lora"]["visual"])
    assert m["grad_norm_vision_lora"] > 0 and m["vision_lora_update_norm"] > 0
    moved = [float(np.abs(a - b).max()) for (_, a), (_, b) in zip(LO.tree_paths(after), LO.tree_paths(before))]
    assert all(x > 0 for x in moved)
    if vision_lr_mult is not None:
        ctx1 = make_ctx_full(vision_lr_mult=None)
        new1 = TS.replicate_tree(ctx1["state"], ctx1["mesh"])
        for _ in range(2):
            new1, m1 = fn(new1, frozen, dev_batch)
        m1 = TS.metrics_to_host(m1)
        np.testing.assert_allclose(m["vision_lora_update_norm"], 2.0 * m1["vision_lora_update_norm"], rtol=1e-4)
        np.testing.assert_allclose(m["lora_update_norm"] ** 2 - m["vision_lora_update_norm"] ** 2,
                                   m1["lora_update_norm"] ** 2 - m1["vision_lora_update_norm"] ** 2, rtol=1e-4)


def test_rank_expansion_copies_the_deltas():
    """The finishing stage widens the LLM's adapters (--init_from_expand_lora) from a stage-1 checkpoint; a stage 1 that
    trained full-rank vision deltas hands them over unchanged (their shape has no rank to grow)."""
    vc = M.tiny_config().vision_config
    cfg = M.tiny_config()
    t64 = MT.training_qwen35_config(cfg, MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4, lora_rank=4,
                                                              lora_alpha=4.0)).text_config
    t256 = MT.training_qwen35_config(cfg, MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4, lora_rank=8,
                                                               lora_alpha=8.0)).text_config
    src = dict(LO.init_lora_params(t64, jax.random.PRNGKey(1), scan_layers=True), visual=deltas(vc, seed=7))
    fresh = dict(LO.init_lora_params(t256, jax.random.PRNGKey(2), scan_layers=True),
                 visual=LO.init_vision_delta_params(vc))
    out = LO.expand_lora_rank(jax.tree_util.tree_map(np.asarray, src), jax.tree_util.tree_map(np.asarray, fresh))
    for path, v in LO.tree_paths(src["visual"]):
        node = out["visual"]
        for k in path:
            node = node[k]
        assert np.array_equal(np.asarray(node), np.asarray(v)), path
    for path, v in LO.tree_paths(out):
        if path[0] != "visual" and path[-1] == "lora_B":
            assert np.asarray(v).shape[-2] == 8 or np.asarray(v).shape[-2] <= 8
    bad = dict(fresh, visual=LO.init_vision_delta_params(vc, last_blocks=1))
    with pytest.raises(ValueError, match="other modules"):
        LO.expand_lora_rank(jax.tree_util.tree_map(np.asarray, src), jax.tree_util.tree_map(np.asarray, bad))


def test_the_deltas_are_clipped_as_their_own_group():
    """A full kernel's gradient is far larger than an adapter's. With one global clip the LLM's update would shrink by
    the deltas' norm; the vision_full optimizer clips the two groups apart: the LLM's update equals the one of a run
    whose tower is frozen (same LLM gradients, no deltas), the deltas' update is bounded by their own clip."""
    vc = M.tiny_config().vision_config
    tcfg = MT.training_qwen35_config(M.tiny_config(), MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4,
                                                                           lora_rank=4, lora_alpha=4.0)).text_config
    llm = LO.init_lora_params(tcfg, jax.random.PRNGKey(1), scan_layers=True)
    full = dict(llm, visual=deltas(vc, seed=4, scale=0.02))
    ocfg = ST.OptimConfig(peak_lr=1e-2, warmup_frac=0.0, total_steps=20, weight_decay=0.0)
    one = jnp.asarray(1, jnp.int32)
    tx_full = ST.make_optimizer(ocfg, vision_full=True)
    tx_llm = ST.make_optimizer(ocfg)
    assert len(ST.init_train_state(full, ocfg, tx_full).opt_state) == 3          # two clips + the transforms
    assert len(ST.init_train_state(llm, ocfg, tx_llm).opt_state) == 2            # every other run: unchanged
    s_full = ST.init_train_state(full, ocfg, tx_full).replace(step=one)
    s_llm = ST.init_train_state(llm, ocfg, tx_llm).replace(step=one)
    rng = np.random.default_rng(9)
    g_llm = jax.tree_util.tree_map(lambda x: jnp.asarray(rng.normal(0, 0.3, np.shape(x)).astype(np.float32)), llm)
    g_vis = jax.tree_util.tree_map(lambda x: jnp.asarray(rng.normal(0, 30.0, np.shape(x)).astype(np.float32)),
                                   full["visual"])                               # a norm in the hundreds
    gs = jnp.asarray(0.2, jnp.float32)
    new_full, info_full = jax.jit(lambda s, g: ST.apply_update(s, g, tx_full, ocfg))(
        s_full, {"lora": dict(g_llm, visual=g_vis), "log_logit_scale": gs})
    new_llm, info_llm = jax.jit(lambda s, g: ST.apply_update(s, g, tx_llm, ocfg))(
        s_llm, {"lora": g_llm, "log_logit_scale": gs})
    got = dict(LO.tree_paths(new_full.trainable["lora"]))
    for path, a in LO.tree_paths(new_llm.trainable["lora"]):
        np.testing.assert_allclose(np.asarray(got[path]), np.asarray(a), rtol=1e-6, atol=1e-8, err_msg="/".join(path))
    assert float(new_full.trainable["log_logit_scale"]) == float(new_llm.trainable["log_logit_scale"])
    assert float(info_full["vision_lora_update_norm"]) > 0
    # ONE global clip over both groups would rescale the LLM's gradients by the deltas' norm, which changes from step
    # to step: Adam is invariant to a constant factor but not to a varying one, so after a second step with ten times
    # the deltas' gradient the LLM's weights differ from the frozen-tower run's; the separate clips keep them equal
    g_vis10 = jax.tree_util.tree_map(lambda x: 10.0 * x, g_vis)
    two = jnp.asarray(2, jnp.int32)
    new_full2, _ = jax.jit(lambda s, g: ST.apply_update(s, g, tx_full, ocfg))(
        new_full.replace(step=two), {"lora": dict(g_llm, visual=g_vis10), "log_logit_scale": gs})
    new_llm2, _ = jax.jit(lambda s, g: ST.apply_update(s, g, tx_llm, ocfg))(
        new_llm.replace(step=two), {"lora": g_llm, "log_logit_scale": gs})
    got2 = dict(LO.tree_paths(new_full2.trainable["lora"]))
    for path, a in LO.tree_paths(new_llm2.trainable["lora"]):
        np.testing.assert_allclose(np.asarray(got2[path]), np.asarray(a), rtol=1e-6, atol=1e-8, err_msg="/".join(path))
    tx_one = ST.make_optimizer(ocfg)
    s_one = ST.init_train_state(full, ocfg, tx_one).replace(step=one)
    new_one, _ = jax.jit(lambda s, g: ST.apply_update(s, g, tx_one, ocfg))(
        s_one, {"lora": dict(g_llm, visual=g_vis), "log_logit_scale": gs})
    new_one2, _ = jax.jit(lambda s, g: ST.apply_update(s, g, tx_one, ocfg))(
        new_one.replace(step=two), {"lora": dict(g_llm, visual=g_vis10), "log_logit_scale": gs})
    one2 = dict(LO.tree_paths(new_one2.trainable["lora"]))
    path0 = next(p for p in got2 if p[0] != "visual" and p[-1] == "lora_B")
    ref = np.asarray(dict(LO.tree_paths(new_llm2.trainable["lora"]))[path0])
    rel = float(np.abs(np.asarray(one2[path0]) - ref).max() / np.abs(ref - np.asarray(dict(LO.tree_paths(llm))[path0])).max())
    assert rel > 1e-2, rel
