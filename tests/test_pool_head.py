"""CPU tests for the latent attention pooling head (2026-10-22, ``TrainModelConfig.pool_latents``,
``model_tpu.attention_pool``, ``trainable["lora"]["pool"]``).

Pinned:
  * the config: the two fields leave the record when off, are in it when on; bad values refused; the fresh head's
    shapes, float32 dtype and zero ``v_proj``
  * ``attention_pool``: a zero ``v_proj`` adds exactly nothing; in a packed bin each document gets what it gets alone
    (and a plain numpy reference); padding tokens and the other documents of the bin take no part; an empty slot is 0
  * the export's PyTorch readout (``openembed.eval.pool_head``) equals the JAX head on padded sequences; the head file
    round-trips
  * the step: a zero head leaves the loss and every adapter gradient bitwise the plain step's, with a gradient on
    ``v_proj`` only; GradCache (unstashed and stashed) equals the single pass with a trained head, head leaves included;
    two steps move ``v_proj`` first and the latents second; the head's LR multiple scales its update (0 freezes it); the
    metrics carry the head's numbers; ``expand_lora_rank`` copies the head
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models.configuration_qwen3_5 import Qwen35Config  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_gradcache_stash as G  # noqa: E402
import test_train_step as T  # noqa: E402


def head(hidden, K=2, Dq=8, seed=0, v_scale=0.0):
    """A fresh head (``v_proj`` zero), or a 'trained' one with N(0, v_scale) in v_proj."""
    p = LO.init_pool_head_params(hidden, seed, latents=K, dim=Dq)
    if v_scale:
        p["v_proj"] = (np.random.default_rng(seed + 1).standard_normal(p["v_proj"].shape) * v_scale).astype(np.float32)
    return {k: jnp.asarray(v) for k, v in p.items()}


def _pool(h, seg, dpos, p):
    return np.asarray(MT.attention_pool(jnp.asarray(h), jnp.asarray(seg), jnp.asarray(dpos), p))


def test_config_record_and_fresh_head():
    off = MT.TrainModelConfig()
    assert "pool_latents" not in off.to_json() and "pool_dim" not in off.to_json()
    on = MT.TrainModelConfig(pool_latents=4, pool_dim=64)
    assert on.to_json()["pool_latents"] == 4 and on.to_json()["pool_dim"] == 64
    with pytest.raises(ValueError):
        MT.TrainModelConfig(pool_latents=-1)
    with pytest.raises(ValueError):
        MT.TrainModelConfig(pool_latents=2, pool_dim=0)
    p = LO.init_pool_head_params(32, 0, latents=3, dim=8)
    info = LO.check_pool_head_tree(p, 32, latents=3, dim=8)
    assert info == {"n_leaves": 3, "n_params": 3 * 8 + 32 * 8 + 32 * 32}
    assert not np.any(p["v_proj"]) and np.all(np.isfinite(p["latents"])) and np.any(p["latents"])
    assert all(v.dtype == np.float32 for v in p.values())
    with pytest.raises(ValueError):
        LO.check_pool_head_tree(p, 32, latents=4, dim=8)
    with pytest.raises(ValueError):
        LO.init_pool_head_params(32, 0, latents=0, dim=8)


def _packed_case(rng, H, L=12):
    """Two bins: bin 0 holds documents A (tokens 0..4, segment 1) and B (5..9, segment 2) then padding; bin 1 holds C
    (0..6, segment 1) then padding; a fourth document slot is empty. <embedding> = the last token of each document."""
    h = rng.standard_normal((2, L, H)).astype(np.float32)
    seg = np.zeros((2, L), np.int32)
    seg[0, :5], seg[0, 5:10], seg[1, :7] = 1, 2, 1
    doc_pos = np.array([4, 9, L + 6, -1], np.int32)
    return h, seg, doc_pos, [(0, 0, 5), (0, 5, 10), (1, 0, 7)]


def test_zero_v_proj_adds_nothing_and_packed_documents_pool_as_alone():
    rng = np.random.default_rng(1)
    H, Dq = 16, 8
    h, seg, dpos, spans = _packed_case(rng, H)
    out0 = _pool(h, seg, dpos, head(H, K=2, Dq=Dq))
    assert out0.shape == (4, H) and not np.any(out0)
    p = head(H, K=2, Dq=Dq, v_scale=0.3)
    out = _pool(h, seg, dpos, p)
    assert not np.any(out[3]), "an empty slot pools to 0"
    pn = {k: np.asarray(v) for k, v in p.items()}
    for d, (b, lo, hi) in enumerate(spans):
        hd = h[b:b + 1, lo:hi]
        alone = _pool(hd, np.ones((1, hi - lo), np.int32), np.array([hi - lo - 1], np.int32), p)[0]
        np.testing.assert_allclose(out[d], alone, rtol=1e-5, atol=1e-6)
        k = hd[0] @ pn["k_proj"]
        s = k @ pn["latents"].T / np.sqrt(float(Dq))                     # [tokens, K]
        w = np.exp(s - s.max(0, keepdims=True))
        w /= w.sum(0, keepdims=True)
        ref = (w.T @ (hd[0] @ pn["v_proj"])).mean(0)
        np.testing.assert_allclose(out[d], ref, rtol=1e-5, atol=1e-6)
    h2 = h.copy()
    h2[0, 10:], h2[1, 7:] = 7.0, -3.0                                     # padding tokens take no part
    np.testing.assert_array_equal(out, _pool(h2, seg, dpos, p))
    h3 = h.copy()
    h3[0, 5:10] *= -2.0                                                   # B's tokens change A and C nothing
    out3 = _pool(h3, seg, dpos, p)
    np.testing.assert_array_equal(out[[0, 2]], out3[[0, 2]])
    assert not np.allclose(out[1], out3[1])


def test_torch_readout_matches_jax_and_the_head_file_round_trips(tmp_path):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from openembed.eval import pool_head as PH

    rng = np.random.default_rng(2)
    H, L, B, Dq = 16, 9, 3, 8
    lens = [9, 5, 1]
    h = rng.standard_normal((B, L, H)).astype(np.float32)
    mask = np.zeros((B, L), np.int64)
    for i, n in enumerate(lens):
        mask[i, :n] = 1                                                   # right padding, as the harness pads
    p = head(H, K=3, Dq=Dq, v_scale=0.3)
    seg = mask.astype(np.int32)
    dpos = np.array([i * L + n - 1 for i, n in enumerate(lens)], np.int32)
    jx = _pool(h, seg, dpos, p)
    th = {k: torch.from_numpy(np.asarray(v)) for k, v in p.items()}
    tt = PH.attention_pool(torch.from_numpy(h), torch.from_numpy(mask), th).numpy()
    np.testing.assert_allclose(jx, tt, rtol=1e-5, atol=1e-6)
    last = h[np.arange(B), np.array(lens) - 1]
    ro = PH.pooled_readout(torch.from_numpy(last), torch.from_numpy(h), torch.from_numpy(mask), th).numpy()
    np.testing.assert_allclose(ro, last + tt, rtol=1e-6, atol=1e-7)
    # the file beside the export
    assert PH.head_file(str(tmp_path)) is None
    with pytest.raises(FileNotFoundError):
        PH.load_head(str(tmp_path))
    save_file({k: torch.from_numpy(np.asarray(v)).contiguous() for k, v in p.items()},
              str(tmp_path / PH.POOL_HEAD_FILE))
    loaded = PH.load_head(str(tmp_path))
    for k in PH.LEAVES:
        np.testing.assert_array_equal(loaded[k].numpy(), np.asarray(p[k]))


def make_ctx_pool(K=2, Dq=8, dtype=jnp.float32, v_scale=0.0, pool_lr_mult=None, lora_rank=4):
    """test_train_step.make_ctx with the pooling head in the trainable tree."""
    base = Qwen35Config.from_dict(T.TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl="xla_sdpa", gdn_chunk_size=4, lora_rank=lora_rank, lora_alpha=float(lora_rank),
                             vision_precision="f32", vision_group=2, pool_latents=K, pool_dim=Dq)
    qcfg = MT.training_qwen35_config(base, mc)
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    frozen_host = {"llm": llm, "visual": params["visual"]}
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    hidden = int(qcfg.text_config.hidden_size)
    p = LO.init_pool_head_params(hidden, 11, latents=K, dim=Dq)
    if v_scale:
        p["v_proj"] = (np.random.default_rng(12).standard_normal(p["v_proj"].shape) * v_scale).astype(np.float32)
    lora = dict(lora, pool=p)
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg, pool_head=True)
    state = ST.init_train_state(lora, ocfg, tx, pool_lr_mult=pool_lr_mult)
    mesh = TS.make_mesh()
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=mesh, compute_dtype=dtype)
    return dict(qcfg=qcfg, mc=mc, params=params, frozen_host=frozen_host, state=state, tx=tx, ocfg=ocfg, mesh=mesh,
                factory=factory, hidden=hidden)


def _arrays(ctx, kind="t2t"):
    g = T.geometry(kind)
    batch = T.host_batch(kind, g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    return g, batch, arrays


def _no_pool(tree):
    return {k: v for k, v in tree.items() if k != "pool"}


def test_zero_head_step_is_the_plain_step_bitwise():
    ctx0 = T.make_ctx(dtype=jnp.float32)
    ctxp = make_ctx_pool(dtype=jnp.float32)
    g, batch, arrays = _arrays(ctx0)
    m0, ok0, n0, g0 = G._grads(ctx0, arrays, 1, ctx0["state"])
    mp, okp, np_, gp = G._grads(ctxp, arrays, 1, ctxp["state"])
    assert ok0 and okp and n0 == np_
    assert m0["loss"] == mp["loss"], (m0["loss"], mp["loss"])
    for a, b in zip(jax.tree_util.tree_leaves(g0["lora"]), jax.tree_util.tree_leaves(_no_pool(gp["lora"]))):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(g0["log_logit_scale"], gp["log_logit_scale"])
    pg = gp["lora"]["pool"]
    assert np.any(pg["v_proj"]) and np.all(np.isfinite(pg["v_proj"]))
    assert not np.any(pg["latents"]) and not np.any(pg["k_proj"]), "with v_proj = 0 only v_proj has a gradient"
    # the same through the jitted train step (from step 1: step 0 has LR 0, the one warm-up step): loss and the
    # adapters' update identical, the head's v_proj moves
    one = jnp.asarray(1, jnp.int32)
    new0, mm0, _, _ = T.run_step(ctx0, g, batch, state=ctx0["state"].replace(step=one))
    newp, mmp, _, _ = T.run_step(ctxp, g, batch, state=ctxp["state"].replace(step=one))
    assert mm0["loss"] == mmp["loss"]
    for a, b in zip(jax.tree_util.tree_leaves(new0.trainable["lora"]),
                    jax.tree_util.tree_leaves(_no_pool(newp.trainable["lora"]))):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    assert np.any(np.asarray(newp.trainable["lora"]["pool"]["v_proj"]))
    assert "pool_param_norm" in mmp and "pool_update_ratio" in mmp and mmp["pool_param_norm"] > 0


def test_gradcache_with_a_trained_head_equals_the_single_pass_float64():
    """Subprocess: x64 is global. Single pass == GradCache (2 micro-batches unstashed / stashed, 3 with padding bins
    partly stashed) to rounding, for the adapters, the logit scale AND the head's three leaves, with a trained head
    (non-zero v_proj, so every leaf has a gradient; the stash path reads the head out of the stash)."""
    code = textwrap.dedent(f"""
        import sys, json
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np, jax.numpy as jnp
        import test_gradcache_stash as G
        import test_pool_head as P
        import test_train_step as T
        from openembed import model_tpu as MT, train_step as TS, state as ST

        def f64(t):
            return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                          or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
        out = {{}}
        for kind in ("t2t", "it2t"):
            ctx = P.make_ctx_pool(dtype=jnp.float64, v_scale=0.2)
            ctx["frozen_host"] = f64(ctx["frozen_host"])
            st = T._perturbed_state(ctx)                     # lora_B non-zero: every leaf has a gradient
            state = ST.OpenEmbedTrainState(step=st.step, trainable=f64(st.trainable), opt_state=None, hparams=st.hparams)
            g, batch, arrays = P._arrays(ctx, kind)
            m1, ok1, n1, g1 = G._grads(ctx, arrays, 1, state)
            l1 = dict(P.LO.tree_paths(g1["lora"]))
            assert all(np.abs(x).max() > 0 for x in l1.values()), [k for k, x in l1.items() if np.abs(x).max() == 0]
            for n_micro, stashes in ((2, (0, -1)), (3, (1,))):
                arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
                for stash in stashes:
                    m2, ok2, n2, g2 = G._grads(ctx, arr, n_micro, state, stash=stash)
                    l2 = dict(P.LO.tree_paths(g2["lora"]))
                    rel = {{"/".join(k): float(np.abs(np.asarray(l2[k], np.float64) - l1[k]).max() / np.abs(l1[k]).max())
                           for k in l1}}
                    out[f"{{kind}}/m{{n_micro}}/s{{stash}}"] = dict(
                        dtype=str(next(iter(l2.values())).dtype), ok=bool(ok1 and ok2 and n1 == n2),
                        loss_rel=abs(m1["loss"] - m2["loss"]) / abs(m1["loss"]),
                        grad_rel=max(v for k, v in rel.items() if not k.startswith("pool/")),
                        pool_rel={{k: v for k, v in rel.items() if k.startswith("pool/")}},
                        scale_rel=abs(float(g1["log_logit_scale"]) - float(g2["log_logit_scale"]))
                        / abs(float(g1["log_logit_scale"])))
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=2400)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    assert len(out) == 6, sorted(out)
    for k, v in out.items():
        assert v["dtype"] == "float64" and v["ok"], (k, v)
        assert v["loss_rel"] <= 1e-12 and v["scale_rel"] <= 1e-12 and v["grad_rel"] <= 1e-9, (k, v)
        assert set(v["pool_rel"]) == {"pool/latents", "pool/k_proj", "pool/v_proj"} and \
            max(v["pool_rel"].values()) <= 1e-9, (k, v)


@pytest.mark.parametrize("n_micro,stash", [(2, 0), (2, -1)])
def test_gradcache_with_a_trained_head_float32_is_close(n_micro, stash):
    """float32 can only catch gross errors here (test_gradcache_stash.F32_NORM_REL: the tiny model amplifies the
    per-layer backward's rounding, ~1e-3 near-uniform rescalings); exactness is the float64 test's job."""
    ctx = make_ctx_pool(v_scale=0.2)
    g, batch, arrays = _arrays(ctx)
    m1, _, _, g1 = G._grads(ctx, arrays, 1, ctx["state"])
    m2, _, _, g2 = G._grads(ctx, arrays, n_micro, ctx["state"], stash=stash)
    np.testing.assert_allclose(m1["loss"], m2["loss"], rtol=1e-5)
    a = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(g1["lora"])])
    b = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(g2["lora"])])
    assert np.linalg.norm(a - b) / np.linalg.norm(a) <= G.F32_NORM_REL
    for k in ("latents", "k_proj", "v_proj"):
        p1, p2 = np.asarray(g1["lora"]["pool"][k], np.float64), np.asarray(g2["lora"]["pool"][k], np.float64)
        assert np.any(p1), k
        assert np.linalg.norm(p1 - p2) / np.linalg.norm(p1) <= G.F32_NORM_REL, k


def test_two_steps_move_v_proj_then_the_latents_and_the_lr_multiple_scales_the_head():
    ctx = make_ctx_pool()
    g, batch, arrays = _arrays(ctx)
    one = jnp.asarray(1, jnp.int32)                                      # step 0 has LR 0 (the one warm-up step)
    st0 = ctx["state"].replace(step=one)
    new1, m1, _, _ = T.run_step(ctx, g, batch, state=st0)
    s1 = jax.tree_util.tree_map(np.asarray, new1)
    p0, p1 = st0.trainable["lora"]["pool"], s1.trainable["lora"]["pool"]
    assert np.any(p1["v_proj"] != p0["v_proj"])
    np.testing.assert_array_equal(p1["latents"], p0["latents"])      # zero gradient at step 1: Adam moves nothing
    np.testing.assert_array_equal(p1["k_proj"], p0["k_proj"])
    new2, m2, _, _ = T.run_step(ctx, g, batch, state=s1)
    s2 = jax.tree_util.tree_map(np.asarray, new2)
    p2 = s2.trainable["lora"]["pool"]
    assert np.any(p2["latents"] != p1["latents"]) and np.any(p2["k_proj"] != p1["k_proj"])
    assert m2["pool_update_ratio"] > 0
    # a zero LR multiple freezes the head and nothing else
    ctx0 = make_ctx_pool(pool_lr_mult=0.0)
    newz, mz, _, _ = T.run_step(ctx0, g, batch, state=ctx0["state"].replace(step=one))
    sz = jax.tree_util.tree_map(np.asarray, newz)
    for k in ("latents", "k_proj", "v_proj"):
        np.testing.assert_array_equal(sz.trainable["lora"]["pool"][k], ctx0["state"].trainable["lora"]["pool"][k])
    bs = [v for p, v in LO.tree_paths(_no_pool(sz.trainable["lora"])) if p[-1] == "lora_B"]
    assert all(np.any(b) for b in bs), "the adapters still move"
    assert mz["pool_update_ratio"] == 0.0
    # a multiple of 2 doubles the head's first update (Adam's first step is sign-like: 2x the LR = 2x the step)
    ctx2 = make_ctx_pool(pool_lr_mult=2.0)
    new2x, _, _, _ = T.run_step(ctx2, g, batch, state=ctx2["state"].replace(step=one))
    d1 = np.asarray(new1.trainable["lora"]["pool"]["v_proj"]) - p0["v_proj"]
    d2 = np.asarray(new2x.trainable["lora"]["pool"]["v_proj"]) - p0["v_proj"]
    np.testing.assert_allclose(d2, 2.0 * d1, rtol=1e-5, atol=1e-9)


def test_expand_lora_rank_copies_the_head():
    base = Qwen35Config.from_dict(T.TINY_REAL)
    tc4 = MT.training_qwen35_config(base, MT.TrainModelConfig(lora_rank=4, lora_alpha=4.0)).text_config
    tc8 = MT.training_qwen35_config(base, MT.TrainModelConfig(lora_rank=8, lora_alpha=8.0)).text_config
    hidden = int(tc4.hidden_size)
    src = dict(LO.init_lora_params(tc4, jax.random.PRNGKey(1), scan_layers=True),
               pool=LO.init_pool_head_params(hidden, 3, latents=2, dim=8))
    src["pool"]["v_proj"] = np.full_like(src["pool"]["v_proj"], 0.5)
    fresh = dict(LO.init_lora_params(tc8, jax.random.PRNGKey(2), scan_layers=True),
                 pool=LO.init_pool_head_params(hidden, 4, latents=2, dim=8))
    out = LO.expand_lora_rank(src, fresh)
    for k in ("latents", "k_proj", "v_proj"):
        np.testing.assert_array_equal(out["pool"][k], src["pool"][k])
    bad = dict(fresh, pool=LO.init_pool_head_params(hidden, 4, latents=3, dim=8))
    with pytest.raises(ValueError):
        LO.expand_lora_rank(src, bad)


def test_harness_patch_installs_the_head_on_both_pooling_methods(tmp_path, monkeypatch):
    """OPENEMBED_POOL=1: the embedder's staticmethod ``_pooling_last`` and the wrapper's instance method (each gathers the
    last token itself, as in the harness) both return the last token's state plus the head; the embedder's stays
    callable on the class and on an instance; installing twice adds the head once; a model dir without a head is
    refused loudly."""
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    from openembed.eval import harness_patch as HPATCH
    from openembed.eval import pool_head as PH

    H, K, Dq, B, L = 16, 3, 8, 2, 7
    g = torch.Generator().manual_seed(0)
    head_t = {"latents": torch.randn(K, Dq, generator=g) * 0.02, "k_proj": torch.randn(H, Dq, generator=g) / 4.0,
              "v_proj": torch.randn(H, H, generator=g) * 0.3}
    mdir = tmp_path / "model"
    mdir.mkdir()
    save_file({k: v.contiguous() for k, v in head_t.items()}, str(mdir / PH.POOL_HEAD_FILE))

    class Emb:                                      # stands in for Qwen3VLEmbedder
        model_name_or_path = str(mdir)

        @staticmethod
        def _pooling_last(hidden_state, attention_mask):
            last_pos = attention_mask.flip(dims=[1]).argmax(dim=1)
            col = attention_mask.shape[1] - last_pos - 1
            return hidden_state[torch.arange(hidden_state.shape[0]), col]

    class Wrap:                                     # stands in for MMEBEmbeddingModel: its own gather, as the real one
        def __init__(self, e):
            self.encoder = e

        def _pooling_last(self, hidden_state, attention_mask):
            last_pos = attention_mask.flip(dims=[1]).argmax(dim=1)
            col = attention_mask.shape[1] - last_pos - 1
            return hidden_state[torch.arange(hidden_state.shape[0]), col]

    monkeypatch.setenv("OPENEMBED_POOL", "1")
    monkeypatch.delenv("OPENEMBED_PROMPT", raising=False)
    hidden = torch.randn(B, L, H, generator=g).to(torch.bfloat16)
    mask = torch.tensor([[1] * 7, [1] * 4 + [0] * 3])
    before = Emb._pooling_last(hidden, mask).clone()
    emb = Emb()
    model = Wrap(emb)
    assert HPATCH.install(model) is False           # the prompt layout is off; only the pooling is patched
    ref = before.float() + PH.attention_pool(hidden, mask, head_t)
    for out in (Emb._pooling_last(hidden, mask), emb._pooling_last(hidden, mask), model._pooling_last(hidden, mask)):
        assert out.dtype == torch.float32
        assert torch.allclose(out, ref, atol=1e-6)
    assert not torch.allclose(Emb._pooling_last(hidden, mask), before.float())
    HPATCH.install(model)                           # idempotent: still one head
    assert torch.allclose(model._pooling_last(hidden, mask), ref, atol=1e-6)

    class Emb2(Emb):
        model_name_or_path = str(tmp_path)          # no head file here

    with pytest.raises(FileNotFoundError):
        HPATCH.install(Wrap(Emb2()))
