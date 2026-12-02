"""CPU tests for the sharded train step (src/openembed/train_step.py) on a tiny Qwen3.5 config with the real token ids.

Batches come from the REAL packer (``openembed.packer.StepPacker``, contract v2) fed with ``openembed.smoke_data`` synthetic
rows, then ``model_tpu.prepare_host_batch`` -> ``train_step.put_host_batch`` -> the jitted step.
Pinned:
  * text and image geometries: finite loss / grads, every gathered token is <embedding>, measured rows/cols
  * gradients flow ONLY into the trainable subtree: the frozen tree (a separate argument) is bitwise unchanged and
    LoRA-B leaves (zero-init) change; repeated steps on one batch reduce the loss (the step optimizes)
  * the step's loss equals an independent computation (FlaxQwen35ForEmbedding per document alone + infonce_loss)
  * 4 host devices (subprocess, XLA host platform) give the same loss as 1 device for the same rows
  * orbax checkpoint round trip: restored state reproduces the next step's loss bitwise
  * GradCache micro-batching (n_micro 2 / 3 with padding bins) == the single pass (float64 to rounding; float32 close),
    also under shard_map on 4 host devices
  * the float32 matmul precision flag reaches every dot of the traced train programs (scan, remat, backward, GradCache)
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
from models.modeling_qwen3_5 import init_qwen35_params  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import smoke_data as SD  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402
from openembed.geometry import Geometry  # noqa: E402
from openembed.losses import LossConfig  # noqa: E402
from openembed.packer import StepPacker, check_batch  # noqa: E402
from test_model_tpu import TINY, _randomize  # noqa: E402

TINY_REAL = json.loads(json.dumps(TINY))
TINY_REAL.update(image_token_id=248056, video_token_id=248057, vision_start_token_id=248053,
                 vision_end_token_id=248054, embedding_token_id=248077)
TINY_REAL["text_config"]["vocab_size"] = 248320
LOSS = LossConfig(mrl_dims=(8, 32), n_min_negs=1)
_PARAMS = {}


def base_params():
    if "p" not in _PARAMS:
        base = Qwen35Config.from_dict(TINY_REAL)
        _PARAMS["p"] = jax.tree_util.tree_map(np.asarray, _randomize(init_qwen35_params(base, jax.random.PRNGKey(0)), 0))
    return _PARAMS["p"]


def make_ctx(lora_rank=4, attention_impl="xla_sdpa", dtype=jnp.bfloat16, mesh=None):
    base = Qwen35Config.from_dict(TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl=attention_impl, gdn_chunk_size=4, lora_rank=lora_rank,
                             lora_alpha=float(lora_rank), vision_precision="f32", vision_group=2)
    qcfg = MT.training_qwen35_config(base, mc)
    params = base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    frozen_host = {"llm": llm, "visual": params["visual"]}
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg)
    state = ST.init_train_state(lora, ocfg, tx)
    mesh = mesh or TS.make_mesh()
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=LOSS, ocfg=ocfg, tx=tx, mesh=mesh, compute_dtype=dtype)
    return dict(qcfg=qcfg, mc=mc, params=params, frozen_host=frozen_host, state=state, tx=tx, ocfg=ocfg, mesh=mesh,
                factory=factory)


def geometry(kind, n_shards=1, rows=8):
    if kind == "t2t":
        return Geometry(geometry_id="t2t", rows=rows, cols=rows * 4, n_bins=4 * n_shards, bin_len=512,
                        max_docs=rows * 6, n_shards=n_shards).validate()
    return Geometry(geometry_id="it2t", rows=rows, cols=rows * 2, n_bins=4 * n_shards, bin_len=512, max_docs=rows * 3,
                    vision_buckets=((256, 4 * n_shards), (1024, 8 * n_shards)), image_max_tokens=256,
                    n_shards=n_shards).validate()


SPECS = {"t2t": SD.SynthSpec("t2t", query_len=(8, 24), pos_len=(8, 24), n_neg=2, neg_len=(8, 24)),
         "it2t": SD.SynthSpec("it2t", query_len=(8, 24), pos_len=(4, 12), n_neg=1, neg_len=(4, 12),
                              image_tokens=((64, 65, 0.5), (100, 257, 0.5)), image_budget=256)}


def host_batch(kind, g, step=0, rows=8):
    r = SD.synthetic_rows(SPECS[kind], rows, seed=0, step=step, dataset_id="synthetic")
    res = StepPacker(g).pack(step=step, dataset_id="synthetic", rows=r)
    assert not res.dropped and not res.carried, (len(res.dropped), len(res.carried))
    assert not check_batch(res.batch, g)
    return res.batch


def run_step(ctx, g, batch, state=None):
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys())
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    st = TS.replicate_tree(state if state is not None else ctx["state"], ctx["mesh"])
    new, m = fn(st, frozen, dev)
    return new, TS.metrics_to_host(m), frozen, arrays


def test_text_step_runs_trains_only_lora_and_optimizes():
    ctx = make_ctx()
    g = geometry("t2t")
    batch = host_batch("t2t", g)
    frozen_copy = jax.tree_util.tree_map(lambda x: np.asarray(x).copy(), ctx["frozen_host"])
    state = ctx["state"]
    losses = []
    for i in range(6):
        new, m, frozen, _ = run_step(ctx, g, batch, state=state)
        assert np.isfinite(m["loss"]) and m["grads_finite"] and m["emb_token_ok"]
        assert m["rows_valid"] == batch["meta"]["counts"]["rows_valid"] == 8
        assert m["cols_valid"] == batch["meta"]["counts"]["cols_valid"]
        losses.append(m["loss"])
        state = jax.tree_util.tree_map(np.asarray, new)
    assert losses[-1] < losses[0] - 0.05, losses
    fz = jax.tree_util.tree_map(np.asarray, frozen)
    for a, b in zip(jax.tree_util.tree_leaves(fz), jax.tree_util.tree_leaves(frozen_copy)):
        assert np.array_equal(a, b)
    bs = [v for p, v in LO.tree_paths(state.trainable["lora"]) if p[-1] == "lora_B"]
    frac = sum(int(np.sum(b != 0)) for b in bs) / sum(b.size for b in bs)
    assert frac > 0.99, frac
    assert int(state.step) == 6


def test_image_step_runs():
    ctx = make_ctx()
    g = geometry("it2t")
    batch = host_batch("it2t", g)
    new, m, _, arrays = run_step(ctx, g, batch)
    assert np.isfinite(m["loss"]) and m["grads_finite"] and m["emb_token_ok"]
    assert MT.vision_slot_key(1, "u8") in arrays and m["rows_valid"] == 8


def test_step_loss_matches_unsharded_reference():
    from models.modeling_qwen3_5 import FlaxQwen35ForEmbedding, build_vision_inputs
    from openembed.losses import infonce_loss
    from openembed.pixels import normalize_patches_np

    ctx = make_ctx(lora_rank=4, dtype=jnp.float32)
    for kind in ("t2t", "it2t"):
        g = geometry(kind)
        batch = host_batch(kind, g)
        _, m, _, _ = run_step(ctx, g, batch)
        base = Qwen35Config.from_dict(TINY_REAL)
        mod = FlaxQwen35ForEmbedding(base.replace(text=dict(gdn_chunk_size=4)), dtype=jnp.float32)
        prm = jax.tree_util.tree_map(jnp.asarray, ctx["params"])
        D = batch["doc_valid"].shape[0]
        emb = np.zeros((D, 32), np.float32)
        # image slot of every image-pad run: vision_token_index -> (bucket, slot) via the shard feature table
        slots = []
        for k, (p, n) in enumerate(g.vision_buckets):
            for j in range(n):
                slots.append((k, j, p // 4))
        for d in np.flatnonzero(batch["doc_valid"]):
            b, s, n = int(batch["doc_bin"][d]), int(batch["doc_start"][d]), int(batch["doc_len"][d])
            ids = batch["input_ids"][b, s:s + n][None]
            pos = batch["position_ids"][:, b, s:s + n][:, None, :]
            kw = {}
            vti = batch["vision_token_index"][b, s:s + n]
            if (vti >= 0).any():
                r0 = int(vti[vti >= 0][0])
                acc = 0
                for k, j, rows in slots:
                    if acc <= r0 < acc + rows:
                        break
                    acc += rows
                grid = batch[f"vis{k}_grid_thw"][j]
                npat = int(np.prod(grid))
                pix = normalize_patches_np(batch[f"vis{k}_patches_u8"][j, :npat])
                kw = dict(pixel_values=jnp.asarray(pix), vision_inputs={
                    kk: jnp.asarray(vv) for kk, vv in build_vision_inputs([grid], base.vision_config).items()})
            out = mod.apply({"params": prm}, jnp.asarray(ids), None, jnp.asarray(pos), **kw)
            emb[d] = np.asarray(out["embeddings"])[0]
        loss, _ = infonce_loss(emb[batch["q_doc"]], emb[batch["c_doc"]], jnp.exp(jnp.float32(np.log(20.0))),
                               row_valid=batch["row_valid"], pos_cid=batch["pos_cid"], q_key=batch["q_key"],
                               c_valid=batch["c_valid"], c_key=batch["c_key"], c_is_explicit=batch["c_is_explicit"],
                               c_owner=batch["c_owner"], c_is_label_pool=batch["c_is_label_pool"], cfg=LOSS)
        assert abs(float(loss) - m["loss"]) < 1e-4 * max(1.0, abs(float(loss))), (kind, float(loss), m["loss"])


def test_four_host_devices_same_loss_as_one():
    code = textwrap.dedent(f"""
        import os, sys, json
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import numpy as np, jax
        import test_train_step as T
        from openembed import train_step as TS
        assert jax.device_count() == 4
        out = {{}}
        for n in (1, 4):
            mesh = TS.make_mesh(jax.devices()[:n])
            ctx = T.make_ctx(dtype=jax.numpy.float32, mesh=mesh)
            for kind in ("t2t", "it2t"):
                g = T.geometry(kind, n_shards=n)
                batch = T.host_batch(kind, g)
                _, m, _, _ = T.run_step(ctx, g, batch)
                out[f"{{kind}}{{n}}"] = [m["loss"], m["grad_norm"], m["rows_valid"], m["cols_valid"]]
                if n == 4:   # GradCache under shard_map on 4 devices: same loss / grad norm as the 4-device single pass
                    from openembed import model_tpu as MT
                    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
                    fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=2)
                    _, m2 = fn(TS.replicate_tree(ctx["state"], mesh), TS.replicate_tree(ctx["frozen_host"], mesh),
                               TS.put_host_batch(arrays, mesh))
                    m2 = TS.metrics_to_host(m2)
                    out[f"{{kind}}4gc"] = [m2["loss"], m2["grad_norm"], m2["rows_valid"], m2["cols_valid"]]
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1500)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    for kind in ("t2t", "it2t"):
        one, four, gc = out[f"{kind}1"], out[f"{kind}4"], out[f"{kind}4gc"]
        assert one[2] == four[2] and one[3] == four[3]
        assert abs(one[0] - four[0]) < 1e-4 * max(1.0, abs(one[0])), out
        assert abs(one[1] - four[1]) / max(one[1], 1e-9) < 1e-3, out
        assert gc[2] == four[2] and gc[3] == four[3]
        assert abs(gc[0] - four[0]) <= 1e-5 * max(1.0, abs(four[0])), out     # float32 program noise (exact in f64)
        assert abs(gc[1] - four[1]) <= 2e-4 * max(four[1], 1e-9), out


def _perturbed_state(ctx, seed=3, scale=0.05):
    """LoRA-B non-zero so that both A and B receive gradients (zero-init B gives exactly zero A gradients)."""
    st = jax.tree_util.tree_map(np.asarray, ctx["state"])
    rng = np.random.default_rng(seed)

    def one(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        return (rng.standard_normal(x.shape) * scale).astype(x.dtype) if name.endswith("lora_B") else x
    lora = jax.tree_util.tree_map_with_path(one, st.trainable["lora"])
    trainable = dict(st.trainable, lora=lora)
    return ST.OpenEmbedTrainState(step=st.step, trainable=trainable, opt_state=ctx["tx"].init(trainable),
                             hparams=st.hparams)


def _grads_for(ctx, arrays, n_micro, state):
    fac = ctx["factory"]
    n_buckets = TS._n_buckets(set(arrays.keys()))
    prec = ctx["mc"].vision_precision

    @jax.jit
    def fn(st, frozen, batch):
        if n_micro == 1:
            return fac._grads_single_pass(st, frozen, batch, n_buckets, prec)
        return fac._grads_gradcache(st, frozen, batch, n_buckets, prec, n_micro)

    dev = TS.put_host_batch(arrays, ctx["mesh"])
    m, tok_ok, ntok, grads = fn(TS.replicate_tree(state, ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                                dev)
    return TS.metrics_to_host(m), bool(tok_ok), int(ntok), jax.tree_util.tree_map(np.asarray, grads)


def test_gradcache_exact_in_float64():
    """GradCache (2 micro-batches; 3 with one empty padding bin appended) == the single pass in float64: loss, logit-scale
    gradient and every LoRA gradient leaf to rounding (text and image geometries). Subprocess: x64 is process-wide."""
    code = textwrap.dedent(f"""
        import sys, json
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np, jax.numpy as jnp
        import test_train_step as T
        from openembed import model_tpu as MT, train_step as TS, state as ST

        def f64(t):
            return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                          or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
        out = {{}}
        for kind in ("t2t", "it2t"):
            ctx = T.make_ctx(lora_rank=4, dtype=jnp.float64)
            ctx["frozen_host"] = f64(ctx["frozen_host"])
            st = T._perturbed_state(ctx)
            state = ST.OpenEmbedTrainState(step=st.step, trainable=f64(st.trainable), opt_state=None, hparams=st.hparams)
            g = T.geometry(kind)
            batch = T.host_batch(kind, g)
            arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
            m1, ok1, n1, g1 = T._grads_for(ctx, arrays, 1, state)
            leaves1 = jax.tree_util.tree_leaves(g1["lora"])
            assert all(np.abs(x).max() > 0 for x in leaves1)
            for n_micro in (2, 3):
                arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
                m2, ok2, n2, g2 = T._grads_for(ctx, arr, n_micro, state)
                worst = max(float(np.abs(np.asarray(a, np.float64) - b).max() / np.abs(b).max())
                            for a, b in zip(jax.tree_util.tree_leaves(g2["lora"]), leaves1))
                out[f"{{kind}}{{n_micro}}"] = dict(
                    dtype=str(leaves1[0].dtype), ok=bool(ok1 and ok2 and n1 == n2),
                    loss_rel=abs(m1["loss"] - m2["loss"]) / abs(m1["loss"]), grad_rel=worst,
                    scale_rel=abs(float(g1["log_logit_scale"]) - float(g2["log_logit_scale"])) / abs(float(g1["log_logit_scale"])))
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1500)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    assert len(out) == 4
    for k, v in out.items():
        assert v["dtype"] == "float64" and v["ok"], (k, v)
        assert v["loss_rel"] <= 1e-12 and v["scale_rel"] <= 1e-12 and v["grad_rel"] <= 1e-9, (k, v)


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_gradcache_float32_matches_single_pass(kind):
    """Same comparison in float32 (the production master dtype): equal up to float32 program noise (the single pass
    differentiates through the LLM forward, which XLA compiles with slightly different rounding)."""
    ctx = make_ctx(lora_rank=4, dtype=jnp.float32)
    g = geometry(kind)
    batch = host_batch(kind, g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    state = _perturbed_state(ctx)
    ref_m, ref_ok, ref_ntok, ref_g = _grads_for(ctx, arrays, 1, state)
    flat_ref = np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(ref_g["lora"])]).astype(np.float64)
    for n_micro in (2, 3):
        arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
        m, ok, ntok, grads = _grads_for(ctx, arr, n_micro, state)
        assert ok and ref_ok and ntok == ref_ntok
        assert abs(m["loss"] - ref_m["loss"]) <= 1e-5 * max(1.0, abs(ref_m["loss"])), (n_micro, m["loss"], ref_m["loss"])
        flat = np.concatenate([x.ravel() for x in jax.tree_util.tree_leaves(grads["lora"])]).astype(np.float64)
        cos = flat @ flat_ref / (np.linalg.norm(flat) * np.linalg.norm(flat_ref))
        assert cos >= 0.9999999, (n_micro, cos)
        assert abs(np.linalg.norm(flat) - np.linalg.norm(flat_ref)) <= 1e-4 * np.linalg.norm(flat_ref)


def test_gradcache_train_step_runs():
    """The jitted train step with n_micro = 2: finite metrics, n_micro reported, loss / grad norm as the single pass."""
    ctx = make_ctx(lora_rank=4, dtype=jnp.float32)
    g = geometry("t2t")
    batch = host_batch("t2t", g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    state = _perturbed_state(ctx)
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    out = {}
    for n_micro in (1, 2):
        fn = ctx["factory"].train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=n_micro)
        _, m = fn(TS.replicate_tree(state, ctx["mesh"]), frozen, TS.put_host_batch(arrays, ctx["mesh"]))
        out[n_micro] = TS.metrics_to_host(m)
    m1, m2 = out[1], out[2]
    assert m2["n_micro"] == 2 and m1["n_micro"] == 1 and m2["grads_finite"] and np.isfinite(m2["loss"])
    assert abs(m1["loss"] - m2["loss"]) <= 1e-5 * max(1.0, abs(m1["loss"]))
    assert abs(m1["grad_norm"] - m2["grad_norm"]) <= 1e-4 * m1["grad_norm"]


def _dot_precisions(jaxpr, out=None):
    """Count ``dot_general`` equations by their ``precision`` param, recursing into every sub-jaxpr (scan / remat /
    shard_map / custom rules / autodiff residual programs)."""
    from jax._src import core as jcore
    out = {} if out is None else out
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            key = str(eqn.params.get("precision"))
            out[key] = out.get(key, 0) + 1
        for v in eqn.params.values():
            for sub in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(sub, jcore.ClosedJaxpr):
                    _dot_precisions(sub.jaxpr, out)
                elif isinstance(sub, jcore.Jaxpr):
                    _dot_precisions(sub, out)
    return out


@pytest.mark.parametrize("n_micro", [1, 2])
def test_matmul_precision_flag_reaches_every_dot(n_micro):
    """Decision 1: with ``jax_default_matmul_precision="float32"`` set before tracing, EVERY matmul of the train program
    (vision tower, LLM forward, remat recomputation inside the superblock scan, backward, GradCache passes) carries
    precision HIGHEST (== "float32"); without the flag the LLM matmuls carry None (DEFAULT, the bf16-algorithm path)."""
    ctx = make_ctx(lora_rank=4, dtype=jnp.bfloat16)
    g = geometry("it2t")
    batch = host_batch("it2t", g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    fac = ctx["factory"]
    nb = TS._n_buckets(set(arrays.keys()))
    args = (TS.replicate_tree(ctx["state"], ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
            TS.put_host_batch(arrays, ctx["mesh"]))

    def step(st, fz, b):
        if n_micro == 1:
            return fac._grads_single_pass(st, fz, b, nb, "bf16")
        return fac._grads_gradcache(st, fz, b, nb, "bf16", n_micro)

    with jax.default_matmul_precision("float32"):
        counts = _dot_precisions(jax.make_jaxpr(step)(*args).jaxpr)
    assert counts and set(counts) == {"(Precision.HIGHEST, Precision.HIGHEST)"}, counts
    assert sum(counts.values()) > 100
    unflagged = _dot_precisions(jax.make_jaxpr(step)(*args).jaxpr)
    assert unflagged.get("None", 0) > 100, unflagged


def test_checkpoint_round_trip_reproduces_next_step(tmp_path):
    from openembed.checkpointing import CheckpointIO

    ctx = make_ctx()
    g = geometry("t2t")
    b0, b1 = host_batch("t2t", g, step=0), host_batch("t2t", g, step=1)
    s1, _, _, _ = run_step(ctx, g, b0)
    s1 = jax.tree_util.tree_map(np.asarray, s1)
    io = CheckpointIO(str(tmp_path / "ckpt"))
    io.save(s1, pairs_seen=8, loader_state={"x": 1}, fingerprint={"a": 1})
    _, m_direct, _, _ = run_step(ctx, g, b1, state=s1)
    restored, meta, diff = io.restore(ctx["state"], fingerprint={"a": 1})
    assert meta["pairs_seen"] == 8 and meta["loader_state"] == {"x": 1} and not diff
    _, m_resumed, _, _ = run_step(ctx, g, b1, state=restored)
    assert m_direct["loss"] == m_resumed["loss"] and m_direct["grad_norm"] == m_resumed["grad_norm"]
    with pytest.raises(ValueError):
        io.restore(ctx["state"], fingerprint={"a": 2})
    io.close()


def test_a_run_starts_from_the_weights_of_another_runs_checkpoint(tmp_path):
    from openembed.checkpointing import CheckpointIO, parse_init_from, read_trainable

    assert parse_init_from("gs://b/ckpt/run/train:2000") == ("gs://b/ckpt/run/train", 2000)
    assert parse_init_from("gs://b/ckpt/run/train/") == ("gs://b/ckpt/run/train", None)
    assert parse_init_from("/local/dir:12") == ("/local/dir", 12) and parse_init_from("gs://bucket") == ("gs://bucket", None)
    with pytest.raises(ValueError):
        parse_init_from(" ")

    ctx = make_ctx()
    g = geometry("t2t")
    b0, b1 = host_batch("t2t", g, step=0), host_batch("t2t", g, step=1)
    s1, m0, _, _ = run_step(ctx, g, b0)
    s2, _, _, _ = run_step(ctx, g, b1, state=s1)
    src = str(tmp_path / "first_run")
    io = CheckpointIO(src, max_to_keep=5)
    for s in (s1, s2):
        io.save(jax.tree_util.tree_map(np.asarray, s), pairs_seen=8 * int(np.asarray(s.step)), loader_state={"x": 1},
                fingerprint={"lora": {"rank": 4}}, extra={"run_id": "first"})
    io.close()

    def listing():
        return sorted((os.path.relpath(os.path.join(d, f), src), os.path.getsize(os.path.join(d, f)),
                       os.path.getmtime(os.path.join(d, f))) for d, _, fs in os.walk(src) for f in fs)

    before = listing()
    trainable, meta, step = read_trainable(src, ctx["state"])
    assert step == 2 and meta["run_id"] == "first" and meta["pairs_seen"] == 16 and meta["fingerprint"] == {"lora": {"rank": 4}}
    want = jax.tree_util.tree_map(np.asarray, s2.trainable)
    same = jax.tree_util.tree_map(lambda a, b: bool(np.array_equal(a, b)), trainable, want)
    assert all(jax.tree_util.tree_leaves(same))
    first, _, step1 = read_trainable(src, ctx["state"], step=1)
    assert step1 == 1 and not all(jax.tree_util.tree_leaves(jax.tree_util.tree_map(
        lambda a, b: bool(np.array_equal(a, b)), first, want)))
    assert listing() == before                                        # read-only: nothing written, nothing removed
    # the new run: the source's weights at ITS step 0, with its own fresh optimizer state
    fresh = ctx["state"].replace(trainable=trainable)
    assert int(np.asarray(fresh.step)) == 0
    assert all(float(np.abs(np.asarray(x)).sum()) == 0.0 for x in jax.tree_util.tree_leaves(fresh.opt_state)
               if np.asarray(x).dtype.kind == "f")
    _, m_new, _, _ = run_step(ctx, g, b0, state=fresh)
    assert np.isfinite(m_new["loss"]) and m_new["loss"] != m0["loss"]  # the same batch, other weights
    with pytest.raises(FileNotFoundError):
        read_trainable(src, ctx["state"], step=7)
    with pytest.raises(FileNotFoundError):
        read_trainable(str(tmp_path / "no_such_run"), ctx["state"])
