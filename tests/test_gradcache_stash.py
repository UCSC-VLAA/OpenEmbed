"""CPU tests for the GradCache pass-1 stash (``TrainModelConfig.gradcache_stash``, train_step ``stash=``).

Pass 1 of GradCache keeps every decoder layer's input of the stashed micro-batches (``model_tpu.llm_forward_collect``);
their pass 2 is per-layer recompute + backward from those inputs (``model_tpu.llm_lora_grad_from_stash``) instead of
forward + recompute + backward. Pinned:
  * float64: loss, logit-scale gradient and every LoRA gradient leaf equal the single pass AND the unstashed GradCache
    to rounding, for stash = all and for a partial stash (mixed program), text and image geometries
  * float32: close to the unstashed program (program noise only)
  * 4 host devices (shard_map + psum of the per-chip LoRA gradients): same gradients as the unstashed program
  * pass 2 of the stashed program has one LLM forward FEWER (static dot_general count), i.e. the saving is real
  * program identity: stash 0 is the old program (same cache key), n_micro 1 ignores the stash, the knob stays out
    of the fingerprint at its default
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

from openembed import model_tpu as MT  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402


def _grads(ctx, arrays, n_micro, state, stash=0):
    fac = ctx["factory"]
    n_buckets = TS._n_buckets(set(arrays.keys()))
    prec = ctx["mc"].vision_precision

    @jax.jit
    def fn(st, frozen, batch):
        if n_micro == 1:
            return fac._grads_single_pass(st, frozen, batch, n_buckets, prec)
        return fac._grads_gradcache(st, frozen, batch, n_buckets, prec, n_micro, stash=stash)

    dev = TS.put_host_batch(arrays, ctx["mesh"])
    m, tok_ok, ntok, grads = fn(TS.replicate_tree(state, ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                                dev)
    return TS.metrics_to_host(m), bool(tok_ok), int(ntok), jax.tree_util.tree_map(np.asarray, grads)


def _flat(g):
    return np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(g["lora"])])


def test_stash_exact_in_float64():
    """stash all / partial == unstashed GradCache == single pass, float64, to rounding. Subprocess: x64 is global."""
    code = textwrap.dedent(f"""
        import sys, json
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np, jax.numpy as jnp
        import test_train_step as T
        import test_gradcache_stash as G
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
            m1, ok1, n1, g1 = G._grads(ctx, arrays, 1, state)
            leaves1 = jax.tree_util.tree_leaves(g1["lora"])
            assert all(np.abs(x).max() > 0 for x in leaves1)
            for n_micro, stashes in ((2, (0, 1, -1)), (3, (1, -1))):
                arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044)
                for stash in stashes:
                    m2, ok2, n2, g2 = G._grads(ctx, arr, n_micro, state, stash=stash)
                    worst = max(float(np.abs(np.asarray(a, np.float64) - b).max() / np.abs(b).max())
                                for a, b in zip(jax.tree_util.tree_leaves(g2["lora"]), leaves1))
                    out[f"{{kind}}/m{{n_micro}}/s{{stash}}"] = dict(
                        dtype=str(jax.tree_util.tree_leaves(g2["lora"])[0].dtype), ok=bool(ok1 and ok2 and n1 == n2),
                        loss_rel=abs(m1["loss"] - m2["loss"]) / abs(m1["loss"]), grad_rel=worst,
                        scale_rel=abs(float(g1["log_logit_scale"]) - float(g2["log_logit_scale"]))
                        / abs(float(g1["log_logit_scale"])))
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    assert len(out) == 10, sorted(out)
    for k, v in out.items():
        assert v["dtype"] == "float64" and v["ok"], (k, v)
        assert v["loss_rel"] <= 1e-12 and v["scale_rel"] <= 1e-12 and v["grad_rel"] <= 1e-9, (k, v)


# float32 tolerance. This tiny random model amplifies rounding differences of the per-layer BACKWARD program: measured
# 2026-09-24 on one it2t micro-batch, the same module with remat on vs off differs by rel_l2 4.6e-4 (norm ratio
# 1.00044), the stash vs the remat'd module by 6.7e-4, stash vs remat off by 1.1e-3 -- all near-uniform rescalings,
# while float64 agrees to 1e-9 (test above). Single pass vs unstashed GradCache agree to ~1e-5 only because they share
# the per-layer backward program. So float32 here can only catch gross errors; exactness is the float64 test's job.
F32_NORM_REL = 3e-3


@pytest.mark.parametrize("kind", ["t2t", "it2t"])
def test_stash_float32_matches_unstashed(kind):
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry(kind)
    batch = T.host_batch(kind, g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    state = T._perturbed_state(ctx)
    arr = TS.pad_bins_for_micro(arrays, 2, pad_id=248044)
    ref_m, ref_ok, ref_ntok, ref_g = _grads(ctx, arr, 2, state, stash=0)
    m, ok, ntok, grads = _grads(ctx, arr, 2, state, stash=-1)
    assert ok and ref_ok and ntok == ref_ntok
    assert abs(m["loss"] - ref_m["loss"]) <= 1e-6 * max(1.0, abs(ref_m["loss"])), (m["loss"], ref_m["loss"])
    a, b = _flat(grads), _flat(ref_g)
    cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
    assert cos >= 0.999999, cos
    assert abs(np.linalg.norm(a) - np.linalg.norm(b)) <= F32_NORM_REL * np.linalg.norm(b)
    assert abs(float(grads["log_logit_scale"]) - float(ref_g["log_logit_scale"])) <= 1e-5 * max(
        1.0, abs(float(ref_g["log_logit_scale"])))


def test_stash_four_host_devices():
    """shard_map on 4 devices: the per-chip stash gradients summed with psum == the unstashed program (float32)."""
    code = textwrap.dedent(f"""
        import os, sys, json
        os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import numpy as np, jax
        import test_train_step as T
        import test_gradcache_stash as G
        from openembed import model_tpu as MT, train_step as TS
        assert jax.device_count() == 4
        mesh = TS.make_mesh(jax.devices())
        out = {{}}
        for kind in ("t2t", "it2t"):
            ctx = T.make_ctx(dtype=jax.numpy.float32, mesh=mesh)
            g = T.geometry(kind, n_shards=4)
            batch = T.host_batch(kind, g)
            arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
            state = T._perturbed_state(ctx)
            arr = TS.pad_bins_for_micro(arrays, 2, pad_id=248044)
            m0, _, _, g0 = G._grads(ctx, arr, 2, state, stash=0)
            m1, _, _, g1 = G._grads(ctx, arr, 2, state, stash=-1)
            a, b = G._flat(g1), G._flat(g0)
            out[kind] = dict(loss=[m0["loss"], m1["loss"]], cos=float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))),
                             norm_rel=float(abs(np.linalg.norm(a) - np.linalg.norm(b)) / np.linalg.norm(b)))
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1500)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    for kind, v in out.items():
        l0, l1 = v["loss"]
        assert abs(l0 - l1) <= 1e-6 * max(1.0, abs(l0)), (kind, v)
        assert v["cos"] >= 0.999999 and v["norm_rel"] <= F32_NORM_REL, (kind, v)


def _count_dots(jaxpr, out=None):
    from jax._src import core as jcore
    n = 0
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "dot_general":
            n += 1
        for v in eqn.params.values():
            for sub in (v if isinstance(v, (list, tuple)) else [v]):
                if isinstance(sub, jcore.ClosedJaxpr):
                    n += _count_dots(sub.jaxpr)
                elif isinstance(sub, jcore.Jaxpr):
                    n += _count_dots(sub)
    return n


def test_stash_drops_one_llm_forward():
    """Static dot_general count of the GradCache program: stash all has one LLM forward fewer (the pass-2 forward)
    than the unstashed program. Measured per layer (2026-09-24): forward 30 dots (full attention 23), plain vjp 84
    (62), remat'd vjp 112 (83) -- remat's partial eval already drops the 2 matmuls per layer whose outputs only form
    the layer's OUTPUT (the backward never needs them), while the stash's per-layer vjp still lists them in the jaxpr
    (its primal output is unused, so XLA's DCE removes them: at run time both recomputes are the same). Hence the
    jaxpr difference is one superblock forward minus 2 per layer."""
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.bfloat16)
    g = T.geometry("t2t")
    batch = T.host_batch("t2t", g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    arr = TS.pad_bins_for_micro(arrays, 2, pad_id=248044)
    fac = ctx["factory"]
    nb = TS._n_buckets(set(arr.keys()))
    args = (TS.replicate_tree(ctx["state"], ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
            TS.put_host_batch(arr, ctx["mesh"]))
    counts = {}
    for stash in (0, -1):
        counts[stash] = _count_dots(jax.make_jaxpr(
            lambda st, fz, b, s=stash: fac._grads_gradcache(st, fz, b, nb, "bf16", 2, stash=s))(*args).jaxpr)

    # one LLM forward of the superblock stack = the dots of one superblock body (the scan body is traced once)
    t = ctx["qcfg"].text_config
    layers = MT.superblock_layers(t, jnp.bfloat16)
    params = TS.merge_trees(ctx["frozen_host"]["llm"], ctx["state"].trainable["lora"])
    p_blk = jax.tree_util.tree_map(lambda x: x[0], params["blocks"])
    B, L = 2, 512
    seg = jnp.ones((B, L), jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(L, dtype=jnp.int32), (3, B, L))
    aux, cos, sin = MT.layer_side_inputs(t, seg, pos, jnp.bfloat16)

    def one_superblock(h):
        for k, layer in enumerate(layers):
            h = layer.apply({"params": p_blk[f"layer_{k}"]}, h, cos, sin, aux, seg, None, None)
        return h
    fwd = _count_dots(jax.make_jaxpr(one_superblock)(jnp.zeros((B, L, t.hidden_size), jnp.bfloat16)).jaxpr)
    assert fwd > 10, fwd
    assert counts[0] - counts[-1] == fwd - 2 * len(layers), (counts, fwd)


def test_program_identity_and_config():
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry("t2t")
    batch = T.host_batch("t2t", g)
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    arr = TS.pad_bins_for_micro(arrays, 2, pad_id=248044)
    fac = ctx["factory"]
    sig = TS.host_batch_signature(arr)
    base = fac.train_step(sig, arr.keys(), n_micro=2)
    assert fac.train_step(sig, arr.keys(), n_micro=2, stash=0) is base
    assert fac.train_step(sig, arr.keys(), n_micro=2, stash=-1) is not base
    assert fac.train_step(sig, arr.keys(), n_micro=2, stash=2) is fac.train_step(sig, arr.keys(), n_micro=2, stash=-1)
    single = fac.train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=1)
    assert fac.train_step(TS.host_batch_signature(arrays), arrays.keys(), n_micro=1, stash=-1) is single
    assert "gradcache_stash" not in MT.TrainModelConfig().to_json()
    assert MT.TrainModelConfig(gradcache_stash=-1).to_json()["gradcache_stash"] == -1
    with pytest.raises(ValueError):
        MT.TrainModelConfig(gradcache_stash=-2)
