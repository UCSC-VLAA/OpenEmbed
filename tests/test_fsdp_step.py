"""CPU tests of the train step under FSDP (``StepFactory.fsdp``; step 3 of the FSDP plan)
on 4 host devices, against the whole-copy factory of the same setup.

Pinned:
  * float64: the step's gradients (``StepFactory.grads``: single pass; GradCache 2 / 3 micro-batches) and loss equal
    to rounding, text and image geometries; the LoRA gradients come back split; with adapters in the vision tower as
    well (the tower and its adapters stay whole, their gradient too)
  * the layout of the state: LoRA blocks and both AdamW moments split, the tower's adapters, the logit scale and the
    counters whole; the GradCache stash is refused under FSDP; the program key changes only when FSDP is on
  * multislice (8 host devices as 2 slices x 4 chips, ``make_mesh(n_slices=2)``): the 2-D FSDP factory's gradients
    equal the 1-D whole-copy factory's in float64, the tower's adapters (summed over both axes) included; the split
    is inside a slice
  * the production dtypes (bf16 activations, float32 LoRA and AdamW): three jitted train steps in a row match the
    whole-copy run, the new state stays split as it was placed, and the later steps reuse the first one's program
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))

_HEAD = """
    import os, sys, json, dataclasses
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    sys.path[:0] = [{src!r}, {conv!r}, {tests!r}]
    import jax
"""

_GRADS = textwrap.dedent(_HEAD + """
    jax.config.update("jax_enable_x64", True)
    import numpy as np, jax.numpy as jnp
    from jax.sharding import NamedSharding
    import test_train_step as T
    import test_vision_lora_step as V
    from openembed import fsdp as F, model_tpu as MT, train_step as TS, state as ST

    def f64(t):
        return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                      or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
    assert jax.device_count() == 4
    rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max()
                             / max(np.abs(np.asarray(b, np.float64)).max(), 1e-300))

    def compare(ctx, kinds, micros):
        fac = ctx["factory"]
        fac_fs = dataclasses.replace(fac, fsdp=True, fsdp_min_elements=1)
        mesh = fac.mesh
        frozen = f64(ctx["frozen_host"])
        tr = f64(ctx["state"].trainable)
        state = ST.OpenEmbedTrainState(step=ctx["state"].step, trainable=tr, opt_state=None, hparams=ctx["state"].hparams)
        prec = ctx["mc"].vision_precision
        res = {{}}
        for kind in kinds:
            g = T.geometry(kind, n_shards=4)
            arrays0, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
            nb = TS._n_buckets(set(arrays0))
            for n_micro in micros:
                arrays = TS.pad_bins_for_micro(arrays0, n_micro, pad_id=248044) if n_micro > 1 else arrays0
                dev = TS.put_host_batch(arrays, mesh)
                run = lambda f_, st, fz: jax.jit(lambda s_, z_, b_: f_.grads(s_, z_, b_, nb, prec, n_micro))(st, fz, dev)
                m1, ok1, n1, g1 = run(fac, TS.replicate_tree(state, mesh), TS.replicate_tree(frozen, mesh))
                m2, ok2, n2, g2 = run(fac_fs, fac_fs.place(state), fac_fs.place(frozen))
                l1, l2 = jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2)
                specs = jax.tree_util.tree_leaves(fac_fs.specs(state.trainable))
                res[f"{{kind}}{{n_micro}}"] = dict(
                    ok=bool(ok1) and bool(ok2) and int(n1) == int(n2),
                    loss_rel=rel(m2["loss"], m1["loss"]), grad_rel=max(rel(b, a) for a, b in zip(l1, l2)),
                    nonzero=sum(float(np.abs(np.asarray(a)).max()) > 0 for a in l1), leaves=len(l1),
                    split=sum(F.spec_axis(s) is not None for s in specs),
                    laid_out=all(b.sharding.is_equivalent_to(NamedSharding(mesh, s), b.ndim) for b, s in zip(l2, specs)))
        return res, fac, fac_fs, state, frozen

    out = {{}}
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float64, mesh=TS.make_mesh(jax.devices()))
    ctx["state"] = T._perturbed_state(ctx)                           # LoRA-B non-zero: A and B both get gradients
    out["llm"], fac, fac_fs, state, frozen = compare(ctx, ("t2t", "it2t"), (1, 2, 3))
    vctx = V.make_ctx(dtype=jnp.float64)                              # adapters in the tower too (every lora_B non-zero)
    out["vision"], _, vfac_fs, vstate, _ = compare(vctx, ("it2t",), (1, 2))

    # the state's layout with the optimizer: LoRA blocks and both moments split, the rest whole
    tx = vctx["tx"]
    full = ST.OpenEmbedTrainState(step=vstate.step, trainable=vstate.trainable, opt_state=tx.init(vstate.trainable),
                             hparams=vstate.hparams)
    paths = [(F.path_names(p), F.spec_axis(s) is not None) for (p, _), s in
             zip(jax.tree_util.tree_flatten_with_path(full)[0], jax.tree_util.tree_leaves(vfac_fs.specs(full)))]
    out["layout"] = dict(
        lora_blocks_split=all(sp for n, sp in paths if "blocks" in n and "visual" not in n and n[0] == "trainable"),
        moments_split=sum(sp for n, sp in paths if ("mu" in n or "nu" in n) and "blocks" in n and "visual" not in n),
        moments_blocks=sum(1 for n, sp in paths if ("mu" in n or "nu" in n) and "blocks" in n and "visual" not in n),
        tower_whole=not any(sp for n, sp in paths if "visual" in n),
        scalars_whole=not any(sp for n, sp in paths if "log_logit_scale" in n or "count" in n or n[0] in ("step", "hparams")))

    # the stash is refused; the program key changes only with FSDP on
    g = T.geometry("t2t", n_shards=4)
    arrays = TS.pad_bins_for_micro(MT.prepare_host_batch(T.host_batch("t2t", g), g,
                                                         vision_config=ctx["qcfg"].vision_config)[0], 2, pad_id=248044)
    try:
        jax.jit(lambda s_, z_, b_: fac_fs.grads(s_, z_, b_, 0, "f32", 2, stash=-1)).lower(
            fac_fs.place(state), fac_fs.place(frozen), TS.put_host_batch(arrays, fac_fs.mesh))
        out["stash_refused"] = False
    except NotImplementedError as e:
        out["stash_refused"] = "stash" in str(e)
    sig = TS.host_batch_signature(arrays)
    out["key_off"] = repr(fac.program_key(sig, 2, None, 0)[1:])
    out["key_on"] = repr(fac_fs.program_key(sig, 2, None, 0)[1:])
    print("RESULT" + json.dumps(out))
""")

_STEPS = textwrap.dedent(_HEAD + """
    import numpy as np, jax.numpy as jnp
    from jax.sharding import NamedSharding
    import test_train_step as T
    from openembed import fsdp as F, model_tpu as MT, train_step as TS

    mesh = TS.make_mesh(jax.devices())
    ctx = T.make_ctx(lora_rank=4, mesh=mesh)                          # bf16 activations, float32 LoRA and AdamW
    fac = ctx["factory"]
    fac_fs = dataclasses.replace(fac, fsdp=True, fsdp_min_elements=1)
    state0 = T._perturbed_state(ctx)
    out = {{}}
    for kind in ("t2t", "it2t"):
        g = T.geometry(kind, n_shards=4)
        arrays0, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
        for n_micro in (1, 2):
            arrays = TS.pad_bins_for_micro(arrays0, n_micro, pad_id=248044) if n_micro > 1 else arrays0
            sig, keys = TS.host_batch_signature(arrays), arrays.keys()
            runs = {{}}
            for name, f_, put in (("whole", fac, lambda t: TS.replicate_tree(t, mesh)), ("fsdp", fac_fs, fac_fs.place)):
                fn = f_.train_step(sig, keys, n_micro=n_micro)
                st, frozen = put(state0), put(ctx["frozen_host"])
                ms = []
                for _ in range(3):          # step 0 runs at learning rate 0 (warmup from 0): two real updates
                    st, m = fn(st, frozen, TS.put_host_batch(arrays, mesh))
                    ms.append(TS.metrics_to_host(m))
                cache = getattr(fn, "_cache_size", None)
                runs[name] = (st, ms, cache() if cache else -1)
            (sw, mw, _), (sf, mf, cf) = runs["whole"], runs["fsdp"]
            lw = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(sw.trainable)])
            lf = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(sf.trainable)])
            l0 = np.concatenate([np.asarray(x, np.float64).ravel() for x in jax.tree_util.tree_leaves(state0.trainable)])
            specs = fac_fs.specs(sf)
            out[f"{{kind}}{{n_micro}}"] = dict(
                loss=[m["loss"] for m in mw], loss_fsdp=[m["loss"] for m in mf],
                gnorm=[m["grad_norm"] for m in mw], gnorm_fsdp=[m["grad_norm"] for m in mf],
                state_cos=float(lw @ lf / (np.linalg.norm(lw) * np.linalg.norm(lf))),
                state_norm_rel=float(abs(np.linalg.norm(lf) - np.linalg.norm(lw)) / np.linalg.norm(lw)),
                state_split=all(x.sharding.is_equivalent_to(NamedSharding(mesh, s), x.ndim) for x, s in
                                zip(jax.tree_util.tree_leaves(sf), jax.tree_util.tree_leaves(specs))),
                n_split=sum(F.spec_axis(s) is not None for s in jax.tree_util.tree_leaves(specs)),
                moved=float(np.linalg.norm(lf - l0) / np.linalg.norm(l0)),
                programs=cf, finite=all(m["grads_finite"] for m in mf))
    print("RESULT" + json.dumps(out))
""")


def _run(code):
    code = code.format(src=os.path.join(_REPO, "src"), conv=os.path.join(_REPO, "conversion"), tests=_HERE)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=2400)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    return json.loads(line[0][6:])


def test_fsdp_gradients_equal_the_whole_copy_in_float64():
    out = _run(_GRADS)
    for group, n_cases in (("llm", 6), ("vision", 2)):
        assert len(out[group]) == n_cases, out[group]
        for case, r in out[group].items():
            assert r["ok"], (group, case, r)
            assert r["loss_rel"] <= 1e-12 and r["grad_rel"] <= 1e-9, (group, case, r)
            assert r["nonzero"] == r["leaves"] and r["split"] > 0 and r["laid_out"], (group, case, r)
    lay = out["layout"]
    assert lay["lora_blocks_split"] and lay["tower_whole"] and lay["scalars_whole"], lay
    assert lay["moments_blocks"] > 0 and lay["moments_split"] == lay["moments_blocks"], lay
    assert out["stash_refused"], out
    assert "fsdp" not in out["key_off"] and "('fsdp', 4, 1)" in out["key_on"], (out["key_off"], out["key_on"])


def test_fsdp_train_steps_match_and_keep_the_state_split():
    out = _run(_STEPS)
    assert len(out) == 4, out
    for case, r in out.items():
        assert r["finite"] and r["state_split"] and r["n_split"] > 0, (case, r)
        for a, b in zip(r["loss_fsdp"], r["loss"]):
            assert abs(a - b) <= 1e-5 * max(1.0, abs(b)), (case, r)
        for a, b in zip(r["gnorm_fsdp"], r["gnorm"]):
            assert abs(a - b) <= 2e-4 * max(b, 1e-9), (case, r)
        assert r["moved"] > 1e-3 and r["loss"][2] != r["loss"][0], (case, r)     # the updates did move the state
        assert r["state_cos"] >= 0.9999999 and r["state_norm_rel"] <= 1e-5, (case, r)
        assert r["programs"] in (1, -1), (case, r)              # the second step reused the first one's program


_MESH2D = textwrap.dedent(_HEAD.replace("device_count=4", "device_count=8") + """
    jax.config.update("jax_enable_x64", True)
    import numpy as np, jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    import test_train_step as T
    import test_vision_lora_step as V
    from openembed import fsdp as F, model_tpu as MT, train_step as TS, state as ST

    def f64(t):
        return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                      or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
    rel = lambda a, b: float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max()
                             / max(np.abs(np.asarray(b, np.float64)).max(), 1e-300))
    devs = jax.devices()
    mesh1, mesh2 = TS.make_mesh(devs), TS.make_mesh(devs, n_slices=2)
    out = dict(axes=list(mesh2.axis_names), shape=dict(mesh2.shape),
               order=[d.id for d in mesh2.devices.reshape(-1)] == [d.id for d in devs],
               batch_spec=str(TS.batch_spec(mesh2)), batch_spec_1d=str(TS.batch_spec(mesh1)))
    res = {{}}
    for label, ctx in (("llm", T.make_ctx(lora_rank=4, dtype=jnp.float64, mesh=mesh1)),
                       ("vision", V.make_ctx(dtype=jnp.float64))):
        if label == "llm":
            ctx["state"] = T._perturbed_state(ctx)
        fac = dataclasses.replace(ctx["factory"], mesh=mesh1)
        fac2 = dataclasses.replace(ctx["factory"], mesh=mesh2, fsdp=True, fsdp_min_elements=1)
        frozen = f64(ctx["frozen_host"])
        state = ST.OpenEmbedTrainState(step=ctx["state"].step, trainable=f64(ctx["state"].trainable), opt_state=None,
                                  hparams=ctx["state"].hparams)
        prec = ctx["mc"].vision_precision
        for kind in (("t2t", "it2t") if label == "llm" else ("it2t",)):
            g = T.geometry(kind, n_shards=8)
            arrays0, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
            nb = TS._n_buckets(set(arrays0))
            for n_micro in (1, 2):
                arrays = TS.pad_bins_for_micro(arrays0, n_micro, pad_id=248044) if n_micro > 1 else arrays0
                go = lambda f_, st, fz, m_: jax.jit(lambda s_, z_, b_: f_.grads(s_, z_, b_, nb, prec, n_micro))(
                    st, fz, TS.put_host_batch(arrays, m_))
                m1, ok1, _, g1 = go(fac, TS.replicate_tree(state, mesh1), TS.replicate_tree(frozen, mesh1), mesh1)
                m2, ok2, _, g2 = go(fac2, fac2.place(state), fac2.place(frozen), mesh2)
                l1, l2 = jax.tree_util.tree_leaves(g1), jax.tree_util.tree_leaves(g2)
                specs = jax.tree_util.tree_leaves(fac2.specs(state.trainable))
                split = [(a, s) for a, s in zip(l2, specs) if F.spec_axis(s) is not None]
                res[f"{{label}}_{{kind}}{{n_micro}}"] = dict(
                    ok=bool(ok1) and bool(ok2), loss_rel=rel(m2["loss"], m1["loss"]),
                    grad_rel=max(rel(b, a) for a, b in zip(l1, l2)),
                    nonzero=sum(float(np.abs(np.asarray(a)).max()) > 0 for a in l1), leaves=len(l1), split=len(split),
                    # inside a slice: 4 blocks, each held by the 2 chips at the same place in both slices
                    blocks_per_slice=sorted({{len({{tuple(sh.index) for sh in a.addressable_shards}}) for a, _ in split}}),
                    laid_out=all(a.sharding.is_equivalent_to(NamedSharding(mesh2, s), a.ndim) for a, s in zip(l2, specs)))
    out["grads"] = res
    print("RESULT" + json.dumps(out))
""")


def test_fsdp_on_the_2d_multislice_mesh_equals_the_1d_whole_copy():
    out = _run(_MESH2D)
    assert out["axes"] == ["slice", "data"] and out["shape"] == {"slice": 2, "data": 4} and out["order"], out
    assert out["batch_spec"] == "PartitionSpec(('slice', 'data'),)" and out["batch_spec_1d"] == "PartitionSpec('data',)"
    assert len(out["grads"]) == 6, out["grads"]
    for case, r in out["grads"].items():
        assert r["ok"] and r["loss_rel"] <= 1e-12 and r["grad_rel"] <= 1e-9, (case, r)
        assert r["nonzero"] == r["leaves"] and r["split"] > 0 and r["laid_out"], (case, r)
        assert r["blocks_per_slice"] == [4], (case, r)
