"""CPU tests of ``openembed.fsdp.llm_forward_fsdp`` (step 2 of the FSDP plan): the LLM of
one shard with the decoder stack split over 4 host devices, against the whole-copy path of the train step
(``openembed.train_step.StepFactory._llm_all``: frozen tree and LoRA replicated, ``OpenEmbedQwen35LLM`` under ``shard_map``).

Pinned (float64, the tiny Qwen3.5 config of the train-step tests with every leaf split that can be):
  * embeddings equal to rounding: text and image geometries, with LoRA and without
  * the LoRA gradient of <ct, E> equal to rounding, and it comes back split like the LoRA leaves
  * the production dtypes (bf16 base and activations, float32 LoRA): the image geometry's embeddings equal
  * no gathered weight is a residual of the backward (jax's saved_residuals of the shard_map'd loss), while the
    same check of a stack without remat does find them (the check can fail)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))

_CODE = textwrap.dedent("""
    import os, sys, json
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
    sys.path[:0] = [{src!r}, {conv!r}, {tests!r}]
    import jax
    jax.config.update("jax_enable_x64", True)
    import numpy as np, jax.numpy as jnp
    from jax.experimental.shard_map import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from jax._src.ad_checkpoint import saved_residuals
    import test_train_step as T
    from openembed import fsdp as F, model_tpu as MT, train_step as TS

    def f64(t):
        return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                      or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)

    N = 4
    mesh = TS.make_mesh(jax.devices()[:N])
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float64, mesh=mesh)
    fac, llm = ctx["factory"], ctx["factory"].llm
    frozen_host = f64(ctx["frozen_host"])
    lora_host = f64(T._perturbed_state(ctx).trainable["lora"])        # LoRA-B non-zero: A and B both get gradients
    fz_specs = F.tree_specs(frozen_host["llm"], N, min_elements=1)    # split every leaf that can be
    lo_specs = F.tree_specs(lora_host, N, min_elements=1)
    count = lambda s: sum(F.spec_axis(x) is not None for x in jax.tree_util.tree_leaves(s))
    out = dict(split_frozen=count(fz_specs), leaves_frozen=len(jax.tree_util.tree_leaves(fz_specs)),
               split_lora=count(lo_specs), leaves_lora=len(jax.tree_util.tree_leaves(lo_specs)))
    fz_rep = TS.replicate_tree(frozen_host, mesh)
    lo_rep = TS.replicate_tree(lora_host, mesh)
    fz_split = F.place(frozen_host["llm"], mesh, fz_specs)
    lo_split = F.place(lora_host, mesh, lo_specs)
    data = P("data")

    # without adapters: a model built with LoRA rank 0 (a rank-4 model has lora_A / lora_B leaves in every layer)
    fac0 = T.make_ctx(lora_rank=0, dtype=jnp.float64, mesh=mesh)["factory"]

    def fsdp_all(fz, lo, ids, seg, pos, dpos, vti, feats, module=llm):
        with_v = feats is not None

        def body(fz_, lo_, ids_, seg_, pos_, dpos_, vti_, *f_):
            emb, _, tok_ok, _ = F.llm_forward_fsdp(module, fz_, lo_, fz_specs, lo_specs, ids_[0], seg_[0], pos_[0],
                                                   dpos_[0], f_[0][0] if with_v else None, vti_[0] if with_v else None)
            return emb[None], tok_ok[None]
        extra = (feats,) if with_v else ()
        fn = shard_map(body, mesh=mesh, in_specs=(fz_specs, lo_specs if lo is not None else P()) + (data,) * 5
                       + (data,) * len(extra), out_specs=(data, data), check_rep=False)
        emb, tok = fn(fz, lo, ids, seg, pos, dpos, vti, *extra)
        return emb.reshape(-1, emb.shape[-1]), tok

    rel = lambda a, b: float(np.abs(np.asarray(a) - np.asarray(b)).max() / max(np.abs(np.asarray(b)).max(), 1e-300))
    rng = np.random.default_rng(0)
    for kind in ("t2t", "it2t"):
        g = T.geometry(kind, n_shards=N)
        arrays, _ = MT.prepare_host_batch(T.host_batch(kind, g), g, vision_config=ctx["qcfg"].vision_config)
        dev = TS.put_host_batch(arrays, mesh)
        nb = TS._n_buckets(set(arrays))
        feats = fac._vision_all(fz_rep, dev, nb, ctx["mc"].vision_precision) if nb else None
        args = (dev["input_ids"], dev["segment_ids"], dev["position_ids"], dev["doc_pos"], dev["vision_token_index"])
        rec = {{}}
        for with_lora, f_ in ((True, fac), (False, fac0)):
            e_ref, ok_ref, _ = jax.jit(lambda fz, lo: f_._llm_all(fz["llm"], lo, *args, feats))(
                fz_rep, lo_rep if with_lora else None)
            e_fs, ok_fs = jax.jit(lambda fz, lo: fsdp_all(fz, lo, *args, feats, module=f_.llm))(
                fz_split, lo_split if with_lora else None)
            rec["emb_rel" + ("" if with_lora else "_nolora")] = rel(e_fs, e_ref)
            rec["tok_ok" + ("" if with_lora else "_nolora")] = bool(np.all(np.asarray(ok_fs)) and np.all(np.asarray(ok_ref)))
            if with_lora:
                e_lora = e_ref
        rec["lora_changes_emb"] = rel(e_lora, e_ref) > 1e-6           # the two comparisons are of different models
        ct = jax.device_put(rng.standard_normal(e_ref.shape), NamedSharding(mesh, P()))
        g_ref = jax.jit(jax.grad(lambda lo: jnp.sum(fac._llm_all(fz_rep["llm"], lo, *args, feats)[0] * ct)))(lo_rep)
        g_fs = jax.jit(jax.grad(lambda lo: jnp.sum(fsdp_all(fz_split, lo, *args, feats)[0] * ct)))(lo_split)
        lr, lf = jax.tree_util.tree_leaves(g_ref), jax.tree_util.tree_leaves(g_fs)
        rec["grad_rel"] = max(rel(a, b) for a, b in zip(lf, lr))
        rec["grad_nonzero"] = all(float(np.abs(np.asarray(b)).max()) > 0 for b in lr)
        rec["grad_split_like_lora"] = all(a.sharding.is_equivalent_to(NamedSharding(mesh, s), a.ndim)
                                          for a, s in zip(lf, jax.tree_util.tree_leaves(lo_specs)))
        out[kind] = rec

    # the production dtypes: bf16 frozen base (the trainer's dtype policy) and activations, float32 LoRA; the split
    # specs depend on shapes only, so they are the float64 trees' specs
    from openembed import state as ST
    ctx_b = T.make_ctx(lora_rank=4, mesh=mesh)
    fac_b = ctx_b["factory"]
    fz_bh = ST.frozen_dtype_policy(ctx_b["frozen_host"])
    lo_bh = T._perturbed_state(ctx_b).trainable["lora"]
    g = T.geometry("it2t", n_shards=N)
    arrays, _ = MT.prepare_host_batch(T.host_batch("it2t", g), g, vision_config=ctx_b["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, mesh)
    fzr_b = TS.replicate_tree(fz_bh, mesh)
    feats = fac_b._vision_all(fzr_b, dev, TS._n_buckets(set(arrays)), ctx_b["mc"].vision_precision)
    args = (dev["input_ids"], dev["segment_ids"], dev["position_ids"], dev["doc_pos"], dev["vision_token_index"])
    e_ref = jax.jit(lambda fz, lo: fac_b._llm_all(fz["llm"], lo, *args, feats))(fzr_b, TS.replicate_tree(lo_bh, mesh))[0]
    e_fs = jax.jit(lambda fz, lo: fsdp_all(fz, lo, *args, feats, module=fac_b.llm))(
        F.place(fz_bh["llm"], mesh, fz_specs), F.place(lo_bh, mesh, lo_specs))[0]
    out["bf16_dtypes"] = sorted({{str(x.dtype) for x in jax.tree_util.tree_leaves(fz_bh["llm"])}})
    out["bf16_emb_rel"] = rel(e_fs, e_ref)

    # residuals of the backward: saved_residuals of the shard_map'd loss (a per-chip residual keeps its trailing dims;
    # vmap is no way round: the GDN's optimization_barrier has no batching rule)
    g = T.geometry("t2t", n_shards=N)
    arrays, _ = MT.prepare_host_batch(T.host_batch("t2t", g), g, vision_config=ctx["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, mesh)
    ct_chip = jax.device_put(rng.standard_normal((N, arrays["doc_pos"].shape[1], ctx["qcfg"].text_config.hidden_size)),
                             NamedSharding(mesh, data))
    full = set()
    for (p, x), s in zip(jax.tree_util.tree_flatten_with_path(frozen_host["llm"]["blocks"])[0],
                         jax.tree_util.tree_leaves(fz_specs["blocks"])):
        if F.spec_axis(s) is not None and x.ndim >= 3:
            full.add(tuple(x.shape[1:]))                  # one layer's gathered weight

    def gathered_residuals(module):
        def body(fz_, lo_, ids_, seg_, pos_, dpos_):
            return F.llm_forward_fsdp(module, fz_, lo_, fz_specs, lo_specs, ids_[0], seg_[0], pos_[0], dpos_[0])[0][None]

        def loss(lo):
            e = shard_map(body, mesh=mesh, in_specs=(fz_specs, lo_specs) + (data,) * 4, out_specs=data,
                          check_rep=False)(fz_split, lo, dev["input_ids"], dev["segment_ids"], dev["position_ids"],
                                           dev["doc_pos"])
            return jnp.sum(e * ct_chip)
        # only what the forward COMPUTES and keeps ("output of ..."): the frozen blocks themselves are listed too
        # ("from a constant", global shape [n_super, whole layer]) but they are the parameters, not a second copy
        res = saved_residuals(loss, lo_split)
        return sorted({{str(a.shape) for a, src in res if src.startswith("output of")
                        and any(tuple(a.shape[-len(f):]) == f for f in full)}})
    out["full_shapes"] = sorted(str(f) for f in full)
    out["gathered_in_residuals"] = gathered_residuals(llm)
    q_noremat = ctx["qcfg"].replace(text=dict(remat=False))
    out["gathered_in_residuals_without_remat"] = gathered_residuals(MT.OpenEmbedQwen35LLM(q_noremat, scan_layers=True,
                                                                                     dtype=jnp.float64))
    print("RESULT" + json.dumps(out))
""")


def test_fsdp_llm_forward_and_gradient_match_the_whole_copy():
    code = _CODE.format(src=os.path.join(_REPO, "src"), conv=os.path.join(_REPO, "conversion"), tests=_HERE)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    # nearly everything is split at min_elements 1 (what stays whole: the leaves with no axis divisible by 4)
    assert out["split_frozen"] >= 0.8 * out["leaves_frozen"] and out["split_lora"] >= 0.8 * out["leaves_lora"], out
    for kind in ("t2t", "it2t"):
        rec = out[kind]
        assert rec["tok_ok"] and rec["tok_ok_nolora"], (kind, rec)
        assert rec["emb_rel"] <= 1e-12 and rec["emb_rel_nolora"] <= 1e-12, (kind, rec)
        assert rec["lora_changes_emb"], (kind, rec)
        assert rec["grad_nonzero"] and rec["grad_rel"] <= 1e-9, (kind, rec)
        assert rec["grad_split_like_lora"], (kind, rec)
    assert "bfloat16" in out["bf16_dtypes"] and out["bf16_emb_rel"] <= 1e-6, out   # gathering bf16 is exact
    assert out["full_shapes"], out
    assert out["gathered_in_residuals"] == [], out                   # the gather is inside each layer's checkpoint
    assert out["gathered_in_residuals_without_remat"], out           # without remat they are residuals: the check bites
