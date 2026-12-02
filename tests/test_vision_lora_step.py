"""CPU tests for the train step with LoRA in the vision tower (train_step.StepFactory, vision_lora_rank > 0).

Pinned:
  * float64: the step's gradients (single pass; GradCache unstashed, partly stashed, fully stashed) equal the gradient
    of ONE differentiable program that runs tower -> LLM -> loss in a piece, for the LLM's adapters, the tower's and
    the logit scale
  * a step without images gives the tower's adapters exactly zero
  * with a frozen tower the gradient tree is the LLM's alone (the programs of every run so far)
  * one optimizer step moves the tower's adapters and keeps the state's structure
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

from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import state as ST  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402

VRANK = 4


def make_ctx(dtype=jnp.float32, vision_lora_rank=VRANK, seed=5, b_scale=0.05, vision_lora_blocks=0, keep_mid=True):
    """test_train_step.make_ctx with adapters in the vision tower; every lora_B non-zero (a trained adapter).
    ``vision_lora_blocks`` = n: adapters in the last n blocks only (the tiny tower has 2); ``keep_mid``: the forward
    keeps the activations that enter the first adapted block."""
    from models.configuration_qwen3_5 import Qwen35Config
    base = Qwen35Config.from_dict(T.TINY_REAL)
    mc = MT.TrainModelConfig(attention_impl="xla_sdpa", gdn_chunk_size=4, lora_rank=4, lora_alpha=4.0,
                             vision_precision="f32", vision_group=2, vision_lora_rank=vision_lora_rank,
                             vision_lora_alpha=2.0 * vision_lora_rank, vision_lora_group=1,
                             vision_lora_blocks=vision_lora_blocks, vision_lora_keep_mid=keep_mid)
    qcfg = MT.training_qwen35_config(base, mc)
    params = T.base_params()
    llm = MT.stack_superblocks({k: v for k, v in params.items() if k != "visual"}, qcfg.text_config)
    frozen_host = {"llm": llm, "visual": params["visual"]}
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(1), scan_layers=True)
    if vision_lora_rank:
        lora = dict(lora, visual=LO.init_vision_lora_params(qcfg.vision_config, jax.random.PRNGKey(2),
                                                            rank=vision_lora_rank, alpha=mc.vision_lora_alpha or
                                                            vision_lora_rank, init_scale=0.2,
                                                            last_blocks=vision_lora_blocks))
    rng = np.random.default_rng(seed)

    def one(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        x = np.asarray(x)
        return (rng.standard_normal(x.shape) * b_scale).astype(x.dtype) if name.endswith("lora_B") else x
    lora = jax.tree_util.tree_map_with_path(one, lora)
    ocfg = ST.OptimConfig(peak_lr=5e-2, warmup_frac=0.0, total_steps=50, weight_decay=0.0)
    tx = ST.make_optimizer(ocfg)
    state = ST.init_train_state(lora, ocfg, tx)
    mesh = TS.make_mesh()
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=T.LOSS, ocfg=ocfg, tx=tx, mesh=mesh, compute_dtype=dtype)
    return dict(qcfg=qcfg, mc=mc, params=params, frozen_host=frozen_host, state=state, tx=tx, ocfg=ocfg, mesh=mesh,
                factory=factory)


def grads(ctx, arrays, n_micro, state, precision, stash=0):
    fac = ctx["factory"]
    n_buckets = TS._n_buckets(set(arrays.keys()))

    @jax.jit
    def fn(st, frozen, batch):
        if n_micro == 1:
            return fac._grads_single_pass(st, frozen, batch, n_buckets, precision)
        return fac._grads_gradcache(st, frozen, batch, n_buckets, precision, n_micro, stash=stash)

    m, tok_ok, ntok, g = fn(TS.replicate_tree(state, ctx["mesh"]), TS.replicate_tree(ctx["frozen_host"], ctx["mesh"]),
                            TS.put_host_batch(arrays, ctx["mesh"]))
    return TS.metrics_to_host(m), bool(tok_ok), int(ntok), jax.tree_util.tree_map(np.asarray, g)


def reference_grads(ctx, arrays, state, precision):
    """tower -> LLM -> loss as ONE differentiable function of the trainable tree (one device, nothing cut)."""
    fac = ctx["factory"]
    vc = ctx["qcfg"].vision_config
    n_buckets = TS._n_buckets(set(arrays.keys()))
    batch = {k: jnp.asarray(v) for k, v in arrays.items()}
    frozen = jax.tree_util.tree_map(jnp.asarray, ctx["frozen_host"])
    assert batch["input_ids"].shape[0] == 1, "one device"

    def loss_fn(tr):
        lora_llm = {k: v for k, v in tr["lora"].items() if k != "visual"}
        feats = None
        if n_buckets:
            buckets = [{k: batch[MT.vision_slot_key(b, k)][0] for k in MT.VISION_SLOT_FIELDS} for b in range(n_buckets)]
            feats = MT.vision_features_for_shard(LO.merge_trees(frozen["visual"], tr["lora"]["visual"]), buckets,
                                                 vision_config=vc, precision=precision, patch_norm="lut", group=2,
                                                 lora_scale=ctx["mc"].vision_lora_scale)
        emb, _, _, _ = fac.llm.apply({"params": LO.merge_trees(frozen["llm"], lora_llm)}, batch["input_ids"][0],
                                     batch["segment_ids"][0], batch["position_ids"][0], batch["doc_pos"][0], feats,
                                     batch["vision_token_index"][0] if n_buckets else None)
        loss, m = fac._loss(emb, batch, tr["log_logit_scale"])
        return loss

    loss, g = jax.value_and_grad(loss_fn)(jax.tree_util.tree_map(jnp.asarray, state.trainable))
    return float(loss), jax.tree_util.tree_map(np.asarray, g)


def test_gradients_equal_one_differentiable_program_float64():
    """Subprocess: x64 is global."""
    code = textwrap.dedent(f"""
        import sys, json
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}, {os.path.join(_REPO, 'conversion')!r}, {_HERE!r}]
        import jax
        jax.config.update("jax_enable_x64", True)
        import numpy as np, jax.numpy as jnp
        import test_train_step as T
        import test_vision_lora_step as V
        from openembed import model_tpu as MT, train_step as TS, state as ST, lora as LO

        def f64(t):
            return jax.tree_util.tree_map(lambda x: np.asarray(x, np.float64) if np.asarray(x).dtype.kind == "f"
                                          or np.asarray(x).dtype.name == "bfloat16" else np.asarray(x), t)
        out = {{}}
        # all blocks adapted; then the last block only, with and without the kept activations
        for tag, blocks, keep, kinds, variants in (
                ("", 0, True, ("it2t", "t2t"), ((1, 0), (2, 0), (2, 1), (2, -1), (3, 1))),
                ("last1_keep/", 1, True, ("it2t",), ((1, 0), (2, 0), (2, 1))),
                ("last1_again/", 1, False, ("it2t",), ((1, 0), (2, 1)))):
          ctx = V.make_ctx(dtype=jnp.float64, vision_lora_blocks=blocks, keep_mid=keep)
          assert ctx["factory"].vision_mid_block == (1 if blocks and keep else None)
          ctx["frozen_host"] = f64(ctx["frozen_host"])
          st = ctx["state"]
          assert sorted(st.trainable["lora"]["visual"]) == (["1"] if blocks else ["0", "1"])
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
    assert len(out) == 15, sorted(out)
    for k, v in out.items():
        assert v["ok"] and v["dtype"] == "float64", (k, v)
        assert v["loss_rel"] <= 1e-12 and v["scale_rel"] <= 1e-9 and v["llm_rel"] <= 1e-9, (k, v)
        if "it2t" in k:
            assert v["vis_max"] > 1e-6 and v["vis_abs"] <= 1e-9 * v["vis_max"], (k, v)
        else:                                       # no image in the step: exactly zero for the tower's adapters
            assert v["vis_max"] == 0.0 and v["vis_abs"] == 0.0, (k, v)


def test_frozen_tower_has_the_gradient_tree_it_always_had():
    ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    assert ctx["factory"].vision_lora_scale == 0.0
    lo, vis = ctx["factory"].split_lora(ctx["state"].trainable["lora"])
    assert vis is None and lo is ctx["state"].trainable["lora"]
    g = T.geometry("it2t")
    arrays, _ = MT.prepare_host_batch(T.host_batch("it2t", g), g, vision_config=ctx["qcfg"].vision_config)
    state = T._perturbed_state(ctx)
    for n_micro in (1, 2):
        arr = TS.pad_bins_for_micro(arrays, n_micro, pad_id=248044) if n_micro > 1 else arrays
        _, ok, _, got = grads(ctx, arr, n_micro, state, "f32")
        assert ok and sorted(got["lora"]) == ["blocks"]
    _, m, _, _ = T.run_step(ctx, g, T.host_batch("it2t", g))
    assert not [k for k in m if "vision_lora" in k], sorted(m)


def two_steps(ctx, kind):
    """Two optimizer steps on one batch (the schedule's first step has learning rate 0: warm-up from 0)."""
    g = T.geometry(kind)
    batch = T.host_batch(kind, g)
    st, m, _, _ = T.run_step(ctx, g, batch)
    st = jax.tree_util.tree_map(np.asarray, st)
    st, m, _, _ = T.run_step(ctx, g, batch, state=st)
    return jax.tree_util.tree_map(np.asarray, st.trainable), m


def test_optimizer_steps_move_the_towers_adapters():
    ctx = make_ctx(dtype=jnp.float32)
    before = jax.tree_util.tree_map(np.asarray, ctx["state"].trainable)
    after, m = two_steps(ctx, "it2t")
    assert jax.tree_util.tree_structure(after) == jax.tree_util.tree_structure(before)
    assert np.isfinite(m["loss"]) and bool(m["grads_finite"]) and m["lr"] > 0
    moved = [float(np.abs(a - b).max()) for (p, a), (_, b) in zip(LO.tree_paths(after["lora"]["visual"]),
                                                                   LO.tree_paths(before["lora"]["visual"]))]
    assert len(moved) == 2 * 4 * 2 and min(moved) > 0
    # the step reports the tower's adapters on their own
    assert float(m["grad_norm_vision_lora"]) > 0 and float(m["vision_lora_update_norm"]) > 0
    assert 0 < float(m["vision_lora_update_ratio"]) < 1 and float(m["vision_lora_param_norm"]) > 0
    # text steps leave them where they are (their gradient is zero, and Adam's update of a zero moment is zero),
    # while the LLM's adapters move
    ctx2 = make_ctx(dtype=jnp.float32)
    a2, m2 = two_steps(ctx2, "t2t")
    assert m2["lr"] > 0 and float(m2["grad_norm_vision_lora"]) == 0.0 and float(m2["vision_lora_update_norm"]) == 0.0
    assert all(np.array_equal(a, b) for (p, a), (_, b) in zip(LO.tree_paths(a2["lora"]["visual"]),
                                                               LO.tree_paths(before["lora"]["visual"])))
    assert any(not np.array_equal(a, b) for (p, a), (_, b) in zip(LO.tree_paths(a2["lora"]["blocks"]),
                                                                   LO.tree_paths(before["lora"]["blocks"])))


def test_a_run_with_tower_adapters_starts_from_a_run_without(tmp_path):
    """--init_from for round 2 with adapters in the tower on top of round 1 without: the LLM's adapters and the logit
    scale are the source's, the tower's adapters are the new run's fresh ones; the source is not written to."""
    from openembed.checkpointing import CheckpointIO, read_init_weights, read_meta

    src_ctx = T.make_ctx(lora_rank=4, dtype=jnp.float32)
    g = T.geometry("it2t")
    s1, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=0))
    s2, _, _, _ = T.run_step(src_ctx, g, T.host_batch("it2t", g, step=1), state=s1)
    src = str(tmp_path / "round1")
    io = CheckpointIO(src, max_to_keep=3)
    io.save(jax.tree_util.tree_map(np.asarray, s2), pairs_seen=16, loader_state=None,
            fingerprint={"lora": {"rank": 4}}, extra={"run_id": "round1"})
    io.close()
    meta, step = read_meta(src)
    assert step == 2 and meta["run_id"] == "round1" and meta["fingerprint"] == {"lora": {"rank": 4}}

    ctx = make_ctx(dtype=jnp.float32, b_scale=0.0)                         # a fresh run: every lora_B zero
    own = ctx["state"]
    llm_only = ST.init_train_state({k: v for k, v in own.trainable["lora"].items() if k != "visual"}, ctx["ocfg"],
                                   ctx["tx"])
    with pytest.raises(ValueError, match="llm_only_template"):
        read_init_weights(src, own)
    trainable, meta, step, fresh = read_init_weights(src, own, llm_only_template=llm_only)
    assert fresh and step == 2 and meta["pairs_seen"] == 16
    assert jax.tree_util.tree_structure(trainable) == jax.tree_util.tree_structure(
        jax.tree_util.tree_map(np.asarray, own.trainable))
    want = jax.tree_util.tree_map(np.asarray, s2.trainable)
    for (pa, a), (pb, b) in zip(LO.tree_paths({k: v for k, v in trainable["lora"].items() if k != "visual"}),
                                LO.tree_paths(want["lora"])):
        assert pa == pb and np.array_equal(a, b)
    assert np.array_equal(trainable["log_logit_scale"], want["log_logit_scale"])
    for (pa, a), (pb, b) in zip(LO.tree_paths(trainable["lora"]["visual"]),
                                LO.tree_paths(jax.tree_util.tree_map(np.asarray, own.trainable["lora"]["visual"]))):
        assert pa == pb and np.array_equal(a, b)
    # the new run takes a step from there, and its first image step moves the tower's adapters (B starts at zero)
    st = own.replace(trainable=trainable)
    st, m, _, _ = T.run_step(ctx, g, T.host_batch("it2t", g, step=0), state=st)
    st = jax.tree_util.tree_map(np.asarray, st)
    st, m, _, _ = T.run_step(ctx, g, T.host_batch("it2t", g, step=1), state=st)
    assert np.isfinite(m["loss"]) and float(m["vision_lora_update_norm"]) > 0
    # a source WITH the tower's adapters is read as it is
    src2 = str(tmp_path / "with_tower")
    io = CheckpointIO(src2, max_to_keep=3)
    io.save(st, pairs_seen=8, loader_state=None, fingerprint={"lora": {"rank": 4, "vision": {"rank": VRANK}}},
            extra={"run_id": "with_tower"})
    io.close()
    tr2, _, _, fresh2 = read_init_weights(src2, own, llm_only_template=llm_only)
    assert not fresh2
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(LO.tree_paths(tr2["lora"]),
                                                              LO.tree_paths(st.trainable["lora"])))
