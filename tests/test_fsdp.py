"""CPU tests for the FSDP split rule and its helpers (src/openembed/fsdp.py; step 1 of the FSDP plan).

Pinned:
  * the rule on synthetic shapes: the superblock axis is never split, the largest divisible axis is (ties: the last),
    small leaves and leaves outside the decoder blocks stay whole, an undivisible large leaf is reported
  * on the REAL Qwen3.5-2B / 9B / 27B trees (shapes only) at 32, 64, 128 and 256 chips: no eligible leaf is left
    whole for want of a divisible axis, the per-chip bytes of the frozen tree and of the train state
  * an AdamW moment is split exactly like its LoRA parameter
  * 8 host devices (subprocess): place -> every device holds the right block; gather inside shard_map gives the whole
    leaf bitwise; the gradient through a gather comes back split and equals the whole-copy gradient (float64), also on
    a 2 x 4 ("slice", "data") mesh with the split on "data" alone
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "conversion")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from openembed import fsdp as F  # noqa: E402

CONFIGS = {"2B": "config_base.json", "9B": "config_9b_base.json", "27B": "config_27b.json"}
GIB = 2 ** 30


@functools.lru_cache(maxsize=None)
def _trees(name):
    return F.model_trees(os.path.join(_REPO, "local_qwen35_config", CONFIGS[name]))


def test_rule_on_synthetic_shapes():
    one = dict(min_elements=1)
    assert F.leaf_axis((64, 128, 256), 32, **one) == (2, False)          # the largest divisible axis
    assert F.leaf_axis((4, 256, 256), 32, **one) == (2, False)           # tie: the last one
    assert F.leaf_axis((512, 64, 3), 32, **one) == (1, False)            # axis 0 (the superblocks) is never split
    assert F.leaf_axis((512, 64, 3), 32, stacked=False, **one) == (0, False)
    assert F.leaf_axis((4, 100, 30), 32, **one) == (None, True)          # large enough, nothing divisible: reported
    assert F.leaf_axis((6, 2048, 16), 32) == (None, False)               # 196,608 elements < MIN_SHARD_ELEMENTS
    assert F.leaf_axis((6, 2048, 6144), 1) == (None, False)              # one chip: nothing to split


def test_specs_follow_the_path():
    x = np.zeros((4, 64, 128), np.float32)
    tree = {"llm": {"blocks": {"layer_0": {"mlp": {"kernel": x}}}, "embed_tokens": {"embedding": np.zeros((256, 64))}},
            "visual": {"0": {"attn": {"qkv": {"kernel": np.zeros((64, 192))}}}},
            "lora": {"blocks": {"layer_0": {"q": {"lora_A": x}}}, "visual": {"blocks": {"lora_A": x}}},
            "mu": {"lora": {"blocks": {"layer_0": {"q": {"lora_A": x}}}}}, "count": np.zeros(())}
    s = F.tree_specs(tree, 32, min_elements=1)
    assert s["llm"]["blocks"]["layer_0"]["mlp"]["kernel"] == P(None, None, "data")
    assert s["llm"]["embed_tokens"]["embedding"] == P()                # outside the decoder blocks: whole
    assert s["visual"]["0"]["attn"]["qkv"]["kernel"] == P()
    assert s["lora"]["blocks"]["layer_0"]["q"]["lora_A"] == P(None, None, "data")
    assert s["lora"]["visual"]["blocks"]["lora_A"] == P()              # the tower's adapters stay whole
    assert s["mu"]["lora"]["blocks"]["layer_0"]["q"]["lora_A"] == P(None, None, "data")
    assert s["count"] == P()
    assert len(jax.tree_util.tree_leaves(s)) == len(jax.tree_util.tree_leaves(tree))
    assert all(isinstance(v, P) for v in jax.tree_util.tree_leaves(s))
    assert F.tree_specs(tree, 32, axis_name="fsdp", min_elements=1)["llm"]["blocks"]["layer_0"]["mlp"]["kernel"] == \
        P(None, None, "fsdp")


def test_drop_axis0_moves_the_split_down():
    s = {"a": P(None, None, "data"), "b": P(), "c": P(None, "data")}
    assert F.drop_axis0(s) == {"a": P(None, "data"), "b": P(), "c": P("data")}
    with pytest.raises(ValueError):
        F.drop_axis0({"a": P("data")})                                 # the superblock axis is never split


def test_local_shape_and_spec_axis():
    assert F.local_shape((16, 5120, 17408), P(None, None, "data"), 32) == (16, 5120, 544)
    assert F.local_shape((16, 5120), P(), 32) == (16, 5120)
    assert F.spec_axis(P(None, ("slice", "data"))) == 1 and F.spec_axis(P(None, "slice"), "data") is None
    with pytest.raises(ValueError):
        F.local_shape((16, 100), P(None, "data"), 32)


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("n", [32, 64, 128, 256])
def test_real_trees_split_cleanly(name, n):
    frozen, state = _trees(name)
    rf = F.plan_report(frozen, F.tree_specs(frozen, n), n)
    rs = F.plan_report(state, F.tree_specs(state, n), n)
    assert rf["not_divisible"] == [] and rs["not_divisible"] == [], (rf["not_divisible"], rs["not_divisible"])
    # what stays whole in the decoder blocks is the small stuff (norms, A_log, dt_bias, conv of the 2B, a/b adapters)
    blocks = {"llm": {"blocks": frozen["llm"]["blocks"]}}
    rb = F.plan_report(blocks, F.tree_specs(blocks, n), n)
    assert rb["whole_bytes"] < 0.005 * rb["total_bytes"], rb["largest_whole"]
    assert rf["per_chip_bytes"] == rf["split_bytes"] // n + rf["whole_bytes"]
    if name == "27B":
        assert 48.0 * GIB < rf["total_bytes"] < 49.0 * GIB                 # without lm_head and mtp (the converter)
        assert rf["per_chip_bytes"] < 4.7 * GIB                            # 45.4 / n split + 3.2 whole (embed, tower)
        assert rs["per_chip_bytes"] < 0.55 * GIB                           # LoRA 64 + tower LoRA + AdamW


def test_moments_are_split_like_their_parameters():
    _, state = _trees("9B")
    specs = F.tree_specs(state, 64)
    by_path = {}
    for (p, _), s in zip(jax.tree_util.tree_flatten_with_path(state.trainable)[0],
                         jax.tree_util.tree_leaves(F.tree_specs(state.trainable, 64))):
        by_path[F.path_names(p)] = s
    n_checked = 0
    for (p, _), s in zip(jax.tree_util.tree_flatten_with_path(state.opt_state)[0],
                         jax.tree_util.tree_leaves(specs.opt_state)):
        names = F.path_names(p)
        for moment in ("mu", "nu"):
            if moment in names:
                sub = names[names.index(moment) + 1:]
                assert by_path[sub] == s, (sub, by_path[sub], s)
                n_checked += 1
    assert n_checked == 2 * len(by_path)          # mu and nu of every trainable leaf, the logit scale's included
    assert any(F.spec_axis(s) is not None for s in by_path.values())


_SUBPROCESS = textwrap.dedent("""
    import os, sys, json
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    sys.path[:0] = [{src!r}]
    import numpy as np, jax, jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from jax.experimental.shard_map import shard_map
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from openembed import fsdp as F
    assert jax.device_count() == 8
    out = {{}}
    rng = np.random.default_rng(0)
    tree = {{"llm": {{"blocks": {{"layer_0": {{"mlp": {{"kernel": rng.standard_normal((3, 16, 24))}},
                                         "norm": {{"weight": rng.standard_normal((3, 16))}}}}}},
                     "embed_tokens": {{"embedding": rng.standard_normal((40, 16))}}}},
             "visual": {{"0": {{"kernel": rng.standard_normal((16, 16))}}}}}}
    leaves = jax.tree_util.tree_leaves(tree)
    mesh = Mesh(np.asarray(jax.devices()), ("data",))
    specs = F.tree_specs(tree, 8, min_elements=1)
    out["specs"] = [str(s) for s in jax.tree_util.tree_leaves(specs)]
    placed = F.place(tree, mesh, specs)
    # 1. every device holds its block of the host array
    out["blocks_ok"] = all(np.array_equal(np.asarray(sh.data), x[sh.index])
                           for x, a in zip(leaves, jax.tree_util.tree_leaves(placed)) for sh in a.addressable_shards)
    out["local_shapes_ok"] = all(a.addressable_shards[0].data.shape == F.local_shape(x.shape, s, 8)
                                 for x, a, s in zip(leaves, jax.tree_util.tree_leaves(placed),
                                                    jax.tree_util.tree_leaves(specs)))
    # 2. gather inside shard_map: the whole leaf on every device, bitwise
    stack = jax.tree_util.tree_map(lambda s: P("data"), specs)
    fn = shard_map(lambda t: jax.tree_util.tree_map(lambda v: v[None], F.gather_tree(t, specs)), mesh=mesh,
                   in_specs=(specs,), out_specs=stack, check_rep=False)
    got = jax.jit(fn)(placed)
    out["gather_ok"] = all(all(np.array_equal(np.asarray(g)[i], x) for i in range(8))
                           for x, g in zip(leaves, jax.tree_util.tree_leaves(got)))
    # the abstract inputs carry the split shardings: lowering against them compiles
    jax.jit(fn).lower(F.abstract(tree, mesh, specs)).compile()
    out["abstract_ok"] = True

    # 3. the gradient through a gather comes back split and equals the whole-copy gradient
    def grads(mesh_, w_spec, d_spec, n_dev):
        w = tree["llm"]["blocks"]["layer_0"]["mlp"]["kernel"]
        d = rng.standard_normal((n_dev,) + w.shape)
        dd = jax.device_put(d, NamedSharding(mesh_, d_spec))

        def loss(w_, d_, spec):
            body = lambda wb, db: jnp.sum(F.gather(wb, spec) * db[0])[None]
            return jnp.sum(shard_map(body, mesh=mesh_, in_specs=(spec, d_spec), out_specs=d_spec,
                                     check_rep=False)(w_, d_))
        g_split = jax.jit(jax.grad(lambda w_: loss(w_, dd, w_spec)))(F.place(w, mesh_, w_spec))
        g_whole = jax.jit(jax.grad(lambda w_: loss(w_, dd, P())))(F.place(w, mesh_, P()))
        want = d.sum(0)
        return dict(split_close=bool(np.allclose(np.asarray(g_split), want, rtol=1e-12, atol=1e-12)),
                    whole_close=bool(np.allclose(np.asarray(g_whole), want, rtol=1e-12, atol=1e-12)),
                    stays_split=bool(g_split.sharding.is_equivalent_to(NamedSharding(mesh_, w_spec), w.ndim)),
                    block_shape=list(g_split.addressable_shards[0].data.shape))
    w_spec = specs["llm"]["blocks"]["layer_0"]["mlp"]["kernel"]
    out["grad_1d"] = grads(mesh, w_spec, P("data"), 8)
    # multislice: 2 slices x 4 chips, the split on "data" alone, the batch on both axes
    mesh2 = Mesh(np.asarray(jax.devices()).reshape(2, 4), ("slice", "data"))
    w_spec4 = F.tree_specs(tree, 4, min_elements=1)["llm"]["blocks"]["layer_0"]["mlp"]["kernel"]
    out["grad_2d"] = grads(mesh2, w_spec4, P(("slice", "data")), 8)
    print("RESULT" + json.dumps(out))
""")


def test_place_gather_and_gradient_on_8_host_devices():
    code = _SUBPROCESS.format(src=os.path.join(_REPO, "src"))
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT")]
    assert line, r.stdout[-2000:] + r.stderr[-4000:]
    out = json.loads(line[0][6:])
    # embed and tower whole; the kernel split on its last axis (24 > 16), the norm on its feature axis
    assert out["specs"] == ["PartitionSpec(None, None, 'data')", "PartitionSpec(None, 'data')", "PartitionSpec()",
                            "PartitionSpec()"], out["specs"]
    assert out["blocks_ok"] and out["local_shapes_ok"] and out["gather_ok"] and out["abstract_ok"], out
    for key, block in (("grad_1d", [3, 16, 3]), ("grad_2d", [3, 16, 6])):
        g = out[key]
        assert g["split_close"] and g["whole_close"] and g["stays_split"], (key, g)
        assert g["block_shape"] == block, (key, g)
