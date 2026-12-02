"""CPU tests for LoRA in the vision tower (E5 of the at-scale recipe; TrainModelConfig.vision_lora_rank).

Pinned:
  * adapters at their initial value (B = 0) leave the tower bit for bit what it is without them
  * the adapted tower == the tower with merged kernels W + A B scale (float64, dense attention)
  * ``vision_lora_grad_for_shard`` (group by group, every block a checkpoint, empty groups skipped) == ``jax.grad`` of
    ``<g, vision_features_for_shard>`` (float64), for several group sizes; a bucket of smaller images takes more
    images per group
  * ``vision_feature_cotangent`` is the transpose of the gather in ``OpenEmbedQwen35LLM.embed_inputs``
  * the packed block (vision_attention "vflash2"; Pallas interpret mode): with adapters == the dense block with the
    same adapters; in the gradient path (a dense attention in the packed layout) its output == the kernel's and
    its gradient == the dense block's
  * the config keeps the record it had when the tower is frozen
"""
from __future__ import annotations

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
import test_model_tpu as M  # noqa: E402

RANK, ALPHA = 4, 8.0
SCALE = ALPHA / RANK


def adapters(vc, seed=3, zero_b=False, dtype=np.float32):
    """Vision adapters with a NON-zero B (a trained adapter), unless ``zero_b``."""
    tree = LO.init_vision_lora_params(vc, jax.random.PRNGKey(seed), rank=RANK, alpha=ALPHA, init_scale=0.2)
    rng = np.random.default_rng(seed)

    def one(path, x):
        x = np.asarray(x)
        if path[-1] == "lora_B" and not zero_b:
            x = rng.normal(0, 0.2, x.shape)
        return jnp.asarray(x.astype(dtype))
    out = {}
    for path, v in LO.tree_paths(tree):
        node = out
        for k in path[:-1]:
            node = node.setdefault(k, {})
        node[path[-1]] = one(path, v)
    return out


def buckets_and_images(vc):
    grids = [(1, 4, 4), (1, 2, 2), (1, 4, 6), (1, 2, 4)]
    ims = [(M.rand_u8(g[1] * g[2], 20 + i), g) for i, g in enumerate(grids)]
    # bucket 16: images 0, 1 and two empty slots; bucket 24: images 2, 3 (overflow into the larger bucket), one empty
    return [M._slot_bucket(16, [ims[0], ims[1], None, None], vc), M._slot_bucket(24, [ims[2], ims[3], None], vc)]


def as64(tree):
    return jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x, np.float64)), tree)


def test_config_record_and_scale():
    off = MT.TrainModelConfig()
    assert not any(k.startswith("vision_lora") for k in off.to_json()) and off.vision_lora_scale == 0.0
    on = MT.TrainModelConfig(vision_lora_rank=16)
    assert on.to_json()["vision_lora_rank"] == 16 and on.vision_lora_scale == 1.0
    assert MT.TrainModelConfig(vision_lora_rank=16, vision_lora_alpha=32.0).vision_lora_scale == 2.0
    with pytest.raises(ValueError):
        MT.TrainModelConfig(vision_lora_rank=-1)
    vc = M.tiny_config().vision_config
    tree = LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK, alpha=ALPHA)
    info = LO.check_vision_lora_tree(tree, vc, rank=RANK, alpha=ALPHA)
    assert info == {"n_leaves": vc.depth * 4 * 2, "n_params": vc.depth * sum(
        r["params_per_layer"] for r in LO.vision_lora_rank_table(vc, RANK, ALPHA))}
    assert all(float(np.abs(np.asarray(v)).max()) == 0 for p, v in LO.tree_paths(tree) if p[-1] == "lora_B")
    assert LO.vision_lora_modules(vc, 0, 1.0) == []
    bad = LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK + 1, alpha=ALPHA)
    with pytest.raises(ValueError, match="vision LoRA tree mismatch"):
        LO.check_vision_lora_tree(bad, vc, rank=RANK, alpha=ALPHA)


def test_adapters_at_their_initial_value_leave_the_tower_unchanged():
    p = M.tiny_params()
    vc = M.tiny_config().vision_config
    bk = buckets_and_images(vc)
    ref = np.asarray(MT.vision_features_for_shard(p["visual"], bk, vision_config=vc, precision="f32", group=2))
    merged = LO.merge_trees(p["visual"], adapters(vc, zero_b=True))
    got = np.asarray(MT.vision_features_for_shard(merged, bk, vision_config=vc, precision="f32", group=2,
                                                  lora_scale=SCALE))
    assert np.array_equal(got, ref)
    # adapter leaves in the tree with scale 0 (a frozen tower handed a merged tree) change nothing either
    merged = LO.merge_trees(p["visual"], adapters(vc))
    got = np.asarray(MT.vision_features_for_shard(merged, bk, vision_config=vc, precision="f32", group=2))
    assert np.array_equal(got, ref)


def test_adapted_tower_equals_the_tower_with_merged_kernels_f64():
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        vl = adapters(vc, dtype=np.float64)
        bk = buckets_and_images(vc)
        got = np.asarray(MT.vision_features_for_shard(LO.merge_trees(vis, vl), bk, vision_config=vc, precision="f64",
                                                      group=2, lora_scale=SCALE))
        merged = jax.tree_util.tree_map(lambda x: x, vis)
        for j in range(vc.depth):
            for m in LO.vision_lora_modules(vc, RANK, ALPHA):
                node, lo = merged[str(j)], vl[str(j)]
                for k in m.path:
                    node, lo = node[k], lo[k]
                node["kernel"] = node["kernel"] + (lo["lora_A"] @ lo["lora_B"]) * m.scale
        ref = np.asarray(MT.vision_features_for_shard(merged, bk, vision_config=vc, precision="f64", group=2))
        assert got.dtype == np.float64 and float(np.abs(ref).max()) > 0.1
        assert float(np.max(np.abs(got - ref))) <= 1e-12 * float(np.max(np.abs(ref)))
        frozen = np.asarray(MT.vision_features_for_shard(vis, bk, vision_config=vc, precision="f64", group=2))
        assert float(np.max(np.abs(got - frozen))) > 1e-3                     # the adapters do something
        # the export's merged kernels are the same numbers
        k32 = LO.merged_vision_kernels_f32(jax.tree_util.tree_map(np.asarray, vis),
                                           jax.tree_util.tree_map(np.asarray, vl), vc, rank=RANK, alpha=ALPHA)
        assert len(k32) == vc.depth * 4
        for path, w in k32.items():
            node = merged
            for k in path:
                node = node[k]
            assert np.allclose(w, np.asarray(node), rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("group", [1, 2, 3])
def test_grad_group_by_group_equals_autodiff_f64(group):
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        vl = adapters(vc, dtype=np.float64)
        bk = buckets_and_images(vc)
        n_rows = 4 * 4 + 3 * 6
        g = jnp.asarray(np.random.default_rng(5).normal(0, 1, (n_rows, vc.out_hidden_size)))
        # rows of real tokens: bucket 16 (4 tokens a slot) holds images of 16 and 4 patches, bucket 24 (6 tokens a
        # slot) images of 24 and 8 patches; every other row is an empty slot or a slot's padding
        real = np.zeros((n_rows, 1))
        for start, n_tok in ((0, 4), (4, 1), (16, 6), (22, 2)):
            real[start:start + n_tok] = 1.0

        def scalar(lo):
            f = MT.vision_features_for_shard(LO.merge_trees(vis, lo), bk, vision_config=vc, precision="f64",
                                             group=2, lora_scale=SCALE)
            return jnp.sum(f * g * real)

        ref = jax.grad(scalar)(vl)
        got = jax.jit(lambda lo, ct: MT.vision_lora_grad_for_shard(
            vis, lo, bk, ct, vision_config=vc, precision="f64", group=group, lora_scale=SCALE))(vl, g)
        assert jax.tree_util.tree_structure(got) == jax.tree_util.tree_structure(ref)
        worst = 0.0
        for (path, a), (_, b) in zip(LO.tree_paths(got), LO.tree_paths(ref)):
            a, b = np.asarray(a), np.asarray(b)
            assert a.dtype == np.float64 and float(np.abs(b).max()) > 0, path
            worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
        assert worst <= 1e-9, worst
        # rows that are not a real token carry no gradient, whatever the grouping puts next to them
        zero = MT.vision_lora_grad_for_shard(vis, vl, bk, g * (1.0 - real), vision_config=vc, precision="f64",
                                             group=group, lora_scale=SCALE)
        assert all(float(np.abs(np.asarray(x)).max()) == 0.0 for x in jax.tree_util.tree_leaves(zero))


def test_gradient_groups_hold_the_same_patches_in_every_bucket_f64(monkeypatch):
    """``group`` counts images of the bucket with the LARGEST images; a bucket of images a quarter of that size takes
    four times as many per group. The gradient is the same one (float64, against ``jax.grad``)."""
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        vl = adapters(vc, dtype=np.float64)
        grids = [(1, 2, 2), (1, 2, 4), (1, 2, 2), (1, 4, 6), (1, 4, 8)]
        ims = [(M.rand_u8(g[1] * g[2], 40 + i), g) for i, g in enumerate(grids)]
        # bucket 8 (2 tokens a slot): images of 4, 8, -, 4 patches and an empty slot; bucket 32 (8 tokens a slot):
        # images of 24 and 32 patches and an empty slot
        bk = [M._slot_bucket(8, [ims[0], ims[1], None, ims[2], None], vc),
              M._slot_bucket(32, [ims[3], ims[4], None], vc)]
        n_rows = 5 * 2 + 3 * 8
        g = jnp.asarray(np.random.default_rng(6).normal(0, 1, (n_rows, vc.out_hidden_size)))
        real = np.zeros((n_rows, 1))
        for start, n_tok in ((0, 1), (2, 2), (6, 1), (10, 6), (18, 8)):
            real[start:start + n_tok] = 1.0

        def scalar(lo):
            f = MT.vision_features_for_shard(LO.merge_trees(vis, lo), bk, vision_config=vc, precision="f64",
                                             group=2, lora_scale=SCALE)
            return jnp.sum(f * g * real)

        ref = jax.grad(scalar)(vl)
        seen = []
        inner = MT._vision_group_inputs

        def spy(bucket, group):
            seen.append((int(bucket["u8"].shape[1]), int(group)))
            return inner(bucket, group)
        monkeypatch.setattr(MT, "_vision_group_inputs", spy)
        for group, want in ((1, [(8, 4), (32, 1)]), (2, [(8, 8), (32, 2)])):
            del seen[:]
            got = MT.vision_lora_grad_for_shard(vis, vl, bk, g, vision_config=vc, precision="f64", group=group,
                                                lora_scale=SCALE)
            assert seen == want, seen
            worst = 0.0
            for (path, a), (_, b) in zip(LO.tree_paths(got), LO.tree_paths(ref)):
                a, b = np.asarray(a), np.asarray(b)
                assert float(np.abs(b).max()) > 0, path
                worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
            assert worst <= 1e-9, (group, worst)


def test_adapters_in_the_last_blocks_only():
    """``last_blocks`` = n: the last n blocks carry adapters, with the numbers they have when every block does; the
    record and the counts follow; the export merges the blocks the tree holds."""
    vc = M.tiny_config().vision_config
    assert vc.depth == 2
    full = LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK, alpha=ALPHA)
    last = LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK, alpha=ALPHA, last_blocks=1)
    assert sorted(last) == ["1"] and sorted(full) == ["0", "1"]
    for (pa, a), (pb, b) in zip(LO.tree_paths(last), LO.tree_paths({"1": full["1"]})):
        assert pa == pb and np.array_equal(np.asarray(a), np.asarray(b))
    info = LO.check_vision_lora_tree(last, vc, rank=RANK, alpha=ALPHA, last_blocks=1)
    table = LO.vision_lora_rank_table(vc, RANK, ALPHA, last_blocks=1)
    assert info == {"n_leaves": 4 * 2, "n_params": sum(r["params_per_layer"] for r in table)}
    assert all(r["n_layers"] == 1 for r in table)
    with pytest.raises(ValueError, match="vision LoRA tree mismatch"):
        LO.check_vision_lora_tree(last, vc, rank=RANK, alpha=ALPHA)                 # block 0 is missing
    with pytest.raises(ValueError, match="last 3 blocks"):
        LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK, alpha=ALPHA, last_blocks=3)
    assert list(LO.vision_lora_blocks(vc, 1)) == [1] and list(LO.vision_lora_blocks(vc)) == [0, 1]
    assert list(LO.vision_lora_blocks(vc, 2)) == [0, 1]
    two = LO.init_vision_lora_params(vc, jax.random.PRNGKey(0), rank=RANK, alpha=ALPHA, last_blocks=2)
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for (_, a), (_, b) in zip(LO.tree_paths(two),
                                                                                    LO.tree_paths(full)))
    on = MT.TrainModelConfig(vision_lora_rank=16, vision_lora_blocks=1)
    assert on.to_json()["vision_lora_blocks"] == 1
    assert "vision_lora_blocks" not in MT.TrainModelConfig().to_json()
    with pytest.raises(ValueError):
        MT.TrainModelConfig(vision_lora_rank=16, vision_lora_blocks=-1)
    vis = jax.tree_util.tree_map(np.asarray, M.tiny_params()["visual"])
    k32 = LO.merged_vision_kernels_f32(vis, jax.tree_util.tree_map(np.asarray, adapters_of(vc, [1])), vc,
                                       rank=RANK, alpha=ALPHA)
    assert sorted({p_[0] for p_ in k32}) == ["1"] and len(k32) == 4


def adapters_of(vc, blocks, **kw):
    """Trained adapters (non-zero B) of the given blocks only."""
    return {str(j): v for j, v in ((int(k), v) for k, v in adapters(vc, **kw).items()) if j in blocks}


def test_gradient_of_the_last_blocks_adapters_f64(monkeypatch):
    """Adapters in the last block only: the gradient equals ``jax.grad`` (float64), and in the gradient path the
    blocks before the first adapted one run as in the forward (not the differentiable variant)."""
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        vl = adapters_of(vc, [1], dtype=np.float64)
        bk = buckets_and_images(vc)
        n_rows = 4 * 4 + 3 * 6
        g = jnp.asarray(np.random.default_rng(7).normal(0, 1, (n_rows, vc.out_hidden_size)))
        real = np.zeros((n_rows, 1))
        for start, n_tok in ((0, 4), (4, 1), (16, 6), (22, 2)):
            real[start:start + n_tok] = 1.0

        def scalar(lo):
            f = MT.vision_features_for_shard(LO.merge_trees(vis, lo), bk, vision_config=vc, precision="f64",
                                             group=2, lora_scale=SCALE)
            return jnp.sum(f * g * real)

        ref = jax.grad(scalar)(vl)
        calls = []
        inner = MT._vision_block

        def spy(x, p, cos, sin, key_mask, n_heads, precision, attention="dense", lora_scale=0.0,
                differentiable=False):
            calls.append(("lora_A" in p["attn"]["qkv"], bool(differentiable)))
            return inner(x, p, cos, sin, key_mask, n_heads, precision, attention, lora_scale, differentiable)
        monkeypatch.setattr(MT, "_vision_block", spy)
        got = MT.vision_lora_grad_for_shard(vis, vl, bk, g, vision_config=vc, precision="f64", group=1,
                                            lora_scale=SCALE)
        assert calls and set(calls) == {(False, False), (True, True)}, set(calls)
        assert jax.tree_util.tree_structure(got) == jax.tree_util.tree_structure(ref) and sorted(got) == ["1"]
        worst = 0.0
        for (path, a), (_, b) in zip(LO.tree_paths(got), LO.tree_paths(ref)):
            a, b = np.asarray(a), np.asarray(b)
            assert float(np.abs(b).max()) > 0, path
            worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
        assert worst <= 1e-9, worst


def test_gradient_from_the_kept_activations_f64(monkeypatch):
    """The forward hands out the activations that enter the first adapted block; the gradient that starts from them
    is the gradient (float64), and the blocks before that one are not run again."""
    with enable_x64():
        vc = M.tiny_config().vision_config
        vis = as64(M.tiny_params()["visual"])
        vl = adapters_of(vc, [1], dtype=np.float64)
        bk = buckets_and_images(vc)
        merged = LO.merge_trees(vis, vl)
        plain = MT.vision_features_for_shard(merged, bk, vision_config=vc, precision="f64", group=2, lora_scale=SCALE)
        feats, mids = MT.vision_features_for_shard(merged, bk, vision_config=vc, precision="f64", group=2,
                                                   lora_scale=SCALE, mid_block=1)
        assert np.array_equal(np.asarray(feats), np.asarray(plain))
        assert [tuple(m.shape) for m in mids] == [(4, 16, vc.hidden_size), (3, 24, vc.hidden_size)]
        assert all(m.dtype == jnp.float64 for m in mids)
        assert float(np.abs(np.asarray(mids[0][2:])).max()) == 0.0              # the skipped group of empty slots
        n_rows = 4 * 4 + 3 * 6
        g = jnp.asarray(np.random.default_rng(8).normal(0, 1, (n_rows, vc.out_hidden_size)))
        real = np.zeros((n_rows, 1))
        for start, n_tok in ((0, 4), (4, 1), (16, 6), (22, 2)):
            real[start:start + n_tok] = 1.0

        def scalar(lo):
            f = MT.vision_features_for_shard(LO.merge_trees(vis, lo), bk, vision_config=vc, precision="f64",
                                             group=2, lora_scale=SCALE)
            return jnp.sum(f * g * real)

        ref = jax.grad(scalar)(vl)
        calls = []
        inner = MT._vision_block

        def spy(x, p, cos, sin, key_mask, n_heads, precision, attention="dense", lora_scale=0.0,
                differentiable=False):
            calls.append(("lora_A" in p["attn"]["qkv"], bool(differentiable)))
            return inner(x, p, cos, sin, key_mask, n_heads, precision, attention, lora_scale, differentiable)
        monkeypatch.setattr(MT, "_vision_block", spy)
        for group in (1, 3):
            del calls[:]
            got = MT.vision_lora_grad_for_shard(vis, vl, bk, g, vision_config=vc, precision="f64", group=group,
                                                lora_scale=SCALE, mids=mids, mid_block=1)
            assert calls and set(calls) == {(True, True)}, set(calls)       # only the adapted block is run
            worst = 0.0
            for (path, a), (_, b) in zip(LO.tree_paths(got), LO.tree_paths(ref)):
                a, b = np.asarray(a), np.asarray(b)
                assert float(np.abs(b).max()) > 0, path
                worst = max(worst, float(np.abs(a - b).max() / np.abs(b).max()))
            assert worst <= 1e-9, (group, worst)
        with pytest.raises(ValueError, match="behind the first adapted block"):
            MT.vision_lora_grad_for_shard(vis, adapters(vc, dtype=np.float64), bk, g, vision_config=vc,
                                          precision="f64", lora_scale=SCALE, mids=mids, mid_block=1)
        assert MT.TrainModelConfig(vision_lora_rank=4, vision_lora_blocks=1).vision_mid_block(2) == 1
        assert MT.TrainModelConfig(vision_lora_rank=4, vision_lora_blocks=2).vision_mid_block(2) is None
        assert MT.TrainModelConfig(vision_lora_rank=4).vision_mid_block(2) is None
        assert MT.TrainModelConfig(vision_lora_rank=4, vision_lora_blocks=1,
                                   vision_lora_keep_mid=False).vision_mid_block(2) is None
        assert MT.TrainModelConfig().vision_mid_block(2) is None


def test_feature_cotangent_is_the_transpose_of_the_gather():
    rng = np.random.default_rng(0)
    B, L, H, F = 3, 10, 6, 7
    vti = np.full((B, L), -1, np.int32)
    vti[0, 2:6] = [0, 1, 2, 3]
    vti[1, 0:3] = [4, 5, 6]
    vti[2, 4:8] = [0, 1, 2, 3]                                               # the same image in another document
    g_h = rng.normal(0, 1, (B, L, H)).astype(np.float32)
    feats = rng.normal(0, 1, (F, H)).astype(np.float32)

    def embed(f):
        h = jnp.zeros((B, L, H), jnp.float32)
        gathered = f[jnp.clip(jnp.asarray(vti), 0, F - 1)]
        return jnp.where((jnp.asarray(vti) >= 0)[..., None], gathered, h)

    _, vjp = jax.vjp(embed, jnp.asarray(feats))
    ref = np.asarray(vjp(jnp.asarray(g_h))[0])
    got = np.asarray(MT.vision_feature_cotangent(jnp.asarray(g_h), jnp.asarray(vti), F))
    assert got.dtype == np.float32 and np.allclose(got, ref, rtol=1e-6, atol=1e-6)
    assert np.allclose(got[0], g_h[0, 2] + g_h[2, 4], rtol=1e-6)             # two readers: the sum
    assert np.allclose(got[4], g_h[1, 0], rtol=1e-6)


# ----------------------------------------------------------------------------------------------------- packed block
def packed_block_inputs(seed=0, B=2, N=256, D=128, heads=2, inter=64):
    rng = np.random.default_rng(seed)
    hd = D // heads
    p = {"norm1": {"scale": 1 + rng.normal(0, 0.1, D), "bias": rng.normal(0, 0.1, D)},
         "norm2": {"scale": 1 + rng.normal(0, 0.1, D), "bias": rng.normal(0, 0.1, D)},
         "attn": {"qkv": {"kernel": rng.normal(0, D ** -0.5, (D, 3 * D)), "bias": rng.normal(0, 0.1, 3 * D),
                          "lora_A": rng.normal(0, 0.2, (D, RANK)), "lora_B": rng.normal(0, 0.2, (RANK, 3 * D))},
                  "proj": {"kernel": rng.normal(0, D ** -0.5, (D, D)), "bias": rng.normal(0, 0.1, D),
                           "lora_A": rng.normal(0, 0.2, (D, RANK)), "lora_B": rng.normal(0, 0.2, (RANK, D))}},
         "mlp": {"linear_fc1": {"kernel": rng.normal(0, D ** -0.5, (D, inter)), "bias": rng.normal(0, 0.1, inter),
                                "lora_A": rng.normal(0, 0.2, (D, RANK)), "lora_B": rng.normal(0, 0.2, (RANK, inter))},
                 "linear_fc2": {"kernel": rng.normal(0, inter ** -0.5, (inter, D)), "bias": rng.normal(0, 0.1, D),
                                "lora_A": rng.normal(0, 0.2, (inter, RANK)), "lora_B": rng.normal(0, 0.2, (RANK, D))}}}
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x, np.float32)), p)
    x = jnp.asarray(rng.normal(0, 1, (B, N, D)).astype(np.float32))
    rc = np.stack(np.meshgrid(np.arange(16), np.arange(16), indexing="ij"), -1).reshape(-1, 2)[:N]
    cos, sin = MT._vision_rotary(jnp.asarray(np.broadcast_to(rc, (B, N, 2)).astype(np.int32)), hd, jnp.float32)
    n_valid = np.asarray([N, 200][:B])
    key_mask = jnp.asarray(np.arange(N)[None, :] < n_valid[:, None])
    return p, x, cos, sin, key_mask, heads


def test_packed_block_with_adapters_equals_the_dense_block(monkeypatch):
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    p, x, cos, sin, key_mask, heads = packed_block_inputs()
    dense = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "dense", SCALE))
    packed = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", SCALE))
    valid = np.asarray(key_mask)[..., None]
    assert float(np.max(np.abs(np.where(valid, packed - dense, 0)))) <= 2e-5 * float(np.max(np.abs(dense)))
    frozen = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", 0.0))
    assert float(np.max(np.abs(np.where(valid, packed - frozen, 0)))) > 1e-2   # the adapters do something
    no_leaves = {k: ({kk: {n: a for n, a in vv.items() if not n.startswith("lora_")} for kk, vv in v.items()}
                     if k in ("attn", "mlp") else v) for k, v in p.items()}
    assert np.array_equal(frozen, np.asarray(MT._vision_block(x, no_leaves, cos, sin, key_mask, heads, "f32",
                                                              "vflash2", 0.0)))


def test_packed_block_gradient_equals_the_dense_blocks(monkeypatch):
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    p, x, cos, sin, key_mask, heads = packed_block_inputs(seed=1, N=128)
    ct = jnp.asarray(np.random.default_rng(2).normal(0, 1, x.shape).astype(np.float32)) * key_mask[..., None]
    valid = np.asarray(key_mask)[..., None]
    # the gradient path's forward is the kernel's forward (what the LLM was fed), up to the order of the sums
    kernel = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", SCALE))
    dense_path = np.asarray(MT._vision_block(x, p, cos, sin, key_mask, heads, "f32", "vflash2", SCALE,
                                             differentiable=True))
    assert float(np.max(np.abs(np.where(valid, dense_path - kernel, 0)))) <= 2e-5 * float(np.max(np.abs(kernel)))

    def loss(params, x_, attention):
        return jnp.sum(MT._vision_block(x_, params, cos, sin, key_mask, heads, "f32", attention, SCALE,
                                        differentiable=True) * ct)

    g_dense, gx_dense = jax.grad(loss, argnums=(0, 1))(p, x, "dense")
    g_pack, gx_pack = jax.grad(loss, argnums=(0, 1))(p, x, "vflash2")
    for (path, a), (_, b) in zip(LO.tree_paths(g_pack), LO.tree_paths(g_dense)):
        a, b = np.asarray(a), np.asarray(b)
        assert float(np.abs(a - b).max()) <= 2e-4 * float(np.abs(b).max()), (path, float(np.abs(a - b).max()))
    vx = np.asarray(key_mask)[..., None]
    assert float(np.abs(np.where(vx, np.asarray(gx_pack) - np.asarray(gx_dense), 0)).max()) <= 2e-4 * float(
        np.abs(np.asarray(gx_dense)).max())


def test_kernels_without_a_backward_are_refused_in_the_gradient_path():
    p, x, cos, sin, key_mask, heads = packed_block_inputs(N=128)
    with pytest.raises(NotImplementedError, match="no backward"):
        MT._vision_block(x.astype(jnp.bfloat16), p, cos, sin, key_mask, heads, "bf16", "vflash", SCALE,
                         differentiable=True)


# ------------------------------------------------------------------------------------------------------------ export
def test_export_merges_the_towers_adapters_and_refuses_to_drop_them():
    """conversion/convert_qwen35_flax_to_hf.merge_lora: vision adapters are folded into the visual kernels; the
    exported tower (no adapter leaf left) computes what the adapted tower computed."""
    from conversion import convert_qwen35_flax_to_hf as X

    cfg = M.tiny_config()
    vc = cfg.vision_config
    mc = MT.TrainModelConfig(attention_impl="xla", gdn_chunk_size=4, lora_rank=4, lora_alpha=4.0)
    tcfg = MT.training_qwen35_config(cfg, mc).text_config
    base = jax.tree_util.tree_map(np.asarray, M.tiny_params())
    llm_lora = jax.tree_util.tree_map(np.asarray, LO.init_lora_params(tcfg, jax.random.PRNGKey(1), scan_layers=True))
    vl = jax.tree_util.tree_map(np.asarray, adapters(vc))
    lora = dict(llm_lora, visual=vl)
    settings = X.vision_lora_settings({"lora": {"rank": 4, "alpha": 4.0, "vision": {"rank": RANK, "alpha": ALPHA}}})
    assert settings == {"rank": RANK, "alpha": ALPHA}
    assert X.vision_lora_settings({"lora": {"rank": 4, "alpha": 4.0}}) is None
    assert X.vision_lora_settings({"lora": {"vision": {"rank": 8, "blocks": [19, 20]}}}) == {"rank": 8, "alpha": 8.0}

    import copy
    out, stats = X.merge_lora(copy.deepcopy(base), lora, tcfg, scan_layers=True, vision_config=vc, vision=settings)
    assert stats["vision_modules_merged"] == vc.depth * 4 == stats["vision_n_changed"]
    assert not any(p[-1].startswith("lora_") for p, _ in LO.tree_paths(out))
    bk = buckets_and_images(vc)
    dev = lambda t: jax.tree_util.tree_map(jnp.asarray, t)
    want = np.asarray(MT.vision_features_for_shard(dev(LO.merge_trees(base["visual"], vl)), bk, vision_config=vc,
                                                   precision="f32", group=2, lora_scale=SCALE))
    got = np.asarray(MT.vision_features_for_shard(dev(out["visual"]), bk, vision_config=vc, precision="f32", group=2))
    assert float(np.max(np.abs(got - want))) <= 2e-5 * float(np.max(np.abs(want)))
    # without adapters in the tower nothing about the visual tree changes
    out2, stats2 = X.merge_lora(copy.deepcopy(base), llm_lora, tcfg, scan_layers=True)
    assert "vision_modules_merged" not in stats2
    assert all(np.array_equal(a, b) for (_, a), (_, b) in zip(LO.tree_paths(out2["visual"]),
                                                               LO.tree_paths(base["visual"])))
    # adapters in the checkpoint but no settings: refused, never dropped
    with pytest.raises(AssertionError, match="cannot be merged"):
        X.merge_lora(copy.deepcopy(base), lora, tcfg, scan_layers=True)
