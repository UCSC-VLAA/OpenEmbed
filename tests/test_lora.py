"""CPU tests for src/openembed/lora.py (+ the LoRA hooks of models/modeling_qwen3_5.py).

Pinned: target set = every LLM Linear and nothing else (never vision / embeddings / norms / conv1d / A_log / dt_bias);
per-module rank min(r, in, out) with a uniform alpha/r scale; fresh init A ~ N(0, s) float32, B = 0; the LoRA tree
has exactly the paths/shapes the Flax model creates (scan and per-layer layouts); merge/split round trip; the
structural checker rejects wrong shapes / dtypes / missing leaves; lora_targets restricts adapters.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models.configuration_qwen3_5 import LORA_TARGETS_ALL, Qwen35Config  # noqa: E402
from models.modeling_qwen3_5 import init_qwen35_params, lora_rank_for  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from test_model_tpu import TINY  # noqa: E402


def cfg(**text):
    c = Qwen35Config.from_dict(TINY)
    return c.replace(text=text) if text else c


def _flat(tree, prefix=()):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from _flat(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def test_rank_clip_and_uniform_scale():
    t = cfg(lora_rank=8, lora_alpha=16.0).text_config
    # tiny: hidden 32, in_proj_b/a out = 4 value heads -> rank 4; scale stays alpha / r = 2
    assert lora_rank_for(t, "in_proj_b", 32, 4) == (4, 16.0 * 4 / 8)
    assert lora_rank_for(t, "q_proj", 32, 128) == (8, 16.0)
    table = LO.lora_rank_table(t)
    by = {(r["layer_type"], r["module"]): r for r in table}
    assert by[("linear_attention", "linear_attn/in_proj_a")]["rank"] == 4
    assert all(abs(r["scale"] - 2.0) < 1e-12 for r in table)
    names = {r["module"].split("/")[-1] for r in table}
    assert names == set(LORA_TARGETS_ALL)
    # the real 2B shapes: in_proj_b/a 2048 -> 16 get rank 16 at r=64
    real = Qwen35Config().replace(text=dict(lora_rank=64, lora_alpha=64.0)).text_config
    rt = {(r["layer_type"], r["module"]): r for r in LO.lora_rank_table(real)}
    assert rt[("linear_attention", "linear_attn/in_proj_b")]["rank"] == 16
    assert rt[("full_attention", "self_attn/q_proj")]["rank"] == 64
    n_params = sum(r["params_per_layer"] * r["n_layers"] for r in LO.lora_rank_table(real))
    assert 60e6 < n_params < 75e6, n_params     # ~67M LoRA params at r=64 (A-M5 stack: 67.3M)


def test_model_lora_leaves_only_on_llm_linears_and_match_init():
    c = cfg(lora_rank=8, lora_alpha=8.0)
    params = init_qwen35_params(c, jax.random.PRNGKey(0), abstract=True)
    lora_paths = {p for p, _ in _flat(dict(params)) if p[-1] in ("lora_A", "lora_B")}
    assert lora_paths
    for p in lora_paths:
        assert p[0].startswith("layers_") and p[-2] in LORA_TARGETS_ALL, p
    assert not any(p[0] in ("visual", "embed_tokens", "norm") for p in lora_paths)
    lora = LO.init_lora_params(c.text_config, jax.random.PRNGKey(1), scan_layers=False)
    got = dict(_flat(lora))
    want = {p: tuple(v.shape) for p, v in _flat(dict(params)) if p[-1] in ("lora_A", "lora_B")}
    assert set(got) == set(want)
    for p, s in want.items():
        assert tuple(got[p].shape) == s and got[p].dtype == jnp.float32, p
    # scan layout == stacked per-layer layout
    lora_scan = LO.init_lora_params(c.text_config, jax.random.PRNGKey(1), scan_layers=True)
    LO.check_lora_tree(lora_scan, c.text_config, scan_layers=True)
    shapes = jax.tree_util.tree_map(lambda x: np.zeros(x.shape, np.float32), dict(params))   # abstract -> arrays
    stacked = MT.stack_superblocks(shapes, c.text_config)
    want_scan = {p: tuple(v.shape) for p, v in _flat(stacked) if p[-1] in ("lora_A", "lora_B")}
    assert {p: tuple(v.shape) for p, v in _flat(lora_scan)} == want_scan


def test_init_values_deterministic_and_zero_b():
    t = cfg(lora_rank=8, lora_alpha=8.0, lora_init_scale=0.02).text_config
    a = LO.init_lora_params(t, jax.random.PRNGKey(3))
    b = LO.init_lora_params(t, jax.random.PRNGKey(3))
    for (pa, va), (pb, vb) in zip(_flat(a), _flat(b)):
        assert pa == pb and np.array_equal(np.asarray(va), np.asarray(vb))
    As = np.concatenate([np.asarray(v).ravel() for p, v in _flat(a) if p[-1] == "lora_A"])
    Bs = np.concatenate([np.asarray(v).ravel() for p, v in _flat(a) if p[-1] == "lora_B"])
    assert np.all(Bs == 0)
    assert 0.015 < As.std() < 0.025 and abs(As.mean()) < 2e-3


def test_targets_subset_and_checker():
    t = cfg(lora_rank=8, lora_alpha=8.0, lora_targets=("q_proj", "v_proj", "in_proj_qkv")).text_config
    lora = LO.init_lora_params(t, jax.random.PRNGKey(0), scan_layers=False)
    names = {p[-2] for p, _ in _flat(lora)}
    assert names == {"q_proj", "v_proj", "in_proj_qkv"}
    LO.check_lora_tree(lora, t, scan_layers=False)
    bad = jax.tree_util.tree_map(lambda x: x, lora)
    bad["layers_0"]["linear_attn"]["in_proj_qkv"]["lora_B"] = jnp.zeros((8, 3), jnp.float32)
    with pytest.raises(ValueError):
        LO.check_lora_tree(bad, t, scan_layers=False)
    bad2 = jax.tree_util.tree_map(lambda x: x, lora)
    bad2["layers_0"]["linear_attn"]["in_proj_qkv"]["lora_A"] = bad2["layers_0"]["linear_attn"]["in_proj_qkv"][
        "lora_A"].astype(jnp.bfloat16)
    with pytest.raises(ValueError):
        LO.check_lora_tree(bad2, t, scan_layers=False)
    with pytest.raises(ValueError):
        cfg(lora_rank=8, lora_targets=("q_proj", "patch_embed")).text_config


def test_merge_split_round_trip_and_collision():
    c = cfg(lora_rank=4, lora_alpha=4.0)
    base = init_qwen35_params(cfg(), jax.random.PRNGKey(0))
    lora = LO.init_lora_params(c.text_config, jax.random.PRNGKey(1), scan_layers=False)
    merged = LO.merge_trees(dict(base), lora)
    f, l = LO.split_lora(merged)
    assert {p for p, _ in _flat(l)} == {p for p, _ in _flat(lora)}
    assert {p for p, _ in _flat(f)} == {p for p, _ in _flat(dict(base))}
    with pytest.raises(ValueError):
        LO.merge_trees(dict(base), {"norm": {"weight": jnp.zeros(3)}})
