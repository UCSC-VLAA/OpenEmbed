"""CPU tests for src/openembed/model_tpu.py (the TPU train model) against the proven Qwen3.5 port.

Pinned:
  * functional vision tower == legacy ``FlaxQwen35ModelModule.encode_vision``: float64 exact (1e-12), float32 close,
    bins padded with masked patches == the image alone; bf16 path finite and close in cosine
  * ``vision_features_for_shard`` (bucket gather + normalize + lax.map groups + cond skip) == per-image tower
  * ``OpenEmbedQwen35LLM`` (scan and no-scan) == ``FlaxQwen35ForEmbedding`` packed readout (f64 exact, f32 close);
    LoRA B=0 bitwise == base; scan == no-scan with unstacked LoRA; "xla_sdpa" == "xla" attention
  * ``prepare_host_batch``: vision plan placement, local vision_token_index, doc gather positions, multi-host offsets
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

from models.configuration_qwen3_5 import Qwen35Config  # noqa: E402
from models.modeling_qwen3_5 import (FlaxQwen35ForEmbedding, FlaxQwen35ModelModule, build_vision_inputs,  # noqa: E402
                                     init_qwen35_params)
from models.qwen35_positions import hf_position_ids, packed_doc_last_positions, packed_position_ids  # noqa: E402
from openembed import lora as LO  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed.pixels import normalize_patches_np  # noqa: E402

IMG, VID, VS, VE, EMB, PAD = 500, 501, 502, 503, 504, 0
TOK = dict(image_token_id=IMG, video_token_id=VID, vision_start_token_id=VS)

TINY = {
    "model_type": "qwen3_5", "image_token_id": IMG, "video_token_id": VID, "vision_start_token_id": VS,
    "vision_end_token_id": VE, "embedding_token_id": EMB, "tie_word_embeddings": True,
    "text_config": {
        "vocab_size": 512, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "hidden_act": "silu", "rms_norm_eps": 1e-6,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 6,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                            "mrope_section": [2, 1, 1]},
    },
    "vision_config": {
        "depth": 2, "hidden_size": 16, "hidden_act": "gelu_pytorch_tanh", "intermediate_size": 32, "num_heads": 2,
        "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2, "temporal_patch_size": 2,
        "out_hidden_size": 32, "num_position_embeddings": 16,
    },
}


def tiny_config(**text):
    cfg = Qwen35Config.from_dict(TINY)
    return cfg.replace(text=text) if text else cfg


def _randomize(params, seed=0):
    rng = np.random.default_rng(seed)
    flat, treedef = jax.tree_util.tree_flatten_with_path(params)

    def one(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        x = np.asarray(x)
        if name.endswith("A_log"):
            v = np.log(rng.uniform(1.0, 8.0, x.shape))
        elif name.endswith("dt_bias"):
            v = rng.normal(1.0, 0.3, x.shape)
        elif x.ndim == 1:
            v = rng.normal(0.0 if not name.endswith("linear_attn/norm/weight") else 1.0, 0.2, x.shape)
            if name.endswith("scale"):
                v = v + 1.0
        elif name.endswith("embedding"):
            v = rng.normal(0, 0.5, x.shape)
        else:
            fan_in = int(np.prod(x.shape[:-1]))
            v = rng.normal(0, fan_in ** -0.5, x.shape)
        return jnp.asarray(v.astype(np.float32))

    return jax.tree_util.tree_unflatten(treedef, [one(p, x) for p, x in flat])


_P = {}


def tiny_params(seed=0):
    if seed not in _P:
        _P[seed] = _randomize(init_qwen35_params(tiny_config(), jax.random.PRNGKey(seed)), seed)
    return _P[seed]


def rand_u8(n_patches, seed):
    return np.random.default_rng(seed).integers(0, 256, (n_patches, 768), dtype=np.uint8)


def legacy_vision(params, u8, grid, dtype):
    cfg = tiny_config()
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    vi = {k: jnp.asarray(v) for k, v in build_vision_inputs([grid], cfg.vision_config, dtype=np_dtype).items()}
    mod = FlaxQwen35ModelModule(cfg, dtype=dtype)
    pix = normalize_patches_np(u8).astype(np_dtype)
    return np.asarray(mod.apply({"params": params}, jnp.asarray(pix), vi, method=FlaxQwen35ModelModule.encode_vision))


def one_image_bin(params_visual, u8, grid, Nb, precision):
    cfg = tiny_config()
    vc = cfg.vision_config
    n = u8.shape[0]
    vi = build_vision_inputs([grid], vc)
    m = vc.spatial_merge_size
    _, gh, gw = grid
    br, bc, ir, ic = np.meshgrid(np.arange(gh // m), np.arange(gw // m), np.arange(m), np.arange(m), indexing="ij")
    rc = np.stack([(br * m + ir).ravel(), (bc * m + ic).ravel()], -1).astype(np.int32)
    pad = Nb - n
    pix = np.concatenate([normalize_patches_np(u8), np.zeros((pad, 1536), np.float32)])[None]
    pidx = np.concatenate([vi["pos_idx"], np.zeros((4, pad), np.int32)], axis=1)[None]
    pw = np.concatenate([vi["pos_w"], np.zeros((4, pad), np.float32)], axis=1)[None]
    rc = np.concatenate([rc, np.zeros((pad, 2), np.int32)])[None]
    valid = (np.arange(Nb) < n)[None]
    out = MT.vision_tower_bins(params_visual, jnp.asarray(pix), jnp.asarray(pidx), jnp.asarray(pw), jnp.asarray(rc),
                               jnp.asarray(valid), vision_config=vc, precision=precision)
    return np.asarray(out)[0, : n // 4]


GRIDS = [(1, 4, 4), (1, 2, 6), (1, 6, 4)]


def test_vision_tower_float64_exact_and_padding():
    from parity_qwen35_dump_flax import install_float64_dot_product_attention

    orig = jax.nn.dot_product_attention
    try:
        with enable_x64():
            install_float64_dot_product_attention()
            p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x, np.float64)), tiny_params())
            for i, grid in enumerate(GRIDS):
                u8 = rand_u8(grid[1] * grid[2], i)
                ref = legacy_vision(p64, u8, grid, jnp.float64)
                for Nb in (u8.shape[0], u8.shape[0] + 8, 64):
                    got = one_image_bin(p64["visual"], u8, grid, Nb, "f64")
                    assert got.dtype == np.float64
                    err = float(np.max(np.abs(got - ref)))
                    assert err <= 1e-12, (grid, Nb, err)
    finally:
        jax.nn.dot_product_attention = orig


def test_vision_tower_float32_and_bf16():
    p = tiny_params()
    for i, grid in enumerate(GRIDS):
        u8 = rand_u8(grid[1] * grid[2], 10 + i)
        ref = legacy_vision(p, u8, grid, jnp.float32)
        got = one_image_bin(p["visual"], u8, grid, 64, "f32")
        rel = float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))
        assert rel <= 2e-6, (grid, rel)
        p16 = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), p)
        g16 = one_image_bin(p16["visual"], u8, grid, 64, "bf16").astype(np.float64)
        assert np.isfinite(g16).all()
        cos = (g16 * ref).sum(-1) / np.linalg.norm(g16, axis=-1) / np.linalg.norm(ref, axis=-1)
        assert cos.min() > 0.99, cos.min()


def _slot_bucket(size, images, vc):
    """images: list of (u8 [n, 768], grid) or None (empty slot) -> slot-format bucket dict."""
    nb = len(images)
    bk = {"u8": np.zeros((nb, size, 768), np.uint8), "npatch": np.zeros((nb,), np.int32),
          "pos_idx": np.zeros((nb, size, 4), np.int32), "pos_w": np.zeros((nb, size, 4), np.float32),
          "rc": np.zeros((nb, size, 2), np.int32)}
    cache = {}
    for j, im in enumerate(images):
        if im is None:
            continue
        u8, grid = im
        n = u8.shape[0]
        aux = MT._grid_aux(grid, vc, cache)
        bk["u8"][j, :n] = u8
        bk["npatch"][j] = n
        bk["pos_idx"][j, :n] = aux["pos_idx"]
        bk["pos_w"][j, :n] = aux["pos_w"]
        bk["rc"][j, :n] = aux["rc"]
    return {k: jnp.asarray(v) for k, v in bk.items()}


def test_vision_features_for_shard_buckets_groups_and_skip():
    p = tiny_params()
    vc = tiny_config().vision_config
    grids = [(1, 4, 4), (1, 2, 2), (1, 4, 6), (1, 2, 4)]
    ims = [(rand_u8(g[1] * g[2], 20 + i), g) for i, g in enumerate(grids)]
    refs = [legacy_vision(p, u8, g, jnp.float32) for u8, g in ims]
    # bucket 16: images 0 (16) and 1 (4) + two empty slots; bucket 24: image 2 (24) and 3 (8, overflow) + empty
    buckets = [_slot_bucket(16, [ims[0], ims[1], None, None], vc), _slot_bucket(24, [ims[2], ims[3], None], vc)]
    n = [g[1] * g[2] for g in grids]
    for group, skip in ((1, True), (2, True), (2, False), (4, True)):
        feats = np.asarray(MT.vision_features_for_shard(p["visual"], buckets, vision_config=vc, precision="f32",
                                                        group=group, skip_empty=skip))
        assert feats.shape == (4 * 4 + 3 * 6, 32)
        for base, i in ((0, 0), (4, 1), (16, 2), (22, 3)):
            got = feats[base: base + n[i] // 4]
            assert np.max(np.abs(got - refs[i])) <= 2e-6 * np.max(np.abs(refs[i])), (group, skip, i)
        if skip and group <= 2:   # groups made only of empty slots are skipped (zeros)
            assert np.all(feats[8:16] == 0) and np.all(feats[28:34] == 0)


# ----------------------------------------------------------------------------------------------------------- LLM
DOCS = [([5, 17, 99, 250, 7, EMB], []), ([11, VS] + [IMG] * 4 + [VE, 42, EMB], [(1, 4, 4)]),
        ([301, 302, 303, 304, 305, 306, 307, EMB], []), ([VS] + [IMG] * 2 + [VE, 33, 44, EMB], [(1, 2, 4)]),
        ([9, 8, 7, 6, EMB], [])]
ROWS = [[0, 1, 2], [3, 4]]
L_PACK = 26


def packed_inputs():
    ids = np.full((2, L_PACK), PAD, np.int32)
    seg = np.zeros((2, L_PACK), np.int32)
    grids, spans = [], []
    for b, docs in enumerate(ROWS):
        p_ = 0
        for k, d in enumerate(docs, start=1):
            d_ids, d_grids = DOCS[d]
            ids[b, p_:p_ + len(d_ids)] = d_ids
            seg[b, p_:p_ + len(d_ids)] = k
            grids += d_grids
            spans.append((b, k - 1, p_, p_ + len(d_ids), d))
            p_ += len(d_ids)
    pos = packed_position_ids(ids, seg, grids or None, **TOK)
    return ids, seg, pos, grids, spans


def run_reference(params, dtype, grids, feats_by_image):
    """FlaxQwen35ForEmbedding packed with precomputed image features (row-major insertion)."""
    cfg = tiny_config()
    ids, seg, pos, _, _ = packed_inputs()
    dep = packed_doc_last_positions(seg, 3)
    mod = FlaxQwen35ForEmbedding(cfg, dtype=dtype)
    out = mod.apply({"params": params}, jnp.asarray(ids), None, jnp.asarray(pos), segment_ids=jnp.asarray(seg),
                    doc_emb_pos=jnp.asarray(dep), image_embeds=jnp.asarray(np.concatenate(feats_by_image)))
    return np.asarray(out["embeddings"]), dep


def run_train_llm(frozen, lora, dtype, feats_by_image, *, scan, impl="xla", lora_rank=0, lora_alpha=None):
    cfg = tiny_config()
    mc = MT.TrainModelConfig(attention_impl=impl, gdn_chunk_size=4, remat=True, scan_layers=scan,
                             lora_rank=lora_rank, lora_alpha=float(lora_alpha if lora_alpha else max(lora_rank, 1)))
    tcfg = MT.training_qwen35_config(cfg, mc)
    ids, seg, pos, grids, spans = packed_inputs()
    feats = np.concatenate(feats_by_image)
    vti = np.full(ids.shape, -1, np.int32)
    vti[ids == IMG] = np.arange(int((ids == IMG).sum()))
    B, L = ids.shape
    dep = packed_doc_last_positions(seg, 3)
    flat = np.where(dep >= 0, np.arange(B)[:, None] * L + dep, -1).reshape(-1)
    llm = MT.OpenEmbedQwen35LLM(tcfg, scan_layers=scan, dtype=dtype)
    params = LO.merge_trees(frozen, lora) if lora else frozen
    emb, valid, ok, ntok = llm.apply({"params": params}, jnp.asarray(ids), jnp.asarray(seg), jnp.asarray(pos),
                                     jnp.asarray(flat), jnp.asarray(feats), jnp.asarray(vti))
    assert bool(np.all(np.asarray(ok)))
    return np.asarray(emb).reshape(B, 3, -1), np.asarray(valid).reshape(B, 3)


def _frozen_llm(params, scan):
    t = tiny_config().text_config
    llm = {k: v for k, v in params.items() if k != "visual"}
    return MT.stack_superblocks(llm, t) if scan else llm


def _feats(dtype):
    rng = np.random.default_rng(7)
    np_dtype = np.float64 if dtype == jnp.float64 else np.float32
    return [rng.normal(0, 1, (4, 32)).astype(np_dtype), rng.normal(0, 1, (2, 32)).astype(np_dtype)]


def test_llm_matches_reference_f64_exact_scan_and_noscan():
    with enable_x64():
        p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x, np.float64)), tiny_params())
        feats = _feats(jnp.float64)
        ref, dep = run_reference(p64, jnp.float64, None, feats)
        for scan in (False, True):
            got, valid = run_train_llm(_frozen_llm(p64, scan), None, jnp.float64, feats, scan=scan)
            assert np.array_equal(valid, dep >= 0)
            assert np.max(np.abs(got - ref)) <= 1e-12, (scan, np.max(np.abs(got - ref)))


def test_llm_attention_impls_and_lora_zero_init_bitwise():
    p = tiny_params()
    feats = _feats(jnp.float32)
    ref, _ = run_reference(p, jnp.float32, None, feats)
    base = run_train_llm(_frozen_llm(p, True), None, jnp.float32, feats, scan=True, impl="xla")[0]
    assert np.max(np.abs(base - ref)) <= 1e-4       # f32, chunk 4 vs 64 + remat: rounding only (f64 test is exact)
    sdpa = run_train_llm(_frozen_llm(p, True), None, jnp.float32, feats, scan=True, impl="xla_sdpa")[0]
    assert np.max(np.abs(sdpa - base)) <= 1e-5
    t = tiny_config(lora_rank=8, lora_alpha=8.0).text_config
    lora = LO.init_lora_params(t, jax.random.PRNGKey(3), scan_layers=True)
    zero = run_train_llm(_frozen_llm(p, True), lora, jnp.float32, feats, scan=True, impl="xla", lora_rank=8)[0]
    assert np.array_equal(zero, base), float(np.max(np.abs(zero - base)))    # B = 0: exactly the base model


def test_llm_lora_scan_equals_noscan_and_merged_kernels_f64():
    with enable_x64():
        p64 = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x, np.float64)), tiny_params())
        feats = _feats(jnp.float64)
        t = tiny_config(lora_rank=8, lora_alpha=16.0).text_config
        lora = LO.init_lora_params(t, jax.random.PRNGKey(5), scan_layers=True)
        rng = np.random.default_rng(1)
        lora = jax.tree_util.tree_map(lambda x: jnp.asarray(rng.normal(0, 0.05, x.shape)), lora)   # non-zero B
        got_scan = run_train_llm(_frozen_llm(p64, True), lora, jnp.float64, feats, scan=True, lora_rank=8,
                                 lora_alpha=16.0)[0]
        lora_ns = MT.unstack_superblocks(lora, t)
        got_ns = run_train_llm(_frozen_llm(p64, False), lora_ns, jnp.float64, feats, scan=False, lora_rank=8,
                               lora_alpha=16.0)[0]
        assert np.max(np.abs(got_scan - got_ns)) <= 1e-12
        # merged kernels into a rank-0 model: same function (alpha/r = 2, in_proj_a/b rank-clipped to 4 keep scale 2)
        frozen_ns = _frozen_llm(p64, False)
        merged = LO.merged_kernels_f32(frozen_ns, lora_ns, t, scan_layers=False)
        mtree = jax.tree_util.tree_map(lambda x: x, frozen_ns)
        for path, W in merged.items():
            node = mtree
            for k in path[:-1]:
                node[k] = dict(node[k])
                node = node[k]
            node[path[-1]] = jnp.asarray(W, jnp.float64)
        # merged_kernels_f32 is float32 by design: compare at float32 precision
        got_m = run_train_llm(mtree, None, jnp.float64, feats, scan=False)[0]
        assert np.max(np.abs(got_m - got_ns)) <= 1e-5


# ----------------------------------------------------------------------------------------------------------- host batch
IDS_TINY = None


def _tiny_ids():
    from openembed import smoke_data as SD
    return SD.TokenIds(pad=0, im_start=1, im_end=2, vision_start=VS, vision_end=VE, image_pad=IMG, embedding=EMB,
                       user=3, newline=4, content_lo=10, content_hi=490)


def _v2_batch(host_index=0):
    from openembed import smoke_data as SD
    from openembed.geometry import Geometry
    from openembed.packer import StepPacker, check_batch

    g = Geometry(geometry_id="it2t", rows=8, cols=16, n_bins=4, bin_len=512, max_docs=24,
                 vision_buckets=((256, 8), (1024, 8)), image_max_tokens=256, n_shards=2).validate()
    spec = SD.SynthSpec("it2t", query_len=(8, 24), pos_len=(4, 12), n_neg=1, neg_len=(4, 12),
                        image_tokens=((64, 65, 0.5), (100, 257, 0.5)), image_budget=256)
    rows = SD.synthetic_rows(spec, 8, seed=0, step=0)                  # real Qwen3.5 ids (the packer needs them)
    res = StepPacker(g).pack(step=0, dataset_id="synthetic", rows=rows, host_index=host_index)
    assert not res.dropped and not check_batch(res.batch, g)
    return g, res.batch


def test_prepare_host_batch_v2_indices_match_packer_references():
    from openembed.packer import reference_doc_embeddings, reference_vision_scatter, vision_keys

    vc = tiny_config().vision_config
    g, batch = _v2_batch()
    out, stats = MT.prepare_host_batch(batch, g, vision_config=vc, host_index=1, n_hosts=2)
    S, bps, L, D = g.n_shards, g.n_bins // g.n_shards, g.bin_len, g.max_docs
    assert out["input_ids"].shape == (S, bps, L) and out["position_ids"].shape == (S, 3, bps, L)
    rng = np.random.default_rng(0)
    # document readout: per-shard gather at the local doc_pos == packer reference
    hidden = rng.normal(size=(g.n_bins, L, 6)).astype(np.float32)
    ref = reference_doc_embeddings(batch, g, hidden)
    hs = hidden.reshape(S, bps * L, 6)
    got = np.stack([np.where((out["doc_pos"][s] >= 0)[:, None], hs[s][np.clip(out["doc_pos"][s], 0, None)], 0)
                    for s in range(S)]).reshape(D, 6)
    assert np.array_equal(got, ref)
    # loss indices: host-major global document index + offsets
    rv, cv = out["row_valid"], out["c_valid"]
    assert np.array_equal(out["q_doc_g"][rv], batch["q_doc"][rv] + D)
    assert np.array_equal(out["c_doc_g"][cv], batch["c_doc"][cv] + D)
    assert np.array_equal(out["pos_cid"][rv], batch["pos_cid"][rv] + g.cols)
    # vision: the shard table layout of vision_features_for_shard == packer reference scatter
    feats = [rng.normal(size=(n, p // 4, 5)).astype(np.float32) for p, n in g.vision_buckets]
    ref_tok = reference_vision_scatter(batch, g, feats)
    got_tok = np.zeros((S, bps, L, 5), np.float32)
    for s in range(S):
        table = np.concatenate([f.reshape(S, n // S, p // 4, 5)[s].reshape(-1, 5)
                                for f, (p, n) in zip(feats, g.vision_buckets)])
        v = out["vision_token_index"][s]
        got_tok[s][v >= 0] = table[v[v >= 0]]
    assert np.array_equal(got_tok.reshape(g.n_bins, L, 5), ref_tok)
    # per-slot tables == build_vision_inputs of the slot's grid; npatch == prod(grid) for valid slots
    for k, (p, n) in enumerate(g.vision_buckets):
        kp, kg, kv = vision_keys(k)
        grids = batch[kg].reshape(S, n // S, 3)
        valid = batch[kv].reshape(S, n // S)
        assert np.array_equal(out[MT.vision_slot_key(k, "npatch")], np.where(valid, grids.prod(-1), 0))
        assert np.array_equal(out[MT.vision_slot_key(k, "u8")], batch[kp].reshape(S, n // S, p, 768))
        for s in range(S):
            for j in np.flatnonzero(valid[s]):
                aux = build_vision_inputs([grids[s, j]], vc)
                m = int(grids[s, j].prod())
                assert np.array_equal(out[MT.vision_slot_key(k, "pos_idx")][s, j, :m], aux["pos_idx"].T)
                assert np.array_equal(out[MT.vision_slot_key(k, "pos_w")][s, j, :m], aux["pos_w"].T)
                assert np.all(out[MT.vision_slot_key(k, "pos_w")][s, j, m:] == 0)
    assert sum(sum(u) for u in stats["vision_slots_used"]) == int(sum(batch[vision_keys(k)[2]].sum()
                                                                     for k in range(len(g.vision_buckets))))


def test_fill_vision_aux_matches_the_per_image_loop():
    """The grouped fill must write exactly what the old per-image loop wrote (mixed grids, empty slots, unsorted)."""
    vc = tiny_config().vision_config
    rng = np.random.default_rng(0)
    m = vc.spatial_merge_size
    grids = np.array([(1, m * rng.integers(1, 4), m * rng.integers(1, 4)) for _ in range(12)], np.int32)
    valid = rng.random(12) > 0.25
    grids[~valid] = 0
    npatch = np.where(valid, grids.prod(axis=1), 0).astype(np.int32)
    P = int(npatch.max())
    ref = [np.zeros((12, P, 4), np.int32), np.zeros((12, P, 4), np.float32), np.zeros((12, P, 2), np.int32)]
    for j in np.flatnonzero(valid):
        aux = MT._grid_aux(grids[j], vc, {})
        n = int(npatch[j])
        ref[0][j, :n], ref[1][j, :n], ref[2][j, :n] = aux["pos_idx"], aux["pos_w"], aux["rc"]
    got = [np.zeros_like(r) for r in ref]
    MT._fill_vision_aux(got[0], got[1], got[2], grids, valid, npatch, vc, cache={})
    for r, g in zip(ref, got):
        assert np.array_equal(r, g)
