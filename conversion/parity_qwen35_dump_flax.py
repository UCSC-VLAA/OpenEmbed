"""Qwen3.5 Flax-port parity, FLAX side (CPU JAX env, no torch): run the converted model on the cases written by
conversion/parity_qwen35_check_hf.py and dump outputs for its ``compare`` / ``attribute`` stages.

For every case:
  1. 3-D positions from ``models.qwen35_positions.hf_position_ids`` must EQUAL the position_ids HF built itself
     (captured from HF's rotary module, HF ran with position_ids=None) at every token -> ``{case}/positions_equal``.
  2. host vision inputs (``build_vision_inputs``): pos-embed interpolation (gathered from the converted table) and
     rotary cos/sin are compared with HF's ``fast_pos_embed_interpolate`` / ``rot_pos_emb`` -> ``{case}/vis_inputs_*``.
  3. jitted ``FlaxQwen35ForEmbedding`` forward (``--dtype`` compute, params cast to ``--dtype``), output_hidden_states;
     valid tokens of: embeddings-after-vision (emb), every decoder layer, final norm; vision patch_embed / blocks /
     merger (``--vision_blocks``: via capture_intermediates); the ``<embedding>`` readout (attention_mask.sum(1) - 1).

``--dtype float64``: jax_enable_x64, float64 params and compute. The Qwen3.5 file itself has no hard float32 casts;
the imported legacy vision attention calls ``jax.nn.dot_product_attention``, whose softmax is ALWAYS float32, so in
float64 runs (only) that function is replaced by a dtype-preserving implementation of the same formula
(``einsum`` logits * scale + bias -> softmax in the input dtype -> ``einsum`` with values). float32 runs never patch.

``--bisect_from HF.npz`` (an ``hf-run --capture_layer N`` output): per-sub-op attribution of ONE GDN decoder layer
instead of the model forward. Every sub-op is fed HF's own float32 input for that sub-op and three outputs are compared:
HF float32 (captured), Flax float32, and the exact float64 value of the same op on the same input:
  input_layernorm, in_proj_{qkv,z,a,b}, conv1d+silu, gates (beta, g), kernel (Flax chunked C=64 / C=L / scan, HF
  chunk / one-chunk / recurrent), gated RMSNorm, out_proj, post_attention_layernorm, MLP, residual sums, and the
  chained layer.

  JAX_PLATFORMS=cpu ~/envs/jaxcpu/bin/python conversion/parity_qwen35_dump_flax.py \
      --params tiny.msgpack --config DIR/config.json --inputs DIR/inputs.npz --out DIR/flax_outputs.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for p in (HERE, os.path.join(REPO, "src")):
    if p not in sys.path:
        sys.path.insert(0, p)


def install_float64_dot_product_attention():
    """Replace ``jax.nn.dot_product_attention`` by a dtype-preserving version for float64 inputs (float64 runs only).

    Same formula as jax's xla implementation (``_dot_product_attention_core`` without masks/seq lengths), minus its
    ``astype(float32)`` before the softmax. Non-float64 inputs are delegated to the original unchanged."""
    import jax
    import jax.numpy as jnp

    orig = jax.nn.dot_product_attention
    if getattr(orig, "_qwen35_f64", False):
        return

    def dpa(query, key, value, bias=None, mask=None, *, scale=None, is_causal=False, query_seq_lengths=None,
            key_value_seq_lengths=None, local_window_size=None, implementation=None):
        if jnp.result_type(query) != jnp.float64:
            return orig(query, key, value, bias=bias, mask=mask, scale=scale, is_causal=is_causal,
                        query_seq_lengths=query_seq_lengths, key_value_seq_lengths=key_value_seq_lengths,
                        local_window_size=local_window_size, implementation=implementation)
        if (mask is not None or is_causal or query_seq_lengths is not None or key_value_seq_lengths is not None
                or local_window_size is not None):
            raise NotImplementedError("float64 dot_product_attention override: bias-only calls")
        B, T, N, H = query.shape
        K = key.shape[2]
        if K != N:
            raise NotImplementedError("float64 dot_product_attention override: no GQA (vision tower only)")
        scale = H ** -0.5 if scale is None else scale
        logits = jnp.einsum("BTNH,BSNH->BNTS", query, key) * jnp.asarray(scale, query.dtype)
        if bias is not None:
            logits = logits + bias
        probs = jax.nn.softmax(logits, axis=-1)
        return jnp.einsum("BNTS,BSNH->BTNH", probs, value)

    dpa._qwen35_f64 = True
    jax.nn.dot_product_attention = dpa


# ======================================================================================================================
# per-sub-op bisect of one GDN layer
# ======================================================================================================================
def _stats(ref, got):
    ref = np.asarray(ref, np.float64)
    got = np.asarray(got, np.float64)
    assert ref.shape == got.shape, (ref.shape, got.shape)
    d = np.abs(ref - got)
    r = ref.reshape(-1, ref.shape[-1])
    g = got.reshape(-1, got.shape[-1])
    cos = (r * g).sum(-1) / np.maximum(np.linalg.norm(r, axis=-1) * np.linalg.norm(g, axis=-1), 1e-300)
    return dict(max_abs=float(d.max()), rel=float(d.max() / max(np.abs(ref).max(), 1e-300)), min_cos=float(cos.min()))


def run_bisect(a, cfg, params):
    import jax
    import jax.numpy as jnp

    from models.gated_delta_rule import (gated_rms_norm, gdn_mixer_core, gdr_packed_chunked, gdr_packed_scan,
                                         segment_causal_conv1d, softplus_torch)
    from models.modeling_qwen3_5 import FlaxQwen35DecoderLayer, FlaxQwen35MLP, rms_norm_one_plus

    assert jax.config.jax_enable_x64, "bisect needs --dtype float64 (x64) for the exact references"
    hf = np.load(a.bisect_from)
    inp = np.load(a.inputs)
    meta = json.loads(str(hf["meta_json"]))
    layer = int(meta["capture_layer"])
    assert meta["dtype"] == "float32", "bisect_from must be a float32 hf-run capture"
    t = cfg.text_config
    lp = params[f"layers_{layer}"]
    eps = t.rms_norm_eps
    f32, f64 = jnp.float32, jnp.float64
    P = lambda tree, d: jax.tree_util.tree_map(lambda x: jnp.asarray(x, d), tree)
    report = dict(layer=layer, bisect_from=os.path.abspath(a.bisect_from), cases={})
    cases = sorted({k.split("/")[0] for k in hf.files if "/cap/" in k})
    for case in cases:
        cap = {k.split("/cap/")[1]: hf[k] for k in hf.files if k.startswith(f"{case}/cap/")}
        am = inp[f"{case}/attention_mask"].astype(np.int32)
        mask = am.astype(bool)
        B, L = am.shape
        rows = {}

        def add(name, hf_out, flax32, exact, valid=True):
            sel = (lambda x: np.asarray(x)[mask]) if valid else (lambda x: np.asarray(x))
            h, f, e = sel(hf_out), sel(flax32), sel(exact)
            rows[name] = dict(hf_vs_flax32=_stats(h, f), hf32_vs_exact=_stats(e, h), flax32_vs_exact=_stats(e, f))
            assert np.asarray(flax32).dtype == np.float32, (name, np.asarray(flax32).dtype)

        x_in = cap["x_in"]
        # 1 input RMSNorm (1 + w)
        w = lp["input_layernorm"]["weight"]
        add("input_layernorm", cap["ln_in"], rms_norm_one_plus(jnp.asarray(x_in, f32), jnp.asarray(w, f32), eps),
            rms_norm_one_plus(jnp.asarray(x_in, f64), jnp.asarray(w, f64), eps))
        # HF masks the GDN input when B > 1 and L > 1
        want_la_in = cap["ln_in"] * am[:, :, None] if (B > 1 and L > 1) else cap["ln_in"]
        rows["padding_mask_applied"] = dict(max_abs=float(np.max(np.abs(cap["la_in"] - want_la_in))))
        # 2 projections
        la = lp["linear_attn"]
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
            K = la[name]["kernel"]
            add(name, cap[name], jnp.asarray(cap["la_in"], f32) @ jnp.asarray(K, f32),
                jnp.asarray(cap["la_in"], f64) @ jnp.asarray(K, f64))
        # 3 conv1d + silu (HF: silu(conv(x)[..., :L]))
        conv_w = la["conv1d"]["kernel"]
        hf_conv = jax.nn.silu(jnp.asarray(np.transpose(cap["conv_raw"][:, :, :L], (0, 2, 1)), f32))
        add("conv1d_silu", hf_conv, segment_causal_conv1d(jnp.asarray(cap["in_proj_qkv"], f32), jnp.asarray(conv_w, f32), am),
            segment_causal_conv1d(jnp.asarray(cap["in_proj_qkv"], f64), jnp.asarray(conv_w, f64), am))
        # 4 gates
        A_log, dt_bias = la["A_log"], la["dt_bias"]
        gate = lambda d: (-jnp.exp(jnp.asarray(A_log, d)) * softplus_torch(jnp.asarray(cap["in_proj_a"], d)
                                                                            + jnp.asarray(dt_bias, d)))
        add("gate_g", cap["k_g"], gate(f32), gate(f64))
        add("gate_beta", cap["k_beta"], jax.nn.sigmoid(jnp.asarray(cap["in_proj_b"], f32)),
            jax.nn.sigmoid(jnp.asarray(cap["in_proj_b"], f64)))
        # 5 kernel on HF's exact kernel inputs
        kin = lambda d: tuple(jnp.asarray(cap[k], d) for k in ("k_query", "k_key", "k_value", "k_g", "k_beta"))
        exact = np.asarray(gdr_packed_chunked(*kin(f64), am, chunk_size=64))
        exact_scan = np.asarray(gdr_packed_scan(*kin(f64), am))
        rows["kernel_exactness_f64"] = dict(
            flax_chunked_vs_flax_scan=_stats(exact[mask], exact_scan[mask]),
            flax_f64_vs_hf_chunk_f64=_stats(cap["ref_chunk_f64"][mask], exact[mask]),
            flax_f64_vs_hf_recurrent_f64=_stats(cap["ref_recurrent_f64"][mask], exact[mask]))
        kern = {}
        kern["flax_chunked_C64_f32"] = np.asarray(gdr_packed_chunked(*kin(f32), am, chunk_size=64))
        kern[f"flax_chunked_C{L}_f32"] = np.asarray(gdr_packed_chunked(*kin(f32), am, chunk_size=L))
        kern["flax_scan_f32"] = np.asarray(gdr_packed_scan(*kin(f32), am))
        kern["hf_chunk_C64_f32"] = cap["k_out"]
        kern["hf_chunk_one_chunk_f32"] = cap["ref_chunk_f32_one_chunk"]
        kern["hf_recurrent_f32"] = cap["ref_recurrent_f32"]
        rows["kernel_captured_equals_ref_chunk_f32"] = bool(np.array_equal(cap["k_out"], cap["ref_chunk_f32"]))
        rows["kernel_vs_exact_f64"] = {k: _stats(exact[mask], v[mask]) for k, v in kern.items()}
        rows["kernel_hf_chunk_vs_flax_chunked_f32"] = _stats(kern["hf_chunk_C64_f32"][mask], kern["flax_chunked_C64_f32"][mask])
        rows["decay_mask_conditioning"] = json.loads(str(cap["decay_stats_json"]))
        # 6 gated RMSNorm ([B*L, dv] rows)
        nw = la["norm"]["weight"]
        vm = np.repeat(mask.reshape(-1), cap["norm_in"].shape[0] // (B * L))
        g32 = gated_rms_norm(jnp.asarray(cap["norm_in"], f32), jnp.asarray(cap["norm_z"], f32), jnp.asarray(nw, f32), eps)
        g64 = gated_rms_norm(jnp.asarray(cap["norm_in"], f64), jnp.asarray(cap["norm_z"], f64), jnp.asarray(nw, f64), eps)
        rows["gated_rmsnorm"] = dict(hf_vs_flax32=_stats(cap["norm_out"][vm], np.asarray(g32)[vm]),
                                     hf32_vs_exact=_stats(np.asarray(g64)[vm], cap["norm_out"][vm]),
                                     flax32_vs_exact=_stats(np.asarray(g64)[vm], np.asarray(g32)[vm]))
        # 7 out_proj
        core = cap["norm_out"].reshape(B, L, -1)
        Ko = la["out_proj"]["kernel"]
        add("out_proj", cap["out_proj"], jnp.asarray(core, f32) @ jnp.asarray(Ko, f32), jnp.asarray(core, f64) @ jnp.asarray(Ko, f64))
        # 8 mixer core chained from HF projections (conv -> gates -> kernel -> gated norm), Flax C=64
        core_args = lambda d: (jnp.asarray(cap["in_proj_qkv"], d), jnp.asarray(cap["in_proj_z"], d),
                               jnp.asarray(cap["in_proj_a"], d), jnp.asarray(cap["in_proj_b"], d),
                               jnp.asarray(conv_w, d), jnp.asarray(A_log, d), jnp.asarray(dt_bias, d), jnp.asarray(nw, d))
        add("mixer_core_chained", core, gdn_mixer_core(*core_args(f32), am, impl="chunked", chunk_size=64,
                                                       num_k_heads=t.linear_num_key_heads, norm_eps=eps),
            gdn_mixer_core(*core_args(f64), am, impl="chunked", chunk_size=64, num_k_heads=t.linear_num_key_heads,
                           norm_eps=eps))
        # 9 residual + post-norm + MLP
        res1 = (jnp.asarray(x_in, f32) + jnp.asarray(cap["out_proj"], f32))
        wp = lp["post_attention_layernorm"]["weight"]
        add("post_attention_layernorm", cap["post_ln"], rms_norm_one_plus(res1, jnp.asarray(wp, f32), eps),
            rms_norm_one_plus(jnp.asarray(x_in, f64) + jnp.asarray(cap["out_proj"], f64), jnp.asarray(wp, f64), eps))
        mlp = lambda d: FlaxQwen35MLP(t, dtype=d).apply({"params": P(lp["mlp"], d)}, jnp.asarray(cap["post_ln"], d))
        add("mlp", cap["mlp_out"], mlp(f32), mlp(f64))
        add("layer_sum", cap["layer_out"], res1 + jnp.asarray(cap["mlp_out"], f32),
            jnp.asarray(x_in, f64) + jnp.asarray(cap["out_proj"], f64) + jnp.asarray(cap["mlp_out"], f64))
        # 10 whole layer chained from HF's layer input
        lay = lambda d: FlaxQwen35DecoderLayer(t, "linear_attention", dtype=d).apply(
            {"params": P(lp, d)}, jnp.asarray(x_in, d), None, None, None, jnp.asarray(am))
        add("layer_chained", cap["layer_out"], lay(f32), lay(f64))
        # 11 conditioning probe (float64): multiplicative input noise x * (1 + 1e-7 * N(0, 1)) -> relative output
        #    change / 1e-7 (how much a float32-sized relative rounding error at the input grows through the op)
        rng = np.random.default_rng(0)
        eps_rel = 1e-7

        def amplification(fn, *xs, valid_rows=None):
            y0 = np.asarray(fn(*(jnp.asarray(x, f64) for x in xs)))
            amps = []
            for _ in range(3):
                noisy = [np.asarray(x, np.float64) * (1.0 + eps_rel * rng.standard_normal(np.shape(x))) for x in xs]
                y1 = np.asarray(fn(*(jnp.asarray(x) for x in noisy)))
                sel = (lambda z: z[valid_rows]) if valid_rows is not None else (lambda z: z[mask])
                amps.append(_stats(sel(y0), sel(y1))["rel"] / eps_rel)
            return float(np.max(amps))

        cond = {}
        cond["input_layernorm"] = amplification(lambda x: rms_norm_one_plus(x, jnp.asarray(w, f64), eps), x_in)
        cond["conv1d_silu"] = amplification(lambda x: segment_causal_conv1d(x, jnp.asarray(conv_w, f64), am),
                                            cap["in_proj_qkv"])
        cond["kernel_wrt_qkv_g_beta"] = amplification(lambda q, k_, v, g_, b_: gdr_packed_chunked(q, k_, v, g_, b_, am),
                                                      *(cap[k] for k in ("k_query", "k_key", "k_value", "k_g", "k_beta")))
        cond["gated_rmsnorm"] = amplification(lambda x, z: gated_rms_norm(x, z, jnp.asarray(nw, f64), eps),
                                              cap["norm_in"], cap["norm_z"], valid_rows=vm)
        cond["mixer_core_wrt_projections"] = amplification(
            lambda qkv, z, a_, b_: gdn_mixer_core(qkv, z, a_, b_, jnp.asarray(conv_w, f64), jnp.asarray(A_log, f64),
                                                  jnp.asarray(dt_bias, f64), jnp.asarray(nw, f64), am, impl="chunked",
                                                  chunk_size=64, num_k_heads=t.linear_num_key_heads, norm_eps=eps),
            cap["in_proj_qkv"], cap["in_proj_z"], cap["in_proj_a"], cap["in_proj_b"])
        cond["mlp"] = amplification(lambda x: FlaxQwen35MLP(t, dtype=f64).apply({"params": P(lp["mlp"], f64)}, x),
                                    cap["post_ln"])
        cond["layer_wrt_input"] = amplification(
            lambda x: FlaxQwen35DecoderLayer(t, "linear_attention", dtype=f64).apply(
                {"params": P(lp, f64)}, x, None, None, None, jnp.asarray(am)), x_in)
        rows["conditioning_amplification_f64"] = cond
        report["cases"][case] = rows
        # print
        print(f"== bisect {case} layer {layer}: rel max-abs (hf32 vs flax32 | hf32 vs exact | flax32 vs exact)")
        for k, v in rows.items():
            if isinstance(v, dict) and "hf_vs_flax32" in v:
                print(f"  {k:26s} {v['hf_vs_flax32']['rel']:.2e} | {v['hf32_vs_exact']['rel']:.2e} | "
                      f"{v['flax32_vs_exact']['rel']:.2e}")
        print("  kernel vs exact f64 (rel): " + ", ".join(f"{k}={v['rel']:.2e}" for k, v in rows["kernel_vs_exact_f64"].items()))
        print("  kernel f64 exactness: " + ", ".join(f"{k}={v['max_abs']:.1e}" for k, v in rows["kernel_exactness_f64"].items()))
        print("  decay mask:", rows["decay_mask_conditioning"])
        print("  f64 conditioning (rel out change per rel in noise): "
              + ", ".join(f"{k}={v:.1f}" for k, v in rows["conditioning_amplification_f64"].items()))
    with open(a.out, "w") as f:
        json.dump(report, f, indent=1)
    print("BISECT_DONE", a.out)


# ======================================================================================================================
# model dump
# ======================================================================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--params", required=True, help="converted .msgpack (convert_qwen35_hf_to_flax.py)")
    ap.add_argument("--config", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True, help="output npz (bisect: output json)")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    ap.add_argument("--gdn_impl", default="chunked", choices=["chunked", "scan"])
    ap.add_argument("--gdn_chunk_size", type=int, default=64)
    ap.add_argument("--cases", default="", help="comma-separated subset of cases")
    ap.add_argument("--vision_blocks", action="store_true", help="also dump vision patch_embed / per-block outputs")
    ap.add_argument("--no_layers", action="store_true", help="only final norm + embeddings (stage wemm)")
    ap.add_argument("--bisect_from", default=None, help="hf-run --capture_layer output: per-sub-op bisect mode")
    a = ap.parse_args()

    import jax

    if a.dtype == "float64" or a.bisect_from:
        jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from convert_qwen35_hf_to_flax import load_params
    from models.configuration_qwen3_5 import Qwen35Config
    from models.modeling_qwen3_5 import FlaxQwen35ForEmbedding, build_vision_inputs
    from models.qwen35_positions import hf_position_ids

    t_all = time.time()
    cfg = Qwen35Config.from_json_file(a.config)
    cfg = cfg.replace(text=dict(gdn_impl=a.gdn_impl, gdn_chunk_size=a.gdn_chunk_size))
    t0 = time.time()
    params = load_params(a.params)
    if a.bisect_from:
        params = jax.tree_util.tree_map(lambda x: np.asarray(x).astype(np.float64), params)
        return run_bisect(a, cfg, params)
    np_dtype = np.float64 if a.dtype == "float64" else np.float32
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x).astype(np_dtype)), params)
    t_load = time.time() - t0
    if a.dtype == "float64":
        install_float64_dot_product_attention()
    jdtype = jnp.float64 if a.dtype == "float64" else jnp.float32
    module = FlaxQwen35ForEmbedding(cfg, dtype=jdtype)
    inp = np.load(a.inputs)
    meta = json.loads(str(inp["meta_json"]))
    vc = cfg.vision_config
    ids_kw = dict(spatial_merge_size=vc.spatial_merge_size if vc else 2, image_token_id=cfg.image_token_id,
                  video_token_id=cfg.video_token_id, vision_start_token_id=cfg.vision_start_token_id)
    want_layers = not a.no_layers

    def vis_filter(mdl, method_name):
        path = tuple(mdl.path) if hasattr(mdl, "path") else tuple(mdl.scope.path)
        return (method_name == "__call__" and len(path) == 2 and path[0] == "visual"
                and (path[1].isdigit() or path[1] == "patch_embed"))

    def fwd_text(prm, ids, am, pos):
        return module.apply({"params": prm}, ids, am, pos, output_hidden_states=want_layers)

    def fwd_mm(prm, ids, am, pos, pix, vi):
        if a.vision_blocks:
            return module.apply({"params": prm}, ids, am, pos, pixel_values=pix, vision_inputs=vi,
                                output_hidden_states=want_layers, capture_intermediates=vis_filter,
                                mutable=["intermediates"])
        return module.apply({"params": prm}, ids, am, pos, pixel_values=pix, vision_inputs=vi,
                            output_hidden_states=want_layers), {}

    fwd_text = jax.jit(fwd_text)
    fwd_mm = jax.jit(fwd_mm)
    out = {}
    timings = {}
    only = [c for c in a.cases.split(",") if c]
    cases = [c for c in meta["cases"] if not only or c in only]
    for case in cases:
        ids = inp[f"{case}/input_ids"].astype(np.int32)
        am = inp[f"{case}/attention_mask"].astype(np.int32)
        mask = am.astype(bool)
        has_img = f"{case}/pixel_values" in inp.files
        grid = inp[f"{case}/image_grid_thw"] if has_img else None
        pos = hf_position_ids(ids, am, grid, None, **ids_kw)
        hf_pos = inp[f"{case}/hf_position_ids"]
        out[f"{case}/positions_equal"] = np.asarray(pos.shape == hf_pos.shape and np.array_equal(pos, hf_pos))
        out[f"{case}/positions_equal_valid"] = np.asarray(
            pos.shape == hf_pos.shape and np.array_equal(pos[:, mask], hf_pos[:, mask]))
        t0 = time.time()
        if has_img:
            vi = build_vision_inputs(grid, vc, dtype=np_dtype)
            table = np.asarray(params["visual"]["pos_embed"]["embedding"], dtype=np_dtype)
            pe = [table[vi["pos_idx"][i]] * vi["pos_w"][i].astype(np_dtype)[:, None] for i in range(4)]
            out[f"{case}/vis_inputs_pos_embeds"] = pe[0] + pe[1] + pe[2] + pe[3]
            out[f"{case}/vis_inputs_rot_cos"] = vi["rot_cos"]
            out[f"{case}/vis_inputs_rot_sin"] = vi["rot_sin"]
            vi_j = {k: jnp.asarray(v) for k, v in vi.items()}
            res, inter = fwd_mm(params, ids, am, pos, inp[f"{case}/pixel_values"].astype(np.float32), vi_j)
        else:
            res, inter = fwd_text(params, ids, am, pos), {}
        res = jax.tree_util.tree_map(np.asarray, res)
        timings[case] = round(time.time() - t0, 2)
        if want_layers:
            hs = res["hidden_states"]
            out[f"{case}/emb"] = hs[0][mask]
            for i in range(len(hs) - 1):
                out[f"{case}/layer_{i}"] = hs[i + 1][mask]
        out[f"{case}/final_norm"] = res["last_hidden_state"][mask]
        out[f"{case}/embeddings"] = res["embeddings"]
        out[f"{case}/embedding_token_ok"] = res["embedding_token_ok"]
        assert res["last_hidden_state"].dtype == np_dtype, res["last_hidden_state"].dtype
        if has_img:
            out[f"{case}/vis_merger"] = res["image_embeds"]
            if inter:
                vis = inter["intermediates"]["visual"]
                out[f"{case}/vis_patch_embed"] = np.asarray(vis["patch_embed"]["__call__"][0])[0]
                for k in sorted((k for k in vis if k.isdigit()), key=int):
                    out[f"{case}/vis_block_{k}"] = np.asarray(vis[k]["__call__"][0])[0]
        print(f"[flax] {case}: ids {ids.shape} positions_equal={bool(out[f'{case}/positions_equal'])} "
              f"{timings[case]:.1f}s", flush=True)
    out["meta_json"] = json.dumps(dict(meta=meta, cases=cases, dtype=a.dtype, gdn_impl=a.gdn_impl,
                                       gdn_chunk_size=a.gdn_chunk_size, load_seconds=round(t_load, 1),
                                       timings=timings, total_seconds=round(time.time() - t_all, 1),
                                       jax=jax.__version__, x64=bool(jax.config.jax_enable_x64)))
    tmp = a.out + ".tmp.npz"
    np.savez(tmp, **out)
    os.replace(tmp, a.out)
    print("FLAX_DUMP_DONE", a.out, f"{time.time() - t_all:.1f}s")


if __name__ == "__main__":
    main()
