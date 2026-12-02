"""Qwen3.5 Flax-port parity, HF side (transformers 5.2.0, CPU) + numpy comparators.

The Flax side is conversion/parity_qwen35_dump_flax.py (CPU JAX env). Subcommands:

  tiny-make   seeded random tiny Qwen3_5ForConditionalGeneration (4 layers [lin,lin,lin,full], hidden 256, GQA 4/2,
              GDN 4 key / 8 value heads with dk != dv, vision depth 2): config.json + model.safetensors, the cases
              (inputs.npz) and HF float32 per-layer outputs (hf_outputs.npz)
  hf-run      re-run HF on an EXISTING inputs.npz (tiny or base): --dtype float32|float64, --gdn_rule chunk|recurrent,
              --cases subset, --capture_layer N (sub-op tensors of one GDN layer + kernel references for the bisect)
  base        Qwen3.5-2B-Base, text + image+text cases from the real processor -> inputs.npz, hf_outputs.npz
  wemm-make   WeMM-Embedding-2B: REAL MMEB-v2 image-task samples through WeMM's own eval pipeline
              (AutoEvalPairDataset parsers -> generate_cand_dataset -> MultimodalEvalDataCollator ->
              Wemm_Embedding_process_fn -> processor), WeMMEmbedding.embedding() in float32 -> inputs.npz, rows.json,
              hf_outputs.npz
  wemm-ours   OUR src/openembed/prompt_format.py + src/openembed/image_processing.py on the same raw MMEB fields -> ours_inputs.npz
              (the Flax side runs on these) + token-id / grid / pixel mismatch report vs the HF inputs. Imports no
              torch / transformers (asserted).
  compare     numpy only: hf_outputs.npz vs flax_outputs.npz -> per-layer cosine / max-abs / relative tables, gates
  attribute   numpy only: several float32 arms (HF chunk / HF recurrent / Flax chunked / Flax scan ...) vs a float64
              truth, per layer

HF settings forced everywhere: attn_implementation="eager"; no fla / causal-conv1d fast path (module globals nulled,
every GDN layer asserted to use the torch rule + Qwen3_5RMSNormGated); attention_mask always passed; position_ids=None
(HF builds its own 3-D positions; captured from the rotary module, the Flax side asserts equality); rope_deltas reset
per forward; use_cache=False; CPU only (CUDA_VISIBLE_DEVICES="").

float64 (``--dtype float64``): HF hard-codes float32 in 14 ``.float()`` and 5 ``torch.float32`` sites of
modeling_qwen3_5.py (text rotary, RMSNorm, gated RMSNorm, GDN gates + both kernels + decay mask, eager softmax,
vision rotary). A copy of the module is exec'd with exactly those two substitutions (counts asserted) and the model is
rebuilt from it, loaded with the float32 weights and ``.double()``-ed. Float32-valued constants stay float32 on both
sides by construction (rotary ``inv_freq`` buffers are computed in float32 at init; vision pos-embed interpolation
weights come from float32 ``torch.linspace``).

  CUDA_VISIBLE_DEVICES= ~/envs/wemm52/bin/python conversion/parity_qwen35_check_hf.py tiny-make --out DIR
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from functools import partial
from typing import Dict, List, Optional

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))

IMAGE, VIDEO, VSTART, VEND, EMB, PAD = 248056, 248057, 248053, 248054, 248077, 248044

# Gates:
#   float64: the port must be the SAME function -> max-abs <= 1e-10 on every compared tensor.
#   float32: HF's own float32 chunk kernel has relative error up to ~1e-5..1e-4 vs the exact function (decay mask
#            built from cumsum differences), so an absolute max-abs gate measures HF's rounding, not the port.
#            Gate = per-layer min token cosine AND max relative error AND <embedding> cosine.
GATE_F64 = dict(max_abs=1e-10, host_max_abs=1e-12)
GATE_F32 = dict(min_cos=0.99999, max_rel=1e-4, emb_cos=0.99999, host_max_abs=1e-5)
GATE_WEMM = dict(emb_cos=0.99995)

RETARGET_EXPECTED = {"torch.float32": 5, ".float()": 14}


# ======================================================================================================================
# torch / HF helpers (imported lazily so "compare"/"attribute"/"wemm-ours" need no torch)
# ======================================================================================================================
def _torch_setup(threads: int):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (empty): the GPUs are reserved, parity is CPU")
    import torch

    torch.set_num_threads(threads)
    assert not torch.cuda.is_available()
    return torch


def _disable_fast_path(mod):
    # No fla / causal-conv1d kernels: pure torch GDN (the reference the JAX kernel was verified against).
    for name in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                 "fused_recurrent_gated_delta_rule", "FusedRMSNormGated"):
        setattr(mod, name, None)
    mod.is_fast_path_available = False
    return mod


_MODULES: Dict[str, object] = {}


def _hf_module(dtype: str = "float32"):
    """The HF qwen3_5 modeling module (float32 = stock) or its float64 retarget (see module docstring)."""
    if dtype in _MODULES:
        return _MODULES[dtype]
    import types

    import transformers.models.qwen3_5.modeling_qwen3_5 as mod

    if dtype == "float32":
        _MODULES[dtype] = _disable_fast_path(mod)
        return mod
    if dtype != "float64":
        raise ValueError(dtype)
    with open(mod.__file__) as f:
        src = f.read()
    counts = {k: src.count(k) for k in RETARGET_EXPECTED}
    if counts != RETARGET_EXPECTED:
        raise AssertionError(f"float32 cast sites changed in {mod.__file__}: {counts} != {RETARGET_EXPECTED}")
    lines = [(i + 1, ln.strip()) for i, ln in enumerate(src.splitlines())
             if "torch.float32" in ln or ".float()" in ln]
    new_src = src.replace("torch.float32", "torch.float64").replace(".float()", ".double()")
    name = mod.__name__ + "_f64"
    m = types.ModuleType(name)
    m.__file__ = mod.__file__  # same line numbers (only in-line substitutions), inspect.getsource keeps working
    m.__package__ = mod.__package__
    sys.modules[name] = m
    exec(compile(new_src, mod.__file__, "exec"), m.__dict__)
    m.RETARGET_LINES = lines
    _MODULES[dtype] = _disable_fast_path(m)
    return m


def _check_hf_model(model, mod, rule):
    lm = model.model.language_model
    n_lin = 0
    for layer in lm.layers:
        if layer.layer_type == "linear_attention":
            la = layer.linear_attn
            assert la.chunk_gated_delta_rule is rule, f"GDN rule is {la.chunk_gated_delta_rule}"
            assert la.causal_conv1d_fn is None, "causal_conv1d in use"
            assert type(la.norm) is mod.Qwen3_5RMSNormGated, f"norm is {type(la.norm)}"
            n_lin += 1
    for c in (model.config, model.config.text_config, model.config.vision_config):
        assert c._attn_implementation == "eager", f"{type(c).__name__}._attn_implementation={c._attn_implementation}"
    return n_lin


def load_hf_model(torch, stage: str, model_dir: str, dtype: str = "float32", gdn_rule: str = "chunk"):
    """float32 / float64 HF model with the torch GDN fallback. Returns (model, module)."""
    mod32 = _hf_module("float32")
    m = _hf_module(dtype)
    t0 = time.time()
    if stage == "wemm":
        if dtype != "float32":
            raise NotImplementedError("wemm stage runs float32 only")
        from transformers import AutoModel

        model = AutoModel.from_pretrained(model_dir, trust_remote_code=True, dtype=torch.float32,
                                          attn_implementation="eager")
        assert hasattr(model, "embedding") and isinstance(model, mod32.Qwen3_5ForConditionalGeneration), type(model)
    elif stage == "tiny":
        from safetensors.torch import load_file
        from transformers import Qwen3_5Config

        with open(os.path.join(model_dir, "config.json")) as f:
            d = json.load(f)
        config = Qwen3_5Config(**{k: v for k, v in d.items() if k != "architectures"})
        model = m.Qwen3_5ForConditionalGeneration._from_config(config, attn_implementation="eager", dtype=torch.float32)
        missing, unexpected = model.load_state_dict(load_file(os.path.join(model_dir, "model.safetensors")),
                                                    strict=False)
        assert set(missing) <= {"lm_head.weight"} and not unexpected, (missing, unexpected)
    else:
        stock = mod32.Qwen3_5ForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32,
                                                                      attn_implementation="eager")
        if m is mod32:
            model = stock
        else:
            model = m.Qwen3_5ForConditionalGeneration._from_config(stock.config, attn_implementation="eager",
                                                                   dtype=torch.float32)
            model.load_state_dict(stock.state_dict(), strict=True)
            del stock
    if dtype == "float64":
        model = model.double()
    model.eval()
    want = {"float32": torch.float32, "float64": torch.float64}[dtype]
    assert all(p.dtype == want for p in model.parameters()), "parameter dtype"
    assert all(b.dtype == want for b in model.buffers() if b.is_floating_point()), "buffer dtype"
    rule = m.torch_chunk_gated_delta_rule if gdn_rule == "chunk" else m.torch_recurrent_gated_delta_rule
    if gdn_rule == "recurrent":
        for layer in model.model.language_model.layers:
            if layer.layer_type == "linear_attention":
                layer.linear_attn.chunk_gated_delta_rule = rule
    n_lin = _check_hf_model(model, m, rule)
    print(f"[hf] loaded {type(model).__name__} ({stage}, {dtype}, gdn={gdn_rule}) in {time.time() - t0:.1f}s, "
          f"{n_lin} GDN layers", flush=True)
    return model, m


class Recorder:
    """Forward hooks: layer-0 input (embeddings after vision insertion), every decoder layer output, final norm,
    the position_ids handed to the text rotary module, vision patch_embed / blocks / merger outputs."""

    def __init__(self, model):
        self.buf: Dict[str, object] = {}
        self.handles = []
        lm = model.model.language_model
        vis = model.model.visual
        self._pre(lm.layers[0], "emb")
        for i, layer in enumerate(lm.layers):
            self._post(layer, f"layer_{i}")
        self._post(lm.norm, "final_norm")
        self.handles.append(lm.rotary_emb.register_forward_pre_hook(self._rope_hook, with_kwargs=True))
        self._post(vis.patch_embed, "vis_patch_embed")
        for j, blk in enumerate(vis.blocks):
            self._post(blk, f"vis_block_{j}")
        self._post(vis.merger, "vis_merger")

    def _pre(self, m, name):
        def hook(mod, args, kwargs):
            self.buf[name] = (args[0] if args else kwargs["hidden_states"]).detach().clone()
        self.handles.append(m.register_forward_pre_hook(hook, with_kwargs=True))

    def _post(self, m, name):
        def hook(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            self.buf[name] = t.detach().clone()
        self.handles.append(m.register_forward_hook(hook))

    def _rope_hook(self, mod, args, kwargs):
        pid = args[1] if len(args) > 1 else kwargs["position_ids"]
        self.buf["position_ids"] = pid.detach().clone()

    def pop(self):
        b, self.buf = self.buf, {}
        return b


class GDNLayerCapture:
    """Sub-op tensors of ONE GDN decoder layer (for the per-sub-op bisect on the Flax side), dtype preserved.

    x_in (layer input), ln_in (input_layernorm), la_in (in_proj input = masked ln_in), in_proj_{qkv,z,a,b},
    conv_raw ([B, C, L+K-1] before slice/silu), kernel q/k/v/g/beta + kernel out, norm_in/norm_z/norm_out
    (gated RMSNorm, [B*L, dv]), out_proj, post_ln, mlp_out, layer_out."""

    def __init__(self, model, layer_idx: int):
        layer = model.model.language_model.layers[layer_idx]
        assert layer.layer_type == "linear_attention", f"layer {layer_idx} is {layer.layer_type}"
        la = layer.linear_attn
        self.buf: Dict[str, object] = {}
        self.handles = []
        self.la = la
        self.handles.append(layer.register_forward_pre_hook(
            lambda m, a, kw: self._set("x_in", a[0] if a else kw["hidden_states"]), with_kwargs=True))
        self.handles.append(layer.input_layernorm.register_forward_hook(lambda m, a, o: self._set("ln_in", o)))
        self.handles.append(la.in_proj_qkv.register_forward_pre_hook(lambda m, a: self._set("la_in", a[0])))
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
            self.handles.append(getattr(la, name).register_forward_hook(partial(self._post, name)))
        self.handles.append(la.conv1d.register_forward_hook(lambda m, a, o: self._set("conv_raw", o)))
        self.handles.append(la.norm.register_forward_hook(self._norm_hook))
        self.handles.append(layer.post_attention_layernorm.register_forward_hook(lambda m, a, o: self._set("post_ln", o)))
        self.handles.append(layer.mlp.register_forward_hook(lambda m, a, o: self._set("mlp_out", o)))
        self.handles.append(layer.register_forward_hook(
            lambda m, a, o: self._set("layer_out", o[0] if isinstance(o, tuple) else o)))
        self.rule = la.chunk_gated_delta_rule

        def rule(query, key, value, g=None, beta=None, **kw):
            for k, v in (("k_query", query), ("k_key", key), ("k_value", value), ("k_g", g), ("k_beta", beta)):
                self._set(k, v)
            out = self.rule(query, key, value, g=g, beta=beta, **kw)
            self._set("k_out", out[0])
            return out

        la.chunk_gated_delta_rule = rule

    def _set(self, name, t):
        self.buf[name] = t.detach().clone()

    def _post(self, name, m, a, o):
        self._set(name, o)

    def _norm_hook(self, m, a, o):
        self._set("norm_in", a[0])
        self._set("norm_z", a[1])
        self._set("norm_out", o)

    def close(self):
        for h in self.handles:
            h.remove()
        self.la.chunk_gated_delta_rule = self.rule

    def pop(self):
        b, self.buf = self.buf, {}
        return {k: v.numpy() for k, v in b.items()}


def kernel_references(torch, cap: Dict[str, np.ndarray], chunk_size: int = 64) -> Dict[str, np.ndarray]:
    """HF kernels on the captured kernel inputs: chunk f32 (== captured when the run is f32), chunk f32 with one
    chunk, recurrent f32, chunk f64, recurrent f64; plus the decay-mask conditioning of HF's chunk rule."""
    m32, m64 = _hf_module("float32"), _hf_module("float64")
    t = {k: torch.as_tensor(cap[k]) for k in ("k_query", "k_key", "k_value", "k_g", "k_beta")}
    f = lambda d: {k: v.to(d) for k, v in t.items()}
    L = t["k_query"].shape[1]
    out = {}
    with torch.no_grad():
        a = f(torch.float32)
        out["ref_chunk_f32"] = m32.torch_chunk_gated_delta_rule(
            a["k_query"], a["k_key"], a["k_value"], g=a["k_g"], beta=a["k_beta"], chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=True)[0].numpy()
        out["ref_chunk_f32_one_chunk"] = m32.torch_chunk_gated_delta_rule(
            a["k_query"], a["k_key"], a["k_value"], g=a["k_g"], beta=a["k_beta"], chunk_size=L,
            use_qk_l2norm_in_kernel=True)[0].numpy()
        out["ref_recurrent_f32"] = m32.torch_recurrent_gated_delta_rule(
            a["k_query"], a["k_key"], a["k_value"], a["k_g"], a["k_beta"], None, False, True)[0].numpy()
        b = f(torch.float64)
        out["ref_chunk_f64"] = m64.torch_chunk_gated_delta_rule(
            b["k_query"], b["k_key"], b["k_value"], g=b["k_g"], beta=b["k_beta"], chunk_size=chunk_size,
            use_qk_l2norm_in_kernel=True)[0].numpy()
        out["ref_recurrent_f64"] = m64.torch_recurrent_gated_delta_rule(
            b["k_query"], b["k_key"], b["k_value"], b["k_g"], b["k_beta"], None, False, True)[0].numpy()
    # decay-mask conditioning: HF builds exp(G_i - G_j) from a per-chunk cumsum G (float32) -> cancellation
    g = cap["k_g"].astype(np.float64).transpose(0, 2, 1)  # [B, H, L]
    B, H, _ = g.shape
    pad = (chunk_size - L % chunk_size) % chunk_size
    g = np.pad(g, ((0, 0), (0, 0), (0, pad))).reshape(B, H, -1, chunk_size)
    G64 = np.cumsum(g, -1)
    G32 = np.cumsum(g.astype(np.float32), -1, dtype=np.float32)
    i, j = np.tril_indices(chunk_size)
    d64 = np.exp(G64[..., i] - G64[..., j])
    d32 = np.exp((G32[..., i] - G32[..., j]).astype(np.float64))
    sel = d64 > 1e-3
    rel = np.abs(d32 - d64)[sel] / d64[sel]
    out["decay_stats_json"] = json.dumps(dict(
        chunk_size=chunk_size, max_abs_cumsum=float(np.abs(G64).max()), mean_g=float(cap["k_g"].mean()),
        min_g=float(cap["k_g"].min()), decay_rel_err_max=float(rel.max()) if rel.size else 0.0,
        decay_rel_err_p99=float(np.quantile(rel, 0.99)) if rel.size else 0.0, n_decay_entries_gt_1e3=int(sel.sum())))
    return out


def _np(t):
    return t.detach().cpu().numpy()


def _valid_tokens(t, mask):
    """[B, L, D] -> [n_valid, D] (row-major), dtype preserved."""
    return np.ascontiguousarray(_np(t)[np.asarray(mask).astype(bool)])


def run_hf_case(torch, model, rec, case: Dict[str, np.ndarray], *, per_layer=True, vision_blocks=True):
    model.model.rope_deltas = None
    ids = torch.as_tensor(case["input_ids"], dtype=torch.long)
    am = torch.as_tensor(case["attention_mask"], dtype=torch.long)
    kw = {}
    if "pixel_values" in case:
        kw = dict(pixel_values=torch.as_tensor(case["pixel_values"], dtype=torch.float32),
                  image_grid_thw=torch.as_tensor(case["image_grid_thw"], dtype=torch.long))
    with torch.no_grad():
        out = model.model(input_ids=ids, attention_mask=am, use_cache=False, **kw)
    b = rec.pop()
    mask = case["attention_mask"]
    res = {"position_ids": _np(b["position_ids"]).astype(np.int64)}
    last = out.last_hidden_state
    assert torch.equal(last, b["final_norm"]), "final norm hook != last_hidden_state"
    res["final_norm"] = _valid_tokens(last, mask)
    if per_layer:
        res["emb"] = _valid_tokens(b["emb"], mask)
        n = len(model.model.language_model.layers)
        for i in range(n):
            res[f"layer_{i}"] = _valid_tokens(b[f"layer_{i}"], mask)
    if "pixel_values" in case:
        res["vis_merger"] = _np(b["vis_merger"])
        if vision_blocks:
            res["vis_patch_embed"] = _np(b["vis_patch_embed"])
            for k in [k for k in b if k.startswith("vis_block_")]:
                res[k] = _np(b[k])
        vis = model.model.visual
        grid = torch.as_tensor(case["image_grid_thw"], dtype=torch.long)
        with torch.no_grad():
            res["hf_vision_pos_embeds"] = _np(vis.fast_pos_embed_interpolate(grid))
            rot = vis.rot_pos_emb(grid)
            emb = torch.cat([rot, rot], dim=-1)
            res["hf_vision_rot_cos"] = _np(emb.cos())
            res["hf_vision_rot_sin"] = _np(emb.sin())
    # WeMM readout on the same forward: hidden at attention_mask.sum(1)-1, F.normalize
    pos = am.sum(dim=1) - 1
    res["emb_pos"] = _np(pos).astype(np.int64)
    res["embedding"] = _np(torch.nn.functional.normalize(last[torch.arange(last.shape[0]), pos.clamp(min=0)], dim=-1))
    return res


def _save_npz(path, d):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **d)
    os.replace(tmp, path)


def _pad_batch(seqs: List[List[int]], pad_id: int = PAD):
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), pad_id, dtype=np.int64)
    am = np.zeros((len(seqs), L), dtype=np.int64)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        am[i, :len(s)] = 1
    return ids, am


def _load_cases(inputs_path: str, only: Optional[List[str]] = None):
    inp = np.load(inputs_path)
    meta = json.loads(str(inp["meta_json"]))
    names = [c for c in meta["cases"] if not only or c in only]
    if only and set(only) - set(names):
        raise SystemExit(f"unknown cases {set(only) - set(names)}; have {meta['cases']}")
    cases = {}
    for name in names:
        c = {k.split("/", 1)[1]: inp[k] for k in inp.files if k.startswith(name + "/")}
        c.pop("hf_position_ids", None)
        cases[name] = c
    return meta, cases, inp


# ======================================================================================================================
# stage 1: tiny random model
# ======================================================================================================================
def tiny_config_dict():
    return {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "image_token_id": IMAGE, "video_token_id": VIDEO,
        "vision_start_token_id": VSTART, "vision_end_token_id": VEND,
        "tie_word_embeddings": True,
        "text_config": {
            "model_type": "qwen3_5_text", "vocab_size": 248320, "hidden_size": 256, "intermediate_size": 512,
            "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "full_attention_interval": 4,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "hidden_act": "silu",
            "rms_norm_eps": 1e-6, "attention_bias": False, "attn_output_gate": True,
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 32, "linear_value_head_dim": 24,
            "linear_num_key_heads": 4, "linear_num_value_heads": 8,
            "max_position_embeddings": 4096, "tie_word_embeddings": True, "mtp_num_hidden_layers": 0,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                                "mrope_section": [3, 3, 2], "mrope_interleaved": True},
        },
        "vision_config": {
            "model_type": "qwen3_5", "depth": 2, "hidden_size": 64, "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": 128, "num_heads": 2, "in_channels": 3, "patch_size": 16, "spatial_merge_size": 2,
            "temporal_patch_size": 2, "out_hidden_size": 256, "num_position_embeddings": 144,
            "deepstack_visual_indexes": [],
        },
    }


def _randomize_(torch, model, seed: int):
    """Every parameter gets seeded non-trivial values (norm weights != 1, biases != 0, ...)."""
    g = torch.Generator().manual_seed(seed)
    rn = lambda shape, std=1.0, mean=0.0: torch.randn(tuple(shape), generator=g) * std + mean
    with torch.no_grad():
        for name, p in model.named_parameters():
            s = p.shape
            if name.endswith("A_log"):
                v = torch.log(torch.rand(tuple(s), generator=g) * 15.0 + 1.0)
            elif name.endswith("dt_bias"):
                v = rn(s, 0.5, 1.0)
            elif name.endswith("linear_attn.norm.weight"):
                v = rn(s, 0.3, 1.0)                      # plain weight (gated RMSNorm)
            elif ("layernorm" in name or name.endswith("language_model.norm.weight")
                  or name.endswith("q_norm.weight") or name.endswith("k_norm.weight")):
                v = rn(s, 0.3)                           # (1 + w) RMSNorm
            elif ".visual." in name and ("norm" in name) and name.endswith("weight"):
                v = rn(s, 0.2, 1.0)                      # LayerNorm scale
            elif name.endswith("bias"):
                v = rn(s, 0.1)
            elif name.endswith("conv1d.weight"):
                v = rn(s, 0.5)
            elif name.endswith("embed_tokens.weight") or name.endswith("pos_embed.weight"):
                v = rn(s, 0.5)
            elif p.ndim >= 2:
                fan_in = int(np.prod(s[1:]))
                v = rn(s, fan_in ** -0.5)
            else:
                raise AssertionError(f"unhandled param {name} {tuple(s)}")
            p.copy_(v.to(p.dtype))


def tiny_cases(seed: int = 7):
    rng = np.random.default_rng(seed)
    patch_dim = 3 * 2 * 16 * 16

    def txt(n):
        return [int(x) for x in rng.integers(0, 240000, n)]

    def img(grid):
        t, h, w = grid
        return [VSTART] + [IMAGE] * (t * h * w // 4) + [VEND]

    def pix(grids):
        n = sum(int(np.prod(g)) for g in grids)
        return rng.uniform(-1, 1, (n, patch_dim)).astype(np.float32)

    cases = {}
    ids, am = _pad_batch([txt(149) + [EMB], txt(96) + [EMB], txt(22) + [EMB]])
    cases["text_b3_padded"] = dict(input_ids=ids, attention_mask=am)
    ids, am = _pad_batch([txt(69) + [EMB]])
    cases["text_b1"] = dict(input_ids=ids, attention_mask=am)
    g0, g1, g2 = (1, 16, 12), (1, 4, 4), (1, 6, 10)
    rows = [txt(5) + img(g0) + txt(10) + [EMB],
            txt(3) + img(g1) + txt(4) + img(g2) + txt(20) + [EMB],
            txt(30) + [EMB]]
    ids, am = _pad_batch(rows)
    cases["mm_b3_padded"] = dict(input_ids=ids, attention_mask=am, pixel_values=pix([g0, g1, g2]),
                                 image_grid_thw=np.asarray([g0, g1, g2], dtype=np.int64))
    g3 = (1, 8, 8)
    ids, am = _pad_batch([img(g3) + txt(7) + [EMB]])
    cases["mm_b1_image_first"] = dict(input_ids=ids, attention_mask=am, pixel_values=pix([g3]),
                                      image_grid_thw=np.asarray([g3], dtype=np.int64))
    return cases


def _run_cases(torch, model, cases, meta, *, per_layer=True, vision_blocks=True, capture_layer=-1,
               capture_cases=None, dtype="float32"):
    rec = Recorder(model)
    cap = GDNLayerCapture(model, capture_layer) if capture_layer >= 0 else None
    inputs, outs = {"meta_json": json.dumps(meta)}, {"meta_json": json.dumps(meta)}
    timings = {}
    for name, c in cases.items():
        t0 = time.time()
        r = run_hf_case(torch, model, rec, c, per_layer=per_layer, vision_blocks=vision_blocks)
        timings[name] = round(time.time() - t0, 2)
        if cap is not None:
            tensors = cap.pop()
            if capture_cases is None or name in capture_cases:
                for k, v in tensors.items():
                    outs[f"{name}/cap/{k}"] = v
                if dtype == "float32":
                    for k, v in kernel_references(torch, tensors).items():
                        outs[f"{name}/cap/{k}"] = v
        for k, v in c.items():
            inputs[f"{name}/{k}"] = v
        inputs[f"{name}/hf_position_ids"] = r.pop("position_ids")
        for k, v in r.items():
            outs[f"{name}/{k}"] = v
        print(f"[hf] {name}: ids {c['input_ids'].shape} valid {int(c['attention_mask'].sum())} {timings[name]:.1f}s",
              flush=True)
    if cap is not None:
        cap.close()
    outs["hf/timings_json"] = json.dumps(timings)
    return inputs, outs


def stage_tiny_make(a):
    torch = _torch_setup(a.threads)
    mod = _hf_module("float32")
    from safetensors.torch import save_file
    from transformers import Qwen3_5Config

    os.makedirs(a.out, exist_ok=True)
    d = tiny_config_dict()
    with open(os.path.join(a.out, "config.json"), "w") as f:
        json.dump(d, f, indent=1)
    config = Qwen3_5Config(**{k: v for k, v in d.items() if k != "architectures"})
    torch.manual_seed(a.seed)
    model = mod.Qwen3_5ForConditionalGeneration._from_config(config, attn_implementation="eager", dtype=torch.float32)
    model.eval()
    _randomize_(torch, model, a.seed)
    n_lin = _check_hf_model(model, mod, mod.torch_chunk_gated_delta_rule)
    inv = model.model.language_model.rotary_emb.inv_freq
    assert inv.numel() == 8, f"text inv_freq has {inv.numel()} entries, expected rotary 16/2"
    sd = {k: v.detach().contiguous() for k, v in model.state_dict().items() if k != "lm_head.weight"}
    assert torch.equal(model.lm_head.weight, sd["model.language_model.embed_tokens.weight"]), "lm_head not tied"
    save_file(sd, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
    cases = tiny_cases()
    meta = dict(stage="tiny", cases=list(cases), n_linear=n_lin, seed=a.seed, dtype="float32", gdn_rule="chunk")
    inputs, outs = _run_cases(torch, model, cases, meta)
    outs["hf/text_inv_freq"] = _np(inv)
    outs["hf/vision_inv_freq"] = _np(model.model.visual.rotary_pos_emb.inv_freq)
    _save_npz(os.path.join(a.out, "inputs.npz"), inputs)
    _save_npz(os.path.join(a.out, "hf_outputs.npz"), outs)
    print("TINY_MAKE_DONE", a.out)


def stage_hf_run(a):
    """HF on an existing inputs.npz (tiny or base) with a chosen dtype / GDN rule / case subset / capture."""
    torch = _torch_setup(a.threads)
    in_meta, cases, _ = _load_cases(a.inputs, [c for c in a.cases.split(",") if c] if a.cases else None)
    stage = in_meta["stage"]
    model, m = load_hf_model(torch, stage, a.model_dir, a.dtype, a.gdn_rule)
    meta = dict(stage=stage, cases=list(cases), dtype=a.dtype, gdn_rule=a.gdn_rule, model_dir=a.model_dir,
                inputs=os.path.abspath(a.inputs), capture_layer=a.capture_layer,
                retarget_lines=getattr(m, "RETARGET_LINES", None))
    cap_cases = [c for c in a.capture_cases.split(",") if c] if a.capture_cases else None
    _, outs = _run_cases(torch, model, cases, meta, per_layer=True, vision_blocks=(stage == "tiny" or a.vision_blocks),
                         capture_layer=a.capture_layer, capture_cases=cap_cases, dtype=a.dtype)
    outs["hf/text_inv_freq"] = _np(model.model.language_model.rotary_emb.inv_freq)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    _save_npz(a.out, outs)
    print("HF_RUN_DONE", a.out)


# ======================================================================================================================
# stage 2: Qwen3.5-2B-Base, real processor
# ======================================================================================================================
TEXTS = [
    "What is the capital of France?",
    "Paris is the capital and most populous city of France, with an estimated population of 2.1 million.",
    "How do I reverse a linked list in Python without using extra memory?",
    "def reverse(head):\n    prev = None\n    while head:\n        head.next, prev, head = prev, head, head.next\n    return prev",
    "量子计算机利用量子叠加和纠缠来并行处理信息，在某些问题上远快于经典计算机。",
    "Mapo tofu is a Sichuan dish of soft tofu simmered in a spicy, numbing sauce of chili bean paste.",
    "Which Llama 4 model variants are available?",
    "The mitochondrion is the powerhouse of the cell; it produces ATP through oxidative phosphorylation, "
    "a process that couples electron transport to the synthesis of adenosine triphosphate. " * 3,
    "2024年奥运会在哪里举办？",
    "Represent this sentence for searching relevant passages: best hiking trails near Seattle",
    "E = mc^2 relates the energy of a body at rest to its mass times the square of the speed of light.",
    "A red double-decker bus driving past Big Ben on a rainy afternoon.",
]
IMAGE_PROMPTS = ["Describe this image.", "", "What objects are in the picture?", "Retrieve images like this one.",
                 "图片里有什么？", "Is there any text in this image?"]
IMAGE_SIZES = [(320, 240), (256, 256), (448, 336), (512, 384), (640, 480), (300, 500)]


def synth_image(i: int, size):
    """Deterministic structured RGB image (gradients, shapes, text, mild noise)."""
    from PIL import Image, ImageDraw

    w, h = size
    rng = np.random.default_rng(100 + i)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = np.stack([xx / max(w - 1, 1), yy / max(h - 1, 1), 0.5 + 0.5 * np.sin((xx + yy) / (7.0 + i))], -1)
    arr = (base * 200 + rng.normal(0, 12, (h, w, 3))).clip(0, 255).astype(np.uint8)
    im = Image.fromarray(arr, "RGB")
    dr = ImageDraw.Draw(im)
    for k in range(4 + i % 3):
        x0, y0 = int(rng.integers(0, w // 2)), int(rng.integers(0, h // 2))
        x1, y1 = x0 + int(rng.integers(20, w // 2)), y0 + int(rng.integers(20, h // 2))
        col = tuple(int(c) for c in rng.integers(0, 256, 3))
        (dr.ellipse if k % 2 else dr.rectangle)([x0, y0, x1, y1], fill=col, outline=(0, 0, 0))
    dr.text((10, 10), f"sample {i}: parity", fill=(255, 255, 255))
    return im


def _batch_to_case(enc, stage, name):
    c = dict(input_ids=enc["input_ids"].numpy().astype(np.int64),
             attention_mask=enc["attention_mask"].numpy().astype(np.int64))
    if enc.get("pixel_values", None) is not None:
        pv = enc["pixel_values"]
        assert str(pv.dtype) == "torch.float32", f"{stage}/{name}: processor pixel_values dtype {pv.dtype}"
        c["pixel_values"] = pv.numpy()
        c["image_grid_thw"] = enc["image_grid_thw"].numpy().astype(np.int64)
    ids, am = c["input_ids"], c["attention_mask"]
    assert (am[:, 0] == 1).all(), f"{stage}/{name}: left padding?"
    assert all((am[i, :am[i].sum()] == 1).all() for i in range(am.shape[0])), f"{stage}/{name}: not right padded"
    c["last_token"] = ids[np.arange(ids.shape[0]), am.sum(1) - 1]
    return c


def base_cases(processor, n_text=10, n_img=5, batch_text=5, batch_img=3):
    processor.tokenizer.padding_side = "right"
    cases = {}
    for s in range(0, n_text, batch_text):
        texts = TEXTS[s:s + batch_text]
        cases[f"text_{s // batch_text}"] = _batch_to_case(
            processor(text=texts, return_tensors="pt", padding=True), "base", f"text_{s // batch_text}")

    def img_text(i):
        return f"<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>{IMAGE_PROMPTS[i]}<|im_end|>\n"

    for s in range(0, n_img, batch_img):
        idx = list(range(s, min(s + batch_img, n_img)))
        enc = processor(text=[img_text(i) for i in idx], images=[synth_image(i, IMAGE_SIZES[i]) for i in idx],
                        return_tensors="pt", padding=True)
        cases[f"image_{s // batch_img}"] = _batch_to_case(enc, "base", f"image_{s // batch_img}")
    # single-row cases for the float64 spot check
    cases["spot_text"] = _batch_to_case(processor(text=[TEXTS[10]], return_tensors="pt", padding=True), "base",
                                        "spot_text")
    enc = processor(text=[img_text(5)], images=[synth_image(5, IMAGE_SIZES[5])], return_tensors="pt", padding=True)
    cases["spot_image"] = _batch_to_case(enc, "base", "spot_image")
    return cases


def stage_base(a):
    torch = _torch_setup(a.threads)
    from transformers import AutoProcessor

    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    model, m = load_hf_model(torch, "base", a.model_dir, "float32", "chunk")
    processor = AutoProcessor.from_pretrained(a.model_dir)
    cases = base_cases(processor)
    meta = dict(stage="base", cases=list(cases), model_dir=a.model_dir, dtype="float32", gdn_rule="chunk",
                class_name=type(model).__name__, processor_class=type(processor).__name__)
    inputs, outs = _run_cases(torch, model, cases, meta, per_layer=True, vision_blocks=False)
    outs["hf/text_inv_freq"] = _np(model.model.language_model.rotary_emb.inv_freq)
    _save_npz(os.path.join(a.out, "inputs.npz"), inputs)
    _save_npz(os.path.join(a.out, "hf_outputs.npz"), outs)
    print("BASE_HF_DONE", a.out, f"{time.time() - t0:.1f}s")


# ======================================================================================================================
# stage 3: WeMM-Embedding-2B on real MMEB samples
# ======================================================================================================================
# (task, side, n): side "qry" / "cand"; text-only vs image inputs follow from the parser.
OPENEMBED_TEXT_PICKS = [("MSCOCO_t2i", "qry", 2), ("VisualNews_t2i", "qry", 2), ("VisDial", "qry", 2), ("WebQA", "qry", 2),
                   ("EDIS", "qry", 1), ("Wiki-SS-NQ", "qry", 1),
                   ("ImageNet-1K", "cand", 2), ("N24News", "cand", 1), ("HatefulMemes", "cand", 1),
                   ("OK-VQA", "cand", 1), ("TextVQA", "cand", 1), ("DocVQA", "cand", 1),
                   ("MSCOCO_i2t", "cand", 2), ("VisualNews_i2t", "cand", 1)]
OPENEMBED_IMAGE_PICKS = [("ImageNet-1K", "qry", 1), ("ImageNet-A", "qry", 1), ("N24News", "qry", 1), ("OK-VQA", "qry", 1),
                    ("ChartQA", "qry", 1), ("MSCOCO_i2t", "qry", 1), ("CIRR", "qry", 1), ("NIGHTS", "qry", 1),
                    ("MSCOCO_t2i", "cand", 1), ("RefCOCO-Matching", "cand", 1)]


def stage_wemm_make(a):
    torch = _torch_setup(a.threads)
    import yaml
    from PIL import Image

    out_dir = os.path.abspath(a.out)
    os.makedirs(out_dir, exist_ok=True)
    model_dir = os.path.abspath(os.path.expanduser(a.model_dir))
    data_basedir = os.path.abspath(os.path.expanduser(a.data_basedir))
    os.environ["MMEB_V3_DATA_DIR"] = data_basedir  # read at import by dataset_hflocal_path
    eval_root = os.path.abspath(os.path.expanduser(a.eval_root))
    sys.path.insert(0, eval_root)
    os.chdir(eval_root)
    import qwen_vl_utils
    import src.data.eval_dataset  # noqa: F401  (registers the parsers)
    import src.model.processor as wemm_proc
    from src.arguments import DataArguments, ModelArguments
    from src.constant.dataset_hflocal_path import EVAL_DATASET_HF_PATH as LOCAL_PATHS
    from src.data.collator.eval_collator import MultimodalEvalDataCollator
    from src.data.eval_dataset.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset
    from src.utils.dataset_utils import load_hf_dataset

    t_all = time.time()
    model_args = ModelArguments(model_name=model_dir, model_backbone="wemm_embedding", pooling="last", normalize=True)
    data_args = DataArguments(data_basedir=data_basedir)
    processor = wemm_proc.load_processor(model_args, data_args)
    collators = {"qry": MultimodalEvalDataCollator(processor, model_args, data_args, "qry"),
                 "cand": MultimodalEvalDataCollator(processor, model_args, data_args, "cand")}
    with open(a.yaml) as f:
        task_cfgs = yaml.safe_load(f)

    def est_tokens(path):
        with Image.open(path) as im:
            w, h = im.size
        rh, rw = qwen_vl_utils.smart_resize(h, w, factor=32, min_pixels=wemm_proc.WEMM_IMAGE_KWARGS["min_pixels"],
                                            max_pixels=wemm_proc.WEMM_IMAGE_KWARGS["max_pixels"])
        return rh * rw // (32 * 32)

    loaded = {}

    def task_data(task):
        if task not in loaded:
            cfg = dict(task_cfgs[task])
            cfg["image_root"] = os.path.join(data_basedir, cfg["image_root"])
            local_path, subset, split = LOCAL_PATHS[task]
            raw = load_hf_dataset((local_path, subset, split, "local"))
            n_rows = min(a.rows_per_task, raw.num_rows)
            raw = raw.select(range(n_rows))
            qry_ds, corpus = AutoEvalPairDataset.instantiate(model_args=model_args, data_args=data_args,
                                                             num_sample_per_subset=n_rows, **cfg)
            cand_ds = generate_cand_dataset(qry_ds, corpus)
            first = {}
            for ri in range(len(qry_ds)):
                for j, nm in enumerate(qry_ds[ri]["dataset_infos"]["cand_names"]):
                    first.setdefault(nm, (ri, j))
            loaded[task] = (cfg, raw, qry_ds, cand_ds, first)
        return loaded[task]

    def image_paths(ex_img):
        if isinstance(ex_img, list) and ex_img and isinstance(ex_img[0], dict):
            return [p for p in ex_img[0]["paths"] if p]
        return []

    def picks(task, side, n, want_image):
        cfg, raw, qry_ds, cand_ds, first = task_data(task)
        parser = cfg["dataset_parser"]
        got = []
        order = list(range(len(qry_ds) if side == "qry" else len(cand_ds)))
        # spread over the task: first, middle, last, then the rest
        order = list(dict.fromkeys([0, len(order) // 2, len(order) - 1] + order))
        for idx in order:
            if len(got) == n:
                break
            if side == "qry":
                ex = qry_ds[idx]
                r = raw[idx]
                paths = image_paths(ex["query_image"])
                fields = dict(qry_inst=r["qry_inst"], qry_text=r["qry_text"], parser_text=ex["query_text"][0])
            else:
                ex = cand_ds[idx]
                name = ex["dataset_infos"]["cand_name"]
                ri, j = first[name]
                r = raw[ri]
                paths = image_paths(ex["cand_image"])
                tgt_text = list(r["tgt_text"])
                fields = dict(tgt_inst=r.get("tgt_inst") or "", tgt_text=tgt_text[j], row_first_tgt_text=tgt_text[0],
                              parser_text=ex["cand_text"][0], cand_index=idx, row_index=ri, row_cand_index=j)
            if bool(paths) != want_image:
                continue
            if want_image and sum(est_tokens(p) for p in paths) > a.max_image_tokens:
                continue
            got.append(dict(task=task, parser=parser, dataset_name=cfg["dataset_name"], side=side,
                            image_paths=[os.path.abspath(p) for p in paths], example=ex, **fields))
        if len(got) < n:
            raise RuntimeError(f"{task}/{side}: found {len(got)} of {n} ({'image' if want_image else 'text'})")
        return got

    rows = []
    for task, side, n in OPENEMBED_TEXT_PICKS:
        rows += picks(task, side, n, False)
    for task, side, n in OPENEMBED_IMAGE_PICKS:
        rows += picks(task, side, n, True)
    model, m = load_hf_model(torch, "wemm", model_dir, "float32", "chunk")
    rec = Recorder(model)

    batches = []  # (name, side, row list)
    for kind, bs in (("text", a.batch_text), ("image", a.batch_image)):
        for side in ("qry", "cand"):
            sel = [r for r in rows if bool(r["image_paths"]) == (kind == "image") and r["side"] == side]
            for s in range(0, len(sel), bs):
                batches.append((f"{kind}_{side}_{s // bs}", side, sel[s:s + bs]))
    cases, inputs, outs, rows_json, timings = [], {}, {}, [], {}
    for name, side, brows in batches:
        enc, _infos = collators[side]([r["example"] for r in brows])
        c = _batch_to_case(enc, "wemm", name)
        assert (c["last_token"] == EMB).all(), f"{name}: last attended token is not <embedding>: {c['last_token']}"
        t0 = time.time()
        model.model.rope_deltas = None
        kw = {}
        if "pixel_values" in c:
            kw = dict(pixel_values=torch.as_tensor(c["pixel_values"]), image_grid_thw=torch.as_tensor(c["image_grid_thw"]))
        with torch.no_grad():
            e = model.embedding(input_ids=torch.as_tensor(c["input_ids"]),
                                attention_mask=torch.as_tensor(c["attention_mask"]), **kw)
        b = rec.pop()
        timings[name] = round(time.time() - t0, 2)
        outs[f"{name}/wemm_embedding"] = _np(e)
        outs[f"{name}/final_norm"] = _valid_tokens(b["final_norm"], c["attention_mask"])
        if "vis_merger" in b:
            outs[f"{name}/vis_merger"] = _np(b["vis_merger"])
        pos = c["attention_mask"].sum(1) - 1
        last = b["final_norm"]
        recomputed = torch.nn.functional.normalize(last[torch.arange(last.shape[0]), torch.as_tensor(pos)], dim=-1)
        outs[f"{name}/wemm_vs_recorded_max_abs"] = np.asarray(float((recomputed - e).abs().max()))
        for k, v in c.items():
            inputs[f"{name}/{k}"] = v
        inputs[f"{name}/hf_position_ids"] = _np(b["position_ids"]).astype(np.int64)
        for i, r in enumerate(brows):
            rj = {k: v for k, v in r.items() if k != "example"}
            rj.update(case=name, batch_row=i, n_tokens=int(c["attention_mask"][i].sum()))
            rows_json.append(rj)
        cases.append(name)
        print(f"[wemm] {name}: ids {c['input_ids'].shape} valid {int(c['attention_mask'].sum())} "
              f"{timings[name]:.1f}s", flush=True)
    meta = dict(stage="wemm", cases=cases, model_dir=model_dir, dtype="float32", gdn_rule="chunk",
                class_name=type(model).__name__, eval_root=eval_root, yaml=a.yaml, data_basedir=data_basedir,
                max_image_tokens=a.max_image_tokens, wemm_image_kwargs=dict(wemm_proc.WEMM_IMAGE_KWARGS),
                n_rows=len(rows_json), n_text_rows=sum(not r["image_paths"] for r in rows_json))
    inputs["meta_json"] = outs["meta_json"] = json.dumps(meta)
    outs["hf/timings_json"] = json.dumps(timings)
    with open(os.path.join(out_dir, "rows.json"), "w") as f:
        json.dump(dict(meta=meta, rows=rows_json), f, ensure_ascii=False, indent=1)
    _save_npz(os.path.join(out_dir, "inputs.npz"), inputs)
    _save_npz(os.path.join(out_dir, "hf_outputs.npz"), outs)
    print("OPENEMBED_HF_DONE", out_dir, f"{time.time() - t_all:.1f}s")


def stage_wemm_ours(a):
    """OUR prompt_format + image_processing on the raw fields of rows.json -> ours_inputs.npz + mismatch report."""
    sys.path.insert(0, os.path.join(REPO, "src"))
    from openembed import image_processing as ip
    from openembed import prompt_format as pf

    out_dir = os.path.abspath(a.out)
    with open(os.path.join(out_dir, "rows.json")) as f:
        rows_doc = json.load(f)
    hf = np.load(os.path.join(out_dir, "inputs.npz"))
    meta = rows_doc["meta"]
    tok = pf.load_tokenizer(a.tokenizer)
    by_case: Dict[str, list] = {}
    for r in rows_doc["rows"]:
        by_case.setdefault(r["case"], []).append(r)
    out = {"meta_json": json.dumps(dict(meta, built_by="src/openembed prompt_format + image_processing"))}
    report = dict(cases={}, token_mismatch_rows=[], grid_mismatch_images=[], pixel_mismatch_images=[],
                  text_item_examples=[])
    t0 = time.time()
    for case in meta["cases"]:
        rows = sorted(by_case[case], key=lambda r: r["batch_row"])
        seqs, pix, grids = [], [], []
        for r in rows:
            if r["side"] == "qry":
                text_item = pf.build_query_text(r["parser"], r["qry_inst"], r["qry_text"], r["dataset_name"])
                n_img = 1 if pf.query_has_image(r["parser"]) else 0
            else:
                text_item = pf.build_candidate_text(r["parser"], r["tgt_text"], r["tgt_inst"], r["dataset_name"],
                                                    r["row_first_tgt_text"])
                n_img = 1 if pf.candidate_has_image(r["parser"]) else 0
            assert n_img == len(r["image_paths"]), (r["task"], r["side"], n_img, r["image_paths"])
            counts = []
            for p in r["image_paths"]:
                pv, g = ip.preprocess_image(p)  # eval bounds: OPENEMBED_MIN_PIXELS / OPENEMBED_MAX_PIXELS
                pix.append(pv)
                grids.append(g)
                counts.append(ip.n_image_tokens(g))
            seqs.append(pf.encode(tok, text_item, counts))
            if len(report["text_item_examples"]) < 40:
                report["text_item_examples"].append(dict(task=r["task"], side=r["side"], text_item=text_item[:200]))
        ids, am = _pad_batch(seqs)
        c = dict(input_ids=ids, attention_mask=am)
        if pix:
            c["pixel_values"] = np.concatenate(pix, 0).astype(np.float32)
            c["image_grid_thw"] = np.stack(grids).astype(np.int64)
        # ---- compare with the HF pipeline's tensors
        h_ids, h_am = hf[f"{case}/input_ids"], hf[f"{case}/attention_mask"]
        crow = dict(ids_shape_equal=h_ids.shape == ids.shape, rows=[])
        for i, r in enumerate(rows):
            ours = seqs[i]
            theirs = h_ids[i, :int(h_am[i].sum())].tolist()
            eq = ours == theirs
            crow["rows"].append(dict(task=r["task"], side=r["side"], n_tokens=len(ours), ids_equal=eq))
            if not eq:
                j = next((k for k in range(min(len(ours), len(theirs))) if ours[k] != theirs[k]),
                         min(len(ours), len(theirs)))
                report["token_mismatch_rows"].append(dict(case=case, row=i, task=r["task"], side=r["side"],
                                                          first_diff=j, ours=ours[max(0, j - 3):j + 5],
                                                          hf=theirs[max(0, j - 3):j + 5], len_ours=len(ours),
                                                          len_hf=len(theirs)))
        crow["attention_mask_equal"] = bool(h_am.shape == am.shape and np.array_equal(h_am, am))
        crow["input_ids_equal"] = bool(h_ids.shape == ids.shape and np.array_equal(h_ids, ids))
        if pix:
            h_grid, h_pv = hf[f"{case}/image_grid_thw"], hf[f"{case}/pixel_values"]
            crow["grid_equal"] = bool(np.array_equal(h_grid, c["image_grid_thw"]))
            if not crow["grid_equal"]:
                report["grid_mismatch_images"].append(dict(case=case, ours=c["image_grid_thw"].tolist(),
                                                           hf=h_grid.tolist()))
            crow["pixels_bitwise_equal"] = bool(h_pv.shape == c["pixel_values"].shape
                                                and h_pv.tobytes() == c["pixel_values"].tobytes())
            crow["pixels_max_abs"] = (float(np.max(np.abs(h_pv.astype(np.float64) - c["pixel_values"])))
                                      if h_pv.shape == c["pixel_values"].shape else None)
            if not crow["pixels_bitwise_equal"]:
                report["pixel_mismatch_images"].append(dict(case=case, max_abs=crow["pixels_max_abs"]))
        report["cases"][case] = crow
        for k, v in c.items():
            out[f"{case}/{k}"] = v
        out[f"{case}/hf_position_ids"] = hf[f"{case}/hf_position_ids"]  # check value for the Flax side only
    report["n_rows"] = sum(len(v["rows"]) for v in report["cases"].values())
    report["n_token_mismatch_rows"] = len(report["token_mismatch_rows"])
    report["all_ids_equal"] = all(v["input_ids_equal"] and v["attention_mask_equal"] for v in report["cases"].values())
    report["all_pixels_bitwise"] = all(v.get("pixels_bitwise_equal", True) for v in report["cases"].values())
    report["all_grids_equal"] = all(v.get("grid_equal", True) for v in report["cases"].values())
    report["seconds"] = round(time.time() - t0, 2)
    leaked = [m for m in ("torch", "transformers") if m in sys.modules]
    report["imported_torch_or_transformers"] = leaked
    assert not leaked, f"wemm-ours must not import {leaked}"
    _save_npz(os.path.join(out_dir, "ours_inputs.npz"), out)
    with open(os.path.join(out_dir, "ours_inputs_report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "text_item_examples")}, indent=1))
    print("OPENEMBED_OURS_DONE", out_dir)


# ======================================================================================================================
# compare / attribute (numpy only)
# ======================================================================================================================
def _layer_stats(h, f):
    h = np.asarray(h, dtype=np.float64).reshape(-1, np.asarray(h).shape[-1])
    f = np.asarray(f, dtype=np.float64).reshape(-1, np.asarray(f).shape[-1])
    assert h.shape == f.shape, f"shape {h.shape} vs {f.shape}"
    nh, nf = np.linalg.norm(h, axis=-1), np.linalg.norm(f, axis=-1)
    cos = (h * f).sum(-1) / np.maximum(nh * nf, 1e-300)
    diff = np.abs(h - f)
    return dict(min_cos=float(cos.min()), mean_cos=float(cos.mean()), max_abs=float(diff.max()),
                max_abs_ref=float(np.abs(h).max()), rel=float(diff.max() / max(np.abs(h).max(), 1e-300)))


def _row_cos(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


def _layer_keys(npz, case):
    keys = ["emb"] + sorted([k.split("/", 1)[1] for k in npz.files if k.startswith(f"{case}/layer_")],
                            key=lambda s: int(s.split("_")[1])) + ["final_norm"]
    keys += sorted(k.split("/", 1)[1] for k in npz.files if k.startswith(f"{case}/vis_"))
    return [k for k in keys if f"{case}/{k}" in npz.files]


def _dtype_of(npz, fallback="float32"):
    meta = json.loads(str(npz["meta_json"])) if "meta_json" in npz.files else {}
    return meta.get("dtype") or meta.get("meta", {}).get("dtype") or fallback


def stage_compare(a):
    hf = np.load(a.hf)
    fx = np.load(a.flax)
    meta = json.loads(str(hf["meta_json"]))
    stage = meta["stage"]
    dtype = _dtype_of(hf)
    fdtype = _dtype_of(fx)
    report = dict(stage=stage, dtype=dtype, cases={}, failures=[])
    if dtype != fdtype:
        report["failures"].append(f"dtype mismatch: hf {dtype} vs flax {fdtype}")
    report["flax_meta"] = json.loads(str(fx["meta_json"])) if "meta_json" in fx.files else {}
    g = GATE_WEMM if stage == "wemm" else (GATE_F64 if dtype == "float64" else GATE_F32)
    cases = [c for c in meta["cases"] if not a.cases or c in a.cases.split(",")]
    inputs_path = a.inputs or os.path.join(os.path.dirname(os.path.abspath(a.hf)), "inputs.npz")
    inputs = np.load(inputs_path) if os.path.exists(inputs_path) else None
    for case in cases:
        rows = {}
        text_pos = None  # valid tokens that are not image placeholders (informational split for image cases)
        if inputs is not None and f"{case}/pixel_values" in inputs.files:
            ids = inputs[f"{case}/input_ids"]
            text_pos = ids[inputs[f"{case}/attention_mask"].astype(bool)] != IMAGE
        if stage == "wemm":
            e_hf, e_fx = hf[f"{case}/wemm_embedding"], fx[f"{case}/embeddings"]
            cos = _row_cos(e_hf, e_fx)
            rows["embedding"] = dict(cos_per_row=[float(x) for x in cos], min_cos=float(cos.min()),
                                     max_abs=float(np.max(np.abs(e_hf.astype(np.float64) - e_fx))))
            if cos.min() < g["emb_cos"]:
                report["failures"].append(f"{case}: embedding min cos {cos.min():.8f} < {g['emb_cos']}")
            if f"{case}/final_norm" in fx.files:
                rows["final_norm"] = _layer_stats(hf[f"{case}/final_norm"], fx[f"{case}/final_norm"])
            if f"{case}/vis_merger" in hf.files and f"{case}/vis_merger" in fx.files:
                rows["vis_merger"] = _layer_stats(hf[f"{case}/vis_merger"], fx[f"{case}/vis_merger"])
        else:
            for k in _layer_keys(hf, case):
                if f"{case}/{k}" not in fx.files:
                    report["failures"].append(f"{case}/{k}: missing on the flax side")
                    continue
                st = _layer_stats(hf[f"{case}/{k}"], fx[f"{case}/{k}"])
                rows[k] = st
                if text_pos is not None and not k.startswith("vis_") and hf[f"{case}/{k}"].shape[0] == text_pos.shape[0]:
                    tp = _layer_stats(hf[f"{case}/{k}"][text_pos], fx[f"{case}/{k}"][text_pos])
                    ip = _layer_stats(hf[f"{case}/{k}"][~text_pos], fx[f"{case}/{k}"][~text_pos])
                    st["text_positions"] = dict(min_cos=tp["min_cos"], rel=tp["rel"], max_abs=tp["max_abs"])
                    st["image_positions"] = dict(min_cos=ip["min_cos"], rel=ip["rel"], max_abs=ip["max_abs"])
                if dtype == "float64":
                    if st["max_abs"] > g["max_abs"]:
                        report["failures"].append(f"{case}/{k}: max abs {st['max_abs']:.2e} > {g['max_abs']}")
                else:
                    if st["min_cos"] < g["min_cos"]:
                        report["failures"].append(f"{case}/{k}: min cos {st['min_cos']:.9f} < {g['min_cos']}")
                    if st["rel"] > g["max_rel"]:
                        report["failures"].append(f"{case}/{k}: rel max abs {st['rel']:.2e} > {g['max_rel']}")
            e_hf = hf[f"{case}/embedding"]
            e_fx = fx[f"{case}/embeddings"] if f"{case}/embeddings" in fx.files else fx[f"{case}/embedding"]  # HF vs HF
            cos = _row_cos(e_hf, e_fx)
            emb_abs = float(np.max(np.abs(e_hf.astype(np.float64) - e_fx)))
            rows["embedding"] = dict(min_cos=float(cos.min()), max_abs=emb_abs)
            if dtype == "float64" and emb_abs > g["max_abs"]:
                report["failures"].append(f"{case}: embedding max abs {emb_abs:.2e} > {g['max_abs']}")
            if dtype != "float64" and cos.min() < g["emb_cos"]:
                report["failures"].append(f"{case}: embedding min cos {cos.min():.9f} < {g['emb_cos']}")
        for hk, fk in (("hf_vision_pos_embeds", "vis_inputs_pos_embeds"), ("hf_vision_rot_cos", "vis_inputs_rot_cos"),
                       ("hf_vision_rot_sin", "vis_inputs_rot_sin")):
            if f"{case}/{hk}" in hf.files and f"{case}/{fk}" in fx.files:
                d = float(np.max(np.abs(hf[f"{case}/{hk}"].astype(np.float64) - fx[f"{case}/{fk}"])))
                rows[fk] = dict(max_abs=d)
                lim = GATE_F64["host_max_abs"] if dtype == "float64" else GATE_F32["host_max_abs"]
                if d > lim:
                    report["failures"].append(f"{case}/{fk}: host vision input differs from HF by {d:.2e} > {lim}")
        if f"{case}/embedding_token_ok" in fx.files:
            ok = bool(np.all(fx[f"{case}/embedding_token_ok"]))
            rows["embedding_token_ok"] = ok
            if stage in ("tiny", "wemm") and not ok:
                report["failures"].append(f"{case}: gathered token is not <embedding>")
        pos_ok = fx[f"{case}/positions_equal"] if f"{case}/positions_equal" in fx.files else None
        rows["positions_equal_hf"] = None if pos_ok is None else bool(pos_ok)
        if pos_ok is not None and not bool(pos_ok):
            report["failures"].append(f"{case}: 3-D positions differ from HF")
        report["cases"][case] = rows
    if stage == "wemm":
        ours = os.path.join(os.path.dirname(os.path.abspath(a.hf)), "ours_inputs_report.json")
        if os.path.exists(ours):
            with open(ours) as f:
                o = json.load(f)
            report["input_parity"] = {k: o[k] for k in ("n_rows", "n_token_mismatch_rows", "all_ids_equal",
                                                         "all_pixels_bitwise", "all_grids_equal",
                                                         "token_mismatch_rows", "grid_mismatch_images",
                                                         "pixel_mismatch_images")}
            if not (o["all_ids_equal"] and o["all_pixels_bitwise"] and o["all_grids_equal"]):
                report["failures"].append(f"input mismatch (ours vs WeMM pipeline): ids={o['all_ids_equal']} "
                                          f"pixels={o['all_pixels_bitwise']} grids={o['all_grids_equal']}")
        else:
            report["failures"].append(f"missing {ours} (run wemm-ours)")
        allcos = [c for rows in report["cases"].values() for c in rows["embedding"]["cos_per_row"]]
        report["embedding_cos_all_rows"] = dict(n=len(allcos), min=float(min(allcos)), mean=float(np.mean(allcos)))
    split = [(c, k, st) for c, rows in report["cases"].items() for k, st in rows.items()
             if isinstance(st, dict) and "text_positions" in st]
    if split:  # informational: where does the relative error live in image cases?
        report["image_case_position_split"] = dict(
            text_positions_max_rel=max(st["text_positions"]["rel"] for _, _, st in split),
            text_positions_min_cos=min(st["text_positions"]["min_cos"] for _, _, st in split),
            image_positions_max_rel=max(st["image_positions"]["rel"] for _, _, st in split),
            image_positions_min_cos=min(st["image_positions"]["min_cos"] for _, _, st in split))
        print("image cases, position split:", report["image_case_position_split"])
    report["gates"] = g
    report["passed"] = not report["failures"]
    worst = {}
    for rows in report["cases"].values():
        for k, st in rows.items():
            if isinstance(st, dict) and "max_abs" in st:
                w = worst.setdefault("all", dict(max_abs=0.0, rel=0.0, min_cos=1.0))
                w["max_abs"] = max(w["max_abs"], st["max_abs"])
                w["rel"] = max(w["rel"], st.get("rel", 0.0))
                w["min_cos"] = min(w["min_cos"], st.get("min_cos", 1.0))
    report["worst"] = worst.get("all")
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    for case, rows in report["cases"].items():
        print(f"== {stage}[{dtype}]/{case}  positions_equal_hf={rows.get('positions_equal_hf')}  "
              f"embedding_token_ok={rows.get('embedding_token_ok')}")
        for k, st in rows.items():
            if not isinstance(st, dict):
                continue
            if "mean_cos" in st:
                print(f"  {k:22s} min_cos={st['min_cos']:.10f} max_abs={st['max_abs']:.3e} "
                      f"(|ref|max {st['max_abs_ref']:.3e}, rel {st['rel']:.2e})")
            elif "cos_per_row" in st:
                print(f"  {k:22s} min_cos={st['min_cos']:.10f} max_abs={st['max_abs']:.3e} "
                      f"per-row={['%.8f' % x for x in st['cos_per_row']]}")
            elif "min_cos" in st:
                print(f"  {k:22s} min_cos={st['min_cos']:.10f} max_abs={st['max_abs']:.3e}")
            else:
                print(f"  {k:22s} max_abs={st['max_abs']:.3e}")
    print("worst:", report["worst"])
    print("PASSED" if report["passed"] else f"FAILED ({len(report['failures'])}): " + "; ".join(report["failures"][:12]))
    return 0 if report["passed"] else 1


def stage_attribute(a):
    """Arms vs a float64 truth, per case and layer (max-abs and relative error)."""
    truth = np.load(a.truth)
    meta = json.loads(str(truth["meta_json"]))
    arms, paths = [], {}
    for spec in a.arm:
        name, path = spec.split("=", 1)
        arms.append((name, np.load(path)))
        paths[name] = os.path.abspath(path)
    report = dict(truth=os.path.abspath(a.truth), arms=paths, cases={})
    for case in meta["cases"]:
        rows = {}
        keys = _layer_keys(truth, case) + ["embedding"]
        for k in keys:
            if f"{case}/{k}" not in truth.files:
                continue
            ref = truth[f"{case}/{k}"]
            row = {}
            for name, arr in arms:
                key = f"{case}/{k}" if f"{case}/{k}" in arr.files else (f"{case}/embeddings" if k == "embedding" else None)
                if key is None or key not in arr.files:
                    continue
                st = _layer_stats(ref, arr[key])
                row[name] = dict(max_abs=st["max_abs"], rel=st["rel"], min_cos=st["min_cos"])
            rows[k] = row
        report["cases"][case] = rows
    names = [n for n, _ in arms]
    for case, rows in report["cases"].items():
        print(f"== {case}: relative max-abs error vs float64 truth ({os.path.basename(a.truth)})")
        print("  " + f"{'tensor':18s}" + "".join(f"{n:>22s}" for n in names))
        for k, row in rows.items():
            print("  " + f"{k:18s}" + "".join(f"{row[n]['rel']:>22.2e}" if n in row else f"{'-':>22s}" for n in names))
    with open(a.report, "w") as f:
        json.dump(report, f, indent=1)
    print("ATTRIBUTE_DONE", a.report)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiny-make")
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--threads", type=int, default=48)
    p = sub.add_parser("hf-run")
    p.add_argument("--model_dir", required=True, help="tiny run dir (config.json + model.safetensors) or HF model dir")
    p.add_argument("--inputs", required=True)
    p.add_argument("--out", required=True, help="output npz")
    p.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    p.add_argument("--gdn_rule", default="chunk", choices=["chunk", "recurrent"])
    p.add_argument("--cases", default="")
    p.add_argument("--capture_layer", type=int, default=-1)
    p.add_argument("--capture_cases", default="")
    p.add_argument("--vision_blocks", action="store_true", help="record vision patch_embed / every block (base)")
    p.add_argument("--threads", type=int, default=48)
    p = sub.add_parser("base")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--threads", type=int, default=48)
    p = sub.add_parser("wemm-make")
    p.add_argument("--model_dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--eval_root", default="~/WeMM-Embedding/mmeb_v3_eval")
    p.add_argument("--data_basedir", default="~/mmeb_eval/data")
    p.add_argument("--yaml", default="experiments/public/eval/image_mmeb36.yaml")
    p.add_argument("--rows_per_task", type=int, default=200)
    p.add_argument("--max_image_tokens", type=int, default=2500)
    p.add_argument("--batch_text", type=int, default=5)
    p.add_argument("--batch_image", type=int, default=2)
    p.add_argument("--threads", type=int, default=48)
    p = sub.add_parser("wemm-ours")
    p.add_argument("--out", required=True, help="the wemm-make output dir (rows.json + inputs.npz)")
    p.add_argument("--tokenizer", default=None, help="tokenizer.json (default: local_qwen35_config/tokenizer.json)")
    p = sub.add_parser("compare")
    p.add_argument("--hf", required=True)
    p.add_argument("--flax", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--cases", default="")
    p.add_argument("--inputs", default=None, help="inputs.npz (default: next to --hf) for the text/image position split")
    p = sub.add_parser("attribute")
    p.add_argument("--truth", required=True)
    p.add_argument("--arm", action="append", required=True, help="name=path.npz (repeatable)")
    p.add_argument("--report", required=True)
    a = ap.parse_args()
    if a.cmd == "tiny-make":
        stage_tiny_make(a)
    elif a.cmd == "hf-run":
        stage_hf_run(a)
    elif a.cmd == "base":
        stage_base(a)
    elif a.cmd == "wemm-make":
        stage_wemm_make(a)
    elif a.cmd == "wemm-ours":
        stage_wemm_ours(a)
    elif a.cmd == "compare":
        sys.exit(stage_compare(a))
    else:
        stage_attribute(a)


if __name__ == "__main__":
    main()
