"""Convert a HF Qwen3.5 checkpoint (Qwen3.5-2B-Base, WeMM-Embedding-2B, ...) to the Flax param tree of
``src/models/modeling_qwen3_5.py``.

Reads the safetensors files DIRECTLY (own header parser + np.memmap, bfloat16 via ``ml_dtypes``): no torch, no
transformers, no AutoModel. Runs in a plain CPU JAX env.

Output format: flax msgpack (``flax.serialization.msgpack_serialize`` of the params dict, i.e. the tree under
``{"params": ...}``) - a single file that keeps every leaf's STORED dtype (bf16 stays bf16, F32 stays F32) and
restores to numpy without orbax. Load with ``load_params(path)``. ``--orbax_dir`` additionally writes an orbax
PyTreeCheckpoint (+ commit_success.txt) for the TPU trainer's weights_path restore.

Key map (HF -> Flax):
  model.language_model.embed_tokens.weight [V, D]          -> embed_tokens/embedding                  raw
  model.language_model.norm.weight                         -> norm/weight                            raw (1+w stored raw)
  ...layers.{i}.{input_layernorm,post_attention_layernorm}.weight -> layers_{i}/<same>/weight         raw
  ...layers.{i}.mlp.{gate,up,down}_proj.weight [out, in]   -> layers_{i}/mlp/<same>/kernel [in, out]  transpose
  ...layers.{i}.linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj}.weight -> .../kernel transpose
  ...layers.{i}.linear_attn.conv1d.weight [C, 1, K]        -> layers_{i}/linear_attn/conv1d/kernel [K, C]
                                                              (gated_delta_rule.hf_conv_weight_to_jax)
  ...layers.{i}.linear_attn.{A_log,dt_bias}                -> layers_{i}/linear_attn/<same>              raw
  ...layers.{i}.linear_attn.norm.weight                    -> layers_{i}/linear_attn/norm/weight         raw
  ...layers.{i}.self_attn.{q,k,v,o}_proj.{weight,bias}     -> layers_{i}/self_attn/<same>/{kernel,bias}  transpose/raw
  ...layers.{i}.self_attn.{q,k}_norm.weight                -> layers_{i}/self_attn/<same>/weight         raw
  model.visual.patch_embed.proj.weight [O, I, T, P, P]     -> visual/patch_embed/proj/kernel [T, P, P, I, O]
  model.visual.patch_embed.proj.bias                       -> visual/patch_embed/proj/bias
  model.visual.pos_embed.weight                            -> visual/pos_embed/embedding
  model.visual.blocks.{j}.{attn.qkv,attn.proj,mlp.linear_fc1,mlp.linear_fc2}.{weight,bias}
                                                           -> visual/{j}/<attn|mlp>/<name>/{kernel,bias}
  model.visual.blocks.{j}.{norm1,norm2}.{weight,bias}      -> visual/{j}/<norm>/{scale,bias}
  model.visual.merger.norm.{weight,bias}                   -> visual/merger/norm/{scale,bias}
  model.visual.merger.linear_fc{1,2}.{weight,bias}         -> visual/merger/linear_fc{1,2}/{kernel,bias}
  (vision names/transforms are the ones of conversion/convert_pt_to_flax.py for Qwen3-VL; unit-tested against it)
DROPPED: mtp.* (multi-token-prediction head, never run) and lm_head.weight (untied in WeMM-Embedding-2B [248078, D];
unused by the embedding readout). Everything else must map, and every Flax param must be filled with the exact
shape of ``init_qwen35_params(config, abstract=True)`` - otherwise the conversion fails.

  python conversion/convert_qwen35_hf_to_flax.py --hf_dir ~/models/Qwen3.5-2B-Base --out qwen35_2b_base.msgpack
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import struct
import sys
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
if os.path.join(REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO, "src"))

TEXT_PREFIX = "model.language_model."
VISION_PREFIX = "model.visual."

_NP_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
              "I16": np.int16, "I8": np.int8, "U8": np.uint8, "BOOL": np.bool_}


def _np_dtype(st_dtype: str):
    if st_dtype == "BF16":
        import ml_dtypes  # shipped with jax
        return np.dtype(ml_dtypes.bfloat16)
    if st_dtype not in _NP_DTYPES:
        raise ValueError(f"unsupported safetensors dtype {st_dtype}")
    return np.dtype(_NP_DTYPES[st_dtype])


# ======================================================================================================================
# safetensors reading
# ======================================================================================================================
def read_safetensors_header(path: str) -> Tuple[Dict[str, dict], int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def safetensors_files(path: str) -> List[str]:
    if os.path.isfile(path):
        return [path]
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
        return [os.path.join(path, x) for x in files]
    files = sorted(x for x in os.listdir(path) if x.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors under {path}")
    return [os.path.join(path, x) for x in files]


def load_safetensors(path: str) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """``{key: read-only np.memmap view}`` (stored dtype; bf16 as ml_dtypes.bfloat16) and ``{key: st_dtype}``."""
    tensors, dtypes = {}, {}
    for fp in safetensors_files(path):
        header, base = read_safetensors_header(fp)
        mm = np.memmap(fp, dtype=np.uint8, mode="r")
        for k, meta in header.items():
            if k in tensors:
                raise ValueError(f"duplicate key {k} in {fp}")
            s, e = meta["data_offsets"]
            dt = _np_dtype(meta["dtype"])
            shape = tuple(meta["shape"])
            count = int(np.prod(shape)) if shape else 1
            if e - s != count * dt.itemsize:
                raise ValueError(f"{k}: byte size {e - s} != {count} x {dt.itemsize}")
            tensors[k] = np.frombuffer(mm, dtype=dt, count=count, offset=base + s).reshape(shape)
            dtypes[k] = meta["dtype"]
    return tensors, dtypes


# ======================================================================================================================
# key map
# ======================================================================================================================
_TEXT_RE = re.compile(r"^layers\.(\d+)\.(.+)$")
_LIN = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj")
_MLP = ("gate_proj", "up_proj", "down_proj")
_ATT = ("q_proj", "k_proj", "v_proj", "o_proj")


def map_hf_key(key: str) -> Optional[Tuple[Tuple[str, ...], str]]:
    """HF key -> ``(flax_path, transform)``; ``None`` for keys that are intentionally dropped.

    transform: ``raw`` | ``T`` (2-D transpose) | ``conv1d`` ([C,1,K] -> [K,C]) | ``conv3d`` ([O,I,T,H,W] -> [T,H,W,I,O]).
    Raises KeyError for anything unknown.
    """
    if key.startswith("mtp.") or key == "lm_head.weight":
        return None
    if key.startswith(TEXT_PREFIX):
        k = key[len(TEXT_PREFIX):]
        if k == "embed_tokens.weight":
            return ("embed_tokens", "embedding"), "raw"
        if k == "norm.weight":
            return ("norm", "weight"), "raw"
        m = _TEXT_RE.match(k)
        if m:
            layer, rest = f"layers_{int(m.group(1))}", m.group(2).split(".")
            if len(rest) == 2 and rest[0] in ("input_layernorm", "post_attention_layernorm") and rest[1] == "weight":
                return (layer, rest[0], "weight"), "raw"
            if len(rest) == 3 and rest[0] == "mlp" and rest[1] in _MLP and rest[2] == "weight":
                return (layer, "mlp", rest[1], "kernel"), "T"
            if rest[0] == "linear_attn":
                if len(rest) == 3 and rest[1] in _LIN and rest[2] == "weight":
                    return (layer, "linear_attn", rest[1], "kernel"), "T"
                if rest[1:] == ["conv1d", "weight"]:
                    return (layer, "linear_attn", "conv1d", "kernel"), "conv1d"
                if len(rest) == 2 and rest[1] in ("A_log", "dt_bias"):
                    return (layer, "linear_attn", rest[1]), "raw"
                if rest[1:] == ["norm", "weight"]:
                    return (layer, "linear_attn", "norm", "weight"), "raw"
            if rest[0] == "self_attn" and len(rest) == 3:
                if rest[1] in _ATT and rest[2] in ("weight", "bias"):
                    return (layer, "self_attn", rest[1], "kernel" if rest[2] == "weight" else "bias"), \
                        ("T" if rest[2] == "weight" else "raw")
                if rest[1] in ("q_norm", "k_norm") and rest[2] == "weight":
                    return (layer, "self_attn", rest[1], "weight"), "raw"
    elif key.startswith(VISION_PREFIX):
        k = key[len(VISION_PREFIX):]
        if k == "patch_embed.proj.weight":
            return ("visual", "patch_embed", "proj", "kernel"), "conv3d"
        if k == "patch_embed.proj.bias":
            return ("visual", "patch_embed", "proj", "bias"), "raw"
        if k == "pos_embed.weight":
            return ("visual", "pos_embed", "embedding"), "raw"
        p = k.split(".")
        if p[0] == "blocks" and len(p) == 5 and p[2] in ("attn", "mlp") and p[4] in ("weight", "bias"):
            if (p[2], p[3]) in (("attn", "qkv"), ("attn", "proj"), ("mlp", "linear_fc1"), ("mlp", "linear_fc2")):
                return ("visual", p[1], p[2], p[3], "kernel" if p[4] == "weight" else "bias"), \
                    ("T" if p[4] == "weight" else "raw")
        if p[0] == "blocks" and len(p) == 4 and p[2] in ("norm1", "norm2") and p[3] in ("weight", "bias"):
            return ("visual", p[1], p[2], "scale" if p[3] == "weight" else "bias"), "raw"
        if p[0] == "merger" and len(p) == 3:
            if p[1] == "norm" and p[2] in ("weight", "bias"):
                return ("visual", "merger", "norm", "scale" if p[2] == "weight" else "bias"), "raw"
            if p[1] in ("linear_fc1", "linear_fc2") and p[2] in ("weight", "bias"):
                return ("visual", "merger", p[1], "kernel" if p[2] == "weight" else "bias"), \
                    ("T" if p[2] == "weight" else "raw")
    raise KeyError(f"unmapped HF key: {key}")


def apply_transform(arr: np.ndarray, transform: str) -> np.ndarray:
    if transform == "raw":
        out = arr
    elif transform == "T":
        if arr.ndim != 2:
            raise ValueError(f"transpose expects 2-D, got {arr.shape}")
        out = arr.T
    elif transform == "conv1d":
        if arr.ndim != 3 or arr.shape[1] != 1:
            raise ValueError(f"conv1d expects [C, 1, K], got {arr.shape}")
        out = np.transpose(arr[:, 0, :], (1, 0))  # == gated_delta_rule.hf_conv_weight_to_jax
    elif transform == "conv3d":
        if arr.ndim != 5:
            raise ValueError(f"conv3d expects [O, I, T, H, W], got {arr.shape}")
        out = np.transpose(arr, (2, 3, 4, 1, 0))
    else:
        raise ValueError(f"unknown transform {transform}")
    return np.ascontiguousarray(out)


# ======================================================================================================================
# conversion
# ======================================================================================================================
def _flatten(tree, prefix=()):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from _flatten(v, prefix + (k,))
        else:
            yield prefix + (k,), v


def _set(tree, path, value):
    cur = tree
    for k in path[:-1]:
        cur = cur.setdefault(k, {})
    if path[-1] in cur:
        raise ValueError(f"param {'/'.join(path)} filled twice")
    cur[path[-1]] = value


def expected_param_shapes(config) -> Dict[Tuple[str, ...], Tuple[int, ...]]:
    import jax
    from models.modeling_qwen3_5 import init_qwen35_params

    abstract = init_qwen35_params(config, abstract=True)
    abstract = jax.tree_util.tree_map(lambda a: tuple(a.shape), abstract)
    return dict(_flatten(dict(abstract)))


def convert_state_dict(state: Dict[str, np.ndarray], config, *, st_dtypes: Optional[Dict[str, str]] = None,
                       dtype: Optional[str] = None, check_shapes: bool = True):
    """Map a HF state dict (numpy arrays, any dtype incl. bf16) to the Flax params dict. Returns (params, report)."""
    params: Dict = {}
    consumed, dropped = [], collections.OrderedDict()
    src_dtypes = collections.Counter()
    f32_sources = []
    target = None
    if dtype not in (None, "keep"):
        target = _np_dtype({"float32": "F32", "bfloat16": "BF16", "float16": "F16"}[dtype])
    np_to_st = {"float64": "F64", "float32": "F32", "float16": "F16", "bfloat16": "BF16", "int64": "I64",
                "int32": "I32", "int16": "I16", "int8": "I8", "uint8": "U8", "bool": "BOOL"}
    for key in sorted(state):
        arr = state[key]
        st = (st_dtypes or {}).get(key) or np_to_st.get(arr.dtype.name, arr.dtype.name)
        src_dtypes[st] += 1
        mapped = map_hf_key(key)
        if mapped is None:
            dropped[key] = [list(arr.shape), st]
            continue
        path, transform = mapped
        out = apply_transform(arr, transform)
        if target is not None and (out.dtype.kind == "f" or out.dtype.name == "bfloat16"):
            out = out.astype(target)
        _set(params, path, out)
        consumed.append(key)
        if st == "F32":
            f32_sources.append(key)
    report = dict(
        n_keys=len(state), n_consumed=len(consumed), n_dropped=len(dropped), dropped=dropped,
        source_dtypes=dict(src_dtypes), f32_source_keys=f32_sources,
    )
    flat = dict(_flatten(params))
    report["n_params_leaves"] = len(flat)
    report["n_param_elements"] = int(sum(int(np.prod(v.shape)) for v in flat.values()))
    report["param_dtypes"] = dict(collections.Counter(v.dtype.name for v in flat.values()))
    report["f32_param_leaves"] = sorted("/".join(p) for p, v in flat.items() if v.dtype == np.float32)
    if check_shapes:
        exp = expected_param_shapes(config)
        missing = sorted("/".join(p) for p in exp if p not in flat)
        extra = sorted("/".join(p) for p in flat if p not in exp)
        wrong = sorted(f"{'/'.join(p)}: got {flat[p].shape} want {exp[p]}" for p in exp
                       if p in flat and tuple(flat[p].shape) != tuple(exp[p]))
        if missing or extra or wrong:
            raise ValueError(f"param tree mismatch: missing={missing[:20]} ({len(missing)}), "
                             f"extra={extra[:20]} ({len(extra)}), wrong_shape={wrong[:20]} ({len(wrong)})")
        report["expected_leaves"] = len(exp)
    return params, report


def save_params(params, path: str):
    from flax import serialization

    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(serialization.msgpack_serialize(params))
    os.replace(tmp, path)


def load_params(path: str):
    from flax import serialization

    with open(path, "rb") as f:
        return serialization.msgpack_restore(f.read())


def save_orbax(params, out_dir: str):
    import orbax.checkpoint as ocp
    from flax.training import orbax_utils

    out_dir = os.path.abspath(out_dir)
    ckptr = ocp.PyTreeCheckpointer()
    ckptr.save(out_dir, params, save_args=orbax_utils.save_args_from_target(params), force=True)
    with open(os.path.join(out_dir, "commit_success.txt"), "w") as f:
        f.write(f'{{"timestamp": {time.time()}}}')


def convert(hf_dir: str, out: str, *, config_path: Optional[str] = None, dtype: Optional[str] = None,
            report_path: Optional[str] = None, orbax_dir: Optional[str] = None):
    from models.configuration_qwen3_5 import Qwen35Config

    t0 = time.time()
    config_path = config_path or os.path.join(hf_dir, "config.json")
    config = Qwen35Config.from_json_file(config_path)
    state, st_dtypes = load_safetensors(hf_dir)
    t_read = time.time() - t0
    params, report = convert_state_dict(state, config, st_dtypes=st_dtypes, dtype=dtype)
    t_conv = time.time() - t0 - t_read
    if out:
        save_params(params, out)
    if orbax_dir:
        save_orbax(params, orbax_dir)
    report.update(hf_dir=os.path.abspath(hf_dir), out=os.path.abspath(out) if out else None, config=config_path,
                  dtype=dtype or "keep", seconds=dict(read=round(t_read, 2), convert=round(t_conv, 2),
                                                      total=round(time.time() - t0, 2)),
                  vocab_size=config.text_config.vocab_size, tie_word_embeddings=config.tie_word_embeddings)
    if report_path:
        with open(report_path, "w") as f:
            json.dump(report, f, indent=1)
    return params, report


def main(argv: Optional[Iterable[str]] = None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--hf_dir", required=True, help="dir with config.json + *.safetensors (or a single file)")
    ap.add_argument("--out", required=True, help="output .msgpack path")
    ap.add_argument("--config", default=None, help="config.json (default: <hf_dir>/config.json)")
    ap.add_argument("--dtype", default="keep", choices=["keep", "float32", "bfloat16", "float16"])
    ap.add_argument("--report", default=None, help="write conversion stats json here")
    ap.add_argument("--orbax_dir", default=None, help="also write an orbax PyTreeCheckpoint here")
    a = ap.parse_args(argv)
    _, report = convert(a.hf_dir, a.out, config_path=a.config, dtype=None if a.dtype == "keep" else a.dtype,
                        report_path=a.report, orbax_dir=a.orbax_dir)
    brief = {k: v for k, v in report.items() if k not in ("f32_source_keys", "f32_param_leaves")}
    brief["n_f32_source_keys"] = len(report["f32_source_keys"])
    brief["n_f32_param_leaves"] = len(report["f32_param_leaves"])
    print(json.dumps(brief, indent=1))


if __name__ == "__main__":
    main()
