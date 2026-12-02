#!/usr/bin/env python3
"""Convert a TRAINED OpenEmbed Stage-1 Flax checkpoint (frozen Qwen3.5 base + LoRA) back to a HF model directory
that the official WeMM MMEB-v2 harness can load.

    python conversion/convert_qwen35_flax_to_hf.py \\
        --base qwen35_2b_base.msgpack \\
        --ckpt gs://.../checkpoints --step 20000 \\
        --hf_config_dir local_qwen35_config --aux_dir ~/models/WeMM-Embedding-2B \\
        --reference_keys ~/models/Qwen3.5-2B-Base \\
        --out ~/hf_export/wemm_stage1_20000

Inverse of ``conversion/convert_qwen35_hf_to_flax.py``. The forward mapper there is the SINGLE SOURCE OF TRUTH:
this script never writes its own key table. It enumerates the reference HF key set, asks ``map_hf_key`` where each
key lives in the Flax tree, and applies the INVERSE transform. Two gates make the result trustworthy without a
reference implementation:

1. **ROUND-TRIP** - every emitted ``(hf_key, tensor)`` is fed back through ``map_hf_key`` + ``apply_transform`` and
   must reproduce the Flax array bit-for-bit. A drifting inverse cannot pass.
2. **KEY-SET** - the emitted keys must EXACTLY equal the reference checkpoint's key set minus the keys the forward
   mapper intentionally drops (``mtp.*``, ``lm_head.weight``). Needs only the reference safetensors *header*, so no
   torch and no transformers.

LoRA is merged into the base kernels in float32 (``W + (A @ B) * scale``, ``openembed.lora.merged_kernels_f32``) and the
result is cast back to the base leaf's stored dtype, so the exported model needs no LoRA knowledge. With no
``--ckpt`` the export is the untouched base (``lora_B`` is initialised to zero, so a step-0 checkpoint is the base
model exactly - that is the zero-training baseline used to validate this pipeline end to end). ``--average
CKPT_DIR,STEP[,WEIGHT]`` (repeatable, instead of ``--ckpt``) exports the weight average of several checkpoints of the
same base: each LoRA is merged in float32 the same way, the merged kernels are averaged, and the result is cast once.

**Why no custom embedder is needed.** The training semantics were chosen to equal WeMM's own: native causal
attention, the last-token readout at ``<embedding>``, L2 normalization, and WeMM's chat template. The official
``WeMMEmbedding`` class (32 lines, ships with the weights) does exactly that on top of ``self.model``, and never
touches ``lm_head``. So the export copies that class plus the tokenizer/processor files and points ``auto_map`` at
it; the harness loads it with ``--model_backbone wemm_embedding`` unchanged.

Vocabulary note: we train from Qwen3.5-2B-Base (vocab 248320, tied embeddings) with WeMM's tokenizer, whose
``<embedding>`` id 248077 is inside that range. The export keeps the Base geometry, so there is no lm_head to write
and no row to truncate; the extra rows above 248078 are simply never addressed by the tokenizer.

Standard library + numpy (+ ml_dtypes for bf16, jax only when a checkpoint or LoRA merge is requested).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for _p in (os.path.join(REPO, "src"), REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from conversion.convert_qwen35_hf_to_flax import (  # noqa: E402
    apply_transform, load_params, map_hf_key, read_safetensors_header, safetensors_files)

# Files copied verbatim from the official WeMM directory so the harness can load the export the same way.
AUX_FILES = ("modeling_wemm_embedding.py", "chat_template.jinja", "embedding_chat_template.jinja",
             "tokenizer.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")
AUTO_MAP = {"AutoModel": "modeling_wemm_embedding.WeMMEmbedding",
            "AutoModelForCausalLM": "modeling_wemm_embedding.WeMMEmbedding"}
DROPPED_PREFIXES = ("mtp.",)
DROPPED_KEYS = ("lm_head.weight",)

ST_DTYPE = {"float32": "F32", "float16": "F16", "bfloat16": "BF16", "float64": "F64",
            "int64": "I64", "int32": "I32", "uint8": "U8", "bool": "BOOL"}


def log(msg: str) -> None:
    print(f"[export {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ======================================================================================================================
# inverse transforms
# ======================================================================================================================
def invert_transform(arr: np.ndarray, transform: str) -> np.ndarray:
    """Inverse of :func:`conversion.convert_qwen35_hf_to_flax.apply_transform` (Flax layout -> HF layout)."""
    if transform == "raw":
        out = arr
    elif transform == "T":
        if arr.ndim != 2:
            raise ValueError(f"transpose expects 2-D, got {arr.shape}")
        out = arr.T
    elif transform == "conv1d":                       # [K, C] -> [C, 1, K]
        if arr.ndim != 2:
            raise ValueError(f"conv1d inverse expects [K, C], got {arr.shape}")
        out = np.transpose(arr, (1, 0))[:, None, :]
    elif transform == "conv3d":                       # [T, H, W, I, O] -> [O, I, T, H, W]
        if arr.ndim != 5:
            raise ValueError(f"conv3d inverse expects 5-D, got {arr.shape}")
        out = np.transpose(arr, (4, 3, 0, 1, 2))
    else:
        raise ValueError(f"unknown transform {transform}")
    return np.ascontiguousarray(out)


# ======================================================================================================================
# flax tree helpers
# ======================================================================================================================
def tree_get(tree, path: Tuple[str, ...]):
    node = tree
    for k in path:
        if k not in node:
            raise KeyError(f"missing Flax path {'/'.join(path)} (stopped at {k!r})")
        node = node[k]
    return node


def tree_set(tree: dict, path: Tuple[str, ...], value) -> None:
    node = tree
    for k in path[:-1]:
        node = node.setdefault(k, {})
    node[path[-1]] = value


def flatten(tree, prefix: Tuple[str, ...] = ()):
    for k, v in tree.items():
        if isinstance(v, dict):
            yield from flatten(v, prefix + (k,))
        else:
            yield prefix + (k,), v


# ======================================================================================================================
# inputs
# ======================================================================================================================
def load_base_params(path: str) -> dict:
    """Frozen base params from a msgpack file (converter output) or an orbax directory."""
    if os.path.isdir(path) or path.startswith("gs://"):
        import orbax.checkpoint as ocp
        log(f"restoring base params from orbax {path}")
        restored = ocp.PyTreeCheckpointer().restore(path)
        return restored.get("params", restored) if isinstance(restored, dict) else restored
    log(f"loading base params from msgpack {path}")
    return load_params(path)


def _checkpoint_manager(ckpt_dir: str):
    import orbax.checkpoint as ocp
    return ocp.CheckpointManager(ckpt_dir, options=ocp.CheckpointManagerOptions(create=False),
                                 item_names=("state", "meta"))


def read_checkpoint_meta(ckpt_dir: str, step: Optional[int]) -> Tuple[dict, int]:
    """The checkpoint's JSON meta (``pairs_seen``, fingerprint, ...) without touching the array tree."""
    import orbax.checkpoint as ocp

    mngr = _checkpoint_manager(ckpt_dir)
    step = mngr.latest_step() if step is None else int(step)
    if step is None:
        raise FileNotFoundError(f"no checkpoint under {ckpt_dir}")
    meta = dict(mngr.restore(step, args=ocp.args.Composite(meta=ocp.args.JsonRestore()))["meta"] or {})
    return meta, step


def training_text_config(config, fingerprint: Mapping):
    """Re-apply the checkpoint's LoRA settings to the base config.

    The LoRA geometry lives in ``text_config`` (``lora_rank``/``lora_alpha``/``lora_targets``), and it is injected at
    TRAINING time by ``openembed.model_tpu.training_qwen35_config`` — a plain Qwen3.5 config has none, so
    ``lora_modules()`` would return an empty list and the merge would silently do nothing. Taking the values from the
    checkpoint's own fingerprint guarantees the export merges exactly what training used.
    """
    lora = dict(fingerprint.get("lora") or {})
    if not lora:
        raise AssertionError("checkpoint fingerprint has no 'lora' block; cannot know what to merge "
                             "(pass --lora_rank/--lora_alpha/--lora_targets to override)")
    merged = config.replace(text=dict(lora_rank=int(lora["rank"]), lora_alpha=float(lora["alpha"]),
                                      lora_targets=tuple(lora["targets"]),
                                      lora_init_scale=float(lora.get("init_scale", 0.01))))
    return getattr(merged, "text_config", merged)


def load_lora_from_checkpoint(ckpt_dir: str, step: int, text_config) -> dict:
    """The ``trainable.lora`` subtree of a training checkpoint.

    orbax has no partial restore here: handing it an abstract tree that covers only ``trainable.lora`` raises
    ``Dict key mismatch`` because the saved ``state`` also holds ``step`` and ``opt_leaves``. So the whole ``state``
    item is restored (a LoRA checkpoint is ~0.3 GB of adapters plus its Adam moments, small enough to read in full)
    and only the LoRA subtree is kept. The optimizer is never rebuilt.
    """
    import jax
    import orbax.checkpoint as ocp

    log(f"restoring LoRA from {ckpt_dir} step {step}")
    restored = _checkpoint_manager(ckpt_dir).restore(step, args=ocp.args.Composite(
        state=ocp.args.StandardRestore()))
    state = restored["state"]
    if "trainable" not in state or "lora" not in state["trainable"]:
        raise AssertionError(f"checkpoint state has no trainable.lora (keys: {sorted(state)})")
    lora = jax.tree_util.tree_map(np.asarray, state["trainable"]["lora"])
    n = sum(int(np.size(x)) for x in jax.tree_util.tree_leaves(lora))
    log(f"LoRA tree restored: {n:,} parameters")
    return lora


def reference_key_set(ref: str) -> List[str]:
    """HF keys the export must produce: every tensor of the reference model minus the intentionally dropped ones."""
    keys: List[str] = []
    for f in safetensors_files(ref):
        header, _ = read_safetensors_header(f)
        keys.extend(k for k in header if k != "__metadata__")
    keep = [k for k in keys if not k.startswith(DROPPED_PREFIXES) and k not in DROPPED_KEYS]
    return sorted(keep)


# ======================================================================================================================
# merge + convert
# ======================================================================================================================
def vision_lora_settings(fingerprint: Mapping) -> Optional[dict]:
    """{"rank", "alpha"} of the vision tower's adapters from a checkpoint's fingerprint (``lora.vision``, written by
    the trainer when ``--vision_lora_rank`` > 0), None for a checkpoint whose tower was frozen. A tower trained with
    full-rank deltas (``--vision_full``, 2026-10-21: ``lora.vision.full``) gives {"full": True, "rank": 0, "alpha": 0}:
    the merge adds the deltas, no scale applies."""
    vis = (fingerprint.get("lora") or {}).get("vision")
    if not vis:
        return None
    if vis.get("full"):
        return {"full": True, "rank": 0, "alpha": 0.0}
    rank = int(vis["rank"])
    return {"rank": rank, "alpha": float(vis.get("alpha") or rank)}


def merge_lora(base: dict, lora: dict, text_config, *, scan_layers: bool = True, vision_config=None,
               vision: Optional[Mapping] = None) -> Tuple[dict, dict]:
    """Fold the LoRA adapters into the base kernels (float32 math, cast back to each leaf's stored dtype).

    ``lora["visual"]`` (adapters in the vision tower, 2026-09-29) is folded into ``base["visual"]`` the same way; it
    needs ``vision_config`` and ``vision`` = {"rank", "alpha"} (:func:`vision_lora_settings`). A tree that carries
    vision adapters without those settings is refused: leaving them out would export a model that is not the one
    that was trained, without a word."""
    from openembed.lora import merged_kernels_f32, merged_vision_kernels_f32
    from openembed.lora import tree_paths as _lora_tree_paths
    from openembed.model_tpu import stack_superblocks, unstack_superblocks

    vlora = lora.get("visual") if isinstance(lora, Mapping) else None
    if vlora is not None:
        lora = {k: v for k, v in lora.items() if k != "visual"}
        if not vision or vision_config is None:
            raise AssertionError("the checkpoint carries adapters of the vision tower (trainable.lora.visual) but no "
                                 "'lora.vision' settings / vision config were given: they cannot be merged")
    stacked = stack_superblocks(base, text_config) if scan_layers else dict(base)
    merged = merged_kernels_f32(stacked, lora, text_config, scan_layers=scan_layers)
    stats = {"modules_merged": len(merged), "max_abs_delta": 0.0, "n_changed": 0}
    for path, kernel in merged.items():
        old = np.asarray(tree_get(stacked, path))
        delta = float(np.max(np.abs(kernel - old.astype(np.float32)))) if old.size else 0.0
        stats["max_abs_delta"] = max(stats["max_abs_delta"], delta)
        stats["n_changed"] += int(delta > 0.0)
        tree_set(stacked, path, kernel.astype(old.dtype))
    out = unstack_superblocks(stacked, text_config) if scan_layers else stacked
    n_full = sum(1 for p, _ in _lora_tree_paths(lora) if p[-1] == "delta")      # 2026-10-29: full-rank deltas (lora.llm_full)
    stats["llm_delta_leaves"] = int(n_full)
    log(f"merged {stats['modules_merged']} trained LLM modules ({n_full} full-rank delta leaves among them); "
        f"{stats['n_changed']} kernels changed, max |delta| {stats['max_abs_delta']:.3e}")
    if vlora is not None:
        vmerged = merged_vision_kernels_f32(out["visual"], vlora, vision_config, rank=int(vision["rank"]),
                                            alpha=float(vision["alpha"]))
        vstats = {"vision_modules_merged": len(vmerged), "vision_max_abs_delta": 0.0, "vision_n_changed": 0}
        for path, kernel in vmerged.items():
            old = np.asarray(tree_get(out["visual"], path))
            delta = float(np.max(np.abs(kernel - old.astype(np.float32)))) if old.size else 0.0
            vstats["vision_max_abs_delta"] = max(vstats["vision_max_abs_delta"], delta)
            vstats["vision_n_changed"] += int(delta > 0.0)
            tree_set(out["visual"], path, kernel.astype(old.dtype))
        stats.update(vstats)
        log(f"merged {vstats['vision_modules_merged']} trained modules of the vision tower "
            f"({'full-rank deltas' if vision.get('full') else 'LoRA'}); "
            f"{vstats['vision_n_changed']} kernels changed, max |delta| {vstats['vision_max_abs_delta']:.3e}")
    return out, stats


def build_state_dict(params: dict, ref_keys: List[str]) -> Tuple[Dict[str, np.ndarray], dict]:
    """HF state_dict from the Flax tree, with the round-trip gate on every tensor."""
    out: Dict[str, np.ndarray] = {}
    used: set = set()
    for key in ref_keys:
        mapped = map_hf_key(key)
        if mapped is None:                       # forward mapper drops it on purpose; must not be in ref_keys
            raise AssertionError(f"reference key {key} is dropped by the forward mapper")
        path, transform = mapped
        arr = np.asarray(tree_get(params, path))
        hf = invert_transform(arr, transform)
        back = apply_transform(hf, transform)    # gate 1: round-trip through the FORWARD rule
        if back.shape != arr.shape or not np.array_equal(back, arr):
            raise AssertionError(f"round-trip mismatch for {key} ({'/'.join(path)}, {transform}): "
                                 f"{back.shape} vs {arr.shape}")
        out[key] = hf
        used.add(path)
    unused = sorted("/".join(p) for p, _ in flatten(params) if p not in used)
    return out, {"tensors": len(out), "flax_leaves_unused": unused}


# ======================================================================================================================
# safetensors writer
# ======================================================================================================================
POOL_HEAD_FILE = "wemm_pool_head.safetensors"      # 2026-10-22: the pooling head beside model.safetensors


def write_safetensors(tensors: Dict[str, np.ndarray], path: str, metadata: Optional[dict] = None) -> int:
    """Minimal safetensors writer (mirrors the header parser used on the read side); bf16 via ml_dtypes."""
    header: Dict[str, dict] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    offset = 0
    ordered = sorted(tensors)
    for name in ordered:
        arr = np.ascontiguousarray(tensors[name])
        dt = ST_DTYPE.get(str(arr.dtype))
        if dt is None:
            raise ValueError(f"{name}: unsupported dtype {arr.dtype}")
        nbytes = arr.nbytes
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
    blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(blob)) % 8                       # keep the data section 8-byte aligned
    blob += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for name in ordered:
            fh.write(np.ascontiguousarray(tensors[name]).tobytes())
    return 8 + len(blob) + offset


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


# ======================================================================================================================
# output directory
# ======================================================================================================================
def write_config(hf_config_dir: str, out_dir: str, *, extra: Optional[dict] = None) -> dict:
    src = os.path.join(hf_config_dir, "config.json")
    if not os.path.exists(src):
        src = os.path.join(hf_config_dir, "config_base.json")
    cfg = json.load(open(src, encoding="utf-8"))
    cfg["auto_map"] = dict(AUTO_MAP)
    if extra:
        cfg["wemm_stage1_export"] = extra
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
    return cfg


def copy_aux(aux_dir: Optional[str], hf_config_dir: str, out_dir: str) -> List[str]:
    """Copy the tokenizer/template/model-class files. ``aux_dir`` (official WeMM dir) wins over hf_config_dir."""
    copied = []
    for name in AUX_FILES:
        for src_dir in [d for d in (aux_dir, hf_config_dir) if d]:
            src = os.path.join(src_dir, name)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(out_dir, name))
                copied.append(name)
                break
    return copied


def average_kernels(merged: List[Mapping], weights: List[float]) -> dict:
    """{path: sum_i w_i * merged_i[path]} in float32, the weights normalised to sum 1. Every source must carry the
    same set of paths (the same adapted modules). Averaging one model with itself returns its kernels bit-exactly
    for weights that are powers of two (0.5 / 0.5)."""
    if not merged or len(merged) != len(weights):
        raise ValueError(f"{len(merged)} sources but {len(weights)} weights")
    w = np.asarray(weights, np.float64)
    if not np.all(w > 0):
        raise ValueError(f"weights must be positive: {weights}")
    w = w / w.sum()
    keys = set(merged[0])
    for i, m in enumerate(merged[1:], 1):
        if set(m) != keys:
            raise AssertionError(f"source {i} adapts other modules than source 0: "
                                 f"{sorted(set(m) ^ keys)[:4]}")
    return {p: sum(np.asarray(m[p], np.float32) * np.float32(wi) for m, wi in zip(merged, w)) for p in merged[0]}


def merge_lora_average(base: dict, sources: List[Tuple[str, Optional[int], float]], config, *,
                       scan_layers: bool = True) -> Tuple[dict, dict, List[dict]]:
    """Weight average of several LoRA checkpoints trained from the same frozen base: each checkpoint's adapters are
    folded into float32 kernels (``W + (A @ B) * scale``, exactly as :func:`merge_lora`), the merged kernels are
    averaged in float32 and cast back to the stored dtype once. Averaging the factors A and B separately would be
    wrong: the product of the averages is not the average of the products. The checkpoints may differ in rank and
    alpha (each is merged with its own geometry) but must adapt the same modules in the same layer layout; vision
    adapters are refused."""
    from openembed.lora import merged_kernels_f32
    from openembed.model_tpu import stack_superblocks, unstack_superblocks

    infos, tcs, layouts, targets = [], [], set(), set()
    for ckpt_dir, step, weight in sources:
        meta, step = read_checkpoint_meta(ckpt_dir, step)
        fp = meta.get("fingerprint") or {}
        if vision_lora_settings(fp):
            raise AssertionError(f"{ckpt_dir} step {step} carries vision-tower adapters: averaging them is not "
                                 "supported")
        tcs.append(training_text_config(config, fp))
        layouts.add(bool(fp["model"]["scan_layers"]) if "scan_layers" in (fp.get("model") or {}) else scan_layers)
        targets.add(tuple(sorted((fp.get("lora") or {}).get("targets") or ())))
        infos.append({"checkpoint": ckpt_dir, "step": step, "weight": float(weight),
                      "pairs_seen": meta.get("pairs_seen"), "registry_hash": fp.get("registry_hash"),
                      "lora": {k: (fp.get("lora") or {}).get(k) for k in ("rank", "alpha")}})
    if len(layouts) != 1 or len(targets) != 1:
        raise AssertionError(f"the checkpoints disagree on the layer layout {layouts} or the LoRA targets {targets}")
    scan = layouts.pop()
    stacked = stack_superblocks(base, tcs[0]) if scan else dict(base)
    merged = []
    for info, tc in zip(infos, tcs):
        lora = load_lora_from_checkpoint(info["checkpoint"], info["step"], tc)
        if isinstance(lora, Mapping) and "pool" in lora:
            raise AssertionError(f"{info['checkpoint']} carries a pooling head: averaging it is not supported")
        if isinstance(lora, Mapping) and "visual" in lora:
            raise AssertionError(f"{info['checkpoint']} carries vision-tower adapters: averaging them is not supported")
        merged.append(merged_kernels_f32(stacked, lora, tc, scan_layers=scan))
        del lora
    avg = average_kernels(merged, [i["weight"] for i in infos])
    del merged
    total = sum(i["weight"] for i in infos)
    for i in infos:
        i["weight_normalised"] = i["weight"] / total
    stats = {"modules_merged": len(avg), "max_abs_delta": 0.0, "n_changed": 0}
    for path, kernel in avg.items():
        old = np.asarray(tree_get(stacked, path))
        delta = float(np.max(np.abs(kernel - old.astype(np.float32)))) if old.size else 0.0
        stats["max_abs_delta"] = max(stats["max_abs_delta"], delta)
        stats["n_changed"] += int(delta > 0.0)
        tree_set(stacked, path, kernel.astype(old.dtype))
    out = unstack_superblocks(stacked, tcs[0]) if scan else stacked
    log(f"averaged {len(infos)} checkpoints over {stats['modules_merged']} LoRA modules; {stats['n_changed']} "
        f"kernels changed, max |delta| {stats['max_abs_delta']:.3e}")
    return out, stats, infos


def export(*, base_path: str, out_dir: str, hf_config_dir: str, reference_keys: str,
           ckpt_dir: Optional[str] = None, step: Optional[int] = None, aux_dir: Optional[str] = None,
           scan_layers: bool = True, report_path: Optional[str] = None,
           average: Optional[List[Tuple[str, Optional[int], float]]] = None) -> dict:
    t0 = time.time()
    from models.configuration_qwen3_5 import Qwen35Config

    cfg_file = os.path.join(hf_config_dir, "config.json")
    if not os.path.exists(cfg_file):
        cfg_file = os.path.join(hf_config_dir, "config_base.json")
    config = Qwen35Config.from_json_file(cfg_file)
    text_config = getattr(config, "text_config", config)

    params = load_base_params(base_path)
    n_leaves = sum(1 for _ in flatten(params))
    log(f"base tree: {n_leaves} leaves")

    merge_stats, meta, averaged = {"modules_merged": 0, "n_changed": 0, "max_abs_delta": 0.0}, {}, None
    if average:
        if ckpt_dir:
            raise ValueError("--ckpt and --average are mutually exclusive")
        params, merge_stats, averaged = merge_lora_average(params, average, config, scan_layers=scan_layers)
        if merge_stats["modules_merged"] == 0:
            raise AssertionError("averaging merged 0 LoRA modules — the export would silently be the base model")
    elif ckpt_dir:
        meta, step = read_checkpoint_meta(ckpt_dir, step)
        meta["restored_step"] = step
        fp = meta.get("fingerprint") or {}
        train_tc = training_text_config(config, fp)
        if "model" in fp and "scan_layers" in fp["model"]:      # the layout the checkpoint was trained in
            scan_layers = bool(fp["model"]["scan_layers"])
        log(f"checkpoint step {step}, pairs_seen {meta.get('pairs_seen')}, scan_layers {scan_layers}, "
            f"lora {fp.get('lora', {}).get('rank')}/{fp.get('lora', {}).get('alpha')}")
        lora = load_lora_from_checkpoint(ckpt_dir, step, train_tc)
        pool_head = lora.pop("pool", None)          # 2026-10-22: the pooling head is not a kernel; written beside the model
        pool_fp = (fp.get("lora") or {}).get("pool")
        if (pool_head is None) != (pool_fp is None):
            raise AssertionError(f"checkpoint trainable.lora {'has' if pool_head else 'lacks'} a pooling head but the "
                                 f"fingerprint says lora.pool = {pool_fp}")
        params, merge_stats = merge_lora(params, lora, train_tc, scan_layers=scan_layers,
                                         vision_config=getattr(config, "vision_config", None),
                                         vision=vision_lora_settings(fp))
        if merge_stats["modules_merged"] == 0:                  # a silent no-op export would be far worse
            raise AssertionError("a checkpoint was given but 0 LoRA modules were merged — the config carries no "
                                 "LoRA targets, so the export would silently be the base model")
    else:
        log("no --ckpt: exporting the untouched base (zero-training baseline)")
    pool_head = locals().get("pool_head")
    pool_fp = locals().get("pool_fp")

    ref_keys = reference_key_set(reference_keys)
    log(f"reference key set: {len(ref_keys)} tensors from {reference_keys}")
    tensors, build_stats = build_state_dict(params, ref_keys)

    emitted = sorted(tensors)                                   # gate 2: key-set equality
    if emitted != ref_keys:
        missing, extra = sorted(set(ref_keys) - set(emitted)), sorted(set(emitted) - set(ref_keys))
        raise AssertionError(f"key-set gate failed: {len(missing)} missing {missing[:5]}, "
                             f"{len(extra)} extra {extra[:5]}")
    log(f"gates passed: round-trip on {len(tensors)} tensors, key-set equal to the reference")
    if build_stats["flax_leaves_unused"]:
        log(f"NOTE {len(build_stats['flax_leaves_unused'])} Flax leaves not emitted: "
            f"{build_stats['flax_leaves_unused'][:6]}")

    os.makedirs(out_dir, exist_ok=True)
    st_path = os.path.join(out_dir, "model.safetensors")
    nbytes = write_safetensors(tensors, st_path, metadata={"format": "pt"})
    digest = sha256_file(st_path)
    log(f"wrote {st_path} ({nbytes / 1e9:.2f} GB, sha256 {digest[:16]})")
    pool_info = None
    if pool_head is not None:
        # 2026-10-22: the latent attention pooling head, read by openembed.eval.pool_head (OPENEMBED_POOL=1 in the harness):
        # emb = h[<embedding>] + mean_k softmax_t(latent_k . (h_t k_proj) / sqrt(dim)) (h_t v_proj), then the L2
        pool_path = os.path.join(out_dir, POOL_HEAD_FILE)
        pool_tensors = {k: np.ascontiguousarray(np.asarray(v, np.float32)) for k, v in pool_head.items()}
        pool_bytes = write_safetensors(pool_tensors, pool_path, metadata={"format": "pt"})
        pool_info = {"file": POOL_HEAD_FILE, "latents": int(pool_tensors["latents"].shape[0]),
                     "dim": int(pool_tensors["latents"].shape[1]), "hidden": int(pool_tensors["v_proj"].shape[0]),
                     "sha256": sha256_file(pool_path), "fingerprint": pool_fp,
                     "readout": "emb = h[<embedding>] + mean_k softmax_t(latent_k.(h_t k_proj)/sqrt(dim)) (h_t v_proj); L2"}
        log(f"wrote {pool_path} ({pool_bytes / 1e6:.1f} MB): pooling head {pool_info['latents']} x {pool_info['dim']}; "
            f"evaluate with OPENEMBED_POOL=1 (openembed.eval.pool_head), or the embeddings are the last token's only")

    info = {"created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "base": base_path, "checkpoint": ckpt_dir, "step": meta.get("restored_step"),
            "pairs_seen": meta.get("pairs_seen"), "lora_merged_modules": merge_stats["modules_merged"],
            "lora_kernels_changed": merge_stats["n_changed"],
            "lora_max_abs_delta": merge_stats["max_abs_delta"],
            "tensors": len(tensors), "safetensors_sha256": digest,
            "registry_hash": (meta.get("fingerprint") or {}).get("registry_hash")}
    if pool_info:
        info["pool_head"] = pool_info
    if averaged:
        info["average"] = averaged
    write_config(hf_config_dir, out_dir, extra=info)
    copied = copy_aux(aux_dir, hf_config_dir, out_dir)
    log(f"copied {len(copied)} auxiliary files: {copied}")
    missing_aux = [n for n in ("modeling_wemm_embedding.py", "tokenizer.json", "chat_template.jinja")
                   if not os.path.exists(os.path.join(out_dir, n))]
    if missing_aux:
        raise AssertionError(f"export is not loadable: missing {missing_aux} (pass --aux_dir <official WeMM dir>)")

    report = {**info, "out_dir": out_dir, "aux_files": copied, "seconds": round(time.time() - t0, 1),
              "flax_leaves_unused": build_stats["flax_leaves_unused"]}
    if report_path:
        json.dump(report, open(report_path, "w", encoding="utf-8"), indent=1)
    log(f"done in {report['seconds']}s -> {out_dir}")
    return report


def main(argv: Optional[Iterable[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base", required=True, help="frozen base params: converter .msgpack or an orbax dir")
    ap.add_argument("--out", required=True, help="output HF model directory")
    ap.add_argument("--hf_config_dir", default=os.path.join(REPO, "local_qwen35_config"))
    ap.add_argument("--reference_keys", required=True, help="HF model dir whose safetensors key set is the target")
    ap.add_argument("--ckpt", default=None, help="training checkpoint dir (omit for the zero-training baseline)")
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--aux_dir", default=None, help="official WeMM dir to copy the model class / tokenizer from")
    ap.add_argument("--no_scan_layers", action="store_true",
                    help="force the non-scan layer layout (default: taken from the checkpoint fingerprint)")
    ap.add_argument("--report", default=None)
    ap.add_argument("--average", action="append", default=[], metavar="CKPT_DIR,STEP[,WEIGHT]",
                    help="repeatable instead of --ckpt: export the weight average of these checkpoints (each LoRA "
                         "merged in float32, kernels averaged, one cast); weights default to equal")
    args = ap.parse_args(argv)
    average = []
    for spec in args.average:
        parts = spec.split(",")
        if len(parts) not in (2, 3):
            ap.error(f"--average wants CKPT_DIR,STEP[,WEIGHT], got {spec!r}")
        average.append((parts[0], int(parts[1]), float(parts[2]) if len(parts) == 3 else 1.0))
    if average and len(average) < 2:
        ap.error("--average needs at least two checkpoints")
    export(base_path=args.base, out_dir=args.out, hf_config_dir=args.hf_config_dir,
           reference_keys=args.reference_keys, ckpt_dir=args.ckpt, step=args.step, aux_dir=args.aux_dir,
           scan_layers=not args.no_scan_layers, report_path=args.report, average=average or None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
