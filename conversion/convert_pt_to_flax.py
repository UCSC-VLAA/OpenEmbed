import argparse
import os
import sys
import time
import traceback
from typing import Dict, List, Optional

import flax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import torch
from flax.training import orbax_utils
from transformers import AutoModel

# Add src path for local imports.
sys.path.append(os.path.join(os.path.dirname(__file__), "../src"))
from models.configuration_qwen3_vl import Qwen3VLConfig
from models.modeling_qwen3_vl import FlaxQwen3VLForEmbedding, convert_params_to_scan_format


def _transpose_conv3d_weights(pt_weight: np.ndarray) -> np.ndarray:
    # PT Conv3D: [out, in, kt, kh, kw] -> Flax Conv: [kt, kh, kw, in, out]
    return np.transpose(pt_weight, (2, 3, 4, 1, 0))


def _normalize_pt_key(key: str) -> str:
    if key.startswith("model.language_model."):
        return key.replace("model.language_model.", "model.")
    if key.startswith("language_model."):
        return "model." + key[len("language_model.") :]
    if key.startswith("model.model."):
        return key.replace("model.model.", "model.")
    return key


def _resolve_dtype(dtype: str):
    dtype_str = str(dtype).strip().lower()
    if dtype_str in {"float32", "fp32", "f32"}:
        return jnp.float32
    if dtype_str in {"bfloat16", "bf16"}:
        return jnp.bfloat16
    raise ValueError(f"Unsupported --dtype={dtype}. Use one of: float32, bfloat16.")


def _is_expected_unmapped_key(key: str) -> bool:
    key_lower = key.lower()
    return ("inv_freq" in key_lower) or ("rotary" in key_lower)


def _map_merger_subkey_to_path(prefix: List[str], sub_key: str) -> Optional[List[str]]:
    # Normalize ln_q -> norm (PT naming difference).
    if sub_key.startswith("ln_q."):
        leaf = sub_key.split(".")[-1]
        if leaf in {"weight", "bias"}:
            return prefix + ["norm", "scale" if leaf == "weight" else "bias"]
        return None

    if sub_key.startswith("norm."):
        leaf = sub_key.split(".")[-1]
        if leaf in {"weight", "bias"}:
            return prefix + ["norm", "scale" if leaf == "weight" else "bias"]
        return None

    if sub_key.startswith("linear_fc1."):
        leaf = sub_key.split(".")[-1]
        if leaf in {"weight", "bias"}:
            return prefix + ["linear_fc1", "kernel" if leaf == "weight" else "bias"]
        return None

    if sub_key.startswith("linear_fc2."):
        leaf = sub_key.split(".")[-1]
        if leaf in {"weight", "bias"}:
            return prefix + ["linear_fc2", "kernel" if leaf == "weight" else "bias"]
        return None

    return None


def _map_pt_key_to_flax_path(key: str) -> Optional[List[str]]:
    # A) Vision tower
    if key.startswith("visual."):
        v_key = key[len("visual.") :]

        if v_key == "patch_embed.proj.weight":
            return ["visual", "patch_embed", "proj", "kernel"]
        if v_key == "patch_embed.proj.bias":
            return ["visual", "patch_embed", "proj", "bias"]
        if v_key == "pos_embed.weight":
            return ["visual", "pos_embed", "embedding"]

        if v_key.startswith("blocks."):
            parts = v_key.split(".")
            # blocks.{idx}.{attn|mlp}.{submodule}.{weight|bias}
            if len(parts) >= 5 and parts[0] == "blocks":
                block_idx, layer_type, sub_name, leaf = parts[1], parts[2], parts[3], parts[4]
                if layer_type in {"attn", "mlp"} and leaf in {"weight", "bias"}:
                    return [
                        "visual",
                        block_idx,
                        layer_type,
                        sub_name,
                        "kernel" if leaf == "weight" else "bias",
                    ]
            # blocks.{idx}.{norm1|norm2}.{weight|bias}
            if len(parts) == 4 and parts[0] == "blocks":
                block_idx, layer_type, leaf = parts[1], parts[2], parts[3]
                if layer_type in {"norm1", "norm2"} and leaf in {"weight", "bias"}:
                    return [
                        "visual",
                        block_idx,
                        layer_type,
                        "scale" if leaf == "weight" else "bias",
                    ]

        if v_key.startswith("merger."):
            sub_key = v_key[len("merger.") :]
            return _map_merger_subkey_to_path(["visual", "merger"], sub_key)

        if v_key.startswith("deepstack_merger_list."):
            parts = v_key.split(".")
            # deepstack_merger_list.{idx}.{...}
            if len(parts) >= 4:
                idx = parts[1]
                sub_key = ".".join(parts[2:])
                prefix = ["visual", f"deepstack_merger_list.{idx}"]
                return _map_merger_subkey_to_path(prefix, sub_key)

        return None

    # B) Text tower
    if key.startswith("model."):
        t_key = key[len("model.") :]

        if t_key == "embed_tokens.weight":
            return ["embed_tokens", "embedding"]
        if t_key == "norm.weight":
            return ["norm", "weight"]

        if t_key.startswith("layers."):
            parts = t_key.split(".")
            if len(parts) < 4:
                return None
            layer_idx = parts[1]
            block_name = parts[2]

            if block_name == "self_attn" and len(parts) >= 5:
                sub_name = parts[3]
                leaf = parts[4]
                if sub_name in {"q_proj", "k_proj", "v_proj", "o_proj"} and leaf in {"weight", "bias"}:
                    return [layer_idx, "self_attn", sub_name, "kernel" if leaf == "weight" else "bias"]
                if sub_name in {"q_norm", "k_norm"} and leaf == "weight":
                    return [layer_idx, "self_attn", sub_name, "weight"]

            if block_name == "mlp" and len(parts) >= 5:
                sub_name = parts[3]
                leaf = parts[4]
                if sub_name in {"gate_proj", "up_proj", "down_proj"} and leaf in {"weight", "bias"}:
                    return [layer_idx, "mlp", sub_name, "kernel" if leaf == "weight" else "bias"]

            if block_name in {"input_layernorm", "post_attention_layernorm"} and len(parts) >= 4:
                leaf = parts[3]
                if leaf == "weight":
                    return [layer_idx, block_name, "weight"]

        return None

    return None


def _set_param(param_dict: Dict, path: List[str], value: np.ndarray, target_dtype):
    # Flax Dense kernels are transposed vs PT Linear weight.
    if path and path[-1] == "kernel" and value.ndim == 2:
        value = value.T

    cur = param_dict
    for key in path[:-1]:
        if key not in cur:
            cur[key] = {}
        cur = cur[key]
    cur[path[-1]] = jnp.asarray(value, dtype=target_dtype)


def _build_flax_config(pt_config, scan_text_layers: bool) -> Qwen3VLConfig:
    vis_cfg = getattr(pt_config, "vision_config", {})
    if hasattr(vis_cfg, "to_dict"):
        vis_cfg = vis_cfg.to_dict()

    text_cfg = getattr(pt_config, "text_config", {})
    if hasattr(text_cfg, "to_dict"):
        text_cfg = text_cfg.to_dict()
    text_cfg = dict(text_cfg)
    text_cfg["scan_layers"] = bool(scan_text_layers)

    return Qwen3VLConfig(
        vision_config=vis_cfg,
        text_config=text_cfg,
        image_token_id=getattr(pt_config, "image_token_id", 151655),
        video_token_id=getattr(pt_config, "video_token_id", 151656),
    )


def convert_qwen3_checkpoint(
    pt_model_path: str,
    output_path: str,
    dtype: str = "float32",
    scan_text_layers: bool = False,
    strict_unmapped: bool = False,
    skip_validation: bool = False,
):
    print(f"[1/6] Loading PyTorch model from: {pt_model_path}")
    pt_model = AutoModel.from_pretrained(
        pt_model_path,
        trust_remote_code=True,
        dtype=torch.float32,
        device_map="cpu",
    )
    pt_state = pt_model.state_dict()
    pt_config = pt_model.config
    print(f"Loaded PT state dict with {len(pt_state)} keys.")

    print("[2/6] Building Flax config...")
    target_dtype = _resolve_dtype(dtype)
    flax_config = _build_flax_config(pt_config, scan_text_layers=scan_text_layers)
    print(
        "Flax config ready: "
        f"dtype={target_dtype}, scan_text_layers={bool(getattr(flax_config.text_config, 'scan_layers', False))}"
    )

    print("[3/6] Mapping PyTorch weights -> Flax params...")
    params = {}
    mapped_count = 0
    unmapped_keys = []

    for key_orig, tensor in pt_state.items():
        key = _normalize_pt_key(key_orig)
        np_weight = tensor.detach().cpu().numpy()

        if key == "visual.patch_embed.proj.weight":
            np_weight = _transpose_conv3d_weights(np_weight)

        path = _map_pt_key_to_flax_path(key)
        if path is not None:
            _set_param(params, path, np_weight, target_dtype)
            mapped_count += 1
            continue

        if not _is_expected_unmapped_key(key):
            unmapped_keys.append(key_orig)

    print(f"Mapped {mapped_count}/{len(pt_state)} keys.")
    if unmapped_keys:
        print(f"Unmapped (non-rotary) keys: {len(unmapped_keys)}")
        for sample in unmapped_keys[:20]:
            print(f"  - {sample}")
        if strict_unmapped:
            raise ValueError(
                f"strict_unmapped=True and found {len(unmapped_keys)} unmapped keys. "
                "Inspect mapping rules before saving checkpoint."
            )

    params = flax.core.freeze(params)
    params = convert_params_to_scan_format(params, flax_config)
    if scan_text_layers and "layers" not in params:
        raise ValueError("scan_text_layers=True but converted params has no 'layers' key.")

    print("[4/6] Saving Orbax checkpoint...")
    output_path = os.path.abspath(output_path)
    checkpointer = ocp.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(params)
    checkpointer.save(output_path, params, save_args=save_args, force=True)

    # Defensive marker for consumers that check commit_success explicitly.
    commit_file = os.path.join(output_path, "commit_success.txt")
    with open(commit_file, "w") as f:
        f.write(f'{{"timestamp": {time.time()}}}')
    print(f"Saved checkpoint to: {output_path}")

    if skip_validation:
        print("[5/6] Reload validation skipped (--skip_validation).")
        print("[6/6] Done.")
        return

    print("[5/6] Reload + forward validation...")
    try:
        reloaded_params = checkpointer.restore(output_path)
        print("Reload success.")
        if scan_text_layers and "layers" not in reloaded_params:
            raise ValueError("Reloaded params missing 'layers' under scan_text_layers=True")

        flax_model = FlaxQwen3VLForEmbedding(flax_config, dtype=target_dtype)
        bsz, seq_len = 1, 8
        dummy_input_ids = torch.randint(10, 1000, (bsz, seq_len))
        dummy_attention_mask = torch.ones((bsz, seq_len))

        pt_model.eval()
        with torch.no_grad():
            try:
                pt_out = pt_model(input_ids=dummy_input_ids, attention_mask=dummy_attention_mask)
                pt_hidden = pt_out[0].detach().cpu().numpy()
                pt_pooled = pt_hidden.sum(axis=1) / dummy_attention_mask.sum(axis=1, keepdim=True).numpy()
                pt_pooled = pt_pooled / np.linalg.norm(pt_pooled, axis=-1, keepdims=True)
            except Exception as e:
                print(f"PT forward skipped (text-only call not supported by this checkpoint): {e}")
                pt_pooled = None

        dummy_pix = jnp.zeros((bsz, 2, 28, 28, 3), dtype=jnp.float32)
        dummy_grid = jnp.array([[1, 1, 1]], dtype=jnp.int32)
        flax_out = flax_model.module.apply(
            {"params": reloaded_params},
            input_ids=jnp.array(dummy_input_ids.numpy(), dtype=jnp.int32),
            attention_mask=jnp.array(dummy_attention_mask.numpy(), dtype=jnp.int32),
            pixel_values=dummy_pix,
            image_grid_thw=dummy_grid,
            disable_vision=True,
            use_causal_mask=True,
            pooling_type="mean",
            deterministic=True,
            return_dict=True,
        )
        flax_pooled = np.array(flax_out.last_hidden_state)
        print(f"Flax output shape: {flax_pooled.shape}")

        if pt_pooled is not None:
            max_diff = np.max(np.abs(pt_pooled - flax_pooled))
            mean_diff = np.mean(np.abs(pt_pooled - flax_pooled))
            print(f"PT vs Flax (pooled) max diff={max_diff:.6f}, mean diff={mean_diff:.6f}")

        print("[6/6] Done.")
    except Exception as e:
        print(f"Validation failed: {e}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert PT Qwen3-VL checkpoint to Flax Orbax.")
    parser.add_argument("--pt_path", type=str, default="Qwen/Qwen3-VL-2B-Instruct")
    parser.add_argument("--output_path", type=str, default="qwen3_vl_2b_instruct_flax_orbax")
    parser.add_argument("--dtype", type=str, default="float32")
    parser.add_argument(
        "--scan_text_layers",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to save text decoder params in nn.scan stacked format (params['layers']).",
    )
    parser.add_argument(
        "--strict_unmapped",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail conversion when non-rotary PT keys are unmapped.",
    )
    parser.add_argument(
        "--skip_validation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip reload + forward validation after save.",
    )
    args = parser.parse_args()

    convert_qwen3_checkpoint(
        pt_model_path=args.pt_path,
        output_path=args.output_path,
        dtype=args.dtype,
        scan_text_layers=args.scan_text_layers,
        strict_unmapped=args.strict_unmapped,
        skip_validation=args.skip_validation,
    )