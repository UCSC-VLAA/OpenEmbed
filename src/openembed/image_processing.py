"""numpy + PIL reimplementation of WeMM-Embedding image preprocessing (eval-exact).

The eval path being reproduced (WeMM ``mmeb_v3_eval``, transformers 5.2.0, qwen-vl-utils 0.0.14):

1. ``MultimodalEvalDataCollator._load_image_from_dict``: ``Image.open(path|bytes).convert("RGB")``.
   No EXIF transpose; RGBA/LA/P drop alpha via PIL ``convert`` (no white compositing).
2. ``qwen_vl_utils.fetch_image(ele, image_patch_size=16)``: ``to_rgb`` (a no-op copy for RGB),
   ``smart_resize(h, w, factor=32, min_pixels=64*32*32, max_pixels=8192*32*32)``, then
   ``image.resize((w, h))`` = PIL BICUBIC (PIL's default filter; same-size is a copy).
3. ``Qwen2VLImageProcessorFast`` (the class transformers 5.2 loads for this checkpoint):
   ``pil_to_tensor`` (uint8) -> its own ``smart_resize`` with ``processor_config`` bounds
   [65536, 16777216] which maps a 32-multiple inside the bounds to itself, and torchvision's
   ``resize`` returns the input untouched when the size is unchanged -> fused rescale+normalize
   ``(x - 127.5) / 127.5`` in float32 -> repeat the frame to ``temporal_patch_size`` = 2 ->
   ``view(B, t, T, C, h/m, m, p, w/m, m, p).permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)`` ->
   ``[t*h*w, C*T*p*p]`` = ``[N, 1536]``.

Every step above is integer / IEEE-exact, so this module reproduces ``pixel_values`` bitwise
(given the same PIL decode + resize). Only stdlib, numpy and PIL are imported.
"""
from __future__ import annotations

import io
import math
import os
from typing import Tuple, Union

import numpy as np
from PIL import Image

__all__ = [
    "PATCH_SIZE", "MERGE_SIZE", "TEMPORAL_PATCH_SIZE", "FACTOR", "OPENEMBED_MIN_PIXELS",
    "OPENEMBED_MAX_PIXELS", "TRAIN_MAX_PIXELS", "PROCESSOR_MIN_PIXELS", "PROCESSOR_MAX_PIXELS",
    "smart_resize", "hf_smart_resize", "load_image", "fetch_image", "patchify",
    "preprocess_image", "n_image_tokens",
]

PATCH_SIZE = 16
MERGE_SIZE = 2
TEMPORAL_PATCH_SIZE = 2
FACTOR = PATCH_SIZE * MERGE_SIZE                  # 32
OPENEMBED_MIN_PIXELS = 64 * 32 * 32                    # WEMM_IMAGE_KWARGS (processor.py)
OPENEMBED_MAX_PIXELS = 8192 * 32 * 32
TRAIN_MAX_PIXELS = 1280 * 32 * 32
PROCESSOR_MIN_PIXELS = 65536                      # processor_config.json size.shortest_edge
PROCESSOR_MAX_PIXELS = 16777216                   # processor_config.json size.longest_edge
MAX_RATIO = 200
_QVU_IMAGE_MIN_TOKEN_NUM = 4                      # qwen_vl_utils defaults when min/max is None
_QVU_IMAGE_MAX_TOKEN_NUM = 16384

# float32((k - 127.5) / 127.5): identical IEEE ops to torchvision normalize with the fused
# mean/std = 0.5 * (1 / rescale_factor) = 127.5
_NORM_LUT = (np.arange(256, dtype=np.float32) - np.float32(127.5)) / np.float32(127.5)

ImageSource = Union[str, bytes, bytearray, memoryview, os.PathLike, Image.Image]


# --------------------------------------------------------------------------- resize arithmetic
def _round_by_factor(number: float, factor: int) -> int:
    return round(number / factor) * factor       # Python round: half to even


def _ceil_by_factor(number: float, factor: int) -> int:
    return math.ceil(number / factor) * factor


def _floor_by_factor(number: float, factor: int) -> int:
    return math.floor(number / factor) * factor


def smart_resize(height: int, width: int, factor: int = FACTOR, min_pixels: int | None = OPENEMBED_MIN_PIXELS,
                 max_pixels: int | None = OPENEMBED_MAX_PIXELS) -> Tuple[int, int]:
    """``qwen_vl_utils.smart_resize`` (0.0.14), same float expressions and rounding.

    Returns ``(resized_height, resized_width)``. ``None`` bounds mean qwen_vl_utils' defaults
    (4 / 16384 tokens). Raises ``ValueError`` for aspect ratio > 200 like the original.
    """
    max_pixels = max_pixels if max_pixels is not None else (_QVU_IMAGE_MAX_TOKEN_NUM * factor ** 2)
    min_pixels = min_pixels if min_pixels is not None else (_QVU_IMAGE_MIN_TOKEN_NUM * factor ** 2)
    assert max_pixels >= min_pixels, "The max_pixels of image must be greater than or equal to min_pixels."
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}")
    h_bar = max(factor, _round_by_factor(height, factor))
    w_bar = max(factor, _round_by_factor(width, factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = _floor_by_factor(height / beta, factor)
        w_bar = _floor_by_factor(width / beta, factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = _ceil_by_factor(height * beta, factor)
        w_bar = _ceil_by_factor(width * beta, factor)
    return h_bar, w_bar


def hf_smart_resize(height: int, width: int, factor: int = FACTOR, min_pixels: int = PROCESSOR_MIN_PIXELS,
                    max_pixels: int = PROCESSOR_MAX_PIXELS) -> Tuple[int, int]:
    """``transformers.models.qwen2_vl.image_processing_qwen2_vl.smart_resize`` (5.2.0)."""
    if max(height, width) / min(height, width) > MAX_RATIO:
        raise ValueError(
            f"absolute aspect ratio must be smaller than {MAX_RATIO}, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def n_image_tokens(grid_thw, merge_size: int = MERGE_SIZE) -> int:
    t, h, w = (int(x) for x in grid_thw)
    return t * h * w // (merge_size ** 2)


# --------------------------------------------------------------------------- PIL steps
def load_image(src: ImageSource) -> Image.Image:
    """Decode like WeMM's eval collator: ``Image.open(src).convert("RGB")``.

    ``src`` is a path, encoded bytes, or a PIL image (converted to RGB if needed). Unlike the
    collator this raises on undecodable data instead of substituting a blank 32x32 image.
    """
    if isinstance(src, Image.Image):
        return src if src.mode == "RGB" else src.convert("RGB")
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(src))) as im:
            return im.convert("RGB")
    with Image.open(os.fspath(src)) as im:
        return im.convert("RGB")


def _qvu_to_rgb(image: Image.Image) -> Image.Image:
    """``qwen_vl_utils.to_rgb``: RGBA composited on white, everything else ``convert("RGB")``."""
    if image.mode == "RGBA":
        white = Image.new("RGB", image.size, (255, 255, 255))
        white.paste(image, mask=image.split()[3])
        return white
    return image.convert("RGB")


def fetch_image(image: Image.Image, min_pixels: int = OPENEMBED_MIN_PIXELS, max_pixels: int = OPENEMBED_MAX_PIXELS,
                patch_size: int = PATCH_SIZE, merge_size: int = MERGE_SIZE) -> Image.Image:
    """``qwen_vl_utils.fetch_image`` for a PIL input: to_rgb + smart_resize + PIL bicubic resize."""
    image = _qvu_to_rgb(image)
    width, height = image.size
    rh, rw = smart_resize(height, width, factor=patch_size * merge_size, min_pixels=min_pixels, max_pixels=max_pixels)
    if rh <= 0 or rw <= 0:
        raise ValueError(f"smart_resize produced an empty size {rh}x{rw} for {width}x{height}")
    return image.resize((rw, rh), resample=Image.Resampling.BICUBIC)


# --------------------------------------------------------------------------- tensors
def patchify(rgb: np.ndarray, patch_size: int = PATCH_SIZE, merge_size: int = MERGE_SIZE,
             temporal_patch_size: int = TEMPORAL_PATCH_SIZE) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """uint8 ``[H, W, 3]`` -> float32 ``[t*h*w, 3*T*p*p]`` in Qwen2-VL processor order."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"expected uint8 [H, W, 3], got {rgb.dtype} {rgb.shape}")
    height, width, channels = rgb.shape
    unit = patch_size * merge_size
    if height % unit or width % unit:
        raise ValueError(f"{height}x{width} is not a multiple of {unit}")
    grid_t, grid_h, grid_w = 1, height // patch_size, width // patch_size
    x = _NORM_LUT[rgb].transpose(2, 0, 1)                                    # C, H, W
    x = np.broadcast_to(x[None], (temporal_patch_size, channels, height, width))  # frame repeated
    x = x.reshape(grid_t, temporal_patch_size, channels,
                  grid_h // merge_size, merge_size, patch_size,
                  grid_w // merge_size, merge_size, patch_size)
    # (t, h/m, w/m, m_h, m_w, C, T, p_h, p_w) == HF permute(0, 1, 4, 7, 5, 8, 3, 2, 6, 9) minus batch
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    pixel_values = np.ascontiguousarray(x).reshape(
        grid_t * grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size)
    return pixel_values, (grid_t, grid_h, grid_w)


def preprocess_image(src: ImageSource, min_pixels: int = OPENEMBED_MIN_PIXELS, max_pixels: int = OPENEMBED_MAX_PIXELS,
                     patch_size: int = PATCH_SIZE, merge_size: int = MERGE_SIZE,
                     temporal_patch_size: int = TEMPORAL_PATCH_SIZE) -> Tuple[np.ndarray, np.ndarray]:
    """Image -> ``(pixel_values float32 [N, 1536], grid_thw int64 [3])`` exactly as WeMM eval.

    Eval uses ``max_pixels = 8192*32*32``; training uses e.g. ``TRAIN_MAX_PIXELS = 1280*32*32``.
    Bounds outside ``processor_config`` ([65536, 16777216]) are rejected: there the HF processor
    would resize a second time with torchvision, which is not reproducible with PIL.
    """
    if min_pixels < PROCESSOR_MIN_PIXELS or max_pixels > PROCESSOR_MAX_PIXELS:
        raise ValueError(f"min/max pixels [{min_pixels}, {max_pixels}] outside processor bounds "
                         f"[{PROCESSOR_MIN_PIXELS}, {PROCESSOR_MAX_PIXELS}]")
    image = fetch_image(load_image(src), min_pixels=min_pixels, max_pixels=max_pixels,
                        patch_size=patch_size, merge_size=merge_size)
    width, height = image.size
    if hf_smart_resize(height, width, factor=patch_size * merge_size) != (height, width):
        raise ValueError(f"{width}x{height}: the HF processor would resize again (not reproducible)")
    pixel_values, grid = patchify(np.asarray(image, dtype=np.uint8), patch_size, merge_size, temporal_patch_size)
    return pixel_values, np.asarray(grid, dtype=np.int64)
