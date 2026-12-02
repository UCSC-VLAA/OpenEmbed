"""uint8 vision patches for the host -> device path, normalized exactly on device.

Why uint8
---------
``image_processing.preprocess_image`` returns HF ``pixel_values``: float32 ``[N, 3*T*16*16]`` with
the frame duplicated along the temporal axis (T = 2). At ~1280 merged tokens (N = 5120 patches)
that is ~31 MB per image, ~16 GB per host per step at 512 image rows. The host therefore ships
the resized RGB pixels as uint8 patches WITHOUT the temporal copy, ``[N, 3*16*16] = [N, 768]``
(1/8 of the bytes), and :func:`normalize_patches` rebuilds ``pixel_values`` on device.

Layout (identical to HF ``Qwen2VLImageProcessorFast`` merge order)
------------------------------------------------------------------
Patch ``k`` of an image with grid ``(1, gh, gw)`` is merge window ``k // 4`` in raster order over
``(gh/2, gw/2)``, and inside the window the 2x2 patches in raster order. Each uint8 patch vector
is ``(channel, patch_h, patch_w)`` flattened. :func:`normalize_patches` maps every code through
``(k - 127.5) / 127.5`` (float32, the exact IEEE ops of the fused rescale+normalize) and inserts
the temporal axis after the channel axis, giving HF's ``(channel, temporal, patch_h, patch_w)``
vector: bit-identical to ``preprocess_image`` (tests/test_pixels.py).

Decode
------
:func:`image_to_patches_u8` uses the golden eval path (``load_image`` -> ``fetch_image`` = PIL
bicubic resize after qwen_vl_utils ``smart_resize``). ``decode_mode="draft"`` (JPEG DCT-domain
downscale before the resize) is faster but changes pixels; it is opt-in only and never the default.

numpy + PIL only; JAX is imported lazily inside :func:`normalize_patches_jax`.
"""
from __future__ import annotations

import io
from typing import Tuple

import numpy as np

from openembed import image_processing as ip

__all__ = [
    "PATCH_SIZE", "MERGE_SIZE", "TEMPORAL_PATCH_SIZE", "CHANNELS", "PATCH_DIM_U8", "PATCH_DIM",
    "NORM_LUT", "patchify_u8", "image_size", "image_to_patches_u8", "normalize_patches_np",
    "normalize_patches_jax", "normalize_patches", "n_merged_tokens",
]

PATCH_SIZE = ip.PATCH_SIZE
MERGE_SIZE = ip.MERGE_SIZE
TEMPORAL_PATCH_SIZE = ip.TEMPORAL_PATCH_SIZE
CHANNELS = 3
PATCH_DIM_U8 = CHANNELS * PATCH_SIZE * PATCH_SIZE                        # 768
PATCH_DIM = CHANNELS * TEMPORAL_PATCH_SIZE * PATCH_SIZE * PATCH_SIZE     # 1536

# float32((k - 127.5) / 127.5) for k in 0..255: the same values image_processing uses.
NORM_LUT = ip._NORM_LUT


def n_merged_tokens(grid_thw) -> int:
    t, h, w = (int(x) for x in grid_thw)
    return t * h * w // (MERGE_SIZE * MERGE_SIZE)


def patchify_u8(rgb: np.ndarray, patch_size: int = PATCH_SIZE, merge_size: int = MERGE_SIZE
                ) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """uint8 ``[H, W, 3]`` (H, W multiples of patch*merge) -> uint8 ``[N, 3*p*p]`` in HF merge order."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != CHANNELS:
        raise ValueError(f"expected uint8 [H, W, 3], got {rgb.dtype} {rgb.shape}")
    height, width, _ = rgb.shape
    unit = patch_size * merge_size
    if height % unit or width % unit:
        raise ValueError(f"{height}x{width} is not a multiple of {unit}")
    gh, gw = height // patch_size, width // patch_size
    x = rgb.transpose(2, 0, 1).reshape(CHANNELS, gh // merge_size, merge_size, patch_size,
                                       gw // merge_size, merge_size, patch_size)
    # (C, h/m, m, p, w/m, m, p) -> (h/m, w/m, m_h, m_w, C, p_h, p_w)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)
    return np.ascontiguousarray(x).reshape(gh * gw, CHANNELS * patch_size * patch_size), (1, gh, gw)


def image_size(src) -> Tuple[int, int]:
    """``(width, height)`` from the image header (no pixel decode). Same size ``load_image`` yields:
    ``convert("RGB")`` keeps the size and EXIF orientation is ignored like WeMM's eval."""
    from PIL import Image
    if isinstance(src, (bytes, bytearray, memoryview)):
        with Image.open(io.BytesIO(bytes(src))) as im:
            return im.size
    with Image.open(src) as im:
        return im.size


def image_to_patches_u8(src, *, min_pixels: int = ip.OPENEMBED_MIN_PIXELS, max_pixels: int = ip.TRAIN_MAX_PIXELS,
                        decode_mode: str = "exact") -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """Encoded image -> ``(uint8 patches [N, 768], grid (1, gh, gw))``.

    ``decode_mode="exact"`` is ``preprocess_image``'s path (raises ``ValueError`` like it, e.g. for
    an aspect ratio > 200 after rounding). ``"draft"`` lets libjpeg decode at a reduced scale first
    (opt-in, pixels differ)."""
    if min_pixels < ip.PROCESSOR_MIN_PIXELS or max_pixels > ip.PROCESSOR_MAX_PIXELS:
        raise ValueError(f"min/max pixels [{min_pixels}, {max_pixels}] outside processor bounds")
    if decode_mode == "exact":
        image = ip.load_image(src)
    elif decode_mode == "draft":
        image = _load_draft(src, min_pixels, max_pixels)
    else:
        raise ValueError(f"decode_mode must be 'exact' or 'draft', got {decode_mode!r}")
    image = ip.fetch_image(image, min_pixels=min_pixels, max_pixels=max_pixels)
    width, height = image.size
    if ip.hf_smart_resize(height, width) != (height, width):
        raise ValueError(f"{width}x{height}: the HF processor would resize again (not reproducible)")
    return patchify_u8(np.asarray(image, dtype=np.uint8))


def _load_draft(src, min_pixels: int, max_pixels: int):
    from PIL import Image
    data = bytes(src) if isinstance(src, (bytes, bytearray, memoryview)) else open(src, "rb").read()
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        rh, rw = ip.smart_resize(h, w, min_pixels=min_pixels, max_pixels=max_pixels)
        if im.format == "JPEG":
            im.draft("RGB", (rw, rh))           # scale >= the target size, never below it
        return im.convert("RGB")


def _check_u8(patches, patch_dim: int) -> None:
    if patches.shape[-1] != patch_dim:
        raise ValueError(f"last axis must be {patch_dim}, got shape {tuple(patches.shape)}")


def normalize_patches_np(patches_u8: np.ndarray, temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
                         patch_size: int = PATCH_SIZE) -> np.ndarray:
    """uint8 ``[..., 3*p*p]`` -> float32 ``[..., 3*T*p*p]`` (HF ``pixel_values``), exact."""
    x = np.asarray(patches_u8)
    if x.dtype != np.uint8:
        raise TypeError(f"patches must be uint8, got {x.dtype}")
    _check_u8(x, CHANNELS * patch_size * patch_size)
    lead = x.shape[:-1]
    f = NORM_LUT[x].reshape(*lead, CHANNELS, 1, patch_size, patch_size)
    f = np.broadcast_to(f, (*lead, CHANNELS, temporal_patch_size, patch_size, patch_size))
    return np.ascontiguousarray(f).reshape(*lead, CHANNELS * temporal_patch_size * patch_size * patch_size)


def normalize_patches_jax(patches_u8, temporal_patch_size: int = TEMPORAL_PATCH_SIZE,
                          patch_size: int = PATCH_SIZE, dtype=None, method: str = "auto"):
    """JAX version of :func:`normalize_patches_np` (jittable).

    ``dtype=None`` (or float32/float64): the 256-entry table gather, bit-identical to the numpy/HF float32
    values on every backend -- the parity path.

    ``dtype=bfloat16``: the same values by ARITHMETIC. ``NORM_LUT[k]`` is the single affine map
    ``float32((k - 127.5) / 127.5)``, channel-independent, so the gather is replaceable. It is NOT
    bit-identical in float32 (the table is built in float64 and rounded, i.e. 1 ULP more accurate) but IS
    bit-identical for ALL 256 inputs once rounded to bf16 -- exhaustively verified in
    tests/test_pixels_norm_arith.py, which is what makes this safe rather than merely close.

    WHY (measured 2026-09-22 on a real 8-host it2t_s step, full-step device trace): that gather was the
    largest leaf op of the step -- 537 ms over 34 calls for 214 MB of output, i.e. 0.4 GB/s, three orders
    below HBM. A random-access gather has no fast path on this TPU, and the u8 -> int32 index array it
    needs is four times the input. Casting before the temporal broadcast also halves the widest
    intermediate (1536 floats per patch), which the tower would immediately have cast down anyway."""
    import jax.numpy as jnp
    x = jnp.asarray(patches_u8)
    _check_u8(x, CHANNELS * patch_size * patch_size)
    lead = x.shape[:-1]
    if method not in ("auto", "arith", "lut"):
        raise ValueError(f"method must be auto/arith/lut, got {method!r}")
    use_arith = method == "arith" or (method == "auto" and dtype is not None
                                      and jnp.dtype(dtype) == jnp.bfloat16)
    if use_arith and dtype is not None and jnp.dtype(dtype) != jnp.bfloat16:
        raise ValueError("arith is only proven bit-exact at bfloat16; the float32 parity path keeps the table")
    if use_arith:
        f = ((x.astype(jnp.float32) - jnp.float32(127.5)) * jnp.float32(1.0 / 127.5)).astype(dtype)
    else:
        f = jnp.asarray(NORM_LUT)[x.astype(jnp.int32)]
        if dtype is not None:
            f = f.astype(dtype)
    f = f.reshape(*lead, CHANNELS, 1, patch_size, patch_size)
    f = jnp.broadcast_to(f, (*lead, CHANNELS, temporal_patch_size, patch_size, patch_size))
    return f.reshape(*lead, CHANNELS * temporal_patch_size * patch_size * patch_size)


def normalize_patches(patches_u8, **kw):
    """numpy in -> numpy out; anything else (a JAX array / tracer) -> JAX."""
    if isinstance(patches_u8, np.ndarray):
        return normalize_patches_np(patches_u8, **kw)
    return normalize_patches_jax(patches_u8, **kw)
