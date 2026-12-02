"""WeMM image preprocessing (numpy + PIL) must match the eval pipeline's pixel_values / grids.

Goldens: ``tests/fixtures/wemm_prompt_goldens.json`` + ``wemm_prompt_goldens_pixels.npz`` from
``src/openembed/tools/gen_prompt_goldens.py`` (qwen_vl_utils 0.0.14 + Qwen2VLImageProcessorFast,
transformers 5.2.0). Synthetic image bytes live in the npz, so the exact same encoded files are
decoded here. Real MMEB images are not in the repo; for them only sizes/grids are checked here
(pixel parity on real images: ``gen_prompt_goldens.py --verify-impl`` on eval-host).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import image_processing as ip  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures")
with open(os.path.join(FIX, "wemm_prompt_goldens.json")) as _f:
    GOLDEN = json.load(_f)
NPZ = np.load(os.path.join(FIX, "wemm_prompt_goldens_pixels.npz"))


def _synthetic_images():
    seen, out = set(), []
    for s in GOLDEN["samples"]:
        for i, im in enumerate(s.get("images", [])):
            if not im["ref"].startswith("synthetic/"):
                continue
            max_pixels = s.get("max_pixels", ip.OPENEMBED_MAX_PIXELS)
            key = (im["ref"], max_pixels, "npz_codes" in im)
            if key in seen:
                continue
            seen.add(key)
            out.append(pytest.param(im, max_pixels, id=f"{im['ref'].split('/', 1)[1]}@{max_pixels}"))
    return out


def _real_images():
    seen, out = set(), []
    for s in GOLDEN["samples"]:
        if s["kind"] != "mmeb":
            continue
        for im in s["images"]:
            if im["ref"] not in seen:
                seen.add(im["ref"])
                out.append(im)
    return out


SYNTHETIC = _synthetic_images()
REAL = _real_images()


# --------------------------------------------------------------------------- smart_resize
def test_smart_resize_matches_real_functions():
    cases = GOLDEN["smart_resize_cases"]
    assert len(cases) >= 1000
    for c in cases:
        for key, fn in (("qwen_vl_utils", ip.smart_resize), ("transformers", ip.hf_smart_resize)):
            try:
                got = list(fn(c["h"], c["w"], 32, c["min_pixels"], c["max_pixels"]))
            except ValueError as e:
                got = {"error": type(e).__name__}
            assert got == c[key], (key, c, got)


def test_smart_resize_edge_cases():
    mn, mx = ip.OPENEMBED_MIN_PIXELS, ip.OPENEMBED_MAX_PIXELS
    assert ip.smart_resize(1, 1) == (256, 256)                 # tiny: scaled up to min_pixels
    assert ip.smart_resize(15, 20) == (224, 320)
    assert ip.smart_resize(48, 48, max_pixels=10 ** 9, min_pixels=32 * 32) == (64, 64)  # 1.5 -> 2 (half-even)
    assert ip.smart_resize(80, 80, max_pixels=10 ** 9, min_pixels=32 * 32) == (64, 64)  # 2.5 -> 2 (half-even)
    h, w = ip.smart_resize(100000, 100000)                     # huge: scaled down under max_pixels
    assert h * w <= mx and (h, w) == (2880, 2880)             # sqrt(max)=2896.3 -> floor to 2880
    assert ip.smart_resize(16, 3200) == (32, 3200)             # aspect exactly 200 is allowed
    with pytest.raises(ValueError):
        ip.smart_resize(16, 3201)                              # > 200 raises (eval would crash)
    assert ip.smart_resize(3000, 3000) == (2880, 2880)
    assert ip.smart_resize(1200, 1600, max_pixels=ip.TRAIN_MAX_PIXELS) == (960, 1312)
    rng = random.Random(0)
    for _ in range(2000):
        hh = int(math.exp(rng.uniform(0, math.log(40000))))
        ww = int(math.exp(rng.uniform(0, math.log(40000))))
        if max(hh, ww) / max(1, min(hh, ww)) > 200:
            continue
        hh, ww = max(1, hh), max(1, ww)
        for maxp in (mx, ip.TRAIN_MAX_PIXELS):
            rh, rw = ip.smart_resize(hh, ww, max_pixels=maxp)
            assert rh % 32 == 0 and rw % 32 == 0 and rh >= 32 and rw >= 32
            assert mn <= rh * rw <= maxp
            if max(rh, rw) / min(rh, rw) <= 200:
                assert ip.hf_smart_resize(rh, rw) == (rh, rw)  # the HF processor's second pass is a no-op


def test_rounding_can_push_aspect_over_200_and_eval_would_crash():
    """6567x33 (ratio 199) -> 6560x32 (ratio 205): the HF processor raises, so does preprocess_image."""
    import io
    from PIL import Image
    assert ip.smart_resize(33, 6567) == (32, 6560)
    with pytest.raises(ValueError):
        ip.hf_smart_resize(32, 6560)
    buf = io.BytesIO()
    Image.new("RGB", (6567, 33), (10, 20, 30)).save(buf, format="PNG")
    with pytest.raises(ValueError):
        ip.preprocess_image(buf.getvalue())


@pytest.mark.parametrize("im", REAL, ids=lambda im: im["ref"])
def test_real_mmeb_resized_sizes_and_grids(im):
    w, h = im["orig_wh"]
    rh, rw = ip.smart_resize(h, w)
    assert [rw, rh] == im["resized_wh"]
    assert [1, rh // ip.PATCH_SIZE, rw // ip.PATCH_SIZE] == im["grid_thw"]
    assert ip.n_image_tokens(im["grid_thw"]) == im["n_image_tokens"]


# --------------------------------------------------------------------------- pixel parity
@pytest.mark.parametrize("im,max_pixels", SYNTHETIC)
def test_synthetic_pixel_values_bitwise(im, max_pixels):
    name = im["ref"].split("/", 1)[1]
    data = NPZ[f"img__{name}"].tobytes()
    assert hashlib.sha256(data).hexdigest() == im["file_sha256"]
    pv, grid = ip.preprocess_image(data, max_pixels=max_pixels)
    assert [int(x) for x in grid] == im["grid_thw"]
    assert list(pv.shape) == im["pixel"]["shape"] and pv.dtype == np.float32
    if "npz_codes" in im:  # exact reference array stored
        ref = (NPZ[im["npz_codes"]].astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
        assert float(np.abs(ref - pv).max()) <= 1e-5
    a64 = pv.astype(np.float64)
    assert float(a64.sum()) == pytest.approx(im["pixel"]["sum"], rel=0, abs=1e-6)
    assert float((a64 * a64).sum()) == pytest.approx(im["pixel"]["sq_sum"], rel=0, abs=1e-6)
    assert hashlib.sha256(pv.tobytes()).hexdigest() == im["pixel"]["sha256"]  # bitwise


def test_exact_arrays_are_present():
    keys = [k for k in NPZ.files if k.startswith("pxcode__")]
    assert 1 <= len(keys) <= 10


def test_patchify_uses_hf_merge_window_order():
    ps, m = ip.PATCH_SIZE, ip.MERGE_SIZE
    gh, gw = 4, 6                               # patches; merge windows 2 x 3
    img = np.zeros((gh * ps, gw * ps, 3), dtype=np.uint8)
    for r in range(gh):
        for c in range(gw):
            img[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] = (r * gw + c, 200, 7)
    pv, grid = ip.patchify(img)
    assert grid == (1, gh, gw) and pv.shape == (gh * gw, 3 * 2 * ps * ps)
    order = []
    for wr in range(gh // m):                   # merge windows in raster order,
        for wc in range(gw // m):
            for dr in range(m):                 # 2x2 patches inside each window in raster order
                for dc in range(m):
                    order.append((wr * m + dr) * gw + (wc * m + dc))
    lut = (np.arange(256, dtype=np.float32) - np.float32(127.5)) / np.float32(127.5)
    for k, patch_id in enumerate(order):
        vec = pv[k].reshape(3, 2, ps, ps)        # channel, temporal, patch_h, patch_w
        assert np.all(vec[0] == lut[patch_id]) and np.all(vec[1] == lut[200]) and np.all(vec[2] == lut[7])


def test_preprocess_rejects_bounds_that_trigger_a_second_hf_resize():
    data = NPZ["img__tiny_png_20x15"].tobytes()
    with pytest.raises(ValueError):
        ip.preprocess_image(data, min_pixels=4 * 32 * 32)
    with pytest.raises(ValueError):
        ip.preprocess_image(data, max_pixels=2 * ip.PROCESSOR_MAX_PIXELS)


def test_no_exif_transpose():
    data = NPZ["img__exif6_jpeg_120x80"].tobytes()
    _, grid = ip.preprocess_image(data)
    assert [int(x) for x in grid] == [1, 14, 20]  # stays landscape: WeMM ignores EXIF orientation
