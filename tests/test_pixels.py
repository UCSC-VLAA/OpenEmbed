"""uint8 patches + on-device normalization must reproduce WeMM eval ``pixel_values`` exactly.

References: ``image_processing.preprocess_image`` (bitwise equal to WeMM's pipeline on 117 real MMEB
images, see test_image_processing.py) on (a) the golden synthetic images stored in
``tests/fixtures/wemm_prompt_goldens_pixels.npz`` (plus their stored HF pixel codes) and (b) the real
dataset images in ``tests/fixtures/adapters/real_rows.tfrecord``. CPU only.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import image_processing as ip  # noqa: E402
from openembed import pixels as px  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures")
NPZ = np.load(os.path.join(FIX, "wemm_prompt_goldens_pixels.npz"))
with open(os.path.join(FIX, "wemm_prompt_goldens.json")) as _f:
    GOLDEN = json.load(_f)

SYNTHETIC = sorted(k[len("img__"):] for k in NPZ.files if k.startswith("img__"))
BUDGETS = (ip.OPENEMBED_MAX_PIXELS, ip.TRAIN_MAX_PIXELS, 256 * 32 * 32)


def _real_images(limit=40):
    out = []
    with open(os.path.join(FIX, "adapters", "real_rows.tfrecord"), "rb") as fh:
        for payload in tp.iter_tfrecord(fh):
            for name, (kind, vals) in tp.parse_example(payload).items():
                for v in vals if kind == "bytes" else ():
                    if tp.image_kind(bytes(v)) and len(v) > 64:
                        out.append(bytes(v))
    seen, uniq = set(), []
    for b in out:
        h = hashlib.sha1(b).hexdigest()
        if h not in seen:
            seen.add(h)
            uniq.append(b)
    return uniq[:limit]


REAL = _real_images()


def _check_exact(data: bytes, max_pixels: int):
    try:
        ref, grid = ip.preprocess_image(data, max_pixels=max_pixels)
    except ValueError:
        with pytest.raises(ValueError):
            px.image_to_patches_u8(data, max_pixels=max_pixels)
        return None
    u8, g = px.image_to_patches_u8(data, max_pixels=max_pixels)
    assert list(g) == [int(x) for x in grid]
    assert u8.dtype == np.uint8 and u8.shape == (ref.shape[0], px.PATCH_DIM_U8)
    assert u8.nbytes * 8 == ref.nbytes                      # 1/8 of the float32 bytes
    got = px.normalize_patches_np(u8)
    assert got.dtype == np.float32 and got.shape == ref.shape
    assert np.array_equal(got, ref)                          # bit-exact
    return u8, ref


@pytest.mark.parametrize("name", SYNTHETIC)
@pytest.mark.parametrize("max_pixels", BUDGETS)
def test_normalize_matches_preprocess_on_golden_images(name, max_pixels):
    _check_exact(NPZ[f"img__{name}"].tobytes(), max_pixels)


def test_normalize_matches_stored_hf_pixel_codes():
    """The npz stores HF pixel_values as uint8 codes for 8 golden images (eval max_pixels)."""
    n = 0
    for s in GOLDEN["samples"]:
        for im in s.get("images", []):
            key = im.get("npz_codes")
            if not key:
                continue
            name = im["ref"].split("/", 1)[1]
            u8, grid = px.image_to_patches_u8(NPZ[f"img__{name}"].tobytes(),
                                              max_pixels=s.get("max_pixels", ip.OPENEMBED_MAX_PIXELS))
            codes = NPZ[key]
            assert list(grid) == im["grid_thw"]
            # the temporal copies of the HF vector are identical and equal our uint8 patch
            hf = codes.reshape(codes.shape[0], 3, 2, 16, 16)
            assert np.array_equal(hf[:, :, 0], hf[:, :, 1])
            assert np.array_equal(hf[:, :, 0].reshape(codes.shape[0], -1), u8)
            ref = (codes.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
            assert np.array_equal(px.normalize_patches_np(u8), ref)
            n += 1
    assert n >= 8


@pytest.mark.parametrize("max_pixels", (ip.OPENEMBED_MAX_PIXELS, ip.TRAIN_MAX_PIXELS))
def test_normalize_matches_preprocess_on_real_dataset_images(max_pixels):
    assert len(REAL) >= 20
    checked = sum(_check_exact(b, max_pixels) is not None for b in REAL)
    assert checked >= 20


def test_jax_normalize_is_bit_exact_and_jittable():
    jax = pytest.importorskip("jax")
    u8_all, ref_all = [], []
    for b in REAL[:6] + [NPZ["img__rgb_jpeg_300x200"].tobytes()]:
        u8, ref = _check_exact(b, ip.TRAIN_MAX_PIXELS)
        u8_all.append(u8)
        ref_all.append(ref)
    u8 = np.concatenate(u8_all)
    ref = np.concatenate(ref_all)
    got = np.asarray(jax.jit(px.normalize_patches_jax)(u8))
    assert got.dtype == np.float32 and np.array_equal(got, ref)
    # leading batch axes (e.g. [shards, P, 768]) are kept
    pad = (-u8.shape[0]) % 4
    u8p = np.concatenate([u8, np.zeros((pad, 768), np.uint8)]).reshape(4, -1, 768)
    got4 = np.asarray(px.normalize_patches(jax.numpy.asarray(u8p)))
    assert got4.shape == (4, u8p.shape[1], 1536)
    assert np.array_equal(got4.reshape(-1, 1536)[: ref.shape[0]], ref)
    assert float(np.abs(got - ref).max()) <= 1e-6


def test_patchify_u8_merge_window_order():
    ps, m = px.PATCH_SIZE, px.MERGE_SIZE
    gh, gw = 4, 6
    img = np.zeros((gh * ps, gw * ps, 3), dtype=np.uint8)
    for r in range(gh):
        for c in range(gw):
            img[r * ps:(r + 1) * ps, c * ps:(c + 1) * ps] = (r * gw + c, 200, 7)
    u8, grid = px.patchify_u8(img)
    assert grid == (1, gh, gw) and u8.shape == (gh * gw, 768)
    k = 0
    for wr in range(gh // m):
        for wc in range(gw // m):
            for dr in range(m):
                for dc in range(m):
                    vec = u8[k].reshape(3, ps, ps)
                    assert np.all(vec[0] == (wr * m + dr) * gw + (wc * m + dc))
                    assert np.all(vec[1] == 200) and np.all(vec[2] == 7)
                    k += 1
    ref, _ = ip.patchify(img)
    assert np.array_equal(px.normalize_patches_np(u8), ref)


def test_image_size_reads_header_only_and_matches_decode():
    for b in REAL[:10]:
        w, h = px.image_size(b)
        im = ip.load_image(b)
        assert im.size == (w, h)


def test_draft_decode_is_opt_in_and_not_default():
    b = NPZ["img__jpeg_1600x1200"].tobytes()
    exact, g1 = px.image_to_patches_u8(b, max_pixels=256 * 32 * 32)
    draft, g2 = px.image_to_patches_u8(b, max_pixels=256 * 32 * 32, decode_mode="draft")
    assert g1 == g2
    default, _ = px.image_to_patches_u8(b, max_pixels=256 * 32 * 32)
    assert np.array_equal(default, exact)
    with pytest.raises(ValueError):
        px.image_to_patches_u8(b, decode_mode="fast")
