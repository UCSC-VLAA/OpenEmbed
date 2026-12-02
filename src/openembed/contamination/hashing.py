"""Image and text signatures for train/eval contamination detection.

Everything here is a pure function of the input bytes/string, and every integer result is
computed with exact integer arithmetic (no BLAS, no float ties), so the eval index built on
one host and the training scan run on another agree bit for bit as long as Pillow decodes
the same pixels. Thresholds live in ``index.MatchParams``; this module only computes.

Image signature (``image_signature``)
-------------------------------------
Decoding: ``PIL.Image.open``; JPEGs are decoded in *draft mode* ``draft("L", (64, 64))``:
libjpeg's DCT-domain downscale (1/2, 1/4 or 1/8, the smallest keeping both sides >= 64) and
luma only. That is ~3x faster than a full RGB decode and, as a side effect, makes a 2x
resized copy land on nearly the same intermediate image. Other formats decode fully and go
through ``convert("L")`` (ITU-R 601 luma, the same weights as the JPEG Y channel). No EXIF
rotation (the eval harness does none either).

* ``sha256``   raw encoded bytes. Byte-identical copies.
* ``dhash``    dHash16: gray -> 17x16 BICUBIC, bit = right pixel > left pixel, row-major,
               256 bits packed MSB-first into 32 bytes. Same definition as
               ``stage0/step1_filter.dhash(img, 16)`` (64-bit dHash is NOT usable: unrelated
               white-background product photos collide at distance 0; see the
               dhash-dedup-calibration memory note).
* ``phash``    64-bit DCT hash: gray -> 32x32 LANCZOS, 2-D DCT-II restricted to the 8x8 lowest
               frequencies, bit = coefficient > median of the 64 (imagehash.phash layout),
               computed with a fixed-point integer DCT basis so it is exact. Stored as uint64
               (bit 63 = coefficient (0, 0)).
* ``thumb``    same-size re-encode key: blake2b-64 over ``b"W,H|"`` (ORIGINAL size) + the 8x8
               BOX gray thumbnail quantized to ``THUMB_LEVELS`` levels. Catches metadata-only
               changes and same-size re-encodes (the JPEG noise averages out over each 8x8
               cell); never matches across sizes.
* ``std``      standard deviation of the 32x32 gray image; low values mean a flat image whose
               perceptual hashes carry no information (index.MatchParams.min_std).
* ``gray32``   the 32x32 LANCZOS gray pixels (1024 bytes) behind the pHash; a cheap Pearson
               correlation prefilter for perceptual candidates (``gray_corr``).

Pixel verification (``decode_gray_hr`` + ``pixel_verify``)
---------------------------------------------------------
Hash proximity is not identity: calibration found different Statista/Pew charts, forms of the
same template, white-background product photos and flags at dHash <= 8 / pHash <= 4 with 32x32
correlation >= 0.99. Every perceptual candidate is therefore verified on 128x128 gray images
(JPEG draft to 256, LANCZOS): after a 3x3 box blur the fraction of pixels differing by more
than 32 gray levels must be <= ``max_frac`` AND the Pearson correlation >= ``min_corr``; row/column
projection profiles align crops or pads of up to 8% per axis; images smaller than 128 px are
compared at their own resolution; and a coarse 8x8 hue check rejects luma-identical but
differently colored pictures (flags). A 128x128 pass is then confirmed at the highest resolution
both images support (``fullres_verify``: min(384, shortest side)), where the text of
same-template charts, forms and letters differs (calibration: eight different Statista charts
and two different DocVQA letters/cheques passed at 128 px).

Text signature
--------------
* ``normalize_match_text``: image placeholders removed -> dataset-specific exact prefix and
  end-anchored regex strips (the registry's ``legacy_prefix`` / ``suffix_strip_regex``) ->
  NFKC -> casefold -> every run of non-alphanumeric characters (``[\\W_]+``) becomes one space
  -> whitespace collapsed -> any leading known instruction string removed (``GENERIC_PREFIXES``,
  compared in the same normalized form). Punctuation folding is deliberate: quotes around
  grounding expressions, a trailing period, ``Q:``/``A:`` markers must not defeat an exact match.
* ``text_key``: blake2b-64 of the normalized utf-8 (uint64).
* ``shingle_hashes``: byte 13-grams of the normalized utf-8, each mixed to a uint64
  (polynomial hash mod 2^64 + splitmix64 finalizer), sorted unique.
* ``minhash``: ``NUM_PERM`` universal hashes ``(a*x + b) mod 2^64 >> 32``, per-permutation min.
* ``lsh_band_keys``: ``LSH_BANDS`` bands x ``LSH_ROWS`` permutations each, mixed to uint64.
  P(candidate) = 1 - (1 - J^6)^21: 0.998 at J=0.8, 0.28 at J=0.5, 0.015 at J=0.3; every
  candidate is verified with the exact shingle Jaccard.
"""
from __future__ import annotations

import hashlib
import io
import re
import unicodedata
import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

HASH_VERSION = "contam_sig_v1"

# ----------------------------------------------------------------------------- image params
DRAFT_SIZE = (64, 64)
DHASH_W, DHASH_H = 17, 16
DHASH_BITS = DHASH_H * (DHASH_W - 1)          # 256
DHASH_BYTES = DHASH_BITS // 8                 # 32
DHASH_BANDS = 13                              # 13 > 12: exact multi-index recall for T <= 12
PHASH_SRC = 32
PHASH_LOW = 8
THUMB_SIZE = 8
THUMB_LEVELS = 8                              # 256 // 32: quantization step 32 gray levels
_THUMB_SHIFT = 5
assert (1 << (8 - _THUMB_SHIFT)) == THUMB_LEVELS

_U64 = np.uint64
_MASK64 = (1 << 64) - 1

try:                                            # numpy >= 2.0
    _bitwise_count = np.bitwise_count
except AttributeError:                          # pragma: no cover - old numpy
    _POPCNT8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)

    def _bitwise_count(x):
        x = np.asarray(x)
        if x.dtype == np.uint8:
            return _POPCNT8[x]
        if x.dtype == np.uint64:
            b = x.view(np.uint8).reshape(x.shape + (8,))
            return _POPCNT8[b].sum(axis=-1, dtype=np.uint8)
        raise TypeError(f"popcount for {x.dtype}")


def _dct_basis_int(n_low: int = PHASH_LOW, n: int = PHASH_SRC, scale_bits: int = 20) -> np.ndarray:
    """Fixed-point DCT-II basis cos(pi*k*(2i+1)/(2n)) * 2^scale_bits, rounded to int64.

    2-D products stay below 255 * 32^2 * 2^40 ~ 3e17 < 2^63, so int64 is exact."""
    k = np.arange(n_low)[:, None]
    i = np.arange(n)[None, :]
    return np.rint(np.cos(np.pi * k * (2 * i + 1) / (2 * n)) * (1 << scale_bits)).astype(np.int64)


_DCT_INT = _dct_basis_int()


@dataclass
class ImageSig:
    """Signature of one encoded image. ``ok`` is False when decoding failed (sha256 is still
    valid; the perceptual fields are zero)."""

    sha256: bytes
    ok: bool = False
    err: str = ""
    width: int = 0
    height: int = 0
    fmt: str = ""
    dhash: bytes = b"\x00" * DHASH_BYTES
    phash: int = 0
    thumb: int = 0
    std: float = 0.0
    gray32: bytes = b"\x00" * (PHASH_SRC * PHASH_SRC)


def _pil():
    from PIL import Image
    # Eval infographics and document pages can be very large; draft decoding keeps JPEG memory
    # small, so only refuse truly absurd sizes (error above 2x this).
    if Image.MAX_IMAGE_PIXELS is not None and Image.MAX_IMAGE_PIXELS < 1_000_000_000:
        Image.MAX_IMAGE_PIXELS = 1_000_000_000
    return Image


def decode_gray(data: bytes, draft_size: tuple[int, int] = DRAFT_SIZE):
    """Encoded bytes -> (8-bit gray PIL image, original (w, h), format). Raises on failure."""
    Image = _pil()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        im = Image.open(io.BytesIO(data))
        w, h = im.size
        fmt = im.format or ""
        if fmt == "JPEG":
            try:
                im.draft("L", draft_size)
            except Exception:                   # pragma: no cover - exotic JPEG modes
                pass
        if im.mode != "L":
            im = im.convert("L")
        else:
            im.load()
    return im, (int(w), int(h)), fmt


def _key64(*parts: bytes) -> int:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(p)
    return int.from_bytes(h.digest(), "little")


def signature_from_gray(gray, width: int, height: int, sha256: bytes, fmt: str = "") -> ImageSig:
    """Perceptual fields from an 8-bit gray PIL image (see the module docstring)."""
    Image = _pil()
    d = np.asarray(gray.resize((DHASH_W, DHASH_H), Image.BICUBIC), dtype=np.int16)
    dh = np.packbits(d[:, 1:] > d[:, :-1]).tobytes()

    p = np.asarray(gray.resize((PHASH_SRC, PHASH_SRC), Image.LANCZOS), dtype=np.int64)
    low = (_DCT_INT @ p @ _DCT_INT.T).ravel()           # exact int64
    s = np.sort(low)
    mid2 = s[31] + s[32]                                 # 2 * median, exact
    ph = int.from_bytes(np.packbits(2 * low > mid2).tobytes(), "big")

    t = np.asarray(gray.resize((THUMB_SIZE, THUMB_SIZE), Image.BOX), dtype=np.uint8) >> _THUMB_SHIFT
    thumb = _key64(b"%d,%d|" % (width, height), t.tobytes())
    return ImageSig(sha256=sha256, ok=True, width=width, height=height, fmt=fmt, dhash=dh,
                    phash=ph, thumb=thumb, std=float(p.std()),
                    gray32=p.astype(np.uint8).tobytes())


def image_signature(data: bytes, sha256: bytes | None = None) -> ImageSig:
    """Full signature of one encoded image; never raises (``ok=False`` on decode failure).
    ``sha256`` may be passed when the caller already hashed the bytes."""
    sha = sha256 if sha256 is not None else hashlib.sha256(data).digest()
    try:
        gray, (w, h), fmt = decode_gray(data)
        return signature_from_gray(gray, w, h, sha, fmt)
    except Exception as e:                      # noqa: BLE001 - any decoder failure
        return ImageSig(sha256=sha, ok=False, err=f"{type(e).__name__}: {str(e)[:80]}")


def sigs_to_arrays(sigs: Sequence[ImageSig]) -> dict[str, np.ndarray]:
    """List of ImageSig -> column arrays (the index/scan batch representation)."""
    n = len(sigs)
    out = {
        "sha256": np.zeros((n, 32), dtype=np.uint8),
        "dhash": np.zeros((n, DHASH_BYTES), dtype=np.uint8),
        "phash": np.zeros(n, dtype=np.uint64),
        "thumb": np.zeros(n, dtype=np.uint64),
        "width": np.zeros(n, dtype=np.int32),
        "height": np.zeros(n, dtype=np.int32),
        "std": np.zeros(n, dtype=np.float32),
        "gray32": np.zeros((n, PHASH_SRC * PHASH_SRC), dtype=np.uint8),
        "ok": np.zeros(n, dtype=bool),
    }
    for i, s in enumerate(sigs):
        out["sha256"][i] = np.frombuffer(s.sha256, dtype=np.uint8)
        out["ok"][i] = s.ok
        if s.ok:
            out["dhash"][i] = np.frombuffer(s.dhash, dtype=np.uint8)
            out["phash"][i] = s.phash
            out["thumb"][i] = s.thumb
            out["width"][i], out["height"][i] = s.width, s.height
            out["std"][i] = s.std
            out["gray32"][i] = np.frombuffer(s.gray32, dtype=np.uint8)
    return out


def gray_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise Pearson correlation of paired uint8[N, 1024] gray32 rows (0 for a flat row)."""
    a = np.atleast_2d(np.asarray(a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(b, dtype=np.float64))
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    den = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    num = (a * b).sum(axis=1)
    return np.where(den > 0, num / np.maximum(den, 1e-12), 0.0).astype(np.float32)


# ----------------------------------------------------------------------------- pixel verification
HR_SIZE = 128
HR_MIN_SIZE = 24
HR_DIFF_LEVEL = 32
ALIGN_MAX_CROP = 0.08            # per axis
ALIGN_SCALE_STEP = 0.005
CHROMA_CELLS = 8


def decode_gray_hr(data: bytes, size: int = HR_SIZE) -> np.ndarray:
    """Encoded bytes -> uint8[size, size] gray (JPEG draft to 2*size, LANCZOS). Raises."""
    Image = _pil()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG":
            try:
                im.draft("L", (2 * size, 2 * size))
            except Exception:                   # pragma: no cover
                pass
        im = im.convert("L")
        return np.asarray(im.resize((size, size), Image.LANCZOS), dtype=np.uint8)


FULLRES_MAX_SIDE = 384


def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the image header (no pixel decode). Raises."""
    Image = _pil()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Image.open(io.BytesIO(data)).size


def fullres_verify(train_data: bytes, eval_data: bytes, *, max_side: int = FULLRES_MAX_SIDE,
                   max_frac: float = 0.01, min_corr: float = 0.90, align: bool = True,
                   max_block: float | None = 0.03) -> tuple[bool, float, float, str, int]:
    """Stage-2 confirmation at the highest resolution both images support:
    R = min(max_side, shortest side of either image). Returns (ok, frac, corr, how, R); R <= 128
    means stage 1 already compared at native resolution and the pair is accepted unchanged."""
    tw, th = image_size(train_data)
    ew, eh = image_size(eval_data)
    r = int(min(max_side, tw, th, ew, eh))
    if r <= HR_SIZE:
        return True, 0.0, 1.0, "native_le_128", r
    ok, f, c, how = pixel_verify(decode_gray_hr(train_data, r), decode_gray_hr(eval_data, r),
                                 max_frac=max_frac, min_corr=min_corr, align=align,
                                 max_block=max_block)
    return ok, f, c, how, r


def decode_chroma(data: bytes, cells: int = CHROMA_CELLS) -> np.ndarray:
    """Encoded bytes -> int8[cells, cells, 2] mean (Cb-128, Cr-128) per cell. Raises."""
    Image = _pil()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        im = Image.open(io.BytesIO(data))
        if im.format == "JPEG":
            try:
                im.draft("RGB", (8 * cells, 8 * cells))
            except Exception:                   # pragma: no cover
                pass
        ycc = np.asarray(im.convert("RGB").convert("YCbCr").resize((cells, cells), Image.BOX),
                         dtype=np.int16)
    return np.clip(ycc[..., 1:] - 128, -128, 127).astype(np.int8)


def chroma_consistent(ca: np.ndarray, cb: np.ndarray, *, min_mag: float = 12.0,
                      max_angle: float = 45.0, max_bad_frac: float = 0.25) -> tuple[bool, float]:
    """Hue agreement of two chroma grids: among cells that are chromatic (|CbCr| >= min_mag) in
    BOTH images, at most ``max_bad_frac`` may differ in hue angle by more than ``max_angle``
    degrees. Grayscale / desaturated copies have few chromatic cells and pass (luma decides)."""
    a = ca.astype(np.float64)
    b = cb.astype(np.float64)
    ma, mb = np.hypot(a[..., 0], a[..., 1]), np.hypot(b[..., 0], b[..., 1])
    both = (ma >= min_mag) & (mb >= min_mag)
    n = int(both.sum())
    if n < 4:
        return True, 0.0
    ang = np.degrees(np.abs(np.arctan2(a[..., 1], a[..., 0]) - np.arctan2(b[..., 1], b[..., 0])))
    ang = np.minimum(ang, 360.0 - ang)
    bad = float(((ang > max_angle) & both).sum()) / n
    return bad <= max_bad_frac, bad


def _blur(g: np.ndarray) -> np.ndarray:
    from PIL import ImageFilter
    Image = _pil()
    return np.asarray(Image.fromarray(g).filter(ImageFilter.BoxBlur(1)), dtype=np.int16)


def _resize_sq(g: np.ndarray, n: int, box=None) -> np.ndarray:
    Image = _pil()
    return np.asarray(Image.fromarray(g).resize((n, n), Image.LANCZOS, box=box), dtype=np.uint8)


BLOCK_GRID = 16


def diff_block_max(a: np.ndarray, b: np.ndarray, level: int = HR_DIFF_LEVEL,
                   grid: int = BLOCK_GRID) -> float:
    """Largest share of differing pixels (|blur(a) - blur(b)| > level) in any of grid x grid
    blocks: localized differences (other text, other values) that a global fraction hides."""
    d = np.abs(_blur(a) - _blur(b)) > level
    n = d.shape[0]
    bs = max(1, n // grid)
    g = n // bs
    return float(d[:g * bs, :g * bs].reshape(g, bs, g, bs).mean(axis=(1, 3)).max())


def frac_corr(a: np.ndarray, b: np.ndarray, level: int = HR_DIFF_LEVEL) -> tuple[float, float]:
    """(fraction of pixels with |blur(a) - blur(b)| > level, Pearson correlation of a and b)."""
    d = np.abs(_blur(a) - _blur(b))
    frac = float((d > level).mean())
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return frac, (float((x * y).sum() / den) if den > 0 else 0.0)


def _profile_scan(big: np.ndarray, tgt: np.ndarray, tv: float, scales, off_fn) -> tuple[float, float, float]:
    n = big.size
    grid = np.arange(n, dtype=np.float64)
    best = (np.inf, 1.0, 0.0)
    for sc in scales:
        offs = off_fn(sc)
        if offs.size == 0:
            continue
        pos = offs[:, None] * n + (grid[None, :] + 0.5) * sc - 0.5
        seg = np.interp(pos.ravel(), grid, big).reshape(pos.shape)
        seg -= seg.mean(axis=1, keepdims=True)
        err = ((seg - tgt) ** 2).mean(axis=1) / tv
        k = int(err.argmin())
        if err[k] < best[0] - 1e-12:
            best = (float(err[k]), float(sc), float(offs[k]))
    return best


def _profile_fit(big: np.ndarray, small: np.ndarray) -> tuple[float, float, float]:
    """Best window [o, o+s] (fractions, s >= 1 - ALIGN_MAX_CROP) of the 1-D profile ``big`` that,
    stretched to full length, matches ``small``: a coarse pass (scale step 0.005, half-pixel
    offsets) refined around its optimum (scale step 0.001, 0.1-pixel offsets).
    Returns (normalized error, s, o)."""
    n = big.size
    big = big.astype(np.float64)
    tgt = small.astype(np.float64) - small.mean()
    tv = float((tgt * tgt).mean()) + 1e-6
    coarse = _profile_scan(
        big, tgt, tv, np.arange(1.0, 1.0 - ALIGN_MAX_CROP - 1e-9, -ALIGN_SCALE_STEP),
        lambda sc: np.linspace(0.0, 1.0 - sc, max(1, int(np.ceil((1.0 - sc) * n * 2)) + 1)))
    _, s0, o0 = coarse
    lo = max(1.0 - ALIGN_MAX_CROP, s0 - ALIGN_SCALE_STEP)
    hi = min(1.0, s0 + ALIGN_SCALE_STEP)
    fine_scales = np.unique(np.clip(np.round(np.arange(lo, hi + 1e-9, 0.001), 6), lo, hi))

    def fine_offs(sc):
        cand = o0 + np.arange(-1.0, 1.0001, 0.1) / n
        return cand[(cand >= -1e-12) & (cand <= 1.0 - sc + 1e-12)].clip(0.0, max(0.0, 1.0 - sc))

    fine = _profile_scan(big, tgt, tv, fine_scales, fine_offs)
    return fine if fine[0] <= coarse[0] else coarse


def pixel_verify(train_hr: np.ndarray, eval_hr: np.ndarray, *, max_frac: float = 0.01,
                 min_corr: float = 0.90, align: bool = True, size: int | None = None,
                 train_chroma: np.ndarray | None = None, eval_chroma: np.ndarray | None = None,
                 max_block: float | None = None) -> tuple[bool, float, float, str]:
    """Same picture? Returns (ok, frac, corr, how).

    ``size`` compares at a lower resolution (the smaller image's short side) so tiny images
    are not judged on upsampling blur. Alignment: when the identity comparison fails, the
    row/column mean profiles give the crop window (up to ALIGN_MAX_CROP per axis, independent
    x/y) of either image inside the other; that window is resampled and compared again.
    ``how`` = identity | crop_eval@SXxSY | crop_train@SXxSY | chroma_mismatch."""
    a, b = train_hr, eval_hr
    if size is not None and size < a.shape[0]:
        size = max(HR_MIN_SIZE, int(size))
        a, b = _resize_sq(a, size), _resize_sq(b, size)
    def passes(x, y, f_, c_):
        return f_ <= max_frac and c_ >= min_corr and (
            max_block is None or diff_block_max(x, y) <= max_block)

    f, c = frac_corr(a, b)
    tried = [("identity", f, c)]
    ok = passes(a, b, f, c)
    if not ok and align:
        for how, big, small in (("crop_eval", b, a), ("crop_train", a, b)):
            _, sx, ox = _profile_fit(big.mean(axis=0), small.mean(axis=0))
            _, sy, oy = _profile_fit(big.mean(axis=1), small.mean(axis=1))
            if sx >= 1.0 and sy >= 1.0:
                continue
            n = big.shape[0]
            win = _resize_sq(big, n, box=(ox * n, oy * n, (ox + sx) * n, (oy + sy) * n))
            f2, c2 = frac_corr(small, win)
            tried.append((f"{how}@{sx:.3f}x{sy:.3f}", f2, c2))
            if passes(small, win, f2, c2):
                ok = True
                tried[-1] = tried[-1] + ("pass",)
                break
    if ok:
        passing = [t for t in tried if len(t) == 4] or [tried[0]]
        how, f, c = passing[0][:3]
    else:
        how, f, c = min(tried, key=lambda t: t[1])[:3]
    if ok and train_chroma is not None and eval_chroma is not None:
        cok, bad = chroma_consistent(train_chroma, eval_chroma)
        if not cok:
            return False, f, c, f"chroma_mismatch:{bad:.2f}"
    return ok, f, c, how


# ----------------------------------------------------------------------------- hamming / bands
def hamming_packed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between packed uint8 bit rows; broadcasts over leading axes."""
    return _bitwise_count(np.bitwise_xor(a, b)).sum(axis=-1, dtype=np.int32)


def dhash_words(packed: np.ndarray) -> np.ndarray:
    """uint8[N, 32] -> uint64[N, 4] (big-endian words; same bit order as the packed bytes)."""
    packed = np.ascontiguousarray(np.atleast_2d(packed), dtype=np.uint8)
    return packed.view(">u8").astype(np.uint64)


def hamming_words(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamming distance between uint64 word rows; broadcasts over leading axes."""
    return _bitwise_count(np.bitwise_xor(a, b)).sum(axis=-1, dtype=np.int32)


def hamming_u64(a, b) -> np.ndarray:
    return _bitwise_count(np.bitwise_xor(np.asarray(a, dtype=_U64), np.asarray(b, dtype=_U64))
                          ).astype(np.int32)


def dhash_band_bounds(n_bands: int = DHASH_BANDS, n_bits: int = DHASH_BITS) -> list[tuple[int, int]]:
    """Contiguous bit ranges tiling the hash (same tiling as stage0/step1_dedup.py)."""
    return [((b * n_bits) // n_bands, ((b + 1) * n_bits) // n_bands) for b in range(n_bands)]


def dhash_band_values(packed: np.ndarray, n_bands: int = DHASH_BANDS) -> np.ndarray:
    """uint8[N, 32] packed dHash16 -> uint64[N, n_bands] band values.

    Two hashes at Hamming distance d <= n_bands - 1 agree exactly on at least one band
    (pigeonhole), so band-equality candidate generation is exact for T <= 12."""
    packed = np.atleast_2d(np.asarray(packed, dtype=np.uint8))
    bits = np.unpackbits(packed, axis=1).astype(_U64)
    out = np.empty((packed.shape[0], n_bands), dtype=_U64)
    for j, (lo, hi) in enumerate(dhash_band_bounds(n_bands, packed.shape[1] * 8)):
        w = (np.uint64(1) << np.arange(hi - lo - 1, -1, -1, dtype=_U64))
        out[:, j] = bits[:, lo:hi] @ w
    return out


def dhash_popcount(packed: np.ndarray) -> np.ndarray:
    return _bitwise_count(np.atleast_2d(np.asarray(packed, dtype=np.uint8))).sum(axis=1,
                                                                                 dtype=np.int32)


# ----------------------------------------------------------------------------- text
TEXT_NORM_VERSION = "contam_text_v1"
SHINGLE_N = 13
NUM_PERM = 128
LSH_BANDS = 21
LSH_ROWS = 6
MINHASH_MAX_BYTES = 20_000          # longer texts are truncated before shingling

_PLACEHOLDER_RE = re.compile(r"<\|image_\d+\|>|<\|image\|>|<image>")
_NONWORD_RE = re.compile(r"[\W_]+", re.UNICODE)


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).casefold()
    return " ".join(_NONWORD_RE.sub(" ", s).split())


def _generic_prefixes() -> tuple[str, ...]:
    """Normalized instruction strings that may be baked into stored text (eval qry/tgt
    instructions, registry instruction table, registry baked prefixes, harness default)."""
    raw: set[str] = {"Represent the user's input.", "Represent the given image",
                     "Represent the given image with related text information:",
                     "Represent the given Wikipedia image with related text information:",
                     "Represent the given cropped image of the object",
                     "Find the passage that answers this question:",
                     "Answer the question using a single word or phrase."}
    try:
        from openembed.registry import load_registry_module
        mod = load_registry_module()
        for name in ("EVAL_QRY_INST", "EVAL_TGT_INST", "INSTRUCTIONS"):
            raw.update(v for v in getattr(mod, name, {}).values() if v)
        raw.update(v for k, v in vars(mod).items() if k.startswith("P_") and isinstance(v, str))
    except Exception:                           # registry not importable: built-in list only
        pass
    folded = {_fold(r) for r in raw}
    folded.discard("")
    return tuple(sorted(folded, key=lambda x: (-len(x), x)))


_GENERIC_PREFIXES: tuple[str, ...] | None = None


def generic_prefixes() -> tuple[str, ...]:
    global _GENERIC_PREFIXES
    if _GENERIC_PREFIXES is None:
        _GENERIC_PREFIXES = _generic_prefixes()
    return _GENERIC_PREFIXES


def set_generic_prefixes(prefixes: Sequence[str]) -> None:
    """Pin the generic instruction list (the index manifest stores the list it was built
    with, so a later registry edit cannot silently change text keys between index and scan)."""
    global _GENERIC_PREFIXES
    folded = {_fold(p) for p in prefixes}
    folded.discard("")
    _GENERIC_PREFIXES = tuple(sorted(folded, key=lambda x: (-len(x), x)))


def normalize_match_text(s: str, *, prefixes: Iterable[str] = (),
                         suffix_regexes: Iterable["re.Pattern[str] | str"] = (),
                         strip_generic: bool = True) -> str:
    """Normalization used for both the eval text index and training texts (module doc)."""
    if not s:
        return ""
    s = _PLACEHOLDER_RE.sub(" ", s).strip()
    for p in prefixes:
        if p and s.startswith(p):
            s = s[len(p):]
        elif p and s.startswith(p.strip()):
            s = s[len(p.strip()):]
    for rx in suffix_regexes:
        s = re.sub(rx, "", s) if isinstance(rx, str) else rx.sub("", s)
    s = _fold(s)
    if strip_generic and s:
        for _ in range(3):
            for g in generic_prefixes():
                if s == g:
                    return ""
                if s.startswith(g + " "):
                    s = s[len(g) + 1:]
                    break
            else:
                break
    return s


def text_key(norm: str) -> int:
    """uint64 key of a normalized text (0 is never produced for a non-empty string in practice;
    empty strings are not indexed)."""
    return _key64(norm.encode("utf-8"))


_SHINGLE_P = np.uint64(1099511628211)          # FNV-64 prime


def _mix64(x: np.ndarray) -> np.ndarray:
    """splitmix64 finalizer, uint64 arrays with wraparound."""
    x = np.asarray(x, dtype=_U64)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _powers(n: int) -> np.ndarray:
    vals = [pow(1099511628211, n - 1 - j, 1 << 64) for j in range(n)]
    return np.array(vals, dtype=_U64)


_POW = _powers(SHINGLE_N)


def shingle_hashes(norm: str, n: int = SHINGLE_N) -> np.ndarray:
    """Sorted unique uint64 hashes of the byte n-grams of ``norm`` (utf-8). A string shorter
    than n bytes yields one shingle (the whole string); an empty string yields none."""
    b = np.frombuffer(norm.encode("utf-8")[:MINHASH_MAX_BYTES], dtype=np.uint8)
    if b.size == 0:
        return np.zeros(0, dtype=_U64)
    if b.size < n:
        h = np.array([b.astype(_U64) @ _powers(b.size)], dtype=_U64)
    else:
        pw = _POW if n == SHINGLE_N else _powers(n)
        win = np.lib.stride_tricks.sliding_window_view(b, n).astype(_U64)
        with np.errstate(over="ignore"):
            h = win @ pw
    with np.errstate(over="ignore"):
        return np.unique(_mix64(h))


def _perm_params(num_perm: int) -> tuple[np.ndarray, np.ndarray]:
    a = [int.from_bytes(hashlib.blake2b(b"contam-minhash-a:%d" % k, digest_size=8).digest(),
                        "little") | 1 for k in range(num_perm)]
    b = [int.from_bytes(hashlib.blake2b(b"contam-minhash-b:%d" % k, digest_size=8).digest(),
                        "little") for k in range(num_perm)]
    return np.array(a, dtype=_U64), np.array(b, dtype=_U64)


_MH_A, _MH_B = _perm_params(NUM_PERM)


def minhash(shingles: np.ndarray, num_perm: int = NUM_PERM) -> np.ndarray:
    """uint32[num_perm] MinHash signature of a shingle-hash set (all-ones for an empty set)."""
    if shingles.size == 0:
        return np.full(num_perm, 0xFFFFFFFF, dtype=np.uint32)
    a, b = (_MH_A, _MH_B) if num_perm == NUM_PERM else _perm_params(num_perm)
    with np.errstate(over="ignore"):
        v = (shingles.astype(_U64)[:, None] * a[None, :] + b[None, :]) >> np.uint64(32)
    return v.min(axis=0).astype(np.uint32)


def lsh_band_keys(sig: np.ndarray, bands: int = LSH_BANDS, rows: int = LSH_ROWS) -> np.ndarray:
    """uint32[..., NUM_PERM] signatures -> uint64[..., bands] band keys (band index salted in)."""
    sig = np.asarray(sig, dtype=np.uint32)
    lead = sig.shape[:-1]
    s = sig[..., :bands * rows].reshape(lead + (bands, rows)).astype(_U64)
    with np.errstate(over="ignore"):
        h = np.broadcast_to(np.arange(1, bands + 1, dtype=_U64) * np.uint64(0x9E3779B97F4A7C15),
                            lead + (bands,)).copy()
        for r in range(rows):
            h = _mix64(h * _SHINGLE_P + s[..., r])
    return h


def jaccard_sorted(a: np.ndarray, b: np.ndarray) -> float:
    """Exact Jaccard of two sorted-unique uint64 arrays."""
    if a.size == 0 and b.size == 0:
        return 1.0
    inter = np.intersect1d(a, b, assume_unique=True).size
    return inter / float(a.size + b.size - inter)
