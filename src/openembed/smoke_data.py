"""Synthetic rows for the TPU smoke / memory ladder, packed by the REAL packer into batch contract v2.

* :func:`synthetic_rows` - deterministic (seed, step) ``openembed.processor.ProcessedRow`` objects with a learnable
  signal (the positive shares the query's 8 "topic" tokens in another order with fresh filler; negatives carry other
  topics) and controllable sizes, so a step can fill a production geometry (memory ladder at real shapes). Kinds:
  ``t2t`` (text query / positive / text negatives), ``it2t`` (image + text query, text positive, text negatives),
  ``t2i`` (text query, image + text positive). Image pixels come from a per-grid random uint8 pool (content does not
  matter for memory/throughput; the topic tokens carry the signal); every image gets a distinct content key, so the
  packer gives each one its own vision slot.
* :data:`LADDER_SPECS` - per production geometry id, row sizes that fill its measured capacity (loader report §6).
* :func:`scale_geometry` - a smaller per-host geometry (rows, columns, documents, bins and vision slots scaled from a
  production one; the same id, so the registry geometry map still applies).

numpy only (+ openembed.processor / openembed.geometry dataclasses). No JAX.
"""
from __future__ import annotations

import dataclasses
import hashlib
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from models.qwen35_positions import get_rope_index

__all__ = ["TokenIds", "QWEN35_IDS", "SynthSpec", "LADDER_SPECS", "synthetic_rows", "scale_geometry", "grid_for_tokens"]


@dataclasses.dataclass(frozen=True)
class TokenIds:
    pad: int = 248044
    im_start: int = 248045
    im_end: int = 248046
    vision_start: int = 248053
    vision_end: int = 248054
    image_pad: int = 248056
    embedding: int = 248077
    user: int = 846
    newline: int = 198
    content_lo: int = 1000
    content_hi: int = 150000


QWEN35_IDS = TokenIds()


@dataclasses.dataclass(frozen=True)
class SynthSpec:
    kind: str                                   # t2t | it2t | t2i | it2i
    query_len: Tuple[int, int] = (24, 96)       # text content tokens [lo, hi)
    pos_len: Tuple[int, int] = (48, 192)
    n_neg: int = 0
    neg_len: Tuple[int, int] = (48, 192)
    n_image_neg: int = 0                        # mined image negatives per row (t2i / it2i kinds only)
    image_tokens: Tuple[Tuple[int, int, float], ...] = ((256, 1025, 1.0),)   # mixture of [lo, hi) token ranges
    image_budget: int = 1024


# Row sizes that fill the production geometries (configs/openembed/geometries_stage1.py, R = 512 rows/host); the
# rows imitate the measured medians.
LADDER_SPECS: Dict[str, SynthSpec] = {
    "t2t": SynthSpec("t2t", query_len=(22, 34), pos_len=(115, 165), n_neg=8, neg_len=(115, 165)),       # paq-like
    "it2t": SynthSpec("it2t", query_len=(40, 120), pos_len=(4, 12), n_neg=1, neg_len=(4, 12),
                      image_tokens=((180, 256, 0.25), (400, 512, 0.30), (800, 1015, 0.45)), image_budget=1024),
    "it2t_doc": SynthSpec("it2t", query_len=(10, 40), pos_len=(4, 16), n_neg=1, neg_len=(4, 16),
                          image_tokens=((1200, 1271, 1.0),), image_budget=1280),                          # DocVQA-like
    "t2i": SynthSpec("t2i", query_len=(120, 190), pos_len=(6, 10), image_tokens=((200, 256, 0.5), (262, 420, 0.5)),
                     image_budget=1024),                                                                    # VisDial-like
    "t2i_doc": SynthSpec("t2i", query_len=(10, 40), pos_len=(4, 10), image_tokens=((800, 1015, 0.6), (1200, 1271, 0.4)),
                         image_budget=1280),                                              # page retrieval (4K + 5.12K)
    "it2i": SynthSpec("it2i", query_len=(10, 40), pos_len=(4, 10),
                      image_tokens=((180, 256, 0.3), (400, 512, 0.3), (800, 1015, 0.4)), image_budget=1024),  # CIRR-like
    "it2i_large": SynthSpec("it2i", query_len=(10, 40), pos_len=(4, 10),
                            image_tokens=((180, 256, 0.35), (400, 512, 0.2), (800, 1015, 0.45)), image_budget=1024),
    # P0-b: the same rows plus k mined image negatives, which are candidate IMAGE documents -- (1 + k) columns
    # and (1 + k) vision slots per row instead of 1. VisDial binds t2i_hn (its images measure 267 tokens on
    # average against 91 / 100 for MSCOCO_t2i / VisualNews_t2i), CIRR binds it2i_hn.
    "t2i_hn": SynthSpec("t2i", query_len=(120, 190), pos_len=(6, 10), image_tokens=((200, 256, 0.5), (262, 420, 0.5)),
                        image_budget=1024, n_image_neg=3),                                              # VisDial-like
    # CIRR-like: its measured images are SMALL (p50 88, p95 112, p99 144, max 304 tokens), unlike the edit
    # corpora that size 'it2i'. Getting this wrong puts the documents in the 4096 bucket, which it2i_hn sizes
    # at 16 slots, and a step then packs 3 rows instead of 512 (seen 2026-09-19 before this was fixed).
    "it2i_hn": SynthSpec("it2i", query_len=(10, 40), pos_len=(4, 10),
                         image_tokens=((64, 96, 0.3), (96, 128, 0.45), (128, 200, 0.2), (200, 320, 0.05)),
                         image_budget=1024, n_image_neg=3),
}


def _key64(*parts) -> int:
    h = hashlib.blake2b(digest_size=8)
    for p in parts:
        h.update(p if isinstance(p, (bytes, bytearray)) else str(p).encode())
    return int.from_bytes(h.digest(), "little", signed=True)


def grid_for_tokens(n_tok: int, flip: bool = False) -> Tuple[int, int, int]:
    """(1, gh, gw) patches with gh*gw/4 <= n_tok as close as possible, aspect ratio within [1/3, 3]."""
    best = None
    for a in range(1, 400):
        b = n_tok // a
        if b < 1:
            break
        if 1 / 3 <= a / b <= 3 and (best is None or a * b > best[0] * best[1]):
            best = (a, b)
    a, b = best
    if flip:
        a, b = b, a
    return (1, 2 * a, 2 * b)


_POOL: Dict[Tuple[int, int, int], np.ndarray] = {}


def _pool_patches(grid) -> np.ndarray:
    arr = _POOL.get(grid)
    if arr is None:
        rng = np.random.default_rng(list(grid))
        arr = rng.integers(0, 256, (grid[0] * grid[1] * grid[2], 768), dtype=np.uint8)
        _POOL[grid] = arr
    return arr


def synthetic_rows(spec: SynthSpec, n_rows: int, *, seed: int, step: int, dataset_id: str = "synthetic",
                   ids: TokenIds = QWEN35_IDS, patches: bool = True):
    from openembed.processor import ROLE_NEGATIVE, ROLE_POSITIVE, ROLE_QUERY, Doc, ImageData, ProcessedRow

    T = ids
    rng = np.random.default_rng([seed, step, {"t2t": 1, "it2t": 2, "t2i": 3, "it2i": 4}[spec.kind]])
    lo_hi = [(lo, hi) for lo, hi, _ in spec.image_tokens]
    w = np.asarray([x for _, _, x in spec.image_tokens], np.float64)
    w = w / w.sum()

    def text_doc(content, role, c_key=0):
        a = np.concatenate([[T.im_start, T.user, T.newline], content, [T.im_end, T.embedding]]).astype(np.int32)
        pos = np.broadcast_to(np.arange(a.shape[0], dtype=np.int32)[None], (3, a.shape[0])).copy()
        return Doc(a, pos, (), role, int(c_key), _key64(a.tobytes()))

    def image_doc(im, content, role, c_key=0):
        a = np.concatenate([[T.im_start, T.user, T.vision_start], np.full(im.n_tokens, T.image_pad), [T.vision_end],
                            content, [T.im_end, T.embedding]]).astype(np.int32)
        pos, _ = get_rope_index(a[None].astype(np.int64), image_grid_thw=np.asarray([im.grid], np.int64),
                                image_token_id=T.image_pad, vision_start_token_id=T.vision_start)
        return Doc(a, pos[:, 0, :].astype(np.int32), (im.slot_key,), role, int(c_key), _key64(a.tobytes(), im.key))

    def image(uid):
        lo, hi = lo_hi[int(rng.choice(len(lo_hi), p=w))]
        nt = int(rng.integers(lo, hi))
        grid = grid_for_tokens(nt, flip=bool(rng.random() < 0.5))
        nt = grid[1] * grid[2] // 4
        return ImageData(_key64("img", seed, uid), grid, nt, spec.image_budget,
                         _pool_patches(grid) if patches else None)

    rows = []
    for i in range(n_rows):
        topic = rng.integers(T.content_lo, T.content_hi, 8)

        def content(rng_range, t):
            n = int(rng.integers(*rng_range))
            filler = rng.integers(T.content_lo, T.content_hi, max(n - t.shape[0], 0))
            c = np.concatenate([t, filler])
            rng.shuffle(c)
            return c

        uid = f"{step}/{i}"
        images = {}
        pos_key = _key64("c", seed, uid)
        if spec.kind == "it2t":
            im = image(uid)
            images[im.slot_key] = im
            query = image_doc(im, content(spec.query_len, topic), ROLE_QUERY)
            positive = text_doc(content(spec.pos_len, topic), ROLE_POSITIVE, pos_key)
        elif spec.kind == "t2i":
            im = image(uid)
            images[im.slot_key] = im
            query = text_doc(content(spec.query_len, topic), ROLE_QUERY)
            positive = image_doc(im, content(spec.pos_len, topic), ROLE_POSITIVE, pos_key)
        elif spec.kind == "it2i":
            im_q, im_p = image(uid + "/q"), image(uid + "/p")
            images[im_q.slot_key] = im_q
            images[im_p.slot_key] = im_p
            query = image_doc(im_q, content(spec.query_len, topic), ROLE_QUERY)
            positive = image_doc(im_p, content(spec.pos_len, topic), ROLE_POSITIVE, pos_key)
        else:
            query = text_doc(content(spec.query_len, topic), ROLE_QUERY)
            positive = text_doc(content(spec.pos_len, topic), ROLE_POSITIVE, pos_key)
        negs = []
        for j in range(spec.n_neg):
            other = rng.integers(T.content_lo, T.content_hi, 8)
            negs.append(text_doc(content(spec.neg_len, other), ROLE_NEGATIVE, _key64("n", seed, uid, j)))
        for j in range(spec.n_image_neg):       # P0-b: a mined image negative is a candidate IMAGE document
            im_n = image(f"{uid}/n{j}")
            images[im_n.slot_key] = im_n
            negs.append(image_doc(im_n, content(spec.pos_len, topic), ROLE_NEGATIVE, _key64("ni", seed, uid, j)))
        rows.append(ProcessedRow(dataset_id=dataset_id, record_key=_key64("r", seed, uid), provenance=f"synthetic:{uid}",
                                 q_key=_key64("q", seed, uid), query=query, positive=positive, negatives=negs,
                                 images=images, src=(0, step, i), row_index=0))
    return rows


def _round_up(x: float, m: int) -> int:
    return max(m, int(math.ceil(x / m)) * m)


def scale_geometry(g, rows: int):
    """Same geometry id with per-host rows ``rows``: columns, documents, bins and every bucket's slots scaled by
    rows / g.rows (rounded up to multiples of n_shards)."""
    from openembed.geometry import Geometry

    f = rows / g.rows
    S = g.n_shards
    vb = tuple((p, _round_up(n * f, S)) for p, n in g.vision_buckets)
    return Geometry(geometry_id=g.geometry_id, rows=int(rows), cols=_round_up(g.cols * f, S),
                    n_bins=_round_up(g.n_bins * f, S), bin_len=g.bin_len, max_docs=_round_up(g.max_docs * f, S),
                    vision_buckets=vb, image_max_tokens=g.image_max_tokens, image_min_tokens=g.image_min_tokens,
                    n_shards=S, max_text_tokens=g.max_text_tokens).validate()
