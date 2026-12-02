"""M2 grounding builder: region annotations -> RecordV2 rows for three registry datasets.

Outputs (names follow ``configs/openembed/stage1_registry.py``)
----------------------------------------------------------
=================  ===================  ===============  =====  ==========================
output key         dataset_id           task_subtype     sig    source
=================  ===================  ===============  =====  ==========================
refexp_crop        grd/refexp_crop      refexp_crop      it>i   llava (v3/grounding_llava)
refexp_matching    grd/refexp_matching  refexp_matching  it>it  llava
oi_crop            grd/oi_crop          label_crop       it>i   nemotron (v3/grounding)
=================  ===================  ===============  =====  ==========================

* **Crop rows** (MMEB MSCOCO / RefCOCO / Visual7W-Pointing style): the query is the full
  image, bytes exactly as stored, plus the quoted expression or label (``"little girl"``,
  ``"dog"``). The target is the tight crop of that region, JPEG q95 4:2:0, unresized. The
  negatives are up to ``max_negs`` crops of other regions of the same image.
* **Matching rows** (MMEB RefCOCO-Matching style, ``it>it``): the query is the full image plus
  ``"expr1"``. The target is the SAME image bytes plus ``"expr2"``, a different expression of
  the same box. The negatives are up to ``match_max_negs`` quoted expressions of other objects
  of that image, stored as ``neg_texts``; their image is the shared image and is never
  duplicated.
* ``instruction`` is always empty: the registry supplies qry_inst / tgt_inst at train time.
  ``target_text`` is empty for crop rows.

Pipeline: index -> plan -> build -> finalize
--------------------------------------------
An image's annotations are not contiguous in the sources. LLaVA spreads one COCO/VG image's
referring expressions over several conversations, and those landed in different shards.
Verified: identical image bytes carry different expressions of the same box in
``part-h000-00000`` and ``part-h031-00001``. A per-shard pass would miss those expression
pairs and negatives and could emit the same crop twice. So:

1. **index** (parallel, ``--shard i/n`` over the inputs). Stream each input and parse every
   record into raw candidates, with no pixel decode. Writes
   ``<plan_root>/index/<input>.index.jsonl`` (one line per usable record: ordinal, image
   sha256 / size / format, raw texts and boxes) and then the ``<input>.index.json`` marker.
2. **plan** (one process). Group records by image sha256 across all inputs and merge their
   candidates. An image's canonical occurrence is its first (input, ordinal). Estimate the
   rows per output with the same decode-free selection code the build uses, and choose the
   subsample threshold (``--target-rows``, used for the ~1M-row OpenImages subset). Writes
   ``<plan_root>/plan/<input>.plan.jsonl`` per input and ``plan_meta.json`` last.
3. **build** (parallel). Stream each input up to its last planned ordinal, decode each
   planned image once, and write the rows of every output. Each image is built exactly once,
   so rows are unique across processes. Per process it writes
   ``<out_root>/<key>/<stem>-NNNNN.tfrecord``, a ``.index.jsonl`` side-car per shard (rects,
   negative rects and IoUs, source refs), ``<stem>.stats.json``, and finally
   ``<out_root>/_done/<source>-sIIIIIofNNNNN.json``. A process whose done marker exists is
   skipped, and ``--attempt k`` renames a retry's files.
4. **finalize**. Require all ``n`` done markers, then write ``<out_root>/<key>/_COMPLETE.json``
   (totals, merged stats, files with row counts) and ``manifest.txt``.

Sources (verified by reading records)
-------------------------------------
**llava** holds 69 shards written by ``stage0/v3_llava_turns.py`` from llava1.5 and
open_llavanext. There is one record per region turn, at most 2 per conversation.

* **Templates.** Only two occur:
  A. ``Please provide a short description for this region: [x1, y1, x2, y2].`` -> the
     description, which the template capitalizes and ends with a period.
  B. ``Please provide the bounding box coordinate of the region this sentence describes:
     <expression>.`` -> ``[x1, y1, x2, y2]``.
* **neg_text** holds up to 4 ``\\x1f``-joined sibling answers. Its box parts are other
  regions of the same image and are used as negative crops only.
* **Box convention.** Boxes are normalized to the image padded to a centred square of side
  ``S = max(W, H)``, so ``X = x*S - (S-W)//2`` and ``Y = y*S - (S-H)//2``.

**nemotron** holds 576 shards of OpenImages region QA; ``query_text`` and ``text`` were
truncated at 400 and 900 characters.

* **Answer format.** Every usable box is ``<ref>Label</ref>:<box>[x1, y1, x2, y2]</box>``, on
  a 0-1000 grid, x first, relative to the stored image with no padding.
* **Skipped.** Truncated tails (an unclosed ``<box>``) and box-free lines.
* **Alternative syntax.** ``(x1,y1),(x2,y2)`` is accepted and counted, but was never seen.

Selection rules
---------------
* **Regions.** Texts are normalized (``normalize_expression`` / ``normalize_label``). Boxes are
  clamped to the image and rounded like ``PIL.Image.crop``; degenerate boxes and empty or
  overlong texts are dropped. Identical (normalized text, rect) pairs of one image collapse.
* **Crop geometry.** Crop positives and negatives also need ``min(w, h) >= min_side`` (8 px:
  eval MSCOCO has 24% of positives below 32 px), ``area <= max_area_frac`` of the image, and
  ``max(w/h, h/w) <= max_aspect`` (10).
* **Label cap.** Label crops keep ``label_max_instances`` crops per (image, label), largest
  first; eval MSCOCO has exactly one per (image, label).
* **A crop negative** is another rect of the image that passes crop geometry, with
  ``IoU < neg_iou`` (0.5) and ``inter/area <= max_containment`` (0.9) on both sides. The
  positive's text must not be attached to that rect.
* **Other instances.** A negative is also dropped when it contains, or lies inside
  (> 90%), another instance carrying the positive's text. Such a crop shows, or is part of,
  another match.
* **Related labels (label crops only).** A negative is also dropped when one of its labels is
  *related* to the positive's label. Over the images where both labels occur, a box of one
  must sit inside a box of the other in at least ``related_label_min_rate`` (0.3) of them. Each
  direction is counted separately and the max is taken, smoothed with ``related_label_prior``
  (5). The plan computes this over the whole indexed corpus, and ``plan_meta.json`` records the
  pairs with their counts.
* **Why related labels matter.** For a bare category query, a crop of another man also shows
  "clothing". The rule removes such part/whole and synonym false negatives (clothing|man,
  human face|man, wheel|car, tire|wheel, girl|woman), which were ~40% of the sample's
  negatives. Mutually exclusive classes that only overlap in crowds (man|woman) stay usable.
* **A matching object** is a rect (only non-degenerate) carrying at least 2 distinct
  normalized expressions. Each expression is the query once, and its target is the next
  expression in a salted-hash cyclic order, so k expressions give k rows.
* **A matching negative** is an expression of another object passing the same IoU and
  containment rules. The expression must not be one of the positive's expressions, and must
  not also sit on any rect that is near the positive. Negatives are taken round-robin over
  objects.
* **Ordering.** Negative orders are salted blake2b over (image sha256, rects, text), so they
  do not depend on input order or sharding.
* **Row fields.** ``group_key = content_key(image bytes)``. ``provenance =
  <uri>#<ordinal>|img_sha256=<hex>``; matching rows give ``<uri_q>#<o_q>;<uri_t>#<o_t>|...``.

Examples (``PYTHONPATH=src``)::

    python3 -m openembed.builders.grounding_crops index --source llava --plan-root P --shard 0/8
    python3 -m openembed.builders.grounding_crops plan  --source llava --plan-root P
    python3 -m openembed.builders.grounding_crops build --source llava --plan-root P --out-root O \\
        --shard 0/8 --allow-non-scratch-out
    python3 -m openembed.builders.grounding_crops finalize --source llava --plan-root P --out-root O \\
        --shards 8 --allow-non-scratch-out
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import argparse
import base64
import dataclasses
import glob as _glob
import hashlib
import io
import json
import math
import multiprocessing
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Iterable, Iterator

if __package__ in (None, ""):                         # allow `python3 path/to/grounding_crops.py`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from PIL import Image  # noqa: E402

from openembed import records as R  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

B = f"{OPENEMBED_ROOT}"
SCRATCH_PREFIX = f"{B}/v2data/_scratch/"
M2_PREFIX = f"{B}/v2data/m2/"
OPENEMBED_TYPE = "retrieval"
INDEX_SCHEMA = "wemm_m2_grounding_index_v1"
PLAN_SCHEMA = "wemm_m2_grounding_plan_v1"
SUBSAMPLE_SALT = "wemm/m2/subsample/v1"
U64 = 1 << 64


@dataclass(frozen=True)
class OutputSpec:
    key: str
    dataset_id: str
    task_subtype: str
    modality_sig: str
    source: str
    kind: str                     # "crop" | "matching"


OUTPUTS = {
    "refexp_crop": OutputSpec("refexp_crop", "grd/refexp_crop", "refexp_crop", "it>i",
                              "llava", "crop"),
    "refexp_matching": OutputSpec("refexp_matching", "grd/refexp_matching", "refexp_matching",
                                  "it>it", "llava", "matching"),
    "oi_crop": OutputSpec("oi_crop", "grd/oi_crop", "label_crop", "it>i", "nemotron", "crop"),
}


@dataclass(frozen=True)
class SourceSpec:
    name: str
    input_glob: str
    kind: str                     # "refexp" | "label"
    outputs: tuple[str, ...]


SOURCES = {
    "llava": SourceSpec("llava", f"{B}/stage0/v3/grounding_llava/*.tfrecord", "refexp",
                        ("refexp_crop", "refexp_matching")),
    "nemotron": SourceSpec("nemotron", f"{B}/stage0/v3/grounding/*.tfrecord", "label",
                           ("oi_crop",)),
}


@dataclass(frozen=True)
class BuildConfig:
    min_side: int = 8                  # crops: drop min(w, h) < min_side px
    max_area_frac: float = 0.9         # crops: drop crops covering more of the image than this
    max_aspect: float = 10.0           # crops: drop max(w/h, h/w) above this
    neg_iou: float = 0.5               # negatives need IoU(neg, pos) < neg_iou
    max_containment: float = 0.9       # negatives need inter/area(neg), inter/area(pos) <= this
    max_negs: int = 3                  # crops: image negatives per row
    match_max_negs: int = 8            # matching: text negatives per row
    label_max_instances: int = 1       # label crops per (image, label); 0 = unlimited
    max_expr_chars: int = 200
    jpeg_quality: int = 95
    related_label_min_rate: float = 0.3   # label crops: see related_label_pairs (> 1 disables)
    related_label_prior: float = 5.0
    neg_order_salt: str = "wemm/m2/neg-order/v1"
    match_order_salt: str = "wemm/m2/match-order/v1"

    def __post_init__(self):
        if self.min_side < 1 or self.max_negs < 0 or self.match_max_negs < 0 \
                or self.label_max_instances < 0 or self.max_expr_chars < 1:
            raise ValueError("min_side >= 1, max_negs >= 0, match_max_negs >= 0, "
                             "label_max_instances >= 0, max_expr_chars >= 1 required")
        if not 0 < self.neg_iou <= 1 or not 0 < self.max_area_frac <= 1 \
                or not 0 < self.max_containment <= 1 or self.max_aspect < 1:
            raise ValueError("neg_iou, max_area_frac, max_containment in (0, 1] and "
                             "max_aspect >= 1 required")
        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError("jpeg_quality must be in [1, 100]")
        if self.related_label_min_rate < 0 or self.related_label_prior < 0:
            raise ValueError("related_label_min_rate and related_label_prior must be >= 0")


class ParseFailure(ValueError):
    """A source row (or part of one) that does not parse; ``reason`` is a stats key."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


class PlanError(RuntimeError):
    """Plan, index and sources disagree (changed inputs, missing records, bad markers)."""


# --------------------------------------------------------------------------- parsing: LLaVA
_NUM = r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))"
_LLAVA_BOX = r"\[\s*" + r"\s*,\s*".join([_NUM] * 4) + r"\s*\]"
LLAVA_REGION_TO_DESC = re.compile(
    r"^\s*Please provide a short description for this region:\s*" + _LLAVA_BOX + r"\s*\.?\s*$")
LLAVA_DESC_TO_BOX = re.compile(
    r"^\s*Please provide the bounding box coordinate of the region this sentence describes:"
    r"\s*(.*?)\s*$", re.S)
LLAVA_BOX_ONLY = re.compile(r"^\s*" + _LLAVA_BOX + r"\s*$")
_BOX_EPS = 1e-6


def _llava_box(groups: Iterable[str]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = (float(g) for g in groups)
    if not all(-_BOX_EPS <= v <= 1 + _BOX_EPS for v in (x1, y1, x2, y2)):
        raise ParseFailure("llava_box_out_of_range", f"{[x1, y1, x2, y2]}")
    if not (x1 < x2 and y1 < y2):
        raise ParseFailure("llava_box_degenerate", f"{[x1, y1, x2, y2]}")
    return x1, y1, x2, y2


@dataclass(frozen=True)
class LlavaTurn:
    template: str                               # "A" (region -> description) | "B" (expression -> box)
    expr_raw: str
    box: tuple[float, float, float, float]      # normalized, padded-square convention


def parse_llava_turn(query_text: str, text: str) -> LlavaTurn:
    """One grounding_llava record's (query_text, text) -> LlavaTurn, or raise ParseFailure."""
    m = LLAVA_REGION_TO_DESC.match(query_text)
    if m:
        if LLAVA_BOX_ONLY.match(text):
            raise ParseFailure("llava_answer_is_box", text[:80])
        return LlavaTurn("A", text, _llava_box(m.groups()))
    m = LLAVA_DESC_TO_BOX.match(query_text)
    if m:
        mb = LLAVA_BOX_ONLY.match(text)
        if not mb:
            raise ParseFailure("llava_answer_not_box", text[:80])
        expr = m.group(1)
        if expr.endswith("."):                  # the template always appends one period
            expr = expr[:-1]
        return LlavaTurn("B", expr, _llava_box(mb.groups()))
    raise ParseFailure("llava_unrecognized_template", query_text[:80])


def parse_llava_neg_boxes(neg_text: str) -> tuple[list[tuple[float, float, float, float]], int]:
    """Boxes among the ``\\x1f``-joined sibling answers; returns (boxes, n_invalid_boxes)."""
    boxes, bad = [], 0
    for part in neg_text.split("\x1f") if neg_text else []:
        m = LLAVA_BOX_ONLY.match(part)
        if not m:
            continue
        try:
            boxes.append(_llava_box(m.groups()))
        except ParseFailure:
            bad += 1
    return boxes, bad


def llava_box_to_pixels(box, width: int, height: int) -> tuple[float, float, float, float]:
    """Normalized box on the centred padded square -> pixel box on the stored image."""
    s = max(width, height)
    px, py = (s - width) // 2, (s - height) // 2
    x1, y1, x2, y2 = box
    return x1 * s - px, y1 * s - py, x2 * s - px, y2 * s - py


# --------------------------------------------------------------------------- parsing: Nemotron
NEMO_GRID = 1000
NEMO_REF_BOX = re.compile(
    r"<ref>\s*([^<>]*?)\s*</ref>\s*:?\s*<box>\s*(?:"
    r"\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]"                # observed form
    r"|\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*,\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)"      # (x1,y1),(x2,y2) form
    r")\s*</box>")


@dataclass(frozen=True)
class NemoRegion:
    label_raw: str
    box: tuple[int, int, int, int]              # 0..1000 grid, x first
    syntax: str                                 # "bracket" | "paren"


def parse_nemotron_text(text: str) -> tuple[list[NemoRegion], Counter]:
    """All complete ``<ref>L</ref>:<box>..</box>`` regions of an answer + parse counters.

    Truncated tails (an unclosed ``<box>``) and box-free lines are skipped, not errors."""
    c: Counter = Counter()
    out = []
    complete = 0
    for m in NEMO_REF_BOX.finditer(text):
        complete += 1
        label = " ".join(m.group(1).split())
        if m.group(2) is not None:
            vals, syntax = tuple(int(m.group(i)) for i in range(2, 6)), "bracket"
        else:
            vals, syntax = tuple(int(m.group(i)) for i in range(6, 10)), "paren"
        c[f"nemo_box_{syntax}"] += 1
        x1, y1, x2, y2 = vals
        if not label:
            c["nemo_empty_label"] += 1
            continue
        if max(vals) > NEMO_GRID:
            c["nemo_box_out_of_range"] += 1
            continue
        if not (x1 < x2 and y1 < y2):
            c["nemo_box_degenerate"] += 1
            continue
        out.append(NemoRegion(label, vals, syntax))
    c["nemo_box_incomplete"] += max(0, text.count("<box>") - complete)
    return out, c


def nemotron_box_to_pixels(box, width: int, height: int) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    return (x1 / NEMO_GRID * width, y1 / NEMO_GRID * height,
            x2 / NEMO_GRID * width, y2 / NEMO_GRID * height)


# --------------------------------------------------------------------------- text normalization
def normalize_expression(raw: str, *, template_capitalized: bool = False) -> str:
    """Referring expression as MMEB writes it: whitespace collapsed, one trailing period
    removed (an ellipsis is kept), and, for LLaVA template-A answers, the template's
    capitalization of the first word undone ("Center woman." -> "center woman"; "TV" kept)."""
    s = " ".join(raw.split())
    if s.endswith(".") and not s.endswith(".."):
        s = s[:-1].rstrip()
    if template_capitalized and s:
        first = s.split(" ", 1)[0]
        if first == "A" and len(s) > 1:
            s = "a" + s[1:]
        elif len(first) >= 2 and first[0].isupper() and first[1:].islower():
            s = s[0].lower() + s[1:]
    return s


def normalize_label(raw: str) -> str:
    """OpenImages label -> MMEB MSCOCO style (lowercase, single spaces): 'Human face' -> 'human face'."""
    return " ".join(raw.split()).lower()


def quote(expr: str) -> str:
    return f'"{expr}"'


# --------------------------------------------------------------------------- geometry
@dataclass(frozen=True, order=True)
class Rect:
    """Integer pixel rectangle, half-open: columns x1..x2-1, rows y1..y2-1."""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def w(self) -> int:
        return self.x2 - self.x1

    @property
    def h(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return max(0, self.w) * max(0, self.h)

    def as_list(self) -> list[int]:
        return [self.x1, self.y1, self.x2, self.y2]


def clamp_to_rect(box_px, width: int, height: int) -> Rect | None:
    """Clamp a float pixel box to the image, round like PIL.Image.crop; None if degenerate."""
    x1, y1, x2, y2 = (float(v) for v in box_px)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        return None
    x1, x2 = min(max(x1, 0.0), width), min(max(x2, 0.0), width)
    y1, y2 = min(max(y1, 0.0), height), min(max(y2, 0.0), height)
    r = Rect(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)))
    return r if r.w > 0 and r.h > 0 else None


def intersection(a: Rect, b: Rect) -> int:
    return max(0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(0, min(a.y2, b.y2) - max(a.y1, b.y1))


def iou(a: Rect, b: Rect) -> float:
    inter = intersection(a, b)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def geometry_reject_reason(r: Rect, width: int, height: int, cfg: BuildConfig) -> str | None:
    """Crop geometry filter: None when the rect may be a crop (positive or negative)."""
    if min(r.w, r.h) < cfg.min_side:
        return "min_side"
    if r.area > cfg.max_area_frac * width * height:
        return "max_area"
    if max(r.w / r.h, r.h / r.w) > cfg.max_aspect:
        return "aspect"
    return None


def neg_overlap_reason(pos: Rect, cand: Rect, cfg: BuildConfig) -> str | None:
    """Why ``cand`` is too close to ``pos`` to be a negative ('iou' | 'containment'), or None."""
    inter = intersection(pos, cand)
    union = pos.area + cand.area - inter
    if union > 0 and inter / union >= cfg.neg_iou:
        return "iou"
    if inter > cfg.max_containment * cand.area or inter > cfg.max_containment * pos.area:
        return "containment"
    return None


# --------------------------------------------------------------------------- hashing
def order_key(salt: str, sha: bytes, *parts) -> int:
    """Deterministic ordering key: salted content key over the image sha256 and parts."""
    enc = [p if isinstance(p, bytes) else json.dumps(p, separators=(",", ":")).encode("utf-8")
           for p in parts]
    return R.content_key(salt.encode("utf-8"), sha, *enc)


def subsample_u64(sha_hex: str, salt: str = SUBSAMPLE_SALT) -> int:
    """Unsigned 64-bit subsample coordinate of an image (a pure function of its sha256)."""
    return R.content_key(salt.encode("utf-8"), bytes.fromhex(sha_hex)) & (U64 - 1)


def frac_to_threshold(frac: float) -> int:
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"subsample fraction must be in [0, 1], got {frac}")
    return U64 if frac >= 1.0 else int(frac * U64)


def choose_threshold(images: Iterable[tuple[int, int]], target_rows: int) -> tuple[int, int, int]:
    """(u64, est_rows) per image -> (threshold, kept_rows, kept_images) for the smallest
    hash prefix (keep iff u < threshold) reaching ``target_rows``; everything if short."""
    total = kept = 0
    for u, rows in sorted(images):
        total += rows
        kept += 1
        if total >= target_rows:
            return u + 1, total, kept
    return U64, total, kept


# --------------------------------------------------------------------------- regions
@dataclass(frozen=True)
class Region:
    expr: str                                   # display form (normalized expression / label)
    norm: str                                   # R.normalize_text(expr)
    rect: Rect
    turn: str                                   # "A" | "B" | "label"
    ref: tuple[int, int]                        # (input index, record ordinal)


def resolve_regions(cands: list, kind: str, width: int, height: int, cfg: BuildConfig,
                    drops: Counter) -> tuple[list[Region], list[Rect]]:
    """Raw plan candidates -> (named regions, anonymous negative-box rects).

    Candidates are ``[turn, raw_text, b1, b2, b3, b4, input_idx, ordinal]`` with boxes in the
    source convention. Named regions are text-checked, clamped and deduplicated on
    (normalized text, rect); crop geometry is NOT applied here."""
    to_px = llava_box_to_pixels if kind == "refexp" else nemotron_box_to_pixels
    named: list[Region] = []
    anon: list[Rect] = []
    seen: set[tuple[str, Rect]] = set()
    for c in cands:
        turn, raw, box = c[0], c[1], c[2:6]
        ref = (int(c[6]), int(c[7])) if len(c) >= 8 else (0, 0)
        if turn == "neg_box":
            r = clamp_to_rect(to_px(box, width, height), width, height)
            if r is None:
                drops["negbox_degenerate_after_clamp"] += 1
            else:
                anon.append(r)
            continue
        if kind == "refexp":
            expr = normalize_expression(raw, template_capitalized=(turn == "A"))
        else:
            expr = normalize_label(raw)
        if not expr:
            drops["empty_expr"] += 1
            continue
        if len(expr) > cfg.max_expr_chars:
            drops["expr_too_long"] += 1
            continue
        r = clamp_to_rect(to_px(box, width, height), width, height)
        if r is None:
            drops["degenerate_after_clamp"] += 1
            continue
        norm = R.normalize_text(expr)
        if (norm, r) in seen:
            drops["dup_pair"] += 1
            continue
        seen.add((norm, r))
        named.append(Region(expr, norm, r, turn, ref))
    return named, anon


@dataclass
class CropRowPlan:
    pos: Region
    negs: list[Rect]                            # every eligible negative, in order


def plan_crop_rows(named: list[Region], anon: list[Rect], kind: str, width: int, height: int,
                   sha: bytes, cfg: BuildConfig, drops: Counter, neg_excluded: Counter,
                   related: frozenset | set | None = None) -> list[CropRowPlan]:
    """Crop positives and their ordered negative candidates (decode-free). ``related`` holds
    sorted (label, label) pairs whose crops tend to show each other (``related_label_pairs``):
    a negative rect carrying a label related to the positive's is excluded."""
    valid: list[Region] = []
    for reg in named:
        why = geometry_reject_reason(reg.rect, width, height, cfg)
        if why:
            drops[why] += 1
        else:
            valid.append(reg)
    anon_ok: list[Rect] = []
    for r in anon:
        why = geometry_reject_reason(r, width, height, cfg)
        if why:
            drops["negbox_" + why] += 1
        else:
            anon_ok.append(r)

    positives = valid
    if kind == "label" and cfg.label_max_instances > 0:
        by_label: dict[str, list[Region]] = {}
        for reg in valid:
            by_label.setdefault(reg.norm, []).append(reg)
        positives = []
        for regs in by_label.values():
            ranked = sorted(regs, key=lambda g: (-g.rect.area, g.rect))
            positives.extend(ranked[:cfg.label_max_instances])
            drops["label_extra_instance"] += max(0, len(regs) - cfg.label_max_instances)

    rect_texts: dict[Rect, set[str]] = {}
    for reg in valid:
        rect_texts.setdefault(reg.rect, set()).add(reg.norm)
    for r in anon_ok:
        rect_texts.setdefault(r, set())
    pool = sorted(rect_texts)
    same_text = "same_label" if kind == "label" else "same_expr"
    rects_of_text: dict[str, list[Rect]] = {}           # every instance, crop geometry or not
    for reg in named:
        rects_of_text.setdefault(reg.norm, []).append(reg.rect)

    rows = []
    for pos in sorted(positives, key=lambda g: (g.norm, g.rect)):
        elig = []
        for cand in pool:
            if cand == pos.rect:
                continue
            why = neg_overlap_reason(pos.rect, cand, cfg)
            if why:
                neg_excluded[why] += 1
                continue
            if pos.norm in rect_texts[cand]:
                neg_excluded[same_text] += 1
                continue
            if any(q != pos.rect and intersection(q, cand) > cfg.max_containment * min(q.area, cand.area)
                   for q in rects_of_text[pos.norm]):
                neg_excluded["nests_other_instance"] += 1     # shows / is part of another instance
                continue
            if related and any((min(pos.norm, t), max(pos.norm, t)) in related
                               for t in rect_texts[cand]):
                neg_excluded["related_label"] += 1
                continue
            elig.append((order_key(cfg.neg_order_salt, sha, pos.rect.as_list(), cand.as_list()),
                         cand))
        elig.sort()
        rows.append(CropRowPlan(pos, [c for _, c in elig]))
    return rows


def label_relation_counts(named: list[Region], cfg: BuildConfig) -> tuple[Counter, Counter, Counter]:
    """Per image and per sorted pair (a, b) of distinct labels present: cooc += 1; a_in_b += 1
    when some a box lies inside (inter > max_containment * area) some b box; b_in_a likewise."""
    by_label: dict[str, list[Rect]] = {}
    for reg in named:
        by_label.setdefault(reg.norm, []).append(reg.rect)
    labels = sorted(by_label)
    cooc: Counter = Counter()
    a_in_b: Counter = Counter()
    b_in_a: Counter = Counter()
    thr = cfg.max_containment
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            cooc[(a, b)] += 1
            ab = ba = False
            for ra in by_label[a]:
                for rb in by_label[b]:
                    inter = intersection(ra, rb)
                    ab = ab or inter > thr * ra.area
                    ba = ba or inter > thr * rb.area
                if ab and ba:
                    break
            a_in_b[(a, b)] += ab
            b_in_a[(a, b)] += ba
    return cooc, a_in_b, b_in_a


def related_label_rate(cooc: int, a_in_b: int, b_in_a: int, cfg: BuildConfig) -> float:
    return max(a_in_b, b_in_a) / (cooc + cfg.related_label_prior)


def related_label_pairs(cooc: Counter, a_in_b: Counter, b_in_a: Counter,
                        cfg: BuildConfig) -> set[tuple[str, str]]:
    """Label pairs where, over the images containing both, a box of one sits inside a box of the
    other in at least ``related_label_min_rate`` of them. Each direction is counted separately
    and the max is used, smoothed as max / (cooc + prior).

    For category queries these are the part/whole and synonym pairs (clothing|man, human face|man,
    tire|wheel, girl|woman, ...). A crop of ANOTHER instance of one usually shows the other, so as a
    negative it would be a false negative, and box geometry alone cannot see this. Mutually
    exclusive classes that only overlap in crowds (man|woman: ~0.15 per direction) stay unrelated."""
    if cfg.related_label_min_rate > 1:
        return set()
    return {pair for pair, n in cooc.items()
            if related_label_rate(n, a_in_b.get(pair, 0), b_in_a.get(pair, 0), cfg)
            >= cfg.related_label_min_rate}


@dataclass
class MatchRowPlan:
    rect: Rect
    query: Region
    target: Region
    negs: list[Region]                          # already truncated to match_max_negs


def plan_matching_rows(named: list[Region], sha: bytes, cfg: BuildConfig, counts: Counter,
                       neg_excluded: Counter) -> list[MatchRowPlan]:
    """RefCOCO-Matching rows for objects with >= 2 distinct expressions (decode-free)."""
    objects: dict[Rect, dict[str, Region]] = {}
    for reg in named:
        objects.setdefault(reg.rect, {}).setdefault(reg.norm, reg)
    rects_of: dict[str, list[Rect]] = {}
    for rect, exprs in objects.items():
        for norm in exprs:
            rects_of.setdefault(norm, []).append(rect)
    salt = cfg.match_order_salt
    rows: list[MatchRowPlan] = []
    for rect in sorted(objects):
        exprs = objects[rect]
        if len(exprs) < 2:
            counts["objects_single_expr"] += 1
            continue
        counts["objects_multi_expr"] += 1
        counts[f"objects_with_{min(len(exprs), 5)}{'+' if len(exprs) >= 5 else ''}_exprs"] += 1
        ordered = sorted(exprs.values(), key=lambda g: (order_key(salt, sha, "q", g.norm), g.norm))
        per_object: list[list[Region]] = []
        others = sorted((o for o in objects if o != rect),
                        key=lambda o: (order_key(salt, sha, "o", rect.as_list(), o.as_list()), o))
        for other in others:
            why = neg_overlap_reason(rect, other, cfg)
            if why:
                neg_excluded[why] += len(objects[other])
                continue
            lst = []
            for norm, g in objects[other].items():
                if norm in exprs:
                    neg_excluded["same_expr"] += 1
                    continue
                if any(r2 == rect or neg_overlap_reason(rect, r2, cfg) for r2 in rects_of[norm]):
                    neg_excluded["expr_also_near_positive"] += 1
                    continue
                lst.append(g)
            lst.sort(key=lambda g: (order_key(salt, sha, "n", rect.as_list(), g.norm), g.norm))
            if lst:
                per_object.append(lst)
        negs: list[Region] = []
        used: set[str] = set()
        for depth in range(max((len(x) for x in per_object), default=0)):
            for lst in per_object:
                if depth < len(lst) and lst[depth].norm not in used:
                    used.add(lst[depth].norm)
                    negs.append(lst[depth])
        negs = negs[:cfg.match_max_negs]
        k = len(ordered)
        for j in range(k):
            rows.append(MatchRowPlan(rect, ordered[j], ordered[(j + 1) % k], negs))
    return rows


# --------------------------------------------------------------------------- stats
class Reservoir:
    def __init__(self, cap: int = 100_000, seed: int = 0):
        self.cap, self.n, self.values = cap, 0, []
        self._rng = random.Random(seed)

    def add(self, v: float) -> None:
        self.n += 1
        if len(self.values) < self.cap:
            self.values.append(v)
        else:
            j = self._rng.randrange(self.n)
            if j < self.cap:
                self.values[j] = v

    def summary(self, qs=(0, 1, 5, 25, 50, 75, 95, 99, 100)) -> dict:
        if not self.values:
            return {"n": 0}
        v = sorted(self.values)
        pick = lambda q: v[min(len(v) - 1, int(round(q / 100 * (len(v) - 1))))]  # noqa: E731
        return {"n": self.n, **{f"p{q}": round(pick(q), 4) for q in qs},
                "mean": round(sum(v) / len(v), 4)}


IOU_BIN_EDGES = (0.1, 0.2, 0.3, 0.4, 0.5)
SIDE_BIN_EDGES = (8, 16, 32, 64, 128, 256, 512)


def iou_bin(v: float) -> str:
    """'0', '(0,0.1]', '(0.1,0.2]', ..., '(0.4,0.5]' (values >= 0.5 cannot be negatives)."""
    if v <= 0:
        return "0"
    lo = 0.0
    for hi in IOU_BIN_EDGES:
        if v <= hi:
            return f"({lo:g},{hi:g}]"
        lo = hi
    return f">{IOU_BIN_EDGES[-1]:g}"


def side_bin(v: int) -> str:
    """'<8', '8-15', '16-31', ..., '256-511', '>=512'."""
    if v < SIDE_BIN_EDGES[0]:
        return f"<{SIDE_BIN_EDGES[0]}"
    for lo, hi in zip(SIDE_BIN_EDGES, SIDE_BIN_EDGES[1:]):
        if v < hi:
            return f"{lo}-{hi - 1}"
    return f">={SIDE_BIN_EDGES[-1]}"


_COUNTER_FIELDS = ("counts", "drops", "neg_excluded", "negs_per_row", "rows_per_image",
                   "neg_iou_hist", "target_min_side_hist", "neg_min_side_hist", "turns_written")


class DatasetStats:
    """Per-output statistics; every Counter field merges exactly across processes."""

    def __init__(self, key: str):
        self.key = key
        for name in _COUNTER_FIELDS:
            setattr(self, name, Counter())
        self.res = {k: Reservoir(seed=i) for i, k in enumerate(
            ("target_min_side", "target_max_side", "target_aspect_wh", "target_area_frac",
             "neg_min_side", "record_bytes", "target_bytes", "query_bytes", "query_chars",
             "negs"))}

    def observe_written(self, rec: R.RecordV2, index: dict, framed_bytes: int) -> None:
        self.counts["rows_written"] += 1
        self.turns_written[index["turn"]] += 1
        n_neg = len(rec.neg_images) + len(rec.neg_texts)
        self.negs_per_row[n_neg] += 1
        self.res["negs"].add(n_neg)
        self.res["record_bytes"].add(framed_bytes)
        self.res["query_bytes"].add(len(rec.query_image))
        self.res["query_chars"].add(len(rec.query_text))
        x1, y1, x2, y2 = index["rect"]
        w, h = x2 - x1, y2 - y1
        width, height = index["img_wh"]
        if rec.modality_sig == "it>i":
            self.res["target_min_side"].add(min(w, h))
            self.res["target_max_side"].add(max(w, h))
            self.res["target_aspect_wh"].add(w / h)
            self.res["target_area_frac"].add(w * h / (width * height))
            self.res["target_bytes"].add(len(rec.target_image))
            self.target_min_side_hist[side_bin(min(w, h))] += 1
            for nr in index["neg_rects"]:
                m = min(nr[2] - nr[0], nr[3] - nr[1])
                self.res["neg_min_side"].add(m)
                self.neg_min_side_hist[side_bin(m)] += 1
        for v in index["neg_ious"]:
            self.neg_iou_hist[iou_bin(v)] += 1

    def to_json(self) -> dict:
        out = {name: {str(k): v for k, v in sorted(getattr(self, name).items(), key=str)}
               for name in _COUNTER_FIELDS}
        out["distributions"] = {k: r.summary() for k, r in self.res.items()}
        return out


def merge_counter_json(dst: dict, src: dict) -> dict:
    """Sum the Counter-valued fields of DatasetStats.to_json() dicts (distributions skipped)."""
    for name in _COUNTER_FIELDS:
        acc = Counter(dst.get(name, {}))
        acc.update(src.get(name, {}))
        dst[name] = {k: v for k, v in sorted(acc.items())}
    return dst


# --------------------------------------------------------------------------- IO helpers
def _is_gs(p: str) -> bool:
    return p.startswith("gs://")


def _join(root: str, *parts: str) -> str:
    return "/".join([root.rstrip("/"), *parts])


class WriteGuard:
    """gs:// writes only under the scratch prefix, or also under M2 with the explicit flag."""

    def __init__(self, allow_non_scratch_out: bool = False):
        self.allowed = (SCRATCH_PREFIX, M2_PREFIX) if allow_non_scratch_out else (SCRATCH_PREFIX,)

    def check(self, uri: str) -> None:
        if _is_gs(uri) and not any(uri.startswith(p) for p in self.allowed):
            hint = "" if M2_PREFIX in self.allowed else \
                f" (pass --allow-non-scratch-out to also allow {M2_PREFIX})"
            raise ValueError(f"refusing gs:// write outside {self.allowed}: {uri}{hint}")


def path_exists(uri: str) -> bool:
    if not _is_gs(uri):
        return os.path.exists(uri)
    res = subprocess.run(["gcloud", "storage", "ls", uri], capture_output=True, text=True)
    return res.returncode == 0 and bool(res.stdout.strip())


def read_bytes(uri: str) -> bytes:
    if not _is_gs(uri):
        with open(uri, "rb") as fh:
            return fh.read()
    res = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True)
    if res.returncode != 0:
        raise FileNotFoundError(f"{uri}: {res.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return res.stdout


def _crc32c_hasher():
    """A fast (C) streaming CRC-32C object with update()/digest(), or None."""
    try:
        import google_crc32c
        if getattr(google_crc32c, "implementation", None) == "c":
            return google_crc32c.Checksum()
    except ImportError:
        pass
    try:
        import crc32c
        return crc32c.CRC32CHash()
    except (ImportError, AttributeError):
        return None


def upload_crc_backend() -> str | None:
    h = _crc32c_hasher()
    return None if h is None else type(h).__module__.split(".")[0]


def local_crc32c_b64(path: str) -> str | None:
    """GCS-style CRC-32C (base64 of the big-endian digest) of a local file, if a C backend exists."""
    h = _crc32c_hasher()
    if h is None:
        return None
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode("ascii")


def remote_crc32c_b64(uri: str) -> str:
    res = subprocess.run(["gcloud", "storage", "objects", "describe", uri, "--format=json"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"describe {uri} failed: {res.stderr.strip()[-300:]}")
    meta = json.loads(res.stdout)
    crc = meta.get("crc32c_hash") or meta.get("crc32c")      # new / old gcloud field names
    if not crc:
        raise RuntimeError(f"{uri}: no crc32c in object metadata")
    return crc


def put_file(local: str, dest: str, guard: WriteGuard, *, move: bool = True) -> str:
    """Publish a finished local file to ``dest`` (never overwrites); returns ``dest``.

    gs:// uploads are verified end to end: the object's CRC-32C metadata must equal the local
    file's, computed with a C backend. This is what makes it safe to run gcloud with
    ``CLOUDSDK_STORAGE_CHECK_HASHES=never`` (its own hashing is pure Python on some gcloud
    versions, ~15 MB/s)."""
    guard.check(dest)
    if _is_gs(dest):
        want = local_crc32c_b64(local)
        res = subprocess.run(["gcloud", "storage", "cp", "--if-generation-match=0", local, dest],
                             capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"upload failed {local} -> {dest}: {res.stderr.strip()[-500:]}")
        if want is not None:
            got = remote_crc32c_b64(dest)
            if got != want:
                raise RuntimeError(f"upload corrupted {local} -> {dest}: crc32c {got} != local {want}")
        if move:
            os.remove(local)
    else:
        if os.path.exists(dest):
            raise FileExistsError(dest)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if move:
            shutil.move(local, dest)
        else:
            shutil.copyfile(local, dest)
    return dest


def write_bytes(dest: str, data: bytes, guard: WriteGuard, tmp_dir: str | None = None) -> str:
    fd, local = tempfile.mkstemp(prefix="grd_", dir=tmp_dir)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    try:
        return put_file(local, dest, guard)
    finally:
        if os.path.exists(local):
            os.remove(local)


def write_json(dest: str, obj, guard: WriteGuard, tmp_dir: str | None = None) -> str:
    return write_bytes(dest, (json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False)
                              + "\n").encode("utf-8"), guard, tmp_dir)


def mirror_dir(uri_dir: str, suffix: str, tmp_dir: str | None = None) -> tuple[str, bool]:
    """Local directory holding the ``*suffix`` files of ``uri_dir`` -> (dir, is_temporary)."""
    if not _is_gs(uri_dir):
        return uri_dir, False
    local = tempfile.mkdtemp(prefix="grd_mirror_", dir=tmp_dir)
    res = subprocess.run(["gcloud", "storage", "cp", f"{uri_dir.rstrip('/')}/*{suffix}", local],
                         capture_output=True, text=True)
    if res.returncode != 0 and "matched no objects" not in res.stderr:
        shutil.rmtree(local, ignore_errors=True)
        raise RuntimeError(f"mirror {uri_dir}/*{suffix} failed: {res.stderr.strip()[-500:]}")
    return local, True


def list_inputs(pattern: str) -> list[str]:
    if not _is_gs(pattern):
        return sorted(_glob.glob(pattern)) if any(ch in pattern for ch in "*?[") else [pattern]
    res = subprocess.run(["gcloud", "storage", "ls", pattern], capture_output=True, text=True)
    if res.returncode != 0:
        raise FileNotFoundError(f"{pattern}: {res.stderr.strip()[-300:]}")
    return sorted(ln.strip() for ln in res.stdout.splitlines() if ln.strip().endswith(".tfrecord"))


def check_unique_basenames(inputs: list[str]) -> None:
    names = Counter(os.path.basename(u) for u in inputs)
    dup = [n for n, c in names.items() if c > 1]
    if dup:
        raise ValueError(f"input basenames must be unique (index/plan files are named by them): {dup[:5]}")


def parse_shard(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)/(\d+)", s)
    if not m or int(m.group(2)) < 1 or not 0 <= int(m.group(1)) < int(m.group(2)):
        raise argparse.ArgumentTypeError(f"--shard must be i/n with 0 <= i < n, got {s!r}")
    return int(m.group(1)), int(m.group(2))


def iter_source(uri: str, *, verify: str = "length", limit: int | None = None,
                counts: Counter | None = None) -> Iterator[bytes]:
    """TFRecord payloads of a local or gs:// shard. A read that ends before ``limit`` must be
    the complete object: the gcloud child must exit 0 and the bytes consumed must equal the
    object size, so a failed transfer never passes for a short shard."""
    src = tp.RecordSource(uri)
    stream = src.__enter__()
    consumed = n = 0
    finished = False
    try:
        for payload in tp.iter_tfrecord(stream, verify=verify, limit=limit):
            consumed += 16 + len(payload)
            n += 1
            if counts is not None:
                counts["source_records_read"] += 1
                counts["source_bytes_read"] += len(payload)
            yield payload
        finished = limit is None or n < limit
        if finished and src.proc is not None:
            try:
                rc = src.proc.wait(timeout=300)
            except subprocess.TimeoutExpired:
                rc = None
            if rc != 0:
                err = src.close()
                raise tp.TFRecordError(f"{uri}: gcloud storage cat exited {rc}: {err.strip()[-300:]}")
    finally:
        src.close()
    if finished:
        size = tp.object_size(uri)
        if size != consumed:
            raise tp.TFRecordError(f"{uri}: consumed {consumed} bytes of {size} (short read)")


def _str_feature(ex: dict, key: str) -> str:
    _, vals = ex.get(key, (None, []))
    return bytes(vals[0]).decode("utf-8", "replace") if vals else ""


def _bytes_feature(ex: dict, key: str) -> bytes:
    _, vals = ex.get(key, (None, []))
    return bytes(vals[0]) if vals else b""


# --------------------------------------------------------------------------- index
def record_candidates(ex: dict, kind: str, parse: Counter) -> list[list]:
    """``[turn, raw_text, b1, b2, b3, b4]`` per parsed region (source box convention)."""
    out: list[list] = []
    if kind == "refexp":
        try:
            turn = parse_llava_turn(_str_feature(ex, "query_text"), _str_feature(ex, "text"))
        except ParseFailure as e:
            parse[e.reason] += 1
        else:
            parse[f"llava_{turn.template}"] += 1
            out.append([turn.template, turn.expr_raw, *turn.box])
        boxes, bad = parse_llava_neg_boxes(_str_feature(ex, "neg_text"))
        parse["llava_neg_box_invalid"] += bad
        parse["llava_neg_boxes"] += len(boxes)
        out.extend(["neg_box", "", *b] for b in boxes)
    else:
        regions, c = parse_nemotron_text(_str_feature(ex, "text"))
        parse.update(c)
        if not regions:
            parse["nemo_row_without_regions"] += 1
        out.extend(["label", r.label_raw, *r.box] for r in regions)
    return out


def index_entry(ordinal: int, ex: dict, kind: str, parse: Counter) -> dict | None:
    img = _bytes_feature(ex, "jpg")
    if not img:
        parse["missing_image"] += 1
        return None
    cands = record_candidates(ex, kind, parse)
    if not cands:
        parse["record_without_candidates"] += 1
        return None
    try:
        with Image.open(io.BytesIO(img)) as im:
            (width, height), fmt = im.size, f"{im.format}/{im.mode}"
    except Exception:                             # noqa: BLE001 - any header failure drops the record
        parse["image_header_error"] += 1
        return None
    return {"o": ordinal, "sha": hashlib.sha256(img).hexdigest(), "n": len(img),
            "wh": [width, height], "fmt": fmt, "src": _str_feature(ex, "src"),
            "lic": _str_feature(ex, "license"), "c": cands}


def run_index(source: str, inputs: list[str], plan_root: str, *,
              max_records_per_input: int | None = None, verify: str = "length",
              guard: WriteGuard, tmp_dir: str | None = None,
              log: Callable[[str], None] = print) -> dict:
    """Index every input (skipping inputs whose marker exists); returns summed counters."""
    spec = SOURCES[source]
    check_unique_basenames(inputs)
    totals: Counter = Counter()
    for uri in inputs:
        base = os.path.basename(uri)
        marker = _join(plan_root, "index", f"{base}.index.json")
        guard.check(marker)
        if path_exists(marker):
            log(f"[grd-index] skip {base}: marker exists")
            totals["inputs_skipped_existing"] += 1
            continue
        t0 = time.time()
        parse: Counter = Counter()
        counts: Counter = Counter()
        fd, local = tempfile.mkstemp(prefix="grd_index_", suffix=".jsonl", dir=tmp_dir)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for ordinal, payload in enumerate(iter_source(uri, verify=verify,
                                                              limit=max_records_per_input,
                                                              counts=counts)):
                    try:
                        ex = tp.parse_example(payload)
                    except tp.ProtoError:
                        parse["proto_error"] += 1
                        continue
                    entry = index_entry(ordinal, ex, spec.kind, parse)
                    if entry is not None:
                        fh.write(json.dumps(entry, ensure_ascii=False, separators=(",", ":")) + "\n")
                        counts["index_entries"] += 1
            put_file(local, _join(plan_root, "index", f"{base}.index.jsonl"), guard)
        finally:
            if os.path.exists(local):
                os.remove(local)
        info = {"schema": INDEX_SCHEMA, "source": source, "input": uri,
                "records": counts["source_records_read"], "bytes": counts["source_bytes_read"],
                "entries": counts["index_entries"], "parse": dict(sorted(parse.items())),
                "max_records_per_input": max_records_per_input, "verify": verify,
                "wall_s": round(time.time() - t0, 2), "host": socket.gethostname()}
        write_json(marker, info, guard, tmp_dir)
        totals.update(counts)
        totals.update({f"parse:{k}": v for k, v in parse.items()})
        totals["inputs_indexed"] += 1
        log(f"[grd-index] {base}: {info['records']} records -> {info['entries']} entries "
            f"in {info['wall_s']}s ({info['bytes'] / 1e6 / max(info['wall_s'], 1e-9):.0f} MB/s)")
    return dict(totals)


# --------------------------------------------------------------------------- plan
@dataclass
class PlanImage:
    sha: str
    nbytes: int
    wh: tuple[int, int]
    fmt: str
    src: str
    lic: str
    canon: tuple[int, int]                      # (input index, ordinal) of the bytes to read
    occ: list[tuple[int, int]] = field(default_factory=list)
    cands: list[list] = field(default_factory=list)

    def to_json(self) -> dict:
        return {"o": self.canon[1], "sha": self.sha, "n": self.nbytes, "wh": list(self.wh),
                "fmt": self.fmt, "src": self.src, "lic": self.lic,
                "occ": [list(x) for x in self.occ], "c": self.cands}

    @classmethod
    def from_json(cls, d: dict, input_idx: int) -> "PlanImage":
        return cls(d["sha"], d["n"], tuple(d["wh"]), d.get("fmt", ""), d.get("src", ""),
                   d.get("lic", ""), (input_idx, d["o"]), [tuple(x) for x in d["occ"]], d["c"])


def estimate_image(pi: PlanImage, spec: SourceSpec, cfg: BuildConfig,
                   est: dict[str, Counter], related: set | None = None) -> dict[str, int]:
    """Decode-free row counts per output for one image; accumulates drops into ``est``."""
    width, height = pi.wh
    sha = bytes.fromhex(pi.sha)
    named, anon = resolve_regions(pi.cands, spec.kind, width, height, cfg, est["_source"])
    rows = {}
    for key in spec.outputs:
        c = est[key]
        if OUTPUTS[key].kind == "crop":
            excl = Counter()
            plans = plan_crop_rows(named, anon, spec.kind, width, height, sha, cfg, c, excl, related)
            c.update({f"neg_excluded:{k}": v for k, v in excl.items()})
            rows[key] = len(plans)
            c["negs"] += sum(min(cfg.max_negs, len(p.negs)) for p in plans)
        else:
            plans = plan_matching_rows(named, sha, cfg, c, Counter())
            rows[key] = len(plans)
            c["negs"] += sum(len(p.negs) for p in plans)
        c["rows"] += rows[key]
        c["images_with_rows"] += 1 if rows[key] else 0
    return rows


_POOL_STATE: dict = {}          # set before forking; workers read the images from here


def _relation_chunk(bounds: tuple[int, int]) -> tuple[Counter, Counter, Counter]:
    images, spec, cfg = _POOL_STATE["images"], _POOL_STATE["spec"], _POOL_STATE["cfg"]
    tot = (Counter(), Counter(), Counter())
    for pi in images[bounds[0]:bounds[1]]:
        named, _ = resolve_regions(pi.cands, spec.kind, pi.wh[0], pi.wh[1], cfg, Counter())
        for acc, part in zip(tot, label_relation_counts(named, cfg)):
            acc.update(part)
    return tot


def _estimate_chunk(bounds: tuple[int, int]) -> tuple[list[tuple[int, dict]], dict]:
    images, spec, cfg = _POOL_STATE["images"], _POOL_STATE["spec"], _POOL_STATE["cfg"]
    related = _POOL_STATE["related"]
    est = {k: Counter() for k in (*spec.outputs, "_source")}
    out = [(subsample_u64(pi.sha), estimate_image(pi, spec, cfg, est, related))
           for pi in images[bounds[0]:bounds[1]]]
    return out, est


PLAN_CHUNK = 2000                # images per estimate task


def _map_chunks(fn, n: int, workers: int) -> list:
    chunk = PLAN_CHUNK
    bounds = [(i, min(n, i + chunk)) for i in range(0, n, chunk)]
    if workers <= 1 or len(bounds) <= 1:
        return [fn(b) for b in bounds]
    with multiprocessing.get_context("fork").Pool(min(workers, len(bounds))) as pool:
        return pool.map(fn, bounds, chunksize=1)


def make_plan(source: str, inputs: list[str], plan_root: str, cfg: BuildConfig, *,
              target_rows: int | None = None, subsample_frac: float | None = None,
              workers: int = 1, guard: WriteGuard, tmp_dir: str | None = None,
              log: Callable[[str], None] = print) -> dict:
    """Merge the index of ``inputs`` into per-input plan files and ``plan_meta.json``."""
    spec = SOURCES[source]
    check_unique_basenames(inputs)
    meta_uri = _join(plan_root, "plan_meta.json")
    guard.check(meta_uri)
    if path_exists(meta_uri):
        raise PlanError(f"{meta_uri} exists; plans are immutable (use a new --plan-root)")
    if target_rows is not None and subsample_frac is not None:
        raise ValueError("pass at most one of target_rows / subsample_frac")
    t0 = time.time()
    index_dir, tmp_index = mirror_dir(_join(plan_root, "index"), ".index.json*", tmp_dir)
    try:
        images: dict[str, PlanImage] = {}
        index_totals: Counter = Counter()
        conflicts = 0
        max_rpi = set()
        for input_idx, uri in enumerate(inputs):
            base = os.path.basename(uri)
            mpath = os.path.join(index_dir, f"{base}.index.json")
            if not os.path.exists(mpath):
                raise PlanError(f"no index marker for input {uri}")
            with open(mpath, encoding="utf-8") as fh:
                marker = json.load(fh)
            if marker.get("input") != uri or marker.get("source") != source:
                raise PlanError(f"index marker {mpath} is for {marker.get('input')} ({marker.get('source')})")
            max_rpi.add(marker.get("max_records_per_input"))
            index_totals["records"] += marker["records"]
            index_totals["bytes"] += marker["bytes"]
            index_totals["entries"] += marker["entries"]
            index_totals.update({f"parse:{k}": v for k, v in marker["parse"].items()})
            with open(os.path.join(index_dir, f"{base}.index.jsonl"), encoding="utf-8") as fh:
                for line in fh:
                    e = json.loads(line)
                    pi = images.get(e["sha"])
                    if pi is None:
                        pi = images[e["sha"]] = PlanImage(e["sha"], e["n"], tuple(e["wh"]), e["fmt"],
                                                          e["src"], e["lic"], (input_idx, e["o"]))
                    elif (pi.nbytes, pi.wh) != (e["n"], tuple(e["wh"])):
                        conflicts += 1           # same sha256, different size: impossible unless corrupt
                        continue
                    pi.occ.append((input_idx, e["o"]))
                    pi.cands.extend([*c, input_idx, e["o"]] for c in e["c"])
        if len(max_rpi) > 1:
            raise PlanError(f"inputs were indexed with different max_records_per_input: {max_rpi}")
    finally:
        if tmp_index:
            shutil.rmtree(index_dir, ignore_errors=True)
    t_load = time.time() - t0
    log(f"[grd-plan] {source}: {len(images)} images from {index_totals['entries']} entries "
        f"of {len(inputs)} inputs in {t_load:.1f}s")

    image_list = list(images.values())
    _POOL_STATE.update(images=image_list, spec=spec, cfg=cfg, related=None)
    try:
        related: set[tuple[str, str]] = set()
        relation_meta = None
        if spec.kind == "label":
            t1 = time.time()
            cooc, a_in_b, b_in_a = Counter(), Counter(), Counter()
            for c, ab, ba in _map_chunks(_relation_chunk, len(image_list), workers):
                cooc.update(c)
                a_in_b.update(ab)
                b_in_a.update(ba)
            related = related_label_pairs(cooc, a_in_b, b_in_a, cfg)
            top = sorted(cooc.items(), key=lambda kv: (-kv[1], kv[0]))[:500]
            relation_meta = {
                "min_rate": cfg.related_label_min_rate, "prior": cfg.related_label_prior,
                "pairs": sorted([a, b] for a, b in related), "n_pairs": len(related),
                "label_pairs_seen": len(cooc),
                "top_cooccurring_columns": ["a", "b", "cooc", "a_in_b", "b_in_a", "rate", "related"],
                "top_cooccurring": [[a, b, n, a_in_b[(a, b)], b_in_a[(a, b)],
                                     round(related_label_rate(n, a_in_b[(a, b)], b_in_a[(a, b)], cfg), 3),
                                     (a, b) in related] for (a, b), n in top]}
            log(f"[grd-plan] related label pairs: {len(related)} of {len(cooc)} co-occurring "
                f"({time.time() - t1:.1f}s)")
        _POOL_STATE["related"] = related
        t1 = time.time()
        est: dict[str, Counter] = {k: Counter() for k in (*spec.outputs, "_source")}
        per_image: list[tuple[PlanImage, int, dict[str, int]]] = []
        pos = 0
        for out, chunk_est in _map_chunks(_estimate_chunk, len(image_list), workers):
            for k, v in chunk_est.items():
                est[k].update(v)
            for u, rows in out:
                per_image.append((image_list[pos], u, rows))
                pos += 1
        log(f"[grd-plan] estimated {len(per_image)} images in {time.time() - t1:.1f}s "
            f"({workers} worker(s))")
    finally:
        _POOL_STATE.clear()

    primary = spec.outputs[0]
    if target_rows is not None:
        threshold, kept_rows, kept_images = choose_threshold(
            ((u, rows[primary]) for _, u, rows in per_image), target_rows)
    else:
        threshold = frac_to_threshold(1.0 if subsample_frac is None else subsample_frac)
    kept = [(pi, rows) for pi, u, rows in per_image if u < threshold]

    rec_hist = Counter(min(len(pi.occ), 10) for pi in images.values())
    inp_hist = Counter(min(len({i for i, _ in pi.occ}), 10) for pi in images.values())
    kept_est = {k: {"rows": sum(r[k] for _, r in kept),
                    "images_with_rows": sum(1 for _, r in kept if r[k])} for k in spec.outputs}
    by_input: dict[int, list[PlanImage]] = {}
    for pi, rows in kept:
        by_input.setdefault(pi.canon[0], []).append(pi)

    plan_dir_local = tempfile.mkdtemp(prefix="grd_plan_", dir=tmp_dir)
    try:
        for input_idx, uri in enumerate(inputs):
            lst = sorted(by_input.get(input_idx, []), key=lambda p: p.canon[1])
            with open(os.path.join(plan_dir_local, f"{os.path.basename(uri)}.plan.jsonl"), "w",
                      encoding="utf-8") as fh:
                for pi in lst:
                    fh.write(json.dumps(pi.to_json(), ensure_ascii=False, separators=(",", ":")) + "\n")
        _publish_dir(plan_dir_local, _join(plan_root, "plan"), guard)
    finally:
        shutil.rmtree(plan_dir_local, ignore_errors=True)

    meta = {
        "schema": PLAN_SCHEMA, "source": source, "inputs": inputs, "config": dataclasses.asdict(cfg),
        "max_records_per_input": next(iter(max_rpi)) if max_rpi else None,
        "subsample": {"salt": SUBSAMPLE_SALT, "threshold_u64": threshold,
                      "frac": threshold / U64, "target_rows": target_rows,
                      "requested_frac": subsample_frac, "keyed_on": primary},
        "images": {"total": len(images), "kept": len(kept), "sha_size_conflicts": conflicts,
                   "records_per_image_hist": {str(k) if k < 10 else "10+": v
                                              for k, v in sorted(rec_hist.items())},
                   "inputs_per_image_hist": {str(k) if k < 10 else "10+": v
                                             for k, v in sorted(inp_hist.items())},
                   "images_in_several_inputs": sum(v for k, v in inp_hist.items() if k > 1)},
        "related_labels": relation_meta,
        "estimates_all_images": {k: dict(sorted(v.items())) for k, v in est.items()},
        "estimates_kept": kept_est,
        "index_totals": dict(sorted(index_totals.items())),
        "pillow": Image.__version__, "created_unix": int(time.time()),
        "wall_s": round(time.time() - t0, 2), "host": socket.gethostname(),
    }
    write_json(meta_uri, meta, guard, tmp_dir)
    log(f"[grd-plan] kept {len(kept)}/{len(images)} images, est rows "
        f"{ {k: v['rows'] for k, v in kept_est.items()} }, threshold frac {threshold / U64:.6f}")
    return meta


def _publish_dir(local_dir: str, dest_dir: str, guard: WriteGuard) -> None:
    guard.check(_join(dest_dir, "x"))
    if not _is_gs(dest_dir):
        for name in sorted(os.listdir(local_dir)):
            put_file(os.path.join(local_dir, name), _join(dest_dir, name), guard, move=False)
        return
    listing = subprocess.run(["gcloud", "storage", "ls", _join(dest_dir, "*")],
                             capture_output=True, text=True)
    if listing.returncode == 0 and listing.stdout.strip():
        raise PlanError(f"{dest_dir} already has files; plans are immutable")
    res = subprocess.run(["gcloud", "storage", "cp", "-n", os.path.join(local_dir, "*"), dest_dir + "/"],
                         capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"upload of {local_dir} -> {dest_dir} failed: {res.stderr.strip()[-500:]}")


def load_plan_meta(plan_root: str) -> dict:
    meta = json.loads(read_bytes(_join(plan_root, "plan_meta.json")))
    if meta.get("schema") != PLAN_SCHEMA:
        raise PlanError(f"unexpected plan schema {meta.get('schema')!r}")
    return meta


def read_plan_input(plan_root: str, uri: str, input_idx: int) -> dict[int, PlanImage]:
    data = read_bytes(_join(plan_root, "plan", f"{os.path.basename(uri)}.plan.jsonl"))
    out: dict[int, PlanImage] = {}
    for line in data.decode("utf-8").splitlines():
        if line.strip():
            pi = PlanImage.from_json(json.loads(line), input_idx)
            out[pi.canon[1]] = pi
    return out


# --------------------------------------------------------------------------- build
def _crop_jpeg(im_rgb: Image.Image, r: Rect, quality: int) -> bytes:
    buf = io.BytesIO()
    im_rgb.crop((r.x1, r.y1, r.x2, r.y2)).save(buf, format="JPEG", quality=quality, subsampling=2)
    return buf.getvalue()


def build_image_rows(pi: PlanImage, img: bytes, spec: SourceSpec, outputs: tuple[str, ...],
                     inputs: list[str], cfg: BuildConfig, stats: dict[str, DatasetStats],
                     source_counts: Counter, timing: Counter, errors: list[str] | None = None,
                     related: set | None = None) -> dict[str, list[tuple[R.RecordV2, dict]]]:
    """Rows of every requested output for one planned image (``img`` = its bytes).
    An image that fails to decode (or whose size differs from the index) yields no rows."""
    t0 = time.perf_counter()
    try:
        im = Image.open(io.BytesIO(img))
        im.load()
        if tuple(im.size) != tuple(pi.wh):
            raise ValueError(f"decoded size {im.size} != indexed {tuple(pi.wh)}")
        im_rgb = im if im.mode == "RGB" else im.convert("RGB")
    except Exception as e:                        # noqa: BLE001 - any decoder failure drops the image
        source_counts["images_decode_error"] += 1
        if errors is not None and len(errors) < 5:
            errors.append(f"{pi.sha[:16]}: {e!r}"[:300])
        return {}
    timing["decode"] += time.perf_counter() - t0
    width, height = im.size
    sha_hex = pi.sha
    sha = bytes.fromhex(sha_hex)
    group_key = R.group_key_for(img)
    named, anon = resolve_regions(pi.cands, spec.kind, width, height, cfg, source_counts)
    crop_cache: dict[Rect, bytes] = {}

    def crop(r: Rect) -> bytes:
        if r not in crop_cache:
            t = time.perf_counter()
            crop_cache[r] = _crop_jpeg(im_rgb, r, cfg.jpeg_quality)
            timing["crop_encode"] += time.perf_counter() - t
        return crop_cache[r]

    def ref_uri(ref) -> str:
        return f"{inputs[ref[0]]}#{ref[1]}"

    out: dict[str, list[tuple[R.RecordV2, dict]]] = {}
    for key in outputs:
        ospec, st = OUTPUTS[key], stats[key]
        rows: list[tuple[R.RecordV2, dict]] = []
        if ospec.kind == "crop":
            for plan in plan_crop_rows(named, anon, spec.kind, width, height, sha, cfg,
                                       st.drops, st.neg_excluded, related):
                target = crop(plan.pos.rect)
                negs, neg_rects, neg_ious, neg_bytes = [], [], [], {target}
                for cand in plan.negs:
                    if len(negs) >= cfg.max_negs:
                        break
                    nb = crop(cand)
                    if nb in neg_bytes:
                        st.neg_excluded["identical_bytes"] += 1
                        continue
                    neg_bytes.add(nb)
                    negs.append(nb)
                    neg_rects.append(cand.as_list())
                    neg_ious.append(round(iou(plan.pos.rect, cand), 4))
                rec = R.RecordV2(
                    dataset_id=ospec.dataset_id, wemm_type=OPENEMBED_TYPE, task_subtype=ospec.task_subtype,
                    modality_sig=ospec.modality_sig, query_image=img, query_text=quote(plan.pos.expr),
                    instruction="", target_image=target, target_text="", neg_images=negs,
                    license=pi.lic, provenance=f"{ref_uri(plan.pos.ref)}|img_sha256={sha_hex}")
                R.assign_keys(rec, source_image=img)
                rows.append((rec, {
                    "record_key": rec.record_key, "group_key": group_key, "target_key": rec.target_key,
                    "ref": ref_uri(plan.pos.ref), "turn": plan.pos.turn, "expr": plan.pos.expr,
                    "img_wh": [width, height], "rect": plan.pos.rect.as_list(),
                    "neg_rects": neg_rects, "neg_ious": neg_ious}))
        else:
            for plan in plan_matching_rows(named, sha, cfg, st.counts, st.neg_excluded):
                rec = R.RecordV2(
                    dataset_id=ospec.dataset_id, wemm_type=OPENEMBED_TYPE, task_subtype=ospec.task_subtype,
                    modality_sig=ospec.modality_sig, query_image=img, query_text=quote(plan.query.expr),
                    instruction="", target_image=img, target_text=quote(plan.target.expr),
                    neg_texts=[quote(g.expr) for g in plan.negs], license=pi.lic,
                    provenance=f"{ref_uri(plan.query.ref)};{ref_uri(plan.target.ref)}|img_sha256={sha_hex}")
                R.assign_keys(rec, source_image=img)
                rows.append((rec, {
                    "record_key": rec.record_key, "group_key": group_key, "target_key": rec.target_key,
                    "ref": ref_uri(plan.query.ref), "target_ref": ref_uri(plan.target.ref),
                    "turn": f"{plan.query.turn}>{plan.target.turn}", "expr": plan.query.expr,
                    "target_expr": plan.target.expr, "img_wh": [width, height],
                    "rect": plan.rect.as_list(), "neg_exprs": [g.expr for g in plan.negs],
                    "neg_rects": [g.rect.as_list() for g in plan.negs],
                    "neg_ious": [round(iou(plan.rect, g.rect), 4) for g in plan.negs]}))
        out[key] = rows
    return out


class ShardSink:
    """Rolling RecordV2 shards (+ index JSONL side-cars) for one output, local dir or gs://."""

    def __init__(self, out_dir: str, stem: str, records_per_shard: int, guard: WriteGuard,
                 tmp_dir: str | None, timing: Counter, log: Callable[[str], None]):
        self.out_dir, self.stem, self.rps = out_dir.rstrip("/"), stem, records_per_shard
        self.guard, self.timing, self.log = guard, timing, log
        guard.check(_join(self.out_dir, f"{stem}-00000.tfrecord"))
        self.local_dir = tempfile.mkdtemp(prefix="grd_sink_", dir=tmp_dir)
        self.part = 0
        self.writer: R.TFRecordShardWriter | None = None
        self.index_fh = None
        self.files: list[dict] = []
        self.rows = self.bytes = 0

    def _open(self) -> None:
        name = f"{self.stem}-{self.part:05d}"
        self.writer = R.TFRecordShardWriter(os.path.join(self.local_dir, f"{name}.tfrecord")).__enter__()
        self.index_fh = open(os.path.join(self.local_dir, f"{name}.index.jsonl"), "w", encoding="utf-8")

    def add(self, rec: R.RecordV2, index: dict) -> int:
        """Write one row (validated by the writer); returns its framed size in bytes."""
        if self.writer is None:
            self._open()
        t = time.perf_counter()
        nbytes = self.writer.write(rec)
        self.index_fh.write(json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n")
        self.timing["write"] += time.perf_counter() - t
        if self.writer.records >= self.rps:
            self._close_part()
        return nbytes

    def _close_part(self) -> None:
        if self.writer is None:
            return
        w, self.writer = self.writer, None
        w.__exit__(None, None, None)
        self.index_fh.close()
        t = time.perf_counter()
        dest = put_file(w.path, _join(self.out_dir, os.path.basename(w.path)), self.guard)
        put_file(self.index_fh.name, _join(self.out_dir, os.path.basename(self.index_fh.name)), self.guard)
        self.timing["upload"] += time.perf_counter() - t
        self.files.append({"uri": dest, "rows": w.records, "bytes": w.bytes_written})
        self.rows += w.records
        self.bytes += w.bytes_written
        self.log(f"[grd-build] wrote {dest} ({w.records} rows, {w.bytes_written / 1e6:.1f} MB)")
        self.part += 1

    def abort(self) -> None:
        if self.writer is not None:
            self.writer.__exit__(RuntimeError, RuntimeError("aborted"), None)
            self.writer = None
            self.index_fh.close()
        shutil.rmtree(self.local_dir, ignore_errors=True)

    def finish(self, stats_json: dict) -> str:
        self._close_part()
        dest = write_json(_join(self.out_dir, f"{self.stem}.stats.json"), stats_json, self.guard,
                          self.local_dir)
        shutil.rmtree(self.local_dir, ignore_errors=True)
        return dest


def done_marker_uri(out_root: str, source: str, shard: tuple[int, int]) -> str:
    return _join(out_root, "_done", f"{source}-s{shard[0]:05d}of{shard[1]:05d}.json")


def build(source: str, plan_root: str, out_root: str, *, shard: tuple[int, int] = (0, 1),
          outputs: Iterable[str] | None = None, max_rows: int | None = None,
          records_per_shard: int = 2000, verify: str = "length", attempt: int = 0,
          guard: WriteGuard, tmp_dir: str | None = None,
          log: Callable[[str], None] = print) -> dict:
    """Build rows for inputs[i::n] of the plan. Returns the done-marker dict."""
    spec = SOURCES[source]
    outputs = tuple(outputs) if outputs else spec.outputs
    unknown = [k for k in outputs if k not in spec.outputs]
    if unknown:
        raise ValueError(f"source {source} does not produce {unknown} (it produces {spec.outputs})")
    marker = done_marker_uri(out_root, source, shard)
    guard.check(marker)
    if path_exists(marker):
        log(f"[grd-build] skip: {marker} exists")
        return json.loads(read_bytes(marker))
    meta_bytes = read_bytes(_join(plan_root, "plan_meta.json"))
    meta = json.loads(meta_bytes)
    if meta.get("schema") != PLAN_SCHEMA or meta.get("source") != source:
        raise PlanError(f"plan at {plan_root} is {meta.get('schema')} for {meta.get('source')}")
    cfg = BuildConfig(**meta["config"])
    related = {tuple(p) for p in (meta.get("related_labels") or {}).get("pairs", [])}
    inputs = meta["inputs"]
    i, n = shard
    selected = list(enumerate(inputs))[i::n]
    stem = f"{source}-s{i:05d}of{n:05d}" + (f"-a{attempt}" if attempt else "")
    t_start = time.time()
    timing: Counter = Counter()
    src_counts: Counter = Counter({k: 0 for k in ("inputs", "images_planned", "images_built",
                                                  "images_decode_error", "source_records_read",
                                                  "source_bytes_read")})
    stats = {k: DatasetStats(k) for k in outputs}
    sinks = {k: ShardSink(_join(out_root, k), stem, records_per_shard, guard, tmp_dir, timing, log)
             for k in outputs}
    seen = {k: set() for k in outputs}
    errors: list[str] = []
    log(f"[grd-build] {source} shard {i}/{n}: {len(selected)} input(s) -> {out_root} {outputs}")
    try:
        for input_idx, uri in selected:
            t = time.perf_counter()
            plan = read_plan_input(plan_root, uri, input_idx)
            timing["plan_read"] += time.perf_counter() - t
            src_counts["inputs"] += 1
            src_counts["images_planned"] += len(plan)
            if not plan:
                continue
            if max_rows is not None and all(stats[k].counts["rows_written"] >= max_rows for k in outputs):
                src_counts["inputs_skipped_max_rows"] += 1
                continue
            last = max(plan)
            done_ordinals = 0
            t = time.perf_counter()
            for ordinal, payload in enumerate(iter_source(uri, verify=verify, limit=last + 1,
                                                          counts=src_counts)):
                pi = plan.get(ordinal)
                if pi is None:
                    continue
                ex = tp.parse_example(payload)
                img = _bytes_feature(ex, "jpg")
                timing["read_parse"] += time.perf_counter() - t
                if hashlib.sha256(img).hexdigest() != pi.sha:
                    raise PlanError(f"{uri}#{ordinal}: image sha256 differs from the plan")
                done_ordinals += 1
                if max_rows is not None and all(stats[k].counts["rows_written"] >= max_rows
                                                for k in outputs):
                    src_counts["images_skipped_max_rows"] += 1
                    t = time.perf_counter()
                    continue
                t2 = time.perf_counter()
                built = build_image_rows(pi, img, spec, outputs, inputs, cfg, stats, src_counts,
                                         timing, errors, related)
                timing["rows"] += time.perf_counter() - t2
                src_counts["images_built"] += 1 if built else 0
                for key, rows in built.items():
                    st, sink, written = stats[key], sinks[key], 0
                    st.counts["images_seen"] += 1
                    for rec, index in rows:
                        if max_rows is not None and st.counts["rows_written"] >= max_rows:
                            st.counts["rows_cut_by_max_rows"] += 1
                            continue
                        if rec.record_key in seen[key]:
                            st.counts["dup_record_key"] += 1
                            continue
                        seen[key].add(rec.record_key)
                        st.observe_written(rec, index, sink.add(rec, index))
                        written += 1
                    st.rows_per_image[written] += 1
                    st.counts["images_with_rows"] += 1 if written else 0
                t = time.perf_counter()
            if done_ordinals != len(plan):
                raise PlanError(f"{uri}: saw {done_ordinals} of {len(plan)} planned records")
    except BaseException:
        for sink in sinks.values():
            sink.abort()
        raise
    wall = time.time() - t_start
    result = {"schema": PLAN_SCHEMA, "source": source, "shard": f"{i}/{n}", "attempt": attempt,
              "stem": stem, "plan_root": plan_root,
              "plan_meta_sha256": hashlib.sha256(meta_bytes).hexdigest(),
              "inputs": [u for _, u in selected], "max_rows": max_rows,
              "records_per_shard": records_per_shard, "verify": verify,
              "fast_crc32c": R.fast_crc32c_backend(), "upload_crc_check": upload_crc_backend(),
              "gcloud_check_hashes": os.environ.get("CLOUDSDK_STORAGE_CHECK_HASHES", "default"),
              "pillow": Image.__version__,
              "host": socket.gethostname(), "pid": os.getpid(), "wall_s": round(wall, 2),
              "source_counts": dict(sorted(src_counts.items())), "decode_errors": errors,
              "timing_s": {k: round(v, 3) for k, v in sorted(timing.items())}, "outputs": {}}
    for key in outputs:
        st = stats[key]
        sjson = {**{k: result[k] for k in ("schema", "source", "shard", "attempt", "stem",
                                           "plan_meta_sha256", "fast_crc32c", "pillow", "wall_s",
                                           "timing_s", "source_counts")},
                 "output": key, "dataset_id": OUTPUTS[key].dataset_id,
                 "task_subtype": OUTPUTS[key].task_subtype, "modality_sig": OUTPUTS[key].modality_sig,
                 "config": dataclasses.asdict(cfg), **st.to_json()}
        stats_uri = sinks[key].finish(sjson)
        result["outputs"][key] = {"rows": sinks[key].rows, "bytes": sinks[key].bytes,
                                  "files": sinks[key].files, "stats": stats_uri,
                                  "counters": {k: sjson[k] for k in _COUNTER_FIELDS}}
    rows_total = sum(v["rows"] for v in result["outputs"].values())
    result["throughput"] = {
        "rows_per_s": round(rows_total / max(wall, 1e-9), 2),
        "source_mb_per_s": round(src_counts["source_bytes_read"] / 1e6 / max(wall, 1e-9), 2),
        "ms_per_row": {k: round(1000 * v / max(1, rows_total), 3) for k, v in timing.items()}}
    write_json(marker, result, guard, tmp_dir)
    log(f"[grd-build] done shard {i}/{n}: "
        f"{ {k: v['rows'] for k, v in result['outputs'].items()} } rows in {wall:.1f}s")
    return result


# --------------------------------------------------------------------------- finalize
def finalize(source: str, plan_root: str, out_root: str, n: int, *, guard: WriteGuard,
             tmp_dir: str | None = None, log: Callable[[str], None] = print) -> dict:
    """All n done markers present and consistent -> per-output _COMPLETE.json + manifest.txt."""
    spec = SOURCES[source]
    meta_bytes = read_bytes(_join(plan_root, "plan_meta.json"))
    meta_sha = hashlib.sha256(meta_bytes).hexdigest()
    meta = json.loads(meta_bytes)
    done_dir, tmp = mirror_dir(_join(out_root, "_done"), ".json", tmp_dir)
    try:
        markers, missing = [], []
        for i in range(n):
            p = os.path.join(done_dir, os.path.basename(done_marker_uri(out_root, source, (i, n))))
            if not os.path.exists(p):
                missing.append(i)
                continue
            with open(p, encoding="utf-8") as fh:
                markers.append(json.load(fh))
    finally:
        if tmp:
            shutil.rmtree(done_dir, ignore_errors=True)
    if missing:
        raise PlanError(f"{len(missing)} of {n} shards have no done marker: {missing[:20]}")
    bad = [m["shard"] for m in markers if m["plan_meta_sha256"] != meta_sha]
    if bad:
        raise PlanError(f"shards built from a different plan: {bad[:20]}")
    covered = sorted(u for m in markers for u in m["inputs"])
    if covered != sorted(meta["inputs"]):
        raise PlanError("done markers do not cover the plan inputs exactly once")
    summary = {}
    for key in spec.outputs:
        files, merged, src_counts = [], {}, Counter()
        for m in sorted(markers, key=lambda m: m["stem"]):
            o = m["outputs"].get(key)
            if o is None:
                raise PlanError(f"shard {m['shard']} did not build output {key}")
            files.extend(o["files"])
            merge_counter_json(merged, o["counters"])
            src_counts.update(m["source_counts"])
        rows = sum(f["rows"] for f in files)
        complete = {
            "schema": PLAN_SCHEMA, "output": key, "dataset_id": OUTPUTS[key].dataset_id,
            "task_subtype": OUTPUTS[key].task_subtype, "modality_sig": OUTPUTS[key].modality_sig,
            "source": source, "rows": rows, "bytes": sum(f["bytes"] for f in files),
            "files": files, "shards": n, "plan_root": plan_root, "plan_meta_sha256": meta_sha,
            "plan_estimated_rows": meta["estimates_kept"][key]["rows"],
            "subsample": meta["subsample"], "config": meta["config"],
            "stats": merged, "source_counts": dict(sorted(src_counts.items())),
            "fast_crc32c": sorted({m["fast_crc32c"] or "none" for m in markers}),
            "pillow": sorted({m["pillow"] for m in markers}), "finalized_unix": int(time.time())}
        out_dir = _join(out_root, key)
        write_bytes(_join(out_dir, "manifest.txt"),
                    "".join(f["uri"] + "\n" for f in files).encode("utf-8"), guard, tmp_dir)
        write_json(_join(out_dir, "_COMPLETE.json"), complete, guard, tmp_dir)
        summary[key] = {"rows": rows, "bytes": complete["bytes"], "files": len(files),
                        "plan_estimated_rows": complete["plan_estimated_rows"]}
        log(f"[grd-finalize] {key}: {rows} rows, {len(files)} files, "
            f"{complete['bytes'] / 1e9:.2f} GB (plan estimate {complete['plan_estimated_rows']})")
    return summary


# --------------------------------------------------------------------------- CLI
def _add_config_args(ap: argparse.ArgumentParser) -> None:
    for f in dataclasses.fields(BuildConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)


def _config_from_args(args) -> BuildConfig:
    return BuildConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(BuildConfig)})


def _inputs_from_args(args) -> list[str]:
    return list(args.inputs) if args.inputs else list_inputs(SOURCES[args.source].input_glob)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, *, inputs=True):
        p.add_argument("--source", choices=sorted(SOURCES), required=True)
        p.add_argument("--plan-root", required=True, help="local dir or gs:// prefix")
        p.add_argument("--tmp-dir", default=None)
        p.add_argument("--allow-non-scratch-out", action="store_true",
                       help=f"also allow gs:// writes under {M2_PREFIX}")
        if inputs:
            p.add_argument("--inputs", nargs="+", default=None,
                           help="input shards (default: the source glob), sorted")

    p = sub.add_parser("index", help="parse inputs[i::n] into index files")
    common(p)
    p.add_argument("--shard", type=parse_shard, default=(0, 1))
    p.add_argument("--max-records-per-input", type=int, default=None)
    p.add_argument("--verify", choices=("full", "length", "none"), default="length")

    p = sub.add_parser("plan", help="merge the index into per-input plans")
    common(p)
    p.add_argument("--target-rows", type=int, default=None,
                   help="subsample images (by hash) to about this many rows of the first output")
    p.add_argument("--subsample-frac", type=float, default=None)
    p.add_argument("--workers", type=int, default=1, help="processes for the estimate passes")
    _add_config_args(p)

    p = sub.add_parser("build", help="write rows for inputs[i::n] of the plan")
    common(p, inputs=False)
    p.add_argument("--out-root", required=True)
    p.add_argument("--shard", type=parse_shard, default=(0, 1))
    p.add_argument("--outputs", default=None, help="comma-separated subset of the source's outputs")
    p.add_argument("--max-rows", type=int, default=None, help="cap rows per output (samples)")
    p.add_argument("--records-per-shard", type=int, default=2000)
    p.add_argument("--verify", choices=("full", "length", "none"), default="length")
    p.add_argument("--attempt", type=int, default=0)
    p.add_argument("--no-fast-crc", action="store_true", help="frame with tfrecord_peek's CRC")

    p = sub.add_parser("finalize", help="check done markers, write _COMPLETE.json + manifest")
    common(p, inputs=False)
    p.add_argument("--out-root", required=True)
    p.add_argument("--shards", type=int, required=True)

    args = ap.parse_args(argv)
    guard = WriteGuard(args.allow_non_scratch_out)
    log = lambda s: print(s, flush=True)  # noqa: E731
    if args.cmd == "index":
        inputs = _inputs_from_args(args)
        i, n = args.shard
        res = run_index(args.source, inputs[i::n], args.plan_root,
                        max_records_per_input=args.max_records_per_input, verify=args.verify,
                        guard=guard, tmp_dir=args.tmp_dir, log=log)
    elif args.cmd == "plan":
        res = make_plan(args.source, _inputs_from_args(args), args.plan_root, _config_from_args(args),
                        target_rows=args.target_rows, subsample_frac=args.subsample_frac,
                        workers=args.workers, guard=guard, tmp_dir=args.tmp_dir, log=log)
        res = {k: res[k] for k in ("images", "estimates_kept", "subsample")}
    elif args.cmd == "build":
        if args.no_fast_crc:
            R.set_fast_crc32c(False)
        outputs = args.outputs.split(",") if args.outputs else None
        res = build(args.source, args.plan_root, args.out_root, shard=args.shard, outputs=outputs,
                    max_rows=args.max_rows, records_per_shard=args.records_per_shard,
                    verify=args.verify, attempt=args.attempt, guard=guard, tmp_dir=args.tmp_dir,
                    log=log)
        res = {k: res[k] for k in ("shard", "source_counts", "timing_s", "throughput")}
    else:
        res = finalize(args.source, args.plan_root, args.out_root, args.shards, guard=guard,
                       tmp_dir=args.tmp_dir, log=log)
    print(json.dumps(res, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
