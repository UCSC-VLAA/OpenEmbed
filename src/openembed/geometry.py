"""Static batch geometries: the fixed per-host shapes of one compiled train program each.

A :class:`Geometry` fixes every array shape of the per-host batch (``openembed.packer`` documents the
batch contract): ``n_bins x bin_len`` packed token bins shared by queries AND candidates,
``max_docs`` document slots, ``rows`` (R) query rows, ``cols`` (C) candidate columns (unique
positives + explicit negatives + label pool), the per-image token budget (``max_pixels =
image_max_tokens * 32 * 32``; a per-geometry config knob) and the VISION BUCKETS.

Vision buckets (TPU benchmark): the frozen vision tower
runs ONE image per vision bin, bucketed by patch count, with dense bf16 attention. A geometry therefore
holds ``vision_buckets = ((patches_per_slot, n_slots), ...)`` in strictly increasing patch length
(default lengths 1K / 2K / 4K patches at the 1024-token budget, + 5.12K at 1280; one merged token =
4 patches). An image goes to the smallest bucket that holds it, or a larger one when that bucket is
full (counted); the largest bucket must hold a full-budget image.

Sharding: ``n_shards`` (the local chips a host feeds) splits bins, document slots and the slots of
every bucket into equal contiguous regions. Everything a document reads (its bin, its images) lives in
the region of one shard, so the language model, the vision tower and the ``<embedding>`` readout all
run shard-locally.

Which dataset uses which geometry is registry-driven (``DatasetSpec.geometry``, validated against
``registry.GEOMETRY_SIGS``); :func:`check_registry_geometries` verifies the table covers the
registry. Capacities come from measured length distributions (``tools/measure_lengths.py``).

Standard library only.
"""
from __future__ import annotations

import bisect
import dataclasses
import hashlib
import importlib.util
import json
import os
from dataclasses import dataclass
from typing import Iterable, Mapping

from openembed.registry import GEOMETRY_IDS, DatasetSpec, is_geometry_id, tier_bins

__all__ = [
    "GEOMETRY_VERSION", "IMAGE_DOC_TEMPLATE_TOKENS", "TEXT_DOC_TEMPLATE_TOKENS", "MIN_TEXT_RESERVE",
    "TOKENS_PER_PIXEL_UNIT", "PATCHES_PER_TOKEN", "DEFAULT_IMAGE_MAX_TOKENS", "VIT_BUCKET_LENGTHS",
    "GeometryError", "Geometry", "default_bucket_lengths", "validate_table", "table_fingerprint",
    "table_to_json", "check_registry_geometries", "load_geometry_table",
]

GEOMETRY_VERSION = "wemm_geometry_v2"          # v2: vision buckets + per-shard document slots
IMAGE_DOC_TEMPLATE_TOKENS = 6      # <|im_start|> user <|vision_start|> ... <|vision_end|> <|im_end|> <embedding>
TEXT_DOC_TEMPLATE_TOKENS = 5       # <|im_start|> user \n ... <|im_end|> <embedding> (upper bound)
MIN_TEXT_RESERVE = 64              # text tokens an image document can always keep
TOKENS_PER_PIXEL_UNIT = 32 * 32    # one merged token = 32x32 pixels
PATCHES_PER_TOKEN = 4              # 2x2 merge
PROCESSOR_MIN_TOKENS = 64          # 65536 px (processor_config shortest_edge)
PROCESSOR_MAX_TOKENS = 16384       # 16777216 px (processor_config longest_edge)
DEFAULT_IMAGE_MAX_TOKENS = 1024    # stage-1 visual budget (2026-09-15); doc/chart geometries: 1280
VIT_BUCKET_LENGTHS = (1024, 2048, 4096, 8192, 16384, 32768, 65536)


class GeometryError(ValueError):
    """Invalid geometry or geometry table."""


def default_bucket_lengths(image_max_tokens: int) -> tuple[int, ...]:
    """Patch lengths of the vision bins: powers of two from 1K below the full-budget image, then the
    full-budget image itself (1024 tokens -> 1K/2K/4K; 1280 -> 1K/2K/4K/5.12K; 64 -> 256)."""
    top = PATCHES_PER_TOKEN * int(image_max_tokens)
    return tuple([p for p in VIT_BUCKET_LENGTHS if p < top] + [top])


@dataclass(frozen=True)
class Geometry:
    geometry_id: str
    rows: int                    # R: query rows per host
    cols: int                    # C: candidate columns per host
    n_bins: int                  # packed sequences per host
    bin_len: int                 # L: tokens per packed sequence
    max_docs: int                # document slots per host (queries + candidates + labels), split per shard
    vision_buckets: tuple = ()   # ((patches_per_slot, n_slots per host), ...) increasing; () = no images
    image_max_tokens: int = DEFAULT_IMAGE_MAX_TOKENS   # per-image merged-token budget
    image_min_tokens: int = 64
    n_shards: int = 1            # local data-parallel shards per host
    max_text_tokens: int = 1024  # content tokens per document (template head/tail always kept)

    def __post_init__(self):
        try:                     # JSON lists -> tuples (hashable, comparable); problems() reports bad input
            vb = tuple((int(p), int(n)) for p, n in self.vision_buckets)
        except (TypeError, ValueError):
            return
        object.__setattr__(self, "vision_buckets", vb)

    # ---- derived
    @property
    def max_pixels(self) -> int:
        return self.image_max_tokens * TOKENS_PER_PIXEL_UNIT

    @property
    def min_pixels(self) -> int:
        return self.image_min_tokens * TOKENS_PER_PIXEL_UNIT

    @property
    def tokens(self) -> int:
        return self.n_bins * self.bin_len

    @property
    def has_images(self) -> bool:
        return bool(self.vision_buckets)

    @property
    def bins_per_shard(self) -> int:
        return self.n_bins // self.n_shards

    @property
    def docs_per_shard(self) -> int:
        return self.max_docs // self.n_shards

    @property
    def bucket_lengths(self) -> tuple[int, ...]:
        return tuple(p for p, _ in self.vision_buckets)

    @property
    def bucket_slots(self) -> tuple[int, ...]:
        return tuple(n for _, n in self.vision_buckets)

    @property
    def bucket_slots_per_shard(self) -> tuple[int, ...]:
        return tuple(n // self.n_shards for _, n in self.vision_buckets)

    @property
    def max_images(self) -> int:
        """Image slots per host over all buckets."""
        return sum(self.bucket_slots)

    @property
    def patch_budget(self) -> int:
        """uint8 patch capacity per host over all buckets (slot padding included)."""
        return sum(p * n for p, n in self.vision_buckets)

    @property
    def max_image_patches(self) -> int:
        return max(self.bucket_lengths) if self.vision_buckets else 0

    @property
    def bucket_row_offsets(self) -> tuple[int, ...]:
        """Start of bucket ``k`` in one shard's merged vision feature table (see packer: vision_token_index)."""
        out, acc = [], 0
        for p, n in self.vision_buckets:
            out.append(acc)
            acc += (n // self.n_shards) * (p // PATCHES_PER_TOKEN)
        return tuple(out)

    @property
    def vision_rows_per_shard(self) -> int:
        return sum((n // self.n_shards) * (p // PATCHES_PER_TOKEN) for p, n in self.vision_buckets)

    def bucket_for(self, n_patches: int) -> int | None:
        """Smallest bucket whose slots hold ``n_patches`` (None if no bucket does)."""
        k = bisect.bisect_left(self.bucket_lengths, int(n_patches))
        return k if k < len(self.vision_buckets) else None

    def problems(self) -> list[str]:
        p: list[str] = []
        g = self.geometry_id
        if not is_geometry_id(g):
            p.append(f"{g}: id not in registry.GEOMETRY_IDS {GEOMETRY_IDS} (nor a bin tier of one)")
        elif tier_bins(g) is not None and tier_bins(g) != self.n_bins:
            p.append(f"{g}: a bin tier's id names its n_bins, but n_bins is {self.n_bins}")
        for name in ("rows", "cols", "n_bins", "bin_len", "max_docs", "n_shards", "max_text_tokens",
                     "image_max_tokens", "image_min_tokens"):
            v = getattr(self, name)
            if not isinstance(v, int) or isinstance(v, bool) or v < 1:
                p.append(f"{g}: {name} must be a positive int, got {v!r}")
        vb = self.vision_buckets
        if not isinstance(vb, tuple) or not all(isinstance(e, tuple) and len(e) == 2 for e in vb):
            p.append(f"{g}: vision_buckets must be ((patches_per_slot, n_slots), ...), got {vb!r}")
        if p:
            return p
        if self.n_bins % self.n_shards:
            p.append(f"{g}: n_bins {self.n_bins} not divisible by n_shards {self.n_shards}")
        if self.max_docs % self.n_shards:
            p.append(f"{g}: max_docs {self.max_docs} not divisible by n_shards {self.n_shards}")
        prev = 0
        for k, (plen, n) in enumerate(vb):
            if plen <= prev or plen % PATCHES_PER_TOKEN:
                p.append(f"{g}: bucket {k} patch length {plen} must be a multiple of 4 and strictly increasing")
            if plen > PATCHES_PER_TOKEN * PROCESSOR_MAX_TOKENS:
                p.append(f"{g}: bucket {k} patch length {plen} exceeds the processor's largest image")
            if n < self.n_shards or n % self.n_shards:
                p.append(f"{g}: bucket {k} slots {n} must be a positive multiple of n_shards {self.n_shards}")
            prev = plen
        if not PROCESSOR_MIN_TOKENS <= self.image_min_tokens <= self.image_max_tokens <= PROCESSOR_MAX_TOKENS:
            p.append(f"{g}: need {PROCESSOR_MIN_TOKENS} <= image_min_tokens <= image_max_tokens <= "
                     f"{PROCESSOR_MAX_TOKENS} (processor bounds)")
        if vb:
            if self.bin_len < self.image_max_tokens + IMAGE_DOC_TEMPLATE_TOKENS + MIN_TEXT_RESERVE:
                p.append(f"{g}: bin_len {self.bin_len} cannot hold a full-budget image document "
                         f"({self.image_max_tokens} + {IMAGE_DOC_TEMPLATE_TOKENS} + {MIN_TEXT_RESERVE})")
            if self.max_image_patches < PATCHES_PER_TOKEN * self.image_max_tokens:
                p.append(f"{g}: largest vision bucket {self.max_image_patches} patches < one full-budget image "
                         f"({PATCHES_PER_TOKEN * self.image_max_tokens})")
        if self.bin_len < TEXT_DOC_TEMPLATE_TOKENS + 1:
            p.append(f"{g}: bin_len too small")
        if self.max_docs < self.rows + 1:
            p.append(f"{g}: max_docs {self.max_docs} must exceed rows {self.rows}")
        if self.max_docs > self.tokens // TEXT_DOC_TEMPLATE_TOKENS + 1:
            p.append(f"{g}: max_docs {self.max_docs} exceeds what {self.tokens} tokens can hold")
        return p

    def validate(self) -> "Geometry":
        p = self.problems()
        if p:
            raise GeometryError("; ".join(p))
        return self

    def to_json(self) -> dict:
        d = dataclasses.asdict(self)
        d["vision_buckets"] = [list(e) for e in self.vision_buckets]
        d["max_pixels"] = self.max_pixels
        return d

    @classmethod
    def from_json(cls, obj: Mapping) -> "Geometry":
        if obj.get("patch_budget") and not obj.get("vision_buckets"):
            raise GeometryError(f"{obj.get('geometry_id')}: v1 geometry (one patch buffer, no vision_buckets); "
                                "regenerate it with tools/measure_lengths.py")
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in obj.items() if k in names}).validate()


def validate_table(table: Mapping[str, Geometry]) -> None:
    errs = []
    for key, geo in table.items():
        if not isinstance(geo, Geometry):
            errs.append(f"{key}: not a Geometry")
            continue
        if key != geo.geometry_id:
            errs.append(f"table key {key!r} != geometry_id {geo.geometry_id!r}")
        errs.extend(geo.problems())
    if errs:
        raise GeometryError(f"{len(errs)} geometry problem(s):\n  - " + "\n  - ".join(errs))


def table_to_json(table: Mapping[str, Geometry]) -> dict:
    return {"version": GEOMETRY_VERSION, "geometries": {k: table[k].to_json() for k in sorted(table)}}


def table_fingerprint(table: Mapping[str, Geometry]) -> str:
    blob = json.dumps(table_to_json(table), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def check_registry_geometries(specs: Iterable[DatasetSpec], table: Mapping[str, Geometry],
                              *, enabled_only: bool = True) -> dict[str, str]:
    """dataset -> geometry id for every (enabled) spec; raises when a geometry is missing."""
    out, errs = {}, []
    for s in specs:
        if enabled_only and not s.enabled:
            continue
        if s.geometry is None or s.geometry not in table:
            errs.append(f"{s.name}: geometry {s.geometry!r} not in the table {sorted(table)}")
            continue
        out[s.name] = s.geometry
    if errs:
        raise GeometryError("; ".join(errs))
    return out


def load_geometry_table(path: str) -> dict[str, Geometry]:
    """Load ``GEOMETRIES`` (a mapping id -> Geometry or JSON dict) from a python config or JSON file."""
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as fh:
            obj = json.load(fh)
        raw = obj.get("geometries", obj)
        table = {k: (v if isinstance(v, Geometry) else Geometry.from_json(v)) for k, v in raw.items()}
    else:
        full = os.path.abspath(path)
        spec = importlib.util.spec_from_file_location(
            "wemm_geometry_config_" + hashlib.sha1(full.encode()).hexdigest()[:12], full)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load geometry config {full}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        table = {k: (v if isinstance(v, Geometry) else Geometry.from_json(v)) for k, v in mod.GEOMETRIES.items()}
    validate_table(table)
    return table
