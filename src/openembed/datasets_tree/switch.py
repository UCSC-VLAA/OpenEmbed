"""Registry switch: point every dataset at its directory in the canonical tree (plan milestone M6).

``tree_registry(REGISTRY, rewritten_rows=...)`` maps the legacy specs to tree specs; the registry config applies it
as its last step, so the legacy definitions above it keep recording where each dataset came from.

* rewritten (built and gated): source ``<dir>/manifest.txt`` (a rebuild named in ``build_ids``:
  ``<dir>/<build_id>/manifest.txt``; the loader refuses any manifest that is not the card's current build), adapter
  ``v2native``; every read-time transform was
  baked at build, so ``layout``/``legacy_prefix``/``suffix_strip_regex``/``label_map``/``group_key_field`` are
  cleared; negative sources take their RecordV2 names (``neg_text``/``cand_texts``/``sibling_qa`` ->
  ``neg_texts``, ``source_image``/``cand_neg_jpg`` -> ``neg_images``; ``label_pool`` unchanged); ``rows`` = the
  exact tree rows; ``shuffle_buffer`` = 0 (the build's global shuffle removed class/image-contiguous shards). The
  ``#src=`` fragment is dropped (tree shards hold only this dataset, and RecordV2 has no ``src`` field).
  Rewritten datasets without a finished build keep their legacy spec.
* relocated: source ``<dir>/manifest.txt`` (byte-identical M2 shards).
* in_place / pool: source ``<dir>/manifest.txt`` + the original ``#src=`` fragment; adapter and transforms unchanged
  (the manifest lists the exact original shard URIs, so blocklists and resume fingerprints are unaffected). A dataset
  with a read-time dedup skip list (``dedup_skip[name] = {rows, sha256}``) gets ``rows`` minus the skipped rows and the
  skip list's sha256 in its notes, so the registry hash changes whenever the skip list does.
* unavailable: source ``<dir>/manifest.txt`` (nothing built; stays disabled).
"""
from __future__ import annotations

import dataclasses
from typing import Iterable, Mapping

from openembed.datasets_tree import layout as L
from openembed.registry import DatasetSpec, parse_source

V2NATIVE_NEG = {None: None, "neg_text": "neg_texts", "cand_texts": "neg_texts", "sibling_qa": "neg_texts",
                "neg_texts": "neg_texts", "source_image": "neg_images", "cand_neg_jpg": "neg_images",
                "neg_images": "neg_images", "label_pool": "label_pool", "mined": "mined"}


def _fragment(spec: DatasetSpec) -> str:
    filters = sorted({(k, v) for s in spec.sources for k, v in parse_source(s)[1].items()})
    kinds = {bool(parse_source(s)[1]) for s in spec.sources}
    if len(filters) > 1 or len(kinds) > 1:
        raise ValueError(f"{spec.name}: sources carry different #src filters {filters}; one manifest cannot hold them")
    return f"#{filters[0][0]}={filters[0][1]}" if filters else ""


def tree_spec(spec: DatasetSpec, *, rewritten_rows: Mapping[str, int], tree_root: str = L.TREE_ROOT,
              build_ids: Mapping[str, str] | None = None, dedup_skip: Mapping[str, Mapping] | None = None) -> DatasetSpec:
    mode = L.mode_for(spec.name)
    ds_dir = L.dataset_dir(spec.name, spec.category, tree_root)
    build_id = (build_ids or {}).get(spec.name, L.BUILD_ID)
    # Rebuilds: "rewritten" rebuilds its own shards; "in_place" re-freezes a CHANGED original shard list (the
    # staging layer gained shards after the v1 freeze -- 2026-09-16 edit corpora). Both keep v1 and read <ds>/vN/.
    if build_id != L.BUILD_ID and mode not in ("rewritten", "in_place"):
        raise ValueError(f"{spec.name}: only rewritten / in_place datasets have rebuilds (mode {mode})")
    manifest = L.manifest_uri(L.build_tree_dir(ds_dir, build_id))
    note = f"TREE {L.TREE_VERSION}: {mode}{'' if build_id == L.BUILD_ID else ' ' + build_id}; card {L.card_uri(ds_dir)}"
    if mode == "rewritten":
        if spec.name not in rewritten_rows:
            if build_id != L.BUILD_ID:
                raise ValueError(f"{spec.name}: build {build_id} named without its rows")
            return spec
        return dataclasses.replace(
            spec, adapter="v2native", layout=None, sources=(manifest,), legacy_prefix="", suffix_strip_regex="",
            label_map=None, group_key_field=None, enrich_family=None, neg_primary=V2NATIVE_NEG[spec.neg_primary],
            neg_fallback=V2NATIVE_NEG[spec.neg_fallback], rows=int(rewritten_rows[spec.name]), rows_exact=True,
            shuffle_buffer=0, notes=f"{note} | legacy: {spec.notes}")
    if mode == "relocated":
        return dataclasses.replace(spec, sources=(manifest,), notes=f"{note} | {spec.notes}")
    if mode in ("in_place", "pool"):
        skip = (dedup_skip or {}).get(spec.name)
        if skip:                              # read-time dedup skip list (card cleaning.dedup_skip): exact skipped rows
            return dataclasses.replace(
                spec, sources=(manifest + _fragment(spec),), rows=max(1, int(spec.rows) - int(skip["rows"])),
                notes=f"{note}; dedup skip list {str(skip['sha256'])[:16]}: {int(skip['rows']):,} rows skipped at read "
                      f"time | {spec.notes}")
        return dataclasses.replace(spec, sources=(manifest + _fragment(spec),), notes=f"{note} | {spec.notes}")
    return dataclasses.replace(spec, sources=(manifest,), notes=f"{note} | {spec.notes}")


def tree_registry(registry: Iterable[DatasetSpec], *, rewritten_rows: Mapping[str, int],
                  tree_root: str = L.TREE_ROOT, build_ids: Mapping[str, str] | None = None,
                  dedup_skip: Mapping[str, Mapping] | None = None) -> tuple[DatasetSpec, ...]:
    specs = tuple(registry)
    unknown = sorted((set(build_ids or {}) | set(dedup_skip or {})) - {s.name for s in specs})
    if unknown:
        raise ValueError(f"build_ids / dedup_skip name datasets not in the registry: {unknown}")
    bad = sorted(n for n in (dedup_skip or {}) if L.mode_for(n) not in ("in_place", "pool"))
    if bad:
        raise ValueError(f"dedup skip lists apply to in-place datasets only: {bad}")
    return tuple(tree_spec(s, rewritten_rows=rewritten_rows, tree_root=tree_root, build_ids=build_ids,
                           dedup_skip=dedup_skip) for s in specs)
