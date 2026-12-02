"""card.json: one card per registry dataset (schema ``wemm_dataset_card_v1``).

Sections (every card)
---------------------
* identity: ``schema, id, category, category_dir, path, task{wemm_type, modality_sig, task_subtype},
  description, upstream{name, license}, provenance{builder, original_sources, ...}``
* ``mode`` (rewritten | relocated | in_place | pool | unavailable) and ``status``
  (ready | waiting_contamination_scan | needs_download | blocked | building)
* ``physical``: ``shards, bytes, rows, rows_exact, manifest`` (+ shard size stats)
* ``cleaning``: ``transforms`` (every read-time transform; ``applied`` = at_build | at_read_time) and
  ``removed`` by reason: contamination (by eval task), duplicates_within, duplicates_cross_dataset, invalid
* ``negatives``: registry sources, k, stored fields, mean/max per row
* ``registry``: eval_twin, instruction_key / target_instruction_key (KEYS only), geometry, visual budget, shares
* ``contamination``: ``gate`` (applied_at_build | relocated | source_blocklist | none) + blocklist summary
* ``results``: v2_verify, equivalence, contamination, dedup summaries
* ``known_issues``, ``build{build_id, seed, code_hash, created_at, tree_version}``

Standard library only.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import os
from typing import Mapping, Sequence

from openembed import adapters as A
from openembed.datasets_tree import layout as L
from openembed.registry import LABEL_MAPS, DatasetSpec, parse_source

STATUSES = ("ready", "pending", "building", "waiting_contamination_scan", "needs_download", "blocked",
            "retired")   # retired: removed from the registry; its objects may be deleted (card kept as the record)
GATES = ("applied_at_build", "relocated", "source_blocklist", "none")
REMOVAL_KINDS = ("contamination", "duplicates_within", "duplicates_cross_dataset", "invalid")

CODE_FILES = ("src/openembed/datasets_tree/__init__.py", "src/openembed/datasets_tree/layout.py",
              "src/openembed/datasets_tree/gcs.py", "src/openembed/datasets_tree/cards.py",
              "src/openembed/datasets_tree/catalog.py", "src/openembed/datasets_tree/build.py",
              "src/openembed/datasets_tree/hashes.py", "src/openembed/datasets_tree/m5.py",
              "src/openembed/datasets_tree/relocate.py", "src/openembed/adapters.py", "src/openembed/records.py",
              "src/openembed/registry.py", "src/openembed/tools/tfrecord_peek.py", "src/openembed/streams.py")


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def code_hash(repo_root: str, files: Sequence[str] = CODE_FILES) -> str:
    """sha256 over (path, bytes) of the pipeline sources that exist; first 16 hex."""
    h = hashlib.sha256()
    for rel in files:
        p = os.path.join(repo_root, rel)
        if os.path.exists(p):
            h.update(rel.encode() + b"\0")
            with open(p, "rb") as fh:
                h.update(fh.read())
    return h.hexdigest()[:16]


# ----------------------------------------------------------------------------- transforms
def sanitize(text: str, instructions: Mapping[str, str] | None) -> str:
    """Replace every registry instruction string inside free text by ``<instruction:KEY>`` (cards carry keys only)."""
    if not instructions:
        return text
    for key, s in sorted(instructions.items(), key=lambda kv: -len(kv[1])):
        for v in (s, s.rstrip(".:").rstrip()):
            if len(v) >= 16 and v in text:
                text = text.replace(v, f"<instruction:{key}>")
    return text


def _prefix_desc(prefix: str, instructions: Mapping[str, str] | None) -> str:
    sha = hashlib.sha256(prefix.encode("utf-8")).hexdigest()[:12]
    same = [k for k, v in (instructions or {}).items() if v.strip() == prefix.strip()]
    tail = f"; equals instruction {same[0]}" if same else ""
    return f"exact stored prefix stripped from the query ({len(prefix)} chars, sha256 {sha}{tail})"


def transforms_for(spec: DatasetSpec, *, applied: str, instructions: Mapping[str, str] | None = None) -> list[str]:
    """Human-readable list of every transform the read-time adapter applies for ``spec``."""
    out: list[str] = []
    ad = spec.adapter
    filters = sorted({f"{k}={v}" for s in spec.sources for k, v in parse_source(s)[1].items()})
    if filters:
        out.append(f"source filter: keep records with {', '.join(filters)} (ordinals count every physical record)")
    if ad == "legacy6":
        layout = spec.layout
        if layout == "img_anchor" and spec.modality_sig == "t>i":
            out.append("layout img_anchor FLIP: query = stored question (cleaned), target = stored jpg page; "
                       "stored answer and neg_text unused")
        elif layout == "img_anchor":
            out.append("layout img_anchor: query = jpg + cleaned query_text, target = text")
        elif layout == "t2i_in_jpg":
            out.append("layout t2i_in_jpg (reversed rows): query = cleaned text, target = jpg")
        elif layout == "text_anchor":
            out.append("layout text_anchor: query = cleaned query_text, target = text")
        elif layout == "img2img":
            out.append("layout img2img: query = jpg + cleaned query_text, target = cand_jpg; rows whose target is "
                       "byte-identical to the source dropped")
    elif ad == "v3":
        sig = spec.modality_sig
        if sig == "t>t":
            out.append("v3 t>t: query = cleaned query_text, target = text, neg_text split on \\x1f")
        elif sig in ("i>t", "it>t"):
            out.append(f"v3 {sig}: query = jpg" + (" + cleaned query_text" if sig == "it>t" else "") +
                       ", target = text, neg_text split on \\x1f")
        else:
            out.append("v3 t>i: query = cleaned query_text, target = cand_jpg (else jpg), cand_neg_jpg = image negatives")
        out.append("license field copied; a uid field (when present) is the group identity")
    elif ad == "enrich":
        out.append(f"enrich family {spec.enrich_family}: ann_status == 0; conf >= 0.8 where applicable")
        if spec.enrich_family == "cap_web":
            out.append("web_caption HTML-unescaped (up to 3 rounds)")
        if (spec.enrich_family or "").startswith("qa_"):
            out.append("one row per gated QA example of the family; other gated answers on the image = negatives")
    elif ad == "caption_pool":
        out.append("caption_pool gates: status == success, min image side 64, caption 5..512 tokens, blank/"
                   "placeholder images dropped; raw alt-text HTML-unescaped")
    elif ad == "v2native":
        out.append("v2native identity: dataset_id/modality_sig must match; wemm_type/task_subtype from the spec; "
                   "instruction cleared; stored keys re-checked")
    if ad in ("legacy6", "distill", "v3"):
        out.append("media placeholders (<|image_1|>, <image>, ...) removed from text")
    if spec.legacy_prefix:
        out.append(_prefix_desc(spec.legacy_prefix, instructions))
    if spec.suffix_strip_regex:
        out.append(f"end-anchored regex stripped from the query: {spec.suffix_strip_regex!r}")
    if spec.label_map:
        out.append(f"label map {spec.label_map} on target and text negatives ({LABEL_MAPS.get(spec.label_map, '')})")
    if A.LEMMA_POLICY.get(spec.name):
        out.append(f"label policy {A.LEMMA_POLICY[spec.name]} on target and text negatives")
    if spec.neg_primary == "source_image" or spec.neg_fallback == "source_image":
        out.append("source (query) image materialized as the image negative")
    out.append("negatives cleaned: blank, instruction residue, equal to the positive (normalize_text / bytes) "
               "and duplicates dropped")
    out.append("rows whose query/target text contains a registry instruction, stored prefix or candidate "
               "marker rejected (instruction residue); records.record_problems gate")
    out.append("instruction stays empty in the record (resolved from the registry at read time)")
    out.append("record_key / target_key per records.py; group_key = "
               + (f"content key of field {spec.group_key_field!r}" if spec.group_key_field else
                  "content key of the source image (text rows: normalized query text)"))
    if applied == "at_build":
        out = [f"[at build] {t}" for t in out]
    else:
        out = [f"[at read time] {t}" for t in out]
    return out


# ----------------------------------------------------------------------------- sections
def registry_links(spec: DatasetSpec, *, default_budget: Mapping[str, int] | None = None,
                   registry_hash: str = "") -> dict:
    geo = spec.geometry
    budget = None
    if geo and spec.modality_sig != "t>t":
        budget = (default_budget or {}).get(geo) or (1280 if geo.endswith("_doc") else 1024)
    return {
        "enabled": bool(spec.enabled),
        "eval_twin": spec.eval_twin,
        "instruction_key": spec.instruction_key,
        "target_instruction_key": spec.target_instruction_key,
        "geometry": geo,
        "visual_budget_tokens": budget,
        "target_share": float(spec.target_share),
        "epochs_cap": float(spec.epochs_cap),
        "k_train_text": int(spec.k_train_text),
        "k_train_image": int(spec.k_train_image),
        "shuffle_buffer": int(spec.shuffle_buffer),
        "registry_rows": int(spec.rows),
        "registry_rows_exact": bool(spec.rows_exact),
        "adapter_at_registry_hash": {"adapter": spec.adapter, "layout": spec.layout,
                                     "sources": list(spec.sources)},
        "registry_hash": registry_hash,
    }


def negatives_section(spec: DatasetSpec, stats: Mapping | None = None) -> dict:
    fields = []
    for src in (spec.neg_primary, spec.neg_fallback):
        if src in ("neg_text", "cand_texts", "neg_texts", "sibling_qa"):
            fields.append("neg_texts")
        elif src in ("cand_neg_jpg", "neg_images", "source_image"):
            fields.append("neg_images")
        elif src == "label_pool":
            fields.append("label_pool (loader: dataset label vocabulary)")
    return {"primary": spec.neg_primary, "fallback": spec.neg_fallback, "k_train_text": int(spec.k_train_text),
            "k_train_image": int(spec.k_train_image), "stored_fields": sorted(set(fields)),
            "per_row": dict(stats or {})}


def base_card(spec: DatasetSpec, *, mode: str, status: str, root: str = L.TREE_ROOT,
              registry_hash: str = "", default_budget: Mapping[str, int] | None = None,
              repo_root: str = "", created_at: str | None = None,
              instructions: Mapping[str, str] | None = None, build_id: str = L.BUILD_ID) -> dict:
    desc, upstream, lic = L.META.get(spec.name, ("", "", None))
    ds_dir = L.dataset_dir(spec.name, spec.category, root)
    return {
        "schema": L.CARD_SCHEMA,
        "id": spec.name,
        "category": spec.category,
        "category_dir": L.category_dir(spec.category),
        "path": ds_dir,
        "task": {"wemm_type": spec.wemm_type, "modality_sig": spec.modality_sig, "task_subtype": spec.task_subtype},
        "description": desc,
        "upstream": {"name": upstream, "license": lic},
        "provenance": {"original_sources": list(spec.sources), "registry_notes": sanitize(spec.notes, instructions)},
        "mode": mode,
        "status": status,
        "physical": {},
        "cleaning": {"transforms": [], "removed": {}},
        "negatives": negatives_section(spec),
        "registry": registry_links(spec, default_budget=default_budget, registry_hash=registry_hash),
        "contamination": {"gate": "none"},
        "results": {},
        "known_issues": [],
        "build": {"build_id": build_id, "seed": L.BUILD_SEED, "tree_version": L.TREE_VERSION,
                  "code_hash": code_hash(repo_root) if repo_root else "", "created_at": created_at or now_iso()},
    }


# ----------------------------------------------------------------------------- validation
_TOP = ("schema", "id", "category", "category_dir", "path", "task", "description", "upstream", "provenance",
        "mode", "status", "physical", "cleaning", "negatives", "registry", "contamination", "results",
        "known_issues", "build")


def card_problems(card: Mapping, *, instructions: Mapping[str, str] | None = None,
                  spec: DatasetSpec | None = None) -> list[str]:
    """Every schema problem of a card (empty list = valid)."""
    p: list[str] = []
    err = p.append
    for k in _TOP:
        if k not in card:
            err(f"missing {k}")
    if p:
        return p
    if card["schema"] != L.CARD_SCHEMA:
        err(f"schema {card['schema']!r}")
    mode, status = card["mode"], card["status"]
    if mode not in L.MODES:
        err(f"mode {mode!r} not in {L.MODES}")
    if status not in STATUSES:
        err(f"status {status!r} not in {STATUSES}")
    if card["category"] not in L.CATEGORY_DIRS or card["category_dir"] != L.CATEGORY_DIRS.get(card["category"]):
        err(f"category {card['category']!r} / dir {card['category_dir']!r}")
    for k in ("wemm_type", "modality_sig", "task_subtype"):
        if not card["task"].get(k):
            err(f"task.{k} empty")
    if not str(card["description"]).strip():
        err("description empty")
    if "name" not in card["upstream"] or "license" not in card["upstream"]:
        err("upstream needs name and license")
    reg = card["registry"]
    for k in ("eval_twin", "instruction_key", "target_instruction_key", "geometry", "visual_budget_tokens"):
        if k not in reg:
            err(f"registry.{k} missing")
    if instructions is not None:
        ik, tk = reg.get("instruction_key"), reg.get("target_instruction_key")
        if ik not in instructions:
            err(f"registry.instruction_key {ik!r} is not an instruction KEY")
        if tk is not None and tk not in instructions:
            err(f"registry.target_instruction_key {tk!r} is not an instruction KEY")
        blob = repr(card)
        for key, text in instructions.items():
            if len(text) >= 24 and text in blob:
                err(f"card contains the instruction string of {key!r} (keys only)")
                break
    if spec is not None:
        if card["id"] != spec.name or card["category"] != spec.category:
            err("identity differs from the registry spec")
        if card["task"].get("modality_sig") != spec.modality_sig:
            err("modality_sig differs from the registry spec")
    gate = card["contamination"].get("gate")
    if gate not in GATES:
        err(f"contamination.gate {gate!r} not in {GATES}")
    phys = card["physical"]
    b = card["build"]
    for k in ("seed", "code_hash", "created_at", "tree_version"):
        if k not in b:
            err(f"build.{k} missing")
    if not isinstance(card["known_issues"], list):
        err("known_issues must be a list")
    if mode in ("rewritten", "relocated") and status == "ready":
        for k in ("shards", "bytes", "rows", "manifest"):
            if not phys.get(k):
                err(f"physical.{k} missing for a ready {mode} dataset")
        if phys.get("rows_exact") is not True:
            err("physical.rows_exact must be true for a ready rewritten/relocated dataset")
        if not card["cleaning"].get("transforms"):
            err("cleaning.transforms empty")
        if mode == "rewritten":
            removed = card["cleaning"].get("removed", {})
            for k in REMOVAL_KINDS:
                if k not in removed:
                    err(f"cleaning.removed.{k} missing")
            eq = card["results"].get("equivalence") or {}
            if eq.get("passed") is not True:
                err("results.equivalence.passed must be true for a ready rewritten dataset")
            if gate != "applied_at_build":
                err("a rewritten dataset's gate must be applied_at_build")
        if mode == "relocated" and gate != "relocated":
            err("a relocated dataset's gate must be relocated")
    if mode in ("in_place", "pool"):
        for k in ("shards", "manifest"):
            if not phys.get(k):
                err(f"physical.{k} missing for {mode}")
        if gate != "source_blocklist":
            err(f"{mode} gate must be source_blocklist")
        if not card["cleaning"].get("transforms"):
            err("cleaning.transforms empty")
    if mode == "pool" and status not in ("ready", "waiting_contamination_scan"):
        err(f"pool status {status!r}")
    if mode == "rewritten" and status == "waiting_contamination_scan":
        if gate != "source_blocklist":
            err("a rewritten dataset waiting for its scan must declare gate source_blocklist (tree shards)")
        for k in ("shards", "rows", "manifest"):
            if not phys.get(k):
                err(f"physical.{k} missing for a built rewritten dataset")
    if mode == "unavailable" and status not in ("needs_download", "blocked"):
        err(f"unavailable status {status!r}")
    return p
