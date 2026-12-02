"""Cards + frozen manifests for in_place / pool / unavailable datasets, and the tree's CATALOG.json + README.md.

    PYTHONPATH=src python3 -m openembed.datasets_tree.catalog cards --modes in_place pool unavailable
    PYTHONPATH=src python3 -m openembed.datasets_tree.catalog catalog          # CATALOG.json + README.md from the cards

Inputs: the registry (``configs/openembed/stage1_registry.py``), the v2_verify results (``v2_verify_partial.jsonl``),
the length measurements (``wemm_length_measurements.json``) and the contamination blocklist summaries on GCS.
Manifests are write-once (an existing manifest must be identical); cards, CATALOG.json and README.md are
metadata and are replaced.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import os
import sys
import time
from typing import Mapping, Sequence

from openembed import streams as S
from openembed.datasets_tree import cards as C
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L
from openembed.registry import DatasetSpec, load_registry, parse_source, registry_hash

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CONTAM_ROOT = f"{L.V2DATA}/contamination"


# ----------------------------------------------------------------------------- inputs
def load_verify(path: str = os.path.join(REPO_ROOT, "artifacts", "v2_verify_partial.jsonl")) -> dict:
    out = {}
    if os.path.exists(path):
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                out[r["name"]] = r
    return out


def verify_summary(r: Mapping | None) -> dict:
    if not r or not r.get("records"):
        return {"status": "not verified"}
    tokens = r.get("tokens") or {}
    dec = r.get("decode") or {}
    neg = r.get("negatives") or {}
    return {"verdict": r.get("verdict"), "verified_at": r.get("verified_at"), "registry_hash": (r.get("registry_hash") or "")[:16],
            "raw_sampled": r.get("raw_sampled"), "records": r.get("records"), "pass_rate": r.get("pass_rate"),
            "records_per_raw": r.get("expansion"), "decode_failed_images": dec.get("failed_images"),
            "query_text_tokens_p50_p99": tokens.get("query_text_p50_p99"),
            "target_text_tokens_p50_p99": tokens.get("target_text_p50_p99"),
            "query_visual_tokens_p50_p99": dec.get("query_vis_p50_p99"),
            "target_visual_tokens_p50_p99": dec.get("target_vis_p50_p99"),
            "text_negs_mean": neg.get("text_negs_mean"), "image_negs_mean": neg.get("image_negs_mean"),
            "dup_record_keys_in_sample": r.get("dup_record_keys"), "warnings": r.get("warnings") or [],
            "source": "artifacts/v2_verify_partial.jsonl"}


def load_lengths(path: str = os.path.join(REPO_ROOT, "artifacts", "wemm_length_measurements.json")) -> tuple[dict, dict]:
    if not os.path.exists(path):
        return {}, {}
    blob = json.load(open(path))
    budgets = {g: next((int(b) for b, v in per.items() if v.get("default")), None)
               for g, per in blob.get("geometries", {}).items()}
    return blob.get("datasets", {}), budgets


def length_summary(r: Mapping | None, budget: int | None) -> dict:
    if not r:
        return {"status": "not measured"}
    b = (r.get("budgets") or {}).get(str(budget)) or next(iter((r.get("budgets") or {}).values()), {})
    rows = b.get("rows") or {}
    keep = {}
    for k in ("image_tokens_per_image", "images_per_row", "negatives_per_row", "query_tokens", "target_tokens",
              "row_tokens", "text_tokens"):
        v = rows.get(k)
        if isinstance(v, dict):
            keep[k] = {kk: v.get(kk) for kk in ("mean", "p50", "p99", "max")}
    return {"geometry": r.get("geometry"), "budget": budget, "records": r.get("records"),
            "rows_per_raw": r.get("rows_per_raw"), "k_train": r.get("k_train"), "row_stats": keep,
            "source": "artifacts/wemm_length_measurements.json"}


def contamination_summary(dataset_id: str, root: str = CONTAM_ROOT) -> tuple[dict | None, str | None]:
    text = G.read_text(f"{root}/blocklists/{dataset_id}/_summary.json")
    if text is None:
        return None, None
    return json.loads(text), hashlib.sha256(text.encode()).hexdigest()


def contamination_section(summary: Mapping | None, sha: str | None, root: str = CONTAM_ROOT) -> dict:
    if summary is None:
        return {"gate": "source_blocklist", "blocklist": None, "status": "no blocklist summary yet"}
    t = summary.get("totals") or {}
    by_task = collections.Counter()
    for rule, task, kind, n in summary.get("hits_block") or []:
        by_task[task] += n
    return {"gate": "source_blocklist",
            "blocklist": {"root": root, "coverage": summary.get("coverage"), "complete": summary.get("complete"),
                          "layout": summary.get("layout", "per_dataset"), "scan_id": summary.get("scan_id"),
                          "records": t.get("records"), "blocked": t.get("blocked"),
                          "summary_sha256": sha, "cross_type_image_records":
                              (summary.get("cross_type_image") or {}).get("records")},
            "blocked_by_eval_task": dict(by_task),
            "note": "blocked records are skipped at read time (DatasetBlocklist on the manifest shard URIs)"}


class _Lister:
    def glob(self, pattern):
        return G.list_objects(pattern)

    def read_text(self, uri):
        return G.read_text(uri)


# ----------------------------------------------------------------------------- manifests
def manifest_text(spec: DatasetSpec, shards: Sequence[S.ShardRef], *, rhash16: str = "", created: str = "") -> str:
    """One shard URI per line and nothing else: the contamination scanner and v2_verify read every non-empty line
    as a shard, so provenance (sources, #src filter, freeze time) lives in card.json, not in comment lines."""
    return "".join(s.uri + "\n" for s in shards)


def manifest_uris(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def write_manifest(uri: str, text: str) -> str:
    """Write-once for the shard list. An existing manifest with the SAME shard list but extra comment lines (the
    first M1 format) is replaced by the pure list; a different shard list is refused."""
    old = G.read_text(uri)
    if old is not None:
        if manifest_uris(old) != manifest_uris(text):
            raise RuntimeError(f"{uri} exists with a different shard list")
        if old == text:
            return "exists"
        G.write_text(uri, text, overwrite=True)
        return "reformatted (comment lines removed, same shard list)"
    G.write_text(uri, text)
    return "written"


# ----------------------------------------------------------------------------- cards
def inplace_card(spec: DatasetSpec, *, mode: str, rhash16: str, budgets: Mapping, verify: Mapping,
                 lengths: Mapping, instructions: Mapping, tree_root: str = L.TREE_ROOT, lister=None,
                 contam_root: str = CONTAM_ROOT, build_id: str = L.BUILD_ID,
                 rebuild_reason: str = "",
                 superseded_objects: str = "kept (no deletes); never read by the registry or the loader") -> tuple[dict, str]:
    """``build_id`` != v1 re-freezes a CHANGED original shard list into ``<ds_dir>/<build_id>/manifest.txt``; the v1
    manifest stays where it is and is recorded in ``superseded_builds`` (nothing is deleted)."""
    lister = lister or _Lister()
    shards = S.resolve_dataset_shards(spec, lister)
    summary, sha = contamination_summary(spec.name, contam_root)
    contam = contamination_section(summary, sha, contam_root)
    complete = bool(summary and summary.get("coverage") == "full" and summary.get("complete"))
    status = "ready" if complete else "waiting_contamination_scan"
    card = C.base_card(spec, mode=mode, status=status, root=tree_root, registry_hash=rhash16,
                       default_budget=budgets, repo_root=REPO_ROOT, instructions=instructions, build_id=build_id)
    ds_dir = card["path"]
    build_dir = L.build_tree_dir(ds_dir, build_id)
    sizes = {}
    if summary:
        sizes = {u: int(v.get("object_size") or 0) for u, v in summary.get("shards", {}).items()}
    for s in shards:
        if s.size > 0:
            sizes.setdefault(s.uri, s.size)
    known = [sizes[s.uri] for s in shards if sizes.get(s.uri)]
    records = (summary or {}).get("totals", {}).get("records")
    filters = sorted({f"{k}={v}" for s_ in shards for k, v in s_.filters})
    card["physical"] = {"shards": len(shards), "bytes": sum(known) if len(known) == len(shards) else None,
                        "bytes_known_shards": len(known), "rows": int(spec.rows), "rows_exact": False,
                        "records_exact": records, "records_note": "records after the #src filter, counted by the "
                        "contamination scan; rows = adapter rows (registry estimate)",
                        "build_id": build_id,
                        "manifest": L.manifest_uri(build_dir), "data_location": "in place (original shards)",
                        "manifest_frozen_from": {"sources": list(spec.sources), "registry_hash": rhash16,
                                                 "record_filter_on_registry_source": filters or None,
                                                 "order": "registry resolution order (streams.resolve_dataset_shards)"}}
    card["provenance"].update({"builder": "original corpus (read in place)", "original_shards": len(shards)})
    if build_id != L.BUILD_ID:                       # re-freeze: keep the previous build on the card, delete nothing
        old_card = G.read_json(L.card_uri(ds_dir)) or {}
        superseded = list(old_card.get("superseded_builds") or [])
        prev_id = (old_card.get("build") or {}).get("build_id", L.BUILD_ID)
        prev_phys = old_card.get("physical") or {}
        if prev_id == build_id:
            # re-writing the CURRENT build's card (a refreshed contamination summary, a new superseded-objects note):
            # its provenance stays what it was; the build does not supersede itself
            prev_prov = (old_card.get("provenance") or {}).get("rebuild_of")
            if prev_prov:
                card["provenance"]["rebuild_of"] = prev_prov
        else:
            card["provenance"]["rebuild_of"] = {"build_id": prev_id, "reason": rebuild_reason}
            if prev_phys.get("manifest") and not any(s.get("build_id") == prev_id for s in superseded):
                superseded.append({"build_id": prev_id, "mode": mode, "manifest": prev_phys["manifest"],
                                   "shards": prev_phys.get("shards"), "rows": prev_phys.get("rows"),
                                   "status_then": old_card.get("status"), "superseded_at": C.now_iso(),
                                   "reason": rebuild_reason,
                                   "objects": superseded_objects})
        for s_ in superseded:                       # the note applies to every superseded build of this dataset
            s_["objects"] = superseded_objects      # (all of them list the pre-rebuild shards)
        if superseded:
            card["superseded_builds"] = superseded
    card["cleaning"] = {"transforms": C.transforms_for(spec, applied="at_read_time", instructions=instructions),
                        "removed": {"contamination": {"rows": (summary or {}).get("totals", {}).get("blocked"),
                                                      "applied": "at read time"},
                                    "duplicates_within": {"status": "see results.dedup"},
                                    "duplicates_cross_dataset": {"rows": 0, "applied": "none", "status": "no "
                                    "cross-dataset drop decided for this dataset (train<->train dedup decided "
                                    "2026-09-15); see results.dedup"},
                                    "invalid": {"status": "adapter rejects at read time (v2_verify pass rate)"}}}
    vr = verify.get(spec.name)
    if vr:
        card["negatives"]["per_row"] = {"text_negs_mean_sampled": (vr.get("negatives") or {}).get("text_negs_mean"),
                                        "image_negs_mean_sampled": (vr.get("negatives") or {}).get("image_negs_mean")}
    card["contamination"] = contam
    budget = budgets.get(spec.geometry) if spec.geometry else None
    card["results"] = {"v2_verify": verify_summary(vr), "lengths": length_summary(lengths.get(spec.name), budget),
                       "contamination": {k: contam["blocklist"][k] for k in ("records", "blocked", "complete")}
                       if contam.get("blocklist") else {"status": "pending"},
                       "dedup": {"status": "pending (M3)"}}
    skip = read_dedup_skip(ds_dir, build_id)
    if skip is not None:
        apply_dedup_skip(card, skip)
    if mode == "pool":
        card["known_issues"].append({"issue": "disabled caption pool", "details": (
            "contamination blocklists complete (summary final); stays disabled until the pilot ablation decides the "
            "enrich vs pools share" if complete else
            "enable only after the caption_pool contamination blocklists are complete and the pilot ablation decides "
            "the share")})
    if spec.name.startswith("enrich/"):
        card["known_issues"].append({"issue": "one physical corpus, ten logical datasets", "details":
                                     "enrich_train_v1 has one record per image; supervision is chosen per read"})
    return card, manifest_text(spec, shards, rhash16=rhash16, created=card["build"]["created_at"])


def read_dedup_skip(ds_dir: str, build_id: str = L.BUILD_ID) -> dict | None:
    """The read-time dedup skip list of ONE build: its entries are keyed by that build's shard URIs, so a rebuild
    (``<ds_dir>/<build_id>/``) has its own -- or none. The v1 list at the dataset directory is never inherited by a
    later build (2026-09-17: the five physically cleaned edit corpora would otherwise have carried their v1 lists,
    keyed by shards that no longer exist)."""
    uri = f"{L.build_tree_dir(ds_dir, build_id)}/removed/dedup_skip/_summary.json"
    got = G.read_json(uri)
    return None if got is None else {**got, "summary_uri": uri}


def apply_dedup_skip(card: dict, skip: Mapping) -> None:
    """Record a read-time dedup skip list on an in-place card (the loader gate reads ``cleaning.dedup_skip``)."""
    d = skip["summary_uri"].rsplit("/", 1)[0]
    by = skip.get("rows_by_reason") or {}
    card["cleaning"]["dedup_skip"] = {
        "summary": skip["summary_uri"], "file": f"{d}/{skip['file']}", "file_sha256": skip["file_sha256"],
        "entries": skip["entries"], "rows_skipped": skip["rows_skipped"],
        "records_fully_skipped": skip["records_fully_skipped"], "rows_by_reason": by,
        "applied": "at read time: streams.DatasetStream skips the listed rows (checksum-verified)"}
    decs = skip.get("decisions") or []
    rem = card["cleaning"]["removed"]
    rem["duplicates_within"] = {"rows": int(by.get("within_dataset", 0)), "applied": "at read time (dedup skip list)",
                                "skip_list": skip["summary_uri"],
                                "decision": next((x for x in decs if x.get("kind") == "within_dataset"), None)}
    rem["duplicates_cross_dataset"] = {"rows": int(by.get("cross_dataset", 0)),
                                       "applied": "at read time (dedup skip list)" if by.get("cross_dataset") else "none",
                                       "skip_list": skip["summary_uri"],
                                       "decisions": [x for x in decs if x.get("kind") == "cross_dataset"]}


def pending_card(spec: DatasetSpec, *, rhash16: str, budgets: Mapping, instructions: Mapping, verify: Mapping,
                 lengths: Mapping, reason: str, tree_root: str = L.TREE_ROOT) -> dict:
    """A rewritten dataset whose tree build has not run yet: identity, registry links and the legacy sources."""
    card = C.base_card(spec, mode="rewritten", status="pending", root=tree_root, registry_hash=rhash16,
                       default_budget=budgets, repo_root=REPO_ROOT, instructions=instructions)
    card["physical"] = {"shards": 0, "bytes": 0, "rows": 0, "rows_exact": False, "manifest": None,
                        "data_location": "not built yet; the registry still reads the legacy sources"}
    card["provenance"]["builder"] = "src/openembed/datasets_tree/build.py (pending)"
    card["cleaning"] = {"transforms": C.transforms_for(spec, applied="at_read_time", instructions=instructions),
                        "removed": {}}
    card["results"] = {"v2_verify": verify_summary(verify.get(spec.name)),
                       "lengths": length_summary(lengths.get(spec.name), budgets.get(spec.geometry)),
                       "dedup": {"status": "see artifacts/dedup_report.md"}}
    card["known_issues"].append({"issue": "build pending", "details": reason})
    return card


def unavailable_card(spec: DatasetSpec, *, rhash16: str, budgets: Mapping, instructions: Mapping,
                     tree_root: str = L.TREE_ROOT) -> dict:
    blocked = L.BLOCKED.get(spec.name)
    status = "blocked" if blocked else "needs_download"
    card = C.base_card(spec, mode="unavailable", status=status, root=tree_root, registry_hash=rhash16,
                       default_budget=budgets, repo_root=REPO_ROOT, instructions=instructions)
    card["physical"] = {"shards": 0, "bytes": 0, "rows": 0, "rows_exact": True, "manifest": None}
    card["provenance"]["builder"] = "none"
    card["known_issues"].append({"issue": status, "details": blocked or
                                 "not on GCS in any form; needs a download + build (user decision: excluded in v1)"})
    card["results"] = {"dedup": {"status": "no data"}, "v2_verify": {"status": "source not built"}}
    return card


# ----------------------------------------------------------------------------- annotate (results after M3/M5/M6)
FAMILY_CODES = {"enrich/cap_web": "cw", "enrich/cap_dense": "cd", "enrich/ret": "rt"}   # others: enrich/<code>


def dedup_summary(name: str, res: Mapping, actions: Sequence[Mapping], *, analysis_uri: str = "",
                  top: int = 5, decision_status: str = "") -> dict:
    """The card's view of the train<->train dedup audit: within-dataset duplicates, the largest overlaps with other
    datasets per level, near-duplicate estimates and the action-table rows naming this dataset."""
    base = {"report": "artifacts/dedup_report.md", "action_table": "artifacts/dedup_action_table.json",
            "analysis": analysis_uri, "generated": res.get("generated")}
    fam = FAMILY_CODES.get(name, name.split("/", 1)[1] if name.startswith("enrich/") else None)
    st = (res.get("datasets") or {}).get(name)
    if st is not None:
        base.update({"hash_lines": ("tree shards" if L.mode_for(name) == "rewritten" and
                                    res.get("rewritten_source") == "tree" else
                                    "build source lines" if L.mode_for(name) == "rewritten" else "original shards"),
                     "rows_analyzed": st["rows"], "record_key_duplicates": st["record_key_dups"],
                     "content_pair_duplicates": st["pair_key_dups"], "distinct_images": st["images"],
                     "distinct_texts": st["texts"]})
        keys = {"pair": name, "undirected_pair": name, "image": name, "text": name}
    elif fam and fam in ((res.get("enrich") or {}).get("families") or {}):
        e = res["enrich"]
        base.update({"hash_lines": "enrich shared physical lines", "family_code": fam,
                     "rows_analyzed": e["families"][fam]["rows"],
                     "record_key_duplicates": e["families"][fam]["record_key_dups"],
                     "corpus_distinct_images": e.get("distinct_images"), "corpus_image_duplicates": e.get("image_dups")})
        keys = {"image": "enrich/*", "text": f"enrich:{fam}"}
    else:
        return {**base, "status": "not in the dedup audit (caption pools and unavailable datasets are out of scope)"}
    overlaps = {}
    for level, key in keys.items():
        rows = []
        for r in (res.get("overlap") or {}).get(level, []):
            if key in (r["a"], r["b"]):
                mine, other = ("a", "b") if r["a"] == key else ("b", "a")
                rows.append({"with": r[other], "count": r["count"], "frac_of_this": r[f"frac_{mine}"],
                             "frac_of_other": r[f"frac_{other}"]})
        if rows:
            overlaps[level] = sorted(rows, key=lambda x: -x["count"])[:top]
    base["overlaps_top"] = overlaps
    near_key = "enrich/*" if st is None else name
    base["near_duplicates"] = [{k: r.get(k) for k in ("a", "b", "side", "a_images", "a_indexed", "b_images",
                                                      "exact_sha_in_perceptual_sets", "a_with_near", "a_frac",
                                                      "b_with_near", "same_question", "status")}
                               for r in res.get("near", []) if near_key in (r["a"], r["b"])]
    if (res.get("near_same_question_union") or {}).get(name):
        base["same_examples_as_other_datasets"] = res["near_same_question_union"][name]
    if st is not None and st.get("dup_structure"):
        base["duplicate_structure"] = st["dup_structure"]
    ids = {name, near_key, f"enrich:{fam}" if fam else name}
    base["actions"] = [{k: a.get(k) for k in ("a", "b", "level", "count", "keep", "drop_from", "rows_to_drop", "rule",
                                              "status", "decision")}
                       for a in actions if a.get("a") in ids or a.get("b") in ids]
    if decision_status:
        for a in base["actions"]:                    # an action that already says how it was applied keeps its status
            if a.get("decision") and not str(a.get("status", "")).startswith("APPLIED"):
                a["status"] = decision_status
        base["decision_status"] = decision_status
    return base


def live_registry_section(spec: DatasetSpec, rhash16: str) -> dict:
    return {"registry_hash": rhash16, "enabled": bool(spec.enabled), "adapter": spec.adapter, "sources": list(spec.sources),
            "rows": int(spec.rows), "rows_exact": bool(spec.rows_exact), "shuffle_buffer": int(spec.shuffle_buffer),
            "neg_primary": spec.neg_primary, "neg_fallback": spec.neg_fallback}


def annotate_card(card: dict, spec: DatasetSpec, *, rhash16: str, res: Mapping | None, actions: Sequence[Mapping],
                  analysis_uri: str, verify: Mapping, lengths: Mapping, budgets: Mapping,
                  decision_status: str = "") -> dict:
    """Refresh the result sections of an existing card in place (identity, physical and cleaning untouched)."""
    card = json.loads(json.dumps(card))
    card["registry"]["live"] = live_registry_section(spec, rhash16)
    results = card.setdefault("results", {})
    if res is not None and card["mode"] != "unavailable":
        results["dedup"] = dedup_summary(spec.name, res, actions, analysis_uri=analysis_uri,
                                         decision_status=decision_status)
    vr = verify.get(spec.name)
    if vr:
        results["v2_verify"] = {**verify_summary(vr), "source": vr.get("_source", "artifacts/v2_verify_partial.jsonl")}
        if vr.get("verdict") == "FAIL":
            results["v2_verify"]["failures"] = vr.get("failures") or vr.get("issues")
    lm = lengths.get(spec.name)
    if lm:
        results["lengths"] = length_summary(lm, budgets.get(spec.geometry) if spec.geometry else None)
    card.setdefault("build", {})["annotated_at"] = C.now_iso()
    return card


# ----------------------------------------------------------------------------- catalog + README
def catalog_entry(card: Mapping) -> dict:
    phys = card.get("physical") or {}
    removed = (card.get("cleaning") or {}).get("removed") or {}

    def rows_of(k):
        v = removed.get(k) or {}
        return v.get("rows", v.get("raw_records"))

    return {"id": card["id"], "category": card["category"], "category_dir": card["category_dir"],
            "mode": card["mode"], "status": card["status"],
            "enabled": ((card["registry"].get("live") or {}).get("enabled", card["registry"].get("enabled"))),
            "card": L.card_uri(card["path"]), "manifest": phys.get("manifest"),
            "build_id": phys.get("build_id") or (L.BUILD_ID if card["mode"] == "rewritten" and phys.get("manifest")
                                                 else None),
            "superseded_builds": [b.get("build_id") for b in card.get("superseded_builds") or []],
            "dedup_skip_rows": ((card.get("cleaning") or {}).get("dedup_skip") or {}).get("rows_skipped"),
            "rows": phys.get("rows"),
            "rows_exact": phys.get("rows_exact"), "records_exact": phys.get("records_exact"),
            "bytes": phys.get("bytes"), "shards": phys.get("shards"),
            "removed": {k: rows_of(k) for k in C.REMOVAL_KINDS} if removed else None,
            "eval_twin": card["registry"].get("eval_twin"), "geometry": card["registry"].get("geometry"),
            "task": card["task"]["modality_sig"], "updated": card["build"].get("created_at")}


PLANNED = [
    {"id": "duplicate drops awaiting the user's decision (read-time drop lists for in-place datasets, rebuilds)",
     "status": "pending user decision", "reason": "artifacts/dedup_report.md / artifacts/dedup_action_table.json"},
    {"id": "MMEB-train uncapped rebuild (MSCOCO_t2i, VisualNews_t2i, MSCOCO_grd at 100K)", "status": "needs_download",
     "reason": "B1 builds were capped at 50K; the raw MMEB-train parquet/zip files are not on GCS"},
    {"id": "M4 image hard-negative shards", "status": "planned (mining)", "reason": "after the 8B teacher mining"},
    {"id": "M6 text-negative side-cars keyed by record_key", "status": "planned (mining)", "reason": "idem"},
]


def build_catalog(cards: Sequence[Mapping], *, rhash16: str, tree_root: str = L.TREE_ROOT) -> dict:
    entries = sorted((catalog_entry(c) for c in cards), key=lambda e: (e["category_dir"], e["id"]))
    modes = collections.Counter(e["mode"] for e in entries)
    return {"schema": L.CATALOG_SCHEMA, "tree_version": L.TREE_VERSION, "tree_root": tree_root,
            "registry_hash": rhash16, "generated": C.now_iso(), "counts": {"datasets": len(entries), "modes": dict(modes)},
            "datasets": entries, "planned": PLANNED}


def readme_text(catalog: Mapping) -> str:
    modes = catalog["counts"]["modes"]
    lines = [
        "# OpenEmbed canonical dataset tree",
        "",
        f"Root `{catalog['tree_root']}`. Version `{catalog['tree_version']}`. Registry hash at generation "
        f"`{catalog['registry_hash']}`. Generated {catalog['generated']} by `src/openembed/datasets_tree/catalog.py`.",
        "",
        "Every dataset the OpenEmbed Stage-1 registry names has exactly one directory here, with a `card.json` that says "
        "what it is, where its bytes are, what was done to them and how it was verified. `CATALOG.json` lists all of "
        "them (plus planned builds).",
        "",
        "## Layout",
        "",
        "```",
        "README.md, CATALOG.json",
        "<category_dir>/<dataset_id>/card.json          identity, mode, physical, cleaning, negatives, registry links, results",
        "<category_dir>/<dataset_id>/manifest.txt       one shard URI per line (tree shards, or frozen originals)",
        "<category_dir>/<dataset_id>/shards/            part-XXXXX-of-YYYYY.tfrecord (rewritten), M2 shard names (relocated)",
        "<category_dir>/<dataset_id>/removed/           contamination.jsonl, duplicates.jsonl, invalid.jsonl (rewritten)",
        "<category_dir>/<dataset_id>/removed/dedup_skip/  skip.jsonl.gz + _summary.json: rows the loader skips at read",
        "                                               time (in place; shard URI + ordinal + record checksum)",
        "<category_dir>/<dataset_id>/index/             per-shard builder index (relocated grounding builds)",
        "<category_dir>/<dataset_id>/_COMPLETE.json     rows, bytes, files with crc32c; written only after verification",
        "<category_dir>/<dataset_id>/vN/                rebuild N: manifest.txt, shards/, removed/, _COMPLETE.json; card.json",
        "                                               (dataset root) names the current build, superseded builds are kept",
        "_hashes/<dataset_id>/<shard>.jsonl.gz          per-record hashes (train<->train dedup audit)",
        "_hashes/_shared/enrich_train_200Mu/            enrich: one physical hash line per image, rows per family",
        "```",
        "",
        "Category directories: " + ", ".join(f"`{v}` ({k})" for k, v in L.CATEGORY_DIRS.items()) + ". The "
        "`dataset_id` is the registry name verbatim, e.g. `qa/mmeb/ChartQA/`.",
        "",
        "## Modes",
        "",
        f"| mode | datasets | meaning |",
        "|---|---:|---|",
        f"| rewritten | {modes.get('rewritten', 0)} | cleaned RecordV2 shards: every adapter transform baked in, contamination "
        "rows and exact duplicates removed (logged in `removed/`), seeded global shuffle, even shards; equivalence gate "
        "against the adapter output; read with adapter `v2native` |",
        f"| relocated | {modes.get('relocated', 0)} | RecordV2 builds copied byte for byte from `v2data/m2/` (crc32c verified); "
        "the original blocklists apply through the card's URI map |",
        f"| in_place | {modes.get('in_place', 0)} | TB-scale corpora read where they are; `manifest.txt` freezes the exact "
        "shard URIs; transforms and blocklists apply at read time; a dataset with decided duplicate drops carries a "
        "read-time skip list in `removed/dedup_skip/` (`cleaning.dedup_skip` on the card) |",
        f"| pool | {modes.get('pool', 0)} | raw caption pools (DataComp/DFN/Penguin), in place; contamination blocklists "
        "complete, disabled until the pilot ablation decides their share |",
        f"| unavailable | {modes.get('unavailable', 0)} | not on GCS (needs a download) or blocked; card only |",
        "",
        "## Contents",
        "",
        "| mode | datasets | enabled in the registry | rows (exact for rewritten/relocated) | bytes | statuses |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for mode in ("rewritten", "relocated", "in_place", "pool", "unavailable"):
        es = [e for e in catalog["datasets"] if e["mode"] == mode]
        if not es:
            continue
        rows = sum(int(e["rows"] or 0) for e in es)
        known = [int(e["bytes"]) for e in es if e.get("bytes")]
        statuses = collections.Counter(e["status"] for e in es)
        lines.append(f"| {mode} | {len(es)} | {sum(1 for e in es if e.get('enabled'))} | {rows:,} | "
                     f"{sum(known) / 1e9:,.1f} GB{'' if len(known) == len(es) else f' ({len(known)} known)'} | "
                     + ", ".join(f"{k} {v}" for k, v in sorted(statuses.items())) + " |")
    skipped = [(e["id"], int(e["dedup_skip_rows"])) for e in catalog["datasets"] if e.get("dedup_skip_rows")]
    if skipped:
        lines += ["", f"Read-time dedup skip lists (train<->train duplicates decided 2026-09-15, originals untouched): "
                      f"{len(skipped)} datasets, {sum(n for _, n in skipped):,} rows skipped; largest: "
                  + ", ".join(f"`{i}` {n:,}" for i, n in sorted(skipped, key=lambda kv: -kv[1])[:5]) + "."]
    waiting = sorted(e["id"] for e in catalog["datasets"] if e["status"] == "waiting_contamination_scan")
    lines += [
        "",
        ("Waiting for a contamination scan (kept disabled): " + ", ".join(f"`{w}`" for w in waiting) + "."
         if waiting else "No dataset is waiting for a contamination scan."),
        "",
        "Instructions are never stored in records: `instruction` is empty and the registry's `instruction_key` / "
        "`target_instruction_key` resolve at read time. Cards carry keys only.",
        "",
        "## card.json (schema `wemm_dataset_card_v1`)",
        "",
        "- `id, category, category_dir, path, task{wemm_type, modality_sig, task_subtype}, description, upstream{name, license}, provenance`",
        "- `mode, status` (ready | waiting_contamination_scan | needs_download | blocked | building | retired)",
        "- `physical{shards, bytes, rows, rows_exact, manifest, ...}`",
        "- `cleaning{transforms[], removed{contamination{rows, by_eval_task}, duplicates_within, duplicates_cross_dataset, invalid}}`",
        "- `negatives{primary, fallback, k_train_text, k_train_image, stored_fields, per_row{mean, max}}`",
        "- `registry{enabled, eval_twin, instruction_key, target_instruction_key, geometry, visual_budget_tokens, target_share, ...}`",
        "- `contamination{gate: applied_at_build | relocated | source_blocklist | none, blocklist{...}}`",
        "- `results{equivalence, v2_verify, lengths, contamination, dedup}`, `known_issues[]`, `build{build_id, seed, code_hash, created_at}`",
        "",
        "## How to add or rebuild a dataset",
        "",
        "1. Add or change the registry spec (`configs/openembed/stage1_registry.py`) and assign its mode in "
        "`src/openembed/datasets_tree/layout.py`.",
        "2. Contamination: full scan with `scripts/run_contamination_scan.sh` (complete `_summary.json` required).",
        "3. Rewritten: `JOB=<name> WORKER=<k> bash scripts/run_datasets_tree.sh launch openembed.datasets_tree.build all "
        "--datasets <id> --registry-snapshot <snapshot>` (plan -> stage A/B -> gate -> removal logs, manifest, "
        "`_COMPLETE.json`, card). A rebuild needs a new `build_id`: shards, manifests, removal logs and "
        "`_COMPLETE.json` are write-once. An approved cross-dataset drop is a `cross_drop/<slug>.json` decision "
        "file in the build state, applied and logged by the build. A rebuild is `--build-id vN` (objects under "
        "`<dataset_id>/vN/`, the same seed and shard count, a record-by-record comparison with the superseded build in "
        "the gate; `--keyed-blocklist-from vM` removes what a scan of build vM's tree shards blocked); then set the "
        "registry's `TREE_BUILD_IDS` and `TREE_REWRITTEN_ROWS`.",
        "4. In place / pool: `python3 -m openembed.datasets_tree.catalog cards --datasets <id>`.",
        "5. `python3 -m openembed.datasets_tree.catalog catalog` refreshes CATALOG.json and this README; "
        "`python3 experiments/build_data_page.py` refreshes the data page.",
        "",
        "Nothing under this tree is ever deleted by the pipelines; deletions of legacy directories are listed in "
        "`artifacts/datasets_legacy_cleanup.md` and need the user's confirmation.",
        "",
    ]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("cards")
    c.add_argument("--modes", nargs="*", default=["in_place", "pool", "unavailable"])  # + "rewritten": pending cards
    c.add_argument("--datasets", nargs="*", default=None)
    c.add_argument("--tree-root", default=L.TREE_ROOT)
    c.add_argument("--threads", type=int, default=8)
    c.add_argument("--dry-run", action="store_true")
    c.add_argument("--pending-reason", default="")
    c.add_argument("--build-id", default=L.BUILD_ID, help="in_place re-freeze: vN writes <ds>/vN/manifest.txt")
    c.add_argument("--rebuild-reason", default="", help="why the frozen shard list changed")
    c.add_argument("--superseded-objects", default="kept (no deletes); never read by the registry or the loader",
                   help="what happened to the superseded builds' objects (recorded on every superseded entry)")
    k = sub.add_parser("catalog")
    k.add_argument("--tree-root", default=L.TREE_ROOT)
    k.add_argument("--dry-run", action="store_true")
    n = sub.add_parser("annotate", help="refresh results.{dedup,v2_verify,lengths} + registry.live of existing cards")
    n.add_argument("--tree-root", default=L.TREE_ROOT)
    n.add_argument("--dedup-analysis", default="", help="analysis JSON (GCS or local)")
    n.add_argument("--extra-analysis", nargs="*", default=[], help="focused analyses merged like the report does")
    n.add_argument("--actions", default=os.path.join(REPO_ROOT, "artifacts", "dedup_action_table.json"))
    n.add_argument("--verify-jsonl", nargs="*", default=[],
                   help="v2_verify partial files, later ones win (label=path records label as the source)")
    n.add_argument("--datasets", nargs="*", default=None)
    n.add_argument("--threads", type=int, default=8)
    n.add_argument("--decision-status", default="",
                   help="status shown on the cards for every dedup decision item (e.g. 'pending user review')")
    n.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    specs, inst = load_registry()
    rhash16 = registry_hash(specs, inst)[:16]
    lengths, budgets = load_lengths()

    def log(msg):
        print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)

    if args.cmd == "cards":
        verify = load_verify()
        todo = [s for s in specs if L.mode_for(s.name) in args.modes and (args.datasets is None or s.name in args.datasets)]

        def one(spec):
            mode = L.mode_for(spec.name)
            if not spec.enabled:                        # a retired dataset's card is the record of what was deleted
                existing = G.read_json(L.card_uri(L.dataset_dir(spec.name, spec.category, args.tree_root)))
                if existing is not None and existing.get("status") == "retired":
                    return spec.name, "retired", "retired card kept (its objects are gone)"
            if mode == "rewritten":
                existing = G.read_json(L.card_uri(L.dataset_dir(spec.name, spec.category, args.tree_root)))
                if existing is not None and existing.get("mode") == "rewritten" and \
                        existing.get("status") in ("ready", "waiting_contamination_scan"):
                    return spec.name, existing["status"], "built card kept"
                reason = L.PENDING_NOTES.get(spec.name, "") or args.pending_reason or "waiting for its build"
                if spec.name in L.PENDING_NOTES and args.pending_reason:
                    reason = f"{reason} {args.pending_reason}"
                card, man = pending_card(spec, rhash16=rhash16, budgets=budgets, instructions=inst, verify=verify,
                                         lengths=lengths, reason=reason, tree_root=args.tree_root), None
            elif mode == "unavailable":
                card, man = unavailable_card(spec, rhash16=rhash16, budgets=budgets, instructions=inst,
                                             tree_root=args.tree_root), None
            else:
                card, man = inplace_card(spec, mode=mode, rhash16=rhash16, budgets=budgets, verify=verify,
                                         lengths=lengths, instructions=inst, tree_root=args.tree_root,
                                         build_id=getattr(args, "build_id", L.BUILD_ID),
                                         rebuild_reason=getattr(args, "rebuild_reason", ""),
                                         superseded_objects=getattr(args, "superseded_objects",
                                                                    "kept (no deletes); never read by the registry or the loader"))
            problems = C.card_problems(card, instructions=inst, spec=spec)
            if problems:
                raise RuntimeError(f"{spec.name}: {problems}")
            if args.dry_run:
                return spec.name, card["status"], "dry-run"
            state = write_manifest(card["physical"]["manifest"], man) if man else "-"
            G.write_json(L.card_uri(card["path"]), card, overwrite=True)
            return spec.name, card["status"], state

        with cf.ThreadPoolExecutor(max_workers=args.threads) as ex:
            for name, status, state in ex.map(one, todo):
                log(f"[card] {name}: {status}, manifest {state}")
        return 0
    if args.cmd == "catalog":
        uris = [L.card_uri(L.dataset_dir(s.name, s.category, args.tree_root)) for s in specs]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            got = list(ex.map(G.read_json, uris))
        missing = [s.name for s, c in zip(specs, got) if c is None]
        cards = [c for c in got if c is not None]
        for s, card in zip(specs, got):
            if card is not None:
                p = C.card_problems(card, instructions=inst, spec=s)
                if p:
                    raise RuntimeError(f"{s.name}: card problems {p}")
        cat = build_catalog(cards, rhash16=rhash16, tree_root=args.tree_root)
        cat["missing_cards"] = missing
        if args.dry_run:
            print(json.dumps(cat["counts"]), missing)
            return 0
        G.write_json(f"{args.tree_root}/CATALOG.json", cat, overwrite=True)
        G.write_text(f"{args.tree_root}/README.md", readme_text(cat), overwrite=True)
        log(f"[catalog] {len(cards)} cards, missing {len(missing)}: {missing}")
        return 0
    if args.cmd == "annotate":
        from openembed.datasets_tree import dedup_analysis as DA
        res = DA.load_analysis(args.dedup_analysis, args.extra_analysis) if args.dedup_analysis else None
        actions = json.load(open(args.actions)) if res is not None and os.path.exists(args.actions) else []
        verify = {}
        for item in args.verify_jsonl:
            label, path = item.split("=", 1) if "=" in item else (item, item)
            for name, r in load_verify(path).items():
                if r.get("verified_at", "") >= verify.get(name, {}).get("verified_at", ""):
                    verify[name] = {**r, "_source": label}         # the latest verification wins
        todo = [s for s in specs if args.datasets is None or s.name in args.datasets]

        def annotate(spec):
            uri = L.card_uri(L.dataset_dir(spec.name, spec.category, args.tree_root))
            card = G.read_json(uri)
            if card is None:
                return spec.name, "no card"
            new = annotate_card(card, spec, rhash16=rhash16, res=res, actions=actions,
                                analysis_uri=args.dedup_analysis, verify=verify, lengths=lengths, budgets=budgets,
                                decision_status=args.decision_status)
            problems = C.card_problems(new, instructions=inst, spec=spec)
            if problems:
                raise RuntimeError(f"{spec.name}: {problems}")
            if not args.dry_run:
                G.write_json(uri, new, overwrite=True)
            got = new["results"]
            return spec.name, (f"dedup={'yes' if 'rows_analyzed' in got.get('dedup', {}) else 'no'} "
                               f"v2_verify={got.get('v2_verify', {}).get('verdict', '-')} "
                               f"lengths={'yes' if got.get('lengths', {}).get('records') else 'no'}")

        with cf.ThreadPoolExecutor(max_workers=args.threads) as ex:
            for name, state in ex.map(annotate, todo):
                log(f"[annotate] {name}: {state}")
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
