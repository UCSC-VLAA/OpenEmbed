"""Relocate the M2 grounding builds (``$B/v2data/m2/<key>/``) into the tree, byte for byte, and verify.

For each of grd/refexp_crop, grd/oi_crop, grd/refexp_matching:

1. Read the build's ``manifest.txt`` and ``_COMPLETE.json`` (files with rows and bytes).
2. Server-side copy every manifest shard to ``<tree>/grounding/grd/<key>/shards/<basename>`` and its per-shard
   builder index ``<stem>.index.jsonl`` to ``.../index/`` (write-once; an existing identical object is kept).
3. Verify: object count, size and crc32c of every copied object equal the original; rows per shard from
   ``_COMPLETE.json`` equal the index line counts, and the totals equal the registry's exact rows.
4. Write the tree ``manifest.txt`` (same order), ``_COMPLETE.json`` (with the relocation URI map) and card.json
   (gate ``relocated``: the original per-shard blocklists apply through the verified URI map).

The originals are NOT deleted (they are listed in the legacy cleanup proposal).

    PYTHONPATH=src python3 -m openembed.datasets_tree.relocate --datasets grd/refexp_matching
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import sys
import time

from openembed.datasets_tree import cards as C
from openembed.datasets_tree import catalog as K
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L
from openembed.registry import load_registry, registry_hash

M2_ROOT = f"{L.V2DATA}/m2"
KEYS = {"grd/refexp_crop": "refexp_crop", "grd/oi_crop": "oi_crop", "grd/refexp_matching": "refexp_matching"}


def _copy_verified(src: str, dest: str, want: dict, existing: dict) -> str:
    got = existing.get(dest) if G.is_gs(dest) else (G.describe(dest) if os.path.exists(dest) else None)
    if got is None:
        r = G.copy_object(src, dest)
        if r.returncode != 0:
            raise RuntimeError(f"copy {src} -> {dest}: {r.stderr.strip()[-300:]}")
        got = G.describe(dest)
        state = "copied"
    else:
        state = "exists"
    if got["size"] != want["size"] or got["crc32c"] != want["crc32c"]:
        raise RuntimeError(f"{dest}: size/crc32c {got} != original {want}")
    return state


def relocate(dataset_id: str, *, tree_root: str = L.TREE_ROOT, m2_root: str = M2_ROOT, threads: int = 32,
             log=print, spec=None, contam_root: str = K.CONTAM_ROOT) -> dict:
    specs, inst = load_registry()
    spec = spec or next(s for s in specs if s.name == dataset_id)
    rhash16 = registry_hash(specs, inst)[:16]
    key = KEYS[dataset_id]
    src_dir = f"{m2_root}/{key}"
    ds_dir = L.dataset_dir(dataset_id, spec.category, tree_root)
    manifest = K.manifest_uris(G.read_text(f"{src_dir}/manifest.txt") or "")
    complete_src = G.read_json(f"{src_dir}/_COMPLETE.json")
    if not manifest or complete_src is None:
        raise RuntimeError(f"{dataset_id}: missing manifest or _COMPLETE.json under {src_dir}")
    if complete_src.get("dataset_id") != dataset_id:
        raise RuntimeError(f"{src_dir}/_COMPLETE.json is for {complete_src.get('dataset_id')}")
    files = {f["uri"]: f for f in complete_src["files"]}
    if sorted(files) != sorted(manifest):
        raise RuntimeError(f"{dataset_id}: manifest and _COMPLETE.json files differ")
    originals = G.describe_many(f"{src_dir}/*")
    jobs = []
    uri_map = {}
    for u in manifest:
        base = u.rsplit("/", 1)[-1]
        stem = base[:-len(".tfrecord")]
        idx = f"{src_dir}/{stem}.index.jsonl"
        dest = f"{L.shards_dir(ds_dir)}/{base}"
        uri_map[dest] = u
        jobs.append((u, dest, originals[u]))
        if idx in originals:
            jobs.append((idx, f"{ds_dir}/index/{stem}.index.jsonl", originals[idx]))
    t0 = time.time()
    states = []
    existing = {**G.describe_many(f"{L.shards_dir(ds_dir)}/*"), **G.describe_many(f"{ds_dir}/index/*")}
    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        for n, st in enumerate(ex.map(lambda j: _copy_verified(*j, existing), jobs), 1):
            states.append(st)
            if n % 100 == 0:
                log(f"[relocate] {dataset_id}: {n}/{len(jobs)} objects")
    copied = sum(1 for s in states if s == "copied")
    # rows: _COMPLETE rows per file == index line counts; totals == registry exact rows
    def idx_rows(u):
        stem = u.rsplit("/", 1)[-1][:-len(".tfrecord")]
        text = G.read_text(f"{src_dir}/{stem}.index.jsonl") or ""
        return sum(1 for ln in text.splitlines() if ln.strip())

    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        index_rows = dict(zip(manifest, ex.map(idx_rows, manifest)))
    bad_rows = {u: (files[u]["rows"], index_rows[u]) for u in manifest if files[u]["rows"] != index_rows[u]}
    rows = sum(f["rows"] for f in files.values())
    verified = {"objects": len(jobs), "copied_now": copied, "already_present": len(jobs) - copied,
                "size_crc32c_equal": True, "rows_complete": rows, "rows_index_lines": sum(index_rows.values()),
                "rows_registry": spec.rows, "rows_mismatch_shards": bad_rows,
                "passed": not bad_rows and rows == spec.rows == sum(index_rows.values())}
    if not verified["passed"]:
        raise RuntimeError(f"{dataset_id}: relocation verification failed: {verified}")
    tree_manifest = "".join(f"{L.shards_dir(ds_dir)}/{u.rsplit('/', 1)[-1]}\n" for u in manifest)
    man_uri = L.manifest_uri(ds_dir)
    old = G.read_text(man_uri)
    if old is None:
        G.write_text(man_uri, tree_manifest)
    elif old != tree_manifest:
        raise RuntimeError(f"{man_uri} exists with different content")
    total_bytes = sum(originals[u]["size"] for u in manifest)
    comp = {"schema": L.COMPLETE_SCHEMA, "dataset_id": dataset_id, "mode": "relocated", "rows": rows,
            "bytes": total_bytes, "shards": len(manifest), "manifest": man_uri,
            "files": [{"uri": f"{L.shards_dir(ds_dir)}/{u.rsplit('/', 1)[-1]}", "rows": files[u]["rows"],
                       "bytes": originals[u]["size"], "crc32c": originals[u]["crc32c"], "relocated_from": u}
                      for u in manifest],
            "source_complete": f"{src_dir}/_COMPLETE.json", "verification": verified, "finished": C.now_iso()}
    comp_uri = L.complete_uri(ds_dir)
    if G.read_text(comp_uri) is None:
        G.write_json(comp_uri, comp)
    summary, sha = K.contamination_summary(dataset_id, contam_root)
    contam = K.contamination_section(summary, sha, contam_root)
    contam["gate"] = "relocated"
    contam["uri_map"] = uri_map
    contam["note"] = ("the original per-shard blocklists apply through uri_map (tree shard -> original M2 shard); "
                      "objects are byte-identical (size + crc32c verified), so record checksums still match")
    lengths, budgets = K.load_lengths()
    verify = K.load_verify()
    card = C.base_card(spec, mode="relocated", status="ready", root=tree_root, registry_hash=rhash16,
                       default_budget=budgets, repo_root=K.REPO_ROOT, instructions=inst)
    card["provenance"].update({"builder": "src/openembed/builders/grounding_crops.py (M2)", "relocated_from": src_dir,
                               "plan_root": complete_src.get("plan_root"), "source": complete_src.get("source"),
                               "source_counts": complete_src.get("source_counts"),
                               "builder_config": complete_src.get("config"),
                               "audit": "artifacts/grounding_crops_sample_audit.md"})
    sizes = [originals[u]["size"] for u in manifest]
    card["physical"] = {"shards": len(manifest), "bytes": total_bytes, "rows": rows, "rows_exact": True,
                        "manifest": man_uri, "complete": comp_uri,
                        "shard_bytes": {"min": min(sizes), "max": max(sizes), "mean": round(total_bytes / len(sizes))},
                        "note": "M2 shard sizes (~0.5-1 GB) and names kept: byte-identical relocation"}
    card["cleaning"] = {"transforms": ["[at build, M2] grounding_crops builder: see provenance.builder_config and "
                                       "the builder audit"] + C.transforms_for(spec, applied="at_read_time",
                                                                                instructions=inst),
                        "removed": {"contamination": {"rows": (summary or {}).get("totals", {}).get("blocked"),
                                                      "applied": "at read time (relocated gate)"},
                                    "duplicates_within": {"rows": 0, "note": "the M2 builder deduplicated images "
                                                                             "across the twice-stored v3 sources"},
                                    "duplicates_cross_dataset": {"status": "pending coordinator decision"},
                                    "invalid": {"rows": 0, "builder_stats": complete_src.get("stats", {}).get("drops")}}}
    card["contamination"] = contam
    card["results"] = {"relocation": verified, "v2_verify": K.verify_summary(verify.get(dataset_id)),
                       "lengths": K.length_summary(lengths.get(dataset_id), budgets.get(spec.geometry)),
                       "contamination": contam.get("blocklist"), "dedup": {"status": "pending (M3)"},
                       "builder_stats": complete_src.get("stats")}
    problems = C.card_problems(card, instructions=inst, spec=spec)
    if problems:
        raise RuntimeError(f"{dataset_id}: card problems {problems}")
    G.write_json(L.card_uri(ds_dir), card, overwrite=True)
    log(f"[relocate] {dataset_id}: {len(manifest)} shards, {rows} rows, {total_bytes / 1e9:.1f} GB, "
        f"{copied} copied now, verified in {time.time() - t0:.0f}s")
    return verified


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--datasets", nargs="+", default=list(KEYS))
    ap.add_argument("--tree-root", default=L.TREE_ROOT)
    ap.add_argument("--threads", type=int, default=32)
    args = ap.parse_args(argv)
    for ds in args.datasets:
        relocate(ds, tree_root=args.tree_root, threads=args.threads,
                 log=lambda m: print(f"{time.strftime('%H:%M:%S')} {m}", flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
