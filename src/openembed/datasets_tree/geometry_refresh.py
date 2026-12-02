"""Geometry refresh after a registry switch (data-curation milestone M6).

    PYTHONPATH=src python3 -m openembed.datasets_tree.geometry_refresh [--dry-run]

Re-derives the Stage-1 geometry table from the current length measurements (``tools/measure_lengths.py``
``geometry_tables``: bootstrap p99 capacities grown until synthetic steps of every member's measured rows ship all R
rows through the real packer), then applies the MINIMAL-CHANGE rule: a shipped geometry whose shape still packs every
member (``validate_geometry`` fill 1.0) is kept byte for byte (no new compile shape for the TPU jobs); a geometry
whose shipped shape drops rows takes the re-derived shape; a geometry without a shipped shape takes the re-derived
one. Writes, for the resulting (shipped) shapes:

* ``configs/openembed/geometries_stage1.py`` (``measure_lengths.write_geometry_config``),
* the ``geometries`` section of the length measurements (``wemm_length_measurements.json``) (datasets and compact rows untouched),
* the length tables, ``wemm_length_tables.md`` (``measure_lengths.render_markdown`` + a refresh section with every decision).

The packer test ``tests/test_packer.py::test_generated_geometries_hold_512_rows_of_measured_rows`` is the gate
after a refresh.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from typing import Mapping

from openembed.geometry import Geometry
from openembed.registry import load_registry_module, registry_hash
from openembed.tools import measure_lengths as M

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CONFIG = os.path.join(REPO_ROOT, "configs", "openembed", "geometries_stage1.py")
MEASUREMENTS = os.path.join(REPO_ROOT, "artifacts", "wemm_length_measurements.json")
TABLES_MD = os.path.join(REPO_ROOT, "artifacts", "wemm_length_tables.md")
REGISTRY = os.path.join(REPO_ROOT, "configs", "openembed", "stage1_registry.py")


def load_shipped(path: str = CONFIG) -> dict[str, dict[str, dict]]:
    """{geometry_id: {budget: geometry json}} of the shipped config (its TABLES, every budget)."""
    spec = importlib.util.spec_from_file_location("_wemm_geometries_shipped", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return {gid: {str(b): dict(t) for b, t in per.items()} for gid, per in mod.TABLES.items()}


def _norm(g: Mapping) -> dict:
    d = {k: v for k, v in g.items() if k != "max_pixels"}
    d["vision_buckets"] = [list(e) for e in d.get("vision_buckets", [])]
    return d


def same_shape(a: Mapping, b: Mapping) -> bool:
    return _norm(a) == _norm(b)


def evaluate_shape(derived: Mapping, shape: Mapping, members: Mapping[str, dict], budget: int, *,
                   n_hosts: int) -> tuple[dict, dict]:
    """A table entry for ``shape`` (validation through the real packer + memory estimate), reusing the member
    statistics of the re-derived entry."""
    geo = Geometry.from_json(shape)
    worst = M.validate_geometry(geo, members, budget, n_hosts=n_hosts)
    sigs = {res.get("modality_sig", "") for res in members.values()}
    it_to_i = bool(sigs & {"it>i", "i>i", "it>it"})
    image_negs = any((res.get("k_train") or [0, 0])[1] > 0 for res in members.values())
    mem = M.memory_fit(geo, it_to_i=it_to_i, image_negatives=image_negs)
    for k in ("vit_fwd_s_per_chip_p99", "vit_p99_dataset"):
        mem[k] = (derived.get("memory") or {}).get(k)
    entry = dict(derived)
    entry.update(geometry=geo.to_json(), problems=geo.problems(), tokens_host=geo.tokens, memory=mem,
                 validation={"min_fill": worst["fill"], "growth_rounds": 0, "grown": {},
                             "worst_dataset": worst.get("dataset"),
                             "max_images_spilled_bootstrap": worst.get("spilled_bootstrap"),
                             "max_images_spilled_uniform_median_step": worst.get("spilled_median")})
    return entry, worst


def refresh(results: Mapping[str, dict], meta: Mapping, module, shipped: Mapping[str, Mapping[str, dict]],
            log=print) -> tuple[dict, list[dict]]:
    derived = M.geometry_tables(module, results, rows=meta["rows"], n_shards=meta["n_shards"],
                                n_hosts=meta.get("n_hosts", 8))
    final: dict[str, dict] = {}
    decisions: list[dict] = []
    for gid, per in derived.items():
        members = {n: r for n, r in results.items() if r.get("geometry") == gid and "error" not in r}
        final[gid] = {}
        for b, t in per.items():
            old = (shipped.get(gid) or {}).get(b)
            if not t:
                final[gid][b] = t
                continue
            d = {"geometry": gid, "budget": int(b), "members": len(members)}
            if old is None:
                final[gid][b] = t
                d.update(decision="new", reason="no shipped shape")
            elif same_shape(old, t["geometry"]):
                final[gid][b] = t
                d.update(decision="unchanged", reason="re-derived shape equals the shipped shape")
            else:
                entry, worst = evaluate_shape(t, old, members, int(b), n_hosts=meta.get("n_hosts", 8))
                if worst["fill"] >= 1.0:
                    final[gid][b] = entry
                    d.update(decision="kept", reason="shipped shape still packs every member (fill 1.0); "
                             "re-derived shape differs", derived_shape=_norm(t["geometry"]))
                else:
                    final[gid][b] = t
                    d.update(decision="replaced", reason=f"shipped shape fills {worst['fill']:.4f} for "
                             f"{worst.get('dataset')} ({worst.get('kind')} step)", shipped_shape=_norm(old),
                             shipped_worst={k: worst.get(k) for k in ("fill", "dataset", "kind", "dropped")})
            g, m = final[gid][b]["geometry"], final[gid][b]["memory"]
            d.update(shape=_norm(g), tokens_per_chip=m.get("tokens_per_chip"), hbm_gib_xla=m.get("hbm_gib_xla"),
                     hbm_gib_flash=m.get("hbm_gib_flash"), hbm_gib_rule_of_thumb=m.get("hbm_gib_rule_of_thumb"),
                     attention=m.get("attention"), micro_batches=m.get("micro_batches"),
                     rows_per_host_one_step=m.get("rows_per_host_one_step"),
                     min_fill=(final[gid][b].get("validation") or {}).get("min_fill"))
            decisions.append(d)
            log(f"[geometry] {gid}@{b}: {d['decision']} ({d['reason']}); {m.get('tokens_per_chip', 0):,.0f} tok/chip, "
                f"{m.get('attention')}, micro-batches {m.get('micro_batches')}")
    return final, decisions


def refresh_markdown(decisions: list[dict], when: str) -> str:
    L = ["", f"### Geometry refresh ({when}, `src/openembed/datasets_tree/geometry_refresh.py`)", "",
         "Minimal-change rule: a shipped shape that still packs every member's measured rows through the real packer "
         "is kept; a shape that drops rows takes the re-derived shape. The table above lists the SHIPPED shapes.", "",
         "| geometry | budget | members | decision | reason | L x n_bins | tokens/chip | max_docs | C | slots | "
         "HBM GiB XLA / flash (rule) | attention | micro-batches |",
         "|---|---:|---:|---|---|---|---:|---:|---:|---|---|---|---:|"]
    for d in decisions:
        s = d["shape"]
        slots = "/".join(f"{p}:{n}" for p, n in s.get("vision_buckets", [])) or "-"
        L.append(f"| {d['geometry']} | {d['budget']} | {d['members']} | **{d['decision']}** | {d['reason']} | "
                 f"{s['bin_len']} x {s['n_bins']} | {d['tokens_per_chip']:,.0f} | {s['max_docs']} | {s['cols']} | {slots} | "
                 f"{d['hbm_gib_xla']} / {d['hbm_gib_flash']} ({d['hbm_gib_rule_of_thumb']}) | {d['attention']} | "
                 f"{d['micro_batches']} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--measurements", default=MEASUREMENTS)
    ap.add_argument("--config", default=CONFIG)
    ap.add_argument("--markdown", default=TABLES_MD)
    ap.add_argument("--registry", default=REGISTRY)
    ap.add_argument("--decisions-out", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    module = load_registry_module(args.registry)
    rh = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    results, meta = M.load_measurements(args.measurements)
    by_name = {s.name: s for s in module.REGISTRY}
    for name, r in results.items():                       # geometry map from the CURRENT registry
        spec = by_name.get(name)
        if spec is not None and "error" not in r:
            r["geometry"] = spec.geometry
            if not spec.enabled:
                print(f"[geometry] note: {name} is measured but disabled (still sizes its geometry)")
    missing = sorted(s.name for s in module.REGISTRY if s.enabled and s.name not in results)
    if missing:
        raise SystemExit(f"enabled datasets without measurements: {missing} (measure_lengths --datasets ... "
                         "--merge-json first)")
    meta = dict(meta, registry_hash=rh)
    final, decisions = refresh(results, meta, module, load_shipped(args.config))
    when = time.strftime("%Y-%m-%d %H:%M %Z")
    if args.decisions_out:
        with open(args.decisions_out, "w") as fh:
            json.dump(decisions, fh, indent=1)
    if args.dry_run:
        return 0
    blob = json.load(open(args.measurements))
    blob["geometries"] = final
    blob["meta"] = dict(blob.get("meta", {}), registry_hash=rh,
                        geometry_refresh={"at": when, "decisions": decisions})
    with open(args.measurements, "w") as fh:
        json.dump(blob, fh, indent=1, sort_keys=True)
    M.write_geometry_config(args.config, final, meta)
    with open(args.markdown, "w") as fh:
        fh.write(M.render_markdown(results, final, meta) + refresh_markdown(decisions, when))
    print(f"[geometry] wrote {args.config}, {args.measurements} (geometries), {args.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
