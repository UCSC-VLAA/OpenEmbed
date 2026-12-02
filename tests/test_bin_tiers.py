"""Bin tiers (2026-09-23): "<family>__b<n_bins>" = a geometry with another bin count and nothing else changed.

What must hold for a tier to be safe:
* it differs from its family ONLY in geometry_id and n_bins -- same rows, cols, document slots, vision buckets, image
  budget, bin length -- so it never changes a row, a column or a negative (fewer bins remove padding; the few tiers
  with more bins exist so a dataset's tail step does not ship fewer than 512 rows);
* every dataset the registry puts on a tier finds that tier in the geometry table;
* the micro-batches the launcher gives a tier keep its per-chip micro-batch no larger than its family's MEASURED one
  (bins per chip / n_micro <= family's), and divide its bins per chip (no dead padding bins). A tier missing from the
  launcher's map runs single-pass: that is only allowed when all its bins fit in one of the family's micro-batches.
"""
import dataclasses
import os
import re
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import registry as R  # noqa: E402
from openembed.geometry import Geometry, GeometryError, check_registry_geometries, load_geometry_table  # noqa: E402

GEOS_PATH = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
REG_PATH = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
LAUNCHER = os.path.join(REPO, "scripts", "train_multihost.sh")


def launcher_micro_batches() -> dict[str, int]:
    text = open(LAUNCHER).read()
    m = re.search(r'^MICRO_BATCHES_BY_GEOMETRY=\$\{MICRO_BATCHES_BY_GEOMETRY:-"([^"]*)"\}', text, re.M)
    assert m, "MICRO_BATCHES_BY_GEOMETRY default not found in the launcher"
    return {k: int(v) for k, v in (item.split(":") for item in m.group(1).split(",") if item)}


def test_tier_id_helpers():
    assert R.geometry_family("it2i_large__b300") == "it2i_large"
    assert R.geometry_family("it2t_s__b16") == "it2t_s"
    assert R.geometry_family("t2i_doc__b108") == "t2i_doc"
    assert R.tier_bins("t2i_doc__b108") == 108 and R.tier_bins("t2i_doc") is None
    for gid in ("it2i_large", "t2t_s"):
        assert R.geometry_family(gid) == gid and R.is_geometry_id(gid)
    for bad in ("nope__b12", "it2i_large__b", "it2i_large__bx", "it2i_large_b300", "", None, 3):
        assert not R.is_geometry_id(bad), bad
    assert R.geometry_sigs("it2i_large__b300") == R.GEOMETRY_SIGS["it2i_large"]


def test_tier_id_must_name_its_bin_count():
    fam = Geometry("t2t", rows=8, cols=32, n_bins=8, bin_len=128, max_docs=40, image_max_tokens=64, n_shards=2,
                   max_text_tokens=64).validate()
    dataclasses.replace(fam, geometry_id="t2t__b4", n_bins=4).validate()
    with pytest.raises(GeometryError, match="names its n_bins"):
        dataclasses.replace(fam, geometry_id="t2t__b4", n_bins=6).validate()


def test_config_tiers_differ_from_their_family_only_in_bins():
    table = load_geometry_table(GEOS_PATH)
    import importlib.util
    spec = importlib.util.spec_from_file_location("geos_cfg", GEOS_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for tid in mod.BIN_TIERS:
        t, fam = table[tid], table[R.geometry_family(tid)]
        assert t.n_bins == R.tier_bins(tid) != fam.n_bins, tid
        assert dataclasses.replace(t, geometry_id=fam.geometry_id, n_bins=fam.n_bins) == fam, tid


def test_registry_tiers_exist_and_keep_their_family():
    reg = R.load_registry_module(REG_PATH)
    table = load_geometry_table(GEOS_PATH)
    check_registry_geometries(reg.REGISTRY, table)                        # every enabled dataset has a shape
    by = {s.name: s for s in reg.REGISTRY}
    for name, n_bins in reg.BIN_TIER.items():
        s = by[name]
        assert s.enabled, name
        assert R.tier_bins(s.geometry) == n_bins, (name, s.geometry)
        fam = R.geometry_family(s.geometry)
        want = reg.SMALL_TIER.get(name) or fam                            # the tier sits on the geometry it had
        assert fam == want, (name, s.geometry, want)
        assert s.modality_sig in R.GEOMETRY_SIGS[fam]


def test_tier_micro_batches_stay_within_the_family_measured_micro_batch():
    table = load_geometry_table(GEOS_PATH)
    reg = R.load_registry_module(REG_PATH)
    mb = launcher_micro_batches()
    import importlib.util
    spec = importlib.util.spec_from_file_location("geos_cfg_hbm", GEOS_PATH)
    cfg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cfg)
    signed = getattr(cfg, "HBM_SIGNED_OFF", {})
    used = {s.geometry for s in reg.REGISTRY if s.enabled}
    for gid in sorted(used):
        fam_id = R.geometry_family(gid)
        if fam_id == gid:
            continue
        g, fam = table[gid], table[fam_id]
        S = g.n_shards
        fam_bpc = fam.n_bins // S
        fam_nm = mb.get(fam_id, 1)
        fam_per_micro = (fam_bpc + (-fam_bpc) % fam_nm) // fam_nm
        nm = mb.get(gid, 1)
        bpc = g.n_bins // S
        assert bpc % nm == 0, f"{gid}: {bpc} bins/chip not divisible by {nm} micro-batches (dead padding bins)"
        if bpc // nm > fam_per_micro:                          # allowed only with a measured sign-off for THIS setting
            assert signed.get(gid, (None,))[0] == nm, (f"{gid}: micro-batch {bpc // nm} bins/chip > {fam_id}'s measured "
                                                      f"{fam_per_micro} and no HBM_SIGNED_OFF entry for {nm} micro-batches")


# --------------------------------------------------------------------------- the measured evidence
EVIDENCE = os.path.join(REPO, "artifacts", "wemm_tier_check_2026-09-23.json")


def _evidence():
    import json
    if not os.path.exists(EVIDENCE):
        pytest.skip("tier_check evidence not present")
    return json.load(open(EVIDENCE))["datasets"]


def test_every_dataset_has_at_least_its_measured_minimum_bins():
    """tools/tier_check.py replayed the real loader on every dataset (2 host indices x 40 steps): the smallest bin count
    that shipped 512 rows on every step. No dataset's geometry may sit below that (the tail margin is on top)."""
    ev = _evidence()
    reg = R.load_registry_module(REG_PATH)
    table = load_geometry_table(GEOS_PATH)
    enabled = [s for s in reg.REGISTRY if s.enabled]
    assert {s.name for s in enabled} <= set(ev), sorted({s.name for s in enabled} - set(ev))
    for s in enabled:
        need = max(h["min_feasible"] for h in ev[s.name]["hosts"].values())
        assert table[s.geometry].n_bins >= need, (s.name, s.geometry, need)


def test_measured_docs_cols_and_vision_slots_fit_the_geometry():
    """Host-level maxima the loader produced must fit the geometry's non-bin capacity. Vision slots are checked
    cumulatively from the largest bucket down: an image spills into a larger bucket when its own is full, never into
    a smaller one, so what binds is every suffix of buckets."""
    ev = _evidence()
    reg = R.load_registry_module(REG_PATH)
    table = load_geometry_table(GEOS_PATH)
    for s in (s for s in reg.REGISTRY if s.enabled):
        g = table[s.geometry]
        for hi, h in ev[s.name]["hosts"].items():
            assert h["docs"]["max"] <= g.max_docs and h["cols"]["max"] <= g.cols, (s.name, hi, h["docs"], h["cols"])
            got = h.get("images_per_bucket_max")
            if not got:
                continue
            assert len(got) == len(g.vision_buckets), (s.name, g.geometry_id)
            for k in range(len(got)):
                assert sum(got[k:]) <= sum(g.bucket_slots[k:]), (s.name, hi, k, got, g.vision_buckets)
