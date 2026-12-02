"""trainer.training_shares: the mixture of a full run, with and without the registry's epoch caps."""
from __future__ import annotations

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import registry as R  # noqa: E402
from openembed import trainer as TW  # noqa: E402

REGISTRY_PATH = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")


@pytest.fixture(scope="module")
def specs():
    return R.load_registry(REGISTRY_PATH)[0]


def _enabled(specs):
    return {s.name: s for s in specs if s.enabled and s.target_share > 0}


def test_default_is_the_raw_target_share(specs):
    shares, held = TW.training_shares(specs)
    en = _enabled(specs)
    assert held == []
    assert shares == {n: float(s.target_share) for n, s in en.items()}
    assert TW.training_shares(specs, 0.0) == (shares, [])


@pytest.mark.parametrize("budget", [2000 * 4096, 20_000_000, 100_000_000])
def test_caps_hold_and_the_rest_keeps_the_budget(specs, budget):
    shares, held = TW.training_shares(specs, budget)
    en = _enabled(specs)
    assert set(shares) <= set(en)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-9)
    total = sum(float(s.target_share) for s in en.values())
    for n, v in shares.items():
        epochs = v * budget / float(en[n].rows)
        assert epochs <= float(en[n].epochs_cap) + 1e-6, (n, epochs)
        if n in held:                                   # a held dataset sits exactly at its cap, below its raw share
            assert epochs == pytest.approx(float(en[n].epochs_cap), rel=1e-9)
            assert v < float(en[n].target_share) / total
        else:                                           # nobody else loses share to a cap
            assert v >= float(en[n].target_share) / total - 1e-12
    # a category keeps its total as long as its excess found an uncapped member of the same category (at 100M pairs
    # every knowledge_doc dataset is at its cap, so that category's excess goes to everyone else)
    if budget <= 20_000_000:
        raw_cat, cap_cat = {}, {}
        for n, s in en.items():
            raw_cat[s.category] = raw_cat.get(s.category, 0.0) + float(s.target_share) / total
            cap_cat[s.category] = cap_cat.get(s.category, 0.0) + shares.get(n, 0.0)
        for c in raw_cat:
            assert cap_cat[c] == pytest.approx(raw_cat[c], abs=1e-9), c


def test_longer_runs_hold_more_datasets(specs):
    held = [len(TW.training_shares(specs, b)[1]) for b in (2000 * 4096, 20_000_000, 100_000_000)]
    assert held == sorted(held) and held[-1] > held[0]
    # the 8.1M-pair run of 2026-09-26 showed mmeb/ScienceQA 6.8 times: that is the dataset a cap binds first. Since the
    # middle-policy rebuild (2026-10-02) it holds 4,622 rows instead of 3,620, so its cap binds from ~12M pairs
    assert "mmeb/ScienceQA" in TW.training_shares(specs, 12_000_000)[1]


def test_share_multipliers_scale_the_named_datasets_only(specs):
    base, _ = TW.training_shares(specs)
    mult = TW.parse_share_multipliers("enrich/cap_web:2.5, enrich/cap_dense:0.3,edit/:0.7,edit/humanedit:1.0")
    assert mult == {"enrich/cap_web": 2.5, "enrich/cap_dense": 0.3, "edit/": 0.7, "edit/humanedit": 1.0}
    got, held = TW.training_shares(specs, 0.0, mult)
    assert held == [] and set(got) == set(base)
    for n, v in base.items():
        if n == "enrich/cap_web":
            f = 2.5
        elif n == "enrich/cap_dense":
            f = 0.3
        elif n == "edit/humanedit":
            f = 1.0                                        # its own entry beats the family prefix
        elif n.startswith("edit/"):
            f = 0.7
        else:
            f = 1.0
        assert got[n] == pytest.approx(v * f, rel=1e-12), n
    assert TW.share_multiplier("text/nq", mult) == 1.0


def test_share_multipliers_go_through_the_epoch_caps(specs):
    mult = {"mmeb/": 3.0}
    got, held = TW.training_shares(specs, 20_000_000, mult)
    en = _enabled(specs)
    assert sum(got.values()) == pytest.approx(1.0, abs=1e-9)
    for n, v in got.items():
        assert v * 20_000_000 / float(en[n].rows) <= float(en[n].epochs_cap) + 1e-6
    assert len(held) > len(TW.training_shares(specs, 20_000_000)[1])


@pytest.mark.parametrize("bad", ["enrich/cap_web", "enrich/cap_web:x", "enrich/cap_web:0", "enrich/cap_web:-1", ":2"])
def test_share_multipliers_reject_bad_entries(bad):
    with pytest.raises(ValueError):
        TW.parse_share_multipliers(bad)


def test_share_multipliers_must_match_a_dataset(specs):
    with pytest.raises(ValueError):
        TW.training_shares(specs, 0.0, {"nosuch/dataset": 2.0})
    with pytest.raises(ValueError):
        TW.training_shares(specs, 0.0, {"nosuchfamily/": 2.0})
