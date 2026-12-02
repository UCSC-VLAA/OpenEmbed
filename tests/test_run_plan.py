"""openembed.run_plan: per-dataset pairs per step, shares of steps, and the steps of a run given in pairs."""
from __future__ import annotations

import collections
import os
import sys
from fractions import Fraction

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("src", "configs", "conversion"):
    sys.path.insert(0, os.path.join(REPO, p))

from openembed import registry as R  # noqa: E402
from openembed import run_plan as RP  # noqa: E402
from openembed import run_plan_inputs as RI  # noqa: E402
from openembed.schedule import StepSchedule  # noqa: E402

REGISTRY_PATH = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")


def recipe_batch(rows: int, full: int = 8192) -> int:
    """The rule as the at-scale recipe states it."""
    b = full
    while b > 512 and rows / b < 8:
        b //= 2
    return b


def test_row_cap_is_the_largest_step_with_eight_steps_per_pass():
    cap = lambda rows, hosts=16, **kw: RP.row_cap(rows, 512, hosts, min_steps_per_pass=8, **kw)
    assert cap(65_536) == 512 and cap(65_535) == 256            # 8 steps of 8192 = 65,536 rows
    assert cap(32_768) == 256 and cap(32_767) == 128
    assert cap(3_620) == 32 and cap(1) == 32                    # never below 512 pairs over 16 hosts
    assert cap(3_620, hosts=8) == 64 and cap(40_000, hosts=8) == 512 and cap(30_000, hosts=8) == 256
    assert cap(3_620, min_pairs_per_step=2048) == 128
    assert RP.row_cap(3_620, 512, 16, min_steps_per_pass=0) == 512      # the rule is off
    assert RP.row_cap(0, 512, 16, min_steps_per_pass=8) == 512          # unknown size: no cap
    assert RP.row_cap(100, 48, 16, min_steps_per_pass=8, min_pairs_per_step=1) == 3   # halved while even
    for rows in (1, 511, 3_620, 8_191, 8_192, 20_519, 65_535, 65_536, 93_803, 10 ** 7):
        assert cap(rows) * 16 == recipe_batch(rows)


def test_step_shares_keep_every_datasets_share_of_the_pairs():
    shares = {"a": 3.0, "b": 1.0, "c": 0.5}
    grows = {"a": 512, "b": 512, "c": 512}
    caps = {"b": 64, "c": 256}
    st = RP.step_shares(shares, grows, caps)
    assert st == {"a": 3.0, "b": 8.0, "c": 1.0}
    assert RP.step_shares(shares, grows, {}) == shares
    per = RP.pairs_per_step(shares, grows, caps, 16)
    assert per == {"a": 8192, "b": 1024, "c": 4096}
    # pairs a schedule built from the step shares hands to each dataset are in the ratio of the SHARES
    sched = StepSchedule(st, seed=0, registry_hash="x", block=1200)
    n = collections.Counter(sched.dataset_for_step(i) for i in range(1200))
    pairs = {k: n[k] * per[k] for k in shares}
    tot = sum(pairs.values())
    for k, v in shares.items():
        assert pairs[k] / tot == pytest.approx(v / 4.5, rel=1e-9)
    steps = RP.steps_for_pairs(tot, shares, per)
    assert steps == 1200 and RP.pairs_for_steps(1200, shares, per) == pytest.approx(tot)
    assert RP.steps_for_pairs(tot + 1, shares, per) == 1201          # rounded up
    with pytest.raises(ValueError):
        RP.steps_for_pairs(0, shares, per)


def test_without_caps_the_steps_are_pairs_over_the_full_step():
    shares = {"a": 2.0, "b": 1.0}
    per = RP.pairs_per_step(shares, {"a": 512, "b": 512}, {}, 8)
    assert per == {"a": 4096, "b": 4096}
    assert RP.steps_for_pairs(2000 * 4096, shares, per) == 2000
    d = RP.describe(shares, {"a": 10 ** 6, "b": 10 ** 6}, {"a": 512, "b": 512}, {}, 8, pairs=2000 * 4096)
    assert d["steps"] == 2000 and d["capped"] == 0 and d["mean_pairs_per_step"] == 4096 and d["by_dataset"] == {}


def test_round_one_of_the_recipe_on_the_real_registry():
    shares, rows, grows = RI.plan_inputs(REGISTRY_PATH, epoch_cap_budget_pairs=100e6)
    assert set(grows.values()) == {512}
    caps = RP.row_caps(rows, grows, 16, min_steps_per_pass=8)
    assert {n: c * 16 for n, c in caps.items()} == {n: recipe_batch(r) for n, r in rows.items() if r < 65_536}
    assert caps["mmeb/ScienceQA"] == 32 and "enrich/cap_web" not in caps
    d = RP.describe(shares, rows, grows, caps, 16, pairs=100e6)
    per = RP.pairs_per_step(shares, grows, caps, 16)
    tot = sum(shares.values())
    assert d["steps"] == RP.steps_for_pairs(100e6, shares, per)
    assert d["steps"] == pytest.approx(sum(100e6 * v / tot / per[n] for n, v in shares.items()), abs=1)
    assert d["steps_at_full_size"] == pytest.approx(100e6 / 8192)
    assert 0.10 < d["steps"] / d["steps_at_full_size"] - 1 < 0.17       # 2026-09-29: +13.6%
    assert d["share_of_pairs_capped"] == pytest.approx(sum(shares[n] for n in caps) / tot)
    e = d["by_dataset"]["mmeb/ScienceQA"]
    # rows from the registry: 3,620 until 2026-10-02, 4,622 since the middle-policy rebuild (exact eval items only)
    assert e["pairs_per_step"] == 512 and e["passes"] == pytest.approx(6.0)
    assert e["steps"] == pytest.approx(6 * rows["mmeb/ScienceQA"] / 512)
    # one slice of 8 hosts: the same rule on steps of 4096
    caps8 = RP.row_caps(rows, grows, 8, min_steps_per_pass=8)
    assert caps8["mmeb/ScienceQA"] == 64 and all(c * 8 >= 512 for c in caps8.values())
    assert set(caps8) <= set(caps)


def test_the_trainer_derives_its_steps_from_the_pairs():
    from openembed import trainer as TW
    p = TW.build_parser()
    base = ["--run_id", "r", "--out_dir", "o", "--weights", "w", "--hf_config", "c", "--data", "real",
            "--real_datasets", "all"]
    a = p.parse_args(base + ["--steps", "2000", "--total_steps", "2000"])
    assert TW.run_plan_for(a, 8) is None and a.steps == 2000          # nothing asked: the run is what it always was
    a = p.parse_args(base + ["--pairs_budget", "100000000", "--epoch_cap_budget_pairs", "100000000",
                             "--min_steps_per_pass", "8", "--steps", "0", "--total_steps", "0"])
    plan = TW.run_plan_for(a, 16)
    assert a.steps == a.total_steps == plan["describe"]["steps"] > 12_207 and len(plan["caps"]) >= 31
    assert plan["step_shares"]["mmeb/ScienceQA"] == plan["shares"]["mmeb/ScienceQA"] * 16
    assert plan["step_shares"]["enrich/cap_web"] == plan["shares"]["enrich/cap_web"]
    assert Fraction(plan["step_shares"]["mmeb/OK-VQA"]) == Fraction(plan["shares"]["mmeb/OK-VQA"]) * 8   # exact
    a = p.parse_args(base + ["--pairs_budget", "8192000", "--steps", "0", "--total_steps", "0"])
    plan = TW.run_plan_for(a, 8)
    assert a.steps == 2000 and plan["caps"] == {}                     # pairs alone: steps of the full size
    a = p.parse_args(base + ["--pairs_budget", "8192000", "--steps", "1999", "--total_steps", "2000"])
    with pytest.raises(SystemExit, match="--steps 1999"):
        TW.run_plan_for(a, 8)
    a = p.parse_args(base[:-1] + ["mmeb/ScienceQA,enrich/cap_web", "--min_steps_per_pass", "8", "--steps", "20",
                                  "--total_steps", "20"])
    plan = TW.run_plan_for(a, 8)
    assert plan["caps"] == {"mmeb/ScienceQA": 64} and plan["step_shares"] == {"mmeb/ScienceQA": 8.0, "enrich/cap_web": 1.0}
    a = p.parse_args(base[:-1] + ["mmeb/ScienceQA", "--pairs_budget", "1000", "--steps", "0", "--total_steps", "0"])
    with pytest.raises(SystemExit, match="--real_datasets all"):
        TW.run_plan_for(a, 8)
    a = p.parse_args(base + ["--rows", "256", "--min_steps_per_pass", "8", "--steps", "10", "--total_steps", "10"])
    plan = TW.run_plan_for(a, 8)                                       # a scaled table: the rule halves ITS rows
    assert plan["caps"]["mmeb/ScienceQA"] == 64 and plan["per_step"]["enrich/cap_web"] == 2048


def test_the_last_step_of_a_run_is_checkpointed_too():
    from openembed import trainer as TW
    saved = [s for s in range(1, 13_866) if TW.should_checkpoint(s, 13_865, 500)]
    assert saved == list(range(500, 13_501, 500)) + [13_865]
    assert [s for s in range(1, 4001) if TW.should_checkpoint(s, 4000, 250)] == list(range(250, 4001, 250))
    assert not any(TW.should_checkpoint(s, 300, 1_000_000) for s in range(0, 301))    # "no checkpoint" runs
    assert not any(TW.should_checkpoint(s, 300, 0) for s in range(0, 301))
    assert [s for s in range(0, 31) if TW.should_checkpoint(s, 30, 10)] == [10, 20, 30]
    assert [s for s in range(0, 26) if TW.should_checkpoint(s, 25, 10)] == [10, 20, 25]
