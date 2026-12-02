"""CPU tests for openembed.schedule.StepSchedule (deterministic task-consistent schedule).

Run either way:
  python3 tests/test_schedule.py
  python3 -m pytest tests/test_schedule.py
"""
import hashlib
import math
import os
import subprocess
import sys
import textwrap
import time
from fractions import Fraction

import numpy as np

SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, SRC)
from openembed.schedule import StepSchedule, registry_hash_to_int  # noqa: E402

SHARES = {"coco_t2i": 0.31, "vqa_gqa": 0.17, "docvqa": 0.12, "cirr_edit": 0.08,
          "n24news": 0.05, "visdial": 0.27}
REG = "registry-v1-sha:3f9a"


def _exact_p(shares):
    """Exact normalized shares as Fractions, matching the module's float -> Fraction rule."""
    fr = {k: Fraction(float(v)) for k, v in shares.items()}
    tot = sum(fr.values())
    return {k: v / tot for k, v in fr.items()}


def _seq(sched, start, n):
    it = sched.iter_from(start)
    return [next(it) for _ in range(n)]


def _digest(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def _literal_largest_remainder_counts(shares, block, n_blocks):
    """The naive rule: target = p*block + residual, floor, remaining slots to the largest
    fractional parts (ties by canonical index). Exact Fractions. Kept here only to pin
    WHY the module does not use it (it emits negative counts)."""
    names = sorted(shares)
    p = _exact_p(shares)
    resid = {k: Fraction(0) for k in names}
    out = []
    for _ in range(n_blocks):
        target = {k: p[k] * block + resid[k] for k in names}
        counts = {k: math.floor(target[k]) for k in names}
        remaining = block - sum(counts.values())
        order = sorted(range(len(names)), key=lambda i: (-(target[names[i]] - counts[names[i]]), i))
        for i in order[:remaining]:
            counts[names[i]] += 1
        resid = {k: target[k] - counts[k] for k in names}
        out.append(counts)
    return out


def test_hosts_agree():
    """8 independently constructed instances (simulated hosts) -> identical 5-block sequences."""
    block = 1000
    ref = None
    for host in range(8):
        s = StepSchedule(dict(SHARES), seed=1234, registry_hash=REG, block=block)
        # Query hosts in different patterns (random access vs streaming) to show caches are inert.
        if host % 2:
            seq = [s.dataset_for_step(t) for t in range(5 * block)]
        else:
            seq = _seq(s, 0, 5 * block)
        if ref is None:
            ref = seq
        assert seq == ref, f"host {host} diverged"
    print(f"PASS test_hosts_agree (8 hosts x {5 * block} steps, digest {_digest(ref)[:12]})")


def test_subprocess_different_pythonhashseed():
    """Identical output in fresh interpreters with different PYTHONHASHSEED. The child builds the
    shares dict by iterating a SET, so even insertion order differs between the two seeds."""
    n_steps = 3000
    expected = _digest(_seq(StepSchedule(SHARES, seed=99, registry_hash=REG), 0, n_steps))
    code = textwrap.dedent(f"""
        import hashlib, sys
        sys.path.insert(0, {SRC!r})
        from openembed.schedule import StepSchedule
        base = {SHARES!r}
        shares = {{k: base[k] for k in set(base)}}   # hash-seed dependent insertion order
        s = StepSchedule(shares, seed=99, registry_hash={REG!r})
        it = s.iter_from(0)
        names = [next(it) for _ in range({n_steps})]
        print(hashlib.sha256("\\n".join(names).encode()).hexdigest())
        print(hash("coco_t2i"))
        print(",".join(shares))
    """)
    outs = []
    for hs in ("1", "4242"):
        env = dict(os.environ, PYTHONHASHSEED=hs)
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                           timeout=120)
        assert r.returncode == 0, r.stderr
        outs.append(r.stdout.split())
    assert outs[0][1] != outs[1][1], "PYTHONHASHSEED did not take effect (str hashes equal)"
    assert outs[0][0] == outs[1][0] == expected, (outs, expected)
    print(f"PASS test_subprocess_different_pythonhashseed (hash('coco_t2i') differs; "
          f"insertion orders {outs[0][2]!r} vs {outs[1][2]!r}; digest matches)")


def test_resume_from_step_matches_full_sequence():
    """A fresh instance asked from step N reproduces the slice of an uninterrupted run."""
    n0, tail = 123_456, 2_500
    full = _seq(StepSchedule(SHARES, seed=7, registry_hash=REG), 0, n0 + tail)
    resumed = _seq(StepSchedule(SHARES, seed=7, registry_hash=REG), n0, tail)
    assert resumed == full[n0:], "iter_from(N) on a fresh instance != slice of full sequence"
    fresh = StepSchedule(SHARES, seed=7, registry_hash=REG)
    random_access = [fresh.dataset_for_step(n0 + k) for k in range(tail)]
    assert random_access == full[n0:]
    # Mid-block starts too (123_456 % 1000 = 456), plus an exact block boundary.
    fresh2 = StepSchedule(SHARES, seed=7, registry_hash=REG)
    assert _seq(fresh2, 124_000, 1_000) == full[124_000:125_000]
    print(f"PASS test_resume_from_step_matches_full_sequence (N={n0}, {tail} steps)")


def _configs():
    rng = np.random.default_rng(3)
    many = {f"ds{i:02d}": float(x) for i, x in enumerate(rng.random(30) ** 3)}
    return {
        "mixture": (SHARES, 1000),
        "literal_counterexample": ({"ds0": 1e-4, "ds1": 0.4793, "ds2": 0.4743, "ds3": 0.0463}, 1000),
        "tiny": ({"tiny": 1e-4, "a": 0.6, "b": 0.3999}, 1000),
        "30_random": (many, 1000),
        # Residual fractions (1,1,1,3,3,3)/6 with L=2 extra slots per block: the pattern where
        # "largest carried residual first" lets a residual reach 1 (found by exhaustive search).
        "adversarial_1113336": ({"a": 1, "b": 1, "c": 1, "d": 3, "e": 3, "f": 3, "g": 24}, 6),
        # Residual fractions where plain earliest-deadline-first (no PD² b-bit / group-deadline
        # tie-breaks) misses a deadline: (2,2,2,3,3)/4 and (4,4,5,5)/6. "zfill" carries the
        # integer part of the quota: q = W_i * block / (block * S).
        "epdf_breaker_22233": ({"t0": 2, "t1": 2, "t2": 2, "t3": 3, "t4": 3, "zfill": 20}, 8),
        "epdf_breaker_4455": ({"t0": 4, "t1": 4, "t2": 5, "t3": 5, "zfill": 18}, 6),
        "small_block_odd": ({"x": 0.37, "y": 0.21, "z": 0.42}, 7),
    }


def test_block_counts_within_one_and_sum_to_block():
    """Every block: counts sum to block and lie in {floor, ceil}(p*block) (so |dev| < 1)."""
    for label, (shares, block) in _configs().items():
        s = StepSchedule(shares, seed=0, registry_hash=REG, block=block)
        p = _exact_p(shares)
        for b in range(300):
            c = s.counts_for_block(b)
            assert list(c) == sorted(shares), "counts not in canonical order"
            assert sum(c.values()) == block, (label, b, c)
            for k, v in c.items():
                q = p[k] * block
                assert math.floor(q) <= v <= math.ceil(q), (label, b, k, v, float(q))
                assert abs(v - q) <= 1
        # The shuffled block really contains exactly those counts.
        for b in (0, 17):
            names = [s.dataset_for_step(b * block + o) for o in range(block)]
            got = {k: names.count(k) for k in sorted(shares)}
            assert got == s.counts_for_block(b), (label, b)
    print(f"PASS test_block_counts_within_one_and_sum_to_block ({len(_configs())} configs x 300 blocks)")


def test_long_run_shares_exact_300_blocks():
    """Cumulative counts stay within 1 slot of the exact target at EVERY block boundary, so after
    300 blocks each realized per-block mean is within 1/300 slot of p*block."""
    for label, (shares, block) in _configs().items():
        s = StepSchedule(shares, seed=5, registry_hash=REG, block=block)
        p = _exact_p(shares)
        cum = {k: 0 for k in shares}
        worst = Fraction(0)
        for b in range(300):
            for k, v in s.counts_for_block(b).items():
                cum[k] += v
                resid = (b + 1) * block * p[k] - cum[k]
                worst = max(worst, abs(resid))
                assert abs(resid) < 1, (label, b, k, float(resid))
        for k in shares:
            realized_per_block = Fraction(cum[k], 300)
            assert abs(realized_per_block - p[k] * block) <= Fraction(1, 300), (label, k)
        print(f"  {label:>22}: worst |cumulative residual| over 300 blocks = {float(worst):.4f}")
    # Also count through the actual step stream for one config (300 blocks = 300k steps).
    s = StepSchedule(SHARES, seed=5, registry_hash=REG)
    it = s.iter_from(0)
    tally = {k: 0 for k in SHARES}
    for _ in range(300 * 1000):
        tally[next(it)] += 1
    p = _exact_p(SHARES)
    for k in SHARES:
        assert abs(tally[k] - 300 * 1000 * p[k]) < 1, (k, tally[k], float(300 * 1000 * p[k]))
    print("PASS test_long_run_shares_exact_300_blocks")


def test_counts_never_negative_where_literal_largest_remainder_fails():
    """Regression pin for the design deviation: the naive carry + largest-remainder rule emits a
    NEGATIVE count here (Alabama paradox), the module does not."""
    shares, block = _configs()["literal_counterexample"]
    literal = _literal_largest_remainder_counts(shares, block, 6)
    assert literal[4]["ds0"] == -1, literal[4]      # the naive rule really is broken here
    s = StepSchedule(shares, seed=0, registry_hash=REG, block=block)
    for b in range(2000):
        c = s.counts_for_block(b)
        assert min(c.values()) >= 0 and sum(c.values()) == block
    print(f"PASS test_counts_never_negative_where_literal_largest_remainder_fails "
          f"(naive block-4 counts {literal[4]}, ours {s.counts_for_block(4)})")


def test_pfair_property_random_configs():
    """Property sweep: random share vectors (tiny, near-integer, many datasets, small blocks).
    Counts in {floor, ceil} and |cumulative residual| < 1 throughout."""
    rng = np.random.default_rng(11)
    n_cfg = 0
    for trial in range(60):
        n = int(rng.integers(2, 25))
        kind = trial % 3
        if kind == 0:
            vals = rng.random(n)
        elif kind == 1:
            vals = rng.random(n) ** 6 + (rng.random(n) < 0.2) * 1e-5
        else:
            vals = rng.integers(0, 12, size=n).astype(float)
            vals[0] += 1.0
        shares = {f"d{i}": float(v) for i, v in enumerate(vals)}
        block = int(rng.choice([1, 2, 6, 7, 13, 64, 1000]))
        s = StepSchedule(shares, seed=trial, registry_hash=REG, block=block)
        p = _exact_p(shares)
        cum = {k: 0 for k in shares}
        for b in range(400):
            c = s.counts_for_block(b)
            assert sum(c.values()) == block
            for k, v in c.items():
                q = p[k] * block
                assert math.floor(q) <= v <= math.ceil(q), (trial, b, k)
                cum[k] += v
                assert abs((b + 1) * q - cum[k]) < 1, (trial, b, k)
        n_cfg += 1
    print(f"PASS test_pfair_property_random_configs ({n_cfg} configs x 400 blocks)")


def test_dict_order_invariance():
    fwd = StepSchedule(dict(SHARES), seed=3, registry_hash=REG)
    rev = StepSchedule(dict(reversed(list(SHARES.items()))), seed=3, registry_hash=REG)
    perm = list(SHARES.items())
    np.random.default_rng(0).shuffle(perm)
    shuf = StepSchedule(dict(perm), seed=3, registry_hash=REG)
    a, b, c = _seq(fwd, 0, 4000), _seq(rev, 0, 4000), _seq(shuf, 0, 4000)
    assert a == b == c
    assert fwd.describe() == rev.describe() == shuf.describe()
    print("PASS test_dict_order_invariance")


def test_registry_hash_and_seed_change_sequence():
    base = _seq(StepSchedule(SHARES, seed=3, registry_hash=REG), 0, 2000)
    other_reg = _seq(StepSchedule(SHARES, seed=3, registry_hash=REG + "-v2"), 0, 2000)
    other_seed = _seq(StepSchedule(SHARES, seed=4, registry_hash=REG), 0, 2000)
    assert base != other_reg, "registry_hash change did not change the sequence"
    assert base != other_seed, "seed change did not change the sequence"
    # Only the ORDER changes; the per-block counts depend on shares alone.
    s1, s2 = StepSchedule(SHARES, 3, REG), StepSchedule(SHARES, 4, REG + "-v2")
    assert s1.counts_for_block(1) == s2.counts_for_block(1)
    diff_reg = sum(x != y for x, y in zip(base, other_reg))
    diff_seed = sum(x != y for x, y in zip(base, other_seed))
    print(f"PASS test_registry_hash_and_seed_change_sequence "
          f"({diff_reg}/2000 and {diff_seed}/2000 positions differ)")


def test_tiny_share_long_run_rate():
    """share 1e-4 at block=1000 -> q=0.1 slot/block: exactly one appearance per ~10 blocks,
    right long-run rate, and never starved for long."""
    shares = {"tiny": 1e-4, "a": 0.6, "b": 0.3999}
    s = StepSchedule(shares, seed=21, registry_hash=REG)
    p = _exact_p(shares)
    n_blocks = 300
    hits = []
    it = s.iter_from(0)
    for step in range(n_blocks * 1000):
        if next(it) == "tiny":
            hits.append(step // 1000)
    target = n_blocks * 1000 * p["tiny"]
    assert abs(len(hits) - target) < 1, (len(hits), float(target))
    blocks_with_hit = set(hits)
    for start in range(0, n_blocks - 20):
        assert any(b in blocks_with_hit for b in range(start, start + 20)), f"starved at {start}"
    # Much tinier (1e-7 -> one slot per ~10k blocks) still accrues at the exact rate.
    s2 = StepSchedule({"tiny": 1e-7, "rest": 1.0 - 1e-7}, seed=0, registry_hash=REG)
    n2 = 40_000
    got = sum(s2.counts_for_block(b)["tiny"] for b in range(n2))
    t2 = n2 * 1000 * _exact_p({"tiny": 1e-7, "rest": 1.0 - 1e-7})["tiny"]
    assert abs(got - t2) < 1, (got, float(t2))
    print(f"PASS test_tiny_share_long_run_rate ({len(hits)} hits vs target {float(target):.4f}; "
          f"1e-7 share: {got} vs {float(t2):.4f})")


def test_zero_share_never_scheduled():
    s = StepSchedule({"a": 0.5, "zero": 0.0, "b": 0.5}, seed=0, registry_hash=REG)
    assert all(s.counts_for_block(b)["zero"] == 0 for b in range(200))
    assert "zero" not in set(_seq(s, 0, 20_000))
    assert s.describe()["shares"]["zero"] == 0.0
    print("PASS test_zero_share_never_scheduled")


def test_first_call_far_step_is_fast():
    rng = np.random.default_rng(0)
    shares = {f"dataset_{i:02d}": float(x) for i, x in enumerate(rng.random(30))}
    s = StepSchedule(shares, seed=1, registry_hash=REG, block=1000)
    t0 = time.perf_counter()
    name = s.dataset_for_step(10 ** 6)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for k in range(1000):
        s.dataset_for_step(10 ** 6 - 500 + k)
    repeat = (time.perf_counter() - t0) / 1000
    assert first < 1.0, f"first call took {first:.3f}s"
    assert name == StepSchedule(shares, seed=1, registry_hash=REG).dataset_for_step(10 ** 6)
    print(f"PASS test_first_call_far_step_is_fast (first {first * 1e3:.1f} ms, "
          f"cached {repeat * 1e6:.1f} us/call)")


def test_describe_and_h():
    s = StepSchedule({"b": 3, "a": 1}, seed=0, registry_hash="xyz")
    d = s.describe()
    h = int.from_bytes(hashlib.sha256(b"xyz").digest()[:8], "little")
    assert d["h"] == h == s.h == registry_hash_to_int("xyz")
    assert d["shares"] == {"a": 0.25, "b": 0.75} and list(d["shares"]) == ["a", "b"]
    assert d["datasets"] == ["a", "b"]
    assert math.isclose(sum(StepSchedule(SHARES, 0, REG).describe()["shares"].values()), 1.0)
    print("PASS test_describe_and_h")


def test_invalid_inputs_raise():
    bad_shares = [
        ({"a": -0.1, "b": 1.1}, ValueError),
        ({"a": 0.0, "b": 0.0}, ValueError),
        ({}, ValueError),
        ({"a": float("nan"), "b": 1.0}, ValueError),
        ({"a": float("inf"), "b": 1.0}, ValueError),
        ({1: 0.5, "b": 0.5}, TypeError),
        ({"a": "0.5"}, TypeError),
        ({"a": True}, TypeError),
    ]
    for shares, exc in bad_shares:
        try:
            StepSchedule(shares, seed=0, registry_hash=REG)
        except exc:
            pass
        else:
            raise AssertionError(f"{shares!r} did not raise {exc.__name__}")
    for kwargs, exc in [(dict(seed=-1), ValueError), (dict(block=0), ValueError),
                        (dict(seed=1.5), TypeError), (dict(registry_hash=b"raw"), TypeError)]:
        args = dict(shares=SHARES, seed=0, registry_hash=REG, block=1000)
        args.update(kwargs)
        try:
            StepSchedule(**args)
        except exc:
            pass
        else:
            raise AssertionError(f"{kwargs!r} did not raise {exc.__name__}")
    s = StepSchedule(SHARES, seed=0, registry_hash=REG)
    for fn, arg in [(s.dataset_for_step, -1), (s.counts_for_block, -1)]:
        try:
            fn(arg)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{fn.__name__}({arg}) did not raise")
    print("PASS test_invalid_inputs_raise")


if __name__ == "__main__":
    test_hosts_agree()
    test_subprocess_different_pythonhashseed()
    test_resume_from_step_matches_full_sequence()
    test_block_counts_within_one_and_sum_to_block()
    test_long_run_shares_exact_300_blocks()
    test_counts_never_negative_where_literal_largest_remainder_fails()
    test_pfair_property_random_configs()
    test_dict_order_invariance()
    test_registry_hash_and_seed_change_sequence()
    test_tiny_share_long_run_rate()
    test_zero_share_never_scheduled()
    test_first_call_far_step_is_fast()
    test_describe_and_h()
    test_invalid_inputs_raise()
    print("\nALL WEMM SCHEDULE TESTS PASSED")
