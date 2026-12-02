"""openembed/gcmon.py: per-step GC accounting and the opt-in freeze (OPENEMBED_GC_FREEZE=1)."""
from __future__ import annotations

import gc
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from openembed.gcmon import GcMonitor  # noqa: E402


class _Cycle:
    def __init__(self):
        self.me = self


def _fresh(mode="0", every=50):
    mon = GcMonitor(mode=mode, every=every)
    mon.take()                                                     # drop whatever ran before the test
    return mon


def test_counts_collections_and_resets():
    mon = _fresh()
    try:
        for _ in range(3):
            gc.collect()
        out = mon.take()
        assert out["gc2_n"] == 3 and out["gc2_s"] > 0 and out["gc_max_pause_s"] > 0, out
        assert out["gc_s"] >= out["gc2_s"]
        assert out["gc_manual_s"] == 0 and out["gc_freeze_mode"] == "0"
        again = mon.take()
        assert again["gc2_n"] == 0 and again["gc2_s"] == 0, again     # reset after take
    finally:
        mon.close()


def test_between_s_is_gap_since_previous_step_end():
    mon = _fresh()
    try:
        mon.step_began(100.0)
        assert mon.take()["between_s"] is None                          # no previous step yet
        mon.step_ended(107.5)
        mon.step_began(108.0)
        assert mon.take()["between_s"] == 0.5
    finally:
        mon.close()


def test_freeze_off_by_default():
    mon = _fresh(mode="0")
    before = gc.get_freeze_count()
    try:
        mon.maybe_freeze(step=0, first_call=True)
        assert gc.get_freeze_count() == before
        assert mon.take()["gc_manual_s"] == 0
    finally:
        mon.close()


def test_freeze_on_first_call_and_every_n_steps_counted_as_manual():
    mon = _fresh(mode="1", every=5)
    try:
        junk = [_Cycle() for _ in range(1000)]                        # cyclic garbage the freeze collects first
        del junk
        before = gc.get_freeze_count()
        mon.maybe_freeze(step=3, first_call=False)                    # neither a first call nor a multiple of 5
        assert gc.get_freeze_count() == before and mon.manual_s == 0
        mon.maybe_freeze(step=3, first_call=True)
        frozen = gc.get_freeze_count()
        assert frozen > before
        out = mon.take()
        assert out["gc_manual_s"] > 0 and out["gc2_n"] == 0, out      # the manual collect is not an automatic one
        assert out["gc_frozen"] == frozen
        gc.unfreeze()
        mon.maybe_freeze(step=10, first_call=False)                   # periodic
        assert gc.get_freeze_count() > 0
    finally:
        gc.unfreeze()
        mon.close()


def test_rss_is_reported_on_linux_only():
    mon = _fresh()
    try:
        rss = mon.take()["host_rss_gib"]
        if os.path.exists("/proc/self/statm"):
            assert rss is not None and rss > 0
        else:
            assert rss is None
    finally:
        mon.close()


def test_sched_off_by_default_changes_nothing():
    before = gc.get_threshold()
    mon = _fresh()
    try:
        mon.during_step(step=5, n_micro=6, first_call=True)
        assert gc.get_threshold() == before and mon.manual_s == 0
    finally:
        mon.close()


def test_sched_disables_auto_gen2_and_collects_on_long_steps_first_calls_and_gap():
    before = gc.get_threshold()
    mon = GcMonitor(sched="1", sched_min_micro=4, sched_max_gap=3)
    mon.take()
    try:
        mon.during_step(step=0, n_micro=1, first_call=True)            # first call -> collect
        assert gc.get_threshold()[2] == 10 ** 9 and gc.get_threshold()[:2] == before[:2]
        first = mon.take()
        assert first["gc_manual_s"] > 0 and first["gc_sched"] == "1" and first["gc2_n"] == 0, first
        mon.during_step(step=1, n_micro=2, first_call=False)           # short step: nothing
        assert mon.manual_s == 0
        mon.during_step(step=2, n_micro=4, first_call=False)           # long step: collect
        assert mon.manual_s > 0
        mon.take()
        for s in (3, 4):
            mon.during_step(step=s, n_micro=1, first_call=False)
        assert mon.manual_s == 0
        mon.during_step(step=5, n_micro=1, first_call=False)           # third short step in a row: the gap valve
        assert mon.manual_s > 0
    finally:
        mon.close()
    assert gc.get_threshold() == before                                  # close() restores the thresholds
