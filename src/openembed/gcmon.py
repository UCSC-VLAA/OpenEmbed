"""Host-side garbage-collection monitor, with optional freezing (2026-09-25).

Why: in multi-host runs one host at a time turns up several seconds late for a step, in PAIRS of consecutive steps,
outside data_s / put_s / step_s (one long run: 23 events, 228 s over 423 steady steps; 2 s at step 17
growing to ~10 s after step 200; every host takes its turn). Suspect: Python's generation-2 collections. They stop
the whole process (the prep-prefetch thread and the main loop share the GIL), their cost grows with the number of
live container objects (JAX tracing caches after each compile + loader state), and eight hosts doing the same work
reach the threshold at nearly the same moment -- one wave, spread over two steps.

    mon = monitor()                   # process-wide singleton; installs a gc.callbacks hook (cheap)
    mon.step_began(t_data)            # the loop's t_data of this step -> between_s = t_data - previous step end
    mon.step_ended(t_step1)
    rec.update(mon.take())            # gc time by generation since the last take, longest pause, RSS, ...
    mon.maybe_freeze(step, first)     # OPENEMBED_GC_FREEZE=1 only: gc.collect() + gc.freeze() after every first call of
                                      # a program and every OPENEMBED_GC_FREEZE_EVERY steps (default 50)
    mon.during_step(step, n_micro, first)   # OPENEMBED_GC_SCHED=1 only: call right after the ASYNC dispatch of a step

Freezing moves every live tracked object to the permanent generation, so later collections skip it; objects freed by
reference counting are still freed. A frozen object that later becomes CYCLIC garbage is never collected
(host_rss_gib shows whether that matters). MEASURED (A/B, same
schedule, 126 paired steps): longest pause 6.6-9.5 s -> 0.4 s, but gen-2 collections 20 -> ~360 per host (CPython
runs gen 2 whenever long_lived_pending > long_lived_total / 4, and freezing empties long_lived_total), so nearly every
step some host stalled ~0.1-0.4 s: wall +1.6% [-0.6, +4.3]. Not a fix.

Scheduling (OPENEMBED_GC_SCHED=1): automatic gen-2 collections are switched off (threshold2 = 1e9; gens 0/1 stay
automatic and take milliseconds) and a full gc.collect() runs while the TPU executes a LONG step -- one with
n_micro >= OPENEMBED_GC_SCHED_MIN_MICRO (default 4: it2i_large* 23-36 s, t2i_doc* 16-18 s, about one step in seven) --
and after every first call. Every host follows the same schedule, so all eight collect during the same step and a
6-10 s collection hides under 16-36 s of device time. OPENEMBED_GC_SCHED_MAX_GAP (default 50) forces a collection if no
long step came along. Nothing is frozen. Everything here is host-side: no traced code, no effect on programs.
"""
from __future__ import annotations

import gc
import os
import time

_MON: "GcMonitor | None" = None


def _rss_gib() -> float | None:
    try:
        with open("/proc/self/statm") as f:
            return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 30, 2)
    except (OSError, ValueError, IndexError):
        return None


class GcMonitor:
    def __init__(self, mode: str | None = None, every: int | None = None, sched: str | None = None,
                 sched_min_micro: int | None = None, sched_max_gap: int | None = None):
        self.mode = mode if mode is not None else os.environ.get("OPENEMBED_GC_FREEZE", "0")
        self.every = every if every is not None else int(os.environ.get("OPENEMBED_GC_FREEZE_EVERY", "50"))
        self.sched = sched if sched is not None else os.environ.get("OPENEMBED_GC_SCHED", "0")
        self.sched_min_micro = (sched_min_micro if sched_min_micro is not None
                                else int(os.environ.get("OPENEMBED_GC_SCHED_MIN_MICRO", "4")))
        self.sched_max_gap = (sched_max_gap if sched_max_gap is not None
                              else int(os.environ.get("OPENEMBED_GC_SCHED_MAX_GAP", "50")))
        # OPENEMBED_MALLOC_RELEASE=1: after each scheduled collection hand the allocator's free memory back to the OS
        # (TPU VMs preload tcmalloc for every process; it keeps what the program frees). MEASURED AND REJECTED,
        # keep it 0: A/B -- wall +8.2% [+4.1, +12.6], device +7.0%, for 5-12 GiB. Each
        # call takes 0.02-0.5 s, but what was handed back has to be faulted in again by the next host-to-device
        # transfer: big-image steps that follow a short step ran 3-10 s longer.
        self.release = os.environ.get("OPENEMBED_MALLOC_RELEASE", "0")
        self.release_s = 0.0
        self.release_n = 0
        self._armed = False
        self._since_full = 0
        self._t = None
        self._manual = False
        self._last_end = None
        self.between_s = None
        self._reset()
        gc.callbacks.append(self._cb)

    def _reset(self):
        self.n = [0, 0, 0]
        self.s = [0.0, 0.0, 0.0]
        self.max_pause = 0.0
        self.manual_s = 0.0
        self.release_s = 0.0
        self.release_n = 0

    def _cb(self, phase, info):
        if self._manual:                               # counted as manual_s, not as an automatic collection
            return
        if phase == "start":
            self._t = time.perf_counter()
        elif self._t is not None:
            dt = time.perf_counter() - self._t
            self._t = None
            g = min(int(info.get("generation", 2)), 2)
            self.n[g] += 1
            self.s[g] += dt
            self.max_pause = max(self.max_pause, dt)

    def step_began(self, t_data: float):
        self.between_s = None if self._last_end is None else t_data - self._last_end

    def step_ended(self, t_end: float):
        self._last_end = t_end

    def _collect(self, freeze: bool = False) -> None:
        t0 = time.perf_counter()
        self._manual = True
        try:
            gc.collect()
            if freeze:
                gc.freeze()
        finally:
            self._manual = False
        self.manual_s += time.perf_counter() - t0

    def maybe_freeze(self, step: int, first_call: bool) -> None:
        if self.mode != "1" or not (first_call or (self.every > 0 and step % self.every == 0)):
            return
        self._collect(freeze=True)

    def during_step(self, step: int, n_micro: int, first_call: bool) -> None:
        """OPENEMBED_GC_SCHED=1: call right after the step was dispatched (JAX returns before the TPU finishes)."""
        if self.sched != "1":
            return
        if not self._armed:                            # automatic gen-2 off; gens 0/1 unchanged
            self._saved_threshold = gc.get_threshold()
            gc.set_threshold(self._saved_threshold[0], self._saved_threshold[1], 10 ** 9)
            self._armed = True
        self._since_full += 1
        if first_call or n_micro >= self.sched_min_micro or self._since_full >= self.sched_max_gap:
            self._collect()
            self._since_full = 0
            if self.release == "1":                    # OPENEMBED_MALLOC_RELEASE=1: give the allocator's free pages back
                from openembed import memcensus
                self.release_s += memcensus.malloc_trim()[1]
                self.release_n += 1

    def take(self) -> dict:
        out = {"gc_s": round(sum(self.s), 4), "gc2_n": self.n[2], "gc2_s": round(self.s[2], 4),
               "gc_max_pause_s": round(self.max_pause, 4), "gc_manual_s": round(self.manual_s, 4),
               "gc_frozen": gc.get_freeze_count(), "gc_freeze_mode": self.mode, "gc_sched": self.sched,
               "host_rss_gib": _rss_gib(), "malloc_release_s": round(self.release_s, 4),
               "malloc_release_n": self.release_n,
               "between_s": None if self.between_s is None else round(self.between_s, 4)}
        self._reset()
        return out

    def close(self):
        if self._cb in gc.callbacks:
            gc.callbacks.remove(self._cb)
        if self._armed:
            gc.set_threshold(*self._saved_threshold)
            self._armed = False


def monitor() -> GcMonitor:
    global _MON
    if _MON is None:
        _MON = GcMonitor()
    return _MON
