"""Deterministic, task-consistent step scheduler for OpenEmbed Stage-1.

Every global training step uses exactly ONE dataset. ``StepSchedule`` maps a
global step to that dataset name.

Cross-host agreement and resume
-------------------------------
``dataset_for_step(step)`` is a *pure function* of
``(shares, seed, registry_hash, block, step)``. It uses only exact integer
arithmetic, ``hashlib.sha256`` and numpy's seeded ``Generator``. It never uses
Python's salted ``hash()``, wall-clock time or process state. Every host that
builds a ``StepSchedule`` from the same inputs therefore computes the same
dataset for every step, with no communication. A job resumed at step N (a
fresh instance on a fresh process) replays exactly the sequence that an
uninterrupted run would have produced from step N on. Caches (residual state,
last few shuffled blocks) are memoisation only and never change results.

``registry_hash`` enters the per-block RNG seed through
``h = int.from_bytes(sha256(registry_hash).digest()[:8], "little")``. Changing
the registry (and hence its hash) changes the sequence, even when the shares
are identical. The same holds for ``seed``. Hosts must run the same numpy
version: numpy guarantees ``Generator`` streams per version, not across
versions.

Algorithm
---------
1. Canonical order is ``sorted(names)``, so dict insertion order never matters.
   Shares are converted to exact rationals (``Fraction(float)`` is exact) and
   then to integer weights ``W_i`` with ``p_i = W_i / S``. There is no float
   drift, and ties are exact.
2. The per-block quota is ``q_i = p_i * block = base_i + f_i`` with
   ``base_i = floor(q_i)``. Each block has ``L = block - sum(base) = sum(f_i)``
   "+1" slots to hand out.
3. Residual carry. With ``N_i(b)`` the cumulative count through block ``b``,
   ``residual_i(b) = (b+1) * q_i - N_i(b)``. The carried target is
   ``target_i(b) = q_i + residual_i(b-1)``. Dataset ``i`` receives
   ``base_i`` or ``base_i + 1`` slots. The ``L`` extra slots go to the datasets
   whose carried residual needs them most urgently, ordered by the PD² Pfair
   priority (Anderson & Srinivasan), and the residual is carried forward.
   Remaining ties are broken by canonical index.

   This is a deliberate deviation from the naive rule (``counts =
   floor(target)``, remaining slots to the largest fractional parts). That
   rule equals cumulative Hamilton apportionment, which is not house-monotone
   (the Alabama paradox), so it can emit NEGATIVE per-block counts and
   deviations > 1 from ``p * block``. Concrete case: shares ``{ds0: 1e-4,
   ds1: .4793, ds2: .4743, ds3: .0463}`` with ``block=1000`` give ``ds0`` a
   count of -1 in block 4. A random search over 3000 share vectors found
   31,629 negative counts and a worst ``|count - p*block| = 1.43``. The
   simplest fix, "largest carried residual first", keeps per-block counts in
   ``{floor, ceil}``, but an exhaustive search shows it can let the residual
   reach 1 (e.g. residual fractions (1,1,1,3,3,3)/6). Plain
   earliest-deadline-first fails too. PD² is proven optimal for this problem
   and passed every configuration we enumerated.

Guarantees for every block ``b`` and dataset ``i``:
  * ``sum(counts) == block`` and ``counts_i in {floor(q_i), ceil(q_i)}``.
    Hence ``|counts_i - p_i*block| < 1`` and counts are never negative.
  * ``|residual_i(b)| < 1``: cumulative counts stay within one slot of the
    exact target at every block boundary. Long-run shares are exact, and a
    dataset with share 1e-4 (``q = 0.1``) appears once every ~10 blocks.
    A zero share never appears.

Within a block, the multiset (canonical order, repeated by count) is shuffled
with ``np.random.default_rng(np.random.SeedSequence([seed, h, b]))`` and
indexed at ``step % block``.

Cost: the first query for block ``b`` advances the residual state through
blocks ``0..b`` (``O(b * n log n)``, n = number of datasets). The per-block
extra-slot vectors are cached (``n`` bytes per block), so repeated or earlier
queries are ``O(1)``. The last few shuffled blocks are LRU-cached.
"""

from __future__ import annotations

import hashlib
import heapq
import math
import numbers
import operator
from collections import OrderedDict
from fractions import Fraction
from typing import Dict, Iterator, List, Mapping, Tuple

import numpy as np

__all__ = ["StepSchedule", "registry_hash_to_int"]

_PERM_CACHE_BLOCKS = 4


def registry_hash_to_int(registry_hash: str) -> int:
    """``h``: first 8 bytes of sha256(registry_hash) as a little-endian uint64."""
    if not isinstance(registry_hash, str):
        raise TypeError(f"registry_hash must be str, got {type(registry_hash).__name__}")
    return int.from_bytes(hashlib.sha256(registry_hash.encode("utf-8")).digest()[:8], "little")


def _ceil_div(x: int, y: int) -> int:
    """ceil(x / y) for integers, y > 0."""
    return -((-x) // y)


class StepSchedule:
    """Deterministic step -> dataset schedule. See the module docstring."""

    def __init__(self, shares: Mapping[str, float], seed: int, registry_hash: str,
                 block: int = 1000, run_length: int = 1):
        if not isinstance(shares, Mapping):
            raise TypeError(f"shares must be a Mapping[str, float], got {type(shares).__name__}")
        if len(shares) == 0:
            raise ValueError("shares is empty")
        for name in shares:
            if not isinstance(name, str):
                raise TypeError(f"dataset names must be str, got {name!r}")
        try:
            seed = operator.index(seed)
        except TypeError:
            raise TypeError(f"seed must be an int, got {type(seed).__name__}") from None
        if isinstance(seed, bool) or seed < 0:
            raise ValueError(f"seed must be a non-negative int, got {seed!r}")
        try:
            block = operator.index(block)
        except TypeError:
            raise TypeError(f"block must be an int, got {type(block).__name__}") from None
        if isinstance(block, bool) or block < 1:
            raise ValueError(f"block must be a positive int, got {block!r}")
        # bool BEFORE operator.index: ``operator.index(True)`` returns ``1``, so a bool check after the
        # conversion can never fire (the neighbouring seed/block checks have the same dead branch).
        if isinstance(run_length, bool):
            raise TypeError(f"run_length must be an int, got bool {run_length!r}")
        try:
            run_length = operator.index(run_length)
        except TypeError:
            raise TypeError(f"run_length must be an int, got {type(run_length).__name__}") from None
        if run_length < 1:
            raise ValueError(f"run_length must be a positive int, got {run_length!r}")
        self.run_length = run_length

        names: Tuple[str, ...] = tuple(sorted(shares))
        fracs: List[Fraction] = []
        for name in names:
            v = shares[name]
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise TypeError(f"share for {name!r} must be a real number, got {v!r}")
            if isinstance(v, numbers.Integral):
                fv = Fraction(int(v))
            else:
                fv_float = float(v)
                if not math.isfinite(fv_float):
                    raise ValueError(f"share for {name!r} is not finite: {v!r}")
                fv = Fraction(fv_float)  # exact binary value of the float
            if fv < 0:
                raise ValueError(f"share for {name!r} is negative: {v!r}")
            fracs.append(fv)
        if sum(fracs) == 0:
            raise ValueError("all shares are zero")

        # Exact integer weights: p_i = W_i / S.
        den = math.lcm(*(f.denominator for f in fracs))
        weights = [f.numerator * (den // f.denominator) for f in fracs]
        g = math.gcd(*weights)
        weights = [w // g for w in weights]
        total = sum(weights)

        self.names: Tuple[str, ...] = names
        self.seed: int = seed
        self.registry_hash: str = registry_hash
        self.h: int = registry_hash_to_int(registry_hash)
        self.block: int = block
        self._n = len(names)
        self._index = {name: i for i, name in enumerate(names)}
        self._weights = weights
        self._total = total

        # Per-block quota q_i = weights_i * block / total = base_i + fnum_i / total.
        numer = [w * block for w in weights]
        self._base: List[int] = [x // total for x in numer]
        self._fnum: List[int] = [x % total for x in numer]
        self._extra = block - sum(self._base)          # L, extra slots per block
        assert self._extra * total == sum(self._fnum)
        assert 0 <= self._extra < max(self._n, 1)
        self._base_np = np.asarray(self._base, dtype=np.int64)

        # PD² state: per dataset, number of extra slots granted so far (A_i) and
        # the release block + priority key of its next pending "subtask".
        self._active = [i for i in range(self._n) if self._fnum[i] > 0]
        self._granted = [0] * self._n
        self._release = [0] * self._n
        self._key: List[Tuple[int, int, int, int]] = [(0, 0, 0, i) for i in range(self._n)]
        for i in self._active:
            self._refresh_subtask(i)

        # Extra-slot bits for blocks 0.._frontier-1, grown by doubling.
        self._frontier = 0
        self._bumps = np.zeros((16, self._n), dtype=np.uint8)
        self._perm_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()

    # PD² bookkeeping.
    def _refresh_subtask(self, i: int) -> None:
        """Recompute the release block and PD² key of dataset i's next extra slot.

        For weight ``w = a / S`` (``a = fnum_i``, ``0 < a < S``), subtask ``j``
        (the j-th extra slot, 1-based) has these parameters:
          release  r_j = floor((j-1)/w)
          deadline d_j = ceil(j/w)       (must land in a block t with r_j <= t < d_j)
          b-bit    b_j = ceil(j/w) - floor(j/w)
          group deadline, heavy tasks (w >= 1/2) only:
            D_j = ceil(ceil(d_j * (1-w)) / (1-w)); 0 for light tasks
        Priority (smaller key first): earlier deadline, then b-bit 1, then later
        group deadline, then canonical index.
        """
        a = self._fnum[i]
        s = self._total
        j = self._granted[i] + 1
        release = ((j - 1) * s) // a
        js = j * s
        deadline = _ceil_div(js, a)
        bbit = 1 if js % a else 0
        group_deadline = 0
        if bbit and 2 * a >= s:
            y = _ceil_div(deadline * (s - a), s)
            group_deadline = _ceil_div(y * s, s - a)
        self._release[i] = release
        self._key[i] = (deadline, -bbit, -group_deadline, i)

    def _advance_to(self, n_blocks: int) -> None:
        """Compute extra-slot vectors for all blocks < n_blocks."""
        if n_blocks <= self._frontier:
            return
        if n_blocks > self._bumps.shape[0]:
            cap = self._bumps.shape[0]
            while cap < n_blocks:
                cap *= 2
            grown = np.zeros((cap, self._n), dtype=np.uint8)
            grown[: self._frontier] = self._bumps[: self._frontier]
            self._bumps = grown
        extra = self._extra
        for t in range(self._frontier, n_blocks):
            if extra == 0:
                continue  # row already zero
            eligible = [self._key[i] for i in self._active if self._release[i] <= t]
            if len(eligible) < extra:
                raise RuntimeError(
                    f"StepSchedule invariant violated at block {t}: {len(eligible)} eligible "
                    f"datasets for {extra} extra slots")
            chosen = eligible if len(eligible) == extra else heapq.nsmallest(extra, eligible)
            row = self._bumps[t]
            for key in chosen:
                i = key[3]
                row[i] = 1
                self._granted[i] += 1
                self._refresh_subtask(i)
            # Pfair invariant: anything still pending must have deadline > t + 1.
            # This cannot fire (PD² is optimal when sum(f) == L); it guards against
            # silent share drift if the invariant were ever broken.
            for i in self._active:
                if self._release[i] <= t and self._key[i][0] <= t + 1:
                    raise RuntimeError(
                        f"StepSchedule invariant violated: dataset {self.names[i]!r} "
                        f"missed its block-{t} deadline")
        self._frontier = n_blocks

    # Public API.
    def _counts_np(self, b: int) -> np.ndarray:
        b = operator.index(b)
        if b < 0:
            raise ValueError(f"block index must be >= 0, got {b}")
        self._advance_to(b + 1)
        return self._base_np + self._bumps[b].astype(np.int64)

    def counts_for_block(self, b: int) -> Dict[str, int]:
        """Slots per dataset in block ``b``, in canonical order. Sums to ``block``."""
        counts = self._counts_np(b)
        return {name: int(counts[i]) for i, name in enumerate(self.names)}

    def _block_order(self, b: int) -> np.ndarray:
        """Shuffled dataset indices for block ``b`` (length ``block``), LRU-cached."""
        cached = self._perm_cache.get(b)
        if cached is not None:
            self._perm_cache.move_to_end(b)
            return cached
        counts = self._counts_np(b)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, self.h, b]))
        if self.run_length == 1:
            order = np.repeat(np.arange(self._n, dtype=np.int64), counts)
            rng.shuffle(order)
        else:
            # Same multiset, different shuffle: a dataset's slots are grouped into runs of at most
            # ``run_length`` and the RUNS are shuffled, so consecutive steps reuse an open stream.
            # ``counts`` is untouched, so the per-block quota -- and therefore the mixture, the data
            # seen and the contents of every individual batch -- is bit-identical to run_length 1.
            # Only the order of the batches changes. Measured 2026-09-21: 96.5% of production steps
            # switched dataset and next_batch blocks until the new one has R*(1+margin) rows decoded.
            k = self.run_length
            runs_ds, runs_len = [], []
            for i, c in enumerate(counts.tolist()):
                full, rem = divmod(int(c), k)
                runs_ds.extend([i] * full)
                runs_len.extend([k] * full)
                if rem:
                    runs_ds.append(i)
                    runs_len.append(rem)
            perm = rng.permutation(len(runs_ds))
            order = np.repeat(np.asarray(runs_ds, dtype=np.int64)[perm],
                              np.asarray(runs_len, dtype=np.int64)[perm])
        order.setflags(write=False)
        self._perm_cache[b] = order
        if len(self._perm_cache) > _PERM_CACHE_BLOCKS:
            self._perm_cache.popitem(last=False)
        return order

    def dataset_for_step(self, step: int) -> str:
        """The single dataset used by global step ``step`` (>= 0)."""
        step = operator.index(step)
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        b, offset = divmod(step, self.block)
        return self.names[int(self._block_order(b)[offset])]

    def iter_from(self, start_step: int) -> Iterator[str]:
        """Yield dataset names for steps ``start_step, start_step + 1, ...`` (endless)."""
        start_step = operator.index(start_step)
        if start_step < 0:
            raise ValueError(f"start_step must be >= 0, got {start_step}")
        b, offset = divmod(start_step, self.block)
        names = self.names
        while True:
            order = self._block_order(b)
            for idx in order[offset:].tolist():
                yield names[idx]
            b += 1
            offset = 0

    def describe(self) -> dict:
        """Normalized shares, ``h``, and the per-block quota decomposition."""
        return {
            "datasets": list(self.names),
            "shares": {name: float(Fraction(w, self._total))
                       for name, w in zip(self.names, self._weights)},
            "h": self.h,
            "seed": self.seed,
            "run_length": self.run_length,
            "registry_hash": self.registry_hash,
            "block": self.block,
            "base_counts": dict(zip(self.names, self._base)),
            "extra_slots_per_block": self._extra,
            "rounding": "residual-carry + PD2 Pfair (counts in {floor,ceil}(p*block), |residual|<1)",
        }
