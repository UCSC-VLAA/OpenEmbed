"""Host side of the cross-batch negative queue (2026-10-17; ``openembed.losses.QueueConfig``).

Every host keeps, per dataset, a ring buffer of the rows IT contributed to earlier steps of that dataset: the query
vector, the positive's vector (bf16), both content keys and a validity flag. Before a step the host hands its buffer
of the step's dataset to ``put_host_batch`` like any other batch array (leading axis = this host's share), so the
global queue of a step is the concatenation of the hosts' buffers and no two hosts ever need the same content. After
the step, ``train_step.pop_queue_outputs`` returns this host's rows of the step and ``push`` writes the usable ones:
an item (target content key) the ring already holds is refreshed in its slot, a new one takes the oldest slot. So a
ring never holds an item twice, even on a small dataset that comes round again within a few steps; the loss also masks
an entry that is in the batch already or in another host's ring (``losses.queue_masks`` rules g, h). Nothing is
checkpointed: after a restart the buffers start empty and refill within a few steps of each dataset (empty slots are
masked in the loss).

A dataset whose candidates are a label pool never yields entries (the step marks them unusable), so its buffer stays
empty and the loss is the in-batch one.
"""
from __future__ import annotations

from typing import Dict, Mapping

import numpy as np

__all__ = ["QueueStore", "QUEUE_KEY_WIDTH"]

QUEUE_KEY_WIDTH = 2          # content keys travel as [N, 2] int32 halves of a 64-bit key (losses.split_key64)


def _bf16():
    import ml_dtypes
    return np.dtype(ml_dtypes.bfloat16)


class QueueStore:
    """One ring buffer per dataset name, ``size_host`` entries each (this host's share of the job's queue)."""

    def __init__(self, size_host: int, dim: int, key_width: int = QUEUE_KEY_WIDTH):
        if int(size_host) < 1 or int(dim) < 1 or int(key_width) < 1:
            raise ValueError(f"need size_host, dim, key_width >= 1, got {size_host}, {dim}, {key_width}")
        self.size_host, self.dim, self.key_width = int(size_host), int(dim), int(key_width)
        self._buf: Dict[str, Dict[str, np.ndarray]] = {}
        self._ptr: Dict[str, int] = {}
        self._slot_of: Dict[str, Dict[tuple, int]] = {}      # item key -> slot
        self._key_at: Dict[str, list] = {}                   # slot -> item key (None = empty)
        self._pushed: Dict[str, int] = {}
        self._empty = None

    def _new(self) -> Dict[str, np.ndarray]:
        q, d, k = self.size_host, self.dim, self.key_width
        return {"queue_zq": np.zeros((q, d), _bf16()), "queue_zc": np.zeros((q, d), _bf16()),
                "queue_ck": np.zeros((q, k), np.int32), "queue_qk": np.zeros((q, k), np.int32),
                "queue_valid": np.zeros((q,), np.bool_)}

    def arrays(self, name: str) -> Dict[str, np.ndarray]:
        """The batch arrays of dataset ``name`` for the next step: COPIES (the transfer may still read them while the
        buffer is updated), all-invalid zeros for a dataset without entries."""
        buf = self._buf.get(name)
        if buf is None:
            if self._empty is None:
                self._empty = self._new()
            buf = self._empty
        return {k: v.copy() for k, v in buf.items()}

    def push(self, name: str, out: Mapping[str, np.ndarray]) -> int:
        """Write this host's usable rows of one step (``pop_queue_outputs``: zq, zc, ck, qk, ok) into the ring of
        ``name``: a held item is refreshed in its slot, a new one takes the oldest slot. Returns the number of usable
        rows offered (more than the ring holds when a step brings more new items than slots: the newest stay)."""
        if not out:
            return 0
        ok = np.asarray(out["ok"], bool).reshape(-1)
        idx = np.flatnonzero(ok)
        n = int(idx.size)
        if n == 0:
            return 0
        zq, zc = np.asarray(out["zq"]), np.asarray(out["zc"])
        ck, qk = np.asarray(out["ck"]), np.asarray(out["qk"])
        ck = ck.reshape(ck.shape[0], -1)
        qk = qk.reshape(qk.shape[0], -1)
        if zq.shape[1:] != (self.dim,) or zc.shape[1:] != (self.dim,):
            raise ValueError(f"queue vectors {zq.shape} / {zc.shape}, expected [*, {self.dim}]")
        if ck.shape[1] != self.key_width or qk.shape[1] != self.key_width:
            raise ValueError(f"queue keys {ck.shape} / {qk.shape}, expected [*, {self.key_width}]")
        buf = self._buf.get(name)
        if buf is None:
            buf = self._buf[name] = self._new()
            self._ptr[name] = 0
            self._slot_of[name] = {}
            self._key_at[name] = [None] * self.size_host
            self._pushed[name] = 0
        slot_of, key_at = self._slot_of[name], self._key_at[name]
        ptr = self._ptr[name]
        slots = np.empty(n, np.int64)
        for j, r in enumerate(idx):                 # in row order: a later row wins a slot both want
            key = tuple(int(x) for x in ck[r])
            s_ = slot_of.get(key)
            if s_ is None:                          # a new item takes the oldest slot
                s_ = ptr
                ptr = (ptr + 1) % self.size_host
                old = key_at[s_]
                if old is not None:
                    del slot_of[old]
                slot_of[key] = s_
                key_at[s_] = key
            slots[j] = s_
        # a slot claimed twice in this push (the same item twice, or more new items than slots): the latest row wins
        _, last = np.unique(slots[::-1], return_index=True)
        keep = np.sort(n - 1 - last)
        slots, rows = slots[keep], idx[keep]
        buf["queue_zq"][slots] = zq[rows].astype(buf["queue_zq"].dtype)
        buf["queue_zc"][slots] = zc[rows].astype(buf["queue_zc"].dtype)
        buf["queue_ck"][slots] = ck[rows].astype(np.int32)
        buf["queue_qk"][slots] = qk[rows].astype(np.int32)
        buf["queue_valid"][slots] = True
        self._ptr[name] = int(ptr)
        self._pushed[name] += n
        return n

    def filled(self, name: str) -> int:
        buf = self._buf.get(name)
        return 0 if buf is None else int(buf["queue_valid"].sum())

    def host_bytes(self) -> int:
        return sum(v.nbytes for b in self._buf.values() for v in b.values())
