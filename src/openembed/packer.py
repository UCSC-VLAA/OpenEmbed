"""Online packer: processed rows of ONE dataset -> one fixed-shape per-host batch (the batch contract).

Batch contract v2 (numpy dict per host; every shape fixed by the step's ``Geometry``)
------------------------------------------------------------------------------------
Notation: ``B = n_bins``, ``L = bin_len``, ``D = max_docs``, ``R = rows``, ``C = cols``, ``S = n_shards``;
vision bucket ``k`` has ``N_k`` slots of ``P_k`` patches (``geometry.vision_buckets[k] == (P_k, N_k)``).
Bins, document slots and the slots of every bucket are split into ``S`` equal contiguous regions;
region ``s`` belongs to shard (chip) ``s``, and everything a document reads (bin, images) is in its
shard. Index values are HOST-FLAT with a constant offset per shard (as in v1): shard ``s`` subtracts
``s * (B/S) * L`` from ``doc_emb_pos`` and ``s * F`` from ``vision_token_index`` (``F =
geometry.vision_rows_per_shard``). :func:`split_by_shard` returns the ``[S, ...]`` arrays a data-parallel
step consumes, with those two indices already SHARD-LOCAL; :func:`reference_vision_scatter` and
:func:`reference_doc_embeddings` are the numpy reference of the two index maps. Loss indices (``q_doc``,
``c_doc``, ``pos_cid``, ``c_owner``) are host-local; :func:`concat_host_batches` shows the global offsets.

Tokens
  ``input_ids``        int32 [B, L]    WeMM token ids; pads = 248044 (<|endoftext|>)
  ``segment_ids``      int32 [B, L]    host document index + 1 per token, 0 = pad
  ``position_ids``     int32 [3, B, L] per-document 3-D M-RoPE restarting at 0 for every document,
                                       identical to ``get_rope_index`` of the document alone; pads 0
  ``vision_token_index`` int32 [B, L]  for an ``<|image_pad|>`` token in a bin of shard ``s``:
                                       ``s * F + r`` where ``r`` is the row of shard ``s``'s merged vision table
                                       ``F_s = concat_k(ViT(vis{k} slots of shard s) -> [N_k/S, P_k/4, dim])
                                       .reshape(-1, dim)`` (length F), ``r = bucket_row_offsets[k] + j_local *
                                       P_k/4 + t`` for token ``t`` of the image in local slot ``j_local`` of
                                       bucket ``k``; -1 for every other token
Documents
  ``doc_emb_pos``      int32 [D]       flat index ``bin * L + pos`` of the document's ``<embedding>`` (its last
                                       token, id 248077); -1 for empty slots. Slot ``d`` belongs to shard
                                       ``s = d // (D/S)`` and its bin lies in shard ``s``
  ``doc_valid``        bool  [D]
  ``doc_bin`` (host bin) / ``doc_start`` / ``doc_len`` int32 [D];  ``doc_role`` int8 [D] (0 query,
                                       1 positive, 2 explicit negative, 3 label; -1 empty)
Vision, per bucket ``k`` (uint8 pixels, normalized on device with ``openembed.pixels.normalize_patches``)
  ``vis{k}_patches_u8`` uint8 [N_k, P_k, 768]  ONE image per slot, HF merge order from patch 0, zeros after
                                       ``prod(grid_thw)`` patches (padding the vision tower masks); slot ``j``
                                       belongs to shard ``j // (N_k/S)``
  ``vis{k}_grid_thw``  int32 [N_k, 3]  (1, gh, gw) in patches; zeros for empty slots
  ``vis{k}_valid``     bool  [N_k]
                                       One slot can feed several documents of its shard (composed rows,
                                       shared source images); the vision->token map is ``vision_token_index``.
Rows (queries)
  ``row_valid``        bool  [R];  ``q_doc`` int32 [R] (0 when invalid);  ``pos_cid`` int32 [R]
                                       (column of the positive, -1 when invalid);  ``q_key`` int32 [R, 2]
Columns (candidates)
  ``c_doc`` int32 [C]; ``c_valid`` bool [C]; ``c_key`` int32 [C, 2]; ``c_is_explicit`` bool [C];
  ``c_owner`` int32 [C] (row owning an explicit negative, else -1); ``c_is_label_pool`` bool [C]
Keys are int64 content keys split into int32 halves (hi, lo) (``openembed.losses.split_key64`` layout).
``meta`` (python dict, not shipped to device): ``step``, ``dataset_id``, ``geometry_id``, ``host_index``,
``n_hosts``, ``vision_buckets``, MEASURED ``counts`` (``rows_valid``, ``cols_valid``, ``cols_explicit``,
``cols_label_pool``, ``docs_valid``, ``tokens_used``, ``images_used``, ``images_per_bucket``,
``slots_per_bucket``, ``images_spilled``, ``patches_used``, ``patch_capacity``, fills), ``row_uids``, plus
what the loader adds (resume snapshot, fingerprint, flags).
Metrics and pairs_seen MUST use ``meta["counts"]["rows_valid"]`` (== ``row_valid.sum()``), never R.

Packing (decisions 3, 4)
------------------------
Rows are atomic: a row enters only if its query, its positive column and all its explicit negatives
fit (tokens, document slots of the shard, columns, vision slots of the shard). Carried rows are tried
first, then fresh rows sorted by size (decreasing) within a ``lookahead`` window; every document is
placed first-fit (lowest shard with document room, lowest bin with token room; an image document
prefers a shard that already holds its images, then a shard where every new image gets the smallest
bucket that holds it). An image takes a larger bucket's slot only when no shard with room has a free
slot of its own bucket (``images_spilled``). A row that does not fit
is CARRIED to the next step of the same dataset; only a row that cannot fit an otherwise empty step is
dropped (counted). Positives are deduplicated on exact ``c_key`` into one column shared by several
rows; identical documents share one document slot; explicit negatives equal to an existing column
reuse it; label-pool labels are shared columns (``c_is_label_pool``). Rows are placed BEFORE the
optional label-pool columns, which only fill the capacity the rows left (``label_pool_truncated``
counts the labels that did not fit), so a label pool can never displace or starve a row. The
conservation law holds per call: ``len(rows) == shipped + carried + dropped``.

numpy only (no TensorFlow, no JAX).
"""
from __future__ import annotations

import collections
import mmap
import os
import threading
import time
import weakref
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from openembed import prompt_format as pf
from openembed.geometry import PATCHES_PER_TOKEN, Geometry
from openembed.negatives import split_key64_np
from openembed.processor import ROLE_LABEL, ROLE_NEGATIVE, ROLE_QUERY, Doc, ImageData, ProcessedRow

__all__ = ["PACKER_VERSION", "PackResult", "StepPacker", "BASE_ARRAY_KEYS", "TEACHER_ARRAY_KEYS", "vision_keys",
           "batch_array_keys",
           "batch_to_loss_inputs", "concat_host_batches", "check_batch", "split_by_shard",
           "reference_vision_scatter", "reference_doc_embeddings"]

PACKER_VERSION = "wemm_packer_v2"
PAD_ID = pf.PAD_ID
PATCH_DIM_U8 = 768

BASE_ARRAY_KEYS = (
    "input_ids", "segment_ids", "position_ids", "vision_token_index",
    "doc_emb_pos", "doc_valid", "doc_bin", "doc_start", "doc_len", "doc_role",
    "row_valid", "q_doc", "pos_cid", "q_key",
    "c_doc", "c_valid", "c_key", "c_is_explicit", "c_owner", "c_is_label_pool",
)


def vision_keys(k: int) -> tuple[str, str, str]:
    """Batch keys of vision bucket ``k``: (patches_u8 [N_k, P_k, 768], grid_thw [N_k, 3], valid [N_k])."""
    return (f"vis{k}_patches_u8", f"vis{k}_grid_thw", f"vis{k}_valid")


TEACHER_ARRAY_KEYS = ("t_row", "t_row_ok", "t_col", "t_col_ok")


def batch_array_keys(g: Geometry, teacher: bool = False) -> tuple[str, ...]:
    return BASE_ARRAY_KEYS + tuple(key for k in range(len(g.vision_buckets)) for key in vision_keys(k)) + \
        (TEACHER_ARRAY_KEYS if teacher else ())


@dataclass
class PackResult:
    batch: dict
    shipped: list[ProcessedRow]
    carried: list[ProcessedRow]
    dropped: list[tuple[ProcessedRow, str]]
    stats: dict = field(default_factory=dict)


class _State:
    """Mutable step state with an undo log so a row can be rolled back atomically."""

    def __init__(self, g: Geometry):
        self.g = g
        S = g.n_shards
        self.free = np.full(g.n_bins, g.bin_len, dtype=np.int64)
        self.doc_room = [g.docs_per_shard] * S
        self.slot_room = [list(g.bucket_slots_per_shard) for _ in range(S)]
        self.vis_load = [0] * S                                              # vision patches placed per shard
        self.img_slot: list[dict] = [dict() for _ in range(S)]              # shard -> slot_key -> (bucket, slot)
        self.images: list[tuple[int, int, ImageData, int]] = []             # (bucket, host slot, data, shard)
        self.docs: dict[int, tuple[int, int, Doc, int]] = {}                # doc index -> (bin, start, doc, role)
        self.doc_by_key: dict[int, int] = {}
        self.cols: list[list] = []                                           # [doc, c_key, explicit, owner, label]
        self.col_by_key: dict[int, int] = {}
        self.rows: list[tuple[int, int, int]] = []                           # (q_doc, pos_col, q_key)
        self.row_objs: list[ProcessedRow] = []
        self.log: list[tuple] = []

    # ---- undo log
    def mark(self) -> int:
        return len(self.log)

    def rollback(self, mark: int) -> None:
        while len(self.log) > mark:
            op = self.log.pop()
            kind = op[0]
            if kind == "bin":
                _, b, n, s, idx = op
                self.free[b] += n
                self.doc_room[s] += 1
                del self.docs[idx]
            elif kind == "img":
                _, s, key, k, n_p = op
                del self.img_slot[s][key]
                self.images.pop()
                self.slot_room[s][k] += 1
                self.vis_load[s] -= n_p
            elif kind == "dockey":
                del self.doc_by_key[op[1]]
            elif kind == "col":
                c = self.cols.pop()
                if op[1]:
                    del self.col_by_key[c[1]]
            elif kind == "row":
                self.rows.pop()
                self.row_objs.pop()

    # ---- placement
    def _assign_slots(self, s: int, need: Sequence[ImageData]) -> list[tuple[ImageData, int]] | None:
        """Bucket per image missing from shard ``s`` (largest first, smallest bucket with a free slot)."""
        uniq: dict = {}
        for im in need:
            if im.slot_key not in self.img_slot[s]:
                uniq.setdefault(im.slot_key, im)
        if not uniq:
            return []
        room = list(self.slot_room[s])
        g = self.g
        out = []
        for im in sorted(uniq.values(), key=lambda im: -im.n_patches):
            k = g.bucket_for(im.n_patches)
            if k is None:
                return None
            while k < len(room) and room[k] == 0:
                k += 1
            if k == len(room):
                return None
            room[k] -= 1
            out.append((im, k))
        return out

    def _put(self, doc: Doc, role: int, s: int, b: int, assign: Sequence[tuple[ImageData, int]]) -> int:
        g = self.g
        for im, k in assign:
            per = g.bucket_slots_per_shard[k]
            j = s * per + (per - self.slot_room[s][k])
            self.slot_room[s][k] -= 1
            self.img_slot[s][im.slot_key] = (k, j)
            self.images.append((k, j, im, s))
            self.vis_load[s] += im.n_patches
            self.log.append(("img", s, im.slot_key, k, im.n_patches))
        n = doc.n_tokens
        start = g.bin_len - int(self.free[b])
        self.free[b] -= n
        dps = g.docs_per_shard
        idx = s * dps + (dps - self.doc_room[s])
        self.doc_room[s] -= 1
        self.docs[idx] = (b, start, doc, role)
        self.log.append(("bin", b, n, s, idx))
        self.doc_by_key[doc.doc_key] = idx
        self.log.append(("dockey", doc.doc_key))
        return idx

    def place_doc(self, doc: Doc, role: int, images: Mapping[tuple[int, int], ImageData],
                  balance: bool = False) -> int | None:
        """Doc index (existing identical document reused), or None if it cannot be placed. ``balance``: among the
        shards that do not already hold the doc's images, try the one with the fewest vision patches first
        (2026-09-26: shard 0 was always tried first, so within a host chip 0 carried 13-24% more patches than the
        mean and the vision tower of every image step waited for it)."""
        got = self.doc_by_key.get(doc.doc_key)
        if got is not None:
            return got
        g = self.g
        n = doc.n_tokens
        if n > g.bin_len:
            return None
        ok = self.free >= n
        if not ok.any():
            return None
        S, bps = g.n_shards, g.bins_per_shard
        okr = ok.reshape(S, bps)
        need = [images[k] for k in doc.image_slots]
        if not need:
            for s in range(S):
                if self.doc_room[s] and okr[s].any():
                    return self._put(doc, role, s, int(np.argmax(okr[s])) + s * bps, ())
            return None
        if not g.vision_buckets:
            return None
        order = sorted(range(S), key=lambda s: (any(im.slot_key not in self.img_slot[s] for im in need),
                                                self.vis_load[s] if balance else 0, s))
        best = None                                   # (spilled, shard, assignment): spill only if no shard avoids it
        for s in order:
            if not self.doc_room[s] or not okr[s].any():
                continue
            assign = self._assign_slots(s, need)
            if assign is None:
                continue
            spilled = sum(1 for im, k in assign if k != g.bucket_for(im.n_patches))
            if spilled == 0:
                best = (0, s, assign)
                break
            if best is None or spilled < best[0]:
                best = (spilled, s, assign)
        if best is None:
            return None
        _, s, assign = best
        return self._put(doc, role, s, int(np.argmax(okr[s])) + s * bps, assign)

    def add_col(self, doc_idx: int, c_key: int, explicit: bool, owner: int, label: bool, index_key: bool) -> int:
        self.cols.append([doc_idx, c_key, explicit, owner, label])
        col = len(self.cols) - 1
        if index_key:
            self.col_by_key[c_key] = col
        self.log.append(("col", index_key))
        return col

    # ---- measured counts (identical for dry runs and assembled batches)
    def counts(self) -> dict:
        g = self.g
        used = int(g.tokens - self.free.sum())
        per_bucket = [0] * len(g.vision_buckets)
        spilled = patches = 0
        for k, _, im, _ in self.images:
            per_bucket[k] += 1
            spilled += int(k != g.bucket_for(im.n_patches))
            patches += im.n_patches
        cap = g.patch_budget
        n_rows = len(self.rows)
        n_explicit = sum(1 for c in self.cols if c[2])
        return {"rows_valid": n_rows, "cols_valid": len(self.cols), "cols_explicit": n_explicit,
                "cols_label_pool": sum(1 for c in self.cols if c[4]), "docs_valid": len(self.docs),
                "tokens_used": used, "tokens_capacity": g.tokens, "images_used": len(self.images),
                "images_per_bucket": per_bucket, "slots_per_bucket": list(g.bucket_slots),
                "images_spilled": spilled, "patches_used": patches, "patch_capacity": cap,
                "fill_rows": n_rows / g.rows, "fill_tokens": used / g.tokens,
                "fill_patches": (patches / cap) if cap else 0.0,
                "explicit_negatives_per_row": n_explicit / max(1, n_rows)}


_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)


class VisionBufferPool:
    """Recycles the uint8 patch arrays ``_assemble`` hands out. 2026-09-26 (host_bench on a TPU host): ``np.zeros`` of
    the 1-3 GB of vision slots cost the producer thread 0.2-0.9 s per batch (first-touch page faults) and copying
    the patches into those fresh pages another ~0.5 s; a pre-faulted buffer clears at ~12 GB/s and takes copies at
    ~10 GB/s. ``release`` (the consumer, once the batch's device transfer is complete, i.e. after its step ran) only
    parks the array on the free list; ``acquire`` (producer thread) zeroes it there and hands it out, so a reused
    array is bit-for-bit what ``np.zeros`` would have given and the training loop's main thread never pays the
    memset (ldr_on 2026-09-26: zeroing at release put 0.1-0.3 s per image step between steps, true wall +4.8%).
    At most ``max_free`` parked arrays per shape (a burst of one geometry can park up to prefetch-depth of them);
    arrays nobody releases are dropped (weak references): tools that never release get fresh arrays every time."""

    def __init__(self, max_free: int = 4, max_bytes: int | None = None, mode: str = "pool"):
        # mode "mmap" (2026-09-26): nothing is parked or zeroed here. Every array is a fresh anonymous private
        # mapping: the kernel hands out zero pages on first touch (so it IS np.zeros, bit for bit), only the pages
        # that get patches copied in become resident (the arrays are dense [slots, max patches, 768]), and the
        # memory goes back to the OS when the array dies instead of into the allocator's free lists (TPU VMs
        # preload tcmalloc, which keeps what is freed). Host replay: the free lists held 32-45 GiB and zeroing a
        # reused array cost the producer ~1.1 s per batch (2.3 s for the 3.4 GiB ones).
        if mode not in ("pool", "mmap"):
            raise ValueError(f"vision pool mode must be pool or mmap, got {mode!r}")
        self.mode = mode
        # OPENEMBED_VISION_THP=0: plain 4 KiB pages for the mapped arrays (default: MADV_HUGEPAGE; the hosts run THP in
        # madvise mode). With the trainer-side release also on, 4 KiB pages were the slowest arm of the 2026-09-27
        # study (memD +14% vs memB +5% wall); never measured without the release.
        self.huge_pages = os.environ.get("OPENEMBED_VISION_THP", "1") != "0"
        self.populate = os.environ.get("OPENEMBED_VISION_POPULATE", "0") == "1"
        self.max_free = int(max_free)
        # Cap on the PARKED bytes over all shapes (None = no cap): past it the longest-parked arrays are dropped.
        # 2026-09-26: with 25 geometries and up to 4 arrays of 1-3 GB each per shape the free lists held 41.5 GiB
        # after 120 steps of a host replay and kept growing with every geometry the schedule brought in.
        self.max_bytes = None if max_bytes is None else int(max_bytes)
        self._free: dict[tuple, list[tuple[int, np.ndarray]]] = collections.defaultdict(list)   # (park order, array)
        self._live: dict[int, tuple[tuple, weakref.ref]] = {}
        self._lock = threading.Lock()
        self._seq = 0
        self._parked_bytes = 0
        self.stats = collections.Counter()

    def _map(self, shape, dtype) -> np.ndarray:
        dt = np.dtype(dtype)
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if n <= 0:
            return np.zeros(shape, dtype=dt)
        mm = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, prot=mmap.PROT_READ | mmap.PROT_WRITE)
        if self.huge_pages:
            try:
                mm.madvise(mmap.MADV_HUGEPAGE)           # 2 MB pages: ~1,700 faults for 3.4 GiB instead of 900k
            except (AttributeError, OSError, ValueError):
                pass
        buf = np.frombuffer(mm, dtype=dt).reshape(shape)  # the array keeps the mapping alive (its base)
        if self.populate:
            # OPENEMBED_VISION_POPULATE=1: make every page resident HERE, on the producer thread. MEASURED AND REJECTED
            # (memP / memQ, 450 steps each, 2026-09-27): wall +2.5% / +2.2% against +1.0% for plain mapped arrays --
            # the device-side cost stays (+0.6..1.1%) and the producer pays for the population (host critical path
            # 0.06 vs 0.01 s/step). The slower transfer is not about untouched padding.
            try:
                mm.madvise(_MADV_POPULATE_WRITE)         # Linux >= 5.14: 4 GiB in 0.8 s (huge pages) / 1.3 s
            except (AttributeError, OSError, ValueError):
                buf.reshape(-1)[::4096] = 0
        self.stats["mapped"] += 1
        return buf

    def acquire(self, shape, dtype=np.uint8) -> np.ndarray:
        key = (tuple(int(x) for x in shape), np.dtype(dtype).str)
        if self.mode == "mmap":
            return self._map(key[0], dtype)
        with self._lock:
            free = self._free[key]
            buf = free.pop()[1] if free else None        # the most recently parked: its pages are the warmest
            if buf is not None:
                self._parked_bytes -= buf.nbytes
        if buf is None:
            buf = np.zeros(key[0], dtype=np.dtype(dtype))
            self.stats["alloc"] += 1
        else:
            buf.fill(0)                                  # on the producer thread: ~12 GB/s on a pre-faulted buffer
            self.stats["reuse"] += 1
        with self._lock:
            self._live[buf.ctypes.data] = (key, weakref.ref(buf))
        return buf

    def _evict_locked(self) -> None:
        """Drop the longest-parked arrays until the parked bytes fit ``max_bytes`` (caller holds the lock)."""
        while self.max_bytes is not None and self._parked_bytes > self.max_bytes:
            key = min((k for k, lst in self._free.items() if lst), key=lambda k: self._free[k][0][0], default=None)
            if key is None:
                return
            _, buf = self._free[key].pop(0)
            self._parked_bytes -= buf.nbytes
            self.stats["evicted"] += 1

    def release(self, arrays) -> int:
        """Return every array (or view of one) in ``arrays`` that came from this pool; -> how many."""
        if self.mode == "mmap":
            return 0                                     # nothing to recycle: a mapping ends with its array
        vals = arrays.values() if isinstance(arrays, Mapping) else arrays
        n = 0
        for v in vals:
            if not isinstance(v, np.ndarray):
                continue
            base = v
            while isinstance(base.base, np.ndarray):
                base = base.base
            with self._lock:
                ent = self._live.pop(base.ctypes.data, None)
            if ent is None:
                continue
            key, ref = ent
            buf = ref()
            if buf is None or buf.shape != key[0]:
                continue
            with self._lock:                             # parked dirty; acquire() zeroes it off the main thread
                if len(self._free[key]) < self.max_free:
                    self._seq += 1
                    self._free[key].append((self._seq, buf))
                    self._parked_bytes += buf.nbytes
                    self._evict_locked()
                else:
                    self.stats["dropped"] += 1
            n += 1
        self.stats["released"] += n
        return n

    def free_bytes(self) -> int:
        with self._lock:
            return int(self._parked_bytes)

    def parked(self) -> dict:
        """shape key -> byte sizes of its parked arrays (a copy, for the memory census)."""
        with self._lock:
            return {k: [b.nbytes for _, b in lst] for k, lst in self._free.items() if lst}


VISION_POOL = VisionBufferPool()


class StepPacker:
    """Builds the per-host batch of one step (see the module docstring)."""

    def __init__(self, geometry: Geometry, *, lookahead: int = 256, max_consecutive_fail: int = 128,
                 pool: VisionBufferPool | None = None, vision_balance: bool = False, max_rows: int | None = None,
                 teacher_dim: int = 0):
        self.g = geometry.validate()
        # > 0: every batch also carries the teacher arrays (TEACHER_ARRAY_KEYS) of this width (2026-10-01)
        self.teacher_dim = int(teacher_dim)
        self.lookahead = max(1, lookahead)
        self.max_consecutive_fail = max(1, max_consecutive_fail)
        self.pool = pool
        self.vision_balance = bool(vision_balance)
        # Rows a step of THIS dataset may hold (2026-09-29, per-dataset pairs per step): the static shapes stay the
        # geometry's -- a capped step is a short step, its other rows are invalid -- so no program is compiled for it.
        if max_rows is not None and (isinstance(max_rows, bool) or int(max_rows) != max_rows or int(max_rows) < 1):
            raise ValueError(f"max_rows must be a positive int or None, got {max_rows!r}")
        self.max_rows = self.g.rows if max_rows is None else min(self.g.rows, int(max_rows))

    # ------------------------------------------------------------------ rows
    def _try_row(self, st: _State, row: ProcessedRow, label_keys: Mapping[int, int] | None,
                 label_docs: Sequence[Doc] | None, balance: bool = False) -> bool:
        g = st.g
        if len(st.rows) >= self.max_rows:
            return False
        mark = st.mark()
        r_idx = len(st.rows)
        docs = sorted(row.docs(), key=lambda d: -d.n_tokens)
        placed: dict[int, int] = {}
        # columns needed (checked before placing so a full column budget fails fast)
        new_cols = 0
        pos_is_label = label_keys is not None and row.positive.c_key in label_keys
        if row.positive.c_key not in st.col_by_key:
            new_cols += 1
        for neg in row.negatives:
            if neg.c_key not in st.col_by_key and neg.c_key != row.positive.c_key:
                new_cols += 1
        if len(st.cols) + new_cols > g.cols:
            return False
        for d in docs:
            if d.role != ROLE_QUERY and d.c_key in st.col_by_key:
                continue                                  # candidate already present as a column
            if d.role == ROLE_NEGATIVE and d.c_key == row.positive.c_key:
                continue
            idx = st.place_doc(d, d.role, row.images, balance=balance)
            if idx is None:
                st.rollback(mark)
                return False
            placed[id(d)] = idx
        q_doc = placed[id(row.query)]
        pos_col = st.col_by_key.get(row.positive.c_key)
        if pos_col is None:
            pos_col = st.add_col(placed[id(row.positive)], row.positive.c_key, False, -1, pos_is_label, True)
        for neg in row.negatives:
            if neg.c_key in st.col_by_key or neg.c_key == row.positive.c_key:
                continue
            is_label = label_keys is not None and neg.c_key in label_keys
            st.add_col(placed[id(neg)], neg.c_key, not is_label, -1 if is_label else r_idx, is_label, True)
        st.rows.append((q_doc, pos_col, row.q_key))
        st.row_objs.append(row)
        st.log.append(("row",))
        return True

    # ------------------------------------------------------------------ main
    def pack(self, *, step: int, dataset_id: str, rows: Sequence[ProcessedRow], n_carry: int = 0,
             label_docs: Sequence[Doc] | None = None, label_pool_indices: Sequence[int] | None = None,
             host_index: int = 0, n_hosts: int = 1, meta: Mapping[str, Any] | None = None,
             dry_run: bool = False, teacher_label_vecs: np.ndarray | None = None) -> PackResult:
        """Pack ``rows`` (the first ``n_carry`` are carried rows from the previous step of this dataset).

        ``dry_run`` runs the identical placement but skips array assembly (capacity studies on
        geometries whose static arrays would not fit in RAM); the batch then holds ``meta`` only."""
        t0 = time.perf_counter()
        g = self.g
        label_keys = None
        if label_docs is not None:
            label_keys = {d.c_key: i for i, d in enumerate(label_docs)}

        carry = list(rows[:n_carry])
        fresh = list(rows[n_carry:])
        ordered = carry[:]
        for i in range(0, len(fresh), self.lookahead):
            ordered.extend(sorted(fresh[i:i + self.lookahead], key=lambda r: -r.n_tokens))
        t1 = time.perf_counter()
        st, shipped, carried, dropped, label_truncated, n_label_offered = self._place(
            g, ordered, label_keys, label_docs, label_pool_indices, balance=False)
        if self.vision_balance and g.vision_buckets and st.vis_load and max(st.vis_load) > 0:
            # Best of two shard orders (placement is ~0.05 s; assembly is the cost): the least-loaded-first order
            # flattens independent images but chains of rows sharing an image (edit data: one source, many
            # targets) can pile onto the shard that got the shared image first (2026-09-26 offline check:
            # it2i__b120 1.11 -> 1.18 with least-loaded-first alone). Keep whichever layout has the lower peak.
            alt = self._place(g, ordered, label_keys, label_docs, label_pool_indices, balance=True)
            if max(alt[0].vis_load) < max(st.vis_load):
                st, shipped, carried, dropped, label_truncated, n_label_offered = alt
        t2 = time.perf_counter()
        if dry_run:
            batch = {"meta": self._meta(st, step=step, dataset_id=dataset_id, host_index=host_index,
                                        n_hosts=n_hosts)}
            batch["meta"]["dry_run"] = True
        else:
            batch = self._assemble(st, step=step, dataset_id=dataset_id, host_index=host_index, n_hosts=n_hosts)
            if self.teacher_dim > 0:
                batch.update(self._teacher_arrays(st, label_keys, teacher_label_vecs))
                batch["meta"]["counts"]["teacher_rows"] = int(batch["t_row_ok"].sum())
                batch["meta"]["counts"]["teacher_cols"] = int(batch["t_col_ok"].sum())
        t3 = time.perf_counter()
        counts = batch["meta"]["counts"]
        counts.update(label_pool_truncated=label_truncated, label_pool_offered=n_label_offered,
                      rows_offered=len(rows), rows_carried=len(carried),
                      rows_dropped=len(dropped), rows_shipped=len(shipped))
        if self.max_rows != g.rows:                   # only when capped: the meta of every other step stays as it was
            counts["rows_cap"] = self.max_rows
        stats = {"t_setup_ms": (t1 - t0) * 1e3, "t_pack_ms": (t2 - t1) * 1e3, "t_assemble_ms": (t3 - t2) * 1e3}
        if "assemble_ms" in batch["meta"]:
            stats["assemble_ms"] = batch["meta"].pop("assemble_ms")
        batch["meta"]["timing"] = stats
        if meta:
            batch["meta"].update(meta)
        assert len(shipped) + len(carried) + len(dropped) == len(rows)
        return PackResult(batch, shipped, carried, dropped, stats)

    def _place(self, g, ordered, label_keys, label_docs, label_pool_indices, *, balance: bool):
        """One placement pass over ``ordered`` -> (state, shipped, carried, dropped, label_truncated, n_label_offered)."""
        st = _State(g)
        shipped: list[ProcessedRow] = []
        carried: list[ProcessedRow] = []
        dropped: list[tuple[ProcessedRow, str]] = []
        fails = 0
        for k, row in enumerate(ordered):
            if len(st.rows) >= self.max_rows or fails >= self.max_consecutive_fail:
                carried.extend(ordered[k:])
                break
            empty = not st.rows
            if self._try_row(st, row, label_keys, label_docs, balance=balance):
                shipped.append(row)
                st.log.clear()
                fails = 0
            elif empty:
                dropped.append((row, "row_exceeds_empty_step"))
            else:
                carried.append(row)
                fails += 1
        # label-pool columns fill the capacity the rows left: optional negatives never displace a row
        # (a row's own positive label and label-valued negatives were already added as label columns)
        n_label_offered = 0
        label_truncated = 0
        if label_docs is not None:
            for idx in (label_pool_indices if label_pool_indices is not None else range(len(label_docs))):
                d = label_docs[int(idx)]
                if d.c_key in st.col_by_key:
                    continue
                n_label_offered += 1
                if len(st.cols) >= g.cols:
                    label_truncated += 1
                    continue
                di = st.place_doc(d, ROLE_LABEL, {}, balance=balance)
                if di is None:
                    label_truncated += 1
                    continue
                st.add_col(di, d.c_key, False, -1, True, True)
            st.log.clear()
        return st, shipped, carried, dropped, label_truncated, n_label_offered

    def _teacher_arrays(self, st: _State, label_keys: Mapping[int, int] | None,
                        label_vecs: np.ndarray | None) -> dict:
        """Teacher embeddings per row (its query) and per column: a row's positive column takes the row's
        ``teacher_p`` (identical content shares one column, so any of its rows gives the same vector); a label-pool
        column takes the label's vector (vocabulary order). Explicit negatives have none (``t_col_ok`` False)."""
        g, Dt = st.g, self.teacher_dim
        t_row = np.zeros((g.rows, Dt), np.float16)
        t_row_ok = np.zeros((g.rows,), bool)
        t_col = np.zeros((g.cols, Dt), np.float16)
        t_col_ok = np.zeros((g.cols,), bool)
        for r, ((_qd, pc, _qk), row) in enumerate(zip(st.rows, st.row_objs)):
            if row.teacher_q is not None:
                t_row[r], t_row_ok[r] = row.teacher_q[:Dt], True
            if row.teacher_p is not None and not t_col_ok[pc]:
                t_col[pc], t_col_ok[pc] = row.teacher_p[:Dt], True
        if label_vecs is not None and label_keys is not None:
            for c, (_d, ck, _ex, _ow, lab) in enumerate(st.cols):
                if lab and ck in label_keys:
                    t_col[c], t_col_ok[c] = label_vecs[label_keys[ck], :Dt], True
        return {"t_row": t_row, "t_row_ok": t_row_ok, "t_col": t_col, "t_col_ok": t_col_ok}

    def _meta(self, st: _State, *, step: int, dataset_id: str, host_index: int, n_hosts: int) -> dict:
        g = st.g
        return {"packer_version": PACKER_VERSION, "step": int(step), "dataset_id": dataset_id,
                "geometry_id": g.geometry_id, "host_index": int(host_index), "n_hosts": int(n_hosts),
                "vision_buckets": [list(e) for e in g.vision_buckets], "counts": st.counts(),
                "row_uids": [r.uid for r in st.row_objs], "row_record_keys": [r.record_key for r in st.row_objs]}

    # ------------------------------------------------------------------ arrays
    def _assemble(self, st: _State, *, step: int, dataset_id: str, host_index: int, n_hosts: int) -> dict:
        g = st.g
        B, L, D, R, C, S = g.n_bins, g.bin_len, g.max_docs, g.rows, g.cols, g.n_shards
        bps = g.bins_per_shard
        input_ids = np.full((B, L), PAD_ID, dtype=np.int32)
        segment_ids = np.zeros((B, L), dtype=np.int32)
        position_ids = np.zeros((3, B, L), dtype=np.int32)
        vti = np.full((B, L), -1, dtype=np.int32)
        doc_emb_pos = np.full((D,), -1, dtype=np.int32)
        doc_valid = np.zeros((D,), dtype=bool)
        doc_bin = np.full((D,), -1, dtype=np.int32)
        doc_start = np.full((D,), -1, dtype=np.int32)
        doc_len = np.zeros((D,), dtype=np.int32)
        doc_role = np.full((D,), -1, dtype=np.int8)
        ta = time.perf_counter()
        pool = self.pool
        vis = [((pool.acquire((n, p, PATCH_DIM_U8)) if pool is not None else np.zeros((n, p, PATCH_DIM_U8), np.uint8)),
                np.zeros((n, 3), dtype=np.int32), np.zeros((n,), dtype=bool)) for p, n in g.vision_buckets]
        tb = time.perf_counter()

        slot_of = {}
        for k, j, im, s in st.images:
            patches, grid, valid = vis[k]
            n_p = im.n_patches
            if im.patches is not None:
                if im.patches.shape != (n_p, PATCH_DIM_U8):
                    raise ValueError(f"image patches {im.patches.shape} != ({n_p}, {PATCH_DIM_U8})")
                patches[j, :n_p] = im.patches
            grid[j] = im.grid
            valid[j] = True
            slot_of[(s, im.slot_key)] = (k, j, im.n_tokens)

        tc = time.perf_counter()
        row_off = g.bucket_row_offsets
        per_shard = g.bucket_slots_per_shard
        F = g.vision_rows_per_shard
        n_text_cut = 0
        for di, (b, start, doc, role) in st.docs.items():
            n = doc.n_tokens
            end = start + n
            s = b // bps
            input_ids[b, start:end] = doc.ids
            segment_ids[b, start:end] = di + 1
            position_ids[:, b, start:end] = doc.positions
            doc_emb_pos[di] = b * L + end - 1
            doc_valid[di] = True
            doc_bin[di], doc_start[di], doc_len[di], doc_role[di] = b, start, n, role
            n_text_cut += doc.text_tokens_cut > 0
            if doc.image_slots:
                pads = np.flatnonzero(doc.ids == pf.IMAGE_PAD_ID)
                cursor = 0
                for key in doc.image_slots:
                    k, j, nt = slot_of[(s, key)]
                    base = s * F + row_off[k] + (j - s * per_shard[k]) * (g.vision_buckets[k][0] // PATCHES_PER_TOKEN)
                    run = pads[cursor:cursor + nt]
                    vti[b, start + run] = base + np.arange(nt, dtype=np.int32)
                    cursor += nt
                if cursor != pads.shape[0]:
                    raise AssertionError("image pad tokens do not match the document's images")

        td = time.perf_counter()
        row_valid = np.zeros((R,), dtype=bool)
        q_doc = np.zeros((R,), dtype=np.int32)
        pos_cid = np.full((R,), -1, dtype=np.int32)
        q_key = np.zeros((R,), dtype=np.int64)
        for i, (qd, pc, qk) in enumerate(st.rows):
            row_valid[i], q_doc[i], pos_cid[i], q_key[i] = True, qd, pc, qk
        c_doc = np.zeros((C,), dtype=np.int32)
        c_valid = np.zeros((C,), dtype=bool)
        c_key = np.zeros((C,), dtype=np.int64)
        c_is_explicit = np.zeros((C,), dtype=bool)
        c_owner = np.full((C,), -1, dtype=np.int32)
        c_is_label = np.zeros((C,), dtype=bool)
        for k, (d, ck, ex, ow, lab) in enumerate(st.cols):
            c_doc[k], c_valid[k], c_key[k], c_is_explicit[k], c_owner[k], c_is_label[k] = d, True, ck, ex, ow, lab

        meta = self._meta(st, step=step, dataset_id=dataset_id, host_index=host_index, n_hosts=n_hosts)
        meta["counts"]["docs_text_truncated"] = int(n_text_cut)
        meta["counts"]["vision_patches_per_shard"] = [int(x) for x in st.vis_load]
        # where the assembly's seconds go (host_split / host_bench read these through meta["timing"])
        meta["assemble_ms"] = {"alloc": (tb - ta) * 1e3, "vision_copy": (tc - tb) * 1e3, "docs": (td - tc) * 1e3,
                               "rows_cols": (time.perf_counter() - td) * 1e3,
                               "vision_bytes": int(sum(im.patches.nbytes for _, _, im, _ in st.images
                                                       if im.patches is not None))}
        out = {
            "input_ids": input_ids, "segment_ids": segment_ids, "position_ids": position_ids,
            "vision_token_index": vti, "doc_emb_pos": doc_emb_pos, "doc_valid": doc_valid, "doc_bin": doc_bin,
            "doc_start": doc_start, "doc_len": doc_len, "doc_role": doc_role,
            "row_valid": row_valid, "q_doc": q_doc, "pos_cid": pos_cid, "q_key": split_key64_np(q_key),
            "c_doc": c_doc, "c_valid": c_valid, "c_key": split_key64_np(c_key), "c_is_explicit": c_is_explicit,
            "c_owner": c_owner, "c_is_label_pool": c_is_label,
            "meta": meta,
        }
        for k, (patches, grid, valid) in enumerate(vis):
            kp, kg, kv = vision_keys(k)
            out[kp], out[kg], out[kv] = patches, grid, valid
        return out


# =========================================================================== shard views + reference index maps
def split_by_shard(batch: Mapping[str, Any], g: Geometry) -> dict[str, np.ndarray]:
    """The ``[S, ...]`` arrays a data-parallel step shards over its local chips (region ``s`` -> chip ``s``):
    ``input_ids`` / ``segment_ids`` / ``vision_token_index`` [S, B/S, L], ``position_ids`` [S, 3, B/S, L],
    ``doc_emb_pos`` / ``doc_valid`` [S, D/S], and per bucket ``vis{k}_*`` [S, N_k/S, ...]. ``vision_token_index``
    and ``doc_emb_pos`` come back SHARD-LOCAL (the per-shard offsets removed; -1 stays -1). The loss arrays (rows,
    columns) stay host-level; ``q_doc`` / ``c_doc`` index the host's [D] = shard-major concatenation."""
    S, bps, L = g.n_shards, g.bins_per_shard, g.bin_len
    out = {k: np.asarray(batch[k]).reshape(S, bps, L) for k in ("input_ids", "segment_ids")}
    shard = np.arange(S, dtype=np.int64)
    vti = np.asarray(batch["vision_token_index"], np.int64).reshape(S, bps, L)
    out["vision_token_index"] = np.where(vti >= 0, vti - (shard * g.vision_rows_per_shard)[:, None, None],
                                         -1).astype(np.int32)
    out["position_ids"] = np.ascontiguousarray(
        np.asarray(batch["position_ids"]).reshape(3, S, bps, L).transpose(1, 0, 2, 3))
    pos = np.asarray(batch["doc_emb_pos"], np.int64).reshape(S, g.docs_per_shard)
    out["doc_emb_pos"] = np.where(pos >= 0, pos - (shard * bps * L)[:, None], -1).astype(np.int32)
    out["doc_valid"] = np.asarray(batch["doc_valid"]).reshape(S, g.docs_per_shard)
    for k, (p, n) in enumerate(g.vision_buckets):
        kp, kg, kv = vision_keys(k)
        out[kp] = np.asarray(batch[kp]).reshape(S, n // S, p, PATCH_DIM_U8)
        out[kg] = np.asarray(batch[kg]).reshape(S, n // S, 3)
        out[kv] = np.asarray(batch[kv]).reshape(S, n // S)
    return out


def reference_vision_scatter(batch: Mapping[str, Any], g: Geometry, bucket_features: Sequence[np.ndarray]) -> np.ndarray:
    """Numpy reference of the vision -> token scatter, run shard by shard exactly as a data-parallel step
    does. ``bucket_features[k]``: merged vision outputs ``[N_k, P_k/4, dim]`` for bucket ``k`` (host order).
    Returns ``[B, L, dim]`` (zeros where ``vision_token_index < 0``)."""
    sh = split_by_shard(batch, g)
    S, bps = g.n_shards, g.bins_per_shard
    dim = int(bucket_features[0].shape[-1]) if len(bucket_features) else 1
    dtype = bucket_features[0].dtype if len(bucket_features) else np.float32
    out = np.zeros((S, bps, g.bin_len, dim), dtype=dtype)
    for s in range(S):
        table = np.concatenate([np.asarray(f).reshape(S, n // S, p // PATCHES_PER_TOKEN, dim)[s].reshape(-1, dim)
                                for f, (p, n) in zip(bucket_features, g.vision_buckets)]) \
            if len(bucket_features) else np.zeros((0, dim), dtype)
        vti = sh["vision_token_index"][s]
        m = vti >= 0
        out[s][m] = table[vti[m]]
    return out.reshape(g.n_bins, g.bin_len, dim)


def reference_doc_embeddings(batch: Mapping[str, Any], g: Geometry, hidden: np.ndarray) -> np.ndarray:
    """Numpy reference of the ``<embedding>`` readout: ``hidden [B, L, dim]`` -> ``[D, dim]`` (zeros for empty
    slots), gathered per shard at the shard-local ``doc_emb_pos``."""
    sh = split_by_shard(batch, g)
    S, bps, L = g.n_shards, g.bins_per_shard, g.bin_len
    dim = hidden.shape[-1]
    h = np.asarray(hidden).reshape(S, bps * L, dim)
    out = np.zeros((S, g.docs_per_shard, dim), dtype=h.dtype)
    for s in range(S):
        pos = sh["doc_emb_pos"][s]
        m = pos >= 0
        out[s][m] = h[s][pos[m]]
    return out.reshape(g.max_docs, dim)


# =========================================================================== loss glue
def batch_to_loss_inputs(batch: Mapping[str, Any], doc_embeddings) -> dict:
    """Per-document embeddings ``[D, dim]`` (numpy or JAX) -> ``openembed.losses.infonce_loss`` keyword inputs."""
    return {
        "z_q": doc_embeddings[batch["q_doc"]],
        "z_c": doc_embeddings[batch["c_doc"]],
        "row_valid": batch["row_valid"], "pos_cid": batch["pos_cid"], "q_key": batch["q_key"],
        "c_valid": batch["c_valid"], "c_key": batch["c_key"], "c_is_explicit": batch["c_is_explicit"],
        "c_owner": batch["c_owner"], "c_is_label_pool": batch["c_is_label_pool"],
    }


def concat_host_batches(batches: Sequence[Mapping[str, Any]], doc_embeddings: Sequence[np.ndarray]) -> dict:
    """Global loss inputs from per-host batches (what a multi-host train step does after all-gather):
    host ``h`` adds ``h * C`` to ``pos_cid``, ``h * R`` to ``c_owner`` and ``h * D`` to document indices."""
    zq, zc = [], []
    out = {k: [] for k in ("row_valid", "pos_cid", "q_key", "c_valid", "c_key", "c_is_explicit", "c_owner",
                           "c_is_label_pool")}
    for h, (b, emb) in enumerate(zip(batches, doc_embeddings)):
        R = b["row_valid"].shape[0]
        C = b["c_valid"].shape[0]
        zq.append(emb[b["q_doc"]])
        zc.append(emb[b["c_doc"]])
        out["row_valid"].append(b["row_valid"])
        out["pos_cid"].append(np.where(b["pos_cid"] >= 0, b["pos_cid"] + h * C, -1))
        out["q_key"].append(b["q_key"])
        out["c_valid"].append(b["c_valid"])
        out["c_key"].append(b["c_key"])
        out["c_is_explicit"].append(b["c_is_explicit"])
        out["c_owner"].append(np.where(b["c_owner"] >= 0, b["c_owner"] + h * R, -1))
        out["c_is_label_pool"].append(b["c_is_label_pool"])
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["z_q"] = np.concatenate(zq)
    res["z_c"] = np.concatenate(zc)
    return res


def check_batch(batch: Mapping[str, Any], g: Geometry) -> list[str]:
    """Contract checks (shapes, dtypes, shard locality, embedding tokens, index ranges). Empty list = valid."""
    p: list[str] = []
    B, L, D, R, C, S = g.n_bins, g.bin_len, g.max_docs, g.rows, g.cols, g.n_shards
    shapes = {"input_ids": (B, L), "segment_ids": (B, L), "position_ids": (3, B, L), "vision_token_index": (B, L),
              "doc_emb_pos": (D,), "doc_valid": (D,), "doc_bin": (D,), "row_valid": (R,), "q_doc": (R,),
              "pos_cid": (R,), "q_key": (R, 2), "c_doc": (C,), "c_valid": (C,), "c_key": (C, 2),
              "c_is_explicit": (C,), "c_owner": (C,), "c_is_label_pool": (C,)}
    for k, (plen, n) in enumerate(g.vision_buckets):
        kp, kg, kv = vision_keys(k)
        shapes.update({kp: (n, plen, PATCH_DIM_U8), kg: (n, 3), kv: (n,)})
    for k, shp in shapes.items():
        if k not in batch:
            p.append(f"missing {k}")
        elif tuple(batch[k].shape) != shp:
            p.append(f"{k} shape {batch[k].shape} != {shp}")
    extra = [k for k in batch if k.startswith("vis") and k not in shapes]
    if extra:
        p.append(f"vision keys not in the geometry: {extra}")
    if p:
        return p
    sh = split_by_shard(batch, g)
    dv = sh["doc_valid"]
    for s in range(S):
        pos = sh["doc_emb_pos"][s]
        if np.any(pos[~dv[s]] != -1):
            p.append(f"shard {s}: invalid docs must have doc_emb_pos -1")
        ids = sh["input_ids"][s].reshape(-1)
        good = pos[dv[s]]                                  # shard-local after split_by_shard
        if np.any(good < 0) or np.any(good >= ids.shape[0]) or not np.all(ids[np.clip(good, 0, ids.shape[0] - 1)] == pf.EMBEDDING_ID):
            p.append(f"shard {s}: doc_emb_pos does not point at <embedding> for every valid doc")
        bins = np.asarray(batch["doc_bin"]).reshape(S, -1)[s][dv[s]]
        if np.any(bins // g.bins_per_shard != s):
            p.append(f"shard {s}: a document slot of shard {s} lives in another shard's bins")
    rv = batch["row_valid"]
    if np.any(batch["pos_cid"][rv] < 0) or np.any(~batch["c_valid"][batch["pos_cid"][rv]]):
        p.append("valid rows must point at valid positive columns")
    if np.any(~batch["doc_valid"][batch["q_doc"][rv]]) or np.any(~batch["doc_valid"][batch["c_doc"][batch["c_valid"]]]):
        p.append("rows/columns reference invalid documents")
    vti = batch["vision_token_index"]
    is_pad = batch["input_ids"] == pf.IMAGE_PAD_ID
    if np.any((vti >= 0) != is_pad):
        p.append("vision_token_index must be set exactly on <|image_pad|> tokens")
    if g.vision_buckets and np.any(vti >= 0):
        # every referenced merged row belongs to a valid image slot of the SAME shard, within its tokens
        for s in range(S):
            live = np.zeros((g.vision_rows_per_shard,), dtype=bool)
            for k, (plen, n) in enumerate(g.vision_buckets):
                grid = sh[vision_keys(k)[1]][s]
                valid = sh[vision_keys(k)[2]][s]
                ntok = grid.prod(axis=1) // PATCHES_PER_TOKEN
                if np.any(valid != (ntok > 0)) or np.any(ntok * PATCHES_PER_TOKEN > plen):
                    p.append(f"shard {s} bucket {k}: grid_thw / valid mismatch or image larger than the slot")
                rows_per = plen // PATCHES_PER_TOKEN
                for j in np.flatnonzero(valid):
                    a = g.bucket_row_offsets[k] + int(j) * rows_per
                    live[a:a + int(ntok[j])] = True
            v = sh["vision_token_index"][s]
            ref = v[v >= 0]
            if np.any(ref < 0) or np.any(ref >= live.shape[0]) or \
                    not np.all(live[np.clip(ref, 0, max(live.shape[0] - 1, 0))]):
                p.append(f"shard {s}: vision_token_index points outside the shard's valid image rows")
    elif np.any(vti >= 0):
        p.append("vision_token_index set in a geometry without vision buckets")
    return p
