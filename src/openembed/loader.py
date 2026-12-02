"""OpenEmbedLoader: schedule-driven host intake for OpenEmbed Stage-1 with exact, never-skipping resume.

Pipeline on every host (one ``OpenEmbedLoader`` per host process)::

    StepSchedule (1 dataset per global step, identical on all hosts)
      -> lookahead window -> per-dataset DatasetStream (lazy; openembed.streams)
      -> producer: adapt + blocklist-checked raw records -> SampleProcessor (tokenize, decode, uint8 patches)
         inline (workers=0) or a spawn process pool (workers>0), bounded queues, pickle or shm transport
      -> per-dataset ready queue + carry -> StepPacker (openembed.packer; the batch contract lives there)
      -> batch dict + meta (MEASURED counts, resume snapshot, fingerprint, flags)

Determinism and resume
----------------------
* (step, dataset, geometry) is a pure function of the schedule: identical on all hosts.
* Batch COMPOSITION is not reproducible across runs (parallel decode order); what is guaranteed is
  that every record is consumed exactly once per epoch per host split, never dropped silently, and
  that resume never skips: ``batch["meta"]["resume"]`` is the snapshot to save when that batch is the
  last TRAINED one (:meth:`OpenEmbedLoader.state_dict` returns the last yielded one). It records, per
  active dataset, the exact in-flight records (shuffle buffer, worker queues, processed rows, carry)
  record-granular per shard (``openembed.streams``). Any snapshot of a batch at or before the last trained
  batch is safe (an older one replays the difference, never skips).
* ``fingerprint`` covers everything that decides data or shapes (A3): registry hash, geometry table,
  dataset->geometry map, max_pixels per geometry, label_pool_max/mode, k_train per dataset, prompt
  format / processor / packer / stream / adapter versions, tokenizer sha256, shard-list fingerprints,
  label vocab hashes, n_hosts (process_count) and the blocklist smoke flag. ``load_state_dict``
  refuses a different fingerprint.

Counting (A1, decision 4)
-------------------------
Per dataset: ``pulled = shipped + carried + dropped_oversized`` (checked every step); upstream
``raw_read = other_host + blocked + accepted`` (stream) and adapter/processor rejections are counted
by reason. ``pairs_seen`` = sum of MEASURED ``rows_valid``.

Scratch (A5): the loader writes no files. Shared-memory blocks are named from the run id digest,
host index and pid; startup logs each dataset's resolved shard count, split mode and first shard.

numpy only in this module (no TensorFlow, no JAX).
"""
from __future__ import annotations

import atexit
import collections
import concurrent.futures as cf
import dataclasses
import hashlib
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from openembed import adapters as A
from openembed import negatives as N
from openembed import prompt_format as pf
from openembed import streams as S
from openembed.geometry import GEOMETRY_VERSION, Geometry, check_registry_geometries, table_fingerprint, table_to_json
from openembed.packer import PACKER_VERSION, VISION_POOL, StepPacker
from openembed.processor import PROCESSOR_VERSION, PROMPT_FORMAT_VERSION, DocLimits, ImageData, ProcessedRow, RowRejected, \
    SampleProcessor
from openembed.registry import DatasetSpec, capped_shares, registry_hash
from openembed.schedule import StepSchedule

__all__ = ["LOADER_VERSION", "RESUME_SCHEMA", "LoaderConfig", "LoaderError", "OpenEmbedLoader", "process_raw_batch",
           "label_vocab_path", "load_label_vocab"]

LOADER_VERSION = "wemm_loader_v1"
RESUME_SCHEMA = "wemm_v1_data"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_LABEL_VOCAB_DIR = os.path.join(REPO_ROOT, "configs", "openembed", "label_vocab")


class LoaderError(RuntimeError):
    """Loader configuration, state or starvation error."""


@dataclass(frozen=True)
class LoaderConfig:
    seed: int = 0
    host_index: int = 0
    n_hosts: int = 1
    run_id: str = ""                          # keys shared-memory names (required with workers > 0)
    budget_pairs: float = 20_000_000.0        # epoch-cap budget for registry.capped_shares
    schedule_block: int = 1000
    schedule_run_length: int = 1       # >1 = a dataset runs for this many consecutive steps
    shares: Mapping[str, float] | None = None  # explicit shares (tests / smokes); default capped registry shares
    # dataset -> rows per host a step of it may hold, below its geometry's rows (openembed.run_plan: per-dataset pairs
    # per step). A capped step is a short step of the same static shapes. ``shares`` are shares of STEPS: the caller
    # that caps a dataset also raises its share by rows / cap (run_plan.step_shares), or the dataset sees fewer pairs.
    row_caps: Mapping[str, int] | None = None
    datasets: tuple[str, ...] | None = None    # restrict to these datasets (renormalized shares)
    lookahead_steps: int = 8
    idle_close_steps: int = 64
    candidate_margin: float = 0.10            # rows offered per step = R * (1 + margin) (+ carry)
    workers: int = 0                          # 0 = inline producer (same code path, synchronous)
    transport: str = "pickle"                 # "pickle" | "shm"
    max_pending_tasks_per_worker: int = 2
    raw_per_task: int = 16
    shuffle_buffer_default: int = 4096
    max_io_retries: int = 3                   # attempts - 1 per shard transfer; a long run wants more
    skip_unreadable_shards: bool = False      # record and move on instead of killing the job (long runs)
    shuffle_max_bytes: int = 1 << 30
    shuffle_max_age_factor: float = 4.0
    interleave_cycle: int = 16
    interleave_block: int = 16
    verify_crc: str = "auto"
    threaded_io: bool = False
    # How shard bytes are fetched (streams.make_byte_source). NOT a data knob: every source yields the same bytes.
    # "auto" = the google-cloud-storage client when OPENEMBED_GCS_CLIENT=1 (the TPU launcher), else `gcloud storage cat`.
    # 2026-09-22: the CLI costs 2.1 s per shard open on an idle host vs 0.07-0.22 s for the client.
    byte_source: str = "auto"
    allow_incomplete_blocklists: bool = False  # smoke flag: recorded in meta + fingerprint
    label_pool_max: int = 1024
    label_pool_mode: str = "global_partition"
    label_vocab_dir: str = DEFAULT_LABEL_VOCAB_DIR
    packer_lookahead: int = 256
    vision_balance: bool = False              # packer: spread images over a host's chips by patch load (batch layout changes)
    decode_mode: str = "exact"
    image_cache_bytes: int = 32 << 20          # per producer process (repeated images: VQA, composed sources)
    keep_last_offered: bool = False            # bench only: stash the rows handed to the packer,
                                               # so the SAME row objects can be repacked at another
                                               # bin_len (a shape comparison that repacks must not
                                               # re-sample, or it compares two different batches)
    resolve_threads: int = 16                  # parallel startup reads (shard lists + blocklists; gcloud CLI calls)
    snapshot_every_steps: int = 1
    starvation_raw_factor: int = 50           # raise when a dataset eats this many x R raw records without a row
    # distillation (2026-10-01): teacher embeddings of training rows (openembed.mining.teacher_rows outputs). Empty root =
    # off and nothing below changes; otherwise EVERY step's batch carries the teacher arrays (openembed.packer) and the rows
    # of the distilled datasets get their vectors (openembed.teacher_store). Recorded in the fingerprint only when on.
    teacher_root: str = ""
    teacher_datasets: tuple[str, ...] | None = None   # None = every scheduled dataset the root's MANIFEST.json lists
    teacher_dim: int = 1024
    teacher_allow_mismatch: bool = False
    # contamination policy (2026-10-01): a root of other blocklists (exact_items write: the middle policy) used for
    # the datasets its blocklists/_index.json names instead of the default root's (datasets_tree.gate). Empty = the
    # default lists everywhere. Recorded in the fingerprint only when set.
    contamination_overlay: str = ""

    def data_knobs(self) -> dict:
        keys = ("seed", "schedule_block", "schedule_run_length", "budget_pairs", "candidate_margin",
                "shuffle_buffer_default",
                "shuffle_max_bytes", "shuffle_max_age_factor", "interleave_cycle", "interleave_block", "verify_crc",
                "label_pool_max", "label_pool_mode", "packer_lookahead", "decode_mode")
        out = {k: getattr(self, k) for k in keys}
        if self.vision_balance:                       # only when on: the fingerprint of every existing run stays
            out["vision_balance"] = True
        if self.row_caps:                             # the same: only a run that caps a dataset carries the key
            out["row_caps"] = {str(k): int(v) for k, v in sorted(self.row_caps.items())}
        return out


def label_vocab_path(dataset_id: str, vocab_dir: str = DEFAULT_LABEL_VOCAB_DIR) -> str:
    return os.path.join(vocab_dir, dataset_id.replace("/", "__") + ".json")


def load_label_vocab(dataset_id: str, vocab_dir: str = DEFAULT_LABEL_VOCAB_DIR) -> N.LabelVocab:
    path = label_vocab_path(dataset_id, vocab_dir)
    if not os.path.exists(path):
        raise LoaderError(f"{dataset_id}: label pool active but no vocabulary at {path} "
                          f"(build with src/openembed/tools/build_label_vocab.py)")
    vocab = N.LabelVocab.load(path)
    if vocab.dataset_id != dataset_id:
        raise LoaderError(f"{path} is the vocabulary of {vocab.dataset_id}, not {dataset_id}")
    return vocab


# =========================================================================== worker side
_WORKER: dict | None = None
PARENT_POLL_S = 2.0                         # how often a producer worker checks that its parent is still alive


def _exit_with_parent(parent_pid: int | None, period: float = PARENT_POLL_S) -> None:
    """Exit this producer worker once ``parent_pid`` is no longer its parent (Linux; a no-op elsewhere).

    A SIGKILLed trainer never shuts its pool down and the workers wait on the call queue forever: 2026-09-22
    found 979 of them (1.44 TB RSS, 43-49 h old) on a v5p-64 pod. PR_SET_PDEATHSIG does not fix that:
    it fires when the THREAD that spawned the worker exits, and CPython spawns pool workers from whichever thread
    calls ``submit()`` -- in training the prep-prefetch thread, which exits while the pool is still in use
    (measured on Linux, Python 3.11 and 3.12: every worker killed with the trainer alive). ``getppid()`` changes
    only when the whole parent process is gone, so a daemon thread polls it. The up-front check covers a parent
    that died while we were starting."""
    if parent_pid is None or not sys.platform.startswith("linux"):
        return
    if os.getppid() != parent_pid:
        os._exit(0)

    def watch():
        while os.getppid() == parent_pid:
            time.sleep(period)
        os._exit(0)

    threading.Thread(target=watch, name="wemm-parent-watch", daemon=True).start()


def _write_payload(payload: dict, run_id: str, host_index: int) -> str:
    """Pickle the worker payload ONCE to a RAM-backed file. 2026-09-26: it was ~208 MB (the mined side-car negatives;
    ~30 MB since they are stored compactly, see negatives.CompactMinedSidecar),
    and pickling it into every spawned worker's pipe cost the producer thread ~4.4 s per worker (48 workers, spawned
    lazily by the first submits: ~3.5 min per run, and again for every replaced worker)."""
    base = "/dev/shm" if os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
    path = os.path.join(base, f"wemm_payload_{hashlib.sha1(run_id.encode()).hexdigest()[:10]}_h{host_index}_{os.getpid()}.pkl")
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def _unlink_quiet(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _worker_init(payload: dict) -> None:
    global _WORKER
    if "payload_path" in payload:                      # the real payload sits in a file (see _write_payload)
        with open(payload["payload_path"], "rb") as fh:
            payload = pickle.load(fh)
    _exit_with_parent(payload.get("parent_pid"))
    tok = payload.get("tokenizer") or pf.load_tokenizer(payload.get("tokenizer_path"))
    specs = payload["specs"]
    proc = SampleProcessor(specs, payload["instructions"], tok, limits=payload["limits"],
                           decode_pixels=payload.get("decode_pixels", True), decode_mode=payload["decode_mode"],
                           label_vocabs=payload.get("label_vocabs") or {},
                           image_cache_bytes=payload.get("image_cache_bytes", 0))
    _WORKER = {"proc": proc, "specs": specs, "instructions": payload["instructions"],
               "mined": payload.get("mined") or {}, "resolver": payload.get("resolver"),
               "transport": payload.get("transport", "pickle"), "shm_prefix": payload.get("shm_prefix", "w"),
               "shm_counter": 0}


def process_raw_batch(dataset_id: str, items: Sequence[tuple], worker: dict | None = None) -> list[tuple]:
    """Adapt + process raw records of one dataset. ``items`` = ``(key, uri, ordinal, payload, filters,
    skip_rows)``; returns ``(key, rows, rejected, adapter_stats)`` per record. Runs in producer workers
    and, unchanged, inline."""
    w = worker if worker is not None else _WORKER
    if w is None:
        raise LoaderError("producer worker not initialized")
    spec: DatasetSpec = w["specs"][dataset_id]
    proc: SampleProcessor = w["proc"]
    sidecar = w["mined"].get(dataset_id)
    out = []
    for key, uri, ordinal, payload, filters, skip_rows in items:
        ctx = A.AdapterContext().at(uri, ordinal, dict(filters))
        rows: list[ProcessedRow] = []
        rejected: collections.Counter = collections.Counter()
        skip = set(skip_rows)
        try:
            recs = list(A.adapt(spec, payload, instructions=w["instructions"], ctx=ctx))
        except Exception as e:  # noqa: BLE001 - a malformed record must not kill the host
            recs = []
            rejected[f"adapter_exception:{type(e).__name__}"] += 1
        for i, rec in enumerate(recs):
            if i in skip:
                continue
            try:
                row = proc.process(spec, rec, mined=sidecar.get(rec.record_key) if sidecar is not None else None,
                                   resolver=w.get("resolver"))
            except RowRejected as e:
                rejected[e.reason] += 1
                continue
            row.src = tuple(key)
            row.row_index = i
            rows.append(row)
        out.append((tuple(key), rows, dict(rejected), dict(ctx.stats)))
    _TASKS[0] += 1
    if worker is None and _WORKER_RELEASE > 0 and _TASKS[0] % _WORKER_RELEASE == 0:
        # Pool workers only. 2026-09-26: 48 workers held 32.9 GiB of which 25.0 GiB was memory they had already
        # freed (decode buffers, pickled results) and the preloaded tcmalloc kept; allocated = 6.5 GiB. Releasing
        # after every task brings them to 9-16 GiB but COSTS WALL CLOCK: against two baselines
        # +3.1% / +3.8% (48 workers re-faulting ~0.5 GiB per task compete with the transfers). Default off.
        from openembed import memcensus
        _RELEASE_S[0] += memcensus.malloc_trim()[1]
    if out and _WORKER_MEM:                            # diagnostic (OPENEMBED_WORKER_MEM=1): this worker's allocator state
        from openembed import memcensus
        st = memcensus.malloc_state() or {}
        out[-1][3]["mem"] = {"pid": os.getpid(), "rss": (memcensus.proc_rollup() or {}).get("rss"),
                             "allocated": st.get("allocated"), "free_retained": st.get("free_retained"),
                             "released": st.get("released"), "tasks": _TASKS[0],
                             "release_s": round(_RELEASE_S[0], 3)}
    if w.get("transport") == "shm":
        out = _to_shm(out, w)
    return out


_WORKER_MEM = os.environ.get("OPENEMBED_WORKER_MEM", "0") == "1"
_WORKER_RELEASE = int(os.environ.get("OPENEMBED_WORKER_RELEASE", "0") or 0)     # N > 0: release free memory every N tasks
_TASKS = [0]
_RELEASE_S = [0.0]


def _to_shm(results: list[tuple], w: dict) -> list[tuple]:
    """Move every image's patches into ONE shared-memory block; rows carry (offset, shape) instead."""
    from multiprocessing import resource_tracker, shared_memory
    images: dict[int, ImageData] = {}
    for _, rows, _, _ in results:
        for row in rows:
            for im in row.images.values():
                if im.patches is not None:
                    images.setdefault(id(im), im)
    total = sum(im.patches.nbytes for im in images.values())
    if total == 0:
        return results
    w["shm_counter"] += 1
    name = f"{w['shm_prefix']}{os.getpid():x}n{w['shm_counter']:x}"[:30]
    shm = shared_memory.SharedMemory(create=True, size=total, name=name)
    try:                                    # the receiver unlinks; keep the tracker from reporting a leak
        resource_tracker.unregister(shm._name, "shared_memory")  # noqa: SLF001
    except Exception:  # noqa: BLE001
        pass
    offsets, off = {}, 0
    for key, im in images.items():
        n = im.patches.nbytes
        np.frombuffer(shm.buf, dtype=np.uint8, count=n, offset=off)[:] = im.patches.reshape(-1)
        offsets[key] = (off, im.patches.shape)
        off += n
    new_results = []
    for key, rows, rej, stats in results:
        new_rows = []
        for row in rows:
            imgs = {}
            for slot, im in row.images.items():
                if id(im) in offsets:
                    imgs[slot] = dataclasses.replace(im, patches=("shm", name) + offsets[id(im)])
                else:
                    imgs[slot] = im
            new_rows.append(dataclasses.replace(row, images=imgs))
        new_results.append((key, new_rows, rej, stats))
    shm.close()
    return new_results


SHM_STATS: collections.Counter = collections.Counter()   # blocks attached / unlinked in this process


def _from_shm(results: list[tuple]) -> list[tuple]:
    from multiprocessing import shared_memory
    blocks: dict[str, Any] = {}
    try:
        for _, rows, _, _ in results:
            for row in rows:
                for slot, im in list(row.images.items()):
                    p = im.patches
                    if isinstance(p, tuple) and p and p[0] == "shm":
                        _, name, off, shape = p
                        if name not in blocks:
                            blocks[name] = shared_memory.SharedMemory(name=name)
                            SHM_STATS["attached"] += 1
                        n = int(np.prod(shape))
                        arr = np.frombuffer(blocks[name].buf, dtype=np.uint8, count=n, offset=off).reshape(shape).copy()
                        row.images[slot] = dataclasses.replace(im, patches=arr)
    finally:
        for blk in blocks.values():
            blk.close()
            try:
                blk.unlink()                       # also unregisters it from this process's resource tracker
                SHM_STATS["unlinked"] += 1
            except FileNotFoundError:
                pass
    return results


# =========================================================================== main process
@dataclass
class _Entry:
    offset: int
    shipped: set
    open: set = field(default_factory=set)
    done: bool = False


class _Tracker:
    """In-flight records of one dataset: dispatched and not every produced row shipped or dropped."""

    def __init__(self):
        self.inflight: dict[tuple, _Entry] = {}

    def dispatched(self, raw: S.RawRecord) -> None:
        self.inflight[raw.key] = _Entry(raw.offset, set(raw.skip_rows))

    def result(self, key: tuple, produced: Sequence[int]) -> None:
        e = self.inflight[key]
        e.done = True
        e.open.update(produced)
        if not e.open:
            del self.inflight[key]

    def resolve(self, row: ProcessedRow) -> None:
        e = self.inflight[tuple(row.src)]
        e.open.discard(row.row_index)
        e.shipped.add(row.row_index)
        if e.done and not e.open:
            del self.inflight[tuple(row.src)]

    def snapshot_map(self) -> dict:
        return {k: (e.offset, tuple(sorted(e.shipped))) for k, e in self.inflight.items()}

    def outstanding(self) -> int:
        return sum(1 for e in self.inflight.values() if not e.done)


class _Dataset:
    def __init__(self, spec: DatasetSpec, geometry: Geometry, shards: list[S.ShardRef], vision_balance: bool = False,
                 max_rows: int | None = None):
        self.spec = spec
        self.name = spec.name
        self.geometry = geometry
        self.rows = geometry.rows if max_rows is None else min(geometry.rows, int(max_rows))   # rows of one step
        self.shards = shards
        self.stream: S.DatasetStream | None = None
        self.saved_state: dict | None = None
        self.carry: list[ProcessedRow] = []
        self.ready: collections.deque[ProcessedRow] = collections.deque()
        self.tracker = _Tracker()
        self.counters: collections.Counter = collections.Counter()
        self.rows_per_raw = 1.0
        self.last_step_seen = -1
        self.suspended = False
        self.packer = StepPacker(geometry, pool=VISION_POOL, vision_balance=vision_balance,   # recycled vision arrays
                                 max_rows=max_rows)
        self.vocab: N.LabelVocab | None = None
        self.label_docs: list | None = None
        self.blocklist = None
        self.blocklist_complete = False
        self.no_row_raw = 0
        self.outstanding_raw = 0


def _digest(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


# Keys of the loader fingerprint that describe THIS process rather than the data configuration. On a pod every
# host but one legitimately differs from whichever host wrote the checkpoint metadata, so they must be dropped
# before any cross-host comparison. `process_count` deliberately stays in, so resuming onto a different pod
# size is still refused. Used by BOTH `load_state_dict` and `shared_fingerprint_digest`; splitting them is how
# the 2026-09-19 fix missed the second one.
HOST_LOCAL_FP_KEYS = ("host_index",)


def drop_host_keys(fp: Mapping) -> dict:
    return {k: v for k, v in fp.items() if k not in HOST_LOCAL_FP_KEYS}


class OpenEmbedLoader:
    """See the module docstring. ``next_batch()`` yields one per-host batch per global step."""

    def __init__(self, specs: Sequence[DatasetSpec], instructions: Mapping[str, str],
                 geometries: Mapping[str, Geometry], config: LoaderConfig, *,
                 lister: S.Lister | None = None, source: S.ByteSource | None = None,
                 blocklist_factory: Callable[[str], Any] | None = None, tokenizer=None,
                 tokenizer_path: str | None = None, mined: Mapping[str, N.MinedSidecar] | None = None,
                 resolver: N.ImageNegResolver | None = None, state: Mapping | None = None,
                 log: Callable[[str], None] | None = print):
        self.cfg = config
        if not 0 <= config.host_index < config.n_hosts:
            raise LoaderError(f"host_index {config.host_index} outside [0, {config.n_hosts})")
        if config.workers > 0 and not config.run_id:
            raise LoaderError("run_id is required with producer workers (it keys shared-memory names)")
        if config.transport not in ("pickle", "shm"):
            raise LoaderError(f"transport must be pickle or shm, got {config.transport!r}")
        if config.byte_source not in S.BYTE_SOURCES:
            raise LoaderError(f"byte_source must be one of {S.BYTE_SOURCES}, got {config.byte_source!r}")
        self.log = log or (lambda msg: None)
        self.all_specs = tuple(specs)
        self.instructions = dict(instructions)
        self.registry_hash = registry_hash(self.all_specs, self.instructions)
        self.geometries = dict(geometries)
        self.source = source or S.make_byte_source(config.byte_source)
        self.lister = lister or S.default_lister(self.source)   # client lister with the client source (2026-09-26)
        self.tokenizer_path = tokenizer_path or pf.DEFAULT_TOKENIZER_PATH
        with open(self.tokenizer_path, "rb") as fh:
            self.tokenizer_sha256 = hashlib.sha256(fh.read()).hexdigest()
        self.tok = tokenizer or pf.load_tokenizer(self.tokenizer_path)
        self.mined = dict(mined or {})
        self.resolver = resolver

        # ---- schedule
        by_name = {s.name: s for s in self.all_specs}
        if config.shares is not None:
            shares = dict(config.shares)
        else:
            shares = capped_shares(self.all_specs, config.budget_pairs)
        if config.datasets is not None:
            shares = {n: shares[n] for n in config.datasets}
        unknown = [n for n in shares if n not in by_name]
        if unknown:
            raise LoaderError(f"shares name unknown datasets: {unknown}")
        self.shares = {n: float(v) for n, v in shares.items() if v > 0}
        caps = dict(config.row_caps or {})
        bad = [f"{n}={v!r}" for n, v in caps.items()
               if n not in self.shares or isinstance(v, bool) or not isinstance(v, int) or v < 1]
        if bad:
            raise LoaderError(f"row_caps: not a scheduled dataset or not a positive int: {bad}")
        self.specs = {n: by_name[n] for n in sorted(self.shares)}
        # mined side-cars (M6): datasets naming "mined" as a negative source read them from the mined root
        # ($B/v2data/mined/<id>/, env OPENEMBED_MINED_ROOT) unless the caller passed them explicitly (tests).
        self.mined_fingerprint: dict[str, dict] = {}
        if mined is None:
            from openembed.mining.sidecar import default_mined_sidecars
            self.mined, self.mined_fingerprint = default_mined_sidecars(self.specs.values(), source=self.source,
                                                                        log=self.log)
        # Keep only what a training row reads (the negatives' texts / image refs), in flat buffers: this dict goes
        # into EVERY decode worker (2026-09-26: 1.31 GiB each as parsed entries, 63 GiB per host for 48 workers).
        self.mined = N.compact_sidecars(self.mined)
        self.schedule = StepSchedule(self.shares, config.seed, self.registry_hash, config.schedule_block,
                                     run_length=config.schedule_run_length)
        self.dataset_geometry = check_registry_geometries(self.specs.values(), self.geometries, enabled_only=False)

        # ---- datasets: shards, blocklists, label vocabularies (logged; A5)
        self.incomplete_blocklists: list[str] = []
        self._ds: dict[str, _Dataset] = {}
        factory = blocklist_factory
        self.contamination_overlay = None
        if config.contamination_overlay:
            from openembed.datasets_tree.gate import ContaminationOverlay
            self.contamination_overlay = ContaminationOverlay(config.contamination_overlay, self.lister.read_text)
            self.log(f"[wemm-loader h{config.host_index}] contamination overlay {self.contamination_overlay.root} "
                     f"(policy {self.contamination_overlay.policy} {self.contamination_overlay.policy_version}): "
                     f"{len(self.contamination_overlay.datasets)} datasets")
        if factory is None:
            # card-aware default: canonical-tree datasets whose card certifies contamination removal at build (or a
            # verified relocation) are gated by their card; everything else by its DatasetBlocklist, as before.
            from openembed.datasets_tree.gate import tree_blocklist_factory
            factory = tree_blocklist_factory(self.specs, self.lister, overlay=self.contamination_overlay)
        elif self.contamination_overlay is not None:
            raise LoaderError("contamination_overlay needs the default (tree) blocklist factory")
        limits = {}

        def load_blocklist(name):
            """factory(name) + require_complete() of one dataset, side-effect free: (blocklist, complete, error)."""
            try:
                bl = factory(name)
            except Exception as e:  # noqa: BLE001
                return None, False, e
            try:
                bl.require_complete()
                return bl, True, None
            except Exception as e:  # noqa: BLE001
                return bl, False, e

        # Both startup reads go through the lister (card.json / manifests / blocklists: `gcloud storage cat`,
        # ~2 s per call), so they run on the pool; the loop below applies the results IN ORDER (same logs, same
        # errors, same insertion order). 2026-09-24: the blocklists were read serially -- 87 datasets took 8.5 min
        # (before the first step).
        with cf.ThreadPoolExecutor(max_workers=max(1, config.resolve_threads)) as pool:
            resolved = dict(zip(self.specs, pool.map(lambda sp: S.resolve_dataset_shards(sp, self.lister),
                                                     self.specs.values())))
            blocklists = dict(zip(self.specs, pool.map(load_blocklist, list(self.specs))))
        for name, spec in self.specs.items():
            g = self.geometries[spec.geometry]
            shards = resolved[name]
            ds = _Dataset(spec, g, shards, vision_balance=config.vision_balance, max_rows=caps.get(name))
            mode = S.split_mode_for(len(shards), config.n_hosts)
            self.log(f"[wemm-loader h{config.host_index}/{config.n_hosts}] {name}: {len(shards)} shards, split={mode}, "
                     f"geometry={g.geometry_id}, first={shards[0].uri}"
                     + (f", rows per step {ds.rows} of {g.rows}" if ds.rows != g.rows else ""))
            bl, complete, err = blocklists[name]
            if bl is None:                                                  # the factory itself failed
                if isinstance(err, LoaderError):
                    raise err
                if not config.allow_incomplete_blocklists:             # missing summary
                    raise LoaderError(f"{name}: no blocklist ({err}); gate G2 requires one") from None
                self.incomplete_blocklists.append(name)
                ds.blocklist = None
            else:
                if complete:
                    ds.blocklist_complete = True
                else:
                    if not config.allow_incomplete_blocklists:
                        raise LoaderError(f"{name}: blocklist not complete ({err}); gate G2 requires it "
                                          f"(allow_incomplete_blocklists is a smoke-only flag)") from None
                    self.incomplete_blocklists.append(name)
                ds.blocklist = bl
            if N.label_pool_active(spec):
                ds.vocab = load_label_vocab(name, config.label_vocab_dir)
            limits[name] = DocLimits.from_geometry(g)
            self._ds[name] = ds
        if self.incomplete_blocklists:
            self.log(f"[wemm-loader h{config.host_index}] WARNING allow_incomplete_blocklists: "
                     f"{len(self.incomplete_blocklists)} dataset(s) without a complete blocklist: "
                     f"{self.incomplete_blocklists}")
        self.overlay_not_applied: list[str] = []
        self.foreign_policy_datasets: list[str] = []
        if self.contamination_overlay is None and factory is not blocklist_factory:
            # rewritten datasets rebuilt under another policy's lists (the middle policy, 2026-10-02) while the
            # datasets gated at load time still read the default lists: a mixed policy unless the overlay is set
            from openembed.contamination import blocklist as BLK
            from openembed.datasets_tree import gate as GT
            default = (GT.CONTAMINATION_ROOT or BLK.ROOT).rstrip("/")
            roots = {n: GT.policy_root(d.blocklist) for n, d in self._ds.items() if d.blocklist is not None}
            self.foreign_policy_datasets = sorted(n for n, r in roots.items() if r and r != default)
            if self.foreign_policy_datasets:
                others = sorted({roots[n] for n in self.foreign_policy_datasets})
                self.log(f"[wemm-loader h{config.host_index}] WARNING mixed contamination policy: "
                         f"{len(self.foreign_policy_datasets)} dataset(s) were built with the lists under {others}; "
                         f"the others read {default} (set contamination_overlay to one of {others} to apply it "
                         f"everywhere): {self.foreign_policy_datasets}")
        if self.contamination_overlay is not None:
            from openembed.datasets_tree.gate import policy_root
            ov = self.contamination_overlay
            self.overlay_not_applied = sorted(
                n for n in self.specs if n in ov.datasets and self._ds[n].blocklist is not None
                and policy_root(self._ds[n].blocklist) != ov.root)
            if self.overlay_not_applied:                # rewritten datasets not rebuilt with the overlay root yet
                self.log(f"[wemm-loader h{config.host_index}] WARNING contamination overlay not applied to "
                         f"{len(self.overlay_not_applied)} dataset(s) (their build applied another list): "
                         f"{self.overlay_not_applied}")

        # ---- teacher embeddings (distillation): loaded here, attached to rows in the main process before packing
        self.teacher = None
        if config.teacher_root:
            from openembed.teacher_store import TeacherStore, dataset_identity
            names = self._teacher_dataset_names(config)
            self.teacher = TeacherStore(
                config.teacher_root, names, dim=config.teacher_dim, registry_hash=self.registry_hash,
                dataset_identities={n: dataset_identity(self.specs[n], self.instructions) for n in names},
                shards_fingerprints={n: S.shards_fingerprint(self._ds[n].shards) for n in names},
                label_vocab_sha256={n: self._ds[n].vocab.sha256 for n in names if self._ds[n].vocab is not None},
                allow_mismatch=config.teacher_allow_mismatch, log=self.log)
            for d in self._ds.values():
                d.packer.teacher_dim = int(config.teacher_dim)

        self._payload = {"specs": self.specs, "instructions": self.instructions, "limits": limits,
                         "decode_mode": config.decode_mode, "tokenizer_path": self.tokenizer_path,
                         "label_vocabs": {n: d.vocab for n, d in self._ds.items() if d.vocab is not None},
                         "image_cache_bytes": config.image_cache_bytes, "mined": self.mined,
                         "resolver": resolver, "transport": config.transport,
                         "shm_prefix": "w" + hashlib.sha1(f"{config.run_id}|{config.host_index}".encode()).hexdigest()[:8]
                         + f"h{config.host_index:x}p"}
        self._inline_worker = None
        self._payload_path: str | None = None
        self.worker_mem: dict[int, dict] = {}
        self._pool: cf.ProcessPoolExecutor | None = None
        self._pending: dict[cf.Future, str] = {}
        if config.workers > 0:
            # parent_pid goes to the pool workers only (they exit when this process dies); the inline worker
            # below runs IN this process and must not watch anything.
            self._payload_path = _write_payload(dict(self._payload, parent_pid=os.getpid()), config.run_id,
                                                config.host_index)
            atexit.register(_unlink_quiet, self._payload_path)
            self._pool = cf.ProcessPoolExecutor(max_workers=config.workers, mp_context=mp.get_context("spawn"),
                                                initializer=_worker_init,
                                                initargs=({"payload_path": self._payload_path},))
        else:
            inline = dict(self._payload, tokenizer=self.tok)
            global _WORKER
            saved = _WORKER
            _worker_init(inline)
            self._inline_worker = _WORKER
            _WORKER = saved
        self._label_proc = SampleProcessor(self.specs, self.instructions, self.tok, limits=limits, decode_pixels=False)

        self.step = 0
        self.pairs_seen = 0
        self._last_snapshot: dict | None = None
        self._fingerprint = self._build_fingerprint()
        self.fingerprint_digest = _digest(self._fingerprint)
        # Same fingerprint with the per-process keys removed. Anything that is SAVED and later compared on a
        # different host must use this one: `fingerprint_digest` embeds host_index, so a checkpoint written by
        # one process rejects every other process on resume. 2026-09-20: that is exactly what
        # "checkpoint fingerprint mismatch in ['loader_fingerprint_digest']" was, and it read as a stall at
        # `loader ready` because all 8 hosts raised SystemExit at the same moment and the coordination service
        # took 300 s to give up.
        self.shared_fingerprint_digest = _digest(drop_host_keys(self._fingerprint))
        if state is not None:
            self.load_state_dict(state)

    def _teacher_dataset_names(self, config: LoaderConfig) -> list[str]:
        if config.teacher_datasets is not None:
            unknown = [n for n in config.teacher_datasets if n not in self._ds]
            if unknown:
                raise LoaderError(f"teacher_datasets not scheduled in this run: {unknown}")
            return list(config.teacher_datasets)
        from openembed.teacher_store import _read_json
        man = _read_json(config.teacher_root.rstrip("/") + "/MANIFEST.json")
        return [d["dataset_id"] for d in man.get("complete", []) if d["dataset_id"] in self._ds]

    # ------------------------------------------------------------------ fingerprint / state
    def _build_fingerprint(self) -> dict:
        fp = self._fingerprint_base()
        if self.mined_fingerprint:                  # only present when a dataset ships mined side-car negatives
            fp["mined_sidecars"] = json.loads(json.dumps(self.mined_fingerprint, sort_keys=True))
        if self.teacher is not None:                # only present when the run distils
            fp["teacher"] = self.teacher.fingerprint()
        if self.contamination_overlay is not None:  # only present when another contamination policy is read
            fp["contamination_overlay"] = {**self.contamination_overlay.fingerprint(),
                                           "not_applied": list(self.overlay_not_applied)}
        return fp

    def _fingerprint_base(self) -> dict:
        return {
            "resume_schema": RESUME_SCHEMA,
            "versions": {"loader": LOADER_VERSION, "packer": PACKER_VERSION, "processor": PROCESSOR_VERSION,
                         "prompt_format": PROMPT_FORMAT_VERSION, "streams": S.STREAMS_VERSION,
                         "adapters": A.ADAPTER_VERSION, "geometry": GEOMETRY_VERSION},
            "registry_hash": self.registry_hash,
            "shares_digest": _digest(self.shares),
            "geometry_table_fingerprint": table_fingerprint(self.geometries),
            "geometries": table_to_json(self.geometries),
            "dataset_geometry": self.dataset_geometry,
            "max_pixels": {gid: g.max_pixels for gid, g in sorted(self.geometries.items())},
            "label_pool_max": self.cfg.label_pool_max, "label_pool_mode": self.cfg.label_pool_mode,
            "k_train": {n: [s.k_train_text, s.k_train_image] for n, s in self.specs.items()},
            "tokenizer_sha256": self.tokenizer_sha256,
            "process_count": self.cfg.n_hosts, "host_index": self.cfg.host_index,
            "sources": {n: S.shards_fingerprint(d.shards) for n, d in self._ds.items()},
            "label_vocab_sha256": {n: d.vocab.sha256 for n, d in self._ds.items() if d.vocab is not None},
            "data_knobs": self.cfg.data_knobs(),
            "allow_incomplete_blocklists": self.cfg.allow_incomplete_blocklists,
            "incomplete_blocklists": sorted(self.incomplete_blocklists),
        }

    def fingerprint(self) -> dict:
        return json.loads(json.dumps(self._fingerprint))

    def state_dict(self) -> dict | None:
        """Snapshot of the most recently yielded batch (``None`` before the first batch)."""
        return self._last_snapshot

    def load_state_dict(self, state: Mapping) -> None:
        if state.get("schema") != RESUME_SCHEMA:
            raise LoaderError(f"resume schema {state.get('schema')!r} != {RESUME_SCHEMA}")
        theirs = state.get("fingerprint", {})
        mine = drop_host_keys(self._fingerprint)
        theirs_cmp = drop_host_keys(theirs)
        if _digest(theirs_cmp) != _digest(mine):
            diff = sorted(k for k in set(theirs_cmp) | set(mine) if theirs_cmp.get(k) != mine.get(k))
            raise LoaderError(f"resume fingerprint mismatch in {diff}")
        if self.step != 0 or any(d.stream is not None for d in self._ds.values()):
            raise LoaderError("load_state_dict must be called before the first batch")
        self.step = int(state["next_step"])
        self.pairs_seen = int(state["pairs_seen"])
        for name, entry in state["datasets"].items():
            ds = self._ds[name]
            ds.saved_state = entry["stream"]
            c = collections.Counter(entry["counters"])
            # carried rows at snapshot time come back as fresh pulls: keep pulled = shipped + dropped + carry
            c["pulled"] = c["shipped"] + c["dropped_oversized"]
            c["carried"] = 0
            ds.counters = c
        self.resumed_from = state

    # ------------------------------------------------------------------ streams
    def _stream(self, ds: _Dataset) -> S.DatasetStream:
        if ds.stream is None:
            cfg = self.cfg
            ds.stream = S.DatasetStream(
                ds.name, ds.shards, seed=cfg.seed, host_index=cfg.host_index, n_hosts=cfg.n_hosts,
                source=self.source, blocklist=ds.blocklist,
                allow_unscanned_shards=cfg.allow_incomplete_blocklists and not ds.blocklist_complete,
                cycle=cfg.interleave_cycle, block=cfg.interleave_block,
                shuffle_buffer=ds.spec.shuffle_buffer or cfg.shuffle_buffer_default,
                shuffle_max_bytes=cfg.shuffle_max_bytes, max_age_factor=cfg.shuffle_max_age_factor,
                verify=cfg.verify_crc, state=ds.saved_state, threaded=cfg.threaded_io,
                max_io_retries=cfg.max_io_retries, skip_unreadable_shards=cfg.skip_unreadable_shards)
            ds.saved_state = None
        if ds.suspended:
            ds.suspended = False
        return ds.stream

    def _window(self, step: int) -> list[str]:
        return [self.schedule.dataset_for_step(step + i) for i in range(max(1, self.cfg.lookahead_steps))]

    def _maintain(self, step: int, window: Sequence[str]) -> None:
        for name in window:
            self._ds[name].last_step_seen = step
        for ds in self._ds.values():
            if ds.stream is not None and not ds.suspended and step - ds.last_step_seen > self.cfg.idle_close_steps:
                ds.stream.suspend()
                ds.suspended = True
                ds.counters["suspends"] += 1

    # ------------------------------------------------------------------ production
    def _need_rows(self, ds: _Dataset, n_steps: int) -> float:
        per_step = ds.rows * (1.0 + self.cfg.candidate_margin)
        have = len(ds.carry) + len(ds.ready) + ds.outstanding_raw * ds.rows_per_raw
        return n_steps * per_step - have

    def _max_pending(self) -> int:
        return max(1, self.cfg.workers * self.cfg.max_pending_tasks_per_worker)

    def _dispatch(self, ds: _Dataset, n_raw: int) -> None:
        st = self._stream(ds)
        items = []
        for _ in range(n_raw):
            raw = st.next()
            ds.tracker.dispatched(raw)
            items.append((raw.key, raw.uri, raw.ordinal, raw.payload, raw.filters, raw.skip_rows))
        ds.counters["raw_dispatched"] += len(items)
        ds.outstanding_raw += len(items)
        if self._pool is None:
            self._on_results(ds.name, process_raw_batch(ds.name, items, self._inline_worker))
        else:
            fut = self._pool.submit(process_raw_batch, ds.name, items)
            self._pending[fut] = ds.name

    def _collect(self, block: bool) -> int:
        if not self._pending:
            return 0
        done, _ = cf.wait(list(self._pending), timeout=None if block else 0, return_when=cf.FIRST_COMPLETED)
        for fut in done:
            name = self._pending.pop(fut)
            results = fut.result()
            if self.cfg.transport == "shm":
                results = _from_shm(results)
            self._on_results(name, results)
        return len(done)

    def _on_results(self, name: str, results: list[tuple]) -> None:
        ds = self._ds[name]
        n_rows = 0
        for key, rows, rejected, stats in results:
            ds.tracker.result(tuple(key), [r.row_index for r in rows])
            ds.ready.extend(rows)
            n_rows += len(rows)
            for reason, n in rejected.items():
                ds.counters[f"rows_rejected:{reason}"] += n
            for k, v in stats.items():
                if k.startswith(("drop:", "invalid:", "skip:")) or k in ("raw", "emit"):
                    ds.counters[f"adapter:{k}"] += v
                elif k == "mem":                      # OPENEMBED_WORKER_MEM=1: latest allocator state per worker
                    self.worker_mem[v["pid"]] = v
        ds.counters["raw_results"] += len(results)
        ds.outstanding_raw -= len(results)
        ds.counters["rows_produced"] += n_rows
        if results:
            ds.rows_per_raw = 0.8 * ds.rows_per_raw + 0.2 * max(n_rows / len(results), 0.05)
        ds.no_row_raw = 0 if n_rows else ds.no_row_raw + len(results)

    def _pump(self, step: int, window: Sequence[str]) -> bool:
        """Dispatch raw records so every dataset in the lookahead window has its rows coming."""
        self._collect(block=False)
        dispatched = False
        for name, n_steps in collections.Counter(window).items():
            ds = self._ds[name]
            while self._need_rows(ds, n_steps) > 0 and len(self._pending) < self._max_pending():
                want = math.ceil(self._need_rows(ds, n_steps) / max(ds.rows_per_raw, 0.05))
                self._dispatch(ds, max(1, min(self.cfg.raw_per_task, want)))
                dispatched = True
                if ds.no_row_raw > self.cfg.starvation_raw_factor * ds.geometry.rows:
                    raise LoaderError(f"{name}: {ds.no_row_raw} raw records produced no row (all rejected?)")
        return dispatched

    # ------------------------------------------------------------------ steps
    def _label_pool(self, ds: _Dataset, step: int):
        if ds.vocab is None:
            return None, None
        if ds.label_docs is None:
            ds.label_docs = [self._label_proc.label_doc(ds.spec, lab) for lab in ds.vocab.labels]
        idx = N.label_pool_assignment(len(ds.vocab.labels), self.cfg.label_pool_max, seed=self.cfg.seed, step=step,
                                      dataset_id=ds.name, host_index=self.cfg.host_index, n_hosts=self.cfg.n_hosts,
                                      mode=self.cfg.label_pool_mode)
        return ds.label_docs, idx

    def next_batch(self) -> dict:
        step = self.step
        name = self.schedule.dataset_for_step(step)
        ds = self._ds[name]
        window = self._window(step)
        self._maintain(step, window)
        R = ds.rows                                   # the geometry's rows, or the dataset's cap below them
        target = R + max(1, int(math.ceil(R * self.cfg.candidate_margin)))
        t0 = time.perf_counter()
        while len(ds.carry) + len(ds.ready) < target:
            if not self._pump(step, window) and not self._collect(block=True):
                if not self._pending:
                    self._dispatch(ds, self.cfg.raw_per_task)
            if ds.no_row_raw > self.cfg.starvation_raw_factor * ds.geometry.rows:
                raise LoaderError(f"{name}: {ds.no_row_raw} raw records produced no row (all rejected?)")
        wait_s = time.perf_counter() - t0
        n_fresh = max(0, min(len(ds.ready), target - len(ds.carry)))
        fresh = [ds.ready.popleft() for _ in range(n_fresh)]
        offered = ds.carry + fresh
        if self.cfg.keep_last_offered:
            self.last_offered = list(offered)
            self.last_geometry = ds.geometry
        label_docs, label_idx = self._label_pool(ds, step)
        teacher_labels = None
        if self.teacher is not None:
            self.teacher.attach(name, offered)
            teacher_labels = self.teacher.label_vectors(name)
        res = ds.packer.pack(step=step, dataset_id=name, rows=offered, n_carry=len(ds.carry), label_docs=label_docs,
                             label_pool_indices=label_idx, host_index=self.cfg.host_index, n_hosts=self.cfg.n_hosts,
                             teacher_label_vecs=teacher_labels)
        for row in res.shipped:
            ds.tracker.resolve(row)
        for row, reason in res.dropped:
            ds.tracker.resolve(row)
            ds.counters[f"dropped:{reason}"] += 1
        ds.carry = res.carried
        c = ds.counters
        c["pulled"] += len(fresh)
        c["shipped"] += len(res.shipped)
        c["dropped_oversized"] += len(res.dropped)
        c["carried"] = len(ds.carry)
        c["steps"] += 1
        if c["pulled"] != c["shipped"] + c["carried"] + c["dropped_oversized"]:
            raise AssertionError(f"{name}: conservation violated {dict(c)}")
        counts = res.batch["meta"]["counts"]
        self.pairs_seen += counts["rows_valid"]
        self._pump(step + 1, self._window(step + 1))          # keep the next steps' rows coming
        meta = res.batch["meta"]
        meta.update({
            "loader_version": LOADER_VERSION, "fingerprint_digest": self.fingerprint_digest,
            "flags": {"allow_incomplete_blocklists": self.cfg.allow_incomplete_blocklists,
                      "incomplete_blocklists": list(self.incomplete_blocklists)},
            "pairs_seen": self.pairs_seen, "data_wait_s": wait_s,
            "dataset_counters": dict(c), "stream_counters": dict(ds.stream.counters) if ds.stream else {},
            "producer": {"pending_tasks": len(self._pending),
                         "ready_rows": {n: len(d.ready) for n, d in self._ds.items() if d.ready}},
        })
        if (step + 1) % max(1, self.cfg.snapshot_every_steps) == 0 or self._last_snapshot is None:
            meta["resume"] = self._snapshot(step)
            self._last_snapshot = meta["resume"]
        else:
            meta["resume"] = self._last_snapshot
        self.step = step + 1
        return res.batch

    def __iter__(self):
        while True:
            yield self.next_batch()

    def _snapshot(self, step: int) -> dict:
        datasets = {}
        for name, ds in self._ds.items():
            if ds.stream is not None:
                stream_state = ds.stream.snapshot(ds.tracker.snapshot_map())
            elif ds.saved_state is not None:
                stream_state = ds.saved_state
            else:
                continue
            datasets[name] = {"stream": stream_state, "counters": dict(ds.counters)}
        return {"schema": RESUME_SCHEMA, "next_step": step + 1, "pairs_seen": self.pairs_seen,
                "host_index": self.cfg.host_index, "n_hosts": self.cfg.n_hosts,
                "fingerprint": self.fingerprint(), "datasets": datasets}

    def close(self) -> None:
        for ds in self._ds.values():
            if ds.stream is not None:
                ds.stream.close()
        if self._pool is not None:
            for fut in list(self._pending):
                try:
                    res = fut.result(timeout=60)
                    if self.cfg.transport == "shm":
                        _from_shm(res)                      # unlink blocks
                except Exception:  # noqa: BLE001
                    pass
            self._pending.clear()
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if getattr(self, "_payload_path", None):
            _unlink_quiet(self._payload_path)
            self._payload_path = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
