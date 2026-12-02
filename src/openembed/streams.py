"""Per-dataset raw-record streams: deterministic sources, host split, interleave, shuffle, EXACT resume.

A :class:`DatasetStream` yields :class:`RawRecord` (serialized ``tf.train.Example`` + its physical
position) for one dataset on one host, forever (epoch after epoch). Everything that decides WHICH
record comes next is a pure function of ``(seed, dataset, host, n_hosts, resolved shard list, state)``.

Sources (:func:`resolve_dataset_shards`)
---------------------------------------
Registry sources in registry order; a glob or directory lists sorted object names; a ``.txt``
manifest is honoured line by line; ``#src=`` filters travel with every shard and are applied by the
adapter (records failing them are still counted physically). Duplicate shard URIs in one dataset
raise. The shard index used everywhere below is the position in this resolved list.

Host split (:func:`epoch_shard_order`, :func:`record_host`)
----------------------------------------------------------
``split_mode = "shard"`` when ``n_shards >= 2 * n_hosts``: every epoch permutes the shard list with
``(seed, dataset, epoch)`` and host ``h`` reads ``perm[h::n_hosts]``. Otherwise ``"record"``: every
host reads all shards (in its own per-epoch order) and keeps a record iff ``record_host(seed,
dataset, epoch, shard, ordinal) == h``. Either way each record belongs to exactly one host per epoch.

Reading
-------
``cycle`` shards are open at once and read round-robin, ``block`` records per turn; a finished
shard's slot takes the next shard of the epoch order (then of the next epoch). Ordinals are PHYSICAL
record indices in the shard (counted before any filter). A truncated or corrupt shard yields its
readable prefix and is counted (``truncated_shards``); reading continues with the next shard.
Blocklists (``openembed.contamination.blocklist.DatasetBlocklist``) are checked with the raw payload
(checksum-verified) and blocked ordinals are skipped and counted.

Shuffle
-------
A per-dataset buffer (``shuffle_buffer`` records, ``shuffle_max_bytes`` bytes): when full, a uniformly
random element is emitted, except that an element older than ``max_age`` accepted records is emitted
first (bounds how long a record stays in flight). RNG = ``SeedSequence([seed, dataset, host,
start-state digest])``: no RNG state is ever saved. The digest leaves out the counters of I/O
accidents (``IO_ACCIDENT_COUNTERS``), which say nothing about where the stream is.

Exact resume (schema ``wemm_v1`` data part)
-------------------------------------------
:meth:`DatasetStream.snapshot` takes the IN-FLIGHT map of the loader (every record read but not
fully shipped: shuffle buffer, worker queues, processed rows, carry) and returns, per shard that is
open or still has in-flight records: ``start`` = (ordinal, byte offset) of its minimum in-flight record
(or of the read cursor), ``keep`` = the in-flight ordinals below the cursor, ``cursor`` = the ordinal
from which every record is unread (``None`` at EOF), and ``skip_rows`` = rows of multi-row records
that already shipped. Record-granular and exact: a resumed stream re-opens each such shard at
``start``'s byte offset and re-emits exactly ``keep`` (minus shipped rows) plus everything from
``cursor``, then continues the epoch order. Nothing is skipped and, within an epoch, nothing that
shipped is replayed.

Standard library + numpy. Byte sources: local files and ``gcloud storage cat -r`` (tests, Mac) or
``tf.io.gfile`` (optional, TPU hosts; TensorFlow imported lazily).
"""
from __future__ import annotations

import collections
import dataclasses
import glob as _glob
import hashlib
import json
import os
import queue
import signal
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, BinaryIO, Iterator, Mapping, Protocol, Sequence

import numpy as np

from openembed import gcs_map as M
from openembed import records as R
from openembed.registry import DatasetSpec, parse_source
from openembed.tools import tfrecord_peek as tp

__all__ = [
    "STREAMS_VERSION", "ShardRef", "RawRecord", "Lister", "LocalGcloudLister", "ByteSource",
    "LocalGcloudSource", "GfileSource", "resolve_dataset_shards", "shards_fingerprint", "split_mode_for",
    "epoch_shard_order", "record_host", "iter_frames", "ShuffleBuffer", "DatasetStream", "StreamError",
]

STREAMS_VERSION = "wemm_streams_v1"
_MASK64 = (1 << 64) - 1
# Counters of I/O accidents in the process that read the stream, not of where the stream is: a reader thread still
# inside a network read when its slot was suspended, a transfer re-opened at the consumed offset. They are saved with
# the state but left out of the digest that seeds the post-resume shuffle (resume_digest): three bit-equal 150-step
# TPU runs saved readers_abandoned 2, 3 and 8 for one dataset, and each would have resumed into another record order.
IO_ACCIDENT_COUNTERS = ("readers_abandoned", "io_retries")


def resume_digest(state: Mapping) -> str:
    """sha256 of a saved stream state without its I/O-accident counters. A state without them keeps the digest of the
    whole state, the value every resume computed before."""
    counters = state.get("counters") or {}
    if any(k in counters for k in IO_ACCIDENT_COUNTERS):
        state = dict(state, counters={k: v for k, v in counters.items() if k not in IO_ACCIDENT_COUNTERS})
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


class StreamError(RuntimeError):
    """Stream configuration or state error."""


# =========================================================================== sources
@dataclass(frozen=True)
class ShardRef:
    uri: str
    filters: tuple[tuple[str, str], ...] = ()
    size: int = -1


class Lister(Protocol):
    def glob(self, pattern: str) -> list[tuple[str, int]]: ...

    def read_text(self, uri: str) -> str | None: ...


class LocalGcloudLister:
    """Local ``glob`` or ``gcloud storage ls -l`` (sorted); manifests via ``gcloud storage cat``."""

    # The CLI is a hard dependency of startup: every dataset's card.json and manifest is read through it before
    # the first step. A SINGLE transient failure used to abort the whole multi-host job -- on 2026-09-21 one
    # `gcloud storage cat card.json` returned "set the CLOUDSDK_PYTHON environment variable to point to a
    # working Python 3.5+ executable" (the launcher puts the training venv first on PATH, and gcloud picked its
    # python from there), the loader raised LoaderError on ONE host, and the run was dead for 10 hours. The same
    # command worked immediately afterwards, with and without the variable, so it was transient. Retry, and pin
    # the interpreter so gcloud never borrows the venv's.
    _CLI_TRIES = 4
    _CLI_BACKOFF = 2.0

    @staticmethod
    def _run_cli(argv: list[str]):
        env = dict(os.environ)
        env.setdefault("CLOUDSDK_PYTHON", "/usr/bin/python3")
        last = None
        for attempt in range(LocalGcloudLister._CLI_TRIES):
            r = subprocess.run(argv, capture_output=True, env=env)
            if r.returncode == 0:
                return r
            err = (r.stderr or b"").decode("utf-8", "replace")
            if "matched no objects" in err or "No URLs matched" in err or "404" in err:
                return r                                  # a real "not there", not worth retrying
            last = r
            if attempt + 1 < LocalGcloudLister._CLI_TRIES:
                time.sleep(LocalGcloudLister._CLI_BACKOFF * (attempt + 1))
        return last

    def glob(self, pattern: str) -> list[tuple[str, int]]:
        if not pattern.startswith("gs://"):
            return sorted((p, os.path.getsize(p)) for p in _glob.glob(pattern) if os.path.isfile(p))
        r = self._run_cli(["gcloud", "storage", "ls", "-l", M.physical(pattern)])   # OPENEMBED_GCS_MAP (gcs_map)
        r = subprocess.CompletedProcess(r.args, r.returncode, r.stdout.decode("utf-8", "replace"),
                                        r.stderr.decode("utf-8", "replace"))
        out = []
        for line in r.stdout.splitlines():
            parts = line.split()
            if len(parts) >= 3 and parts[0].isdigit() and parts[-1].startswith("gs://"):
                out.append((M.logical(parts[-1]), int(parts[0])))
        if r.returncode != 0 and not out and "matched no objects" not in r.stderr:
            raise StreamError(f"gcloud storage ls {pattern}: {r.stderr.strip()[-300:]}")
        return sorted(out)

    def read_text(self, uri: str) -> str | None:
        if not uri.startswith("gs://"):
            if not os.path.exists(uri):
                return None
            with open(uri, encoding="utf-8") as fh:
                return fh.read()
        r = self._run_cli(["gcloud", "storage", "cat", M.physical(uri)])
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "replace")
            if "matched no objects" in err or "No URLs matched" in err or "404" in err:
                return None
            raise StreamError(f"gcloud storage cat {uri}: {err.strip()[-300:]}")
        return r.stdout.decode("utf-8")


class GcsClientLister:
    """The startup lister on the google-cloud-storage client (ADC credentials, the client's own retries): shard
    globs via list_blobs, manifests / cards / blocklist summaries via download_as_bytes. Local paths behave as in
    :class:`LocalGcloudLister`. Why (2026-09-26): one host's `gcloud storage cat _summary.json` answered "You do not
    currently have an active account selected" while 15 sibling threads ran the CLI too (its sqlite credential
    store), the loader raised on that host and the whole 8-host job died in the shutdown barrier (ps1). The CLI
    retry (4 tries / 12 s) was not enough; the client never touches the CLI's credential store."""

    _TRIES = 4
    _BACKOFF = 1.5

    @staticmethod
    def _retry(fn, what: str):
        last = None
        for attempt in range(GcsClientLister._TRIES):
            try:
                return fn()
            except Exception as e:                                                   # noqa: BLE001
                from openembed.datasets_tree import gcs as G
                if G._not_found(e):
                    raise
                last = e
                if attempt + 1 < GcsClientLister._TRIES:
                    time.sleep(GcsClientLister._BACKOFF * (attempt + 1))
        raise StreamError(f"{what}: {type(last).__name__}: {str(last)[:300]}") from last

    def glob(self, pattern: str) -> list[tuple[str, int]]:
        if not pattern.startswith("gs://"):
            return sorted((p, os.path.getsize(p)) for p in _glob.glob(pattern) if os.path.isfile(p))
        from openembed.datasets_tree import gcs as G
        return self._retry(lambda: [(u, sz) for u, sz, _ in G._client_list(pattern)], f"list {pattern}")

    def read_text(self, uri: str) -> str | None:
        if not uri.startswith("gs://"):
            if not os.path.exists(uri):
                return None
            with open(uri, encoding="utf-8") as fh:
                return fh.read()
        from openembed.datasets_tree import gcs as G

        def get():
            try:
                return G._blob(uri).download_as_bytes().decode("utf-8")
            except Exception as e:                                                   # noqa: BLE001
                if G._not_found(e):
                    return None
                raise

        return self._retry(get, f"read {uri}")


def default_lister(source) -> Lister:
    """The lister that matches a byte source: the client's when shard bytes come through the client."""
    return GcsClientLister() if isinstance(source, GcsClientSource) else LocalGcloudLister()


def resolve_dataset_shards(spec: DatasetSpec, lister: Lister) -> list[ShardRef]:
    """Deterministic shard list of a dataset (see the module docstring)."""
    out: list[ShardRef] = []
    for src in spec.sources:
        base, filters = parse_source(src)
        filt = tuple(sorted(filters.items()))
        if base.endswith(".txt"):
            text = lister.read_text(base)
            if text is None:
                raise StreamError(f"{spec.name}: manifest {base} does not exist")
            lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            out.extend(ShardRef(u, filt) for u in lines)
        elif any(ch in base for ch in "*?["):
            out.extend(ShardRef(u, filt, size) for u, size in lister.glob(base))
        else:
            objs = [(u, s) for u, s in lister.glob(base.rstrip("/") + "/*") if "tfrecord" in os.path.basename(u)]
            out.extend(ShardRef(u, filt, size) for u, size in objs)
    seen = set()
    for s in out:
        if s.uri in seen:
            raise StreamError(f"{spec.name}: shard {s.uri} listed twice")
        seen.add(s.uri)
    if not out:
        raise StreamError(f"{spec.name}: no shards resolved from {spec.sources}")
    return out


def shards_fingerprint(shards: Sequence[ShardRef]) -> str:
    h = hashlib.sha256()
    for s in shards:
        h.update(s.uri.encode("utf-8") + b"\x1f" + json.dumps(s.filters).encode("utf-8") + b"\x1e")
    return h.hexdigest()


# =========================================================================== host split
def _splitmix64(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _dataset_int(dataset_id: str) -> int:
    return int.from_bytes(hashlib.sha256(dataset_id.encode("utf-8")).digest()[:8], "little")


def split_mode_for(n_shards: int, n_hosts: int) -> str:
    return "shard" if n_shards >= 2 * n_hosts else "record"


def epoch_shard_order(n_shards: int, *, seed: int, dataset_id: str, epoch: int, host_index: int,
                      n_hosts: int, mode: str) -> np.ndarray:
    """Shard indices host ``host_index`` reads in ``epoch``, in reading order."""
    if mode == "shard":
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _dataset_int(dataset_id), int(epoch)]))
        return rng.permutation(n_shards)[host_index::n_hosts].astype(np.int64)
    if mode == "record":
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), _dataset_int(dataset_id), int(epoch),
                                                            int(host_index), 1]))
        return rng.permutation(n_shards).astype(np.int64)
    raise StreamError(f"unknown split mode {mode!r}")


def record_host(seed: int, dataset_id: str, epoch: int, shard: int, ordinal: int, n_hosts: int) -> int:
    x = _splitmix64(int(seed) & _MASK64)
    x = _splitmix64(x ^ _dataset_int(dataset_id))
    x = _splitmix64(x ^ (int(epoch) & _MASK64))
    x = _splitmix64(x ^ (((int(shard) & 0xFFFFFFFF) << 32) | (int(ordinal) & 0xFFFFFFFF)))
    return x % n_hosts


# =========================================================================== bytes / frames
class ByteSource(Protocol):
    def open(self, uri: str, offset: int = 0) -> tuple[BinaryIO, Any]: ...

    def close(self, handle: Any) -> None: ...


class LocalGcloudSource:
    """Local files (seek) or ``gcloud storage cat [-r OFFSET-]`` streams (process group killed on close).

    :meth:`finish` is called at end of stream: it reports a failed ``gcloud`` process (auth, network,
    missing object) so an interrupted transfer is never mistaken for the end of a shard."""

    def __init__(self, bufsize: int = 1 << 20):
        self.bufsize = bufsize

    def open(self, uri: str, offset: int = 0):
        if uri.startswith("gs://"):
            cmd = ["gcloud", "storage", "cat"] + (["-r", f"{offset}-"] if offset else []) + [M.physical(uri)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=self.bufsize,
                                    start_new_session=True)
            errbuf: list[bytes] = []

            def drain():
                try:
                    for line in proc.stderr:
                        errbuf.append(line)
                        del errbuf[:-20]
                except (OSError, ValueError):
                    pass

            threading.Thread(target=drain, daemon=True).start()
            return proc.stdout, proc, errbuf
        fh = open(uri, "rb", buffering=self.bufsize)
        if offset:
            fh.seek(offset)
        return fh, None, None

    def finish(self, handle) -> str | None:
        """None if the stream ended cleanly, else an error description."""
        _, proc, errbuf = handle
        if proc is None:
            return None
        try:
            rc = proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            return "gcloud did not exit after end of stream"
        if rc != 0:
            return f"gcloud exit {rc}: " + b"".join(errbuf or []).decode("utf-8", "replace")[-400:]
        return None

    def close(self, handle) -> None:
        stream, proc, _ = handle
        if proc is not None:
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        try:
            stream.close()
        except OSError:
            pass


class GfileSource:
    """``tf.io.gfile`` byte source for TPU hosts (TensorFlow imported on first use; read errors raise)."""

    def open(self, uri: str, offset: int = 0):
        import tensorflow as tf
        fh = tf.io.gfile.GFile(M.physical(uri), "rb")
        if offset:
            fh.seek(offset)
        return fh, None, None

    def finish(self, handle) -> str | None:
        return None

    def close(self, handle) -> None:
        handle[0].close()


class _ClientStream:
    """File-like view of one ranged client download for :func:`iter_frames`.

    A read error does NOT propagate: it ends the stream (``b""``) and is recorded, and
    :meth:`GcsClientSource.finish` reports it. That is the contract a failed ``gcloud storage cat`` already has
    (its pipe ends, its exit code is non-zero), so ``_OpenShard.read_one`` re-opens the shard at the consumed
    offset -- where a raised exception would reach ``raise frame[1]`` and end the run over one transient error."""

    def __init__(self, reader, start: int, size: int):
        self._r = reader
        self.pos = int(start)
        self.size = int(size)
        self.error: str | None = None

    def read(self, n: int = -1) -> bytes:
        if self.error is not None:
            return b""
        try:
            data = self._r.read(n)
        except Exception as e:  # noqa: BLE001 - reported by finish(), retried by the stream
            self.error = f"{type(e).__name__}: {str(e)[:300]}"
            return b""
        self.pos += len(data)
        return data

    def close(self) -> None:
        try:
            self._r.close()
        except Exception:  # noqa: BLE001
            pass


class GcsClientSource:
    """``gs://`` reads through the google-cloud-storage client (ranged GETs of ``chunk_size`` on one pooled HTTP
    session per process); local paths go to :class:`LocalGcloudSource`.

    Why (measured 2026-09-22 on an idle v5p host, real training shards): ``gcloud storage cat`` takes 2.05-2.11 s
    from open to the first record EVERY time -- that is the CLI starting up -- and this takes 0.07-0.22 s. A
    production host opened ~710 new shards per 150 steps (re-opens after idle suspends come on top), so the CLI
    start-ups alone were at least ~half of the loader's time.

    :meth:`finish` keeps the CLI contract: None only when the object was read to its end. A read error or a
    stream that stops short of the object size is a failure, and the stream re-opens at the consumed offset.
    The size comes from the shard listing (``ShardRef.size``); an unknown size costs one metadata request."""

    accepts_size = True

    def __init__(self, chunk_size: int = 8 << 20, pool_size: int = 256):
        self.chunk_size = int(chunk_size)
        self.pool_size = int(pool_size)
        self._local = LocalGcloudSource()
        self._lock = threading.Lock()
        self._client = None
        self._client_pid = -1

    def _gcs(self):
        with self._lock:
            if self._client is None or self._client_pid != os.getpid():      # one client per process
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    import google.auth
                    import requests
                    from google.auth.transport.requests import AuthorizedSession
                    from google.cloud import storage
                creds, project = google.auth.default()
                session = AuthorizedSession(creds)
                # requests keeps 10 connections per host by default; a loader has up to cycle x datasets shard
                # readers refilling at once, and every request past the pool would open a fresh TLS connection.
                session.mount("https://", requests.adapters.HTTPAdapter(pool_connections=16,
                                                                        pool_maxsize=self.pool_size))
                self._client = storage.Client(project=project, credentials=creds, _http=session)
                self._client_pid = os.getpid()
            return self._client

    def _reader(self, uri: str, size: int):
        """(file-like reader positioned at 0, object size). Tests replace this; everything else is shared."""
        bucket, _, name = M.physical(uri)[len("gs://"):].partition("/")
        blob = self._gcs().bucket(bucket).blob(name)
        if size < 0:
            blob.reload()
            size = int(blob.size or 0)
        return blob.open("rb", chunk_size=self.chunk_size), size

    def open(self, uri: str, offset: int = 0, size: int = -1):
        if not uri.startswith("gs://"):
            return self._local.open(uri, offset)
        reader, size = self._reader(uri, int(size))
        stream = _ClientStream(reader, 0, size)
        if offset:
            try:
                reader.seek(offset)
                stream.pos = int(offset)
            except Exception as e:  # noqa: BLE001 - same path as a failed read
                stream.error = f"seek to {offset}: {type(e).__name__}: {str(e)[:300]}"
        return stream, "client", None

    def finish(self, handle) -> str | None:
        stream, kind, _ = handle
        if kind != "client":
            return self._local.finish(handle)
        if stream.error is not None:
            return f"client read failed at byte {stream.pos}: {stream.error}"
        if stream.size >= 0 and stream.pos < stream.size:
            return f"client stream ended at byte {stream.pos} of {stream.size}"
        return None

    def close(self, handle) -> None:
        stream, kind, _ = handle
        if kind != "client":
            self._local.close(handle)
            return
        stream.close()


BYTE_SOURCES = ("auto", "cli", "client")


def make_byte_source(kind: str = "auto"):
    """``cli`` = ``gcloud storage cat`` per shard open; ``client`` = :class:`GcsClientSource`; ``auto`` = client
    when ``OPENEMBED_GCS_CLIENT=1`` (the TPU launcher sets it) else cli (laptops, tests)."""
    if kind not in BYTE_SOURCES:
        raise ValueError(f"byte source must be one of {BYTE_SOURCES}, got {kind!r}")
    if kind == "auto":
        kind = "client" if os.environ.get("OPENEMBED_GCS_CLIENT", "") == "1" else "cli"
    return GcsClientSource() if kind == "client" else LocalGcloudSource()


def _crc_fn():
    fast = R._fast_crc
    if fast is not None:
        crc = fast[1]
        return lambda b: R._masked(crc(b))
    return tp.masked_crc32c


def iter_frames(stream: BinaryIO, *, offset: int = 0, ordinal: int = 0, verify: str = "auto"
                ) -> Iterator[tuple[int, int, bytes]]:
    """``(ordinal, frame start offset, payload)`` from a stream positioned at ``offset``.

    ``verify``: ``full`` (both CRCs), ``length`` (length CRC), ``none``, or ``auto`` (= full with a C
    CRC-32C backend, else length). Raises ``tp.TFRecordError`` at a truncated or corrupt frame."""
    if verify == "auto":
        verify = "full" if R._fast_crc is not None else "length"
    crc = _crc_fn()
    pos, idx = int(offset), int(ordinal)
    read = stream.read
    while True:
        head = read(12)
        if not head:
            return
        while len(head) < 12:
            more = read(12 - len(head))
            if not more:
                raise tp.TFRecordError(f"record {idx}: truncated header ({len(head)} of 12 bytes)")
            head += more
        (length,) = struct.unpack_from("<Q", head, 0)
        if verify != "none" and crc(head[:8]) != struct.unpack_from("<I", head, 8)[0]:
            raise tp.TFRecordError(f"record {idx}: length CRC mismatch")
        payload = read(length)
        while len(payload) < length:
            more = read(length - len(payload))
            if not more:
                raise tp.TFRecordError(f"record {idx}: truncated payload ({len(payload)} of {length})")
            payload += more
        foot = read(4)
        while len(foot) < 4:
            more = read(4 - len(foot))
            if not more:
                raise tp.TFRecordError(f"record {idx}: truncated data CRC")
            foot += more
        if verify == "full" and crc(payload) != struct.unpack("<I", foot)[0]:
            raise tp.TFRecordError(f"record {idx}: data CRC mismatch")
        yield idx, pos, payload
        pos += 16 + length
        idx += 1


# =========================================================================== records / shuffle
@dataclass
class RawRecord:
    dataset_id: str
    epoch: int
    shard: int                       # index into the dataset's resolved shard list
    ordinal: int                     # physical record index in the shard
    offset: int                      # byte offset of the frame
    payload: bytes
    uri: str = ""
    filters: tuple[tuple[str, str], ...] = ()
    skip_rows: tuple[int, ...] = ()  # rows of this record that already shipped (resume)

    @property
    def key(self) -> tuple[int, int, int]:
        return (self.epoch, self.shard, self.ordinal)


class ShuffleBuffer:
    """Uniform random-eviction buffer with a record cap, a byte cap and a max-age rule."""

    def __init__(self, capacity: int, max_bytes: int, max_age: int, rng: np.random.Generator):
        self.capacity = max(1, int(capacity))
        self.max_bytes = max(1, int(max_bytes))
        self.max_age = max(1, int(max_age))
        self.rng = rng
        self._items: list[tuple[int, Any]] = []      # (insert index, item)
        self._pos: dict[int, int] = {}                 # insert index -> list position
        self._order: collections.deque = collections.deque()
        self._counter = 0
        self.nbytes = 0

    def __len__(self) -> int:
        return len(self._items)

    def full(self) -> bool:
        return len(self._items) >= self.capacity or self.nbytes >= self.max_bytes

    def push(self, item, nbytes: int) -> None:
        idx = self._counter
        self._counter += 1
        self._pos[idx] = len(self._items)
        self._items.append((idx, item, nbytes))
        self._order.append(idx)
        self.nbytes += nbytes

    def _remove_at(self, i: int):
        idx, item, nb = self._items[i]
        last = self._items.pop()
        if i < len(self._items):
            self._items[i] = last
            self._pos[last[0]] = i
        del self._pos[idx]
        self.nbytes -= nb
        return item

    def pop(self):
        if not self._items:
            raise IndexError("pop from an empty shuffle buffer")
        while self._order and self._order[0] not in self._pos:
            self._order.popleft()
        oldest = self._order[0]
        if self._counter - oldest > self.max_age:
            self._order.popleft()
            return self._remove_at(self._pos[oldest])
        return self._remove_at(int(self.rng.integers(len(self._items))))

    def items(self):
        return [it for _, it, _ in self._items]


# =========================================================================== stream
@dataclass
class _Plan:
    """A shard to (re)open: emit ordinals in ``keep`` and everything from ``cursor`` (None = nothing new)."""
    epoch: int
    shard: int
    start_ordinal: int = 0
    start_offset: int = 0
    keep: frozenset = frozenset()
    cursor: int | None = 0
    skip_rows: Mapping[int, tuple[int, ...]] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {"epoch": self.epoch, "shard": self.shard, "start": [self.start_ordinal, self.start_offset],
                "keep": sorted(self.keep), "cursor": self.cursor,
                "skip_rows": {str(k): list(v) for k, v in sorted(self.skip_rows.items())}}

    @classmethod
    def from_json(cls, d: Mapping) -> "_Plan":
        return cls(int(d["epoch"]), int(d["shard"]), int(d["start"][0]), int(d["start"][1]),
                   frozenset(int(x) for x in d["keep"]), None if d["cursor"] is None else int(d["cursor"]),
                   {int(k): tuple(int(x) for x in v) for k, v in d.get("skip_rows", {}).items()})


READER_JOIN_S = 2.0          # a reader polls its stop flag every 0.2 s; longer = it is inside a network read


class _OpenShard:
    """One interleave slot: a shard being read (optionally with a background prefetch thread)."""

    def __init__(self, stream: "DatasetStream", plan: _Plan):
        self.s = stream
        self.plan = plan
        self.next_ordinal = plan.start_ordinal
        self.next_offset = plan.start_offset
        self.eof = False
        self.truncated = False
        self._handle = None
        self._it = None
        self._q: queue.Queue | None = None
        self._thread = None
        self._stop = threading.Event()
        self.max_keep = max(plan.keep) if plan.keep else -1
        self.retries = 0

    # ---- IO
    def _open(self):
        ref = self.s.shards[self.plan.shard]
        uri = ref.uri
        src = self.s.source
        self._handle = (src.open(uri, self.next_offset, size=ref.size) if getattr(src, "accepts_size", False)
                        else src.open(uri, self.next_offset))
        self._it = iter_frames(self._handle[0], offset=self.next_offset, ordinal=self.next_ordinal,
                               verify=self.s.verify)
        if self.s.threaded:
            # A fresh queue and stop flag per open, handed to the thread: a reader that outlives suspend() (it is
            # inside a network read) keeps ITS objects and can never pump into the next open's queue.
            self._q = queue.Queue(maxsize=self.s.prefetch_frames)
            self._stop = threading.Event()
            self._thread = threading.Thread(target=self._pump, args=(self._it, self._q, self._stop), daemon=True,
                                            name=f"wemm-read-{self.s.dataset_id}-{self.plan.shard}")
            self._thread.start()

    @staticmethod
    def _pump(it, q, stop):
        """Reader thread. EVERY put polls the stop flag -- the end-of-shard marker too: 2026-09-26 a reader that
        had read its shard to the end while the queue was full sat in a blocking ``put(("eof",))``, suspend()
        waited its whole 30 s join timeout for it, and an idle-suspend of one stream with 10-12 such slots held
        all 8 hosts of the formal run for 300-360 s (step 1543; 109-123 s at step 349)."""
        def put(item) -> bool:
            while not stop.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    continue
            return False

        try:
            for frame in it:
                if not put(frame):
                    return
            put(("eof",))
        except tp.TFRecordError as e:
            put(("truncated", str(e)))
        except BaseException as e:  # noqa: BLE001 - surfaced to the consumer
            put(("error", e))

    def request_stop(self) -> None:
        if self._thread is not None:
            self._stop.set()

    def suspend(self, join_s: float = READER_JOIN_S):
        """Close the byte stream. Frames prefetched but not consumed are dropped: ``next_offset`` only
        advances on consumption, so the re-open reads them again. A reader that does not stop within ``join_s``
        is inside a network read: it is abandoned (daemon thread, own queue / flag) and ends when that read
        returns or fails on the closed handle."""
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=max(0.0, join_s))
            if self._thread.is_alive():
                self.s.counters["readers_abandoned"] += 1
            self._thread = None
            self._q = None
        if self._handle is not None:
            self.s.source.close(self._handle)
            self._handle = None
            self._it = None

    def _next_frame(self):
        if self._handle is None:
            self._open()
        if self._q is None:
            try:
                return next(self._it)
            except StopIteration:
                return ("eof",)
            except tp.TFRecordError as e:
                return ("truncated", str(e))
        return self._q.get()

    def read_one(self) -> tuple[str, Any]:
        """-> ("record", (ordinal, offset, payload, wanted)) | ("eof", None)."""
        if self.eof:
            return "eof", None
        if self.plan.cursor is None and self.next_ordinal > self.max_keep:
            self.eof = True                       # a resumed shard with nothing new: stop early
            self.suspend()
            return "eof", None
        while True:
            frame = self._next_frame()
            if len(frame) == 3:
                break
            kind = frame[0]
            if kind == "error":
                raise frame[1]
            failure = self.s.source.finish(self._handle) if hasattr(self.s.source, "finish") else None
            if failure is not None:
                # the transfer failed, not the shard: re-open at the consumed position (exactly once)
                self.retries += 1
                self.s.counters["io_retries"] += 1
                self.suspend()
                if self.retries > self.s.max_io_retries:
                    msg = (f"{self.s.dataset_id}: reading {self.s.shards[self.plan.shard].uri} at "
                           f"ordinal {self.next_ordinal} failed {self.retries} times: {failure}")
                    if not self.s.skip_unreadable_shards:
                        raise StreamError(msg)
                    self.s.counters["io_shards_skipped"] += 1
                    self.s.io_failure_log.append((self.plan.shard, self.next_ordinal, str(failure)[:200]))
                    self.eof = True
                    self.suspend()
                    return "eof", None
                time.sleep(min(30.0, 2.0 ** self.retries))
                continue
            if kind == "truncated":
                self.truncated = True
                self.s.counters["truncated_shards"] += 1
                self.s.truncation_log.append((self.plan.shard, self.next_ordinal, frame[1]))
            self.eof = True
            self.suspend()
            return "eof", None
        ordinal, offset, payload = frame
        self.next_ordinal = ordinal + 1
        self.next_offset = offset + 16 + len(payload)
        wanted = ordinal in self.plan.keep or (self.plan.cursor is not None and ordinal >= self.plan.cursor)
        return "record", (ordinal, offset, payload, wanted)


class DatasetStream:
    """Deterministic raw-record stream of one dataset on one host (see the module docstring)."""

    def __init__(self, dataset_id: str, shards: Sequence[ShardRef], *, seed: int, host_index: int = 0,
                 n_hosts: int = 1, source: ByteSource | None = None, blocklist=None,
                 allow_unscanned_shards: bool = False, cycle: int = 16, block: int = 16,
                 shuffle_buffer: int = 4096, shuffle_max_bytes: int = 1 << 30, max_age_factor: float = 4.0,
                 verify: str = "auto", state: Mapping | None = None, threaded: bool = False,
                 prefetch_frames: int = 64, split_mode: str | None = None, max_io_retries: int = 3,
                 skip_unreadable_shards: bool = False):
        if not shards:
            raise StreamError(f"{dataset_id}: empty shard list")
        if not 0 <= host_index < n_hosts:
            raise StreamError(f"host_index {host_index} outside [0, {n_hosts})")
        self.dataset_id = dataset_id
        self.shards = list(shards)
        self.seed, self.host_index, self.n_hosts = int(seed), int(host_index), int(n_hosts)
        self.source = source or LocalGcloudSource()
        self.blocklist = blocklist
        self.allow_unscanned_shards = allow_unscanned_shards
        self.cycle, self.block = max(1, int(cycle)), max(1, int(block))
        self.verify = verify
        self.max_io_retries = int(max_io_retries)
        # A transfer that still fails after max_io_retries: raise (default, right for a smoke) or record the
        # shard and move on (long runs). A multi-day job over 15,100 shards must not die because one object
        # read was cut short -- that killed a 25-step production run on 2026-09-19. Skips are COUNTED and
        # logged in io_failure_log, so a run that lost data says so instead of quietly training on less.
        self.skip_unreadable_shards = bool(skip_unreadable_shards)
        self.io_failure_log: list[tuple[int, int, str]] = []
        self.threaded = threaded
        self.prefetch_frames = prefetch_frames
        self.split_mode = split_mode or split_mode_for(len(self.shards), self.n_hosts)
        self.shards_fp = shards_fingerprint(self.shards)
        self.counters: collections.Counter = collections.Counter()
        self.truncation_log: list = []
        self.first_read: list[tuple[int, int, int]] = []     # (epoch, shard, ordinal) of the first emitted records
        self._slots: list[_OpenShard] = []
        self._rr = 0
        self._rr_taken = 0
        self._pending: collections.deque[_Plan] = collections.deque()
        self._epoch_done_shards: dict[int, int] = collections.Counter()
        self._epoch_len: dict[int, int] = {}

        if state is not None:
            self._load(state)
        else:
            self.epoch = 0
            self.order_pos = 0
            self.start_digest = "fresh"
        self._order_cache: dict[int, np.ndarray] = {}
        rng = np.random.default_rng(np.random.SeedSequence(
            [self.seed, _dataset_int(dataset_id), self.host_index,
             int.from_bytes(hashlib.sha256(self.start_digest.encode()).digest()[:8], "little")]))
        self.buffer = ShuffleBuffer(shuffle_buffer, shuffle_max_bytes,
                                    max(int(shuffle_buffer * max_age_factor), 1), rng)

    # ------------------------------------------------------------------ state
    def _order(self, epoch: int) -> np.ndarray:
        got = self._order_cache.get(epoch)
        if got is None:
            got = epoch_shard_order(len(self.shards), seed=self.seed, dataset_id=self.dataset_id, epoch=epoch,
                                    host_index=self.host_index, n_hosts=self.n_hosts, mode=self.split_mode)
            self._order_cache = {epoch: got}
        return got

    def _load(self, state: Mapping) -> None:
        if state.get("version") != STREAMS_VERSION:
            raise StreamError(f"{self.dataset_id}: stream state version {state.get('version')!r}")
        if state.get("dataset_id") != self.dataset_id:
            raise StreamError(f"state is for {state.get('dataset_id')!r}, not {self.dataset_id!r}")
        for key, want in (("shards_fingerprint", self.shards_fp), ("split_mode", self.split_mode),
                          ("host_index", self.host_index), ("n_hosts", self.n_hosts), ("seed", self.seed)):
            if state.get(key) != want:
                raise StreamError(f"{self.dataset_id}: resume {key} {state.get(key)!r} != {want!r}")
        self.epoch = int(state["epoch"])
        self.order_pos = int(state["order_pos"])
        self._pending.extend(_Plan.from_json(p) for p in state["plans"])
        self.counters.update(state.get("counters", {}))
        self.start_digest = resume_digest(state)
        self.resumed_from = state

    def snapshot(self, inflight: Mapping[tuple[int, int, int], tuple[int, tuple[int, ...]]]) -> dict:
        """Resume state given the loader's in-flight map ``(epoch, shard, ordinal) -> (offset, shipped rows)``.

        ``inflight`` covers records popped from this stream and not yet fully shipped; records still
        inside the shuffle buffer are added here."""
        merged = dict(inflight)
        for rec in self.buffer.items():
            merged.setdefault(rec.key, (rec.offset, tuple(rec.skip_rows)))
        by_shard: dict[tuple[int, int], list[tuple[int, int, tuple[int, ...]]]] = collections.defaultdict(list)
        for (e, j, o), (off, shipped) in merged.items():
            by_shard[(e, j)].append((int(o), int(off), tuple(shipped)))
        plans: list[dict] = []
        handled = set()
        for slot in self._slots:
            key = (slot.plan.epoch, slot.plan.shard)
            handled.add(key)
            recs = sorted(by_shard.get(key, ()))
            inflight_ord = {o for o, _, _ in recs}
            skip = {o: sh for o, _, sh in recs if sh}
            if slot.eof:
                if not recs:
                    continue
                keep, cursor, start = inflight_ord, None, (recs[0][0], recs[0][1])
            else:
                r, pc = slot.next_ordinal, slot.plan.cursor
                keep = inflight_ord | {k for k in slot.plan.keep if k >= r}
                cursor = None if pc is None else max(r, pc)
                start = (recs[0][0], recs[0][1]) if recs else (r, slot.next_offset)
                if cursor is None and not keep:
                    continue
            for k in slot.plan.skip_rows:                  # rows shipped before a resume, record not re-read yet
                if k >= slot.next_ordinal and k in keep:
                    skip.setdefault(k, tuple(slot.plan.skip_rows[k]))
            plans.append(_Plan(key[0], key[1], start[0], start[1], frozenset(keep), cursor, skip).to_json())
        pending_keys = {(p.epoch, p.shard) for p in self._pending}
        for (e, j), recs in sorted(by_shard.items()):
            if (e, j) in handled or (e, j) in pending_keys:
                continue
            recs.sort()
            skip = {o: sh for o, _, sh in recs if sh}
            plans.append(_Plan(e, j, recs[0][0], recs[0][1], frozenset(o for o, _, _ in recs), None,
                               skip).to_json())
        plans.extend(p.to_json() for p in self._pending)
        plans.sort(key=lambda p: (p["epoch"], p["shard"]))
        return {"version": STREAMS_VERSION, "dataset_id": self.dataset_id, "seed": self.seed,
                "host_index": self.host_index, "n_hosts": self.n_hosts, "split_mode": self.split_mode,
                "shards_fingerprint": self.shards_fp, "epoch": self.epoch, "order_pos": self.order_pos,
                "plans": plans, "counters": dict(self.counters)}

    # ------------------------------------------------------------------ reading
    def _next_plan(self) -> _Plan | None:
        """Next shard to open: resume plans first, then the current epoch's order. The next epoch
        starts only once every shard of the current one is finished, so epochs never interleave."""
        if self._pending:
            return self._pending.popleft()
        order = self._order(self.epoch)
        if self.order_pos >= len(order):
            if self._slots:
                return None
            self.epoch += 1
            self.order_pos = 0
            self.counters["epochs_rolled"] += 1
            order = self._order(self.epoch)
            if len(order) == 0:
                raise StreamError(f"{self.dataset_id}: host {self.host_index} has no shards "
                                  f"({len(self.shards)} shards, {self.n_hosts} hosts, mode {self.split_mode})")
        j = int(order[self.order_pos])
        self.order_pos += 1
        self.counters["shards_opened"] += 1
        return _Plan(self.epoch, j)

    def _fill_slots(self):
        """Keep up to ``cycle`` shards open (resume plans first)."""
        while len(self._slots) < self.cycle:
            plan = self._next_plan()
            if plan is None:
                return
            self._slots.append(_OpenShard(self, plan))

    def _accept(self, slot: _OpenShard, ordinal: int, offset: int, payload: bytes) -> RawRecord | None:
        e, j = slot.plan.epoch, slot.plan.shard
        self.counters["raw_read"] += 1
        self.counters["bytes_read"] += len(payload)
        if self.split_mode == "record" and self.n_hosts > 1 and \
                record_host(self.seed, self.dataset_id, e, j, ordinal, self.n_hosts) != self.host_index:
            self.counters["other_host"] += 1
            return None
        uri = self.shards[j].uri
        skip_rows = tuple(slot.plan.skip_rows.get(ordinal, ()))
        if self.blocklist is not None:
            try:
                blocked = self.blocklist.is_blocked(uri, ordinal, payload)
            except Exception as ex:                   # unscanned shard (sampled blocklist) with the smoke flag
                if self.allow_unscanned_shards and "not scanned" in str(ex):
                    self.counters["blocklist_unscanned"] += 1
                    blocked = False
                else:
                    raise
            if blocked:
                self.counters["blocked"] += 1
                return None
            dedup = getattr(self.blocklist, "dedup_skip", None)     # read-time dedup skip list (datasets_tree.gate)
            if dedup is not None:
                rows = dedup(uri, ordinal, payload)                 # None | "all" | adapter row indices; raises
                if rows == "all":                                   # on a checksum mismatch
                    self.counters["dedup_skipped_records"] += 1
                    return None
                if rows:
                    self.counters["dedup_skipped_rows"] += len(set(rows) - set(skip_rows))
                    skip_rows = tuple(sorted(set(skip_rows) | set(rows)))
        self.counters["accepted"] += 1
        return RawRecord(self.dataset_id, e, j, ordinal, offset, payload, uri, self.shards[j].filters, skip_rows)

    def read_raw(self) -> RawRecord:
        """Next accepted record in deterministic interleave order (before shuffling)."""
        while True:
            self._fill_slots()
            slot = self._slots[self._rr % len(self._slots)]
            kind, val = slot.read_one()
            if kind == "eof":
                self._slots.remove(slot)
                self.counters["shards_finished"] += 1
                self._rr_taken = 0
                continue
            ordinal, offset, payload, wanted = val
            self._rr_taken += 1
            if self._rr_taken >= self.block:
                self._rr = (self._slots.index(slot) + 1) % max(len(self._slots), 1)
                self._rr_taken = 0
            if not wanted:
                self.counters["resume_skipped_consumed"] += 1
                continue
            rec = self._accept(slot, ordinal, offset, payload)
            if rec is not None:
                if len(self.first_read) < 64:
                    self.first_read.append(rec.key)
                return rec

    def next(self) -> RawRecord:
        """Next record after the shuffle buffer."""
        while not self.buffer.full():
            rec = self.read_raw()
            self.buffer.push(rec, len(rec.payload))
        return self.buffer.pop()

    def buffered(self) -> list[RawRecord]:
        return self.buffer.items()

    def suspend(self) -> None:
        """Close every open byte stream; the next read re-opens each slot at its consumed position. All readers
        are told to stop first and share ONE join budget, so the call is bounded by READER_JOIN_S, not by
        slots x timeout (it runs on the loader's critical path: Loader._maintain)."""
        for slot in self._slots:
            slot.request_stop()
        deadline = time.monotonic() + READER_JOIN_S
        for slot in self._slots:
            slot.suspend(join_s=deadline - time.monotonic())

    def close(self) -> None:
        self.suspend()

    def describe(self) -> dict:
        return {"dataset_id": self.dataset_id, "n_shards": len(self.shards), "split_mode": self.split_mode,
                "first_shard": self.shards[0].uri, "shards_fingerprint": self.shards_fp[:16]}
