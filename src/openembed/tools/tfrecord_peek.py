#!/usr/bin/env python3
"""Pure-Python TFRecord reader and ``tf.train.Example`` decoder (no TensorFlow).

TensorFlow is broken on the workstation, and the WeMM audit has to read shards that
live on GCS without pulling them down. This module does both jobs with the standard
library plus numpy:

* **Framing** -- each record is ``uint64 length | uint32 masked_crc32c(length) |
  data | uint32 masked_crc32c(data)``, little endian. Both CRCs are verified by
  default. CRC-32C is table driven; buffers of 256 KiB and up take a numpy
  block-parallel path (~100+ MB/s), so full verification stays cheap.
  The masking matches the writer in ``stage0/enrich_corpus_builder.py``.
* **Decoding** -- a minimal protobuf wire-format parser for
  ``Example{features=1}`` -> ``Features{map<string, Feature> feature=1}`` ->
  ``Feature{bytes_list=1 | float_list=2 | int64_list=3}`` -> ``*List{value=1}``.
  Packed (wire type 2) and unpacked (wire type 5 floats / wire type 0 varints)
  repeated fields are both accepted; negative int64 varints are sign-corrected.
* **Streaming** -- a local path is opened directly. A ``gs://`` URI is streamed
  through ``gcloud storage cat`` in its own process group, which is killed as soon
  as the caller has what it needs, so peeking N records costs only the first
  few MB of the shard.

CLI::

    python3 src/openembed/tools/tfrecord_peek.py <path-or-gs-uri> --n 5 [--count]

``--count`` reads the whole shard, so it refuses objects of 64 MiB or more (the
size is checked before any data is read). Encoders (``encode_example`` /
``frame_record``) are included for tests and small fixtures.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import struct
import subprocess
import sys
from typing import BinaryIO, Iterable, Iterator

import numpy as np

COUNT_MAX_BYTES = 64 * 1024 * 1024       # --count refuses objects of this size or larger

KIND_BYTES, KIND_FLOAT, KIND_INT64 = "bytes", "float", "int64"


class TFRecordError(RuntimeError):
    """Framing error: truncated record or CRC mismatch."""


class ProtoError(ValueError):
    """Malformed protobuf wire data."""


# --------------------------------------------------------------------------- CRC-32C
_POLY = 0x82F63B78                       # reflected Castagnoli polynomial


def _make_table() -> list[int]:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ _POLY if c & 1 else c >> 1
        table.append(c)
    return table


_TABLE = _make_table()
_TABLE_NP = np.asarray(_TABLE, dtype=np.uint32)
_BLOCK = 4096                            # bytes per block on the numpy path
_NUMPY_MIN = 1 << 18                     # below this the per-byte loop is faster
_ZERO_OPS: dict[int, tuple[list[int], list[int], list[int], list[int]]] = {}


def _crc_update(reg: int, data: Iterable[int]) -> int:
    t = _TABLE
    for b in data:
        reg = t[(reg ^ b) & 0xFF] ^ (reg >> 8)
    return reg


def _zero_op_tables(k: int):
    """Tables for the linear map 'feed k zero bytes into the CRC register'.

    The register update is linear over GF(2), so the effect of k zero bytes on a
    32-bit register is the XOR of its effect on each register byte, one 256-entry
    table per byte position."""
    if k not in _ZERO_OPS:
        states = (np.arange(256, dtype=np.uint32)[None, :]
                  << (np.arange(4, dtype=np.uint32)[:, None] * np.uint32(8))).reshape(-1)
        for _ in range(k):
            states = _TABLE_NP[states & np.uint32(0xFF)] ^ (states >> np.uint32(8))
        tabs = states.reshape(4, 256)
        _ZERO_OPS[k] = tuple(tabs[m].tolist() for m in range(4))
    return _ZERO_OPS[k]


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Standard CRC-32C (init 0xFFFFFFFF, reflected, xorout 0xFFFFFFFF)."""
    mv = memoryview(data).cast("B")
    n = len(mv)
    reg = 0xFFFFFFFF
    if n < _NUMPY_MIN:
        return _crc_update(reg, mv) ^ 0xFFFFFFFF
    # Block-parallel path: register after block i = Z(register before) ^ raw_i, where
    # raw_i is the block's CRC register from a zero start (computed for all blocks at
    # once, column by column) and Z feeds _BLOCK zero bytes.
    nblk = n // _BLOCK
    cols = np.asfortranarray(np.frombuffer(mv, dtype=np.uint8, count=nblk * _BLOCK)
                             .reshape(nblk, _BLOCK))
    raw = np.zeros(nblk, dtype=np.uint32)
    mask, eight = np.uint32(0xFF), np.uint32(8)
    for j in range(_BLOCK):
        raw = _TABLE_NP[(raw ^ cols[:, j]) & mask] ^ (raw >> eight)
    z0, z1, z2, z3 = _zero_op_tables(_BLOCK)
    for r in raw.tolist():
        reg = z0[reg & 0xFF] ^ z1[(reg >> 8) & 0xFF] ^ z2[(reg >> 16) & 0xFF] ^ z3[reg >> 24] ^ r
    reg = _crc_update(reg, mv[nblk * _BLOCK:])
    return reg ^ 0xFFFFFFFF


def masked_crc32c(data: bytes | bytearray | memoryview) -> int:
    c = crc32c(data)
    return (((c >> 15) | (c << 17)) + 0xA282EAD8) & 0xFFFFFFFF


# --------------------------------------------------------------------------- framing
def frame_record(payload: bytes) -> bytes:
    """One TFRecord frame (length, masked CRCs) around ``payload``."""
    ln = struct.pack("<Q", len(payload))
    return (ln + struct.pack("<I", masked_crc32c(ln)) + payload
            + struct.pack("<I", masked_crc32c(payload)))


def _read_exact(stream: BinaryIO, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        b = stream.read(n - got)
        if not b:
            break
        chunks.append(b)
        got += len(b)
    return b"".join(chunks)


def _skip_exact(stream: BinaryIO, n: int) -> int:
    """Advance ``n`` bytes without keeping them; returns how many were skipped."""
    if n <= 0:
        return 0
    try:
        if stream.seekable():
            start = stream.tell()
            end = stream.seek(0, os.SEEK_END)
            target = min(start + n, end)
            stream.seek(target)
            return target - start
    except (OSError, AttributeError):
        pass
    left = n
    while left:
        b = stream.read(min(left, 1 << 20))
        if not b:
            break
        left -= len(b)
    return n - left


def iter_tfrecord(stream: BinaryIO, *, verify: str = "full",
                  limit: int | None = None) -> Iterator[bytes]:
    """Yield record payloads. ``verify``: 'full' (both CRCs), 'length', or 'none'."""
    if verify not in ("full", "length", "none"):
        raise ValueError(f"verify must be full/length/none, got {verify!r}")
    idx = 0
    while limit is None or idx < limit:
        head = _read_exact(stream, 12)
        if not head:
            return
        if len(head) < 12:
            raise TFRecordError(f"record {idx}: truncated header ({len(head)} of 12 bytes)")
        (length,) = struct.unpack("<Q", head[:8])
        (len_crc,) = struct.unpack("<I", head[8:])
        if verify != "none" and masked_crc32c(head[:8]) != len_crc:
            raise TFRecordError(f"record {idx}: length CRC mismatch (not a TFRecord?)")
        payload = _read_exact(stream, length)
        if len(payload) < length:
            raise TFRecordError(f"record {idx}: truncated payload ({len(payload)} of {length})")
        foot = _read_exact(stream, 4)
        if len(foot) < 4:
            raise TFRecordError(f"record {idx}: truncated data CRC")
        if verify == "full" and masked_crc32c(payload) != struct.unpack("<I", foot)[0]:
            raise TFRecordError(f"record {idx}: data CRC mismatch")
        yield payload
        idx += 1


def count_tfrecords(stream: BinaryIO, *, verify: str = "full") -> int:
    """Count the remaining records. With verify='length' payloads are skipped unread."""
    if verify != "length":
        return sum(1 for _ in iter_tfrecord(stream, verify=verify))
    n = 0
    while True:
        head = _read_exact(stream, 12)
        if not head:
            return n
        if len(head) < 12:
            raise TFRecordError(f"record {n}: truncated header")
        (length,) = struct.unpack("<Q", head[:8])
        if masked_crc32c(head[:8]) != struct.unpack("<I", head[8:])[0]:
            raise TFRecordError(f"record {n}: length CRC mismatch")
        if _skip_exact(stream, length + 4) < length + 4:
            raise TFRecordError(f"record {n}: truncated payload")
        n += 1


# --------------------------------------------------------------------------- protobuf
def _varint(buf, i: int) -> tuple[int, int]:
    result = shift = 0
    n = len(buf)
    while True:
        if i >= n:
            raise ProtoError("truncated varint")
        b = buf[i]
        i += 1
        result |= (b & 0x7F) << shift
        if b < 0x80:
            return result, i
        shift += 7
        if shift >= 70:
            raise ProtoError("varint longer than 10 bytes")


def _iter_fields(buf) -> Iterator[tuple[int, int, object]]:
    """(field, wire_type, value): int for wire 0, memoryview slice for wires 1/2/5."""
    mv = buf if isinstance(buf, memoryview) else memoryview(buf)
    i, n = 0, len(mv)
    while i < n:
        tag, i = _varint(mv, i)
        field, wire = tag >> 3, tag & 7
        if wire == 0:
            val, i = _varint(mv, i)
            yield field, wire, val
        elif wire in (1, 5):
            width = 8 if wire == 1 else 4
            if i + width > n:
                raise ProtoError("truncated fixed-width field")
            yield field, wire, mv[i:i + width]
            i += width
        elif wire == 2:
            ln, i = _varint(mv, i)
            if i + ln > n:
                raise ProtoError("truncated length-delimited field")
            yield field, wire, mv[i:i + ln]
            i += ln
        else:
            raise ProtoError(f"unsupported wire type {wire} (field {field})")


def _to_int64(v: int) -> int:
    v &= (1 << 64) - 1
    return v - (1 << 64) if v >= 1 << 63 else v


def _parse_bytes_list(buf) -> list[bytes]:
    return [bytes(v) for f, w, v in _iter_fields(buf) if f == 1 and w == 2]


def _parse_float_list(buf) -> list[float]:
    out: list[float] = []
    for f, w, v in _iter_fields(buf):
        if f != 1:
            continue
        if w == 2:                                   # packed
            if len(v) % 4:
                raise ProtoError("packed float list length not a multiple of 4")
            out.extend(struct.unpack(f"<{len(v) // 4}f", v))
        elif w == 5:                                 # unpacked
            out.append(struct.unpack("<f", v)[0])
        else:
            raise ProtoError(f"float list value with wire type {w}")
    return out


def _parse_int64_list(buf) -> list[int]:
    out: list[int] = []
    for f, w, v in _iter_fields(buf):
        if f != 1:
            continue
        if w == 2:                                   # packed
            j = 0
            while j < len(v):
                x, j = _varint(v, j)
                out.append(_to_int64(x))
        elif w == 0:                                 # unpacked
            out.append(_to_int64(v))
        else:
            raise ProtoError(f"int64 list value with wire type {w}")
    return out


def parse_feature(buf) -> tuple[str | None, list]:
    """Feature -> (kind, values); kind is None for a Feature with no list set."""
    kind, values = None, []
    if buf is None:
        return kind, values
    for f, w, v in _iter_fields(buf):
        if w != 2:
            continue
        if f == 1:
            kind, values = KIND_BYTES, _parse_bytes_list(v)
        elif f == 2:
            kind, values = KIND_FLOAT, _parse_float_list(v)
        elif f == 3:
            kind, values = KIND_INT64, _parse_int64_list(v)
    return kind, values


def parse_example(payload: bytes | memoryview) -> dict[str, tuple[str | None, list]]:
    """Serialized tf.train.Example -> {feature name: (kind, values)}."""
    out: dict[str, tuple[str | None, list]] = {}
    for f, w, v in _iter_fields(payload):
        if f != 1 or w != 2:                         # Example.features
            continue
        for f2, w2, entry in _iter_fields(v):
            if f2 != 1 or w2 != 2:                   # Features.feature map entry
                continue
            key, feat = "", None
            for f3, w3, v3 in _iter_fields(entry):
                if f3 == 1 and w3 == 2:
                    key = bytes(v3).decode("utf-8", "replace")
                elif f3 == 2 and w3 == 2:
                    feat = v3
            out[key] = parse_feature(feat)
    return out


# --------------------------------------------------------------------------- encoders
def _enc_varint(n: int) -> bytes:
    if n < 0:
        n += 1 << 64
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_ld(field: int, payload: bytes) -> bytes:
    return _enc_varint((field << 3) | 2) + _enc_varint(len(payload)) + payload


def encode_feature(kind: str, values: list, *, packed: bool = True) -> bytes:
    if kind == KIND_BYTES:
        body = b"".join(_enc_ld(1, v.encode("utf-8") if isinstance(v, str) else bytes(v))
                        for v in values)
        return _enc_ld(1, body)
    if kind == KIND_FLOAT:
        if packed:
            body = _enc_ld(1, struct.pack(f"<{len(values)}f", *values)) if values else b""
        else:
            body = b"".join(_enc_varint((1 << 3) | 5) + struct.pack("<f", v) for v in values)
        return _enc_ld(2, body)
    if kind == KIND_INT64:
        if packed:
            body = _enc_ld(1, b"".join(_enc_varint(int(v)) for v in values)) if values else b""
        else:
            body = b"".join(_enc_varint(1 << 3) + _enc_varint(int(v)) for v in values)
        return _enc_ld(3, body)
    raise ValueError(f"unknown feature kind {kind!r}")


def encode_example(features: dict[str, tuple[str, list]], *, packed: bool = True,
                   sort_keys: bool = True) -> bytes:
    """{name: (kind, values)} -> serialized tf.train.Example.

    Map entry order is not fixed by protobuf (TF writers emit insertion order); keys are
    sorted by default, ``sort_keys=False`` keeps the dict's order."""
    items = sorted(features.items()) if sort_keys else list(features.items())
    entries = b"".join(
        _enc_ld(1, _enc_ld(1, name.encode("utf-8"))
                + _enc_ld(2, encode_feature(kind, values, packed=packed)))
        for name, (kind, values) in items)
    return _enc_ld(1, entries)


# --------------------------------------------------------------------------- IO
class RecordSource:
    """Context manager yielding a binary stream for a local path or a gs:// object.

    For gs:// the ``gcloud storage cat`` child runs in its own session, and close()
    kills the whole process group, so abandoning the stream after N records stops
    the transfer instead of letting it drain the rest of the shard."""

    def __init__(self, uri: str, bufsize: int = 1 << 20):
        self.uri, self.bufsize = uri, bufsize
        self.proc: subprocess.Popen | None = None
        self.stream: BinaryIO | None = None

    def __enter__(self) -> BinaryIO:
        if self.uri.startswith("gs://"):
            # 2026-10-16: read the PHYSICAL object (openembed.gcs_map, OPENEMBED_GCS_MAP; a no-op when unset). A us-east5 pod cannot
            # read the us-central1 bucket, and `gcloud storage cat` of a logical central URI there failed with an
            # empty stream: the WeMM-9B teacher pass of arm C encoded 0 rows of 19 datasets without an error.
            from openembed import gcs_map as _gcs_map
            self.proc = subprocess.Popen(
                ["gcloud", "storage", "cat", _gcs_map.physical(self.uri)], stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=self.bufsize, start_new_session=True)
            self.stream = self.proc.stdout
        else:
            self.stream = open(self.uri, "rb", buffering=self.bufsize)
        return self.stream

    def close(self) -> str:
        """Close the stream; for gs:// return any stderr the child produced."""
        err = ""
        if self.proc is not None:
            if self.proc.poll() is None:
                try:
                    os.killpg(self.proc.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    self.proc.kill()
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
            for pipe in (self.proc.stdout, self.proc.stderr):
                if pipe is not None:
                    try:
                        if pipe is self.proc.stderr and self.proc.returncode not in (None, 0,
                                                                                     -signal.SIGKILL):
                            err = pipe.read().decode("utf-8", "replace")[-2000:]
                        pipe.close()
                    except OSError:
                        pass
            self.proc = None
        elif self.stream is not None:
            self.stream.close()
        self.stream = None
        return err

    def __exit__(self, *exc) -> None:
        self.close()


def object_size(uri: str) -> int:
    """Size in bytes of a local file or a single gs:// object (metadata only)."""
    if not uri.startswith("gs://"):
        return os.path.getsize(uri)
    r = subprocess.run(["gcloud", "storage", "ls", "-l", uri], capture_output=True, text=True)
    if r.returncode != 0:
        raise FileNotFoundError(f"{uri}: {r.stderr.strip()[-300:]}")
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[-1] == uri and parts[0].isdigit():
            return int(parts[0])
    raise FileNotFoundError(f"{uri}: not a single object (ls -l gave no size line)")


def resolve_uri(uri: str) -> str:
    """A glob or directory resolves to its first *.tfrecord* object (sorted)."""
    if not uri.startswith("gs://"):
        return uri
    if not (uri.endswith("/") or any(ch in uri for ch in "*?[")):
        return uri
    target = uri + "*" if uri.endswith("/") else uri
    r = subprocess.run(["gcloud", "storage", "ls", target], capture_output=True, text=True)
    objs = sorted(ln.strip() for ln in r.stdout.splitlines()
                  if ln.strip() and not ln.strip().endswith("/"))
    tfr = [o for o in objs if "tfrecord" in o.rsplit("/", 1)[-1]] or objs
    if not tfr:
        raise FileNotFoundError(f"no objects under {uri}")
    return tfr[0]


def read_examples(uri: str, n: int | None = None, *, verify: str = "full"
                  ) -> list[dict[str, tuple[str | None, list]]]:
    """Parse the first ``n`` Examples of a shard (all of them when n is None)."""
    src = RecordSource(uri)
    try:
        stream = src.__enter__()
        return [parse_example(p) for p in iter_tfrecord(stream, verify=verify, limit=n)]
    finally:
        src.close()


# --------------------------------------------------------------------------- display
_MAGIC = ((b"\xff\xd8\xff", "jpeg"), (b"\x89PNG\r\n\x1a\n", "png"), (b"GIF87a", "gif"),
          (b"GIF89a", "gif"), (b"II*\x00", "tiff"), (b"MM\x00*", "tiff"))


def image_kind(b: bytes) -> str | None:
    for magic, name in _MAGIC:
        if b.startswith(magic):
            return name
    if len(b) >= 12 and b[:4] == b"RIFF" and b[8:12] == b"WEBP":
        return "webp"
    return None


def describe_bytes(b: bytes, width: int = 160) -> str:
    kind = image_kind(b)
    if kind:
        return f"<{kind} {len(b):,} B>"
    try:
        s = b.decode("utf-8")
    except UnicodeDecodeError:
        return f"<binary {len(b):,} B>"
    extra = ""
    if "\x1f" in s:
        extra = f" parts(\\x1f)={s.count(chr(0x1f)) + 1}"
    shown = json.dumps(s[:width], ensure_ascii=False)
    if len(s) > width:
        shown = shown[:-1] + '..."'
    return f"len={len(s)}{extra} {shown}"


def summarize_example(ex: dict[str, tuple[str | None, list]], *, width: int = 160,
                      max_values: int = 4) -> list[str]:
    lines = []
    for name in sorted(ex):
        kind, vals = ex[name]
        head = f"  {name:<22} {kind or 'EMPTY':<5} n={len(vals):<3}"
        if kind == KIND_BYTES:
            parts = [describe_bytes(v, width) for v in vals[:max_values]]
            if len(vals) <= 1:
                lines.append(f"{head} {parts[0] if parts else '[]'}")
            else:
                lines.append(head)
                lines.extend(f"      [{i}] {p}" for i, p in enumerate(parts))
                if len(vals) > max_values:
                    lines.append(f"      ... +{len(vals) - max_values} more")
        elif kind == KIND_FLOAT:
            shown = ", ".join(f"{v:.5g}" for v in vals[:12])
            lines.append(f"{head} [{shown}{', ...' if len(vals) > 12 else ''}]")
        elif kind == KIND_INT64:
            shown = ", ".join(str(v) for v in vals[:12])
            lines.append(f"{head} [{shown}{', ...' if len(vals) > 12 else ''}]")
        else:
            lines.append(head)
    return lines


def example_to_json(ex: dict[str, tuple[str | None, list]], width: int = 160) -> dict:
    out = {}
    for name, (kind, vals) in sorted(ex.items()):
        if kind == KIND_BYTES:
            shown = [describe_bytes(v, width) for v in vals]
        else:
            shown = vals
        out[name] = {"kind": kind, "n": len(vals), "values": shown}
    return out


# --------------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("uri", help="local path, gs:// object, or gs:// dir/glob (first shard)")
    ap.add_argument("--n", type=int, default=5, help="records to print (default 5)")
    ap.add_argument("--count", action="store_true",
                    help=f"count all records (objects < {COUNT_MAX_BYTES // (1 << 20)} MiB only)")
    ap.add_argument("--crc", choices=("full", "length", "none"), default="full",
                    help="CRC verification (default: full)")
    ap.add_argument("--width", type=int, default=160, help="text preview characters")
    ap.add_argument("--max-values", type=int, default=4, help="bytes values shown per feature")
    ap.add_argument("--json", action="store_true", help="one JSON object per record")
    args = ap.parse_args(argv)

    uri = resolve_uri(args.uri)
    size = None
    if args.count:
        size = object_size(uri)
        if size >= COUNT_MAX_BYTES:
            print(f"refusing --count: {uri} is {size:,} B (limit {COUNT_MAX_BYTES:,} B)",
                  file=sys.stderr)
            return 2
    if not args.json:
        print(f"== {uri}" + (f"  ({size:,} B)" if size is not None else ""))

    src = RecordSource(uri)
    shown = 0
    try:
        stream = src.__enter__()
        for payload in iter_tfrecord(stream, verify=args.crc, limit=max(args.n, 0)):
            ex = parse_example(payload)
            if args.json:
                print(json.dumps({"record": shown, "payload_bytes": len(payload),
                                  "features": example_to_json(ex, args.width)},
                                 ensure_ascii=False))
            else:
                print(f"-- record {shown}  payload={len(payload):,} B  keys={len(ex)}")
                print("\n".join(summarize_example(ex, width=args.width,
                                                  max_values=args.max_values)))
            shown += 1
        total = None
        if args.count:
            total = shown + count_tfrecords(stream, verify=args.crc)
    except (TFRecordError, ProtoError) as e:
        print(f"ERROR after {shown} records: {e}", file=sys.stderr)
        src.close()
        return 1
    err = src.close()
    if err.strip():
        print(err.strip(), file=sys.stderr)
    if total is not None:
        if args.json:
            print(json.dumps({"uri": uri, "size_bytes": size, "records": total}))
        else:
            print(f"records: {total:,}  ({size / max(total, 1):,.0f} B/record)")
    elif shown == 0 and err.strip():
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
