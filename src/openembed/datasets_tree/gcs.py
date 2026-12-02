"""GCS / local IO for the dataset tree: guarded writes, verified uploads, ranged and streamed reads. Never deletes.

* Writes go only under ``layout.WRITE_PREFIXES`` (``$B/datasets/`` and ``$B/v2data/``) or to local paths.
* Data objects are write-once (``if_generation_match=0``: an existing object is an error). Only metadata objects
  the caller marks ``overwrite=True`` (card.json, CATALOG.json, README.md, build-state reports) may be replaced.
* Every gs:// upload is verified end to end: the object's crc32c metadata must equal the local CRC-32C.
* Two backends: the ``google-cloud-storage`` client (``OPENEMBED_GCS_CLIENT=1``, set by the launcher on TPU hosts,
  where every gcloud CLI call costs seconds of snap start-up under load) and the gcloud CLI (laptop, tests).
  gcloud runs with file logging disabled (hundreds of concurrent calls otherwise block on log files).
* Every gs:// call goes to ``openembed.gcs_map.physical(uri)`` (``OPENEMBED_GCS_MAP``, 2026-10-10: train in us-east5 from the
  copy of the data); listings return logical URIs. Unset = identity.
"""
from __future__ import annotations

import base64
import fnmatch
import json
import os
import re
import shutil
import subprocess
import tempfile
from typing import Iterable

from openembed import gcs_map as M
from openembed.datasets_tree import layout as L

ENV = dict(os.environ, CLOUDSDK_CORE_DISABLE_FILE_LOGGING="true", CLOUDSDK_STORAGE_CHECK_HASHES="never")
USE_CLIENT = os.environ.get("OPENEMBED_GCS_CLIENT", "") == "1"


class GcsError(RuntimeError):
    """A GCS call failed, or a guarded write was refused."""


def is_gs(uri: str) -> bool:
    return uri.startswith("gs://")


def _run(cmd: list[str], *, text: bool = True, timeout: float | None = 3600) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=text, env=ENV, timeout=timeout)


class WriteGuard:
    """Refuses gs:// writes outside the allowed prefixes (local paths are always allowed)."""

    def __init__(self, prefixes: Iterable[str] = L.WRITE_PREFIXES):
        self.prefixes = tuple(prefixes)

    def check(self, uri: str) -> None:
        if is_gs(uri) and not any(uri.startswith(p) for p in self.prefixes):
            raise GcsError(f"refusing gs:// write outside {self.prefixes}: {uri}")
        if ".." in uri.split("/"):
            raise GcsError(f"refusing a path with '..': {uri}")


GUARD = WriteGuard()


# ----------------------------------------------------------------------------- client backend
_CLIENT: list = []


def _client():
    if not _CLIENT or _CLIENT[0][0] != os.getpid():       # one client per process (fork-safe)
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from google.cloud import storage
            _CLIENT[:] = [(os.getpid(), storage.Client())]
    return _CLIENT[0][1]


def _split(uri: str) -> tuple[str, str]:
    bucket, _, name = uri[len("gs://"):].partition("/")
    return bucket, name


def _blob(uri: str):
    b, n = _split(M.physical(uri))
    return _client().bucket(b).blob(n)


def _not_found(e: Exception) -> bool:
    return type(e).__name__ == "NotFound" or "404" in str(e)[:200]


def _use_client(uri: str) -> bool:
    return USE_CLIENT and is_gs(uri)


# ----------------------------------------------------------------------------- CRC-32C
def _hasher():
    import google_crc32c
    if getattr(google_crc32c, "implementation", None) != "c":
        raise GcsError("google_crc32c has no C extension")
    return google_crc32c.Checksum()


def crc32c_b64_bytes(data: bytes) -> str:
    h = _hasher()
    h.update(data)
    return base64.b64encode(h.digest()).decode("ascii")


def crc32c_b64_file(path: str) -> str:
    h = _hasher()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(8 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode("ascii")


# ----------------------------------------------------------------------------- reads
def exists(uri: str) -> bool:
    if not is_gs(uri):
        return os.path.exists(uri)
    if _use_client(uri):
        return _blob(uri).exists()
    r = _run(["gcloud", "storage", "ls", M.physical(uri)])
    return r.returncode == 0 and bool(r.stdout.strip())


def read_bytes(uri: str) -> bytes:
    if not is_gs(uri):
        with open(uri, "rb") as fh:
            return fh.read()
    if _use_client(uri):
        try:
            return _blob(uri).download_as_bytes()
        except Exception as e:  # noqa: BLE001
            if _not_found(e):
                raise FileNotFoundError(f"{uri}: not found") from None
            raise
    r = _run(["gcloud", "storage", "cat", M.physical(uri)], text=False)
    if r.returncode != 0:
        raise FileNotFoundError(f"{uri}: {r.stderr.decode('utf-8', 'replace').strip()[-300:]}")
    return r.stdout


def read_text(uri: str) -> str | None:
    """Text of an object, or None when it does not exist."""
    try:
        return read_bytes(uri).decode("utf-8")
    except FileNotFoundError as e:
        msg = str(e)
        if not is_gs(uri) or any(s in msg for s in ("matched no objects", "No URLs matched", "404", "not found")):
            return None
        raise


def read_json(uri: str):
    text = read_text(uri)
    return None if text is None else json.loads(text)


def read_range(uri: str, start: int, length: int) -> bytes:
    """``length`` bytes at ``start`` (one ranged GET for gs://)."""
    if length <= 0:
        return b""
    if not is_gs(uri):
        with open(uri, "rb") as fh:
            fh.seek(start)
            return fh.read(length)
    if USE_CLIENT:
        last = None
        for _ in range(4):
            try:
                data = _blob(uri).download_as_bytes(start=start, end=start + length - 1, checksum=None)
                if len(data) == length:
                    return data
                last = f"got {len(data)} bytes"
            except Exception as e:  # noqa: BLE001 - retried
                last = repr(e)[:200]
        raise GcsError(f"ranged read {uri} [{start}, +{length}): {last}")
    r = _run(["gcloud", "storage", "cat", "-r", f"{start}-{start + length - 1}", M.physical(uri)], text=False,
             timeout=600)
    if r.returncode != 0:
        raise GcsError(f"ranged read {uri} [{start}, +{length}): {r.stderr.decode('utf-8', 'replace')[-300:]}")
    if len(r.stdout) != length:
        raise GcsError(f"ranged read {uri} [{start}, +{length}): got {len(r.stdout)} bytes")
    return r.stdout


def _glob_regex(name_pattern: str) -> re.Pattern:
    out, i = [], 0
    while i < len(name_pattern):
        if name_pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif name_pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif name_pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(name_pattern[i]))
            i += 1
    return re.compile("^" + "".join(out) + "$")


def _client_list(pattern: str) -> list[tuple[str, int, str]]:
    bucket, name = _split(M.physical(pattern))
    cut = min([i for i in (name.find("*"), name.find("?"), name.find("[")) if i >= 0], default=len(name))
    prefix = name[:cut]
    rx = _glob_regex(name) if cut < len(name) else None
    out = []
    for b in _client().list_blobs(bucket, prefix=prefix):
        if rx is None and b.name != name:
            continue
        if rx is not None and not rx.match(b.name):
            continue
        out.append((M.logical(f"gs://{bucket}/{b.name}"), int(b.size or 0), b.crc32c))
    return sorted(out)


def list_objects(pattern: str) -> list[tuple[str, int]]:
    """Sorted ``(uri, size)`` for a gs:// glob (``*`` does not cross ``/``) or a local glob."""
    if not is_gs(pattern):
        import glob
        return sorted((p, os.path.getsize(p)) for p in glob.glob(pattern) if os.path.isfile(p))
    if USE_CLIENT:
        return [(u, s) for u, s, _ in _client_list(pattern)]
    r = _run(["gcloud", "storage", "ls", "-l", M.physical(pattern)])
    out = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 3 and parts[0].isdigit() and parts[-1].startswith("gs://"):
            out.append((M.logical(parts[-1]), int(parts[0])))
    if r.returncode != 0 and not out and "matched no objects" not in r.stderr:
        raise GcsError(f"gcloud storage ls {pattern}: {r.stderr.strip()[-300:]}")
    return sorted(out)


def describe(uri: str) -> dict:
    """{size, crc32c (base64), generation} of one object (local: size + crc32c)."""
    if not is_gs(uri):
        return {"size": os.path.getsize(uri), "crc32c": crc32c_b64_file(uri), "generation": None}
    if USE_CLIENT:
        b = _blob(uri)
        try:
            b.reload()
        except Exception as e:  # noqa: BLE001
            raise GcsError(f"describe {uri}: {repr(e)[:200]}") from None
        return {"size": int(b.size or 0), "crc32c": b.crc32c, "generation": b.generation}
    r = _run(["gcloud", "storage", "objects", "describe", M.physical(uri), "--format=json"])
    if r.returncode != 0:
        raise GcsError(f"describe {uri}: {r.stderr.strip()[-300:]}")
    meta = json.loads(r.stdout)
    return {"size": int(meta.get("size") or 0), "crc32c": meta.get("crc32c_hash") or meta.get("crc32c"),
            "generation": meta.get("generation")}


def describe_many(pattern: str) -> dict[str, dict]:
    """{uri: {size, crc32c}} for every object under a gs:// glob, in one listing call (local globs too)."""
    if not is_gs(pattern):
        return {u: {"size": s, "crc32c": crc32c_b64_file(u)} for u, s in list_objects(pattern)}
    if USE_CLIENT:
        return {u: {"size": s, "crc32c": c} for u, s, c in _client_list(pattern)}
    r = _run(["gcloud", "storage", "objects", "list", M.physical(pattern), "--format=json"])
    if r.returncode != 0:
        if "matched no objects" in r.stderr or "not found" in r.stderr.lower():
            return {}
        raise GcsError(f"objects list {pattern}: {r.stderr.strip()[-300:]}")
    out = {}
    for obj in json.loads(r.stdout or "[]"):
        if obj.get("bucket") and obj.get("name"):
            out[M.logical(f"gs://{obj['bucket']}/{obj['name']}")] = {"size": int(obj.get("size") or 0),
                                                           "crc32c": obj.get("crc32c_hash")}
    return out


# ----------------------------------------------------------------------------- streamed reads
class Source:
    """Byte source with the ``streams.LocalGcloudSource`` interface (open / finish / close); client streaming
    (large sequential ranged GETs) when enabled, else the gcloud / local implementation."""

    def __init__(self, chunk_size: int = 32 << 20):
        self.chunk_size = chunk_size

    def open(self, uri: str, offset: int = 0):
        if _use_client(uri):
            reader = _blob(uri).open("rb", chunk_size=self.chunk_size)
            if offset:
                reader.seek(offset)
            return reader, None, None
        from openembed import streams as S
        return S.LocalGcloudSource().open(uri, offset)

    def finish(self, handle) -> str | None:
        if handle[1] is None:
            return None
        from openembed import streams as S
        return S.LocalGcloudSource().finish(handle)

    def close(self, handle) -> None:
        from openembed import streams as S
        if handle[1] is None:
            try:
                handle[0].close()
            except Exception:  # noqa: BLE001
                pass
            return
        S.LocalGcloudSource().close(handle)


# ----------------------------------------------------------------------------- writes
def put_file(local: str, dest: str, *, guard: WriteGuard = GUARD, overwrite: bool = False,
             move: bool = False) -> dict:
    """Publish a finished local file; returns {uri, size, crc32c}. Write-once unless ``overwrite``."""
    guard.check(dest)
    size = os.path.getsize(local)
    want = crc32c_b64_file(local) if is_gs(dest) else None
    if is_gs(dest):
        if USE_CLIENT:
            b = _blob(dest)
            kw = {} if overwrite else {"if_generation_match": 0}
            try:
                b.upload_from_filename(local, checksum="crc32c", **kw)
            except Exception as e:  # noqa: BLE001
                raise GcsError(f"upload {local} -> {dest}: {repr(e)[:300]}") from None
        else:
            cmd = ["gcloud", "storage", "cp"] + ([] if overwrite else ["--if-generation-match=0"]) + [local,
                                                                                               M.physical(dest)]
            r = _run(cmd)
            if r.returncode != 0:
                raise GcsError(f"upload {local} -> {dest}: {r.stderr.strip()[-500:]}")
        got = describe(dest)
        if got["crc32c"] != want or got["size"] != size:
            raise GcsError(f"upload corrupted {dest}: crc32c {got['crc32c']} size {got['size']} != "
                           f"local {want} {size}")
        if move:
            os.remove(local)
    else:
        if os.path.exists(dest) and not overwrite:
            raise FileExistsError(dest)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        if move:
            shutil.move(local, dest)
        else:
            shutil.copyfile(local, dest)
    return {"uri": dest, "size": size, "crc32c": want}


def write_bytes(dest: str, data: bytes, *, guard: WriteGuard = GUARD, overwrite: bool = False,
                tmp_dir: str | None = None) -> dict:
    guard.check(dest)
    if _use_client(dest):
        b = _blob(dest)
        kw = {} if overwrite else {"if_generation_match": 0}
        try:
            b.upload_from_string(data, checksum="crc32c", **kw)
        except Exception as e:  # noqa: BLE001
            raise GcsError(f"upload -> {dest}: {repr(e)[:300]}") from None
        want = crc32c_b64_bytes(data)
        got = describe(dest)
        if got["crc32c"] != want or got["size"] != len(data):
            raise GcsError(f"upload corrupted {dest}")
        return {"uri": dest, "size": len(data), "crc32c": want}
    fd, local = tempfile.mkstemp(prefix="dtree_", dir=tmp_dir)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        return put_file(local, dest, guard=guard, overwrite=overwrite)
    finally:
        if os.path.exists(local):
            os.remove(local)


def write_text(dest: str, text: str, **kw) -> dict:
    return write_bytes(dest, text.encode("utf-8"), **kw)


def dumps(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def write_json(dest: str, obj, **kw) -> dict:
    return write_text(dest, dumps(obj), **kw)


def copy_object(src: str, dest: str, *, guard: WriteGuard = GUARD) -> subprocess.CompletedProcess:
    """Server-side copy (same bucket/location); write-once. Local paths: a plain file copy."""
    guard.check(dest)
    if not is_gs(src) and not is_gs(dest):
        if os.path.exists(dest):
            return subprocess.CompletedProcess([], 1, "", f"{dest} exists")
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        shutil.copyfile(src, dest)
        return subprocess.CompletedProcess([], 0, "", "")
    return _run(["gcloud", "storage", "cp", "--if-generation-match=0", M.physical(src), M.physical(dest)],
                timeout=7200)
