"""Exported train programs (``jax.export``) kept between launches, so a warm launch skips the Python side of every
first call (trace ~18-39 s + lower ~9 s per program; 24 first calls = ~20 min of every launch / resume, 2026-09-26).

A program is identified by everything that determines it: the factory's program key (per-host array signature,
n_micro, remat policy, stash), the digest of the source files that define the model / step / loss / optimizer, the
model + optimizer + loss configs, the matmul precision, the jax / jaxlib / backend versions and the device and
process counts. Anything else (data, seed, learning-rate values) is a runtime input of the program.

Store layout (``root`` = ``gs://bucket/path`` or a local directory): ``<key>.bin`` (serialized Exported),
``<key>.trees.pkl`` (pickled pytree definitions of inputs / outputs: the state / optimizer trees hold types jax.export
cannot serialize, so programs are exported flat), ``<key>.json`` (human-readable metadata).
Verified 2026-09-26 on TPU (src/openembed/tools/export_probe.py): outputs bit-identical to the jit, Pallas kernels included."""
from __future__ import annotations

import dataclasses
import glob
import hashlib
import json
import os
import time
from typing import Any, Mapping, Optional

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
PROGRAM_FILES = (
    tuple(sorted(glob.glob(os.path.join(SRC, "models", "*.py"))))
    + tuple(os.path.join(HERE, f) for f in ("train_step.py", "model_tpu.py", "losses.py", "lora.py", "state.py",
                                            "fsdp.py"))       # 2026-10-17: the train step imports openembed.fsdp
)


def code_digest(files=PROGRAM_FILES) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(os.path.relpath(f, SRC).encode())
        with open(f, "rb") as fh:
            h.update(fh.read())
    return h.hexdigest()[:16]


def versions() -> dict:
    import jax
    import jaxlib
    out = {"jax": jax.__version__, "jaxlib": jaxlib.__version__}
    try:
        out["backend"] = jax.extend.backend.get_backend().platform_version
    except Exception:                                                                       # noqa: BLE001
        out["backend"] = jax.default_backend()
    return out


def _plain(x: Any):
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, Mapping):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    return x if isinstance(x, (int, float, str, bool)) or x is None else str(x)


def program_key(factory_key, *, configs: Mapping[str, Any], n_devices: int, n_processes: int, extra: Optional[Mapping] = None,
                code: Optional[str] = None) -> str:
    """Hex key of one program. ``factory_key`` = StepFactory.program_key(...); ``configs`` = the dataclass configs
    (model, optimizer, loss) and other program-determining settings."""
    import jax
    ident = {"factory_key": _plain(factory_key), "code": code or code_digest(), "configs": _plain(configs),
             "matmul_precision": str(jax.config.jax_default_matmul_precision), "versions": versions(),
             "n_devices": int(n_devices), "n_processes": int(n_processes), "extra": _plain(extra or {})}
    return hashlib.sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()[:24]


class ProgramStore:
    def __init__(self, root: str):
        self.root = root.rstrip("/")
        self.is_gcs = self.root.startswith("gs://")
        self._client = None
        if not self.is_gcs:
            os.makedirs(self.root, exist_ok=True)

    # -------------------------------------------------------------- bytes
    def _gcs(self):
        if self._client is None:
            from google.cloud import storage
            self._client = storage.Client()
        return self._client

    def _read(self, name: str) -> Optional[bytes]:
        if self.is_gcs:
            from google.api_core.exceptions import NotFound
            bucket, _, prefix = self.root[len("gs://"):].partition("/")
            try:
                return self._gcs().bucket(bucket).blob(f"{prefix}/{name}").download_as_bytes()
            except NotFound:
                return None
        path = os.path.join(self.root, name)
        if not os.path.exists(path):
            return None
        with open(path, "rb") as fh:
            return fh.read()

    def _write(self, name: str, data: bytes) -> None:
        if self.is_gcs:
            bucket, _, prefix = self.root[len("gs://"):].partition("/")
            self._gcs().bucket(bucket).blob(f"{prefix}/{name}").upload_from_string(data)
            return
        path = os.path.join(self.root, name)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)

    # -------------------------------------------------------------- programs
    def get(self, key: str):
        """-> (blob, trees) or None when either part is missing."""
        blob = self._read(f"{key}.bin")
        if blob is None:
            return None
        trees = self._read(f"{key}.trees.pkl")
        return None if trees is None else (blob, trees)

    def put(self, key: str, blob: bytes, trees: bytes, meta: Optional[Mapping] = None) -> None:
        blob, trees = bytes(blob), bytes(trees)     # Exported.serialize() returns a bytearray; upload_from_string wants bytes
        self._write(f"{key}.trees.pkl", trees)
        self._write(f"{key}.json", json.dumps(dict(_plain(meta or {}), key=key, blob_bytes=len(blob),
                                                   written=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())),
                                              sort_keys=True, indent=1).encode())
        self._write(f"{key}.bin", blob)                                  # last: a program is complete only with its blob
