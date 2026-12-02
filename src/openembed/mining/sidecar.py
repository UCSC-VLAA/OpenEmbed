"""Mined side-car objects (plan M6) and the loader hook that resolves them.

Layout, one directory per dataset under ``MINED_ROOT`` (= ``$B/v2data/mined``; env ``OPENEMBED_MINED_ROOT``
overrides it, e.g. a local directory in tests)::

    <root>/<dataset_id>/sidecar.jsonl     one JSON object per record in the ``negatives.MinedEntry``
                                          contract (``JsonlMinedSidecar`` reads it; extra keys ignored)
    <root>/<dataset_id>/stats.json        mining statistics (pool size, coverage, filter drop rates, ...)
    <root>/<dataset_id>/_COMPLETE.json    schema ``wemm_mined_complete_v1``: sha256 + rows of the side-car,
                                          teacher id, pool sha256, registry hash, gate verdict, pointers.
                                          The loader refuses a side-car whose sha256 differs from it.

``default_mined_sidecars(specs, source)`` is what ``OpenEmbedLoader`` calls when it is constructed without an
explicit ``mined=`` mapping: every spec with ``"mined"`` in ``(neg_primary, neg_fallback)`` gets its
side-car loaded (and verified) from this layout; a dataset without a complete side-car is an error
(the registry promised mined negatives). The sha256 per dataset goes into the loader fingerprint.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import hashlib
import json
import os
import time
from typing import Callable, Iterable, Mapping

from openembed import negatives as N
from openembed.registry import DatasetSpec

__all__ = ["MINED_ROOT_DEFAULT", "COMPLETE_SCHEMA", "mined_root", "dataset_dir", "sidecar_uri", "stats_uri",
           "complete_uri", "read_bytes", "complete_record", "load_sidecar", "mined_datasets", "default_mined_sidecars"]

MINED_ROOT_DEFAULT = f"{OPENEMBED_ROOT}/v2data/mined"
COMPLETE_SCHEMA = "wemm_mined_complete_v1"


def mined_root() -> str:
    return (os.environ.get("OPENEMBED_MINED_ROOT") or MINED_ROOT_DEFAULT).rstrip("/")


def dataset_dir(dataset_id: str, root: str | None = None) -> str:
    return f"{root or mined_root()}/{dataset_id}"


def sidecar_uri(dataset_id: str, root: str | None = None) -> str:
    return f"{dataset_dir(dataset_id, root)}/sidecar.jsonl"


def stats_uri(dataset_id: str, root: str | None = None) -> str:
    return f"{dataset_dir(dataset_id, root)}/stats.json"


def complete_uri(dataset_id: str, root: str | None = None) -> str:
    return f"{dataset_dir(dataset_id, root)}/_COMPLETE.json"


def read_bytes(uri: str, source=None) -> bytes:
    """Whole object: local path directly, gs:// through a ``openembed.streams.ByteSource`` (default
    ``LocalGcloudSource``); a failed transfer raises instead of returning a short object."""
    if not uri.startswith("gs://"):
        with open(uri, "rb") as fh:
            return fh.read()
    if source is None:
        from openembed.streams import LocalGcloudSource
        source = LocalGcloudSource()
    handle = source.open(uri, 0)
    stream = handle[0] if isinstance(handle, tuple) else handle
    try:
        data = stream.read()
        finish = getattr(source, "finish", None)
        err = finish(handle) if finish is not None else None
        if err:
            raise IOError(f"{uri}: {err}")
    finally:
        source.close(handle)
    return data


def complete_record(dataset_id: str, sidecar_bytes: bytes, *, rows: int, dataset_rows: int, teacher_id: str,
                    pool_sha256: str, pool_size: int, registry_hash: str, gate: Mapping | None = None,
                    pointers: Mapping | None = None, extra: Mapping | None = None) -> dict:
    return {"schema": COMPLETE_SCHEMA, "dataset_id": dataset_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sidecar": {"file": "sidecar.jsonl", "sha256": hashlib.sha256(sidecar_bytes).hexdigest(),
                        "bytes": len(sidecar_bytes), "rows": int(rows)},
            "dataset_rows": int(dataset_rows), "coverage": (float(rows) / dataset_rows if dataset_rows else 0.0),
            "teacher_id": teacher_id, "pool": {"sha256": pool_sha256, "size": int(pool_size)},
            "registry_hash": registry_hash, "gate": dict(gate or {}), "pointers": dict(pointers or {}),
            **dict(extra or {})}


def load_sidecar(dataset_id: str, root: str | None = None, source=None, *, verify: bool = True
                 ) -> tuple[N.JsonlMinedSidecar, dict]:
    """Side-car of one dataset + its ``_COMPLETE.json``; sha256 verified unless ``verify=False``."""
    comp = json.loads(read_bytes(complete_uri(dataset_id, root), source).decode("utf-8"))
    if comp.get("schema") != COMPLETE_SCHEMA:
        raise ValueError(f"{dataset_id}: _COMPLETE.json schema {comp.get('schema')!r} != {COMPLETE_SCHEMA}")
    if comp.get("dataset_id") != dataset_id:
        raise ValueError(f"{dataset_id}: _COMPLETE.json belongs to {comp.get('dataset_id')!r}")
    data = read_bytes(sidecar_uri(dataset_id, root), source)
    if verify:
        got = hashlib.sha256(data).hexdigest()
        if got != comp["sidecar"]["sha256"]:
            raise ValueError(f"{dataset_id}: side-car sha256 {got[:16]} != _COMPLETE.json {comp['sidecar']['sha256'][:16]}")
    side = N.JsonlMinedSidecar(data.decode("utf-8").splitlines())
    if len(side) != int(comp["sidecar"]["rows"]):
        raise ValueError(f"{dataset_id}: side-car has {len(side)} rows, _COMPLETE.json says {comp['sidecar']['rows']}")
    return side, comp


def mined_datasets(specs: Iterable[DatasetSpec]) -> list[str]:
    return sorted(s.name for s in specs if "mined" in (s.neg_primary, s.neg_fallback))


def default_mined_sidecars(specs: Iterable[DatasetSpec], source=None, root: str | None = None,
                           log: Callable[[str], None] | None = None) -> tuple[dict[str, N.JsonlMinedSidecar], dict[str, dict]]:
    """Side-cars for every spec that names ``mined`` as a negative source, plus their fingerprint
    entries ``{dataset: {sha256, rows, teacher_id}}`` (for the loader's resume fingerprint)."""
    out: dict[str, N.JsonlMinedSidecar] = {}
    fp: dict[str, dict] = {}
    for name in mined_datasets(specs):
        t0 = time.time()
        side, comp = load_sidecar(name, root, source)
        out[name] = side
        fp[name] = {"sha256": comp["sidecar"]["sha256"], "rows": int(comp["sidecar"]["rows"]),
                    "teacher_id": comp.get("teacher_id", "")}
        if log:
            log(f"[wemm-mined] {name}: {len(side)} side-car entries (sha256 {fp[name]['sha256'][:12]}, "
                f"coverage {comp.get('coverage', 0):.4f}) from {dataset_dir(name, root)} in {time.time() - t0:.1f}s")
    return out, fp
