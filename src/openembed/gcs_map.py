"""Read-time bucket remap: train in another region from a byte-identical copy of the data (2026-10-10).

The data were copied from ``gs://openembed-release/v1/`` to the same relative paths
under ``gs://your-bucket-2/...``, because the us-east5 pods' service account cannot read the us-central1 bucket.
Every URI the code KEEPS stays logical (the central one): registry sources, tree manifests, blocklist keys, teacher-
store parts and fingerprints, run fingerprints, checkpoint records. Only the calls that touch GCS translate, through
:func:`physical`; listings translate their results back through :func:`logical`, so callers never see a physical URI.

``OPENEMBED_GCS_MAP="gs://logical/prefix/=gs://physical/prefix/[,...]"`` (both sides end with ``/``; the first matching
entry wins). Unset or empty = identity, i.e. nothing changes for runs in us-central1.
"""
from __future__ import annotations

import os

__all__ = ["physical", "logical", "active", "pairs"]

_CACHE: dict[str, tuple[tuple[str, str], ...]] = {}


def pairs() -> tuple[tuple[str, str], ...]:
    """The (logical, physical) prefix pairs of ``OPENEMBED_GCS_MAP`` (parsed once per value)."""
    raw = os.environ.get("OPENEMBED_GCS_MAP", "").strip()
    got = _CACHE.get(raw)
    if got is None:
        out = []
        for item in (s.strip() for s in raw.split(",")):
            if not item:
                continue
            lo, sep, ph = item.partition("=")
            if not sep or not lo.startswith("gs://") or not ph.startswith("gs://") or not lo.endswith("/") \
                    or not ph.endswith("/"):
                raise ValueError(f"OPENEMBED_GCS_MAP entry {item!r}: want gs://logical/prefix/=gs://physical/prefix/")
            out.append((lo, ph))
        got = _CACHE[raw] = tuple(out)
    return got


def active() -> bool:
    return bool(pairs())


def physical(uri: str) -> str:
    """Where a logical URI (or glob pattern) is read or written."""
    if not isinstance(uri, str) or not uri.startswith("gs://"):
        return uri
    for lo, ph in pairs():
        if uri.startswith(lo):
            return ph + uri[len(lo):]
    return uri


def logical(uri: str) -> str:
    """The logical URI of a physical one (listing results)."""
    if not isinstance(uri, str) or not uri.startswith("gs://"):
        return uri
    for lo, ph in pairs():
        if uri.startswith(ph):
            return lo + uri[len(ph):]
    return uri
