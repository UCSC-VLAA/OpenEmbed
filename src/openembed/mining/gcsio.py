"""Tiny gs:// helpers for the mining jobs (``gcloud storage`` subprocesses; hosts have no client lib).

Writes are refused outside the mining prefixes (east5 ``.../OpenEmbed/mining/``, central1
``.../OpenEmbed/v2data/mined/``, ``.../OpenEmbed/v2data/p0b/`` and ``.../OpenEmbed/v2data/teacher/`` (teacher
embeddings of training rows, ``teacher_rows``)) so a bug can never touch a source object.
The central1 working prefix exists because P0-b ran there: the east5 pod was held by another user, and a central1
host cannot read the east5 bucket at all (403), so the teacher was copied over and the inputs were made from the
central1 tree. It is kept separate from ``v2data/mined/``, which holds PUBLISHED side-cars only.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import json
import os
import subprocess
import time

WRITE_PREFIXES = (f"{OPENEMBED_ROOT}/mining/",
                  f"{OPENEMBED_ROOT}/v2data/mined/",
                  f"{OPENEMBED_ROOT}/v2data/p0b/",
                  f"{OPENEMBED_ROOT}/v2data/teacher/",
                  # 2026-10-16 (arm C of the tier-1 plan): teacher passes on us-east5 pods write their
                  # embeddings to the east copy's teacher/ (an east pod cannot write the central bucket); teacher/ holds
                  # only teacher embeddings, never a source object.
                  f"{OPENEMBED_ROOT}/v2data/teacher/")


class GcsError(RuntimeError):
    pass


def _run(cmd: list[str], *, retries: int = 3, timeout: float = 3600) -> subprocess.CompletedProcess:
    last = None
    for attempt in range(retries):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0:
            return r
        last = r
        time.sleep(2.0 * (attempt + 1))
    raise GcsError(f"{' '.join(cmd[:4])} ...: exit {last.returncode}: {last.stderr.strip()[-500:]}")


def guard_write(uri: str) -> None:
    if not uri.startswith(WRITE_PREFIXES):
        raise GcsError(f"refusing to write outside the mining prefixes: {uri}")


def is_gs(uri: str) -> bool:
    return uri.startswith("gs://")


def ls(pattern: str) -> list[str]:
    """Object URIs matching ``pattern`` (empty list when nothing matches)."""
    r = subprocess.run(["gcloud", "storage", "ls", pattern], capture_output=True, text=True)
    if r.returncode != 0:
        if "matched no objects" in r.stderr or "not found" in r.stderr.lower():
            return []
        raise GcsError(r.stderr.strip()[-500:])
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip().startswith("gs://")]


def exists(uri: str) -> bool:
    return uri in ls(uri)


def cat_bytes(uri: str) -> bytes:
    if not is_gs(uri):
        with open(uri, "rb") as fh:
            return fh.read()
    r = _run(["gcloud", "storage", "cat", uri])
    return r.stdout.encode("utf-8") if isinstance(r.stdout, str) else r.stdout


def cat_text(uri: str) -> str:
    if not is_gs(uri):
        with open(uri, encoding="utf-8") as fh:
            return fh.read()
    return _run(["gcloud", "storage", "cat", uri]).stdout


def read_json(uri: str):
    return json.loads(cat_text(uri))


def cp(src: str, dst: str, *, recursive: bool = False) -> None:
    if is_gs(dst):
        guard_write(dst)
    if not is_gs(dst):
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    cmd = ["gcloud", "storage", "cp"] + (["-r"] if recursive else []) + [src, dst]
    _run(cmd)


def put_text(dst: str, text: str) -> None:
    if is_gs(dst):
        guard_write(dst)
        tmp = f"/tmp/gcsio_{os.getpid()}_{int(time.time() * 1000)}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        try:
            cp(tmp, dst)
        finally:
            os.remove(tmp)
    else:
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "w", encoding="utf-8") as fh:
            fh.write(text)


def put_bytes(dst: str, data: bytes) -> None:
    """Upload bytes without a local file (``gcloud storage cp - <dst>`` reads stdin)."""
    if not is_gs(dst):
        os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
        with open(dst, "wb") as fh:
            fh.write(data)
        return
    guard_write(dst)
    last = None
    for attempt in range(3):
        r = subprocess.run(["gcloud", "storage", "cp", "-", dst], input=data, capture_output=True, timeout=3600)
        if r.returncode == 0:
            return
        last = r
        time.sleep(2.0 * (attempt + 1))
    raise GcsError(f"gcloud storage cp - {dst}: exit {last.returncode}: {last.stderr.decode('utf-8', 'replace')[-500:]}")


def put_json(dst: str, obj) -> None:
    put_text(dst, json.dumps(obj, indent=1, ensure_ascii=False, sort_keys=True) + "\n")


def wait_for(uris: list[str], *, poll_s: float = 20.0, timeout_s: float = 7200.0, log=None) -> None:
    """Block until every URI exists (a cross-host barrier through GCS)."""
    t0 = time.time()
    missing = list(uris)
    while missing:
        present = set()
        for u in missing:
            if exists(u):
                present.add(u)
        missing = [u for u in missing if u not in present]
        if not missing:
            return
        if time.time() - t0 > timeout_s:
            raise GcsError(f"barrier timeout after {timeout_s:.0f}s; still missing {missing[:4]} ...")
        if log:
            log(f"  waiting for {len(missing)} object(s), e.g. {os.path.basename(missing[0])} ({time.time() - t0:.0f}s)")
        time.sleep(poll_s)
