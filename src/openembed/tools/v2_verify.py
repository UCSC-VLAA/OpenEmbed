#!/usr/bin/env python3
"""C'2 v2_verify: sample registry datasets through their read-time adapters and check them.

Plan section C'2. For every registry dataset (enabled ones must pass, disabled ones are
reported) this tool:

1. **Samples.** Resolves the sources (globs through ``gcloud storage ls -l``, manifests
   through ``gcloud storage cat``, ``--source-override`` local globs), picks >= 3 shards spread
   evenly over the source list, and streams the first N records of each with
   ``tfrecord_peek`` (``verify="length"``). For ``#src=`` sources it first probes 20 records
   of up to 24 spread shards and reads shards that contain the value. Raw prefixes are cached
   under ``--cache-dir`` (extended with ranged reads when more records are needed), so reruns
   and datasets sharing shards do not download again. Nothing is written to GCS.
   Planned caption-pool manifests that do not exist on GCS yet are generated locally
   (``recap_dc1b_minus_enrich.txt`` = cp_from_jax shards not in the enrich manifest,
   ``dfn_beyond_cp_prefix.txt`` = datacomp_dfn shards 140147..331155).
2. **Adapts and checks.** Every sampled raw record goes through ``openembed.adapters.adapt`` (with
   ``keep_invalid=True``, so rejected rows stay visible), then:
   (a) ``records.record_problems(check_keys=True)``, spec identity fields, ``group_key != 0``;
   (b) residue of any registry instruction, eval ``tgt_inst``, stored prefix or v3 template
       inside ``query_text``/``target_text``/``neg_texts``; non-empty ``instruction``; media
       placeholders; literal special tokens; HTML entities;
   (c) negatives equal to the positive; negatives equal to the positive of another sampled
       record with the same ``group_key`` AND the same query (duplicate-query false
       negatives); image negatives whose content key equals ``group_key`` (informational:
       expected for source-image negatives);
   (d) eval-twin label vocabulary (``tests/fixtures/adapters/eval_label_sets.json``);
   (e) ``image_processing.preprocess_image(max_pixels=1280*32*32)`` on every unique image,
       failures by exception, visual tokens;
   (f) ``prompt_format.encode`` lengths: query item = ``"{instruction} {query_text}"``, target
       item = target text, negatives; text part vs the 1024-token text bin;
   (g) records per sampled raw record.
3. **Writes.** One JSON line per dataset to ``--partial`` (``--resume`` skips datasets already
   there for the same registry hash) and renders ``--report``. A block between
   ``<!-- MANUAL-BEGIN -->`` and ``<!-- MANUAL-END -->`` of an existing report is preserved.

``--throughput NAMES`` times parse + adapt + decode on one core over cached raw records.

    PYTHONPATH=src python3 -m openembed.tools.v2_verify --all --extras --workers 10 \\
        --cache-dir /tmp/v2cache --source-override grd/oi_crop=/path/*.tfrecord
    PYTHONPATH=src python3 -m openembed.tools.v2_verify --report-only
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import argparse
import concurrent.futures as cf
import datetime as _dt
import fnmatch
import glob
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import threading
import time
import traceback
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import numpy as np  # noqa: E402

from openembed import adapters as A  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.registry import (DatasetSpec, load_registry_module, parse_source,  # noqa: E402
                           registry_hash)
from openembed.tools import tfrecord_peek as tp  # noqa: E402

REPO_ROOT = os.path.dirname(_SRC)
DEFAULT_REGISTRY = "configs/openembed/stage1_registry.py"
DEFAULT_PARTIAL = os.path.join(REPO_ROOT, "artifacts", "v2_verify_partial.jsonl")
DEFAULT_REPORT = os.path.join(REPO_ROOT, "artifacts", "v2_verify_report.md")
DEFAULT_LABELS = os.path.join(REPO_ROOT, "tests", "fixtures", "adapters", "eval_label_sets.json")

TEXT_BIN_CAP = 1024
MIN_RAW = 1000
MIN_RAW_CAPTION_POOL = 300
ENRICH_RAW = 6000            # one image sample feeds every enrich family (QA families are sparse)
MIN_SHARDS = 3
PROBE_SHARDS = 24
PROBE_RECORDS = 20
MAX_READ_PER_SHARD = 40000
DECODE_FAIL_MAX = 0.005      # enabled datasets fail above this fraction of records
INVALID_WARN_MAX = 0.01      # adapter-rejected rows above this fraction of raw records fail

B = f"{OPENEMBED_ROOT}"
S = f"{B}/OpenEmbed-Stage2-Data"
ENRICH_PROD_MANIFEST = f"{B}/stage0/enrich_prod/manifest.txt"
ENRICH_TRAIN_MANIFEST = f"{B}/stage0/enrich_train/manifest_200Mu.txt"
CP_SHARDS = 140147
DFN_SHARDS = 331156
DFN_PATTERN = "gs://your-bucket/datacomp_dfn/datacomp_dfn-full.tfrecord-{:06d}-of-331156"

LABEL_TWINS = ("Place365", "SUN397", "ImageNet-1K", "VOC2007", "N24News", "HatefulMemes")
INFORMATIONAL_LABELS = {"cls/imagenet21k": "ObjectNet"}
EXTRA_TEMPLATE_NEEDLES = ("Answer the question using a single word or phrase",
                          "Answer with the option's letter from the given choices directly")
_ENTITY = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|amp|lt|gt|quot|apos|nbsp);")
_SPECIAL = re.compile(r"<\|[A-Za-z0-9_]+\|>")

THROUGHPUT_DEFAULT = (
    "enrich/cap_dense", "enrich/qa_attribute", "edit/scaleedit", "edit/omniedit", "mmeb/CIRR",
    "doc/docvqa_q2page", "doc/docbank_pages", "cls/imagenet21k", "cls/places365", "mmeb/MSCOCO_grd",
    "gen/vqa", "ext/llavanext_vqa", "recap/dc1b_dense", "text/msmarco_passage",
)


def _log(msg: str) -> None:
    print(f"[v2_verify {_dt.datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================== storage
def _h(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def _write_json(path: str, obj: Any) -> None:
    tmp = f"{path}.tmp-{os.getpid()}-{threading.get_ident()}"
    with open(tmp, "w") as fh:
        json.dump(obj, fh)
    os.replace(tmp, path)


def _frame_iter(fh, limit: int | None = None) -> Iterable[bytes]:
    """Cache framing: uint64 length + payload (no CRC; private format)."""
    n = 0
    while limit is None or n < limit:
        head = fh.read(8)
        if len(head) < 8:
            return
        (ln,) = struct.unpack("<Q", head)
        data = fh.read(ln)
        if len(data) < ln:
            raise IOError("truncated cache frame")
        yield data
        n += 1


class Store:
    """gcloud listings, small objects and raw record prefixes, all cached under ``root``."""

    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        for sub in ("listings", "objects", "raw", "manifests"):
            os.makedirs(os.path.join(self.root, sub), exist_ok=True)
        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._glock = threading.Lock()
        self.downloaded_bytes = 0
        self.gcloud_calls = 0

    def _lock(self, key: str) -> threading.Lock:
        with self._glock:
            return self._locks[key]

    # ---- listings / objects
    def ls(self, pattern: str) -> list[tuple[int, str]]:
        if not pattern.startswith("gs://"):
            return [(os.path.getsize(p), p) for p in sorted(glob.glob(pattern)) if os.path.isfile(p)]
        path = os.path.join(self.root, "listings", _h(pattern) + ".json")
        with self._lock(path):
            if os.path.exists(path):
                with open(path) as fh:
                    return [tuple(x) for x in json.load(fh)["objects"]]
            r = subprocess.run(["gcloud", "storage", "ls", "-l", pattern], capture_output=True,
                               text=True, timeout=3600)
            self.gcloud_calls += 1
            objs = []
            for line in r.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0].isdigit() and parts[-1].startswith("gs://"):
                    objs.append((int(parts[0]), parts[-1]))
            objs.sort(key=lambda x: x[1])
            err = r.stderr.strip()
            if r.returncode != 0 and not objs and "matched no objects" not in err:
                raise RuntimeError(f"gcloud storage ls {pattern}: {err[-400:]}")
            _write_json(path, {"pattern": pattern, "objects": objs, "stderr": err[-400:]})
            return objs

    def cat(self, uri: str) -> bytes | None:
        if not uri.startswith("gs://"):
            return open(uri, "rb").read() if os.path.exists(uri) else None
        path = os.path.join(self.root, "objects", _h(uri))
        with self._lock(path):
            if os.path.exists(path + ".missing"):
                return None
            if os.path.exists(path):
                return open(path, "rb").read()
            r = subprocess.run(["gcloud", "storage", "cat", uri], capture_output=True, timeout=3600)
            self.gcloud_calls += 1
            if r.returncode != 0:
                err = r.stderr.decode("utf-8", "replace")
                if "matched no objects" in err or "No URLs matched" in err:
                    open(path + ".missing", "w").close()
                    return None
                raise RuntimeError(f"gcloud storage cat {uri}: {err[-400:]}")
            with open(path + ".tmp", "wb") as fh:
                fh.write(r.stdout)
            os.replace(path + ".tmp", path)
            self.downloaded_bytes += len(r.stdout)
            return r.stdout

    # ---- raw prefixes
    def read_prefix(self, uri: str, n: int) -> tuple[list[bytes], bool]:
        """First ``n`` payloads of a shard and whether the shard ended before ``n``."""
        if not uri.startswith("gs://"):
            with open(uri, "rb") as fh:
                payloads = list(tp.iter_tfrecord(fh, verify="length", limit=n))
            return payloads, len(payloads) < n
        base = os.path.join(self.root, "raw", _h(uri))
        with self._lock(base):
            meta = None
            if os.path.exists(base + ".json"):
                with open(base + ".json") as fh:
                    meta = json.load(fh)
            if meta and (meta["n"] >= n or meta["eof"]):
                with open(base + ".bin", "rb") as fh:
                    payloads = list(_frame_iter(fh, n))
                return payloads, bool(meta["eof"]) and meta["n"] <= n
            have_n = meta["n"] if meta else 0
            offset = meta["offset"] if meta else 0
            got, eof, new_offset = self._stream(uri, offset, n - have_n, base + ".bin", append=bool(meta))
            _write_json(base + ".json", {"uri": uri, "n": have_n + got, "eof": eof, "offset": new_offset})
            with open(base + ".bin", "rb") as fh:
                payloads = list(_frame_iter(fh, n))
            return payloads, eof

    def _stream(self, uri: str, offset: int, n: int, path: str, append: bool) -> tuple[int, bool, int]:
        cmd = ["gcloud", "storage", "cat"] + (["-r", f"{offset}-"] if offset else []) + [uri]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=1 << 20,
                                start_new_session=True)
        self.gcloud_calls += 1
        got, nbytes = 0, 0
        tmp = path + ".part"
        try:
            with open(tmp, "wb") as out:
                for payload in tp.iter_tfrecord(proc.stdout, verify="length", limit=n):
                    out.write(struct.pack("<Q", len(payload)))
                    out.write(payload)
                    got += 1
                    nbytes += 16 + len(payload)
        finally:
            err = ""
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, 9)
                except (ProcessLookupError, PermissionError):
                    proc.kill()
            proc.wait(timeout=60)
            if proc.returncode not in (0, -9, None):
                err = proc.stderr.read().decode("utf-8", "replace")[-400:]
            proc.stdout.close()
            proc.stderr.close()
        if got == 0 and err.strip():
            range_end = offset > 0 and ("416" in err or "satisfiable" in err.lower() or "range" in err.lower())
            if not range_end:
                os.remove(tmp)
                raise RuntimeError(f"read {uri} (offset {offset}): {err}")
        with open(tmp, "rb") as src, open(path, "ab" if append else "wb") as dst:
            while True:
                chunk = src.read(1 << 22)
                if not chunk:
                    break
                dst.write(chunk)
        os.remove(tmp)
        self.downloaded_bytes += nbytes
        return got, got < n, offset + nbytes


# =========================================================================== sources
@dataclass
class SourcePlan:
    source: str
    base: str
    filters: dict
    kind: str
    shards: list
    bytes_total: int = 0


def generated_manifests(store: Store) -> tuple[dict[str, list[str]], dict]:
    """Local versions of the two planned caption-pool partition manifests."""
    prod = store.cat(ENRICH_PROD_MANIFEST)
    train = store.cat(ENRICH_TRAIN_MANIFEST)
    info: dict[str, Any] = {}
    out: dict[str, list[str]] = {}
    if prod is None or train is None:
        info["error"] = "enrich manifests unreadable"
        return out, info
    prod_lines = [x.strip() for x in prod.decode().splitlines() if x.strip()]
    mism = [i for i, u in enumerate(prod_lines) if not u.endswith(f"-{i:06d}-of-{CP_SHARDS:06d}")]
    enrich_ids, bad = set(), 0
    for u in train.decode().split():
        m = re.search(r"/(\d{6})\.tfrecord$", u)
        if m:
            enrich_ids.add(int(m.group(1)))
        else:
            bad += 1
    recap = [u for i, u in enumerate(prod_lines) if i not in enrich_ids]
    dfn = [DFN_PATTERN.format(i) for i in range(CP_SHARDS, DFN_SHARDS)]
    out["recap_dc1b_minus_enrich.txt"] = recap
    out["dfn_beyond_cp_prefix.txt"] = dfn
    for name, lines in out.items():
        with open(os.path.join(store.root, "manifests", name), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    info.update(prod_lines=len(prod_lines), prod_index_mismatches=len(mism), enrich_shards=len(enrich_ids),
                enrich_unparsed=bad, recap_shards=len(recap), dfn_shards=len(dfn),
                recap_sha256=hashlib.sha256(("\n".join(recap) + "\n").encode()).hexdigest(),
                dfn_sha256=hashlib.sha256(("\n".join(dfn) + "\n").encode()).hexdigest(),
                local_dir=os.path.join(store.root, "manifests"))
    return out, info


def resolve_sources(spec: DatasetSpec, store: Store, overrides: Mapping[str, str],
                    generated: Mapping[str, list[str]]) -> list[SourcePlan]:
    if spec.name in overrides:
        pat = overrides[spec.name]
        objs = store.ls(pat)
        return [SourcePlan(pat, pat, {}, "override", [u for _, u in objs], sum(s for s, _ in objs))]
    plans = []
    for src in spec.sources:
        base, filters = parse_source(src)
        if base.endswith(".txt"):
            data = store.cat(base)
            if data is None and os.path.basename(base) in generated:
                lines, kind = list(generated[os.path.basename(base)]), "manifest (generated locally)"
            elif data is None:
                lines, kind = [], "manifest (missing)"
            else:
                lines, kind = [x.strip() for x in data.decode().splitlines() if x.strip()], "manifest"
            plans.append(SourcePlan(src, base, filters, kind, lines))
        elif any(ch in base for ch in "*?["):
            objs = store.ls(base)
            plans.append(SourcePlan(src, base, filters, "glob", [u for _, u in objs], sum(s for s, _ in objs)))
        else:
            objs = [o for o in store.ls(base.rstrip("/") + "/**") if "tfrecord" in os.path.basename(o[1])]
            plans.append(SourcePlan(src, base, filters, "dir" if objs else "dir (missing)",
                                    [u for _, u in objs], sum(s for s, _ in objs)))
    return plans


# =========================================================================== sampling
def spread(n: int, k: int) -> list[int]:
    """``k`` indices evenly spread over ``range(n)`` (first and last included)."""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [0]
    return sorted({round(i * (n - 1) / (k - 1)) for i in range(k)})


def distribute(total: int, caps: Sequence[int]) -> list[int]:
    """Split ``total`` as evenly as possible under per-item caps (water filling)."""
    out = [0] * len(caps)
    left = total
    open_ = [i for i, c in enumerate(caps) if c > 0]
    while left > 0 and open_:
        share = max(1, left // len(open_))
        nxt = []
        for i in open_:
            give = min(share, caps[i] - out[i], left)
            out[i] += give
            left -= give
            if out[i] < caps[i]:
                nxt.append(i)
            if left <= 0:
                break
        open_ = nxt
    return out


def _src_match(payload: bytes, filters: Mapping[str, str]) -> bool:
    ex = tp.parse_example(payload)
    for key, want in filters.items():
        _, vals = ex.get(key, (None, []))
        got = bytes(vals[0]).decode("utf-8", "replace") if vals else ""
        if got != want:
            return False
    return True


@dataclass
class ShardSample:
    uri: str
    filters: dict
    items: list                 # [(ordinal, payload)]
    n_read: int
    eof: bool
    probe_frac: float = 1.0


def sample_dataset(spec: DatasetSpec, plans: list[SourcePlan], store: Store, n_raw: int, k_min: int,
                   pool: cf.ThreadPoolExecutor) -> tuple[list[ShardSample], dict]:
    usable = [p for p in plans if p.shards]
    info: dict[str, Any] = {"available_shards": sum(len(p.shards) for p in usable)}
    if not usable:
        return [], info
    k_total = min(max(k_min, len(usable)), info["available_shards"])
    alloc = distribute(k_total, [len(p.shards) for p in usable])
    chosen: list[tuple[SourcePlan, str, float]] = []
    probes = {}
    for p, k in zip(usable, alloc):
        if not p.filters:
            chosen += [(p, p.shards[i], 1.0) for i in spread(len(p.shards), k)]
            continue
        idx = spread(len(p.shards), min(len(p.shards), PROBE_SHARDS))
        futs = {i: pool.submit(store.read_prefix, p.shards[i], PROBE_RECORDS) for i in idx}
        fracs = {}
        for i, f in futs.items():
            pl, _ = f.result()
            fracs[i] = sum(_src_match(x, p.filters) for x in pl) / max(len(pl), 1)
        probes[p.source] = {os.path.basename(p.shards[i]): round(fr, 3) for i, fr in fracs.items()}
        match = [i for i in idx if fracs[i] > 0]
        chosen += [(p, p.shards[match[j]], fracs[match[j]]) for j in spread(len(match), k)]
    info["probes"] = probes
    if not chosen:
        return [], info
    need_each = math.ceil(n_raw / len(chosen))
    want = {j: min(MAX_READ_PER_SHARD, math.ceil(need_each / max(fr, 0.02) * (1.25 if fr < 1 else 1.0)))
            for j, (_, _, fr) in enumerate(chosen)}
    results: dict[int, tuple[list, int, bool]] = {}
    for _round in range(8):
        futs = {j: pool.submit(store.read_prefix, chosen[j][1], want[j]) for j in want}
        for j, f in futs.items():
            payloads, eof = f.result()
            p = chosen[j][0]
            items = [(o, x) for o, x in enumerate(payloads) if not p.filters or _src_match(x, p.filters)]
            results[j] = (items, len(payloads), eof)
        total = sum(len(v[0]) for v in results.values())
        if total >= n_raw:
            break
        grow = {j: min(MAX_READ_PER_SHARD, nread * 2) for j, (_, nread, eof) in results.items()
                if not eof and nread < MAX_READ_PER_SHARD}
        if not grow:
            break
        want = grow
    quota = distribute(n_raw, [len(results[j][0]) for j in range(len(chosen))])
    samples = []
    for j, (p, uri, fr) in enumerate(chosen):
        items, nread, eof = results[j]
        samples.append(ShardSample(uri, dict(p.filters), items[:quota[j]], nread, eof, fr))
    return samples, info


# =========================================================================== checks
def _needle_variants(cand: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    out, seen = [], set()
    for name, text in cand:
        for v in (text.strip(), text.strip().rstrip(".:?").rstrip()):
            if len(v) >= 16 and v not in seen:
                seen.add(v)
                out.append((name, v))
    return out


def global_needles(module) -> tuple[list[tuple[str, str]], dict[str, list[tuple[str, str]]]]:
    """Instruction-like strings that must never sit inside content.

    Returns (needles checked for every dataset, {suffix_strip_regex: template needles}). The v3
    classification templates ('What object is shown in this image?') are ordinary questions in
    QA data, so they only count as residue for the datasets whose regex strips them."""
    cand: list[tuple[str, str]] = []
    for k, v in module.INSTRUCTIONS.items():
        cand.append((f"inst:{k}", v))
    for k, v in getattr(module, "EVAL_TGT_INST", {}).items():
        if v:
            cand.append((f"tgt_inst:{k}", v))
    for name in sorted(dir(module)):
        v = getattr(module, name)
        if name.startswith("P_") and isinstance(v, str):
            cand.append((f"prefix:{name}", v))
    for s in EXTRA_TEMPLATE_NEEDLES:
        cand.append(("template:answer_format", s))
    templates: dict[str, list[tuple[str, str]]] = {}
    for name in ("RX_PLACES_TEMPLATES", "RX_IN21K_TEMPLATES"):
        rx = getattr(module, name, "")
        body = rx.strip("^$")
        if body.startswith("(?:") and body.endswith(")"):
            body = body[3:-1]
        templates[rx] = _needle_variants((f"template:{name}", alt.replace("\\?", "?").replace("\\.", "."))
                                         for alt in body.split("|"))
    return _needle_variants(cand), templates


def _pct(values: Sequence[float], qs=(50, 99)) -> list[float | None]:
    if not values:
        return [None for _ in qs]
    arr = np.asarray(values, dtype=np.float64)
    return [float(np.percentile(arr, q, method="nearest")) for q in qs]


def _decode_one(item):
    key, data = item
    try:
        from openembed.image_processing import TRAIN_MAX_PIXELS, preprocess_image
        _, grid = preprocess_image(data, max_pixels=TRAIN_MAX_PIXELS)
        t, h, w = (int(x) for x in grid)
        return key, t * h * w // 4, None
    except Exception as e:  # noqa: BLE001 - every failure is a counted outcome
        return key, None, f"{type(e).__name__}: {str(e)[:100]}"


def _pool_init(src: str) -> None:
    if src not in sys.path:
        sys.path.insert(0, src)


def _key_bytes(k: int) -> bytes:
    return int(k).to_bytes(8, "little", signed=True)


def verify_dataset(spec: DatasetSpec, instructions: Mapping[str, str], samples: list[ShardSample], *,
                   tokenizer, decode_pool, labels: Mapping[str, Any],
                   needles: tuple[list[tuple[str, str]], dict[str, list[tuple[str, str]]]]) -> dict:
    always, by_regex = needles
    needles = list(always) + list(by_regex.get(spec.suffix_strip_regex, [])) if spec.suffix_strip_regex \
        else list(always)
    own_needles = A.residue_needles(spec, instructions)
    ctx = A.AdapterContext(keep_invalid=True, collect_examples=3, tokenizer=tokenizer)
    recs: list[R.RecordV2] = []
    raw_bytes = 0
    t0 = time.perf_counter()
    for smp in samples:
        for ordinal, payload in smp.items:
            ctx.at(smp.uri, ordinal, smp.filters)
            raw_bytes += len(payload)
            recs.extend(A.adapt(spec, payload, instructions=instructions, ctx=ctx))
    t_adapt = time.perf_counter() - t0
    raw_n = sum(len(s.items) for s in samples)
    out: dict[str, Any] = {"raw_sampled": raw_n, "raw_bytes": raw_bytes, "records": len(recs),
                           "adapt_seconds": round(t_adapt, 3)}

    # ---- (a) validation + identity
    tags: Counter = Counter()
    examples: dict[str, list] = defaultdict(list)
    valid: list[R.RecordV2] = []
    adapter_rejected = leaked = 0
    for rec in recs:
        adapter_ok = not (A._residue(rec, own_needles) or (spec.adapter != "v2native" and
                                                          R.record_problems(rec, check_keys=False))
                          or (spec.adapter == "v2native" and R.record_problems(rec, check_keys=True)))
        adapter_rejected += not adapter_ok
        probs = R.record_problems(rec, check_keys=True)
        for fld in ("wemm_type", "task_subtype", "modality_sig"):
            if getattr(rec, fld) != getattr(spec, fld):
                probs.append(f"{fld} {getattr(rec, fld)!r} != spec {getattr(spec, fld)!r}")
        if rec.dataset_id != spec.name:
            probs.append(f"dataset_id {rec.dataset_id!r} != spec")
        if rec.group_key == 0:
            probs.append("group_key is 0")
        if not rec.provenance:
            probs.append("provenance empty")
        needle_hit = [n for _, n in needles if n in rec.query_text or n in rec.target_text
                      or any(n in t for t in rec.neg_texts)]
        if needle_hit:
            probs.append(f"content residue: {needle_hit[0]!r}")
        if rec.instruction:
            probs.append("instruction field not empty")
        if probs:
            leaked += adapter_ok
            for p in probs:
                tag = A._problem_tag(p) if not p.startswith("content residue") else "content_residue"
                tags[tag] += 1
                if len(examples[tag]) < 3:
                    examples[tag].append({"problem": p[:200], "provenance": rec.provenance[-160:],
                                          "query_text": rec.query_text[:160], "target_text": rec.target_text[:120],
                                          "adapter_accepted": adapter_ok})
        else:
            valid.append(rec)
    out["valid"] = len(valid)
    out["adapter_rejected"] = adapter_rejected
    out["leaked"] = leaked
    out["pass_rate"] = round(len(valid) / len(recs), 6) if recs else None
    out["problem_tags"] = dict(tags)
    out["problem_examples"] = dict(examples)

    # ---- (b) residue details on valid records (what training sees)
    res: Counter = Counter()
    res_ex: dict[str, list] = defaultdict(list)
    for rec in valid:
        texts = [("query_text", rec.query_text), ("target_text", rec.target_text)] + \
                [("neg_texts", t) for t in rec.neg_texts]
        for fld, t in texts:
            if not t:
                continue
            if any(tok in t for tok in A.MEDIA_PLACEHOLDERS):
                res[f"media_placeholder:{fld}"] += 1
            if "<|" in t and _SPECIAL.search(t):
                res[f"special_token_literal:{fld}"] += 1
                if len(res_ex["special_token_literal"]) < 3:
                    res_ex["special_token_literal"].append(t[:160])
            if "&" in t and _ENTITY.search(t):
                res[f"html_entity:{fld}"] += 1
                if len(res_ex[f"html_entity:{fld}"]) < 3:
                    res_ex[f"html_entity:{fld}"].append(t[:160])
    out["residue"] = dict(res)
    out["residue_examples"] = dict(res_ex)

    # ---- (c) negatives
    pos_by_query: dict[tuple, set] = defaultdict(set)
    qkeys = []
    for rec in valid:
        qimg = _key_bytes(R.content_key(rec.query_image)) if rec.query_image else b""
        qk = (rec.group_key, R.content_key(b"q", qimg, R.normalize_text(rec.query_text).encode()))
        qkeys.append(qk)
        pos_by_query[qk].add(rec.target_key)
    neg = Counter()
    neg_ex: dict[str, list] = defaultdict(list)
    n_text_negs, n_img_negs = [], []
    for rec, qk in zip(valid, qkeys):
        n_text_negs.append(len(rec.neg_texts))
        n_img_negs.append(len(rec.neg_images))
        others = pos_by_query[qk] - {rec.target_key}
        pos_n = R.normalize_text(rec.target_text)
        for t in rec.neg_texts:
            n = R.normalize_text(t)
            if pos_n and n == pos_n:
                neg["text_equals_positive"] += 1
            if others and R.content_key(n.encode()) in others:
                neg["dup_query_positive"] += 1
                if len(neg_ex["dup_query_positive"]) < 3:
                    neg_ex["dup_query_positive"].append({"query": rec.query_text[:120], "positive": rec.target_text[:80],
                                                         "negative": t[:80], "provenance": rec.provenance[-120:]})
        for b in rec.neg_images:
            k = R.content_key(b)
            if rec.target_image and b == rec.target_image:
                neg["image_equals_positive"] += 1
            if others and k in others:
                neg["dup_query_positive"] += 1
            if k == rec.group_key:
                neg["image_is_group_source"] += 1
    k_t, k_i = spec.k_train_text, spec.k_train_image
    out["negatives"] = {
        **dict(neg),
        "records_with_text_negs": sum(1 for x in n_text_negs if x),
        "records_with_image_negs": sum(1 for x in n_img_negs if x),
        "text_negs_mean": round(float(np.mean(n_text_negs)), 3) if n_text_negs else 0.0,
        "image_negs_mean": round(float(np.mean(n_img_negs)), 3) if n_img_negs else 0.0,
        "frac_ge_k_text": (round(sum(1 for x in n_text_negs if x >= k_t) / len(valid), 4) if valid and k_t else None),
        "frac_ge_k_image": (round(sum(1 for x in n_img_negs if x >= k_i) / len(valid), 4) if valid and k_i else None),
    }
    out["negative_examples"] = dict(neg_ex)

    # ---- (d) label vocabulary
    twin = spec.eval_twin if spec.eval_twin in LABEL_TWINS else INFORMATIONAL_LABELS.get(spec.name)
    if twin and twin in labels:
        vocab = set(labels[twin]["labels"])
        t_in = sum(1 for r in valid if r.target_text in vocab)
        negs = [t for r in valid for t in r.neg_texts]
        n_in = sum(1 for t in negs if t in vocab)
        miss = Counter(r.target_text for r in valid if r.target_text not in vocab)
        out["labels"] = {"vocab": twin, "informational": spec.eval_twin not in LABEL_TWINS,
                         "targets": len(valid), "targets_in_vocab": t_in,
                         "targets_in_vocab_frac": round(t_in / len(valid), 6) if valid else None,
                         "negatives": len(negs), "negatives_in_vocab": n_in,
                         "negatives_in_vocab_frac": round(n_in / len(negs), 6) if negs else None,
                         "distinct_targets": len({r.target_text for r in valid}),
                         "missing_top": miss.most_common(8)}

    # ---- (e) decode
    images: dict[int, bytes] = {}
    for rec in valid:
        for b in [rec.query_image, rec.target_image, *rec.neg_images]:
            if b:
                images.setdefault(R.content_key(b), b)
    t1 = time.perf_counter()
    tokens_by_key: dict[int, int | None] = {}
    fail_types: Counter = Counter()
    fail_ex: list = []
    if images:
        for key, ntok, err in decode_pool.map(_decode_one, images.items(), chunksize=4):
            tokens_by_key[key] = ntok
            if err:
                fail_types[err.split(":", 1)[0] + (": aspect" if "aspect ratio" in err else "")] += 1
                if len(fail_ex) < 3:
                    fail_ex.append(err)
    t_decode = time.perf_counter() - t1
    qv, tv, nv = [], [], []
    rec_fail = 0
    for rec in valid:
        bad = False
        for b, acc in ((rec.query_image, qv), (rec.target_image, tv)):
            if b:
                ntok = tokens_by_key.get(R.content_key(b))
                if ntok is None:
                    bad = True
                else:
                    acc.append(ntok)
        for b in rec.neg_images:
            ntok = tokens_by_key.get(R.content_key(b))
            if ntok is None:
                bad = True
            else:
                nv.append(ntok)
        rec_fail += bad
    out["decode"] = {"unique_images": len(images), "failed_images": sum(fail_types.values()),
                     "fail_types": dict(fail_types), "fail_examples": fail_ex,
                     "records_with_failed_image": rec_fail,
                     "records_with_failed_image_frac": round(rec_fail / len(valid), 6) if valid else None,
                     "query_vis_p50_p99": _pct(qv), "target_vis_p50_p99": _pct(tv), "neg_vis_p50_p99": _pct(nv),
                     "seconds": round(t_decode, 2)}

    # ---- (f) token lengths
    inst = instructions.get(spec.instruction_key, "")
    qt, tt, nt, qtot, ttot = [], [], [], [], []
    enc_err: Counter = Counter()
    enc_ex: list = []
    chars, ctoks = 0, 0

    def enc_text_len(item: str, n_img: int) -> int | None:
        try:
            return len(pf.encode(tokenizer, item, [1] * n_img)) - n_img
        except (ValueError, AssertionError) as e:
            enc_err[type(e).__name__] += 1
            if len(enc_ex) < 3:
                enc_ex.append(f"{type(e).__name__}: {str(e)[:120]} | {item[:80]!r}")
            return None

    for rec in valid:
        q_item = " ".join(x for x in (inst, rec.query_text) if x).strip()
        n_q = 1 if rec.query_image else 0
        lq = enc_text_len(q_item, n_q)
        if lq is not None:
            qt.append(lq)
            vis = tokens_by_key.get(R.content_key(rec.query_image)) if n_q else 0
            if vis is not None:
                qtot.append(lq + vis)
        n_t = 1 if rec.target_image else 0
        lt = enc_text_len(rec.target_text.strip(), n_t)
        if lt is not None:
            tt.append(lt)
            vis = tokens_by_key.get(R.content_key(rec.target_image)) if n_t else 0
            if vis is not None:
                ttot.append(lt + vis)
        if rec.neg_texts:
            lens = [enc_text_len(t, 0) for t in rec.neg_texts]
            lens = [x for x in lens if x is not None]
            if lens:
                nt.append(max(lens))
        if spec.adapter == "caption_pool":
            cap = rec.query_text or rec.target_text
            chars += len(cap)
            ctoks += len(tokenizer.encode(cap, add_special_tokens=False).ids)
    out["tokens"] = {
        "query_text_p50_p99": _pct(qt), "query_text_max": max(qt) if qt else None,
        "target_text_p50_p99": _pct(tt), "target_text_max": max(tt) if tt else None,
        "neg_text_max_p50_p99": _pct(nt),
        "query_total_p50_p99": _pct(qtot), "target_total_p50_p99": _pct(ttot),
        "query_text_over_cap_frac": round(sum(1 for x in qt if x > TEXT_BIN_CAP) / len(qt), 6) if qt else None,
        "target_text_over_cap_frac": round(sum(1 for x in tt if x > TEXT_BIN_CAP) / len(tt), 6) if tt else None,
        "encode_errors": dict(enc_err), "encode_error_examples": enc_ex,
        "caption_chars_per_token": round(chars / ctoks, 3) if ctoks else None,
    }

    # ---- (g) expansion, duplicates, adapter counters
    rk = Counter(r.record_key for r in valid)
    out["expansion"] = round(len(valid) / raw_n, 4) if raw_n else None
    out["dup_record_keys"] = sum(c - 1 for c in rk.values() if c > 1)
    out["adapter_stats"] = dict(ctx.stats)
    out["adapter_examples"] = {k: v for k, v in ctx.examples.items()
                               if not k.startswith(("fix:prefix", "fix:suffix", "emit"))}
    out["stripped_top"] = ctx.stripped.most_common(12)
    groups = Counter(r.group_key for r in valid)
    out["group_keys"] = {"distinct": len(groups), "max_records_per_group": max(groups.values()) if groups else 0}
    out["sample_record"] = _record_preview(valid[0]) if valid else None
    return out


def _record_preview(rec: R.RecordV2) -> dict:
    return {"query_text": rec.query_text[:200], "target_text": rec.target_text[:160],
            "query_image_bytes": len(rec.query_image), "target_image_bytes": len(rec.target_image),
            "neg_texts": [t[:60] for t in rec.neg_texts[:4]], "neg_images": len(rec.neg_images),
            "neg_scores": [round(x, 4) for x in rec.neg_scores[:4]], "pos_score": round(rec.pos_score, 4),
            "pos_rank": rec.pos_rank, "license": rec.license[:40], "provenance": rec.provenance[-140:]}


# =========================================================================== verdict
def judge(spec: DatasetSpec, res: dict) -> tuple[str, list[str], list[str]]:
    fails: list[str] = []
    warns: list[str] = []
    strict = spec.enabled and not res.get("extra")
    bucket = fails if strict else warns
    st = res.get("status")
    if st == "error":
        return "FAIL" if strict else "WARN", [f"error: {res.get('error', '')[:200]}"], []
    if st == "source_missing":
        (fails if strict else warns).append("source not on GCS (planned build)")
        return ("FAIL" if strict else "SKIP"), fails, warns
    need = MIN_RAW_CAPTION_POOL if spec.adapter == "caption_pool" else MIN_RAW
    if res["raw_sampled"] < need:
        bucket.append(f"sampled {res['raw_sampled']} raw records < {need}")
    shards_ok = min(MIN_SHARDS, res.get("available_shards", 0))
    if len(res.get("shards", [])) < shards_ok:
        bucket.append(f"read {len(res.get('shards', []))} shards < {shards_ok}")
    if not res.get("valid"):
        bucket.append("no valid records emitted")
    stats = res.get("adapter_stats", {})
    invalid = stats.get("emit_invalid", 0)
    if invalid:
        frac = invalid / max(res["raw_sampled"], 1)
        tags = ", ".join(f"{k[8:]}={v}" for k, v in stats.items() if k.startswith("invalid:"))
        (bucket if frac > INVALID_WARN_MAX else warns).append(
            f"adapter rejected {invalid} rows ({frac:.2%}): {tags}")
    if res.get("leaked"):
        bucket.append(f"records accepted by the adapter but failing verify: {res['leaked']} "
                      f"(tags {res.get('problem_tags')})")
    resid = res.get("residue", {})
    if any(k.startswith("media_placeholder") for k in resid):
        warns.append(f"media placeholders in content: { {k: v for k, v in resid.items() if k.startswith('media')} }")
    if any(k.startswith("special_token_literal") for k in resid):
        warns.append(f"literal special tokens in content: { {k: v for k, v in resid.items() if k.startswith('special')} }")
    ent = {k: v for k, v in resid.items() if k.startswith("html_entity")}
    if ent:
        (bucket if spec.enrich_family == "cap_web" else warns).append(f"HTML entities: {ent}")
    neg = res.get("negatives", {})
    for key in ("text_equals_positive", "image_equals_positive"):
        if neg.get(key):
            bucket.append(f"negatives {key}: {neg[key]}")
    if neg.get("dup_query_positive"):
        bucket.append(f"negatives that are positives of a duplicate query (same group_key): {neg['dup_query_positive']}")
    lab = res.get("labels")
    if lab and not lab["informational"]:
        if lab["targets_in_vocab_frac"] is not None and lab["targets_in_vocab_frac"] < 1.0:
            bucket.append(f"targets outside the {lab['vocab']} eval vocabulary: "
                          f"{lab['targets'] - lab['targets_in_vocab']} of {lab['targets']} (e.g. {lab['missing_top'][:3]})")
        if lab["negatives_in_vocab_frac"] is not None and lab["negatives_in_vocab_frac"] < 1.0:
            warns.append(f"negatives outside the {lab['vocab']} vocabulary: "
                         f"{lab['negatives'] - lab['negatives_in_vocab']} of {lab['negatives']}")
    dec = res.get("decode", {})
    frac = dec.get("records_with_failed_image_frac") or 0.0
    if frac > DECODE_FAIL_MAX:
        bucket.append(f"image decode failures in {frac:.2%} of records: {dec.get('fail_types')}")
    elif frac > 0:
        warns.append(f"image decode failures in {dec['records_with_failed_image']} records: {dec.get('fail_types')}")
    tok = res.get("tokens", {})
    for side in ("query", "target"):
        p = tok.get(f"{side}_text_p50_p99") or [None, None]
        if p[1] is not None and p[1] > TEXT_BIN_CAP:
            warns.append(f"{side} text p99 {int(p[1])} tokens > {TEXT_BIN_CAP} (truncated by the processor)")
    if tok.get("encode_errors"):
        bucket.append(f"prompt_format.encode errors: {tok['encode_errors']}")
    raw_kept = res.get("valid", 0)
    drops = {k: v for k, v in stats.items() if k.startswith("drop:")}
    if drops and res["raw_sampled"]:
        dfrac = sum(drops.values()) / res["raw_sampled"]
        if dfrac > 0.2:
            warns.append(f"adapter gates drop {dfrac:.1%} of raw records: {drops}")
    if res.get("dup_record_keys") and raw_kept and res["dup_record_keys"] / raw_kept > 0.01:
        warns.append(f"duplicate record_keys in sample: {res['dup_record_keys']} of {raw_kept}")
    if stats.get("warn:prefix_missing"):
        warns.append(f"stored prefix missing in {stats['warn:prefix_missing']} rows")
    verdict = "FAIL" if fails else ("WARN" if warns else "PASS")
    if not spec.enabled and not fails:
        verdict = "WARN" if warns else "PASS"
    return verdict, fails, warns


# =========================================================================== extras
def extra_specs(module) -> list[DatasetSpec]:
    """Not in the registry: family H distill dirs, to exercise the distill adapter on real rows."""
    def mk(name, category, wtype, sub, sig, src, inst, prefix):
        return DatasetSpec(name=name, category=category, wemm_type=wtype, task_subtype=sub, modality_sig=sig,
                           adapter="distill", layout=None, sources=(src,), enrich_family=None,
                           instruction_key=inst, legacy_prefix=prefix, rows=1, target_share=0.0,
                           enabled=False, notes="extra (not in registry): distill adapter check")
    return [
        mk("distill/A-OKVQA", "qa", "qa", "knowledge_vqa", "it>t",
           f"{S}/mmeb_distill_tfrecords/A-OKVQA/*.tfrecord", "I-VQA", module.P_VQA),
        mk("distill/ImageNet_1K", "classification", "classification", "object_label", "i>t",
           f"{S}/mmeb_distill_tfrecords/ImageNet_1K/*.tfrecord", "I-CLS", module.P_CLS),
        mk("distill/VisualNews_i2t", "t2i_i2t", "retrieval", "news_i2t", "i>t",
           f"{S}/mmeb_distill_tfrecords/VisualNews_i2t/*.tfrecord", "I-VNi2t", module.P_VN_I2T),
        mk("distill_extra/GQA", "qa", "qa", "general_vqa", "it>t",
           f"{S}/mmeb_distill_extra/GQA/*.tfrecord", "I-VQA", module.P_VQA),
    ]


# =========================================================================== throughput
def measure_throughput(spec: DatasetSpec, instructions, samples: list[ShardSample], tokenizer,
                       n_max: int = 200) -> dict:
    from openembed.image_processing import TRAIN_MAX_PIXELS, preprocess_image
    items: list = []
    pos = [0] * len(samples)
    while len(items) < n_max:
        progressed = False
        for j, smp in enumerate(samples):
            if pos[j] < len(smp.items) and len(items) < n_max:
                items.append((smp, smp.items[pos[j]]))
                pos[j] += 1
                progressed = True
        if not progressed:
            break
    ctx = A.AdapterContext(tokenizer=tokenizer)
    t_parse = t_adapt = t_dec = 0.0
    n_rec = n_img = nbytes = 0
    for smp, (ordinal, payload) in items:
        nbytes += len(payload)
        a = time.perf_counter()
        ex = tp.parse_example(payload)
        b = time.perf_counter()
        ctx.at(smp.uri, ordinal, smp.filters)
        recs = list(A.adapt(spec, ex, instructions=instructions, ctx=ctx))
        c = time.perf_counter()
        seen = set()
        for rec in recs:
            for img in [rec.query_image, rec.target_image, *rec.neg_images]:
                if img and id(img) not in seen:
                    seen.add(id(img))
                    try:
                        preprocess_image(img, max_pixels=TRAIN_MAX_PIXELS)
                    except Exception:  # noqa: BLE001
                        pass
                    n_img += 1
        d = time.perf_counter()
        t_parse += b - a
        t_adapt += c - b
        t_dec += d - c
        n_rec += len(recs)
    total = t_parse + t_adapt + t_dec
    return {"name": spec.name, "raw_records": len(items), "records": n_rec, "images_decoded": n_img,
            "raw_mb": round(nbytes / 1e6, 2),
            "parse_ms_per_raw": round(1e3 * t_parse / max(len(items), 1), 3),
            "adapt_ms_per_raw": round(1e3 * t_adapt / max(len(items), 1), 3),
            "decode_ms_per_image": round(1e3 * t_dec / max(n_img, 1), 2),
            "records_per_s_per_core": round(n_rec / total, 1) if total else None,
            "raw_per_s_per_core": round(len(items) / total, 1) if total else None,
            "decode_share": round(t_dec / total, 3) if total else None}


# =========================================================================== report
def _fmt_p(p) -> str:
    if not p or p[0] is None:
        return "-"
    return f"{int(p[0])}/{int(p[1])}"


def _fmt_frac(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}"


def _issues_cell(res: dict) -> str:
    bits = []
    for f in res.get("failures", []):
        bits.append("FAIL " + f.split(":")[0][:48])
    for w in res.get("warnings", []):
        bits.append(w.split(":")[0][:48])
    return "; ".join(bits)[:220].replace("|", "/") or "-"


def render_report(results: list[dict], meta: dict, path: str, throughput: list[dict]) -> None:
    manual = ""
    if os.path.exists(path):
        old = open(path).read()
        m = re.search(r"<!-- MANUAL-BEGIN -->.*?<!-- MANUAL-END -->", old, re.S)
        if m:
            manual = m.group(0)
    if not manual:
        manual = "<!-- MANUAL-BEGIN -->\n## Analysis\n\n(pending)\n<!-- MANUAL-END -->"
    reg = [r for r in results if not r.get("extra")]
    ext = [r for r in results if r.get("extra")]
    en = [r for r in reg if r["enabled"]]
    dis = [r for r in reg if not r["enabled"]]
    cnt = lambda rs, v: sum(1 for r in rs if r.get("verdict") == v)  # noqa: E731
    lines = [
        "# C'2 v2_verify report: read-time adapters over every registry dataset",
        "",
        f"Generated {meta.get('generated')} by `src/openembed/tools/v2_verify.py` "
        f"(adapters `{A.ADAPTER_VERSION}`). Registry `{meta.get('registry_path')}` hash "
        f"`{meta.get('registry_hash', '')[:16]}`: {meta.get('n_specs')} specs, {meta.get('n_enabled')} enabled. "
        f"Raw bytes streamed from GCS for these results (first read of each shard prefix, summed over "
        f"datasets): {sum(r.get('downloaded_mb') or 0 for r in results) / 1e3:.2f} GB; no GCS writes.",
        "",
        "## Summary",
        "",
        f"- **Enabled ({len(en)}):** {cnt(en, 'PASS')} PASS, {cnt(en, 'WARN')} WARN (pass with warnings), "
        f"{cnt(en, 'FAIL')} FAIL.",
        f"- **Disabled ({len(dis)}, report only):** {cnt(dis, 'PASS')} PASS, {cnt(dis, 'WARN')} WARN, "
        f"{cnt(dis, 'SKIP')} SKIP (source not built), {cnt(dis, 'FAIL')} FAIL.",
        f"- **Extras (not in the registry):** {len(ext)} ({', '.join(r['name'] for r in ext) or 'none'}).",
        f"- Raw records sampled: {sum(r.get('raw_sampled', 0) for r in results):,}; records checked: "
        f"{sum(r.get('records', 0) for r in results):,}; unique images decoded: "
        f"{sum((r.get('decode') or {}).get('unique_images', 0) for r in results):,}.",
        "",
        manual,
        "",
        "## Per-dataset results",
        "",
        "Columns: **sampled** = raw records after the `#src=` filter (shards read); **rec/raw** = records "
        "per raw record; **pass%** = records passing (a)+(b) over all adapter outputs (rejected rows "
        "included); **dec fail%** = records with an image failing `preprocess_image`; **text tok** = "
        "p50/p99 of the text part of the query / target sequence (template tokens included, image pads "
        "excluded); **vis tok** = p50/p99 visual tokens of query / target images at 1280x32x32.",
        "",
        "| dataset | on | adapter/layout | sig | sampled (shards) | rec/raw | pass% | dec fail% | text tok q | text tok t | vis tok q | vis tok t | verdict | issues |",
        "|---|:-:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:-:|---|",
    ]
    for r in reg + ext:
        if r.get("status") != "ok":
            lines.append(f"| `{r['name']}` | {'Y' if r['enabled'] else 'N'} | {r['adapter']}"
                         f"{('/' + r['layout']) if r.get('layout') else ''} | {r['sig']} | - | - | - | - | - | - | - | - | "
                         f"{r.get('verdict')} | {'source not built' if r.get('status') == 'source_missing' else r.get('status')}"
                         f"{(': ' + str(r['error'])[:80]) if r.get('error') else ''} |")
            continue
        tok, dec = r.get("tokens", {}), r.get("decode", {})
        lines.append(
            f"| `{r['name']}` | {'Y' if r['enabled'] else 'N'} | {r['adapter']}{('/' + r['layout']) if r.get('layout') else ''} "
            f"| {r['sig']} | {r['raw_sampled']:,} ({len(r.get('shards', []))}) | {r.get('expansion')} "
            f"| {_fmt_frac(r.get('pass_rate'))} | {_fmt_frac(dec.get('records_with_failed_image_frac'))} "
            f"| {_fmt_p(tok.get('query_text_p50_p99'))} | {_fmt_p(tok.get('target_text_p50_p99'))} "
            f"| {_fmt_p(dec.get('query_vis_p50_p99'))} | {_fmt_p(dec.get('target_vis_p50_p99'))} "
            f"| {r.get('verdict')} | {_issues_cell(r)} |")
    lines += ["", "## FAILURES", ""]
    failing = [r for r in reg + ext if r.get("failures")]
    if not failing:
        lines += ["None.", ""]
    for r in failing:
        lines.append(f"### `{r['name']}` ({'enabled' if r['enabled'] else 'disabled'}{', extra' if r.get('extra') else ''})")
        for f in r["failures"]:
            lines.append(f"- {f}")
        for tag, exs in list(r.get("problem_examples", {}).items())[:4]:
            for e in exs[:2]:
                lines.append(f"  - example `{tag}`: {json.dumps(e, ensure_ascii=False)[:300]}")
        for key, exs in list(r.get("adapter_examples", {}).items()):
            if key.startswith("invalid:") or key.startswith("drop:"):
                lines.append(f"  - adapter `{key}` e.g. {json.dumps(exs[:2], ensure_ascii=False)[:300]}")
        lines.append("")
    lines += ["## Warnings", ""]
    for r in reg + ext:
        if r.get("warnings"):
            lines.append(f"- `{r['name']}`: " + " | ".join(w[:260] for w in r["warnings"]))
    lines += ["", "## Adapter counters, negatives and labels (per dataset)", ""]
    lines.append("| dataset | drops | fixes | text negs mean | >= k_text | img negs mean | neg==pos | dup-query negs | "
                 "img neg == group src | eval vocab (targets / negs in vocab) | dup keys | groups |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|")
    for r in reg + ext:
        if r.get("status") != "ok":
            continue
        st = r.get("adapter_stats", {})
        drops = ", ".join(f"{k[5:]}={v}" for k, v in sorted(st.items()) if k.startswith("drop:")) or "-"
        fixes = ", ".join(f"{k[4:]}={v}" for k, v in sorted(st.items()) if k.startswith("fix:")) or "-"
        ng = r.get("negatives", {})
        lab = r.get("labels")
        labs = (f"{lab['vocab']}{' (info)' if lab['informational'] else ''}: {_fmt_frac(lab['targets_in_vocab_frac'])}% / "
                f"{_fmt_frac(lab['negatives_in_vocab_frac'])}%") if lab else "-"
        eqp = ng.get("text_equals_positive", 0) + ng.get("image_equals_positive", 0)
        lines.append(f"| `{r['name']}` | {drops[:120]} | {fixes[:120]} | {ng.get('text_negs_mean')} | "
                     f"{_fmt_frac(ng.get('frac_ge_k_text'))} | {ng.get('image_negs_mean')} | {eqp} | "
                     f"{ng.get('dup_query_positive', 0)} | {ng.get('image_is_group_source', 0)} | {labs} | "
                     f"{r.get('dup_record_keys')} | {r.get('group_keys', {}).get('distinct')} |")
    if throughput:
        lines += ["", "## Throughput (C'3 input)", "",
                  "One core, laptop (Apple silicon), cached raw records: parse (`tfrecord_peek.parse_example`) + adapt + "
                  "`preprocess_image(max_pixels=1280*32*32)` of every distinct image object of the emitted rows "
                  "(query, target, image negatives; the source-image negative shares the query bytes).",
                  "",
                  "| dataset | raw | records | images | raw MB | parse ms/raw | adapt ms/raw | decode ms/img | decode share | records/s/core | raw/s/core |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for t in throughput:
            lines.append(f"| `{t['name']}` | {t['raw_records']} | {t['records']} | {t['images_decoded']} | {t['raw_mb']} | "
                         f"{t['parse_ms_per_raw']} | {t['adapt_ms_per_raw']} | {t['decode_ms_per_image']} | "
                         f"{t['decode_share']} | {t['records_per_s_per_core']} | {t['raw_per_s_per_core']} |")
    if meta.get("manifests"):
        lines += ["", "## Generated partition manifests (local, not uploaded)", "",
                  "```json", json.dumps(meta["manifests"], indent=1), "```"]
    lines += ["", "## Sources and shards read", ""]
    for r in reg + ext:
        if r.get("status") == "ok":
            shards = ", ".join(f"{os.path.basename(s['uri'])}[{s['n_used']}/{s['n_read']}{' eof' if s['eof'] else ''}]"
                               for s in r.get("shards", []))
            lines.append(f"- `{r['name']}` ({r.get('available_shards')} shards available): {shards[:400]}")
        else:
            lines.append(f"- `{r['name']}`: {r.get('status')} {json.dumps(r.get('sources', []))[:300]}")
    lines += ["", "## Method and definitions", "",
              "- **Sampling:** first N records of >= 3 shards at evenly spaced positions of the sorted source "
              f"list (all shards when fewer exist). N = ceil(target / shards), target = {MIN_RAW} raw records "
              f"({ENRICH_RAW} images for enrich, whose one sample feeds all 10 enrich datasets). `#src=` sources: "
              f"{PROBE_RECORDS}-record probes of up to {PROBE_SHARDS} spread shards pick shards containing the value.",
              "- **(a)** `record_problems(check_keys=True)` + spec identity (`dataset_id`, `wemm_type`, "
              "`task_subtype`, `modality_sig`) + `group_key != 0` + provenance present.",
              "- **(b)** residue = any registry `INSTRUCTIONS` value, eval `tgt_inst`, `P_*` stored prefix, v3 "
              "classification template or LLaVA answer-format line (also without the final `.`/`:`/`?`, >= 16 "
              "chars) inside query/target/negative text; `instruction` must be empty.",
              "- **(c)** `text_equals_positive` / `image_equals_positive` must be 0. `dup_query_positive`: a "
              "negative equal to the positive of another sampled record with the same `group_key` and the same "
              "query (image bytes + normalized text), i.e. a false negative the in-batch source mask would not "
              "catch. `image_is_group_source` (content key of an image negative == `group_key`) is informational: "
              "it is the designed source-image negative of composed/edit rows.",
              "- **(d)** exact string membership of targets and text negatives in the MMEB-v2 test `tgt_text` "
              "vocabulary of the eval twin (Place365, SUN397, ImageNet-1K, VOC2007, N24News, HatefulMemes); "
              "IN-21K is compared with ObjectNet for information only.",
              "- **(e)** every distinct image of the valid records through `preprocess_image(max_pixels=1280*32*32)`.",
              "- **(f)** `prompt_format.encode` on the WeMM user message: query item `\"{instruction} {query_text}\"` "
              "(images first), target item = target text (no instruction), each text negative. Text part = ids "
              f"minus image pads; cap = {TEXT_BIN_CAP}.",
              "- **Verdicts (enabled datasets):** FAIL on missing source, < target sampled records, < 3 shards "
              f"(when available), adapter-rejected rows > {INVALID_WARN_MAX:.0%}, a record passing the adapter but "
              "failing verify, residue, neg==pos, duplicate-query negatives, twin targets outside the eval vocabulary, "
              f"decode failures > {DECODE_FAIL_MAX:.1%}, encode errors, HTML entities in enrich web captions. Everything "
              "else is a warning.",
              ""]
    with open(path + ".tmp", "w") as fh:
        fh.write("\n".join(lines))
    os.replace(path + ".tmp", path)


# =========================================================================== main
def _load_partial(path: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if os.path.exists(path):
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    out[r["name"]] = r
    return out


def _append_partial(path: str, rec: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")


def _target_raw(spec: DatasetSpec, override: int | None) -> int:
    if override:
        return override
    if spec.adapter == "enrich":
        return ENRICH_RAW
    return MIN_RAW


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--datasets", default="", help="comma-separated names or fnmatch patterns")
    ap.add_argument("--all", action="store_true", help="every registry dataset")
    ap.add_argument("--extras", action="store_true", help="also verify the extra (non-registry) distill specs")
    ap.add_argument("--n-raw", type=int, default=0, help="override raw records per dataset")
    ap.add_argument("--shards", type=int, default=MIN_SHARDS)
    ap.add_argument("--cache-dir", default=os.environ.get("V2_VERIFY_CACHE", "/tmp/v2_verify_cache"))
    ap.add_argument("--partial", default=DEFAULT_PARTIAL)
    ap.add_argument("--report", default=DEFAULT_REPORT)
    ap.add_argument("--labels", default=DEFAULT_LABELS)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--threads", type=int, default=8, help="parallel GCS streams")
    ap.add_argument("--resume", action="store_true", help="skip datasets already in --partial (same registry hash)")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--no-report", action="store_true")
    ap.add_argument("--throughput", default="", help="comma list, or 'default'")
    ap.add_argument("--throughput-json", default="", help="where throughput results are stored/read")
    ap.add_argument("--source-override", action="append", default=[], metavar="NAME=GLOB")
    args = ap.parse_args(argv)

    module = load_registry_module(args.registry)
    registry, instructions = tuple(module.REGISTRY), dict(module.INSTRUCTIONS)
    rhash = registry_hash(registry, instructions)
    tp_json = args.throughput_json or os.path.join(os.path.abspath(args.cache_dir), "throughput.json")
    meta = {"generated": _dt.datetime.now().strftime("%Y-%m-%d %H:%M"), "registry_path": args.registry,
            "registry_hash": rhash, "n_specs": len(registry), "n_enabled": sum(s.enabled for s in registry)}

    specs_all = list(registry) + (extra_specs(module) if args.extras else [])
    extra_names = {s.name for s in extra_specs(module)}
    if args.all:
        selected = list(specs_all)
    else:
        pats = [p.strip() for p in args.datasets.split(",") if p.strip()]
        selected = [s for s in specs_all if any(fnmatch.fnmatch(s.name, p) for p in pats)]
    overrides = dict(x.split("=", 1) for x in args.source_override)

    partial = _load_partial(args.partial)
    manifests_meta_path = os.path.join(os.path.abspath(args.cache_dir), "manifests", "info.json")
    if args.report_only:
        results = [partial[s.name] for s in list(registry) + extra_specs(module) if s.name in partial]
        tput = json.load(open(tp_json)) if os.path.exists(tp_json) else []
        if os.path.exists(manifests_meta_path):
            meta["manifests"] = json.load(open(manifests_meta_path))
        meta["downloaded_gb"] = 0.0
        render_report(results, meta, args.report, tput)
        _log(f"report written: {args.report} ({len(results)} datasets)")
        return 0

    store = Store(args.cache_dir)
    tokenizer = pf.load_tokenizer()
    labels = json.load(open(args.labels))["tasks"]
    needles = global_needles(module)
    generated: dict[str, list[str]] = {}
    tput_names = (THROUGHPUT_DEFAULT if args.throughput == "default" else
                  tuple(x.strip() for x in args.throughput.split(",") if x.strip()))
    by_name = {s.name: s for s in specs_all}
    if any(s.adapter == "caption_pool" for s in selected) or \
            any(by_name[n].adapter == "caption_pool" for n in tput_names if n in by_name):
        generated, minfo = generated_manifests(store)
        meta["manifests"] = minfo
        _write_json(manifests_meta_path, minfo)
        _log(f"generated manifests: {minfo}")

    thread_pool = cf.ThreadPoolExecutor(args.threads)
    decode_pool = cf.ProcessPoolExecutor(args.workers, initializer=_pool_init, initargs=(_SRC,))
    t_start = time.time()
    try:
        for i, spec in enumerate(selected):
            if args.resume and spec.name in partial and partial[spec.name].get("registry_hash") == rhash:
                continue
            base = {"name": spec.name, "adapter": spec.adapter, "layout": spec.layout, "sig": spec.modality_sig,
                    "enabled": spec.enabled, "category": spec.category, "extra": spec.name in extra_names,
                    "registry_hash": rhash, "verified_at": _dt.datetime.now().isoformat(timespec="seconds")}
            t0 = time.time()
            dl0 = store.downloaded_bytes
            try:
                plans = resolve_sources(spec, store, overrides, generated)
                base["sources"] = [{"source": p.source, "kind": p.kind, "shards": len(p.shards),
                                    "bytes": p.bytes_total, "filters": p.filters} for p in plans]
                if not any(p.shards for p in plans):
                    base["status"] = "source_missing"
                else:
                    n_raw = _target_raw(spec, args.n_raw)
                    samples, sinfo = sample_dataset(spec, plans, store, n_raw, args.shards, thread_pool)
                    base.update(available_shards=sinfo.get("available_shards"), probes=sinfo.get("probes"))
                    base["shards"] = [{"uri": s.uri, "n_read": s.n_read, "n_used": len(s.items), "eof": s.eof,
                                       "probe_frac": s.probe_frac} for s in samples]
                    base["status"] = "ok"
                    base.update(verify_dataset(spec, instructions, samples, tokenizer=tokenizer,
                                               decode_pool=decode_pool, labels=labels, needles=needles))
                    del samples
            except Exception as e:  # noqa: BLE001
                base["status"] = "error"
                base["error"] = f"{type(e).__name__}: {e}"
                base["traceback"] = traceback.format_exc()[-3000:]
            base["seconds"] = round(time.time() - t0, 1)
            base["downloaded_mb"] = round((store.downloaded_bytes - dl0) / 1e6, 1)
            verdict, fails, warns = judge(spec, base)
            base.update(verdict=verdict, failures=fails, warnings=warns)
            _append_partial(args.partial, base)
            partial[spec.name] = base
            _log(f"[{i + 1}/{len(selected)}] {spec.name}: {verdict} status={base['status']} "
                 f"raw={base.get('raw_sampled')} valid={base.get('valid')} {base['seconds']}s "
                 f"dl={base['downloaded_mb']}MB" + (f" FAIL={fails[:2]}" if fails else ""))
        tput: list[dict] = json.load(open(tp_json)) if os.path.exists(tp_json) else []
        if tput_names:
            done = {t["name"]: t for t in tput}
            for name in tput_names:
                spec = by_name.get(name)
                if spec is None:
                    _log(f"throughput: unknown dataset {name}")
                    continue
                plans = resolve_sources(spec, store, overrides, generated)
                samples, _ = sample_dataset(spec, plans, store, 200, 1, thread_pool)
                done[name] = measure_throughput(spec, instructions, samples, tokenizer)
                _log(f"throughput {name}: {done[name]}")
            tput = [done[n] for n in done]
            _write_json(tp_json, tput)
    finally:
        thread_pool.shutdown(wait=False, cancel_futures=True)
        decode_pool.shutdown(wait=True, cancel_futures=True)
    meta["downloaded_gb"] = store.downloaded_bytes / 1e9
    if os.path.exists(manifests_meta_path) and "manifests" not in meta:
        meta["manifests"] = json.load(open(manifests_meta_path))
    if not args.no_report:
        results = [partial[s.name] for s in list(registry) + extra_specs(module) if s.name in partial]
        render_report(results, meta, args.report, tput)
        _log(f"report written: {args.report}; total {time.time() - t_start:.0f}s, "
             f"downloaded {store.downloaded_bytes / 1e9:.2f} GB, gcloud calls {store.gcloud_calls}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
