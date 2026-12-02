"""Contamination scan of the WeMM registry datasets against the MMEB-v2 image-task eval index.

Commands (``python3 -m openembed.contamination.scan <cmd>``)
------------------------------------------------------
* ``plan``       registry (+ extra sources) -> every physical shard with its consumers (dataset,
                 ``#src=`` filter), scan mode (full / 1% head sample) and a slot. ``--shared-layout``
                 gives datasets that read the same physical sources (enrich/*, recap/*, dfn/*, gen/*)
                 ONE physical blocklist per shard with per-dataset flags (see blocklist.py).
* ``run``        one process runs one or more slots (``--slots``): streams its shards, writes
                 blocklists + done markers. Resumable: shards whose done marker exists are skipped.
* ``summarize``  done markers of a base scan plus follow-up scans (dataset-level overrides replace a
                 dataset's scan, shard-level overrides re-scan single shards) -> ``_summary.json``
                 per dataset, ``report_only/<ds>/_cross_type_image.jsonl`` (complete strict-policy
                 lists), ``summaries/<id>.json`` and ``blocklists/_index.json``.
* ``calibrate``  synthetic transforms of eval images (recall) and unrelated training images
                 (false positives) -> threshold curves (JSON).
* ``audit``      sampled blocked records -> contact sheets; ``report`` -> markdown tables.

Matching and drop rules (per record, per consumer dataset)
----------------------------------------------------------
Every image anywhere in the raw record (any bytes feature with an image signature: ``jpg``,
``cand_jpg``, ``cand_neg_jpg[i]``, RecordV2 ``query_image``/``target_image``/``neg_images``, ...)
and every text (all other utf-8 bytes features, ``\\x1f`` lists split; ids/sources skipped) is
looked up:

* image match = sha256 equal | same-size thumb key equal | dHash16 <= T | pHash <= P
  (``index.MatchParams``; flat images match by sha256 only);
* text match  = normalized exact | 13-gram Jaccard >= 0.8, both at least 30 normalized chars.

Rules:
1. image match + a record text equivalent to a text paired with that eval image  -> DROP
   (``image_text``; text equivalence here has no length floor)
2. image match with an eval task of the dataset's task type                     -> DROP
   (``same_type_image``; types: cls / vqa / retrieval / composed / grounding)
3. text-only match of an eval text in a risky family (caption, news, dialog, wiki,
   nq) inside a risky training dataset (weak_caption, t2i_i2t, t2t, knowledge_doc
   categories, and mmeb/N24News)                                                -> DROP (``text``)
4. any other image match (cross-task image reuse)                               -> report only
5. any other text match                                                         -> report only

Shared candidate pools (``pool_policy``, per dataset, default ``strict`` = the rules above)
--------------------------------------------------------------------------------------------
Some eval tasks rank a query against a candidate pool that the task's OFFICIAL TRAINING SPLIT also uses (OVEN and
InfoSeek: Wikipedia entities; EDIS: news images with headlines; FashionIQ: product images; Wiki-SS-NQ: page
screenshots). Under the strict rules every training row whose target is such a candidate is dropped, which leaves
nothing of those splits (OVEN train: 100% of the rows). For a dataset that IS such a training split the plan may name a
policy and the eval tasks it applies to (``pool_tasks``); matches with any other eval task keep the strict rules.

* ``eval_answers``: a match with an eval item that is ONLY a distractor candidate (never a query, never a row's
  positive) does not drop the record; it is reported as ``pool_candidate`` / ``pool_candidate_text``. A match with an
  eval query or with an eval row's positive still drops it. After this policy no eval answer has ever been a
  training target and no eval query has been seen.
* ``eval_queries``: only a match with an eval QUERY drops the record; every candidate match is reported.

An eval image counts as a positive when it carries a ``query_text`` / ``pos_text`` pair in the index, which needs a
non-empty eval query text: the policy is accepted for ``POOL_TASKS`` only. The plan and every summary record the
policy, so a blocklist always says under which rule it was made.

One blocklist line per dropped record carries its strongest match (rule, then match kind
sha256 < thumb < dhash < phash < text_exact < text_minhash, then distance). Records that are not
dropped but reuse an eval image of another task type are kept in a complete (uncapped) per-dataset
list with every eval task they touch (strict-policy option); v2 done markers carry these lists.
Enrich QA families only see the QA pairs of their own ``qa_subtype`` ids.
"""
from __future__ import annotations

import argparse
import glob as _glob
import gzip
import hashlib
import heapq
import http.client
import io
import json
import math
import os
import random
import re
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from openembed.contamination import blocklist as BL
from openembed.contamination import hashing as H
from openembed.contamination import index as IX
from openembed.tools import tfrecord_peek as tp

SCAN_VERSION = "contam_scan_v1"
MARKER_VERSION = "contam_marker_v2"  # v2 markers carry complete cross-type image lists
B = BL.B
ROOT = BL.ROOT
V3 = f"{B}/stage0/v3"
SAMPLE_FRACTION = 0.01
MAX_REPORT_LINES = 2000              # per consumer per shard (full counts stay in the marker)
MAX_EXAMPLES = 5                     # per consumer per shard
MAX_EVAL_ITEMS = 5000                # matched eval item ids kept per consumer per shard

# ----------------------------------------------------------------------------- GCS I/O
_METADATA_TOKEN_URL = ("http://metadata.google.internal/computeMetadata/v1/instance/"
                       "service-accounts/default/token")
_TOKEN: dict = {"value": None, "expires": 0.0, "metadata_ok": None}
_TOKEN_LOCK = threading.Lock()


def _access_token(force: bool = False) -> str:
    # A host without GCP credentials (eval-host): the launcher passes a token minted elsewhere
    # (`gcloud auth print-access-token` on the laptop). It lives in this process's environment only, is valid for
    # about one hour and cannot be refreshed here, so such a run must finish within the hour (it is resumable).
    env_token = os.environ.get("OPENEMBED_GCS_ACCESS_TOKEN", "").strip()
    if env_token:
        return env_token
    with _TOKEN_LOCK:
        now = time.time()
        if not force and _TOKEN["value"] and now < _TOKEN["expires"] - 300:
            return _TOKEN["value"]
        if _TOKEN["metadata_ok"] is not False:
            try:
                req = urllib.request.Request(_METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"})
                with urllib.request.urlopen(req, timeout=3) as r:
                    j = json.load(r)
                _TOKEN.update(value=j["access_token"], expires=now + float(j.get("expires_in", 1800)),
                              metadata_ok=True)
                return _TOKEN["value"]
            except Exception:
                if _TOKEN["metadata_ok"] is None:
                    _TOKEN["metadata_ok"] = False
        out = subprocess.run(["gcloud", "auth", "print-access-token"], capture_output=True,
                             text=True, check=True)
        _TOKEN.update(value=out.stdout.strip(), expires=now + 1800)
        return _TOKEN["value"]


def _split(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"not a gs:// uri: {uri}")
    bucket, _, obj = uri[5:].partition("/")
    return bucket, obj


_RETRY_CODES = (408, 429, 500, 502, 503, 504)


def _request(method: str, url: str, *, data: bytes | None = None, headers: dict | None = None,
             timeout: float = 120, retries: int = 7, ok404: bool = False):
    for attempt in range(retries):
        h = {"Authorization": "Bearer " + _access_token(force=attempt > 0 and attempt % 3 == 0)}
        h.update(headers or {})
        req = urllib.request.Request(url, data=data, method=method, headers=h)
        try:
            return urllib.request.urlopen(req, timeout=timeout)
        except urllib.error.HTTPError as e:
            if e.code == 404 and ok404:
                return None
            if e.code == 401:
                _TOKEN["value"] = None
            if (e.code in _RETRY_CODES or e.code == 401) and attempt < retries - 1:
                time.sleep(min(60, 1.5 * 2 ** attempt) * (0.5 + random.random()))
                continue
            raise
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            if attempt < retries - 1:
                time.sleep(min(60, 1.5 * 2 ** attempt) * (0.5 + random.random()))
                continue
            raise
    raise RuntimeError("unreachable")


class GCSRawStream(io.RawIOBase):
    """Resilient sequential reader of one GCS object: reconnects with a Range header from the
    current offset after a dropped connection."""

    def __init__(self, uri: str, size: int | None = None):
        self.uri, self.size, self.pos = uri, size, 0
        self._resp = None
        self.reconnects = 0

    def readable(self) -> bool:
        return True

    def _close_resp(self) -> None:
        if self._resp is not None:
            try:
                self._resp.close()
            except Exception:
                pass
            self._resp = None

    def readinto(self, buf) -> int:
        if self.size is not None and self.pos >= self.size:
            return 0
        for attempt in range(10):
            try:
                if self._resp is None:
                    b, o = _split(self.uri)
                    url = (f"https://storage.googleapis.com/download/storage/v1/b/{b}/o/"
                           f"{urllib.parse.quote(o, safe='')}?alt=media")
                    self._resp = _request("GET", url, headers={"Range": f"bytes={self.pos}-"},
                                          timeout=120)
                n = self._resp.readinto(buf)
                if n == 0 and self.size is not None and self.pos < self.size:
                    raise ConnectionError(f"premature EOF at {self.pos}/{self.size}")
                self.pos += n
                return n
            except (OSError, http.client.HTTPException, ConnectionError, ValueError):
                self._close_resp()
                self.reconnects += 1
                if attempt == 9:
                    raise
                time.sleep(min(30, 2 ** attempt))
        return 0

    def close(self) -> None:
        self._close_resp()
        super().close()


def open_stream(uri: str, size: int | None = None):
    if uri.startswith("gs://"):
        return io.BufferedReader(GCSRawStream(uri, size), buffer_size=1 << 20)
    return open(uri, "rb", buffering=1 << 20)


def gcs_list(prefix_uri: str) -> list[dict]:
    """All objects under a gs:// prefix (or files under a local dir) with size/crc32c."""
    if not prefix_uri.startswith("gs://"):
        out = []
        for root, _, files in os.walk(prefix_uri.rstrip("/") if os.path.isdir(prefix_uri)
                                      else os.path.dirname(prefix_uri)):
            for f in files:
                p = os.path.join(root, f)
                if p.startswith(prefix_uri):
                    out.append({"uri": p, "size": os.path.getsize(p), "crc32c": "", "generation": ""})
        return sorted(out, key=lambda d: d["uri"])
    b, p = _split(prefix_uri)
    items, token = [], None
    while True:
        q = {"prefix": p, "maxResults": "1000",
             "fields": "items(name,size,crc32c,generation),nextPageToken"}
        if token:
            q["pageToken"] = token
        url = f"https://storage.googleapis.com/storage/v1/b/{b}/o?" + urllib.parse.urlencode(q)
        with _request("GET", url, timeout=60) as r:
            j = json.load(r)
        for it in j.get("items", []):
            items.append({"uri": f"gs://{b}/{it['name']}", "size": int(it["size"]),
                          "crc32c": it.get("crc32c", ""), "generation": str(it.get("generation", ""))})
        token = j.get("nextPageToken")
        if not token:
            return items


def _glob_regex(pattern: str) -> re.Pattern:
    out = []
    for ch in pattern:
        out.append("[^/]*" if ch == "*" else "[^/]" if ch == "?" else re.escape(ch))
    return re.compile("^" + "".join(out) + "$")


def resolve_glob(pattern: str) -> list[dict]:
    """gs:// or local glob ('*' does not cross '/') -> sorted object dicts."""
    if not pattern.startswith("gs://"):
        return [{"uri": p, "size": os.path.getsize(p), "crc32c": "", "generation": ""}
                for p in sorted(_glob.glob(pattern)) if os.path.isfile(p)]
    cut = min([i for i, ch in enumerate(pattern) if ch in "*?["] + [len(pattern)])
    prefix = pattern[:cut]
    rx = _glob_regex(pattern)
    return [d for d in gcs_list(prefix) if rx.match(d["uri"])]


def read_bytes(uri: str) -> bytes | None:
    if not uri.startswith("gs://"):
        if not os.path.exists(uri):
            return None
        with open(uri, "rb") as fh:
            return fh.read()
    b, o = _split(uri)
    url = f"https://storage.googleapis.com/download/storage/v1/b/{b}/o/{urllib.parse.quote(o, safe='')}?alt=media"
    r = _request("GET", url, ok404=True)
    if r is None:
        return None
    with r:
        return r.read()


def exists(uri: str) -> bool:
    if not uri.startswith("gs://"):
        return os.path.exists(uri)
    b, o = _split(uri)
    url = f"https://storage.googleapis.com/storage/v1/b/{b}/o/{urllib.parse.quote(o, safe='')}?fields=name"
    r = _request("GET", url, ok404=True, timeout=30)
    if r is None:
        return False
    r.close()
    return True


def write_bytes(uri: str, data: bytes, content_type: str = "application/json",
                allowed_root: str = ROOT) -> None:
    """Write a small object. gs:// writes are refused outside ``allowed_root``."""
    if not uri.startswith("gs://"):
        os.makedirs(os.path.dirname(uri) or ".", exist_ok=True)
        tmp = f"{uri}.tmp-{os.getpid()}"
        with open(tmp, "wb") as fh:
            fh.write(data)
        os.replace(tmp, uri)
        return
    if not uri.startswith(allowed_root.rstrip("/") + "/"):
        raise PermissionError(f"refusing to write outside {allowed_root}: {uri}")
    b, o = _split(uri)
    url = (f"https://storage.googleapis.com/upload/storage/v1/b/{b}/o?uploadType=media&name="
           f"{urllib.parse.quote(o, safe='')}")
    with _request("POST", url, data=data, headers={"Content-Type": content_type}, timeout=120):
        pass


# ----------------------------------------------------------------------------- datasets
CATEGORY_TASK_TYPE = {"classification": "cls", "qa": "vqa", "t2i_i2t": "retrieval",
                      "weak_caption": "retrieval", "knowledge_doc": "retrieval", "t2t": "retrieval",
                      "composed_i2i": "composed", "grounding": "grounding"}
RISKY_TEXT_CATEGORIES = ("weak_caption", "t2i_i2t", "t2t", "knowledge_doc")
RISKY_TEXT_DATASETS = ("mmeb/N24News",)
SAMPLE_DATASETS = ("cls/imagenet21k", "gen/vqa", "gen/cls_attr", "gen/ocr_count_spatial")
ENRICH_TEXT_FIELDS = {"cap_web": ("web_caption",), "cap_dense": ("detailed_caption",),
                      "ret": ("ret_query",)}
ENRICH_QA_TEXT_FIELDS = ("qa_question", "qa_answer")
CAPTION_POOL_TEXT_FIELDS = {       # registry notes (tfrecord_peek-verified fields)
    "recap/dc1b_raw": ("txt", "caption"), "recap/dc1b_dense": ("llava_llama3_condition_True_dense_weighted_topk",),
    "recap/dc1b_short": ("llava_caption",), "dfn/raw": ("txt", "caption"),
    "dfn/dense": ("llava_llama3_condition_True_dense_weighted_topk",), "penguin/dense": ("response",)}
# Not registry datasets but explicitly in scope: grounding M2 inputs (1% sample) and the
# disabled lov_tqa named by the plan's high-risk pairs (full).
EXTRA_DATASETS = (
    {"dataset_id": "src/grounding_llava", "category": "grounding",
     "sources": (f"{V3}/grounding_llava/*.tfrecord",), "mode": "sample",
     "notes": "M2 refexp input (LLaVA-1.5 COCO/VG regions)"},
    {"dataset_id": "src/grounding_nemotron", "category": "grounding",
     "sources": (f"{V3}/grounding/*.tfrecord",), "mode": "sample",
     "notes": "M2 oi_crop input (nemotron OpenImages region QA)"},
)
EXTRA_REGISTRY_DISABLED = ("ext/lov_tqa",)
EDIT_SOURCES = ("anyedit", "aurora", "crispedit", "dressed", "gptimageedit_hqedit",
                "gptimageedit_ultraedit", "hqedit", "humanedit", "ip2p", "magicbrush", "nein",
                "nhredit", "nhredit2", "omniedit", "pica", "pipe", "refedit", "scaleedit", "ultraedit")


@dataclass
class DatasetConf:
    dataset_id: str
    category: str
    task_type: str
    mode: str                           # full | sample
    risky_text: bool
    sources: tuple[str, ...]
    prefixes: tuple[str, ...] = ()
    suffix_regexes: tuple[str, ...] = ()
    text_fields: tuple[str, ...] | None = None
    enabled: bool = True
    notes: str = ""
    layout: str = "per_dataset"          # per_dataset | shared (see blocklist.py)
    physical_group: str = ""             # shared layout: source group name
    qa_subtypes: tuple[int, ...] | None = None   # enrich QA family: qa_subtype ids it trains on
    pool_policy: str = "strict"          # strict | eval_answers | eval_queries (module docstring)
    pool_tasks: tuple[str, ...] = ()     # eval tasks the pool policy applies to


def _enrich_qa_subtypes(family: str | None) -> tuple[int, ...] | None:
    """Subtype ids (``stage0/enrich_corpus_builder.py`` vocabulary) of an enrich QA family."""
    from openembed.registry import ENRICH_QA_GROUPS, ENRICH_QA_SUBTYPES
    if not family or not family.startswith("qa_"):
        return None
    name = family[3:]
    members = ENRICH_QA_GROUPS.get(name, (name,))
    return tuple(sorted(ENRICH_QA_SUBTYPES.index(m) for m in members))


def dataset_confs(registry_path: str = "configs/openembed/stage1_registry.py", *,
                  include_extras: bool = True, include_disabled: bool = False
                  ) -> tuple[list[DatasetConf], str]:
    from openembed.registry import load_registry, registry_hash
    reg, instr = load_registry(registry_path)
    confs = []
    for s in reg:
        m2 = any("/v2data/m2/" in u for u in s.sources)
        if not (s.enabled or include_disabled or s.name in EXTRA_REGISTRY_DISABLED or m2):
            continue
        mode = "sample" if (s.adapter in ("enrich", "caption_pool") or s.name in SAMPLE_DATASETS) \
            else "full"
        tf = None
        qa_sub = None
        if s.adapter == "enrich":
            tf = ENRICH_TEXT_FIELDS.get(s.enrich_family, ENRICH_QA_TEXT_FIELDS)
            qa_sub = _enrich_qa_subtypes(s.enrich_family)
        elif s.adapter == "caption_pool":
            tf = CAPTION_POOL_TEXT_FIELDS.get(s.name)
        confs.append(DatasetConf(
            dataset_id=s.name, category=s.category, task_type=CATEGORY_TASK_TYPE[s.category],
            mode=mode, risky_text=(s.category in RISKY_TEXT_CATEGORIES or s.name in RISKY_TEXT_DATASETS),
            sources=tuple(s.sources), prefixes=(s.legacy_prefix,) if s.legacy_prefix else (),
            suffix_regexes=(s.suffix_strip_regex,) if s.suffix_strip_regex else (),
            text_fields=tf, enabled=s.enabled, notes=("M2 output (scanned when present)" if m2 else ""),
            qa_subtypes=qa_sub))
    if include_extras:
        for e in EXTRA_DATASETS:
            confs.append(DatasetConf(dataset_id=e["dataset_id"], category=e["category"],
                                     task_type=CATEGORY_TASK_TYPE[e["category"]], mode=e["mode"],
                                     risky_text=False, sources=e["sources"], enabled=False,
                                     notes=e["notes"]))
    return confs, registry_hash(reg, instr)


def _resolve_source(uri: str, listing_cache: dict | None = None) -> tuple[list[dict], dict]:
    """Shard objects of one registry source: a ``.txt`` manifest of shard uris (blank lines and
    ``#`` comment lines are ignored), a glob, or a directory. ``listing_cache`` shares directory
    listings between sources (several datasets listing the same shard directories)."""
    from openembed.registry import parse_source
    base, filters = parse_source(uri)
    if base.endswith(".txt"):                               # manifest of shard uris (enrich, tree)
        text = read_bytes(base)
        if text is None:
            return [], filters
        shard_uris = [ln.strip() for ln in text.decode().splitlines()
                      if ln.strip() and not ln.lstrip().startswith("#")]
        dirs = sorted({u.rsplit("/", 1)[0] + "/" for u in shard_uris})
        meta = {}
        for d in dirs:
            if listing_cache is not None and d in listing_cache:
                listing = listing_cache[d]
            else:
                listing = {x["uri"]: x for x in gcs_list(d)}
                if listing_cache is not None:
                    listing_cache[d] = listing
            meta.update(listing)
        return [meta.get(u, {"uri": u, "size": -1, "crc32c": "", "generation": ""})
                for u in shard_uris], filters
    if any(ch in base for ch in "*?["):
        return resolve_glob(base), filters
    listing = gcs_list(base.rstrip("/") + "/") if base.startswith("gs://") else resolve_glob(
        os.path.join(base, "*"))
    return [d for d in listing if "tfrecord" in d["uri"].rsplit("/", 1)[-1]], filters


def _group_name(base_sources: Sequence[str]) -> str:
    first = sorted(base_sources)[0]
    rel = first[len(B) + 1:] if first.startswith(B + "/") else re.sub(r"^gs://", "", first)
    rel = re.sub(r"\.txt$", "", rel)
    rel = rel.replace("*.tfrecord", "").replace("*", "")
    name = re.sub(r"[^A-Za-z0-9_.\-]+", "_", rel).strip("_.")
    return name or "group"


def assign_shared_layout(confs: Sequence[DatasetConf],
                         shard_sets: Mapping[str, tuple] | None = None) -> dict[str, list[str]]:
    """Full-mode datasets that read the identical set of physical shards share one physical
    blocklist per shard. Returns {group: [dataset ids]}.

    ``shard_sets`` {dataset_id: sorted shard uris} groups by the RESOLVED shard lists (so datasets
    whose sources are different manifest files with the same shard list still share); without it,
    datasets are grouped by their source strings (ignoring ``#src=`` filters)."""
    from openembed.registry import parse_source
    by_src: dict[tuple, list[DatasetConf]] = defaultdict(list)
    for c in confs:
        if c.mode != "full":
            continue
        if shard_sets is not None:
            key = tuple(shard_sets.get(c.dataset_id, ()))
            if not key:
                continue
        else:
            key = tuple(sorted(parse_source(u)[0] for u in c.sources))
        by_src[key].append(c)
    groups: dict[str, list[str]] = {}
    for key, members in sorted(by_src.items(), key=lambda kv: sorted(m.dataset_id for m in kv[1])):
        if len(members) < 2:
            continue
        name = _group_name(sorted(parse_source(u)[0] for m in members for u in m.sources))
        while name in groups:
            name += "_"
        for c in members:
            c.layout, c.physical_group = BL.LAYOUT_SHARED, name
        groups[name] = sorted(c.dataset_id for c in members)
    return groups


def build_plan(scan_id: str, nslots: int, *, registry_path: str = "configs/openembed/stage1_registry.py",
               only: Sequence[str] = (), force_mode: str | None = None, limit_shards: int = 0,
               include_disabled: bool = False, shared_layout: bool = False,
               shard_sources: Mapping[str, str] | None = None,
               new_datasets: Mapping[str, Mapping] | None = None,
               pool_policies: Mapping[str, str] | None = None, log=print) -> dict:
    """``force_mode`` overrides every dataset's scan mode; ``limit_shards`` keeps the first N
    shards per dataset (benchmarks); ``include_disabled`` also plans disabled registry datasets
    (Phase 2 caption pools, which stay disabled until their blocklists exist); ``shared_layout``
    writes one physical blocklist per shard for datasets sharing their sources.

    ``shard_sources`` {dataset_id: uri} scans a dataset from an explicit shard list instead of its
    registry sources: a ``.txt`` manifest of shard uris (gs:// or local file), a glob or a
    directory. Such datasets are planned even when disabled, always in full mode, and every listed
    shard must exist. With ``shard_sources`` and no ``only``, only those datasets are planned.
    ``new_datasets`` {dataset_id: {"category", optional "text_fields", "risky_text", "prefixes",
    "suffix_regexes"}} defines datasets that are not in the registry (they need a shard source).
    ``pool_policies`` {dataset_id: "policy:TASK[,TASK]"} sets a shared-candidate-pool policy (module docstring);
    every dataset not named keeps the strict rules."""
    shard_sources = dict(shard_sources or {})
    pool_policies = {ds: parse_pool_policy(v) for ds, v in (pool_policies or {}).items()}
    new_datasets = dict(new_datasets or {})
    confs, reg_hash = dataset_confs(registry_path, include_disabled=include_disabled or bool(shard_sources))
    known = {c.dataset_id for c in confs}
    for ds, spec in new_datasets.items():
        if ds in known:
            raise ValueError(f"--new-dataset {ds}: already defined by the registry (use --shards only)")
        if ds not in shard_sources:
            raise ValueError(f"--new-dataset {ds}: needs an explicit shard list (--shards {ds}=...)")
        cat = spec.get("category")
        if cat not in CATEGORY_TASK_TYPE:
            raise ValueError(f"--new-dataset {ds}: category {cat!r} not in {sorted(CATEGORY_TASK_TYPE)}")
        tf = spec.get("text_fields")
        confs.append(DatasetConf(
            dataset_id=ds, category=cat, task_type=CATEGORY_TASK_TYPE[cat], mode="full",
            risky_text=bool(spec.get("risky_text", cat in RISKY_TEXT_CATEGORIES)), sources=(),
            prefixes=tuple(spec.get("prefixes", ())), suffix_regexes=tuple(spec.get("suffix_regexes", ())),
            text_fields=tuple(tf) if tf else None, enabled=False, notes="not in the registry"))
        known.add(ds)
    unknown = sorted(set(shard_sources) - known)
    if unknown:
        raise ValueError(f"--shards names datasets that are neither in the registry nor --new-dataset: {unknown}")
    if shard_sources:
        only = tuple(only) or tuple(shard_sources)
        missing_only = sorted(set(shard_sources) - set(only))
        if missing_only:
            raise ValueError(f"--shards datasets must be in --only: {missing_only}")
        for c in confs:
            if c.dataset_id in shard_sources:
                c.sources = (shard_sources[c.dataset_id],)
                c.mode = "full"
                c.notes = (c.notes + "; " if c.notes else "") + f"explicit shard list {shard_sources[c.dataset_id]}"
    if only:
        missing = sorted(set(only) - {c.dataset_id for c in confs})
        if missing:
            raise ValueError(f"--only names unknown datasets: {missing}")
        confs = [c for c in confs if c.dataset_id in only]
    if force_mode:
        for c in confs:
            c.mode = force_mode
    unknown_pool = sorted(set(pool_policies) - {c.dataset_id for c in confs})
    if unknown_pool:
        raise ValueError(f"--pool-policy names datasets that are not planned: {unknown_pool}")
    for c in confs:
        if c.dataset_id in pool_policies:
            c.pool_policy, c.pool_tasks = pool_policies[c.dataset_id]
            if c.mode != "full":
                raise ValueError(f"{c.dataset_id}: a pool policy needs a full scan (mode {c.mode})")
            log(f"[plan] {c.dataset_id}: pool policy {c.pool_policy} for eval tasks {list(c.pool_tasks)}")
    listing_cache: dict = {}
    resolved: dict[str, list[tuple[list[dict], dict]]] = {}
    for c in confs:
        per_src = []
        for src in c.sources:
            objs, filters = _resolve_source(src, listing_cache)
            if c.dataset_id in shard_sources:
                absent = [o["uri"] for o in objs if o["size"] < 0]
                if not objs or absent:
                    raise ValueError(f"{c.dataset_id}: explicit shard list {src} has "
                                     f"{'no shards' if not objs else f'{len(absent)} missing shards, e.g. {absent[:3]}'}")
            if limit_shards:
                objs = objs[:limit_shards]
            per_src.append((objs, filters))
        resolved[c.dataset_id] = per_src
    shard_sets = {ds: tuple(sorted({o["uri"] for objs, _ in per_src for o in objs}))
                  for ds, per_src in resolved.items()}
    groups = assign_shared_layout(confs, shard_sets) if shared_layout else {}
    for g, members in groups.items():
        log(f"[plan] shared group {g}: {members}")
    shards: dict[str, dict] = {}
    datasets: dict[str, dict] = {}
    for c in confs:
        uris = []
        for objs, filters in resolved[c.dataset_id]:
            for o in objs:
                # zero-size objects are kept: an empty shard in a manifest is scanned as 0 records,
                # so its dataset summary still covers every shard the adapter will open
                s = shards.setdefault(o["uri"], {"uri": o["uri"], "size": o["size"],
                                                 "crc32c": o["crc32c"], "generation": o["generation"],
                                                 "consumers": [], "mode": "sample"})
                s["consumers"].append([c.dataset_id, filters.get("src")])
                if c.mode == "full":
                    s["mode"] = "full"
                uris.append(o["uri"])
        present = bool(uris)
        datasets[c.dataset_id] = {**asdict(c), "shards": uris, "n_shards": len(uris),
                                  "bytes": int(sum(shards[u]["size"] for u in uris)),
                                  "name_scheme": BL.name_scheme_for(uris) if uris else "basename",
                                  "present": present}
        log(f"[plan] {c.dataset_id:32s} {c.mode:6s} shards={len(uris):6d} "
            f"GB={datasets[c.dataset_id]['bytes'] / 1e9:9.2f}")
    # greedy slot balance by expected bytes read (+ per-shard connection overhead)
    heap = [(0.0, i) for i in range(nslots)]
    heapq.heapify(heap)
    order = sorted(shards.values(), key=lambda s: -_shard_cost(s))
    for s in order:
        load, slot = heapq.heappop(heap)
        s["slot"] = slot
        heapq.heappush(heap, (load + _shard_cost(s), slot))
    for g, members in groups.items():            # a group must see one shard set
        sets = {tuple(sorted(datasets[m]["shards"])) for m in members}
        if len(sets) != 1:
            raise ValueError(f"shared group {g}: members resolve to different shard sets")
    plan = {"version": SCAN_VERSION, "scan_id": scan_id, "created_unix": int(time.time()),
            "registry_hash": reg_hash, "nslots": nslots, "sample_fraction": SAMPLE_FRACTION,
            "override_level": "dataset", "shared_groups": groups,
            "datasets": datasets, "shards": sorted(shards.values(), key=lambda s: s["uri"])}
    tot_full = sum(s["size"] for s in shards.values() if s["mode"] == "full")
    tot_sample = sum(s["size"] for s in shards.values() if s["mode"] == "sample")
    log(f"[plan] {len(shards)} physical shards; full {tot_full / 1e12:.2f} TB, "
        f"sampled {tot_sample / 1e12:.2f} TB (reads ~{tot_sample * SAMPLE_FRACTION / 1e9:.1f} GB)")
    return plan


def slot_plan(plan: dict, slot: int) -> dict:
    """The part of a plan one slot needs (its shards; dataset confs without shard lists)."""
    shards = [s for s in plan["shards"] if s["slot"] == slot]
    used = {ds for s in shards for ds, _ in s["consumers"]}
    return {**{k: v for k, v in plan.items() if k not in ("shards", "datasets")},
            "slot": slot, "shards": shards,
            "datasets": {ds: {k: v for k, v in plan["datasets"][ds].items() if k != "shards"}
                         for ds in used}}


def write_plan(plan: dict, out_root: str, *, local_copy: str = "", threads: int = 32) -> str:
    """Upload the plan (``plans/<id>.json``, gzipped as ``.json.gz`` above 32 MB) plus one small
    plan per slot. Returns the uri of the full plan."""
    base = f"{out_root.rstrip('/')}/plans/{plan['scan_id']}"
    data = json.dumps(plan, separators=(",", ":")).encode()
    uri = f"{base}.json"
    if len(data) > 32 << 20:
        data, uri = gzip.compress(data, 6), f"{base}.json.gz"
    write_bytes(uri, data, "application/gzip" if uri.endswith(".gz") else "application/json")
    if local_copy:
        with open(local_copy + (".gz" if uri.endswith(".gz") and not local_copy.endswith(".gz") else ""),
                  "wb") as fh:
            fh.write(data)

    by_slot: dict[int, list] = defaultdict(list)
    for sh in plan["shards"]:
        by_slot[sh["slot"]].append(sh)
    slim = {**{k: v for k, v in plan.items() if k not in ("shards", "datasets")}}

    def one(slot):
        shards = by_slot.get(slot, [])
        used = {ds for sh in shards for ds, _ in sh["consumers"]}
        sp = {**slim, "slot": slot, "shards": shards,
              "datasets": {ds: {k: v for k, v in plan["datasets"][ds].items() if k != "shards"}
                           for ds in used}}
        write_bytes(f"{base}/slot-{slot:04d}.json", json.dumps(sp, separators=(",", ":")).encode())

    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(one, range(plan["nslots"])))
    return uri


def _shard_cost(s: dict) -> float:
    size = max(0, s["size"])
    return (size if s["mode"] == "full" else size * SAMPLE_FRACTION) + 2e6


# ----------------------------------------------------------------------------- records
NON_TEXT_KEYS = frozenset({
    "src", "uid", "license", "wnid", "sha256", "key", "url", "status", "source_group",
    "source_subset", "task_type", "image_relpath", "dataset_id", "wemm_type", "task_subtype",
    "modality_sig", "instruction", "provenance", "ann_status", "qa_subtype", "teacher_scores",
    "ret_conf", "qa_conf", "error_message", "exif", "image_path", "sample_id"})
QA_PARALLEL_FIELDS = ("qa_question", "qa_answer")


_BMP_DIB_SIZES = frozenset({12, 16, 40, 52, 56, 64, 108, 124})


def _looks_like_bmp(v: bytes) -> bool:
    """A real BMP header, not just the two letters "BM" (a text such as "BMI\\nBody mass index" or
    "BMW M3" starts with them too): declared file size <= len, reserved bytes zero, known DIB
    header size, pixel offset inside the file."""
    if len(v) < 26 or v[:2] != b"BM":
        return False
    size = int.from_bytes(v[2:6], "little")
    off = int.from_bytes(v[10:14], "little")
    dib = int.from_bytes(v[14:18], "little")
    return (26 <= size <= len(v) and v[6:10] == b"\x00\x00\x00\x00" and dib in _BMP_DIB_SIZES
            and 14 + dib <= off <= len(v))


def looks_like_image(v: bytes) -> bool:
    return tp.image_kind(v) is not None or _looks_like_bmp(v)


def bm_misclassified_fields(ex: dict) -> list[str]:
    """Fields holding a bytes value that starts with "BM" but is not a BMP image. Scanner code before
    2026-09-15 18:25 UTC took such values as images, so they (and, for a ``\\x1f`` list, every part
    of the list) were never text-matched; these are the only records whose result the fix changes."""
    out = []
    for key in sorted(ex):
        kind, vals = ex[key]
        if kind != tp.KIND_BYTES or key == "src":
            continue
        for i, v in enumerate(vals):
            if v[:2] == b"BM" and tp.image_kind(v) is None and not _looks_like_bmp(v):
                out.append(f"{key}[{i}]" if len(vals) > 1 else key)
    return out


def extract_fields(ex: dict) -> tuple[list[tuple[str, bytes]], list[tuple[str, str]], str | None]:
    """Parsed Example -> (images [(field, bytes)], texts [(field, str)], src)."""
    images: list[tuple[str, bytes]] = []
    texts: list[tuple[str, str]] = []
    src = None
    for key in sorted(ex):
        kind, vals = ex[key]
        if kind != tp.KIND_BYTES:
            continue
        if key == "src":
            src = vals[0].decode("utf-8", "replace") if vals else None
            continue
        multi = len(vals) > 1
        for i, v in enumerate(vals):
            if not v:
                continue
            name = f"{key}[{i}]" if multi else key
            if looks_like_image(v):
                images.append((name, v))
                continue
            if key in NON_TEXT_KEYS:
                continue
            try:
                s = v.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if "\x1f" in s:
                texts.extend((f"{name}#{j}", part) for j, part in enumerate(s.split("\x1f"))
                             if part.strip())
            elif s.strip():
                texts.append((name, s))
    return images, texts, src


def _base_field(name: str) -> str:
    return name.split("[", 1)[0].split("#", 1)[0]


def _field_index(name: str) -> int:
    m = re.match(r"^[^\[#]+\[(\d+)\]", name)
    return int(m.group(1)) if m else 0


class _LRU(OrderedDict):
    def __init__(self, cap: int):
        super().__init__()
        self.cap = cap

    def get_(self, k):
        v = super().get(k)
        if v is not None:
            self.move_to_end(k)
        return v

    def put(self, k, v):
        self[k] = v
        self.move_to_end(k)
        if len(self) > self.cap:
            self.popitem(last=False)


RULE_RANK = {"image_text": 0, "same_type_image": 1, "text": 2, "cross_type_image": 3,
             "text_report": 4, "pool_candidate": 5, "pool_candidate_text": 6}
REPORT_ONLY_IMAGE_RULES = ("cross_type_image", "pool_candidate")
REPORT_ONLY_TEXT_RULES = ("text_report", "pool_candidate_text")
POOL_POLICIES = ("strict", "eval_answers", "eval_queries")
# eval tasks whose candidate pool is shared with an official training split AND whose rows all have a query text
POOL_TASKS = ("OVEN", "EDIS", "FashionIQ", "Wiki-SS-NQ", "WebQA")


def parse_pool_policy(value: str) -> tuple[str, tuple[str, ...]]:
    """'eval_answers:OVEN,EDIS' -> ('eval_answers', ('OVEN', 'EDIS')); raises ValueError on anything else."""
    policy, sep, tasks = str(value).partition(":")
    names = tuple(t for t in tasks.split(",") if t)
    if policy not in POOL_POLICIES:
        raise ValueError(f"pool policy {policy!r} not in {POOL_POLICIES}")
    if policy == "strict":
        if names:
            raise ValueError("the strict policy takes no eval tasks")
        return policy, ()
    if not sep or not names:
        raise ValueError(f"pool policy {policy!r} needs its eval tasks: {policy}:TASK[,TASK]")
    bad = sorted(set(names) - set(POOL_TASKS))
    if bad:
        raise ValueError(f"pool policy tasks {bad} not in {POOL_TASKS}")
    return policy, tuple(sorted(set(names)))


@dataclass
class _Rec:
    ordinal: int
    payload: bytes
    members: list[int]
    images: list[tuple[str, bytes]]
    texts: list[tuple[str, str]]
    subtypes: list[int] = field(default_factory=list)


@dataclass
class _Consumer:
    dataset_id: str
    src_filter: str | None
    conf: dict
    kind: str
    file: str
    group: int = 0
    blocked: list = field(default_factory=list)
    report: list = field(default_factory=list)
    stats: Counter = field(default_factory=Counter)
    hits_block: Counter = field(default_factory=Counter)
    hits_report: Counter = field(default_factory=Counter)
    all_matches: Counter = field(default_factory=Counter)
    eval_block: dict = field(default_factory=lambda: defaultdict(set))
    eval_report: dict = field(default_factory=lambda: defaultdict(set))
    examples: list = field(default_factory=list)
    cross: list = field(default_factory=list)          # complete cross-type image list
    cross_tasks: Counter = field(default_factory=Counter)   # records per eval task (any match)
    eval_cross: dict = field(default_factory=lambda: defaultdict(set))  # eval image ids per task


def done_marker_uri(out_root: str, scan_id: str, shard_uri: str) -> str:
    rel = shard_uri[len(B) + 1:] if shard_uri.startswith(B + "/") else \
        re.sub(r"^gs://", "", shard_uri).lstrip("/")
    return f"{out_root.rstrip('/')}/_done/{scan_id}/{rel}.json"


class ShardScanner:
    def __init__(self, index: IX.EvalIndex, plan: dict, out_root: str = ROOT, *,
                 cache_size: int = 20000, batch_images: int = 256, batch_records: int = 512,
                 batch_bytes: int = 192 << 20):
        self.index = index
        self.plan = plan
        self.out_root = out_root
        self.cache = _LRU(cache_size)
        self.batch_images, self.batch_records, self.batch_bytes = batch_images, batch_records, batch_bytes
        self.norm_cache = _LRU(200000)
        self.suffix_rx = {}

    # ---- helpers
    def _norm(self, group_key: tuple, raw: str) -> str:
        k = (group_key[0], group_key[1], raw)
        v = self.norm_cache.get_(k)
        if v is None:
            rxs = self.suffix_rx.get(group_key[1])
            if rxs is None:
                rxs = self.suffix_rx[group_key[1]] = [re.compile(r) for r in group_key[1]]
            v = H.normalize_match_text(raw, prefixes=group_key[0], suffix_regexes=rxs)
            self.norm_cache.put(k, v)
        return v

    def _positive_texts(self) -> set:
        """Text ids that are some eval row's positive text (pair kind ``pos_text``)."""
        got = getattr(self, "_pos_text_ids", None)
        if got is None:
            got = self._pos_text_ids = {int(t) for pairs in self.index.image_texts for t, k in pairs
                                        if IX.PAIR_KINDS[k] == "pos_text"}
        return got

    def _pool_image_relaxed(self, conf: Mapping, task: str, eval_idx: int) -> bool:
        """Does the dataset's pool policy turn a match with eval image ``eval_idx`` into a report?"""
        policy = conf.get("pool_policy") or "strict"
        if policy == "strict" or task not in (conf.get("pool_tasks") or ()):
            return False
        if int(self.index.roles[eval_idx]) & IX.ROLE_QUERY:
            return False
        if policy == "eval_queries":
            return True
        return not any(kind in ("query_text", "pos_text") for _, kind in self.index.image_pair_texts(eval_idx))

    def _pool_text_relaxed(self, conf: Mapping, text_id: int) -> bool:
        """The same for a match with eval text ``text_id``: every use of the text must be a candidate of a pool
        task, and under ``eval_answers`` it must not be a positive text."""
        policy = conf.get("pool_policy") or "strict"
        if policy == "strict":
            return False
        tasks = set(conf.get("pool_tasks") or ())
        rows = self.index.rows_by_text.get(int(text_id), [])
        if not rows or any(IX.EVAL_TASKS[tk] not in tasks or role == IX.ROLE_QUERY for tk, role, _ in rows):
            return False
        return policy == "eval_queries" or int(text_id) not in self._positive_texts()

    def _text_task(self, text_id: int) -> tuple[str, str, str]:
        rows = self.index.rows_by_text.get(int(text_id), [])
        best = None
        for tk, role, fam in rows:
            cand = (IX.EVAL_TASKS[tk], "query" if role == IX.ROLE_QUERY else "cand",
                    IX.TEXT_FAMILIES[fam])
            if best is None or (cand[2] in IX.RISKY_TEXT_FAMILIES and best[2] not in IX.RISKY_TEXT_FAMILIES):
                best = cand
        return best or ("?", "?", "other")

    def _conj(self, norms: list[tuple[str, str]], eval_idx: int) -> tuple[bool, float, str]:
        pairs = self.index.image_pair_texts(eval_idx)
        if not pairs or not norms:
            return False, 1.0, ""
        best = (False, 1.0, "")
        for tid, kind in pairs:
            other = self.index.norm_texts[tid]
            for fname, n in norms:
                if n == other:
                    return True, 0.0, fname
            for fname, n in norms:
                ok, d = self.index.texts_equivalent(n, tid)
                if ok and d < best[1]:
                    best = (True, d, fname)
        return best

    # ---- main
    def scan_shard(self, shard: dict, scan_id: str, *, write: bool = True, log=print,
                   record_filter=None) -> dict:
        """Scan one physical shard. ``record_filter(ordinal, parsed_example) -> bool`` (dry runs
        only, ``write=False``) restricts matching to the records it accepts; the consumers of the
        last call stay available as ``self.last_consumers``."""
        if record_filter is not None and write:
            raise ValueError("record_filter is for dry runs (write=False): a filtered scan is incomplete")
        t0 = time.time()
        uri, size = shard["uri"], shard["size"]
        datasets = self.plan["datasets"]
        consumers: list[_Consumer] = []
        groups: dict[tuple, int] = {}
        for ds, flt in shard["consumers"]:
            conf = datasets[ds]
            kind = "blocklists" if conf["mode"] == "full" else "sample_scan"
            c = _Consumer(ds, flt, conf, kind, BL.shard_file_name(uri, conf["name_scheme"]))
            sub = conf.get("qa_subtypes")
            gk = (tuple(conf["prefixes"]), tuple(conf["suffix_regexes"]),
                  tuple(conf["text_fields"]) if conf["text_fields"] else None,
                  tuple(sub) if sub is not None else None)
            c.group = groups.setdefault(gk, len(groups))
            consumers.append(c)
        group_keys = {v: k for k, v in groups.items()}
        limit = None if shard["mode"] == "full" else max(1, math.ceil(size * SAMPLE_FRACTION))
        pstats = Counter()
        buffer: list[_Rec] = []
        buf_imgs = buf_bytes = 0

        # a zero-size object has no records (a ranged GET on it would fail with HTTP 416)
        stream = io.BytesIO(b"") if size == 0 else open_stream(uri, size if size > 0 else None)
        try:
            off = 0
            ordinal = 0
            records = tp.iter_tfrecord(stream, verify="length")
            while True:
                try:
                    payload = next(records)
                except StopIteration:
                    break
                except tp.TFRecordError as ex:
                    if "truncated" not in str(ex):
                        raise
                    # A cut-off final record (interrupted copy): every reader stops here, so the
                    # complete prefix is the dataset. Recorded in the marker and the report.
                    pstats["truncated_tail_at_record"] = ordinal
                    pstats["truncated_tail_offset"] = off
                    log(f"[run] WARNING {uri}: truncated tail at record {ordinal} (offset {off}): {ex}")
                    break
                if limit is not None and off >= limit:
                    break
                off += 16 + len(payload)
                pstats["records_read"] += 1
                try:
                    ex = tp.parse_example(payload)
                except tp.ProtoError:
                    pstats["parse_errors"] += 1
                    ordinal += 1
                    continue
                if record_filter is not None and not record_filter(ordinal, ex):
                    ordinal += 1
                    continue
                images, texts, src = extract_fields(ex)
                members = [i for i, c in enumerate(consumers)
                           if c.src_filter is None or c.src_filter == src]
                if members:
                    st_kind, st_vals = ex.get("qa_subtype", (None, []))
                    buffer.append(_Rec(ordinal, payload, members, images, texts,
                                       list(st_vals) if st_kind == tp.KIND_INT64 else []))
                    buf_imgs += len(images)
                    buf_bytes += len(payload)
                    for i in members:
                        consumers[i].stats["records"] += 1
                ordinal += 1
                if (buf_imgs >= self.batch_images or len(buffer) >= self.batch_records
                        or buf_bytes >= self.batch_bytes):
                    self._flush(buffer, consumers, group_keys, pstats)
                    buffer, buf_imgs, buf_bytes = [], 0, 0
            self._flush(buffer, consumers, group_keys, pstats)
            pstats["bytes_read"] = off
        finally:
            raw = getattr(stream, "raw", None)
            pstats["reconnects"] = getattr(raw, "reconnects", 0)
            stream.close()
        pstats["verify_truncated_candidates"] = getattr(self.index, "verify_truncated", 0)
        self.index.verify_truncated = 0
        pstats["seconds"] = round(time.time() - t0, 2)
        self.last_consumers = consumers
        marker = self._marker(shard, scan_id, consumers, pstats)
        if write:
            self._write(shard, scan_id, consumers, marker)
        return marker

    def _flush(self, buffer: list[_Rec], consumers: list[_Consumer], group_keys: dict,
               pstats: Counter) -> None:
        if not buffer:
            return
        idx = self.index
        # ---- images
        rows: dict[bytes, int] = {}
        sigs: list[H.ImageSig] = []
        sig_bytes: list[bytes] = []
        rec_rows: list[list[tuple[str, int, bytes]]] = []
        for rec in buffer:
            lst = []
            for fname, v in rec.images:
                sha = hashlib.sha256(v).digest()
                r = rows.get(sha)
                if r is None:
                    sig = self.cache.get_(sha)
                    if sig is None:
                        sig = H.image_signature(v, sha256=sha)
                        self.cache.put(sha, sig)
                        pstats["images_decoded"] += 1
                        if not sig.ok:
                            pstats["decode_fail"] += 1
                        elif sig.std < idx.params.min_std:
                            pstats["flat_images"] += 1
                    else:
                        pstats["image_cache_hits"] += 1
                    r = rows[sha] = len(sigs)
                    sigs.append(sig)
                    sig_bytes.append(v)
                lst.append((fname, r, sha))
                pstats["image_instances"] += 1
            rec_rows.append(lst)
        img_matches: dict[int, list[IX.ImageMatch]] = defaultdict(list)
        arr = None
        if sigs:
            arr = H.sigs_to_arrays(sigs)
            for m in idx.match_images(arr, image_bytes=sig_bytes):
                img_matches[m.row].append(m)
                pstats[f"verified_{m.hr_how.split('|')[0].split('@')[0] or 'sha256'}"] += 1
        # ---- texts per group
        group_norms: dict[int, list[list[tuple[str, str]]]] = {}
        group_tmatch: dict[int, list[list[tuple[str, IX.TextMatch]]]] = {}
        used_groups = {consumers[i].group for rec in buffer for i in rec.members}
        for g in used_groups:
            gk = group_keys[g]
            allowed = gk[2]
            subtypes = set(gk[3]) if gk[3] is not None else None
            per_rec: list[list[tuple[str, str]]] = []
            uniq: dict[str, int] = {}
            ulist: list[str] = []
            for rec in buffer:
                if not any(consumers[i].group == g for i in rec.members):
                    per_rec.append([])
                    continue
                lst = []
                for fname, raw in rec.texts:
                    base = _base_field(fname)
                    if allowed is not None and base not in allowed:
                        continue
                    if subtypes is not None and base in QA_PARALLEL_FIELDS:
                        i_ = _field_index(fname)
                        if i_ >= len(rec.subtypes) or rec.subtypes[i_] not in subtypes:
                            continue
                    n = self._norm(gk, raw)
                    if n:
                        lst.append((fname, n))
                        if n not in uniq:
                            uniq[n] = len(ulist)
                            ulist.append(n)
                per_rec.append(lst)
                pstats["text_values"] += len(lst)
            tm_by_norm: dict[int, list[IX.TextMatch]] = defaultdict(list)
            if ulist:
                for m in idx.match_texts(ulist):
                    tm_by_norm[m.row].append(m)
            group_norms[g] = per_rec
            group_tmatch[g] = [[(fname, m) for fname, n in lst for m in tm_by_norm.get(uniq[n], [])]
                               for lst in per_rec]
        # ---- rules
        for ri, rec in enumerate(buffer):
            imatches = [(fname, sha, m) for fname, r, sha in rec_rows[ri] for m in img_matches.get(r, [])]
            for ci in rec.members:
                c = consumers[ci]
                tms = group_tmatch[c.group][ri]
                if not imatches and not tms:
                    continue
                norms = group_norms[c.group][ri]
                block, report = [], []
                conj_cache: dict[int, tuple] = {}
                for fname, sha, m in imatches:
                    task = idx.task_name(m.eval_idx)
                    if m.eval_idx not in conj_cache:
                        conj_cache[m.eval_idx] = self._conj(norms, m.eval_idx)
                    cj = conj_cache[m.eval_idx]
                    if cj[0]:
                        rule = "image_text"
                    elif IX.EVAL_TASK_TYPE[task] == c.conf["task_type"]:
                        rule = "same_type_image"
                    else:
                        rule = "cross_type_image"
                    if rule != "cross_type_image" and self._pool_image_relaxed(c.conf, task, m.eval_idx):
                        rule = "pool_candidate"
                    info = {"eval_task": task, "match_type": m.kind, "distance": int(m.distance),
                            "rule": rule, "field": fname,
                            "eval_role": IX.ROLE_NAMES.get(int(idx.roles[m.eval_idx]), "?"),
                            "eval_item": idx.paths[m.eval_idx]}
                    ex = {"train_sha256": sha.hex(), "corr32": m.corr, "hr_frac": m.hr_frac,
                          "hr_corr": m.hr_corr, "hr_how": m.hr_how}
                    if cj[0]:
                        ex["text_field"] = cj[2]
                    key = (RULE_RANK[rule], IX.KIND_RANK[m.kind], m.distance)
                    (report if rule in REPORT_ONLY_IMAGE_RULES else block).append((key, info, ex, m.eval_idx))
                    c.all_matches[(rule, task, m.kind)] += 1
                for fname, t in tms:
                    task, role, fam = self._text_task(t.text_id)
                    rule = "text" if (c.conf["risky_text"] and fam in IX.RISKY_TEXT_FAMILIES) \
                        else "text_report"
                    if rule == "text" and fam == "caption" and \
                            int(idx.norm_len[t.text_id]) < idx.params.text_min_chars_caption:
                        rule = "text_report"
                    if rule == "text" and self._pool_text_relaxed(c.conf, t.text_id):
                        rule = "pool_candidate_text"
                    info = {"eval_task": task, "match_type": t.kind, "distance": float(t.distance),
                            "rule": rule, "field": fname, "eval_role": role,
                            "eval_item": f"text:{t.text_id}"}
                    ex = {"eval_text": idx.norm_texts[t.text_id][:100], "family": fam}
                    key = (RULE_RANK[rule], IX.KIND_RANK[t.kind], t.distance)
                    (report if rule in REPORT_ONLY_TEXT_RULES else block).append((key, info, ex, t.text_id))
                    c.all_matches[(rule, task, t.kind)] += 1
                n_all = len(block) + len(report)
                target = None
                if block:
                    key, info, ex, eid = min(block, key=lambda x: x[0])
                    c.blocked.append(BL.make_entry(rec.ordinal, BL.record_content_hash(rec.payload),
                                                   info["eval_task"], info["match_type"],
                                                   info["distance"], rule=info["rule"],
                                                   field=info["field"], eval_role=info["eval_role"],
                                                   eval_item=info["eval_item"], n_matches=n_all))
                    c.hits_block[(info["rule"], info["eval_task"], info["match_type"])] += 1
                    target = c.eval_block
                    for _, inf2, _, e2 in block:
                        s = c.eval_block[inf2["eval_task"]]
                        if len(s) < MAX_EVAL_ITEMS:
                            s.add(int(e2) if not str(inf2["eval_item"]).startswith("text:") else inf2["eval_item"])
                else:
                    key, info, ex, eid = min(report, key=lambda x: x[0])
                    c.stats["report_records"] += 1
                    if len(c.report) < MAX_REPORT_LINES:
                        c.report.append(BL.make_entry(rec.ordinal, BL.record_content_hash(rec.payload),
                                                      info["eval_task"], info["match_type"],
                                                      info["distance"], rule=info["rule"],
                                                      field=info["field"], eval_role=info["eval_role"],
                                                      eval_item=info["eval_item"], n_matches=n_all))
                    c.hits_report[(info["rule"], info["eval_task"], info["match_type"])] += 1
                for _, inf2, _, e2 in report:
                    s = c.eval_report[inf2["eval_task"]]
                    if len(s) < MAX_EVAL_ITEMS:
                        s.add(int(e2) if not str(inf2["eval_item"]).startswith("text:") else inf2["eval_item"])
                cross = [x for x in report if x[1]["rule"] == "cross_type_image"]
                if cross:
                    for _, inf2, _, e2 in cross:
                        c.eval_cross[inf2["eval_task"]].add(int(e2))
                    if not block:
                        k0, i0, _, _ = min(cross, key=lambda x: x[0])
                        tasks = sorted({x[1]["eval_task"] for x in cross})
                        for t_ in tasks:
                            c.cross_tasks[t_] += 1
                        c.cross.append([rec.ordinal, BL.record_content_hash(rec.payload), i0["eval_task"],
                                        i0["match_type"], i0["distance"], i0["eval_item"], tasks])
                kind_ex = "block" if block else "report"
                if c.stats[f"examples_{kind_ex}"] < MAX_EXAMPLES:
                    c.stats[f"examples_{kind_ex}"] += 1
                    c.examples.append({"ordinal": rec.ordinal, **info, **ex})

    def _marker(self, shard: dict, scan_id: str, consumers: list[_Consumer], pstats: Counter) -> dict:
        def hist(c: Counter) -> list:
            return [[r, t, k, n] for (r, t, k), n in sorted(c.items())]

        cons = []
        for c in consumers:
            cons.append({
                "dataset_id": c.dataset_id, "src_filter": c.src_filter, "kind": c.kind,
                "file": c.file, "records": c.stats["records"], "blocked": len(c.blocked),
                "report_only": c.stats["report_records"],
                "report_lines_written": len(c.report),
                "hits_block": hist(c.hits_block), "hits_report": hist(c.hits_report),
                "all_matches": hist(c.all_matches),
                "eval_block": {t: sorted(v, key=str) for t, v in c.eval_block.items()},
                "eval_report": {t: sorted(v, key=str) for t, v in c.eval_report.items()},
                "examples": c.examples,
                "layout": c.conf.get("layout", BL.LAYOUT_PER_DATASET),
                "cross_type_image": c.cross,
                "cross_type_tasks": dict(c.cross_tasks),
                "cross_type_eval_ids": {t: sorted(v) for t, v in c.eval_cross.items()},
            })
        return {"version": SCAN_VERSION, "marker_version": MARKER_VERSION, "scan_id": scan_id,
                "shard": shard["uri"],
                "mode": shard["mode"], "object_size": shard["size"], "object_crc32c": shard["crc32c"],
                "object_generation": shard.get("generation", ""),
                "index_manifest_sha256": self.index.manifest_sha256,
                "params": asdict(self.index.params), "stats": dict(pstats), "consumers": cons,
                "host": socket.gethostname(), "finished_unix": int(time.time())}

    def _write(self, shard: dict, scan_id: str, consumers: list[_Consumer], marker: dict) -> None:
        # A shard-level re-scan writes to the same paths as the scan it supersedes: an output that
        # is now empty must overwrite an existing file instead of leaving the stale one in place.
        rescan = self.plan.get("override_level") == "shard"

        def put_optional(uri: str, text: str) -> None:
            if text or (rescan and exists(uri)):
                write_bytes(uri, text.encode("utf-8"), "application/x-ndjson")

        shared: dict[str, list[_Consumer]] = defaultdict(list)
        for c in consumers:
            if c.kind == "blocklists" and c.conf.get("layout") == BL.LAYOUT_SHARED:
                shared[c.conf["physical_group"]].append(c)
                continue
            d = BL.dataset_dir(c.dataset_id, c.kind, self.out_root)
            if c.kind == "blocklists":
                write_bytes(f"{d}/{c.file}", BL.encode_lines(c.blocked).encode("utf-8"),
                            "application/x-ndjson")
            else:
                put_optional(f"{d}/{c.file}", BL.encode_lines(c.blocked))
            put_optional(f"{BL.dataset_dir(c.dataset_id, 'report_only', self.out_root)}/{c.file}",
                         BL.encode_lines(c.report))
        for group, members in shared.items():
            per_ordinal: dict[int, dict] = {}
            for c in members:
                for e in c.blocked:
                    rec = per_ordinal.setdefault(e["ordinal"], {"record_content_hash": e["record_content_hash"],
                                                                "datasets": {}})
                    rec["datasets"][c.dataset_id] = e
            # one physical file per shard, only when something is blocked
            put_optional(f"{BL.shared_dir(group, self.out_root)}/{members[0].file}",
                         BL.encode_physical_lines(per_ordinal) if per_ordinal else "")
        write_bytes(done_marker_uri(self.out_root, scan_id, shard["uri"]),
                    json.dumps(marker, separators=(",", ":")).encode("utf-8"))


def _load_json(uri: str) -> dict:
    data = read_bytes(uri)
    if data is None:
        raise FileNotFoundError(uri)
    if uri.endswith(".gz"):
        data = gzip.decompress(data)
    return json.loads(data)


def load_index(index_dir: str, params_override: dict | None = None,
               image_root: str | None = None) -> IX.EvalIndex:
    """Index from a local dir or a gs:// dir (downloaded to ~/.cache/contam_index/<sha>).
    ``image_root`` = extracted MMEB image tree (needed by stage-2 verification)."""
    if index_dir.startswith("gs://"):
        man = read_bytes(f"{index_dir.rstrip('/')}/manifest.json")
        if man is None:
            raise FileNotFoundError(index_dir)
        tag = hashlib.sha256(man).hexdigest()[:16]
        local = os.path.expanduser(f"~/.cache/contam_index/{tag}")
        if not os.path.exists(os.path.join(local, "COMPLETE")):
            os.makedirs(local, exist_ok=True)
            files = list(json.loads(man)["files"]) + ["manifest.json"]
            for f in files:
                data = read_bytes(f"{index_dir.rstrip('/')}/{f}")
                tmp = os.path.join(local, f + f".tmp{os.getpid()}")
                with open(tmp, "wb") as fh:
                    fh.write(data)
                os.replace(tmp, os.path.join(local, f))
            with open(os.path.join(local, "COMPLETE"), "w") as fh:
                fh.write("ok")
        index_dir = local
    params = None
    if params_override:
        with open(os.path.join(index_dir, "manifest.json")) as fh:
            base = json.load(fh)["params"]
        base.update(params_override)
        params = IX.MatchParams(**base)
    idx = IX.EvalIndex(index_dir, params, image_root=image_root)
    return idx


# ----------------------------------------------------------------------------- run
def run_slots(plan_prefix: str, slots: Sequence[int], index: IX.EvalIndex, out_root: str, *,
              log=print, slot_fn=None) -> Counter:
    """One process running several slots sequentially (``<plan_prefix><slot:04d>.json``).
    ``slot_fn`` replaces ``run_slot`` (e.g. ``recheck_bm_slot``)."""
    tot = Counter()
    for slot in slots:
        sp = _load_json(f"{plan_prefix}{slot:04d}.json")
        if sp.get("slot") != slot:
            raise SystemExit(f"plan file {plan_prefix}{slot:04d}.json is for slot {sp.get('slot')}")
        tot.update((slot_fn or run_slot)(sp, slot, index, out_root, log=log))
    log(f"[run] all slots finished {list(slots)[:4]}{'...' if len(slots) > 4 else ''}: {dict(tot)}")
    return tot


def run_slot(plan: dict, slot: int, index: IX.EvalIndex, out_root: str, *, log=print,
             max_attempts: int = 3) -> Counter:
    scan_id = plan["scan_id"]
    mine = [s for s in plan["shards"] if s["slot"] == slot]
    scanner = ShardScanner(index, plan, out_root)
    tot = Counter()
    log(f"[run] slot {slot}: {len(mine)} shards, "
        f"{sum(s['size'] for s in mine) / 1e9:.1f} GB (full-size)")
    for n, s in enumerate(mine):
        marker = done_marker_uri(out_root, scan_id, s["uri"])
        if exists(marker):
            tot["skipped_done"] += 1
            continue
        for attempt in range(1, max_attempts + 1):
            try:
                m = scanner.scan_shard(s, scan_id, log=log)
                st = m["stats"]
                tot["shards"] += 1
                for k in ("records_read", "images_decoded", "bytes_read", "decode_fail"):
                    tot[k] += st.get(k, 0)
                blocked = sum(c["blocked"] for c in m["consumers"])
                log(f"[run] {n + 1}/{len(mine)} {s['uri']} mode={s['mode']} "
                    f"recs={st.get('records_read', 0)} imgs={st.get('images_decoded', 0)} "
                    f"blocked={blocked} MB={st.get('bytes_read', 0) / 1e6:.0f} "
                    f"s={st.get('seconds')}")
                break
            except Exception as e:                  # noqa: BLE001
                log(f"[run] ERROR attempt {attempt} {s['uri']}: {type(e).__name__}: {e}")
                if attempt == max_attempts:
                    tot["errors"] += 1
                    err = {"shard": s["uri"], "error": f"{type(e).__name__}: {e}",
                           "trace": traceback.format_exc()[-4000:], "host": socket.gethostname(),
                           "unix": int(time.time())}
                    try:
                        write_bytes(done_marker_uri(out_root, scan_id, s["uri"]).replace(
                            "/_done/", "/_errors/"), json.dumps(err).encode())
                    except Exception:
                        pass
                else:
                    time.sleep(10 * attempt)
    log(f"[run] slot {slot} finished: {dict(tot)}")
    return tot


def recheck_bm_uri(out_root: str, scan_id: str, shard_uri: str) -> str:
    return done_marker_uri(out_root, scan_id, shard_uri).replace("/_done/", "/recheck_bm/", 1)


def recheck_bm_slot(plan: dict, slot: int, index: IX.EvalIndex, out_root: str, *, log=print,
                    max_attempts: int = 3) -> Counter:
    """Dry run for the "BM" field-extraction bug: re-process, with the fixed extraction, only the
    records that hold a "BM"-prefixed non-BMP bytes value (images and texts of those records, all
    rules). Every other record's result cannot change and is not re-matched. One result per shard
    at ``<out_root>/recheck_bm/<scan_id>/<shard path>.json`` (also the resume marker); no blocklist
    is written."""
    scan_id = plan["scan_id"]
    mine = [s for s in plan["shards"] if s["slot"] == slot]
    scanner = ShardScanner(index, plan, out_root)
    tot = Counter()
    log(f"[run] recheck-bm slot {slot}: {len(mine)} shards, {sum(max(0, s['size']) for s in mine) / 1e9:.1f} GB")
    for n, s in enumerate(mine):
        res_uri = recheck_bm_uri(out_root, scan_id, s["uri"])
        if exists(res_uri):
            tot["skipped_done"] += 1
            continue
        for attempt in range(1, max_attempts + 1):
            try:
                affected: list = []

                def accept(ordinal, ex):
                    fields = bm_misclassified_fields(ex)
                    if fields:
                        affected.append([ordinal, fields])
                    return bool(fields)

                m = scanner.scan_shard(s, scan_id, write=False, log=log, record_filter=accept)
                cons = {c.dataset_id: {"affected_records": c.stats["records"],
                                       "blocked": sorted(c.blocked, key=lambda e: e["ordinal"]),
                                       "report_only_records": c.stats["report_records"],
                                       "examples": c.examples[:10]}
                        for c in scanner.last_consumers}
                result = {"version": SCAN_VERSION, "kind": "recheck_bm", "scan_id": scan_id,
                          "shard": s["uri"], "object_size": s["size"], "object_crc32c": s["crc32c"],
                          "records_read": m["stats"].get("records_read", 0), "n_affected": len(affected),
                          "affected": affected[:2000], "consumers": cons, "stats": m["stats"],
                          "index_manifest_sha256": index.manifest_sha256, "host": socket.gethostname(),
                          "finished_unix": int(time.time())}
                write_bytes(res_uri, json.dumps(result, separators=(",", ":")).encode())
                nb = sum(len(v["blocked"]) for v in cons.values())
                tot["shards"] += 1
                tot["records_read"] += result["records_read"]
                tot["affected"] += len(affected)
                tot["blocked"] += nb
                log(f"[run] {n + 1}/{len(mine)} {s['uri']} recs={result['records_read']} "
                    f"affected={len(affected)} blocked={nb} s={m['stats'].get('seconds')}")
                break
            except Exception as e:                  # noqa: BLE001
                log(f"[run] ERROR attempt {attempt} {s['uri']}: {type(e).__name__}: {e}")
                if attempt == max_attempts:
                    tot["errors"] += 1
                else:
                    time.sleep(10 * attempt)
    log(f"[run] slot {slot} finished: {dict(tot)}")
    return tot


# ----------------------------------------------------------------------------- summarize
_SUM_STATS = ("records_read", "images_decoded", "image_instances", "decode_fail", "flat_images",
              "text_values", "bytes_read", "seconds")


class _DatasetAcc:
    def __init__(self):
        self.shards: dict[str, dict] = {}
        self.tot = Counter()
        self.hits_block, self.hits_report, self.all_matches = Counter(), Counter(), Counter()
        self.eval_block, self.eval_report = defaultdict(set), defaultdict(set)
        self.examples: list = []
        self.missing = 0
        self.cross_lines: list = []
        self.cross_tasks = Counter()
        self.cross_eval = defaultdict(set)
        self.cross_incomplete_shards = 0
        self.scans = Counter()
        self.truncated: list = []
        self.rescan_pending = 0                    # shards still served by a superseded scan
        self.rescan_pending_by_scan = Counter()

    def add(self, uri: str, sid: str, m: dict, c: dict) -> None:
        self.scans[sid] += 1
        self.shards[uri] = {"file": c["file"], "records": c["records"], "blocked": c["blocked"],
                            "report_only": c["report_only"], "object_size": m["object_size"],
                            "object_crc32c": m["object_crc32c"], "scan": sid}
        self.tot["records"] += c["records"]
        self.tot["blocked"] += c["blocked"]
        self.tot["report_only"] += c["report_only"]
        st = m["stats"]
        share = 1.0 / max(1, m["n_consumers"])
        for k in _SUM_STATS:
            self.tot[k] += st.get(k, 0) * (share if k in ("bytes_read", "seconds") else 1)
        if "truncated_tail_at_record" in st:
            self.truncated.append([uri, st["truncated_tail_at_record"]])
        for r, t, k, n in c["hits_block"]:
            self.hits_block[(r, t, k)] += n
        for r, t, k, n in c["hits_report"]:
            self.hits_report[(r, t, k)] += n
        for r, t, k, n in c["all_matches"]:
            self.all_matches[(r, t, k)] += n
        for t, v in c["eval_block"].items():
            self.eval_block[t].update(v)
        for t, v in c["eval_report"].items():
            self.eval_report[t].update(v)
        if len(self.examples) < 40:
            self.examples.extend(c["examples"][:40 - len(self.examples)])
        if "cross_type_image" in c:
            for o, h, task, kind, dist, item, tasks in c["cross_type_image"]:
                self.cross_lines.append((uri, o, h, task, kind, dist, item, tasks))
            for t, n in c["cross_type_tasks"].items():
                self.cross_tasks[t] += n
            for t, v in c["cross_type_eval_ids"].items():
                self.cross_eval[t].update(v)
        elif any(r == "cross_type_image" for r, _, _, _ in c["hits_report"]):
            self.cross_incomplete_shards += 1


def _slim_marker(m: dict) -> dict:
    return {"object_size": m["object_size"], "object_crc32c": m["object_crc32c"], "stats": m["stats"],
            "mode": m["mode"], "index_manifest_sha256": m.get("index_manifest_sha256", ""),
            "params": m.get("params", {}), "n_consumers": len(m["consumers"])}


def summarize(plan: dict, out_root: str, *, threads: int = 64, log=print,
              overrides: Sequence[dict] = (), summary_id: str | None = None,
              index_mode: str = "merge") -> dict:
    """Combine a base scan and follow-up scans into per-dataset summaries.

    ``overrides`` are applied in order. A plan with ``override_level == "dataset"`` (default)
    replaces the dataset configuration and shard list of every dataset it names (e.g. a full
    re-scan of sampled datasets). A plan with ``override_level == "shard"`` only re-scans some
    shards: for those (shard, dataset) pairs its done markers win, the configuration is kept.
    A planned shard-level re-scan without a marker falls back to the scan it supersedes and is
    counted as ``rescan_pending_shards`` (the dataset stays complete).
    ``index_mode="merge"`` updates only the summarized datasets in ``blocklists/_index.json`` and
    keeps every other entry (a new dataset can be added without touching existing blocklists);
    ``"replace"`` rewrites the index with exactly the summarized datasets.
    Markers are streamed; nothing is held per shard beyond the per-dataset aggregates."""
    scans = [plan] + list(overrides)
    sid_of = [p["scan_id"] for p in scans]
    confs: dict[str, tuple[dict, int]] = {}
    for i, p in enumerate(scans):
        level = p.get("override_level", "dataset") if i else "dataset"
        for ds, conf in p["datasets"].items():
            if level == "shard" and ds in confs:
                continue
            confs[ds] = (conf, i)
    shard_level = [i for i, p in enumerate(scans) if i and p.get("override_level") == "shard"]
    cover = {i: {sh["uri"]: {c[0] for c in sh["consumers"]} for sh in scans[i]["shards"]}
             for i in shard_level}
    need: dict[str, list[tuple[str, list[int]]]] = defaultdict(list)
    for ds, (conf, i) in confs.items():
        for uri in conf["shards"]:
            prio = [j for j in reversed(shard_level) if j > i and ds in cover[j].get(uri, ())] + [i]
            need[uri].append((ds, prio))
    log(f"[summarize] {len(confs)} datasets, {len(need)} physical shards, scans {sid_of}")

    def fetch(item):
        uri, wanted = item
        got: dict[int, dict | None] = {}
        out = []
        for ds, prio in wanted:
            skipped = []                       # shard-level re-scans planned but not (yet) done
            for j in prio:
                if j not in got:
                    data = read_bytes(done_marker_uri(out_root, sid_of[j], uri))
                    got[j] = json.loads(data) if data else None
                m = got[j]
                c = None if m is None else next((x for x in m["consumers"] if x["dataset_id"] == ds), None)
                if c is None:
                    skipped.append(sid_of[j])
                    continue
                out.append((ds, j, _slim_marker(m), c, skipped))
                break
            else:
                out.append((ds, None, None, None, skipped))
        return uri, out

    acc: dict[str, _DatasetAcc] = defaultdict(_DatasetAcc)
    phys = Counter()
    seen_phys: set = set()
    meta = {"index_manifest_sha256": "", "params": {}}
    t0 = time.time()
    items = list(need.items())
    done = 0
    with ThreadPoolExecutor(threads) as ex:
        for start in range(0, len(items), 4096):
            for uri, out in ex.map(fetch, items[start:start + 4096]):
                for ds, j, m, c, skipped in out:
                    if m is None:
                        acc[ds].missing += 1
                        continue
                    acc[ds].add(uri, sid_of[j], m, c)
                    if skipped:
                        acc[ds].rescan_pending += 1
                        acc[ds].rescan_pending_by_scan.update(skipped)
                    if not meta["index_manifest_sha256"] and m["index_manifest_sha256"]:
                        meta = {"index_manifest_sha256": m["index_manifest_sha256"], "params": m["params"]}
                    if (j, uri) not in seen_phys:
                        seen_phys.add((j, uri))
                        st = m["stats"]
                        for k in ("records_read", "images_decoded", "image_instances", "bytes_read",
                                  "seconds", "decode_fail", "reconnects"):
                            phys[f"{sid_of[j]}|{m['mode']}_{k}"] += st.get(k, 0)
                        phys[f"{sid_of[j]}|{m['mode']}_shards"] += 1
                done += 1
            log(f"[summarize] {done}/{len(items)} shards ({time.time() - t0:.0f}s)")
    per_ds: dict[str, dict] = {}
    strict_tasks, strict_eval = Counter(), defaultdict(set)
    strict_phys: dict[tuple[str, int], set] = defaultdict(set)     # (shard, ordinal) -> eval tasks
    for ds, (conf, i) in sorted(confs.items()):
        a = acc[ds]
        kind = "blocklists" if conf["mode"] == "full" else "sample_scan"
        layout = conf.get("layout", BL.LAYOUT_PER_DATASET) if kind == "blocklists" else BL.LAYOUT_PER_DATASET
        complete = a.missing == 0 and conf["present"]
        cross_complete = a.cross_incomplete_shards == 0
        summary = {
            "version": BL.BLOCKLIST_VERSION, "dataset_id": ds, "scan_id": sid_of[i],
            "coverage": BL.COVERAGE_FULL if kind == "blocklists" else BL.COVERAGE_SAMPLE,
            "complete": complete, "missing_shards": a.missing, "registry_hash": scans[i]["registry_hash"],
            "summarized_from_scan": sid_of[i], "shards_by_scan": dict(a.scans),
            "rescan_pending_shards": a.rescan_pending, "rescan_pending_by_scan": dict(a.rescan_pending_by_scan),
            "index_manifest_sha256": meta["index_manifest_sha256"], "params": meta["params"],
            "name_scheme": conf["name_scheme"], "task_type": conf["task_type"],
            "risky_text": conf["risky_text"], "category": conf["category"], "mode": conf["mode"],
            "layout": layout,
            # the rule this blocklist was made under (plans written before 2026-09-28 have no such keys: strict)
            "pool_policy": conf.get("pool_policy") or "strict", "pool_tasks": list(conf.get("pool_tasks") or ()),
            "totals": {k: (round(v, 1) if isinstance(v, float) else v) for k, v in a.tot.items()},
            "hits_block": [[r, t, k, n] for (r, t, k), n in sorted(a.hits_block.items())],
            "hits_report": [[r, t, k, n] for (r, t, k), n in sorted(a.hits_report.items())],
            "all_matches": [[r, t, k, n] for (r, t, k), n in sorted(a.all_matches.items())],
            "eval_items_blocking": {t: len(v) for t, v in a.eval_block.items()},
            "eval_items_report": {t: len(v) for t, v in a.eval_report.items()},
            "eval_items_blocking_ids": {t: sorted(v, key=str) for t, v in a.eval_block.items()},
            "eval_items_report_ids": {t: sorted(v, key=str) for t, v in a.eval_report.items()},
            "cross_type_image": {"records": len(a.cross_lines), "complete": cross_complete,
                                 "incomplete_shards": a.cross_incomplete_shards,
                                 "records_by_eval_task": dict(sorted(a.cross_tasks.items())),
                                 "eval_images_by_task": {t: len(v) for t, v in sorted(a.cross_eval.items())},
                                 "file": f"report_only/{ds}/{BL.CROSS_TYPE_FILE}"},
            "truncated_shards": a.truncated,
            "examples": a.examples, "shards": dict(sorted(a.shards.items())),
        }
        if layout == BL.LAYOUT_SHARED:
            group = conf["physical_group"]
            summary.update(shared_group=group, shared_dir=f"{BL.SHARED_SUBDIR}/{group}")
        per_ds[ds] = summary
        if not conf["present"]:
            continue
        write_bytes(f"{BL.dataset_dir(ds, kind, out_root)}/_summary.json",
                    json.dumps(summary, separators=(",", ":")).encode())
        if kind == "blocklists":
            lines = sorted(a.cross_lines, key=lambda x: (x[0], x[1]))
            text = "".join(json.dumps({"shard": u, "ordinal": o, "record_content_hash": h, "eval_task": t,
                                       "match_type": k, "distance": d, "eval_item": it, "tasks": ts},
                                      sort_keys=True, separators=(",", ":")) + "\n"
                           for u, o, h, t, k, d, it, ts in lines)
            write_bytes(f"{BL.dataset_dir(ds, 'report_only', out_root)}/{BL.CROSS_TYPE_FILE}",
                        text.encode("utf-8"), "application/x-ndjson")
            for u, o, _h, _t, _k, _d, _it, ts in lines:
                strict_phys[(u, o)].update(ts)
            for t, n in a.cross_tasks.items():
                strict_tasks[t] += n
            for t, v in a.cross_eval.items():
                strict_eval[t].update(v)
    sid = summary_id or plan["scan_id"]
    glob_summary = {
        "version": SCAN_VERSION, "summary_id": sid, "scan_ids": sid_of, "created_unix": int(time.time()),
        "shards_needed": len(need),
        "datasets_missing_shards": {ds: a.missing for ds, a in acc.items() if a.missing},
        "datasets_rescan_pending": {ds: a.rescan_pending for ds, a in acc.items() if a.rescan_pending},
        "physical_totals": dict(phys),
        "strict_policy": {"records_by_eval_task": dict(sorted(strict_tasks.items())),
                          "eval_images_by_task": {t: len(v) for t, v in sorted(strict_eval.items())},
                          "records": sum(len(acc[ds].cross_lines) for ds, (conf, _) in confs.items()
                                         if conf["mode"] == "full"),
                          # one physical record can feed several logical datasets (enrich families,
                          # caption pools): count it once
                          "physical_records": len(strict_phys),
                          "physical_records_by_eval_task": dict(sorted(Counter(
                              t for ts in strict_phys.values() for t in ts).items()))},
        "datasets": {ds: {k: v for k, v in sm.items() if k != "shards"} for ds, sm in per_ds.items()}}
    write_bytes(f"{out_root.rstrip('/')}/summaries/{sid}.json", json.dumps(glob_summary).encode())
    if index_mode not in ("merge", "replace"):
        raise ValueError(f"index_mode {index_mode!r}")
    now = int(time.time())
    entries = {ds: {"dir": ("blocklists/" if sm["coverage"] == BL.COVERAGE_FULL else "sample_scan/") + ds,
                    "coverage": sm["coverage"], "complete": sm["complete"],
                    "layout": sm["layout"], "records": sm["totals"].get("records", 0),
                    "blocked": sm["totals"].get("blocked", 0),
                    "rescan_pending_shards": sm["rescan_pending_shards"],
                    "cross_type_image_records": sm["cross_type_image"]["records"],
                    "cross_type_image_complete": sm["cross_type_image"]["complete"],
                    "summary_id": sid}
               for ds, sm in per_ds.items() if confs[ds][0]["present"]}
    index_uri = f"{out_root.rstrip('/')}/blocklists/_index.json"
    datasets, history = {}, []
    old = read_bytes(index_uri) if index_mode == "merge" else None
    if old:
        prev = json.loads(old)
        datasets = dict(prev.get("datasets", {}))
        history = list(prev.get("summaries") or [{"summary_id": prev.get("summary_id"),
                                                   "scan_ids": prev.get("scan_ids"),
                                                   "created_unix": prev.get("created_unix"),
                                                   "datasets": len(datasets)}])
    datasets.update(entries)
    history.append({"summary_id": sid, "scan_ids": sid_of, "created_unix": now, "datasets": len(entries),
                    "index_mode": index_mode})
    index = {"version": BL.BLOCKLIST_VERSION, "summary_id": sid, "scan_ids": sid_of, "created_unix": now,
             "summaries": history, "datasets": dict(sorted(datasets.items()))}
    write_bytes(index_uri, json.dumps(index, indent=1).encode())
    return glob_summary


# ----------------------------------------------------------------------------- calibrate
def _transform(data: bytes, name: str, rng: random.Random) -> bytes:
    from PIL import Image, ImageEnhance
    im = Image.open(io.BytesIO(data))
    im = im.convert("RGB")
    w, h = im.size

    def jpg(img, q=90, mode=None):
        buf = io.BytesIO()
        (img.convert(mode) if mode else img).save(buf, "JPEG", quality=q)
        return buf.getvalue()

    if name == "png_lossless":
        buf = io.BytesIO()
        im.save(buf, "PNG")
        return buf.getvalue()
    if name.startswith("jpeg_q"):
        return jpg(im, int(name[6:]))
    if name.startswith("resize_"):
        parts = name.split("_")
        f = float(parts[1])
        q = int(parts[2][1:]) if len(parts) > 2 else 90
        return jpg(im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS), q)
    if name.startswith("crop_"):
        frac = float(name.split("_")[1].rstrip("pct")) / 100.0
        dx, dy = frac * w, frac * h
        lx, ty = rng.random() * dx, rng.random() * dy
        box = (round(lx), round(ty), round(w - (dx - lx)), round(h - (dy - ty)))
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            box = (0, 0, w, h)
        return jpg(im.crop(box))
    if name == "gray":
        return jpg(im.convert("L").convert("RGB"))
    if name == "saturation_0.5":
        return jpg(ImageEnhance.Color(im).enhance(0.5))
    if name == "cmyk":
        return jpg(im, 90, mode="CMYK")
    raise ValueError(name)


CALIB_TRANSFORMS = ("png_lossless", "jpeg_q95", "jpeg_q75", "jpeg_q50", "resize_0.5",
                    "resize_0.75", "resize_1.5", "resize_2.0", "resize_0.5_q50", "crop_2pct",
                    "crop_5pct", "gray", "saturation_0.5", "cmyk")


_CAL_INDEX: IX.EvalIndex | None = None          # set before forking calibration workers


def _cal_pos_worker(args):
    """Transform one eval image every way and run the production matcher on each copy."""
    root, path, e = args
    idx = _CAL_INDEX
    rng = random.Random(hashlib.blake2b(path.encode(), digest_size=8).digest())
    with open(os.path.join(root, path), "rb") as fh:
        data = fh.read()
    try:
        from PIL import Image
        w, h = Image.open(io.BytesIO(data)).size
    except Exception:                               # noqa: BLE001
        w = h = 0
    out = []
    for t in CALIB_TRANSFORMS:
        if t.startswith("resize_") and w * h * float(t.split("_")[1]) ** 2 > 16_000_000:
            continue
        try:
            td = _transform(data, t, rng)
        except Exception:                           # noqa: BLE001
            continue
        sig = H.image_signature(td)
        if not sig.ok:
            out.append((t, {"decode_fail": True}))
            continue
        ms = idx.match_images(H.sigs_to_arrays([sig]), image_bytes=[td], return_rejected=True)
        own = [m for m in ms if m.eval_idx == e]
        rec = {"found": any(m.verified for m in own), "candidate": bool(own),
               "kinds": sorted({m.kind for m in own}),
               "verified_kinds": sorted({m.kind for m in own if m.verified}),
               "other_verified": len({m.eval_idx for m in ms if m.verified and m.eval_idx != e})}
        if own:
            m0 = max(own, key=lambda m: (m.verified, m.hr_corr))
            rec.update(corr32=m0.corr, hr_frac=m0.hr_frac, hr_corr=m0.hr_corr, how=m0.hr_how)
        out.append((t, rec))
    return path, e, out


def _cal_neg_worker(args):
    fam, datas = args
    idx = _CAL_INDEX
    sigs = [H.image_signature(d) for d in datas]
    arr = H.sigs_to_arrays(sigs)
    ms = idx.match_images(arr, image_bytes=datas, return_rejected=True)
    per: dict[int, list] = defaultdict(list)
    for m in ms:
        per[m.row].append(m)
    res = []
    for i, s_ in enumerate(sigs):
        cands = per.get(i, [])
        thumb = b""
        if any(m.verified and m.kind != "sha256" for m in cands):
            try:
                from PIL import Image
                im = Image.open(io.BytesIO(datas[i]))
                if im.format == "JPEG":
                    im.draft("RGB", (256, 256))
                im = im.convert("RGB")
                im.thumbnail((128, 128))
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=85)
                thumb = buf.getvalue()
            except Exception:                       # noqa: BLE001
                pass
        res.append({"sha256": s_.sha256.hex(), "ok": s_.ok,
                    "flat": bool(s_.ok and s_.std < idx.params.min_std), "thumb": thumb,
                    "cands": [(m.eval_idx, m.kind, int(m.distance), m.corr, m.hr_frac, m.hr_corr,
                               m.hr_how, m.verified) for m in cands]})
    return fam, res


def _contact_sheets(pairs: list[dict], image_root: str, out_prefix: str, *, per_sheet: int = 60,
                    eval_thumb=None, log=print) -> list[str]:
    """Render (train | eval) thumbnail pairs with labels; returns uploaded sheet uris.
    ``eval_thumb(eval_item) -> PIL image | None`` replaces reading ``image_root/<eval_item>``
    (e.g. grayscale thumbnails from the index when the eval image tree is not available)."""
    from PIL import Image, ImageDraw
    cols, cell_w, cell_h = 5, 276, 162
    uris = []
    for sh in range(0, len(pairs), per_sheet):
        chunk = pairs[sh:sh + per_sheet]
        rows = math.ceil(len(chunk) / cols)
        sheet = Image.new("RGB", (cols * cell_w, rows * cell_h), (255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        for i, pr in enumerate(chunk):
            x0, y0 = (i % cols) * cell_w, (i // cols) * cell_h
            try:
                a = Image.open(io.BytesIO(pr["train_thumb"])).convert("RGB")
            except Exception:                       # noqa: BLE001
                a = Image.new("RGB", (128, 128), (255, 0, 0))
            try:
                if eval_thumb is not None:
                    b = eval_thumb(pr["eval"])
                    if b is None:
                        raise FileNotFoundError(pr["eval"])
                else:
                    b = Image.open(os.path.join(image_root, pr["eval"]))
                    if b.format == "JPEG":
                        b.draft("RGB", (256, 256))
                b = b.convert("RGB")
                b.thumbnail((128, 128))
            except Exception:                       # noqa: BLE001
                b = Image.new("RGB", (128, 128), (255, 0, 0))
            sheet.paste(a, (x0 + 4, y0 + 2))
            sheet.paste(b, (x0 + 140, y0 + 2))
            draw.text((x0 + 4, y0 + 132), f"#{pr['id']} {pr['kind'][:2]}{pr['distance']} c{pr['corr32']:.2f} "
                                          f"f{pr['hr_frac']:.3f} r{pr['hr_corr']:.2f}", fill=(0, 0, 0))
            draw.text((x0 + 4, y0 + 146), f"{pr['family'][:13]}|{pr['eval'].split('/')[0][:13]} {pr['how'][:12]}",
                      fill=(0, 0, 160))
        buf = io.BytesIO()
        sheet.save(buf, "PNG")
        uri = f"{out_prefix}_sheet{sh // per_sheet:02d}.png"
        write_bytes(uri, buf.getvalue(), "image/png")
        uris.append(uri)
    log(f"[calibrate] wrote {len(uris)} contact sheets")
    return uris


def calibrate(index: IX.EvalIndex, image_root: str, train_sources: Sequence[tuple[str, str, int]],
              out_path: str, *, n_eval: int = 3000, procs: int = 48, max_sheet_pairs: int = 300,
              log=print) -> dict:
    """Calibrate the production matcher (``EvalIndex.match_images`` with pixel verification).

    Positives: ``n_eval`` eval images stratified over the 36 tasks x ``CALIB_TRANSFORMS``; a copy
    is FOUND when its own original is a verified match. Negatives: unrelated training images
    (``train_sources``); every verified non-sha256 match that is not trivially identical is put
    on a contact sheet for visual labeling (the verdicts are recorded in the report), and
    candidate counts before verification give the hash-only false-positive rates."""
    import multiprocessing as mp
    global _CAL_INDEX
    _CAL_INDEX = index
    t0 = time.time()
    res: dict = {"version": SCAN_VERSION + "/calib_v3", "params": asdict(index.params),
                 "index_counts": index.manifest["counts"], "transforms": list(CALIB_TRANSFORMS)}
    ok = [i for i in range(index.n_images) if index.ok[i]]
    ok.sort(key=lambda i: hashlib.blake2b(index.paths[i].encode(), digest_size=8).digest())
    per_task = defaultdict(list)
    for i in ok:
        per_task[int(index.task[i])].append(i)
    quota = max(1, n_eval // len(per_task))
    chosen = [i for lst in per_task.values() for i in lst[:quota]][:n_eval]
    agg = defaultdict(Counter)
    by_task = defaultdict(Counter)
    metr = defaultdict(list)
    with mp.get_context("fork").Pool(procs) as pool:
        for path, e, outs in pool.imap_unordered(_cal_pos_worker,
                                                 [(image_root, index.paths[i], i) for i in chosen],
                                                 chunksize=2):
            task = index.task_name(e)
            for t, rec in outs:
                c = agg[t]
                if rec.get("decode_fail"):
                    c["decode_fail"] += 1
                    continue
                c["n"] += 1
                c["found"] += int(rec["found"])
                c["candidate"] += int(rec["candidate"])
                for k in rec["kinds"]:
                    c[f"cand_{k}"] += 1
                for k in rec["verified_kinds"]:
                    c[f"verified_{k}"] += 1
                if rec.get("how"):
                    c[f"how_{rec['how'].split('@')[0]}"] += int(rec["found"])
                by_task[(t, task)]["n"] += 1
                by_task[(t, task)]["found"] += int(rec["found"])
                if rec["candidate"] and rec.get("hr_frac", -1) >= 0:
                    metr[t].append((rec["hr_frac"], rec["hr_corr"], rec["found"]))
    log(f"[calibrate] positives done ({time.time() - t0:.0f}s)")
    res["positives"] = {
        t: {**{k: v for k, v in c.items()}, "recall": c["found"] / max(1, c["n"]),
            "candidate_recall": c["candidate"] / max(1, c["n"]),
            "hr_frac_pct": {q: float(np.percentile([m[0] for m in metr[t]], q)) for q in (50, 90, 95, 99)}
            if metr[t] else {},
            "hr_corr_pct": {q: float(np.percentile([m[1] for m in metr[t]], q)) for q in (1, 5, 10, 50)}
            if metr[t] else {}}
        for t, c in agg.items()}
    res["positives_by_task"] = {f"{t}|{task}": c["found"] / max(1, c["n"]) for (t, task), c in sorted(by_task.items())}

    # ---- negatives
    raw: dict[str, list[bytes]] = defaultdict(list)
    seen_all: set[bytes] = set()
    for fam, uri, max_imgs in train_sources:
        taken = 0
        stream = open_stream(uri)
        try:
            for payload in tp.iter_tfrecord(stream, verify="length"):
                imgs, _, _ = extract_fields(tp.parse_example(payload))
                for _, v in imgs:
                    sha = hashlib.sha256(v).digest()
                    if sha in seen_all:
                        continue
                    seen_all.add(sha)
                    raw[fam].append(v)
                    taken += 1
                if taken >= max_imgs:
                    break
        except Exception as ex:                     # noqa: BLE001
            log(f"[calibrate] source failed {uri}: {ex}")
        finally:
            stream.close()
    log(f"[calibrate] negatives read: { {f: len(v) for f, v in raw.items()} } ({time.time() - t0:.0f}s)")
    work = [(fam, datas[i:i + 32]) for fam, datas in raw.items() for i in range(0, len(datas), 32)]
    fams: dict[str, Counter] = defaultdict(Counter)
    sheet_pairs, trivial = [], []
    curve_imgs: dict[str, set] = defaultdict(set)
    with mp.get_context("fork").Pool(procs) as pool:
        for fam, recs in pool.imap_unordered(_cal_neg_worker, work, chunksize=1):
            c = fams[fam]
            for rec in recs:
                c["images"] += 1
                c["decode_fail"] += int(not rec["ok"])
                c["flat"] += int(rec["flat"])
                cands = rec["cands"]
                if not cands:
                    continue
                kinds = {k for _, k, _, _, _, _, _, _ in cands}
                for k in kinds:
                    c[f"candidate_images_{k}"] += 1
                c["candidate_images"] += 1
                if any(cc >= index.params.prefilter_corr32 for _, k, _, cc, _, _, _, _ in cands if k != "sha256"):
                    c["prefiltered_images"] += 1
                ver = [x for x in cands if x[7]]
                if ver:
                    c["verified_images"] += 1
                    if any(k == "sha256" for _, k, _, _, _, _, _, _ in ver):
                        c["verified_sha256_images"] += 1
                for mf in (0.005, 0.01, 0.02, 0.05):
                    for mc in (0.85, 0.90, 0.95):
                        if any(k == "sha256" or (f >= 0 and f <= mf and r >= mc) for _, k, _, _, f, r, _, _ in cands):
                            curve_imgs[f"f{mf}_c{mc}"].add((fam, rec["sha256"]))
                nontriv = [x for x in ver if x[1] != "sha256" and (x[3] < 0.995 or x[6] != "identity")]
                triv = [x for x in ver if x[1] != "sha256" and not (x[3] < 0.995 or x[6] != "identity")]
                for x, bucket in ((nontriv[0] if nontriv else None, sheet_pairs), (triv[0] if triv else None, trivial)):
                    if x is None:
                        continue
                    e, k, dist, cc, f, r, how, _ = x
                    bucket.append({"family": fam, "train_sha256": rec["sha256"], "eval": index.paths[e],
                                   "kind": k, "distance": dist, "corr32": cc, "hr_frac": f, "hr_corr": r,
                                   "how": how, "train_thumb": rec["thumb"]})
            log(f"[calibrate] {fam} +{len(recs)} ({time.time() - t0:.0f}s)")
    res["negatives"] = {"families": {f: dict(c) for f, c in fams.items()},
                        "total_images": int(sum(c["images"] for c in fams.values())),
                        "curve_matched_images": {k: len(v) for k, v in sorted(curve_imgs.items())}}
    rng = random.Random(0)
    spot = rng.sample(trivial, min(40, len(trivial)))
    pairs = sheet_pairs[:max_sheet_pairs] + spot
    for i, pr in enumerate(pairs):
        pr["id"] = i
        pr["spot_check"] = i >= min(len(sheet_pairs), max_sheet_pairs)
    res["negatives"]["sheet_pairs"] = [{k: v for k, v in p_.items() if k != "train_thumb"} for p_ in pairs]
    res["negatives"]["n_nontrivial_verified"] = len(sheet_pairs)
    res["negatives"]["n_trivial_verified"] = len(trivial)
    base = out_path[:-5] if out_path.endswith(".json") else out_path
    res["contact_sheets"] = _contact_sheets(pairs, image_root, base, log=log)
    res["seconds"] = round(time.time() - t0, 1)
    write_bytes(out_path, json.dumps(res, indent=1, default=str).encode())
    log(f"[calibrate] done ({res['seconds']}s)")
    return res


# ----------------------------------------------------------------------------- audit
def _field_value(ex: dict, field: str):
    """Raw value of a blocklist ``field`` (``key``, ``key[i]``, ``key#j``, ``key[i]#j``)."""
    base = _base_field(field)
    kind, vals = ex.get(base, (None, []))
    i = 0
    m = re.search(r"\[(\d+)\]", field)
    if m:
        i = int(m.group(1))
    if i >= len(vals):
        return None
    v = vals[i]
    m = re.search(r"#(\d+)$", field)
    if m:
        try:
            return v.decode("utf-8").split("\x1f")[int(m.group(1))]
        except (UnicodeDecodeError, IndexError):
            return None
    return v


def audit(index: IX.EvalIndex, image_root: str, datasets: Sequence[str], out_prefix: str, *,
          root: str = ROOT, per_dataset: int = 12, seed: int = 0, rules: Sequence[str] | None = None,
          max_ordinal: int | None = None, eval_thumb=None, threads: int = 32, log=print) -> dict:
    """Sample blocked entries per dataset, fetch the training record by ordinal, and render
    (training image | eval image) sheets; text matches are listed side by side.

    ``rules`` keeps only entries of those rules; ``max_ordinal`` keeps only records near the start
    of their shard (records are streamed from the shard start, so this bounds the bytes read when
    auditing remotely); ``eval_thumb`` see ``_contact_sheets``. ``index`` only needs
    ``raw_examples`` (eval texts of text matches)."""
    rng = random.Random(seed)
    pairs, texts = [], []

    def read_text(uri: str) -> str | None:
        data = read_bytes(uri)
        return None if data is None else data.decode("utf-8")

    for ds in datasets:
        bl = None
        for kind in ("blocklists", "sample_scan"):
            try:
                bl = BL.DatasetBlocklist(ds, root, kind=kind, read_text=read_text)
                break
            except BL.BlocklistError:
                continue
        if bl is None:
            continue
        # sample shards first (web-scale datasets have blocked records in thousands of shards),
        # then records; works for the per-dataset and the shared layout alike
        with_blocked = sorted(u for u, info in bl.shards.items() if int(info.get("blocked", 0)))
        rng.shuffle(with_blocked)
        n_blocked = sum(int(bl.shards[u]["blocked"]) for u in with_blocked)
        take = max(1, -(-per_dataset // max(1, len(with_blocked))))
        chosen = []

        def eligible(uri):
            return uri, sorted((e for e in bl.blocked(uri).values()
                                if (rules is None or e["rule"] in rules)
                                and (max_ordinal is None or e["ordinal"] <= max_ordinal)),
                               key=lambda e: e["ordinal"])

        # blocklist files are read in parallel batches (thousands of small objects when few entries
        # qualify); results are consumed in the shuffled order, so the sample stays seed-determined
        with ThreadPoolExecutor(threads) as ex:
            for start in range(0, len(with_blocked), 4 * threads):
                for uri, es in ex.map(eligible, with_blocked[start:start + 4 * threads]):
                    if len(chosen) >= per_dataset:
                        break
                    rng.shuffle(es)
                    chosen.extend((uri, e) for e in es[:take])
                if len(chosen) >= per_dataset:
                    break
        chosen = chosen[:per_dataset]
        by_shard = defaultdict(list)
        for uri, e in chosen:
            by_shard[uri].append(e)
        for uri, es in by_shard.items():
            need = {e["ordinal"]: e for e in es}
            last = max(need)
            st = open_stream(uri)
            try:
                for o, payload in enumerate(tp.iter_tfrecord(st, verify="length")):
                    if o in need:
                        e = need[o]
                        ex = tp.parse_example(payload)
                        val = _field_value(ex, e["field"])
                        rec = {"dataset": ds, "shard": uri, **e,
                               "hash_ok": BL.record_content_hash(payload) == e["record_content_hash"]}
                        if e["match_type"].startswith("text"):
                            tid = int(str(e["eval_item"]).split(":")[1])
                            if isinstance(val, (bytes, bytearray)):
                                val = bytes(val).decode("utf-8", "replace")
                            texts.append({**rec, "train_text": str(val if val is not None else "")[:300],
                                          "eval_text": index.raw_examples[tid][:300]})
                        else:
                            thumb = b""
                            if isinstance(val, (bytes, bytearray)):
                                try:
                                    from PIL import Image
                                    im = Image.open(io.BytesIO(val)).convert("RGB")
                                    im.thumbnail((128, 128))
                                    buf = io.BytesIO()
                                    im.save(buf, "JPEG", quality=85)
                                    thumb = buf.getvalue()
                                except Exception:   # noqa: BLE001
                                    pass
                            pairs.append({**rec, "train_thumb": thumb, "eval": e["eval_item"],
                                          "family": ds.split("/")[-1], "kind": e["match_type"],
                                          "corr32": 1.0, "hr_frac": 0.0, "hr_corr": 1.0,
                                          "how": e["rule"]})
                    if o >= last:
                        break
            finally:
                st.close()
        log(f"[audit] {ds}: {len(chosen)} of {n_blocked} blocked entries ({len(with_blocked)} shards)")
    for i, pr in enumerate(pairs):
        pr["id"] = i
    sheets = _contact_sheets(pairs, image_root, out_prefix, eval_thumb=eval_thumb, log=log) if pairs else []
    res = {"pairs": [{k: v for k, v in p_.items() if k != "train_thumb"} for p_ in pairs],
           "texts": texts, "sheets": sheets,
           "hash_mismatches": sum(1 for x in pairs + texts if not x["hash_ok"])}
    write_bytes(f"{out_prefix}.json", json.dumps(res, indent=1, default=str).encode())
    return res


# ----------------------------------------------------------------------------- report tables
CAPTION_POOLS = ("recap/dc1b_raw", "recap/dc1b_dense", "recap/dc1b_short", "dfn/raw", "dfn/dense",
                 "penguin/dense")
HIGH_RISK_PAIRS = (
    ("cauldron/lov vs Doc/Info/Chart/SciQA/V7W",
     ("ext/cauldron_vqav2", "ext/cauldron_dvqa", "ext/cauldron_st_vqa", "ext/lov_tqa", "ext/llavanext_vqa"),
     ("DocVQA", "InfographicsVQA", "ChartQA", "ScienceQA", "Visual7W")),
    ("llava COCO regions vs RefCOCO/RefCOCO-M/V7W-P/MSCOCO",
     ("grd/refexp_crop", "grd/refexp_matching", "src/grounding_llava", "mmeb/MSCOCO_grd",
      "ext/llavanext_vqa"),
     ("RefCOCO", "RefCOCO-Matching", "Visual7W-Pointing", "MSCOCO")),
    ("nemotron OpenImages crops vs grounding tasks", ("grd/oi_crop", "src/grounding_nemotron"),
     ("RefCOCO", "RefCOCO-Matching", "Visual7W-Pointing", "MSCOCO")),
    ("IN-21K vs ImageNet-1K/A/R/ObjectNet", ("cls/imagenet21k", "mmeb/ImageNet-1K"),
     ("ImageNet-1K", "ImageNet-A", "ImageNet-R", "ObjectNet")),
    ("NQ vs Wiki-SS-NQ", ("text/nq", "text/paq", "text/hotpotqa", "text/gooaq", "text/msmarco_passage",
                          "text/msmarco_v21"), ("Wiki-SS-NQ",)),
    ("edit vs CIRR/FashionIQ/NIGHTS", tuple(f"edit/{x}" for x in EDIT_SOURCES) + ("mmeb/CIRR", "mmeb/NIGHTS"),
     ("CIRR", "FashionIQ", "NIGHTS")),
    ("enrich/DataComp vs VisualNews/EDIS/OVEN/WebQA/N24News",
     ("enrich/cap_web", "enrich/cap_dense", "enrich/ret", "gen/vqa", "gen/cls_attr", "gen/ocr_count_spatial"),
     ("VisualNews_t2i", "VisualNews_i2t", "EDIS", "OVEN", "WebQA", "N24News")),
    ("caption pools (Recap-DC1B, DFN, Penguin) vs news/wiki/COCO tasks", CAPTION_POOLS,
     ("VisualNews_t2i", "VisualNews_i2t", "EDIS", "OVEN", "WebQA", "N24News", "MSCOCO_t2i", "MSCOCO_i2t")),
)


def _wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def _full_row(name: str, d: dict) -> str:
    t = d["totals"]
    by_rule, by_task = Counter(), Counter()
    for r, task, k, n in d["hits_block"]:
        by_rule[r] += n
        by_task[task] += n
    top = ", ".join(f"{task} {n:,}" for task, n in by_task.most_common(3))
    pct = 100.0 * t.get("blocked", 0) / max(1, t.get("records", 0))
    x = d.get("cross_type_image", {})
    return (f"| `{name}` | {d['task_type']} | {t.get('records', 0):,} | {t.get('blocked', 0):,} | {pct:.3f} | "
            f"{by_rule['image_text']:,} | {by_rule['same_type_image']:,} | {by_rule['text']:,} | "
            f"{x.get('records', 0):,} | {top} |")


def report_tables(summary: dict, manifest: dict, registry_rows: dict[str, int],
                  prior: dict | None = None) -> str:
    """Markdown tables for the contamination report from summaries/<id>.json.
    ``prior``: an earlier global summary with 1% sample results to compare against."""
    ds = summary["datasets"]
    out = []
    head = ("| dataset | type | records | blocked | % | image_text | same_type_image | text | "
            "cross-type image (report-only) | top eval tasks (blocked) |")
    rule = "|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    # A. full scans (registry datasets + extras), B. caption pools
    for title, names in (("A", [n for n in sorted(ds) if n not in CAPTION_POOLS]),
                         ("B", [n for n in CAPTION_POOLS if n in ds])):
        rows = [n for n in names if ds[n]["coverage"] == BL.COVERAGE_FULL and ds[n]["totals"].get("records")]
        if not rows:
            continue
        out += [f"<!-- table {title} -->", head, rule] + [_full_row(n, ds[n]) for n in rows] + [""]
    # C. 1% sample estimate vs full result
    if prior:
        out.append("| dataset | 1% sample: records | 1% sample: blocked rate | full: records | full: blocked | "
                   "full: blocked rate | sample rate within 95% CI of full? |")
        out.append("|---|---:|---:|---:|---:|---:|---|")
        for name in sorted(prior["datasets"]):
            pd = prior["datasets"][name]
            fd = ds.get(name)
            if pd.get("coverage") != BL.COVERAGE_SAMPLE or not fd or fd["coverage"] != BL.COVERAGE_FULL:
                continue
            pr, pb = pd["totals"].get("records", 0), pd["totals"].get("blocked", 0)
            fr, fb = fd["totals"].get("records", 0), fd["totals"].get("blocked", 0)
            lo, hi = _wilson(pb, pr)
            rate = fb / max(1, fr)
            out.append(f"| `{name}` | {pr:,} | {pb / max(1, pr):.2e} | {fr:,} | {fb:,} | {rate:.2e} | "
                       f"{'yes' if lo <= rate <= hi else 'no'} [{lo:.1e}, {hi:.1e}] |")
        out.append("")
    # D. eval-side coverage (full scans, blocking matches)
    union: dict[str, set] = defaultdict(set)
    contrib: dict[str, Counter] = defaultdict(Counter)
    xunion: dict[str, set] = defaultdict(set)
    for name, d in ds.items():
        if d["coverage"] != BL.COVERAGE_FULL:
            continue
        for task, ids in d.get("eval_items_blocking_ids", {}).items():
            union[task].update(ids)
            contrib[task][name] += len(ids)
    out.append("| eval task | eval images | eval texts | eval items hit by a blocking match | top datasets (items) |")
    out.append("|---|---:|---:|---:|---|")
    for task in IX.EVAL_TASKS:
        m = manifest["tasks"][task]
        u = union.get(task, set())
        n_img = sum(1 for x in u if isinstance(x, int))
        n_txt = len(u) - n_img
        top = ", ".join(f"`{k}` {v}" for k, v in contrib[task].most_common(3))
        out.append(f"| {task} | {m['images']:,} | {m['texts']:,} | {n_img:,} img / {n_txt:,} text | {top} |")
    out.append("")
    # E. strict policy (cross-type image reuse), per eval task
    sp = summary.get("strict_policy", {})
    per_task_ds: dict[str, Counter] = defaultdict(Counter)
    for name, d in ds.items():
        if d["coverage"] != BL.COVERAGE_FULL:
            continue
        for task, n in d.get("cross_type_image", {}).get("records_by_eval_task", {}).items():
            per_task_ds[task][name] += n
    out.append("| eval task | dataset records reusing its images cross-type (not blocked) | distinct physical records | "
               "distinct eval images reused | top datasets (records) |")
    out.append("|---|---:|---:|---:|---|")
    phys_by_task = sp.get("physical_records_by_eval_task", {})
    for task in IX.EVAL_TASKS:
        n = sp.get("records_by_eval_task", {}).get(task, 0)
        if not n:
            continue
        top = ", ".join(f"`{k}` {v:,}" for k, v in per_task_ds[task].most_common(3))
        out.append(f"| {task} | {n:,} | {phys_by_task.get(task, 0):,} | "
                   f"{sp.get('eval_images_by_task', {}).get(task, 0):,} | {top} |")
    out.append(f"| **all tasks (distinct records)** | **{sp.get('records', 0):,}** | "
               f"**{sp.get('physical_records', 0):,}** | | |")
    out.append("")
    # F. high-risk pairs
    out.append("| high-risk pair | training datasets (records scanned) | blocked records by eval task | cross-type image records by eval task |")
    out.append("|---|---|---|---|")
    for title, dsets, tasks in HIGH_RISK_PAIRS:
        rec, blk, rep = 0, Counter(), Counter()
        scanned = []
        for name in dsets:
            d = ds.get(name)
            if not d:
                continue
            rec += d["totals"].get("records", 0)
            scanned.append(name)
            for r, task, k, n in d["hits_block"]:
                if task in tasks:
                    blk[task] += n
            for task, n in d.get("cross_type_image", {}).get("records_by_eval_task", {}).items():
                if task in tasks:
                    rep[task] += n
        out.append(f"| {title} | {len(scanned)} datasets, {rec:,} records | "
                   f"{', '.join(f'{t} {n:,}' for t, n in blk.most_common()) or '0'} | "
                   f"{', '.join(f'{t} {n:,}' for t, n in rep.most_common()) or '0'} |")
    return "\n".join(out)


# ----------------------------------------------------------------------------- CLI
S2 = f"{B}/OpenEmbed-Stage2-Data"
DEFAULT_CALIB_SOURCES = (          # (family, shard uri, max unique images from that shard)
    *(("enrich_datacomp", f"{B}/stage0/enrich_train/shards/{sid}.tfrecord", 2500)
      for sid in ("000004", "000006", "000007")),
    ("penguin_datacomp_coyo", f"{S2}/stage2_v1_tfrecord_penguin/part-00000.tfrecord", 2500),
    ("vqa_generated", f"{V3}/vqa_generated/part-100000.tfrecord", 2500),
    ("edit_omniedit", f"{B}/edit_cand/omniedit/omniedit-s00-00000.tfrecord", 1500),
    ("edit_dressed", f"{B}/edit_cand/dressed/dressed-s00-00000.tfrecord", 1500),
    ("edit_anyedit", f"{B}/edit_cand/anyedit/anyedit-s00-00000.tfrecord", 1000),
    ("edit_scaleedit", f"{B}/edit_cand/scaleedit/scaleedit-s00-00000.tfrecord", 1000),
    *(("docbank_pages", f"{B}/stage0/topup/docbank_pages/docbank_pages-docbank_0_{i:05d}.tfrecord", 600)
      for i in range(2)),
    ("docbank_spans", f"{V3}/document/part-h000-00000.tfrecord", 600),
    *(("docmatix", f"{B}/data/docmatix_data/part-{i:05d}.tfrecord", 600) for i in range(2)),
    ("colpali", f"{B}/data/colpali_data/part-00000.tfrecord", 800),
    ("docvqa_train", f"{S2}/mmeb_train_tfrecords_hn/DocVQA/part-00000.tfrecord", 800),
    ("chartqa_train", f"{S2}/mmeb_train_tfrecords_hn/ChartQA/part-00000.tfrecord", 1000),
    ("cauldron_dvqa", f"{S2}/vqa_tfrecords/cauldron_dvqa/part-00006.tfrecord", 1000),
    *(("imagenet21k", f"{V3}/classify_imagenet21k/part-h000-{i:05d}.tfrecord", 300) for i in range(5)),
    *(("places365", f"{V3}/classify_places365/part-h000-{i:05d}.tfrecord", 300) for i in range(5)),
    ("n24news_train", f"{S2}/mmeb_train_tfrecords_hn/N24News/part-00000.tfrecord", 1500),
    ("visualnews_train", f"{S2}/mmeb_train_tfrecords_hn/VisualNews_i2t/part-00000.tfrecord", 1500),
    ("mscoco_train", f"{S2}/mmeb_train_tfrecords_hn/MSCOCO_i2t/part-00000.tfrecord", 1500),
    ("cauldron_vqav2", f"{S2}/vqa_tfrecords/cauldron_vqav2/part-00000.tfrecord", 1500),
    ("cauldron_st_vqa", f"{S2}/vqa_tfrecords/cauldron_st_vqa/part-00000.tfrecord", 800),
    ("grounding_llava", f"{V3}/grounding_llava/part-h000-00000.tfrecord", 800),
    ("cirr_train", f"{S2}/mmeb_train_cand_tfrecords/CIRR/part-00000.tfrecord", 1000),
)


def main(argv: list[str] | None = None) -> int:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    ap = argparse.ArgumentParser(description="contamination scan")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--scan-id", required=True)
    p.add_argument("--nslots", type=int, required=True)
    p.add_argument("--out-root", default=ROOT)
    p.add_argument("--registry", default="configs/openembed/stage1_registry.py")
    p.add_argument("--only", nargs="*", default=())
    p.add_argument("--force-mode", choices=("full", "sample"), default=None)
    p.add_argument("--limit-shards", type=int, default=0)
    p.add_argument("--include-disabled", action="store_true")
    p.add_argument("--shared-layout", action="store_true")
    p.add_argument("--shards", nargs="*", default=(), metavar="DATASET_ID=URI",
                   help="explicit shard list per dataset: .txt manifest of shard uris, glob or directory")
    p.add_argument("--new-dataset", nargs="*", default=(), metavar="DATASET_ID=JSON",
                   help='dataset not in the registry, e.g. \'x/y={"category": "t2t"}\' (needs --shards)')
    p.add_argument("--pool-policy", nargs="*", default=(), metavar="DATASET_ID=POLICY:TASK[,TASK]",
                   help="shared candidate pool policy of a training split, e.g. mmeb/OVEN=eval_answers:OVEN "
                        "(policies: strict, eval_answers, eval_queries; see the module docstring)")
    p.add_argument("--overwrite-plan", action="store_true", help="replace an existing plans/<scan_id>")
    p.add_argument("--replace-existing", action="store_true",
                   help="allow planning datasets that already have blocklists/<id>/_summary.json")
    p.add_argument("--local-copy", default="")
    rb = sub.add_parser("recheck-bm", help="dry run of the 'BM' extraction fix (see recheck_bm_slot)")
    rb.add_argument("--plan-prefix", required=True)
    rb.add_argument("--slots", required=True)
    rb.add_argument("--index", required=True)
    rb.add_argument("--image-root", required=True)
    rb.add_argument("--out-root", default=ROOT)
    r = sub.add_parser("run")
    r.add_argument("--plan", default="", help="one slot plan file (with --slot)")
    r.add_argument("--slot", type=int, default=-1)
    r.add_argument("--plan-prefix", default="", help="gs://.../plans/<scan_id>/slot- (with --slots)")
    r.add_argument("--slots", default="", help="comma-separated slot ids run sequentially")
    r.add_argument("--index", required=True)
    r.add_argument("--image-root", required=True, help="extracted MMEB image tree (stage 2)")
    r.add_argument("--out-root", default=ROOT)
    s = sub.add_parser("summarize")
    s.add_argument("--plan", required=True)
    s.add_argument("--override", nargs="*", default=(), help="follow-up scan plans, in order")
    s.add_argument("--summary-id", default=None)
    s.add_argument("--threads", type=int, default=64)
    s.add_argument("--index-mode", choices=("merge", "replace"), default="merge",
                   help="merge: update only these datasets in blocklists/_index.json")
    s.add_argument("--overwrite-summary", action="store_true", help="replace an existing summaries/<id>.json")
    s.add_argument("--out-root", default=ROOT)
    au = sub.add_parser("audit")
    au.add_argument("--index", required=True)
    au.add_argument("--image-root", required=True)
    au.add_argument("--datasets", nargs="+", required=True)
    au.add_argument("--out-prefix", required=True)
    au.add_argument("--per-dataset", type=int, default=12)
    au.add_argument("--rules", nargs="*", default=None, help="only entries of these rules")
    au.add_argument("--max-ordinal", type=int, default=None,
                    help="only records with ordinal <= N (bounds bytes streamed per shard)")
    au.add_argument("--out-root", default=ROOT)
    rp = sub.add_parser("report")
    rp.add_argument("--summary", required=True)
    rp.add_argument("--index", required=True)
    rp.add_argument("--registry", default="configs/openembed/stage1_registry.py")
    rp.add_argument("--prior", default="", help="earlier global summary with 1%% sample results")
    rp.add_argument("--out", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--index", required=True)
    c.add_argument("--image-root", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--n-eval", type=int, default=3000)
    c.add_argument("--procs", type=int, default=48)
    c.add_argument("--max-sheet-pairs", type=int, default=300)
    args = ap.parse_args(argv)

    if args.cmd == "plan":
        def pairs(items, what):
            out = {}
            for it in items:
                k, eq, v = it.partition("=")
                if not eq or not k or not v:
                    raise SystemExit(f"{what}: expected DATASET_ID=VALUE, got {it!r}")
                out[k] = v
            return out
        shard_sources = pairs(args.shards, "--shards")
        try:
            new_datasets = {k: json.loads(v) for k, v in pairs(args.new_dataset, "--new-dataset").items()}
        except json.JSONDecodeError as ex:
            raise SystemExit(f"--new-dataset: bad JSON: {ex}")
        base = f"{args.out_root.rstrip('/')}/plans/{args.scan_id}"
        if not args.overwrite_plan and (exists(base + ".json") or exists(base + ".json.gz")):
            raise SystemExit(f"plan {base}.json[.gz] exists; choose a new --scan-id or pass --overwrite-plan")
        try:
            plan = build_plan(args.scan_id, args.nslots, registry_path=args.registry, only=args.only,
                              force_mode=args.force_mode, limit_shards=args.limit_shards,
                              include_disabled=args.include_disabled, shared_layout=args.shared_layout,
                              shard_sources=shard_sources, new_datasets=new_datasets,
                              pool_policies=pairs(args.pool_policy, "--pool-policy"))
        except ValueError as ex:
            raise SystemExit(f"plan refused: {ex}")
        existing = [ds for ds, c in plan["datasets"].items() if c["mode"] == "full" and c["present"]
                    and exists(f"{BL.dataset_dir(ds, 'blocklists', args.out_root)}/_summary.json")]
        if existing and not args.replace_existing:
            raise SystemExit(f"datasets already have blocklists (a scan would supersede them): {existing}; "
                             f"pass --replace-existing to re-scan them")
        print(write_plan(plan, args.out_root, local_copy=args.local_copy))
    elif args.cmd == "recheck-bm":
        log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
        index = load_index(args.index, image_root=args.image_root)
        run_slots(args.plan_prefix, [int(x) for x in args.slots.split(",") if x != ""], index,
                  args.out_root, log=log, slot_fn=recheck_bm_slot)
    elif args.cmd == "run":
        log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
        index = load_index(args.index, image_root=args.image_root)
        if args.slots:
            run_slots(args.plan_prefix, [int(x) for x in args.slots.split(",") if x != ""], index,
                      args.out_root, log=log)
        else:
            plan = _load_json(args.plan)
            if "slot" in plan and plan["slot"] != args.slot:
                raise SystemExit(f"plan file is for slot {plan['slot']}, not {args.slot}")
            run_slot(plan, args.slot, index, args.out_root, log=log)
    elif args.cmd == "summarize":
        plan = _load_json(args.plan)
        sid = args.summary_id or plan["scan_id"]
        if not args.overwrite_summary and exists(f"{args.out_root.rstrip('/')}/summaries/{sid}.json"):
            raise SystemExit(f"summaries/{sid}.json exists; choose a new --summary-id or pass --overwrite-summary")
        g = summarize(plan, args.out_root, overrides=[_load_json(o) for o in args.override],
                      summary_id=sid, threads=args.threads, index_mode=args.index_mode,
                      log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        print(json.dumps({"summary_id": g["summary_id"], "shards_needed": g["shards_needed"],
                          "datasets_missing_shards": g["datasets_missing_shards"]}))
    elif args.cmd == "audit":
        index = load_index(args.index, image_root=args.image_root)
        r_ = audit(index, args.image_root, args.datasets, args.out_prefix, root=args.out_root,
                   per_dataset=args.per_dataset, rules=args.rules, max_ordinal=args.max_ordinal,
                   log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
        print(json.dumps({"pairs": len(r_["pairs"]), "texts": len(r_["texts"]),
                          "hash_mismatches": r_["hash_mismatches"], "sheets": r_["sheets"]}))
    elif args.cmd == "report":
        from openembed.registry import load_registry
        reg, _ = load_registry(args.registry)
        summary = _load_json(args.summary)
        man = _load_json(f"{args.index.rstrip('/')}/manifest.json")
        prior = _load_json(args.prior) if args.prior else None
        text = report_tables(summary, man, {s_.name: s_.rows for s_ in reg}, prior=prior)
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
        print(f"wrote {args.out}")
    elif args.cmd == "calibrate":
        index = load_index(args.index, image_root=args.image_root)
        calibrate(index, args.image_root, DEFAULT_CALIB_SOURCES, args.out, n_eval=args.n_eval,
                  procs=args.procs, max_sheet_pairs=args.max_sheet_pairs,
                  log=lambda m: print(time.strftime("%H:%M:%S"), m, flush=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
