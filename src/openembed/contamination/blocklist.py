"""Shard-aligned contamination blocklists: on-disk format, writer helpers and the reader that
data adapters use to drop contaminated rows while streaming.

Layout (under ``ROOT = $B/v2data/contamination``)
------------------------------------------------
::

    blocklists/<dataset_id>/<shard_file>.jsonl     one line per BLOCKED record (full scans)
    blocklists/<dataset_id>/_summary.json          coverage + per-shard counts (see below)
    blocklists/_shared/<group>/<shard_file>.jsonl  ONE physical file per source shard feeding several
                                                   logical datasets (enrich/*, recap/*, dfn/*, gen/*):
                                                   one line per record blocked for ANY of them, with
                                                   per-dataset flags; written only when non-empty
    blocklists/_index.json                         every scanned dataset: dir, coverage, complete
    report_only/<dataset_id>/_cross_type_image.jsonl  COMPLETE list of records that are not blocked
                                                   but reuse an eval image of another task type
                                                   (the strict-policy drop set; see below)
    sample_scan/<dataset_id>/...                   same format, 1% head-of-shard sample scans
                                                   (hit-rate estimates; NOT a complete blocklist)
    report_only/<dataset_id>/<shard_file>.jsonl    matches that do not block (cross-task image
                                                   reuse, text matches outside the risky families)
    _done/<scan_id>/<physical shard key>.json      per physical shard completion marker + stats

``<dataset_id>`` is the registry name (it contains a ``/``, e.g. ``mmeb/DocVQA``).
``<shard_file>`` is the shard basename (``part-00000.tfrecord``) plus ``.jsonl``; when two
sources of one dataset share a basename (``vqa_generated{,2,3}``, the DocVQA/InfoVQA/docmatix
sources of ``doc/docvqa_q2page``) EVERY shard of that dataset is named
``<parent dir>__<basename>`` instead (``name_scheme`` in the summary). Do not rebuild names:
resolve them through ``_summary.json`` (``DatasetBlocklist`` does this).

Line schema (json, one object per line, keys sorted)
----------------------------------------------------
Required: ``ordinal`` (0-based index of the record in the physical shard, counting EVERY record,
including ones a ``#src=`` filter drops), ``record_content_hash`` (see
:func:`record_content_hash`), ``eval_task``, ``match_type`` (``sha256 | thumb | dhash | phash |
text_exact | text_minhash``), ``distance`` (Hamming bits for images, 1 - Jaccard for
``text_minhash``, 0 for exact kinds).
Also written: ``rule`` (``same_type_image | image_text | text``), ``field`` (raw feature name,
``name[i]`` for list items), ``eval_role`` (``query | cand | query+cand`` for images, ``query |
cand`` for texts), ``eval_item`` (eval image path, or ``text:<id>``), ``n_matches`` (all matches
of the record, blocking or not).

Shared physical line (``_shared``)
----------------------------------
``{"datasets": {<dataset_id>: {eval_task, match_type, distance, rule, field, eval_role,
eval_item, n_matches}, ...}, "ordinal", "record_content_hash"}``: the per-dataset flag is the
presence of the dataset id. A logical dataset's ``_summary.json`` carries ``"layout":
"shared"``, ``"shared_dir"`` (relative to the root) and its own per-shard ``blocked`` count;
``DatasetBlocklist`` resolves the physical file and returns that dataset's entries only, in the
same entry format as the per-dataset layout.

Cross-type image list (``_cross_type_image.jsonl``)
---------------------------------------------------
One line per record of the dataset that is not blocked and has at least one verified image match
to an eval image of a different task type: ``{"shard" (uri), "ordinal", "record_content_hash",
"eval_task", "match_type", "distance", "eval_item"`` (strongest match), ``"tasks"`` (every eval
task among the record's cross-type image matches)``}``. Uncapped (unlike the per-shard
``report_only`` files, which keep at most 2,000 lines per shard and also hold text matches).

``_summary.json``
-----------------
``{"version", "dataset_id", "scan_id", "coverage": "full" | "sample_head_1pct", "complete":
bool, "registry_hash", "index_manifest_sha256", "params", "name_scheme", "shards": {<shard
uri>: {"file", "records", "blocked", "report_only", "object_size", "object_crc32c"}},
"totals": {...}, "hits": {...}}``. ``complete`` is true only when every planned shard of the
dataset has a done marker. Adapters must refuse a dataset whose summary is missing, sampled,
or incomplete when gate G2 is enforced.

Optional ``"record_check"``: ``"content"`` (the default, also when the key is absent) verifies every
blocked record against its ``record_content_hash``; ``"ordinal"`` matches by (shard, ordinal) only.
The released training metadata (2026-11-12) sets "ordinal" for the datasets whose public rebuild
re-encodes images from their source, so the bytes, and the checksum, differ from our training shards
while the records and their order are the same.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import hashlib
import json
import os
import posixpath
import subprocess
import time
import threading
from collections import Counter
from typing import Callable, Iterable, Mapping, Sequence

BLOCKLIST_VERSION = "contam_blocklist_v1"
B = f"{OPENEMBED_ROOT}"
ROOT = f"{B}/v2data/contamination"

SHARED_SUBDIR = "blocklists/_shared"
CROSS_TYPE_FILE = "_cross_type_image.jsonl"
LAYOUT_PER_DATASET = "per_dataset"
LAYOUT_SHARED = "shared"

REQUIRED_KEYS = ("ordinal", "record_content_hash", "eval_task", "match_type", "distance")
OPTIONAL_KEYS = ("rule", "field", "eval_role", "eval_item", "n_matches", "dataset_id")
MATCH_TYPES = ("sha256", "thumb", "dhash", "phash", "text_exact", "text_minhash")
RULES = ("same_type_image", "image_text", "text")
REPORT_RULES = ("cross_type_image", "text_report", "pool_candidate", "pool_candidate_text")
COVERAGE_FULL = "full"
COVERAGE_SAMPLE = "sample_head_1pct"
RECORD_CHECK_CONTENT = "content"          # summary "record_check": verify the payload checksum (default)
RECORD_CHECK_ORDINAL = "ordinal"          # match by (shard, ordinal) only (approximately rebuilt shards)
RECORD_CHECKS = (RECORD_CHECK_CONTENT, RECORD_CHECK_ORDINAL)


class BlocklistError(ValueError):
    """Malformed blocklist line/summary, or a record that does not match its checksum."""


# ----------------------------------------------------------------------------- keys & names
def record_content_hash(payload: bytes | bytearray | memoryview) -> int:
    """Checksum of one raw record: ``openembed.records.content_key(payload)`` -- blake2b-64 over the
    serialized ``tf.train.Example`` bytes exactly as framed in the shard, read as a
    little-endian signed int64. Adapters recompute it for the (few) blocked ordinals to prove
    the shard has not been rewritten since the scan."""
    h = hashlib.blake2b(digest_size=8)
    h.update(payload)
    return int.from_bytes(h.digest(), "little", signed=True)


def name_scheme_for(shard_uris: Sequence[str]) -> str:
    """'basename' when all basenames are unique within the dataset, else 'parent__basename'."""
    bases = [posixpath.basename(u.rstrip("/")) for u in shard_uris]
    return "basename" if len(set(bases)) == len(bases) else "parent__basename"


def shard_file_name(shard_uri: str, scheme: str = "basename") -> str:
    parts = shard_uri.rstrip("/").split("/")
    if scheme == "basename":
        return parts[-1] + ".jsonl"
    if scheme == "parent__basename":
        return f"{parts[-2]}__{parts[-1]}.jsonl"
    raise BlocklistError(f"unknown name scheme {scheme!r}")


def dataset_dir(dataset_id: str, kind: str = "blocklists", root: str = ROOT) -> str:
    if kind not in ("blocklists", "sample_scan", "report_only"):
        raise BlocklistError(f"unknown blocklist kind {kind!r}")
    if not dataset_id or dataset_id.startswith("/") or ".." in dataset_id.split("/"):
        raise BlocklistError(f"bad dataset_id {dataset_id!r}")
    return f"{root.rstrip('/')}/{kind}/{dataset_id}"


_GROUP_RE = None


def shared_dir(group: str, root: str = ROOT) -> str:
    """Directory of the shared physical blocklists of one source group."""
    import re
    global _GROUP_RE
    if _GROUP_RE is None:
        _GROUP_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")
    if not group or not _GROUP_RE.match(group) or group in (".", ".."):
        raise BlocklistError(f"bad shared group name {group!r}")
    return f"{root.rstrip('/')}/{SHARED_SUBDIR}/{group}"


# ----------------------------------------------------------------------------- lines
def make_entry(ordinal: int, record_hash: int, eval_task: str, match_type: str, distance,
               **extra) -> dict:
    e = {"ordinal": int(ordinal), "record_content_hash": int(record_hash),
         "eval_task": str(eval_task), "match_type": str(match_type),
         "distance": distance if isinstance(distance, int) else round(float(distance), 4)}
    for k, v in extra.items():
        if k not in OPTIONAL_KEYS:
            raise BlocklistError(f"unknown blocklist key {k!r}")
        e[k] = v
    validate_entry(e)
    return e


def validate_entry(e: Mapping) -> None:
    missing = [k for k in REQUIRED_KEYS if k not in e]
    if missing:
        raise BlocklistError(f"blocklist line missing {missing}: {dict(e)}")
    if not isinstance(e["ordinal"], int) or isinstance(e["ordinal"], bool) or e["ordinal"] < 0:
        raise BlocklistError(f"bad ordinal {e['ordinal']!r}")
    rh = e["record_content_hash"]
    if not isinstance(rh, int) or isinstance(rh, bool) or not -(1 << 63) <= rh < (1 << 63):
        raise BlocklistError(f"bad record_content_hash {rh!r}")
    if e["match_type"] not in MATCH_TYPES:
        raise BlocklistError(f"bad match_type {e['match_type']!r}")
    if not isinstance(e["distance"], (int, float)) or isinstance(e["distance"], bool) \
            or e["distance"] < 0:
        raise BlocklistError(f"bad distance {e['distance']!r}")


def encode_lines(entries: Iterable[Mapping]) -> str:
    """Entries -> jsonl text (sorted by ordinal; one entry per ordinal)."""
    out, seen = [], set()
    for e in sorted(entries, key=lambda x: x["ordinal"]):
        validate_entry(e)
        if e["ordinal"] in seen:
            raise BlocklistError(f"duplicate ordinal {e['ordinal']}")
        seen.add(e["ordinal"])
        out.append(json.dumps(dict(e), sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return "".join(line + "\n" for line in out)


def parse_lines(text: str) -> dict[int, dict]:
    """jsonl text -> {ordinal: entry}; validates every line."""
    out: dict[int, dict] = {}
    for n, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as ex:
            raise BlocklistError(f"line {n + 1}: {ex}") from None
        validate_entry(e)
        if e["ordinal"] in out:
            raise BlocklistError(f"line {n + 1}: duplicate ordinal {e['ordinal']}")
        out[e["ordinal"]] = e
    return out


_ENTRY_DETAIL_KEYS = ("eval_task", "match_type", "distance") + OPTIONAL_KEYS


def encode_physical_lines(per_ordinal: Mapping[int, Mapping]) -> str:
    """{ordinal: {"record_content_hash": h, "datasets": {dataset_id: entry}}} -> jsonl text.

    Each per-dataset entry is a normal blocklist entry (``make_entry``); its ordinal and
    checksum must agree with the physical line."""
    out = []
    for ordinal in sorted(per_ordinal):
        rec = per_ordinal[ordinal]
        datasets = rec["datasets"]
        if not datasets:
            raise BlocklistError(f"physical line {ordinal} has no dataset flags")
        flags = {}
        for ds in sorted(datasets):
            e = dict(datasets[ds])
            validate_entry(e)
            if e["ordinal"] != ordinal or e["record_content_hash"] != rec["record_content_hash"]:
                raise BlocklistError(f"physical line {ordinal}: {ds} entry disagrees on ordinal/checksum")
            flags[ds] = {k: e[k] for k in _ENTRY_DETAIL_KEYS if k in e}
        line = {"ordinal": int(ordinal), "record_content_hash": int(rec["record_content_hash"]),
                "datasets": flags}
        out.append(json.dumps(line, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
    return "".join(x + "\n" for x in out)


def parse_physical_lines(text: str) -> dict[int, dict]:
    """Shared physical jsonl -> {ordinal: {"record_content_hash", "datasets": {ds: entry}}} where
    every entry is a full, validated blocklist entry."""
    out: dict[int, dict] = {}
    for n, line in enumerate(text.splitlines()):
        if not line.strip():
            continue
        try:
            j = json.loads(line)
        except json.JSONDecodeError as ex:
            raise BlocklistError(f"physical line {n + 1}: {ex}") from None
        if not isinstance(j.get("datasets"), dict) or not j["datasets"]:
            raise BlocklistError(f"physical line {n + 1}: missing dataset flags")
        entries = {}
        for ds, detail in j["datasets"].items():
            e = {"ordinal": j.get("ordinal"), "record_content_hash": j.get("record_content_hash"),
                 **detail}
            validate_entry(e)
            entries[ds] = e
        if j["ordinal"] in out:
            raise BlocklistError(f"physical line {n + 1}: duplicate ordinal {j['ordinal']}")
        out[j["ordinal"]] = {"record_content_hash": j["record_content_hash"], "datasets": entries}
    return out


_PHYSICAL_CACHE: "dict[str, dict[int, dict]]" = {}
_PHYSICAL_CACHE_MAX = 256
_PHYSICAL_LOCK = threading.Lock()


def _physical_lines(uri: str, read_text: Callable[[str], str | None]) -> dict[int, dict] | None:
    with _PHYSICAL_LOCK:
        hit = _PHYSICAL_CACHE.get(uri)
    if hit is not None:
        return hit
    text = read_text(uri)                   # outside the lock: readers may run in parallel threads
    if text is None:
        return None
    parsed = parse_physical_lines(text)
    with _PHYSICAL_LOCK:
        while len(_PHYSICAL_CACHE) >= _PHYSICAL_CACHE_MAX:
            _PHYSICAL_CACHE.pop(next(iter(_PHYSICAL_CACHE)))
        _PHYSICAL_CACHE[uri] = parsed
    return parsed


# ----------------------------------------------------------------------------- reading
def _default_read_text(uri: str) -> str | None:
    """Local path or gs:// (via ``gcloud storage cat``); None when the object does not exist."""
    if not uri.startswith("gs://"):
        if not os.path.exists(uri):
            return None
        with open(uri, encoding="utf-8") as fh:
            return fh.read()
    from openembed.datasets_tree import gcs as G
    if G.USE_CLIENT:                                        # TPU launches (OPENEMBED_GCS_CLIENT=1): no CLI credential store
        return G.read_text(uri)
    last = None
    for attempt in range(4):                                # 2026-09-26: transient CLI failures killed whole pods
        from openembed import gcs_map as M                       # OPENEMBED_GCS_MAP: read the copy, keep the logical URI
        r = subprocess.run(["gcloud", "storage", "cat", M.physical(uri)], capture_output=True)
        if r.returncode == 0:
            return r.stdout.decode("utf-8")
        err = r.stderr.decode("utf-8", "replace")
        if "matched no objects" in err or "No URLs matched" in err or "404" in err:
            return None
        last = err
        if attempt < 3:
            time.sleep(2.0 * (attempt + 1))
    raise OSError(f"gcloud storage cat {uri}: {last.strip()[-300:]}")


class DatasetBlocklist:
    """Adapter-side view of one dataset's blocklist.

    >>> bl = DatasetBlocklist("mmeb/DocVQA")                      # reads _summary.json
    >>> bl.require_complete()                                     # G2: full + complete
    >>> for ordinal, payload in enumerate(iter_payloads(shard)):
    ...     if bl.is_blocked(shard, ordinal, payload):             # verifies the checksum
    ...         continue

    ``read_text(uri) -> str | None`` can be replaced (e.g. ``tf.io.gfile``)."""

    def __init__(self, dataset_id: str, root: str = ROOT, *, kind: str = "blocklists",
                 read_text: Callable[[str], str | None] = _default_read_text):
        self.dataset_id = dataset_id
        self.dir = dataset_dir(dataset_id, kind, root)
        self.read_text = read_text
        text = read_text(f"{self.dir}/_summary.json")
        if text is None:
            raise BlocklistError(f"no blocklist summary for {dataset_id} under {self.dir}")
        self.summary = json.loads(text)
        if self.summary.get("version") != BLOCKLIST_VERSION:
            raise BlocklistError(f"{dataset_id}: summary version {self.summary.get('version')}")
        if self.summary.get("dataset_id") != dataset_id:
            raise BlocklistError(f"summary is for {self.summary.get('dataset_id')}, not {dataset_id}")
        self.shards: dict[str, dict] = self.summary["shards"]
        self.record_check = self.summary.get("record_check", RECORD_CHECK_CONTENT)
        if self.record_check not in RECORD_CHECKS:
            raise BlocklistError(f"{dataset_id}: unknown record_check {self.record_check!r}")
        self._cache: dict[str, dict[int, dict]] = {}
        self.root = root
        self.layout = self.summary.get("layout", LAYOUT_PER_DATASET)
        if self.layout == LAYOUT_SHARED:
            rel = self.summary.get("shared_dir", "")
            if not rel.startswith(SHARED_SUBDIR + "/"):
                raise BlocklistError(f"{dataset_id}: bad shared_dir {rel!r}")
            self.file_dir = f"{root.rstrip('/')}/{rel}"
        elif self.layout == LAYOUT_PER_DATASET:
            self.file_dir = self.dir
        else:
            raise BlocklistError(f"{dataset_id}: unknown layout {self.layout!r}")

    @property
    def coverage(self) -> str:
        return self.summary.get("coverage", "")

    def require_complete(self) -> None:
        if self.coverage != COVERAGE_FULL or not self.summary.get("complete"):
            raise BlocklistError(f"{self.dataset_id}: blocklist coverage={self.coverage} "
                                 f"complete={self.summary.get('complete')} (gate G2 needs a "
                                 f"complete full scan)")

    def blocked(self, shard_uri: str) -> dict[int, dict]:
        """{ordinal: entry} for one shard (empty dict when the shard has no blocked record).
        Raises if the shard was never scanned."""
        if shard_uri in self._cache:
            return self._cache[shard_uri]
        info = self.shards.get(shard_uri)
        if info is None:
            raise BlocklistError(f"{self.dataset_id}: shard not scanned: {shard_uri}")
        if int(info.get("blocked", 0)) == 0:
            entries: dict[int, dict] = {}
        elif self.layout == LAYOUT_SHARED:
            phys = _physical_lines(f"{self.file_dir}/{info['file']}", self.read_text)
            if phys is None:
                raise BlocklistError(f"{self.dataset_id}: missing shared blocklist file {info['file']}")
            entries = {o: rec["datasets"][self.dataset_id] for o, rec in phys.items()
                       if self.dataset_id in rec["datasets"]}
            if len(entries) != int(info["blocked"]):
                raise BlocklistError(f"{self.dataset_id}/{info['file']}: {len(entries)} flagged lines, "
                                     f"summary says {info['blocked']}")
        else:
            text = self.read_text(f"{self.dir}/{info['file']}")
            if text is None:
                raise BlocklistError(f"{self.dataset_id}: missing blocklist file {info['file']}")
            entries = parse_lines(text)
            if len(entries) != int(info["blocked"]):
                raise BlocklistError(f"{self.dataset_id}/{info['file']}: {len(entries)} lines, "
                                     f"summary says {info['blocked']}")
        self._cache[shard_uri] = entries
        return entries

    def is_blocked(self, shard_uri: str, ordinal: int,
                   payload: bytes | bytearray | memoryview | None = None) -> bool:
        e = self.blocked(shard_uri).get(int(ordinal))
        if e is None:
            return False
        if (payload is not None and self.record_check == RECORD_CHECK_CONTENT
                and record_content_hash(payload) != e["record_content_hash"]):
            raise BlocklistError(f"{self.dataset_id}: record {ordinal} of {shard_uri} does not "
                                 f"match its blocklist checksum (shard rewritten since the scan?)")
        return True

    def counts(self) -> Counter:
        c = Counter()
        for info in self.shards.values():
            c["records"] += int(info.get("records", 0))
            c["blocked"] += int(info.get("blocked", 0))
        return c

    def cross_type_image(self) -> dict[str, dict[int, dict]]:
        """Strict-policy extension: {shard uri: {ordinal: line}} of records that are NOT blocked
        but reuse an eval image of another task type (complete list; see module docstring)."""
        text = self.read_text(f"{dataset_dir(self.dataset_id, 'report_only', self.root)}/{CROSS_TYPE_FILE}")
        if text is None:
            if int(self.summary.get("cross_type_image", {}).get("records", 0)) == 0:
                return {}
            raise BlocklistError(f"{self.dataset_id}: missing {CROSS_TYPE_FILE}")
        out: dict[str, dict[int, dict]] = {}
        for n, line in enumerate(text.splitlines()):
            if not line.strip():
                continue
            e = json.loads(line)
            validate_entry(e)
            out.setdefault(e["shard"], {})[e["ordinal"]] = e
        return out
