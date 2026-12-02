"""Card-aware contamination gate for ``openembed.loader`` (gate G2 for datasets that live in the canonical tree).

The loader refuses a dataset without a complete blocklist. For tree datasets the card says how contamination is
handled, so the loader's default blocklist factory asks this module first:

* a spec whose single source is ``<dataset dir>/manifest.txt[#src=...]`` and whose sibling ``card.json`` (schema
  ``wemm_dataset_card_v1``, same dataset id) declares ``contamination.gate``:

  - ``applied_at_build`` (rewritten): :class:`BuildAppliedBlocklist`. Blocked records were removed at build
    (``removed/contamination.jsonl``). ``require_complete()`` passes only for a ready rewritten card whose build
    blocklist was a complete full scan and whose equivalence gate passed; ``is_blocked`` is False for every
    manifest shard and raises "shard not scanned" for any other shard (so nothing outside the verified build is
    ever read as clean).
  - ``relocated``: :class:`RelocatedBlocklist`. The original per-shard blocklist applies through the card's
    verified URI map (tree shard -> original shard; byte-identical objects, so record checksums still match).
  - ``source_blocklist`` (in_place / pool): the plain ``DatasetBlocklist`` (manifest URIs are the originals).
* anything else (no manifest source, no card): the plain ``DatasetBlocklist`` -- unchanged behavior.

A :class:`ContaminationOverlay` (loader ``contamination_overlay``, off by default) swaps the root of the lists read at
load time for the datasets its index names: the middle-policy lists (exact eval items only, 2026-10-01). Rewritten
datasets keep the list their build applied until they are rebuilt with the overlay root.

Read-time dedup skip lists (in-place datasets, ``<dataset dir>/removed/dedup_skip/``): when the card names one
(``cleaning.dedup_skip.summary``), the gate object is a :class:`SkipAwareBlocklist`: contamination exactly as above,
plus ``dedup_skip(uri, ordinal, payload)`` -> ``None`` | ``"all"`` | row indices, which ``streams.DatasetStream``
applies right after the contamination check (a fully skipped record is not emitted; skipped rows of a record join
its ``skip_rows``). Keys are the physical shard URI + ordinal + ``record_content_hash`` of the payload; a checksum
mismatch raises (the shard changed since the list was built).
"""
from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from typing import Callable, Mapping, Sequence

import numpy as np

from openembed.contamination import blocklist as BL
from openembed.datasets_tree import layout as L
from openembed.registry import DatasetSpec, parse_source

CONTAMINATION_ROOT: str | None = None     # None = openembed.contamination.blocklist.ROOT (tests override)


def _manifest_uris(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


class BuildAppliedBlocklist:
    """Blocklist view of a rewritten tree dataset: contamination was removed at build (see the card)."""

    gate_kind = "applied_at_build"

    def __init__(self, dataset_id: str, card: Mapping, shard_uris: Sequence[str]):
        self.dataset_id = dataset_id
        self.card = card
        self.shards = {u: {"blocked": 0} for u in shard_uris}
        self.coverage = BL.COVERAGE_FULL
        bl = (card.get("contamination") or {}).get("blocklist") or {}
        self.summary = {"version": BL.BLOCKLIST_VERSION, "dataset_id": dataset_id, "coverage": self.coverage,
                        "complete": True, "gate": self.gate_kind, "build_blocklist": bl}

    def require_complete(self) -> None:
        c = self.card
        problems = []
        if c.get("mode") != "rewritten" or c.get("status") != "ready":
            problems.append(f"mode={c.get('mode')} status={c.get('status')}")
        bl = (c.get("contamination") or {}).get("blocklist") or {}
        if bl.get("coverage") != BL.COVERAGE_FULL or bl.get("complete") is not True:
            problems.append(f"build blocklist coverage={bl.get('coverage')} complete={bl.get('complete')}")
        if ((c.get("results") or {}).get("equivalence") or {}).get("passed") is not True:
            problems.append("equivalence gate did not pass")
        if not self.shards:
            problems.append("empty manifest")
        if problems:
            raise BL.BlocklistError(f"{self.dataset_id}: tree card does not certify contamination removal at build "
                                    f"({'; '.join(problems)})")

    def blocked(self, shard_uri: str) -> dict[int, dict]:
        if shard_uri not in self.shards:
            raise BL.BlocklistError(f"{self.dataset_id}: shard not scanned: {shard_uri} (not in the tree manifest)")
        return {}

    def is_blocked(self, shard_uri: str, ordinal: int, payload=None) -> bool:
        self.blocked(shard_uri)
        return False

    def counts(self) -> Counter:
        return Counter(records=int((self.card.get("physical") or {}).get("rows") or 0), blocked=0)


class RelocatedBlocklist:
    """The original dataset blocklist, addressed through the relocation URI map of the card."""

    gate_kind = "relocated"

    def __init__(self, inner, uri_map: Mapping[str, str]):
        self.inner = inner
        self.dataset_id = inner.dataset_id
        self.uri_map = dict(uri_map)
        self.coverage = inner.coverage
        self.summary = inner.summary
        self.shards = {u: inner.shards.get(o, {}) for u, o in self.uri_map.items()}

    def _orig(self, shard_uri: str) -> str:
        o = self.uri_map.get(shard_uri)
        if o is None:
            raise BL.BlocklistError(f"{self.dataset_id}: shard not scanned: {shard_uri} (not in the relocation map)")
        return o

    def require_complete(self) -> None:
        self.inner.require_complete()
        missing = [u for u, o in self.uri_map.items() if o not in self.inner.shards]
        if missing:
            raise BL.BlocklistError(f"{self.dataset_id}: {len(missing)} relocated shards have no original blocklist "
                                    f"entry: {missing[:3]}")

    def blocked(self, shard_uri: str) -> dict[int, dict]:
        return self.inner.blocked(self._orig(shard_uri))

    def is_blocked(self, shard_uri: str, ordinal: int, payload=None) -> bool:
        return self.inner.is_blocked(self._orig(shard_uri), ordinal, payload)

    def counts(self) -> Counter:
        return self.inner.counts()


SKIP_VERSION = "wemm_dedup_skip_v1"
_ALL, _WIDE = -1, -2


class DedupSkipError(BL.BlocklistError):
    """A dedup skip list is missing, inconsistent, or does not match the shard it names."""


class DedupSkipList:
    """Read-time dedup skip list of one dataset: {shard uri: {ordinal: (record checksum, skipped rows)}}.

    ``lookup(uri, ordinal, payload)`` returns ``None`` (nothing skipped), ``"all"`` (every adapter row of the record
    is a removed duplicate) or the tuple of skipped adapter row indices; it verifies the payload checksum of every
    listed record and raises :class:`DedupSkipError` on a mismatch, unless the summary says ``"record_check":
    "ordinal"`` (see ``openembed.contamination.blocklist``: shards rebuilt with re-encoded images), which matches by
    (shard, ordinal) only."""

    def __init__(self, dataset_id: str, summary_uri: str, *, read_text: Callable[[str], str | None],
                 read_bytes: Callable[[str], bytes]):
        text = read_text(summary_uri)
        if text is None:
            raise DedupSkipError(f"{dataset_id}: dedup skip list summary {summary_uri} missing")
        self.summary = json.loads(text)
        if self.summary.get("version") != SKIP_VERSION or self.summary.get("dataset_id") != dataset_id:
            raise DedupSkipError(f"{summary_uri}: version {self.summary.get('version')!r} / dataset "
                                 f"{self.summary.get('dataset_id')!r} (want {SKIP_VERSION} / {dataset_id})")
        self.dataset_id = dataset_id
        self.record_check = self.summary.get("record_check", BL.RECORD_CHECK_CONTENT)
        if self.record_check not in BL.RECORD_CHECKS:
            raise DedupSkipError(f"{summary_uri}: unknown record_check {self.record_check!r}")
        file_uri = summary_uri.rsplit("/", 1)[0] + "/" + self.summary["file"]
        data = read_bytes(file_uri)
        if hashlib.sha256(data).hexdigest() != self.summary["file_sha256"]:
            raise DedupSkipError(f"{file_uri}: sha256 differs from its summary")
        per: dict[str, list] = {}
        self._wide: dict[tuple[str, int], tuple[int, ...]] = {}
        n_rows = 0
        for raw in gzip.decompress(data).splitlines():
            if not raw.strip():
                continue
            e = json.loads(raw)
            rows = e["rows"]
            if rows == "all":
                mask = _ALL
                n_rows += int(e.get("record_rows") or 0)
            else:
                rows = sorted({int(r) for r in rows})
                n_rows += len(rows)
                if rows and rows[-1] >= 62:
                    mask = _WIDE
                    self._wide[(e["shard"], int(e["ordinal"]))] = tuple(rows)
                else:
                    mask = sum(1 << r for r in rows)
            per.setdefault(e["shard"], []).append((int(e["ordinal"]), int(e["record_content_hash"]), mask))
        self._by_shard = {}
        n_entries = 0
        for uri, items in per.items():
            items.sort()
            ords = np.asarray([o for o, _, _ in items], dtype=np.int64)
            if len(ords) > 1 and np.any(ords[1:] == ords[:-1]):
                raise DedupSkipError(f"{dataset_id}: duplicate skip entries for one record in {uri}")
            self._by_shard[uri] = (ords, np.asarray([h for _, h, _ in items], dtype=np.int64),
                                   np.asarray([m for _, _, m in items], dtype=np.int64))
            n_entries += len(items)
        if n_entries != int(self.summary["entries"]) or n_rows != int(self.summary["rows_skipped"]):
            raise DedupSkipError(f"{dataset_id}: skip list holds {n_entries} records / {n_rows} rows, summary says "
                                 f"{self.summary['entries']} / {self.summary['rows_skipped']}")

    def lookup(self, shard_uri: str, ordinal: int, payload) -> str | tuple[int, ...] | None:
        t = self._by_shard.get(shard_uri)
        if t is None:
            return None
        ords, hashes, masks = t
        i = int(np.searchsorted(ords, ordinal))
        if i >= len(ords) or int(ords[i]) != int(ordinal):
            return None
        if self.record_check == BL.RECORD_CHECK_CONTENT and (
                payload is None or BL.record_content_hash(payload) != int(hashes[i])):
            raise DedupSkipError(f"{self.dataset_id}: record {ordinal} of {shard_uri} does not match its dedup "
                                 f"skip-list checksum (shard rewritten since the list was built?)")
        m = int(masks[i])
        if m == _ALL:
            return "all"
        if m == _WIDE:
            return self._wide[(shard_uri, int(ordinal))]
        return tuple(r for r in range(62) if m >> r & 1)


class SkipAwareBlocklist:
    """A dataset's contamination gate object plus its read-time dedup skip list (``dedup_skip``)."""

    def __init__(self, inner, skip: DedupSkipList):
        self.inner = inner
        self.skip = skip
        self.dataset_id = getattr(inner, "dataset_id", skip.dataset_id)
        self.dedup_summary = skip.summary

    def __getattr__(self, name):                 # coverage, summary, shards, counts, blocked, ... of the inner gate
        if name in ("inner", "skip"):
            raise AttributeError(name)
        return getattr(self.inner, name)

    def require_complete(self) -> None:
        self.inner.require_complete()

    def is_blocked(self, shard_uri: str, ordinal: int, payload=None) -> bool:
        return self.inner.is_blocked(shard_uri, ordinal, payload)

    def dedup_skip(self, shard_uri: str, ordinal: int, payload) -> str | tuple[int, ...] | None:
        return self.skip.lookup(shard_uri, ordinal, payload)


def tree_card_for(spec: DatasetSpec, read_text: Callable[[str], str | None]) -> tuple[dict, str] | None:
    """(card, manifest uri) when ``spec`` reads exactly one tree manifest whose dataset directory has a card, else
    None. The card sits next to a first-build manifest (``<dir>/manifest.txt``) or one level above a rebuild's
    (``<dir>/vN/manifest.txt``). A manifest that is not the card's CURRENT build (``physical.manifest``) is refused:
    a superseded build is never read."""
    if len(spec.sources) != 1:
        return None
    base, _ = parse_source(spec.sources[0])
    if not base.endswith("/manifest.txt"):
        return None
    ds_dir, build_id = L.split_manifest_uri(base)
    text = read_text(f"{ds_dir}/card.json")
    if text is None and build_id != L.BUILD_ID:
        raise BL.BlocklistError(f"{spec.name}: {base} is a rebuild manifest but {ds_dir}/card.json is missing")
    if text is None:
        return None
    card = json.loads(text)
    if card.get("schema") != L.CARD_SCHEMA or card.get("id") != spec.name:
        raise BL.BlocklistError(f"{spec.name}: card of {base} is not this dataset's card "
                                f"(schema={card.get('schema')!r}, id={card.get('id')!r})")
    current = (card.get("physical") or {}).get("manifest")
    if current and current != base:
        raise BL.BlocklistError(f"{spec.name}: {base} is not the current build of this dataset (the card names "
                                f"{current}); superseded builds are never read")
    if not current and build_id != L.BUILD_ID:
        raise BL.BlocklistError(f"{spec.name}: the card of {ds_dir} names no built manifest, refusing {base}")
    return card, base


class ContaminationOverlay:
    """Blocklists of another policy that replace the default root's lists for the datasets its
    ``blocklists/_index.json`` names (``openembed.contamination.exact_items write``: the middle policy of
    2026-10-01, exact eval items only). It changes the gates that read a list at load time (``source_blocklist``,
    ``relocated``, no card); a rewritten dataset applied its list at build and follows the overlay only after a rebuild
    with ``--blocklist-root <overlay>`` (:func:`policy_root` tells which root a gate object applies)."""

    def __init__(self, root: str, read_text: Callable[[str], str | None]):
        self.root = root.rstrip("/")
        text = read_text(f"{self.root}/blocklists/_index.json")
        if text is None:
            raise BL.BlocklistError(f"contamination overlay {self.root}: blocklists/_index.json missing")
        idx = json.loads(text)
        self.datasets = frozenset(idx.get("datasets") or {})
        if not self.datasets:
            raise BL.BlocklistError(f"contamination overlay {self.root}: its index names no dataset")
        self.policy = idx.get("policy")
        self.policy_version = idx.get("policy_version")
        self.index_sha256 = hashlib.sha256(text.encode()).hexdigest()

    def fingerprint(self) -> dict:
        return {"root": self.root, "index_sha256": self.index_sha256[:16], "policy": self.policy,
                "policy_version": self.policy_version, "datasets": sorted(self.datasets)}


def policy_root(bl) -> str | None:
    """The blocklist root a gate object applies: the build's for ``applied_at_build``, the reader's otherwise."""
    if isinstance(bl, SkipAwareBlocklist):
        bl = bl.inner
    if isinstance(bl, BuildAppliedBlocklist):
        root = ((bl.card.get("contamination") or {}).get("blocklist") or {}).get("root")
    else:
        root = getattr(bl.inner if isinstance(bl, RelocatedBlocklist) else bl, "root", None)
    return root.rstrip("/") if isinstance(root, str) else None


def blocklist_for(spec: DatasetSpec, *, read_text: Callable[[str], str | None],
                  contamination_root: str | None = None, read_bytes: Callable[[str], bytes] | None = None,
                  overlay: ContaminationOverlay | None = None):
    """The blocklist object the loader should gate ``spec`` with (see the module docstring)."""
    root = contamination_root or CONTAMINATION_ROOT or BL.ROOT
    if overlay is not None and spec.name in overlay.datasets:
        root = overlay.root
    got = tree_card_for(spec, read_text)
    if got is None:
        return BL.DatasetBlocklist(spec.name, root=root)
    card, manifest = got
    gate = (card.get("contamination") or {}).get("gate")
    if gate == "applied_at_build":
        text = read_text(manifest)
        if text is None:
            raise BL.BlocklistError(f"{spec.name}: manifest {manifest} missing")
        bl = BuildAppliedBlocklist(spec.name, card, _manifest_uris(text))
    elif gate == "relocated":
        bl = RelocatedBlocklist(BL.DatasetBlocklist(spec.name, root=root), card["contamination"]["uri_map"])
    elif gate == "source_blocklist":
        bl = BL.DatasetBlocklist(spec.name, root=root)
    else:
        raise BL.BlocklistError(f"{spec.name}: card declares an unknown contamination gate {gate!r}")
    skip = (card.get("cleaning") or {}).get("dedup_skip") or {}
    if skip.get("summary"):
        if read_bytes is None:
            from openembed.datasets_tree import gcs as G
            read_bytes = G.read_bytes
        bl = SkipAwareBlocklist(bl, DedupSkipList(spec.name, skip["summary"], read_text=read_text,
                                                  read_bytes=read_bytes))
    return bl


def tree_blocklist_factory(specs: Mapping[str, DatasetSpec], lister,
                           overlay: ContaminationOverlay | None = None) -> Callable[[str], object]:
    """``factory(name)`` for ``OpenEmbedLoader``: card-aware, reading cards and manifests with the loader's lister."""
    return lambda name: blocklist_for(specs[name], read_text=lister.read_text, overlay=overlay)
