"""Loss keys, explicit-negative selection, label pools and the mined side-car join.

Keys (coordinator decision 2)
-----------------------------
* ``q_key`` (exact source-duplicate mask (c)): :func:`query_key_for` -- ``i`` query ->
  ``content_key(image)``; ``t`` -> ``content_key(normalize_text(text))``; ``it`` ->
  ``content_key(image, normalize_text(text))``. Never the row's ``group_key`` (many questions
  share one image; image-level masking would hide the hardest valid negatives).
* ``c_key`` (exact target-duplicate mask (b)): ``records.target_key_for(sig, image, text)`` for
  positives, explicit negatives and label-pool entries alike, so equal targets compare equal
  across columns. A text negative of an ``it>it`` row pairs with the row's target image, so its
  key is ``target_key_for("it>it", target_image, neg_text)``.
* Keys are signed int64; the batch ships them as ``[N, 2]`` int32 halves
  (``openembed.losses.split_key64`` semantics, re-implemented here without JAX).

Explicit negatives (decision 5)
-------------------------------
:func:`select_negatives` takes ``k_train_text`` text and ``k_train_image`` image negatives in
stored order (curated / mined order = hardest first) from the sources the spec names:
``neg_text`` / ``cand_texts`` / ``neg_texts`` / ``sibling_qa`` -> ``rec.neg_texts``;
``cand_neg_jpg`` / ``neg_images`` / ``source_image`` -> ``rec.neg_images`` (adapters materialize
all of them; the source image IS the query image's bytes object); ``mined`` -> the side-car entry;
``label_pool`` -> nothing per row (step-level shared columns). ``neg_fallback`` tops up a primary
that yields fewer than ``k``. Fewer than ``k`` is fine: the loss handles ``n_min_negs``.

Label pools
-----------
Active when ``neg_primary`` or ``neg_fallback`` is ``label_pool``. The pool of a step is the
dataset's whole vocabulary when ``len(vocab) <= label_pool_max``, else a deterministic sample of
``label_pool_max`` labels seeded by ``(seed, step, dataset)``. :func:`label_pool_assignment`
partitions that pool across hosts (``global_partition``, default) so every label appears once in
the GLOBAL batch plus wherever it is some row's positive; ``per_host_full`` gives every host the
whole pool (each negative label then appears ``n_hosts`` times in the global softmax).

Mined side-cars (M4/M6 contract, not built yet)
-----------------------------------------------
One :class:`MinedEntry` per ``record_key``: the raw top-100 candidate ids and scores, plus the
false-negative-filtered negatives (<= 20 texts, <= 8 image references). Image references point
into M4 image-negative shards (``"<uri>#<ordinal>"``) and are resolved by an
:class:`ImageNegResolver`. :class:`JsonlMinedSidecar` is the small-dataset join (one JSON object
per line); enrich-scale side-cars will be shard-aligned behind the same ``get(record_key)``.

Standard library + numpy only.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Protocol, Sequence

import numpy as np

from openembed import records as R
from openembed.registry import DatasetSpec

__all__ = [
    "TEXT_NEG_SOURCES", "IMAGE_NEG_SOURCES", "MINED_MAX_TOP", "MINED_MAX_TEXT", "MINED_MAX_IMAGE",
    "query_key_for", "candidate_key_for", "split_key64_np", "dataset_seed_int", "label_pool_active",
    "LabelVocab", "label_pool_assignment", "SelectedNegatives", "select_negatives", "MinedEntry",
    "MinedSidecar", "JsonlMinedSidecar", "CompactMinedSidecar", "compact_sidecars", "ImageNegResolver", "validate_mined_entry",
]

TEXT_NEG_SOURCES = frozenset({"neg_text", "cand_texts", "neg_texts", "sibling_qa"})
IMAGE_NEG_SOURCES = frozenset({"cand_neg_jpg", "neg_images", "source_image"})
MINED_MAX_TOP = 100
MINED_MAX_TEXT = 20
MINED_MAX_IMAGE = 8


# --------------------------------------------------------------------------- keys
def query_key_for(modality_sig: str, query_image: bytes = b"", query_text: str = "") -> int:
    """Exact query identity for mask (c); see the module docstring."""
    q = modality_sig.split(">")[0]
    norm = R.normalize_text(query_text).encode("utf-8")
    if "i" in q and not query_image:
        raise R.RecordError(f"{modality_sig}: query_image is empty")
    if q == "i":
        return R.content_key(query_image)
    if q == "t":
        if not norm:
            raise R.RecordError(f"{modality_sig}: query_text is empty after normalization")
        return R.content_key(norm)
    return R.content_key(query_image, norm)


def candidate_key_for(modality_sig: str, image: bytes = b"", text: str = "", *, answer_norm: bool = False) -> int:
    """``records.target_key_for``: the one key function for positives, negatives and labels.

    ``answer_norm`` (``DatasetSpec.answer_norm``) canonicalizes the text half as a SHORT ANSWER, so
    '2.' / 'Two.' / '002' share a key instead of being each other's in-batch false negative."""
    return R.target_key_for(modality_sig, image, text, answer_norm=answer_norm)


def split_key64_np(keys) -> np.ndarray:
    """int64 keys [N] -> [N, 2] int32 (hi, lo); same bits as ``openembed.losses.split_key64``."""
    k = np.asarray(keys, dtype=np.int64).view(np.uint64)
    hi = (k >> np.uint64(32)).astype(np.uint32).view(np.int32)
    lo = (k & np.uint64(0xFFFFFFFF)).astype(np.uint32).view(np.int32)
    return np.stack([hi, lo], axis=-1)


def dataset_seed_int(dataset_id: str) -> int:
    """Stable 63-bit integer for a dataset name (never Python's salted ``hash``)."""
    return int.from_bytes(hashlib.sha256(dataset_id.encode("utf-8")).digest()[:8], "little") >> 1


# --------------------------------------------------------------------------- label pools
def label_pool_active(spec: DatasetSpec) -> bool:
    return "label_pool" in (spec.neg_primary, spec.neg_fallback)


@dataclass(frozen=True)
class LabelVocab:
    """A dataset's label vocabulary: raw label strings (eval format) in a fixed order."""

    dataset_id: str
    labels: tuple[str, ...]
    source: str = ""
    sha256: str = ""

    @staticmethod
    def labels_sha256(labels: Sequence[str]) -> str:
        return hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()

    @classmethod
    def from_json(cls, obj: Mapping) -> "LabelVocab":
        labels = tuple(obj["labels"])
        want = cls.labels_sha256(labels)
        if obj.get("sha256") and obj["sha256"] != want:
            raise ValueError(f"{obj.get('dataset_id')}: label vocab sha256 mismatch")
        keys = [R.content_key(R.normalize_text(x).encode("utf-8")) for x in labels]
        if len(set(keys)) != len(keys):
            raise ValueError(f"{obj.get('dataset_id')}: labels collide after normalize_text")
        if any(not x.strip() for x in labels):
            raise ValueError(f"{obj.get('dataset_id')}: blank label")
        return cls(obj["dataset_id"], labels, obj.get("source", ""), want)

    @classmethod
    def load(cls, path: str) -> "LabelVocab":
        with open(path, encoding="utf-8") as fh:
            return cls.from_json(json.load(fh))

    def to_json(self) -> dict:
        return {"dataset_id": self.dataset_id, "n_labels": len(self.labels), "source": self.source,
                "sha256": self.labels_sha256(self.labels), "labels": list(self.labels)}


def label_pool_assignment(n_labels: int, label_pool_max: int, *, seed: int, step: int, dataset_id: str,
                          host_index: int, n_hosts: int, mode: str = "global_partition") -> np.ndarray:
    """Vocabulary indices of the label-pool columns THIS host adds at ``step`` (sorted int64).

    Positives are added by the packer on top of this (a row's positive label is always a column
    of its own host). Deterministic in ``(seed, step, dataset)``; identical pool on every host.
    """
    if n_labels <= 0 or label_pool_max <= 0:
        return np.zeros((0,), np.int64)
    if not 0 <= host_index < n_hosts:
        raise ValueError(f"host_index {host_index} outside [0, {n_hosts})")
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(step), dataset_seed_int(dataset_id)]))
    if n_labels <= label_pool_max:
        pool = np.arange(n_labels, dtype=np.int64)
    else:
        pool = np.sort(rng.choice(n_labels, size=label_pool_max, replace=False).astype(np.int64))
    if mode == "per_host_full":
        return pool
    if mode != "global_partition":
        raise ValueError(f"label pool mode must be global_partition or per_host_full, got {mode!r}")
    order = rng.permutation(pool.shape[0])
    mine = order[host_index::n_hosts]
    return np.sort(pool[mine])


# --------------------------------------------------------------------------- mined side-cars
@dataclass(frozen=True)
class MinedEntry:
    """Side-car row for one training record (M4/M6 contract)."""

    record_key: int
    top_ids: tuple[int, ...] = ()           # raw top-100 candidate ids (pool index)
    top_scores: tuple[float, ...] = ()
    pos_score: float = -1.0
    neg_texts: tuple[str, ...] = ()         # filtered, <= 20, hardest first
    neg_text_scores: tuple[float, ...] = ()
    neg_image_refs: tuple[str, ...] = ()    # filtered, <= 8, "<m4 shard uri>#<ordinal>"
    neg_image_scores: tuple[float, ...] = ()

    @classmethod
    def from_json(cls, obj: Mapping) -> "MinedEntry":
        return cls(record_key=int(obj["record_key"]), top_ids=tuple(int(x) for x in obj.get("top_ids", ())),
                   top_scores=tuple(float(x) for x in obj.get("top_scores", ())),
                   pos_score=float(obj.get("pos_score", -1.0)),
                   neg_texts=tuple(obj.get("neg_texts", ())),
                   neg_text_scores=tuple(float(x) for x in obj.get("neg_text_scores", ())),
                   neg_image_refs=tuple(obj.get("neg_image_refs", ())),
                   neg_image_scores=tuple(float(x) for x in obj.get("neg_image_scores", ())))


def validate_mined_entry(e: MinedEntry) -> list[str]:
    problems = []
    if len(e.top_ids) != len(e.top_scores):
        problems.append("top_ids/top_scores length mismatch")
    if len(e.top_ids) > MINED_MAX_TOP:
        problems.append(f"more than {MINED_MAX_TOP} raw candidates")
    if len(e.neg_texts) > MINED_MAX_TEXT:
        problems.append(f"more than {MINED_MAX_TEXT} text negatives")
    if len(e.neg_image_refs) > MINED_MAX_IMAGE:
        problems.append(f"more than {MINED_MAX_IMAGE} image negatives")
    if e.neg_text_scores and len(e.neg_text_scores) != len(e.neg_texts):
        problems.append("neg_text_scores length mismatch")
    if e.neg_image_scores and len(e.neg_image_scores) != len(e.neg_image_refs):
        problems.append("neg_image_scores length mismatch")
    return problems


class MinedSidecar(Protocol):
    def get(self, record_key: int) -> MinedEntry | None: ...


class ImageNegResolver(Protocol):
    def fetch(self, ref: str) -> bytes: ...


class JsonlMinedSidecar:
    """Small-dataset side-car: JSON lines keyed by ``record_key`` (loaded into memory)."""

    def __init__(self, lines: Iterable[str] | None = None, *, path: str | None = None):
        self._by_key: dict[int, MinedEntry] = {}
        src = open(path, encoding="utf-8") if path is not None else (lines or [])
        try:
            for n, line in enumerate(src):
                if not line.strip():
                    continue
                e = MinedEntry.from_json(json.loads(line))
                problems = validate_mined_entry(e)
                if problems:
                    raise ValueError(f"side-car line {n + 1}: {'; '.join(problems)}")
                if e.record_key in self._by_key:
                    raise ValueError(f"side-car line {n + 1}: duplicate record_key {e.record_key}")
                self._by_key[e.record_key] = e
        finally:
            if path is not None:
                src.close()

    def __len__(self) -> int:
        return len(self._by_key)

    def get(self, record_key: int) -> MinedEntry | None:
        return self._by_key.get(int(record_key))


class CompactMinedSidecar:
    """Training-time form of a mined side-car: ``record_key -> (neg_texts, neg_image_refs)`` in three flat
    buffers (sorted int64 keys, offsets, one UTF-8 JSON blob). What a training row never reads -- the raw top-100
    ids and scores, the negatives' scores -- is left out; ``get`` returns a ``MinedEntry`` with those fields empty.

    Why (2026-09-26): ``JsonlMinedSidecar`` is a dict of dataclasses that holds 24.6 M Python ints and floats for
    the four mined VQA sets (122,807 entries). Every spawned decode worker unpickled its own copy: 1.31 GiB of
    anonymous memory x 48 workers = 63 GiB per host (plus the trainer's copy), to look up 21 MB of text."""

    def __init__(self, keys: np.ndarray, offsets: np.ndarray, blob: bytes):
        self.keys = np.ascontiguousarray(keys, dtype=np.int64)
        self.offsets = np.ascontiguousarray(offsets, dtype=np.int64)
        self.blob = bytes(blob)
        if self.offsets.shape[0] != self.keys.shape[0] + 1 or (self.keys.shape[0] and int(self.offsets[-1]) != len(self.blob)):
            raise ValueError("compact side-car: offsets do not match keys / blob")
        if self.keys.shape[0] > 1 and not bool(np.all(self.keys[1:] > self.keys[:-1])):
            raise ValueError("compact side-car: keys must be strictly increasing")

    @classmethod
    def from_sidecar(cls, side) -> "CompactMinedSidecar":
        """From anything with the ``JsonlMinedSidecar`` layout (``_by_key``: record_key -> MinedEntry)."""
        items = sorted(side._by_key.items())
        keys = np.fromiter((k for k, _ in items), dtype=np.int64, count=len(items))
        parts, offsets, pos = [], np.zeros(len(items) + 1, np.int64), 0
        for i, (k, e) in enumerate(items):
            if int(e.record_key) != int(k):
                raise ValueError(f"side-car entry {e.record_key} stored under key {k}")
            b = json.dumps([list(e.neg_texts), list(e.neg_image_refs)], ensure_ascii=False,
                           separators=(",", ":")).encode("utf-8")
            parts.append(b)
            pos += len(b)
            offsets[i + 1] = pos
        return cls(keys, offsets, b"".join(parts))

    def __len__(self) -> int:
        return int(self.keys.shape[0])

    @property
    def nbytes(self) -> int:
        return int(self.keys.nbytes + self.offsets.nbytes + len(self.blob))

    def get(self, record_key: int) -> MinedEntry | None:
        k = int(record_key)
        i = int(np.searchsorted(self.keys, k))
        if i >= self.keys.shape[0] or int(self.keys[i]) != k:
            return None
        texts, refs = json.loads(self.blob[int(self.offsets[i]):int(self.offsets[i + 1])].decode("utf-8"))
        return MinedEntry(record_key=k, neg_texts=tuple(texts), neg_image_refs=tuple(refs))


def compact_sidecars(mined: Mapping) -> dict:
    """Every side-car with the in-memory JSONL layout -> :class:`CompactMinedSidecar`; others pass through."""
    return {name: (CompactMinedSidecar.from_sidecar(side) if hasattr(side, "_by_key") else side)
            for name, side in dict(mined or {}).items()}


# --------------------------------------------------------------------------- selection
@dataclass
class SelectedNegatives:
    texts: list[str] = field(default_factory=list)
    images: list[bytes] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


def _dedupe_texts(texts: Iterable[str], positive: str, *, answer_norm: bool = False) -> list[str]:
    norm = R.answer_norm_text if answer_norm else R.normalize_text
    pos = norm(positive) if positive else None
    out, seen = [], set()
    for t in texts:
        n = norm(t)
        if not n or n == pos or n in seen:
            continue
        seen.add(n)
        out.append(t)
    return out


def _dedupe_images(images: Iterable[bytes], positive: bytes) -> list[bytes]:
    out, seen = [], set()
    for b in images:
        if not b or (positive and bytes(b) == bytes(positive)):
            continue
        k = R.content_key(b)
        if k in seen:
            continue
        seen.add(k)
        out.append(b)
    return out


def select_negatives(spec: DatasetSpec, rec: R.RecordV2, *, mined: MinedEntry | None = None,
                     resolver: ImageNegResolver | None = None) -> SelectedNegatives:
    """Explicit negatives for one row (see the module docstring)."""
    t_side = spec.modality_sig.split(">")[1]
    k_text = spec.k_train_text if ("t" in t_side) else 0
    k_img = spec.k_train_image if t_side == "i" else 0
    out = SelectedNegatives()
    texts: list[str] = []
    images: list[bytes] = []
    for source in (spec.neg_primary, spec.neg_fallback):
        if source is None or source == "label_pool":
            continue
        if source == "mined":
            if mined is None:
                out.stats["mined_miss"] = out.stats.get("mined_miss", 0) + 1
                continue
            if mined.record_key != rec.record_key:
                raise ValueError(f"side-car entry {mined.record_key} joined to record {rec.record_key}")
            texts.extend(mined.neg_texts)
            if mined.neg_image_refs and k_img:
                if resolver is None:
                    raise ValueError("mined image negatives need an ImageNegResolver (M4 shards)")
                images.extend(resolver.fetch(r) for r in mined.neg_image_refs[:k_img])
        elif source in TEXT_NEG_SOURCES:
            texts.extend(rec.neg_texts)
        elif source in IMAGE_NEG_SOURCES:
            images.extend(rec.neg_images)
        else:
            raise ValueError(f"{spec.name}: unknown negative source {source!r}")
    pos_text = rec.target_text if "t" in t_side else ""
    texts = _dedupe_texts(texts, pos_text, answer_norm=spec.answer_norm) if k_text else []
    images = _dedupe_images(images, rec.target_image) if k_img else []
    unused = (len(rec.neg_texts) if not k_text else 0) + (len(rec.neg_images) if not k_img else 0)
    if unused:
        out.stats["neg_unused"] = unused
    out.texts = texts[:k_text]
    out.images = images[:k_img]
    if len(out.texts) < k_text or len(out.images) < k_img:
        out.stats["neg_below_k"] = 1
    return out
