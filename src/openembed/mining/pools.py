"""Candidate pools, query rows and the false-negative filter for text-candidate mining (P0-a).

Pool per dataset (plan section C "Mining", candidate pools by type):

* ``answers``  VQA twins: the set of distinct *normalized* target answers of the dataset
               (``records.normalize_text``: NFKC, casefold, whitespace collapsed). The representative
               raw text of a normalized answer is the lexicographically smallest raw variant.
* ``labels``   classification twins: the label vocabulary of the dataset
               (``configs/openembed/label_vocab/<id>.json``, ``negatives.LabelVocab``), in vocabulary order.
               Targets that normalize to no vocabulary label are appended as ``extras`` (counted and
               reported) so every record has its positive in the pool.

Query identity: one query per RecordV2 record (``record_key``). Same-query exclusion uses the loss's
query key (``negatives.query_key_for``: image + normalized question for ``it>t`` rows, image alone for
``i>t`` rows): every target of a record with the same query key is never a negative of that query
(VQAv2-style multi-answer variants, multi-label images). Targets of OTHER queries on the same source
image (``group_key``) stay candidates but are flagged in the raw top-k, so a stricter policy can be
re-applied from the stored top-100 without re-mining.

Filter (design section 6 / plan): raw top-100 over the whole pool -> drop the positive and the
same-query targets -> keep ``s < thr = min(0.95 * s_pos, s_pos - 0.01)`` -> store <= 20, hardest first.
``pos_rank`` is the exact 1-based rank of the positive among the non-excluded candidates.

P0-b (image candidates, ``kind="images"``): the pool is the set of distinct TARGET IMAGES of the dataset
(``cand_id`` = sha256 of the image bytes); every candidate is owned by the record of its first occurrence
(smallest ``(shard, ordinal)``), which is where its bytes live, so the host holding that shard encodes it.
Side-cars carry ``neg_image_refs`` = ``"<canonical shard uri>#<ordinal>"`` of the owner record. Extra
exclusions per query: the query's own image(s) and its curated negative images (composed retrieval), and
pool images whose dHash (256-bit, ``contamination.hashing``) is within ``NEAR_DUP_T`` of the positive's
(re-encoded / resized copies of the positive are false negatives, dropped and listed as ``near_dup_ids``).

Standard library + numpy; no JAX, no TensorFlow.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Iterable, Iterator, Mapping, Sequence

import numpy as np

from openembed import negatives as N
from openembed import records as R

__all__ = ["FN_RATIO", "FN_MARGIN", "TOP_K", "KEEP_TEXT", "KEEP_IMAGE", "NEAR_DUP_T", "P0A_DATASETS", "P0B_DATASETS",
           "QueryRow", "PoolPart", "Pool", "ImagePoolPart", "ImagePool", "load_pool_json", "is_image_kind",
           "image_cand_id", "hamming_hex", "Selection", "select_negatives", "read_shard", "entry_json",
           "entry_json_images"]

FN_RATIO = 0.95
FN_MARGIN = 0.01
TOP_K = N.MINED_MAX_TOP          # 100
KEEP_TEXT = N.MINED_MAX_TEXT     # 20
KEEP_IMAGE = N.MINED_MAX_IMAGE   # 8
NEAR_DUP_T = 8                   # dHash (256-bit) Hamming distance at or below which two images are one image

# dataset -> pool kind. "answers": distinct normalized targets; "labels": the label vocabulary file.
P0A_DATASETS: dict[str, str] = {
    "mmeb/OK-VQA": "answers", "mmeb/A-OKVQA": "answers", "mmeb/DocVQA": "answers",
    "mmeb/InfographicsVQA": "answers", "mmeb/ChartQA": "answers", "mmeb/Visual7W": "answers",
    "mmeb/GQA": "answers", "mmeb/TextVQA": "answers", "mmeb/ScienceQA": "answers",
    "mmeb/ImageNet-1K": "labels", "mmeb/N24News": "labels", "mmeb/SUN397": "labels", "mmeb/VOC2007": "labels",
    "mmeb/HatefulMemes": "answers",          # no vocabulary file: targets are exactly {"Yes", "No"}
}
P1_DATASETS: dict[str, str] = {"cls/places365": "labels"}
# P0-b: image-candidate datasets (pool = distinct target images). WebQA (t>it: image + caption candidates) is NOT
# in this round: the processor cannot yet ship "another image + its caption" as a negative of a t>it row.
P0B_DATASETS: dict[str, str] = {"mmeb/MSCOCO_t2i": "images", "mmeb/VisualNews_t2i": "images",
                                "mmeb/VisDial": "images", "mmeb/CIRR": "images"}
IMAGE_KINDS = ("images",)


def is_image_kind(kind: str) -> bool:
    return kind in IMAGE_KINDS


def image_cand_id(data: bytes) -> str:
    """Candidate identity of an image candidate: sha256 hex of the stored bytes."""
    return hashlib.sha256(data).hexdigest()


def hamming_hex(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1") if a and b else 10 ** 6


# --------------------------------------------------------------------------- query rows
@dataclass(frozen=True)
class QueryRow:
    """One query = one RecordV2 record."""

    record_key: int
    q_key: int            # negatives.query_key_for (loss mask (c) identity)
    group_key: int        # source-image identity (records.group_key)
    shard: int            # index in the dataset manifest
    ordinal: int          # record ordinal inside the shard
    target_norm: str      # records.normalize_text(target_text); image kinds: the target image's cand_id
    query_text: str
    exclude_cands: tuple = ()   # image kinds: cand_ids never to mine for this row (query image, curated negatives)

    def to_json(self) -> dict:
        return {"record_key": self.record_key, "q_key": self.q_key, "group_key": self.group_key,
                "shard": self.shard, "ordinal": self.ordinal, "target_norm": self.target_norm,
                "query_text": self.query_text, "exclude_cands": list(self.exclude_cands)}


def read_shard(dataset_id: str, path: str, shard_index: int, *, verify: str = "length",
               modality_sig: str | None = None, kind: str = "answers") -> Iterator[tuple[QueryRow, R.RecordV2]]:
    """RecordV2 rows of one shard (local path or gs://) as ``(QueryRow, record)`` pairs.

    Records whose ``dataset_id`` differs, or whose query/target is missing, are skipped (the tree
    build already rejected them; skipping keeps ordinals aligned with the shard). For image kinds the
    row's ``target_norm`` is the target image's cand_id and ``exclude_cands`` lists the query image and
    the record's curated negative images."""
    image_kind = is_image_kind(kind)
    for ordinal, rec in enumerate(R.iter_records(path, verify=verify)):
        if rec.dataset_id != dataset_id:
            continue
        if modality_sig is not None and rec.modality_sig != modality_sig:
            continue
        try:
            q_key = N.query_key_for(rec.modality_sig, rec.query_image, rec.query_text)
        except R.RecordError:
            continue
        if image_kind:
            if not rec.target_image:
                continue
            norm = image_cand_id(rec.target_image)
            excl = tuple(sorted({image_cand_id(b) for b in ([rec.query_image] if rec.query_image else []) + list(rec.neg_images)
                                 if b}))
            yield QueryRow(int(rec.record_key), int(q_key), int(rec.group_key), int(shard_index), int(ordinal),
                           norm, rec.query_text, excl), rec
            continue
        norm = R.normalize_text(rec.target_text)
        if not norm:
            continue
        yield QueryRow(int(rec.record_key), int(q_key), int(rec.group_key), int(shard_index), int(ordinal),
                       norm, rec.query_text), rec


# --------------------------------------------------------------------------- pool parts / pool
@dataclass
class PoolPart:
    """Distinct normalized targets seen by one host: norm -> (representative raw text, count)."""

    texts: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    rows: int = 0

    def add(self, target_text: str, norm: str | None = None) -> None:
        norm = R.normalize_text(target_text) if norm is None else norm
        if not norm:
            return
        self.rows += 1
        raw = target_text.strip()
        cur = self.texts.get(norm)
        if cur is None or raw < cur:
            self.texts[norm] = raw
        self.counts[norm] = self.counts.get(norm, 0) + 1

    def to_json(self) -> dict:
        return {"rows": self.rows, "texts": self.texts, "counts": self.counts}

    @classmethod
    def from_json(cls, obj: Mapping) -> "PoolPart":
        return cls(dict(obj["texts"]), {k: int(v) for k, v in obj["counts"].items()}, int(obj.get("rows", 0)))

    @staticmethod
    def merge(parts: Iterable["PoolPart"]) -> "PoolPart":
        out = PoolPart()
        for p in parts:
            out.rows += p.rows
            for norm, raw in p.texts.items():
                cur = out.texts.get(norm)
                if cur is None or raw < cur:
                    out.texts[norm] = raw
                out.counts[norm] = out.counts.get(norm, 0) + p.counts.get(norm, 0)
        return out


@dataclass
class Pool:
    """Candidate texts in a fixed order (index = candidate id in embeddings, top-k and side-cars)."""

    dataset_id: str
    kind: str                        # answers | labels
    texts: list[str]                 # raw candidate text, encoded verbatim
    norms: list[str]                 # normalize_text(text), unique
    counts: list[int]                # target occurrences over the dataset (0 for unused labels)
    n_vocab: int = 0                 # labels: vocabulary size (indices [0, n_vocab) are the vocabulary)
    n_extra: int = 0                 # labels: targets outside the vocabulary appended after it
    vocab_sha256: str = ""
    rows: int = 0

    def __post_init__(self):
        if len(set(self.norms)) != len(self.norms):
            raise ValueError(f"{self.dataset_id}: pool norms are not unique")
        if not (len(self.texts) == len(self.norms) == len(self.counts)):
            raise ValueError(f"{self.dataset_id}: pool columns differ in length")
        self.index = {n: i for i, n in enumerate(self.norms)}

    def __len__(self) -> int:
        return len(self.texts)

    @classmethod
    def from_parts(cls, dataset_id: str, parts: Sequence[PoolPart]) -> "Pool":
        m = PoolPart.merge(parts)
        norms = sorted(m.texts)
        return cls(dataset_id, "answers", [m.texts[n] for n in norms], norms, [m.counts[n] for n in norms],
                   rows=m.rows)

    @classmethod
    def from_vocab(cls, dataset_id: str, vocab: N.LabelVocab, parts: Sequence[PoolPart]) -> "Pool":
        m = PoolPart.merge(parts)
        norms = [R.normalize_text(x) for x in vocab.labels]
        texts = list(vocab.labels)
        seen = set(norms)
        extra = sorted(n for n in m.texts if n not in seen)
        counts = [m.counts.get(n, 0) for n in norms] + [m.counts[n] for n in extra]
        return cls(dataset_id, "labels", texts + [m.texts[n] for n in extra], norms + extra, counts,
                   n_vocab=len(vocab.labels), n_extra=len(extra), vocab_sha256=vocab.sha256, rows=m.rows)

    def to_json(self) -> dict:
        return {"dataset_id": self.dataset_id, "kind": self.kind, "n": len(self.texts), "n_vocab": self.n_vocab,
                "n_extra": self.n_extra, "vocab_sha256": self.vocab_sha256, "rows": self.rows,
                "texts": self.texts, "norms": self.norms, "counts": self.counts}

    @classmethod
    def from_json(cls, obj: Mapping) -> "Pool":
        return cls(obj["dataset_id"], obj["kind"], list(obj["texts"]), list(obj["norms"]),
                   [int(c) for c in obj["counts"]], int(obj.get("n_vocab", 0)), int(obj.get("n_extra", 0)),
                   obj.get("vocab_sha256", ""), int(obj.get("rows", 0)))

    def canonical(self) -> bytes:
        return json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()


# --------------------------------------------------------------------------- image pools (P0-b)
@dataclass
class ImagePoolPart:
    """Distinct target images seen by one host: cand_id -> owner (shard, ordinal), count, dhash hex."""

    owner: dict[str, tuple[int, int]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    dhash: dict[str, str] = field(default_factory=dict)
    rows: int = 0

    def add(self, cand_id: str, shard: int, ordinal: int, dhash_hex: str = "") -> None:
        self.rows += 1
        cur = self.owner.get(cand_id)
        if cur is None or (shard, ordinal) < cur:
            self.owner[cand_id] = (int(shard), int(ordinal))
        self.counts[cand_id] = self.counts.get(cand_id, 0) + 1
        if dhash_hex and cand_id not in self.dhash:
            self.dhash[cand_id] = dhash_hex

    def to_json(self) -> dict:
        return {"kind": "images", "rows": self.rows, "owner": {k: list(v) for k, v in self.owner.items()},
                "counts": self.counts, "dhash": self.dhash}

    @classmethod
    def from_json(cls, obj: Mapping) -> "ImagePoolPart":
        return cls({k: (int(v[0]), int(v[1])) for k, v in obj["owner"].items()},
                   {k: int(v) for k, v in obj["counts"].items()}, dict(obj.get("dhash", {})), int(obj.get("rows", 0)))

    @staticmethod
    def merge(parts: Iterable["ImagePoolPart"]) -> "ImagePoolPart":
        out = ImagePoolPart()
        for p in parts:
            out.rows += p.rows
            for cid, own in p.owner.items():
                cur = out.owner.get(cid)
                if cur is None or own < cur:
                    out.owner[cid] = own
                out.counts[cid] = out.counts.get(cid, 0) + p.counts.get(cid, 0)
                if p.dhash.get(cid) and cid not in out.dhash:
                    out.dhash[cid] = p.dhash[cid]
        return out


@dataclass
class ImagePool:
    """Distinct target images in a fixed order (index = candidate id in embeddings, top-k and side-cars).

    ``ids[i]`` is the sha256 hex of the image bytes; ``owner_shard[i]`` / ``owner_ordinal[i]`` locate the record
    whose ``target_image`` holds those bytes (the first occurrence in manifest order); ``dhash[i]`` is the
    256-bit dHash hex (``""`` when the image did not decode)."""

    dataset_id: str
    ids: list[str]
    owner_shard: list[int]
    owner_ordinal: list[int]
    counts: list[int]
    dhash: list[str]
    rows: int = 0
    kind: str = "images"

    def __post_init__(self):
        if len(set(self.ids)) != len(self.ids):
            raise ValueError(f"{self.dataset_id}: image pool ids are not unique")
        if not (len(self.ids) == len(self.owner_shard) == len(self.owner_ordinal) == len(self.counts) == len(self.dhash)):
            raise ValueError(f"{self.dataset_id}: image pool columns differ in length")
        self.index = {c: i for i, c in enumerate(self.ids)}

    def __len__(self) -> int:
        return len(self.ids)

    @classmethod
    def from_parts(cls, dataset_id: str, parts: Sequence[ImagePoolPart]) -> "ImagePool":
        m = ImagePoolPart.merge(parts)
        ids = sorted(m.owner)
        return cls(dataset_id, ids, [m.owner[c][0] for c in ids], [m.owner[c][1] for c in ids],
                   [m.counts[c] for c in ids], [m.dhash.get(c, "") for c in ids], rows=m.rows)

    def to_json(self) -> dict:
        return {"dataset_id": self.dataset_id, "kind": self.kind, "n": len(self.ids), "rows": self.rows,
                "ids": self.ids, "owner_shard": self.owner_shard, "owner_ordinal": self.owner_ordinal,
                "counts": self.counts, "dhash": self.dhash}

    @classmethod
    def from_json(cls, obj: Mapping) -> "ImagePool":
        return cls(obj["dataset_id"], list(obj["ids"]), [int(x) for x in obj["owner_shard"]],
                   [int(x) for x in obj["owner_ordinal"]], [int(x) for x in obj["counts"]], list(obj["dhash"]),
                   int(obj.get("rows", 0)), obj.get("kind", "images"))

    def canonical(self) -> bytes:
        return json.dumps(self.to_json(), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical()).hexdigest()

    def near_duplicates(self, idx: int, candidates: Iterable[int], t: int = NEAR_DUP_T) -> list[int]:
        """Candidates (pool indices) whose dHash is within ``t`` of candidate ``idx`` (undecodable -> never near)."""
        h = self.dhash[idx]
        if not h:
            return []
        return [int(j) for j in candidates if j != idx and self.dhash[j] and hamming_hex(h, self.dhash[j]) <= t]


def load_pool_json(obj: Mapping):
    """``Pool`` or ``ImagePool`` from a pool.json object (by its ``kind``)."""
    return ImagePool.from_json(obj) if is_image_kind(obj.get("kind", "")) else Pool.from_json(obj)


# --------------------------------------------------------------------------- selection
@dataclass
class Selection:
    top_ids: np.ndarray            # raw top-k pool indices, best first (positive / excluded included)
    top_scores: np.ndarray
    pos_score: float
    thr: float
    pos_rank: int                  # 1-based among non-excluded candidates
    neg_ids: list[int]             # filtered, hardest first, <= keep
    neg_scores: list[float]
    n_same_query_dropped: int      # excluded (same-query targets) inside the raw top-k
    n_fn_dropped: int              # above the threshold inside the raw top-k (positive excluded)
    n_same_image_in_top: int       # flagged only (targets of other queries on the same image)
    same_image_ids: list[int]      # those flagged raw top-k ids
    n_near_dup_dropped: int = 0    # image kinds: near-duplicates of the positive inside the raw top-k (dropped)
    near_dup_ids: list[int] = field(default_factory=list)


def select_negatives(scores: np.ndarray, pos_idx: int, exclude: Iterable[int] = (), *,
                     same_image: Iterable[int] = (), top_k: int = TOP_K, keep: int = KEEP_TEXT,
                     near_dup: Iterable[int] = ()) -> Selection:
    """The filter of the module docstring for one query. ``scores`` = cosine of the query with every
    pool candidate (float32/float64 [P]); ``exclude`` = same-query targets and the row's own images (never
    negatives); ``same_image`` = targets of other queries on the same image (kept, flagged); ``near_dup`` =
    perceptual near-duplicates of the positive (never negatives, counted separately)."""
    s = np.asarray(scores, dtype=np.float64)
    P = s.shape[0]
    if not 0 <= pos_idx < P:
        raise ValueError(f"pos_idx {pos_idx} outside the pool of {P}")
    k = min(int(top_k), P)
    if k < P:
        part = np.argpartition(-s, k - 1)[:k]
    else:
        part = np.arange(P)
    top = part[np.argsort(-s[part], kind="stable")]
    s_pos = float(s[pos_idx])
    thr = min(FN_RATIO * s_pos, s_pos - FN_MARGIN)
    excl = {int(e) for e in exclude}
    excl.discard(int(pos_idx))
    dups = {int(e) for e in near_dup}
    dups.discard(int(pos_idx))
    dups -= excl
    flag = {int(e) for e in same_image}
    flag.discard(int(pos_idx))
    mask = np.ones(P, dtype=bool)
    mask[pos_idx] = False
    for e in excl | dups:
        mask[e] = False
    pos_rank = 1 + int(np.count_nonzero(s[mask] > s_pos))
    negs: list[int] = []
    n_same = n_fn = n_flag = n_dup = 0
    flagged: list[int] = []
    dup_ids: list[int] = []
    for j in top.tolist():
        if j == pos_idx:
            continue
        if j in excl:
            n_same += 1
            continue
        if j in dups:
            n_dup += 1
            dup_ids.append(j)
            continue
        if j in flag:
            n_flag += 1
            flagged.append(j)
        if s[j] >= thr:
            n_fn += 1
            continue
        if len(negs) < keep:
            negs.append(j)
    return Selection(top_ids=top.astype(np.int64), top_scores=s[top].astype(np.float32), pos_score=s_pos, thr=thr,
                     pos_rank=pos_rank, neg_ids=negs, neg_scores=[float(s[j]) for j in negs],
                     n_same_query_dropped=n_same, n_fn_dropped=n_fn, n_same_image_in_top=n_flag, same_image_ids=flagged,
                     n_near_dup_dropped=n_dup, near_dup_ids=dup_ids)


def entry_json_images(record_key: int, sel: Selection, pool: ImagePool, shard_uris: Sequence[str], *, pos_idx: int,
                      excluded: Sequence[int] = ()) -> dict:
    """One side-car line for an image-candidate row: ``neg_image_refs`` = ``"<canonical shard uri>#<ordinal>"`` of the
    owner record of every filtered negative (its ``target_image`` holds the bytes)."""
    r6 = lambda x: round(float(x), 6)  # noqa: E731
    return {"record_key": int(record_key),
            "top_ids": [int(i) for i in sel.top_ids.tolist()],
            "top_scores": [r6(x) for x in sel.top_scores.tolist()],
            "pos_score": r6(sel.pos_score),
            "neg_image_refs": [f"{shard_uris[pool.owner_shard[j]]}#{pool.owner_ordinal[j]}" for j in sel.neg_ids],
            "neg_image_scores": [r6(x) for x in sel.neg_scores],
            "neg_image_ids": [int(j) for j in sel.neg_ids],
            "pos_idx": int(pos_idx), "pos_rank": int(sel.pos_rank), "thr": r6(sel.thr),
            "excluded_ids": [int(i) for i in excluded], "same_image_ids": [int(i) for i in sel.same_image_ids],
            "near_dup_ids": [int(i) for i in sel.near_dup_ids]}


def entry_json(record_key: int, sel: Selection, pool: Pool, *, pos_idx: int, excluded: Sequence[int] = ()) -> dict:
    """One side-car line in the ``negatives.MinedEntry`` contract (extra keys are ignored by the loader)."""
    r6 = lambda x: round(float(x), 6)  # noqa: E731
    return {"record_key": int(record_key),
            "top_ids": [int(i) for i in sel.top_ids.tolist()],
            "top_scores": [r6(x) for x in sel.top_scores.tolist()],
            "pos_score": r6(sel.pos_score),
            "neg_texts": [pool.texts[j] for j in sel.neg_ids],
            "neg_text_scores": [r6(x) for x in sel.neg_scores],
            "pos_idx": int(pos_idx), "pos_rank": int(sel.pos_rank), "thr": r6(sel.thr),
            "excluded_ids": [int(i) for i in excluded], "same_image_ids": [int(i) for i in sel.same_image_ids]}
