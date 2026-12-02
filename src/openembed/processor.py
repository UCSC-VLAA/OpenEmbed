"""Sample processor: RecordV2 -> WeMM-rendered documents, uint8 image patches and loss keys.

One training row becomes a query document, a positive document and its explicit-negative
documents, each rendered EXACTLY like WeMM's ``mmeb_v3_eval`` renders the equivalent eval input
(``openembed.prompt_format``: user-only message, images first, one stripped text item, the tokenizer
appends ``<embedding>``), tokenized with WeMM's tokenizer and paired with its per-document 3-D
M-RoPE positions (``models.qwen35_positions.get_rope_index`` of the document alone).

Rendering rules (``PROMPT_FORMAT_VERSION``)
-------------------------------------------
Queries use the registry query instruction (``spec.instruction_key``) through the eval parser of
the equivalent task kind:

==========================  ====================================================================
modality signature          query parser rule
==========================  ====================================================================
``t>t``, ``t>i``, ``t>it``  ``image_t2i`` (text-only query: ``inst + " " + text``, no image)
``i>t``, ``it>t``           ``image_cls`` (classification) / ``image_qa`` (qa) / ``image_i2t``
``it>i``, ``i>i``, ``it>it`` ``image_i2i_vg``
==========================  ====================================================================

Candidates: text targets are raw text (no instruction). Image targets are the image + the
registry TARGET instruction (``spec.target_instruction_key``) via ``image_t2i`` candidate rules
for text queries and ``image_i2i_vg`` rules otherwise; ``*>it`` targets append ``" " + text``
(WeMM's caption mode; RefCOCO-Matching's instruction keeps its trailing space). Explicit
negatives render like the positive of the same row: text negatives of text targets are raw text,
image negatives take the target instruction, and the text negatives of ``it>it`` rows pair with the
row's target image (same image, another expression). Label-pool entries render as raw text.

Truncation and oversize (decision 4)
------------------------------------
Only TEXT content is ever cut (``prompt_format.encode(max_text_tokens=...)`` keeps the head and
``<|im_end|> <embedding>``): to ``geometry.max_text_tokens`` and to whatever fits ``bin_len``. An
image whose document cannot fit a bin with ``MIN_TEXT_RESERVE`` text tokens, or whose patches
exceed a shard's patch region, is re-resized with a smaller ``max_pixels`` (counted
``image_resized_to_fit``). Undecodable images and aspect ratios > 200 raise :class:`RowRejected`.

Keys (decision 2): ``q_key`` = :func:`openembed.negatives.query_key_for`; every candidate's ``c_key`` =
``records.target_key_for`` (positives, negatives and labels alike), with the short-answer
canonicalization of ``records.answer_norm_text`` when the spec sets ``answer_norm``.

Images: decoded once per row per distinct bytes object at the geometry budget (the composed-
retrieval source-image negative reuses the query's patches); :class:`ImageData.key` is the
content key of the encoded bytes, so the packer can share one set of patches between documents.

Standard library + numpy + PIL + tokenizers. No TensorFlow, no JAX.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from models.qwen35_positions import get_rope_index
from openembed import image_processing as ip
from openembed import negatives as N
from openembed import pixels as px
from openembed import prompt_format as pf
from openembed import records as R
from openembed.geometry import (IMAGE_DOC_TEMPLATE_TOKENS, MIN_TEXT_RESERVE, TEXT_DOC_TEMPLATE_TOKENS,
                           TOKENS_PER_PIXEL_UNIT, Geometry)
from openembed.registry import DatasetSpec, target_has_image, target_has_text

__all__ = [
    "PROMPT_FORMAT_VERSION", "PROCESSOR_VERSION", "ROLE_QUERY", "ROLE_POSITIVE", "ROLE_NEGATIVE",
    "ROLE_LABEL", "ROLE_NAMES", "RowRejected", "ImageData", "Doc", "ProcessedRow", "DocLimits",
    "SampleProcessor", "query_parser_kind", "candidate_parser_kind",
]

PROMPT_FORMAT_VERSION = "wemm_prompt_v1"
PROCESSOR_VERSION = "wemm_processor_v1"

ROLE_QUERY, ROLE_POSITIVE, ROLE_NEGATIVE, ROLE_LABEL = 0, 1, 2, 3
ROLE_NAMES = ("query", "positive", "negative", "label")


class RowRejected(ValueError):
    """The record cannot become a training row (the reason is a short counter tag)."""

    def __init__(self, reason: str, detail: str = ""):
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


def query_parser_kind(spec: DatasetSpec) -> str:
    q, t = spec.modality_sig.split(">")
    if q == "t":
        return "image_t2i"
    if t in ("i", "it"):
        return "image_i2i_vg"
    if spec.wemm_type == "classification":
        return "image_cls"
    if spec.wemm_type == "qa":
        return "image_qa"
    return "image_i2t"


def candidate_parser_kind(spec: DatasetSpec) -> str:
    q, t = spec.modality_sig.split(">")
    if t == "t":
        return "image_qa"                      # any text-candidate kind: raw text
    return "image_t2i" if q == "t" else "image_i2i_vg"


@dataclass
class ImageData:
    key: int                                   # content_key(encoded bytes)
    grid: tuple[int, int, int]                 # (1, gh, gw) patches
    n_tokens: int                              # merged tokens = gh * gw // 4
    max_tokens: int                            # budget it was resized at
    patches: np.ndarray | None = None          # uint8 [4 * n_tokens, 768] (None in sizes-only mode)
    resized_to_fit: bool = False               # budget lowered so the document fits the geometry

    @property
    def n_patches(self) -> int:
        return self.n_tokens * 4

    @property
    def slot_key(self) -> tuple[int, int]:
        return (self.key, self.max_tokens)


@dataclass
class Doc:
    ids: np.ndarray                            # int32 [n]; ends <|im_end|> <embedding>
    positions: np.ndarray                      # int32 [3, n]; this document's positions alone
    image_slots: tuple[tuple[int, int], ...]   # ImageData.slot_key per image, in order
    role: int
    c_key: int = 0                             # candidate key (0 for queries)
    doc_key: int = 0                           # exact rendered identity (ids + images)
    text_tokens_cut: int = 0

    @property
    def n_tokens(self) -> int:
        return int(self.ids.shape[0])


@dataclass
class ProcessedRow:
    dataset_id: str
    record_key: int
    provenance: str
    q_key: int
    query: Doc
    positive: Doc
    negatives: list[Doc]
    images: dict[tuple[int, int], ImageData]
    label_index: int = -1                      # positive's index in the dataset label vocab (-1: none)
    stats: dict = field(default_factory=dict)
    # stream bookkeeping, set by the producer: (epoch, shard index, ordinal) and index within the record
    src: tuple | None = None
    row_index: int = 0
    # teacher embeddings of the query and the positive (float16 [Dt]), set in the loader's main process by
    # ``openembed.teacher_store.TeacherStore.attach`` when the run distils (2026-10-01); None otherwise
    teacher_q: np.ndarray | None = None
    teacher_p: np.ndarray | None = None

    def docs(self) -> list[Doc]:
        return [self.query, self.positive, *self.negatives]

    @property
    def n_tokens(self) -> int:
        return sum(d.n_tokens for d in self.docs())

    @property
    def n_patches(self) -> int:
        return sum(im.n_patches for im in self.images.values())

    @property
    def uid(self) -> tuple:
        return (self.dataset_id, self.src, self.row_index)


@dataclass(frozen=True)
class DocLimits:
    bin_len: int
    max_text_tokens: int
    image_max_tokens: int
    image_min_tokens: int
    max_image_patches: int        # largest vision bucket (patches per slot); 0 = unbounded

    @classmethod
    def from_geometry(cls, g: Geometry, image_max_tokens: int | None = None) -> "DocLimits":
        return cls(g.bin_len, g.max_text_tokens, image_max_tokens or g.image_max_tokens, g.image_min_tokens,
                   g.max_image_patches)


def _positions(ids: np.ndarray, grids: Sequence[tuple[int, int, int]]) -> np.ndarray:
    if not grids:
        return np.broadcast_to(np.arange(ids.shape[0], dtype=np.int32)[None], (3, ids.shape[0])).copy()
    pos, _ = get_rope_index(ids[None].astype(np.int64), image_grid_thw=np.asarray(grids, dtype=np.int64))
    return pos[:, 0, :].astype(np.int32)


def _doc_key(ids: np.ndarray, slots: Sequence[tuple[int, int]]) -> int:
    parts = [ids.astype("<i4").tobytes()]
    for key, budget in slots:
        parts.append(int(key).to_bytes(8, "little", signed=True) + int(budget).to_bytes(4, "little"))
    return R.content_key(*parts)


class SampleProcessor:
    """Render / tokenize / decode RecordV2 rows for one registry (see the module docstring)."""

    def __init__(self, specs: Mapping[str, DatasetSpec], instructions: Mapping[str, str], tokenizer, *,
                 geometries: Mapping[str, Geometry] | None = None, limits: Mapping[str, DocLimits] | None = None,
                 decode_pixels: bool = True, decode_mode: str = "exact",
                 label_vocabs: Mapping[str, N.LabelVocab] | None = None, image_cache_bytes: int = 0):
        self.specs = dict(specs)
        self.image_cache_bytes = int(image_cache_bytes)
        self._img_cache: "OrderedDict[tuple, ImageData]" = OrderedDict()
        self._img_cache_nbytes = 0
        self.image_cache_hits = 0
        self.instructions = dict(instructions)
        self.tok = tokenizer
        self.geometries = dict(geometries or {})
        self._limits = dict(limits or {})
        self.decode_pixels = decode_pixels
        self.decode_mode = decode_mode
        self.label_index: dict[str, dict[int, int]] = {}
        for name, vocab in (label_vocabs or {}).items():
            self.set_label_vocab(name, vocab)

    # ------------------------------------------------------------------ config
    def set_label_vocab(self, dataset_id: str, vocab: N.LabelVocab) -> None:
        spec = self.specs[dataset_id]
        an = spec.answer_norm
        index = {N.candidate_key_for(spec.modality_sig, b"", lab, answer_norm=an): i
                 for i, lab in enumerate(vocab.labels)}
        if len(index) != len(vocab.labels):          # a collapsed label would be unpickable
            raise ValueError(f"{dataset_id}: {len(vocab.labels) - len(index)} labels share a candidate key "
                             f"(answer_norm={an}); the vocabulary must stay injective")
        self.label_index[dataset_id] = index

    def limits_for(self, spec: DatasetSpec) -> DocLimits:
        lim = self._limits.get(spec.name)
        if lim is not None:
            return lim
        if spec.geometry not in self.geometries:
            raise KeyError(f"{spec.name}: no geometry {spec.geometry!r} and no DocLimits override")
        return DocLimits.from_geometry(self.geometries[spec.geometry])

    # ------------------------------------------------------------------ images
    def image(self, data: bytes, max_tokens: int, lim: DocLimits) -> ImageData:
        cap = min(max_tokens, lim.bin_len - IMAGE_DOC_TEMPLATE_TOKENS - MIN_TEXT_RESERVE)
        if lim.max_image_patches:
            cap = min(cap, lim.max_image_patches // 4)
        resized = cap < max_tokens
        if cap < lim.image_min_tokens:
            raise RowRejected("image_cannot_fit_geometry", f"cap {cap} < min {lim.image_min_tokens}")
        content = R.content_key(data)
        ckey = (content, len(data), cap, lim.image_min_tokens, self.decode_pixels, self.decode_mode)
        if self.image_cache_bytes:
            hit = self._img_cache.get(ckey)
            if hit is not None:
                self._img_cache.move_to_end(ckey)
                self.image_cache_hits += 1
                return hit
        min_px = lim.image_min_tokens * TOKENS_PER_PIXEL_UNIT
        max_px = cap * TOKENS_PER_PIXEL_UNIT
        try:
            if self.decode_pixels:
                patches, grid = px.image_to_patches_u8(data, min_pixels=min_px, max_pixels=max_px,
                                                       decode_mode=self.decode_mode)
            else:
                w, h = px.image_size(data)
                rh, rw = ip.smart_resize(h, w, min_pixels=min_px, max_pixels=max_px)
                if ip.hf_smart_resize(rh, rw) != (rh, rw):
                    raise ValueError(f"{w}x{h}: the HF processor would resize again")
                patches, grid = None, (1, rh // ip.PATCH_SIZE, rw // ip.PATCH_SIZE)
        except ValueError as e:
            raise RowRejected("image_value_error", str(e)[:120]) from None
        except Exception as e:  # noqa: BLE001 - undecodable image bytes
            raise RowRejected("image_decode_error", f"{type(e).__name__}: {str(e)[:100]}") from None
        n_tok = px.n_merged_tokens(grid)
        if n_tok > cap and n_tok > lim.image_min_tokens:     # smart_resize floors under max_pixels
            raise RowRejected("image_budget_violation", f"{n_tok} > {cap}")
        img = ImageData(content, tuple(int(x) for x in grid), n_tok, cap, patches, resized)
        if self.image_cache_bytes:
            nb = patches.nbytes if patches is not None else 64
            self._img_cache[ckey] = img
            self._img_cache_nbytes += nb
            while self._img_cache_nbytes > self.image_cache_bytes and self._img_cache:
                _, old = self._img_cache.popitem(last=False)
                self._img_cache_nbytes -= old.patches.nbytes if old.patches is not None else 64
        return img

    # ------------------------------------------------------------------ documents
    def _encode(self, text_item: str, n_img_tokens: Sequence[int], lim: DocLimits) -> tuple[np.ndarray, int]:
        head_tail = (IMAGE_DOC_TEMPLATE_TOKENS + sum(n_img_tokens)) if n_img_tokens else TEXT_DOC_TEMPLATE_TOKENS
        allowed = min(lim.max_text_tokens, lim.bin_len - head_tail)
        if allowed < 0:
            raise RowRejected("doc_cannot_fit_bin", f"{head_tail} template+image tokens > bin_len {lim.bin_len}")
        ids = pf.encode(self.tok, text_item, list(n_img_tokens))
        n_text = len(ids) - (IMAGE_DOC_TEMPLATE_TOKENS + sum(n_img_tokens) if n_img_tokens
                             else (TEXT_DOC_TEMPLATE_TOKENS if text_item else TEXT_DOC_TEMPLATE_TOKENS - 1))
        cut = 0
        if n_text > allowed:
            ids = pf.encode(self.tok, text_item, list(n_img_tokens), max_text_tokens=allowed)
            cut = n_text - allowed
        arr = np.asarray(ids, dtype=np.int32)
        if arr.shape[0] > lim.bin_len or arr[-1] != pf.EMBEDDING_ID or arr[-2] != pf.IM_END_ID:
            raise AssertionError(f"document of {arr.shape[0]} tokens breaks the bin/tail contract")
        return arr, cut

    def make_doc(self, text_item: str, images: Sequence[ImageData], role: int, c_key: int,
                 lim: DocLimits) -> Doc:
        ids, cut = self._encode(text_item, [im.n_tokens for im in images], lim)
        grids = [im.grid for im in images]
        slots = tuple(im.slot_key for im in images)
        return Doc(ids=ids, positions=_positions(ids, grids), image_slots=slots, role=role, c_key=int(c_key),
                   doc_key=_doc_key(ids, slots), text_tokens_cut=cut)

    def label_doc(self, spec: DatasetSpec, label: str) -> Doc:
        if target_has_image(spec.modality_sig):
            raise ValueError(f"{spec.name}: label pools need a text target, not {spec.modality_sig}")
        lim = self.limits_for(spec)
        item = pf.build_candidate_text("image_qa", label)
        return self.make_doc(item, (), ROLE_LABEL,
                             N.candidate_key_for(spec.modality_sig, b"", label, answer_norm=spec.answer_norm), lim)

    # ------------------------------------------------------------------ rows
    def process(self, spec: DatasetSpec, rec: R.RecordV2, *, mined: N.MinedEntry | None = None,
                resolver: N.ImageNegResolver | None = None) -> ProcessedRow:
        if rec.dataset_id and rec.dataset_id != spec.name:
            raise RowRejected("dataset_mismatch", rec.dataset_id)
        sig = spec.modality_sig
        q_side, t_side = sig.split(">")
        lim = self.limits_for(spec)
        stats: dict[str, int] = {}
        inst = self.instructions[spec.instruction_key]
        cache: dict[bytes, ImageData] = {}

        def img(data: bytes) -> ImageData:
            got = cache.get(data)
            if got is None:
                got = self.image(data, lim.image_max_tokens, lim)
                if got.resized_to_fit:
                    stats["image_resized_to_fit"] = stats.get("image_resized_to_fit", 0) + 1
                cache[data] = got
            return got

        # ---- query
        try:
            q_key = N.query_key_for(sig, rec.query_image, rec.query_text)
        except R.RecordError as e:
            raise RowRejected("query_missing", str(e)) from None
        q_item = pf.build_query_text(query_parser_kind(spec), inst, rec.query_text if "t" in q_side else "")
        q_imgs = [img(rec.query_image)] if "i" in q_side else []
        query = self.make_doc(q_item, q_imgs, ROLE_QUERY, 0, lim)

        # ---- positive
        ckind = candidate_parser_kind(spec)
        tinst = self.instructions[spec.target_instruction_key] if target_has_image(sig) else ""
        try:
            pos_key = N.candidate_key_for(sig, rec.target_image, rec.target_text, answer_norm=spec.answer_norm)
        except R.RecordError as e:
            raise RowRejected("target_missing", str(e)) from None

        def cand_item(text: str) -> str:
            if t_side == "t":
                return pf.build_candidate_text(ckind, text)
            if t_side == "i":
                return pf.build_candidate_text(ckind, "", tinst, None, "")
            return pf.build_candidate_text(ckind, text, tinst, None, text)

        t_imgs = [img(rec.target_image)] if "i" in t_side else []
        positive = self.make_doc(cand_item(rec.target_text), t_imgs, ROLE_POSITIVE, pos_key, lim)

        # ---- explicit negatives
        sel = N.select_negatives(spec, rec, mined=mined, resolver=resolver)
        for k, v in sel.stats.items():
            stats[k] = stats.get(k, 0) + v
        negatives: list[Doc] = []
        for text in sel.texts:
            if t_side == "t":
                negatives.append(self.make_doc(cand_item(text), (), ROLE_NEGATIVE,
                                               N.candidate_key_for(sig, b"", text, answer_norm=spec.answer_norm), lim))
            else:                                  # it>it / t>it: same target image, another text
                negatives.append(self.make_doc(cand_item(text), t_imgs, ROLE_NEGATIVE,
                                               N.candidate_key_for(sig, rec.target_image, text,
                                                                   answer_norm=spec.answer_norm), lim))
        for data in sel.images:
            negatives.append(self.make_doc(cand_item(""), [img(data)], ROLE_NEGATIVE,
                                           N.candidate_key_for(sig, data, ""), lim))
        stats["n_neg_text"] = len(sel.texts)
        stats["n_neg_image"] = len(sel.images)

        cut_docs = [d for d in (query, positive, *negatives) if d.text_tokens_cut]
        if cut_docs:
            stats["docs_text_truncated"] = len(cut_docs)
            stats["text_tokens_cut"] = sum(d.text_tokens_cut for d in cut_docs)
        images = {im.slot_key: im for im in cache.values()}
        label_index = self.label_index.get(spec.name, {}).get(pos_key, -1)
        if spec.name in self.label_index and label_index < 0:
            stats["label_not_in_vocab"] = 1
        return ProcessedRow(dataset_id=spec.name, record_key=int(rec.record_key), provenance=rec.provenance,
                            q_key=int(q_key), query=query, positive=positive, negatives=negatives,
                            images=images, label_index=label_index, stats=stats)


def describe_doc(tok: Any, doc: Doc) -> str:
    """Debug helper: decoded text of a document with image pads collapsed."""
    ids = doc.ids.tolist()
    out, run = [], 0
    for t in ids:
        if t == pf.IMAGE_PAD_ID:
            run += 1
            continue
        if run:
            out.append(f"<|image_pad|>x{run}")
            run = 0
        out.append(tok.decode([t], skip_special_tokens=False))
    return "".join(out)
