#!/usr/bin/env python3
"""One REAL training example per enabled Stage-1 dataset, rendered exactly like the training loader renders it.

For every enabled registry dataset the tool walks the same code path as ``openembed.loader`` / the producer
workers, on the first shard the dataset's manifest lists:

    card.json (current build) -> manifest.txt -> first shard, physical ordinal 0, 1, 2, ...
      -> contamination gate (openembed.datasets_tree.gate.blocklist_for: applied_at_build / relocated /
         source_blocklist, plus the read-time dedup skip list when the card names one)
      -> openembed.adapters.adapt (registry spec: v2native / legacy6 / v3 / enrich, #src filters)
      -> openembed.processor.SampleProcessor.process at the dataset's REAL geometry limits
         (configs/openembed/geometries_stage1.py: bin_len, max_text_tokens, image budget 1024 / doc 1280)
      -> the first record that yields a training row is the example.

The rendered strings are the processor's token ids decoded back with the WeMM tokenizer
(``local_qwen35_config/tokenizer.json``), runs of ``<|image_pad|>`` collapsed to ``<|image_pad|>xN``.
Every document is checked to end with ``<|im_end|> <embedding>`` and every image's ``<|image_pad|>`` count is
re-derived independently from the raw bytes with ``image_processing.smart_resize`` at the geometry budget.

Read-only: nothing is written to GCS and no shard is cached on disk (``gcloud storage cat`` streams are
killed after the first few records). Output: a JSON file (schema in the module ``SCHEMA_NOTE``) plus a
markdown status table on stdout.

    python3 src/openembed/tools/sample_examples.py --out data_examples/examples.json [--datasets a/b ...]
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import dataclasses
import datetime as _dt
import hashlib
import io
import json
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable, Mapping, Sequence

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import image_processing as ip  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import pixels as px  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed import streams as S  # noqa: E402
from openembed.contamination import blocklist as BL  # noqa: E402
from openembed.datasets_tree import gate as G  # noqa: E402
from openembed.datasets_tree import layout as L  # noqa: E402
from openembed.datasets_tree import switch as SW  # noqa: E402
from openembed.geometry import IMAGE_DOC_TEMPLATE_TOKENS, MIN_TEXT_RESERVE, TOKENS_PER_PIXEL_UNIT, Geometry, \
    load_geometry_table  # noqa: E402
from openembed.loader import load_label_vocab  # noqa: E402
from openembed.processor import (PROCESSOR_VERSION, PROMPT_FORMAT_VERSION, Doc, DocLimits, ProcessedRow,  # noqa: E402
                            RowRejected, SampleProcessor, candidate_parser_kind, query_parser_kind)
from openembed.registry import (DatasetSpec, capped_shares, load_registry_module, parse_source, registry_hash,  # noqa: E402
                           target_has_image)
from openembed.tools import tfrecord_peek as tp  # noqa: E402

DEFAULT_REGISTRY = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
DEFAULT_GEOMETRIES = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
DEFAULT_OUT = os.path.join(REPO, "artifacts", "data_examples", "examples.json")
TEXT_CAP = 600
MAX_NEGATIVES_SHOWN = 3
IMAGE_PLACEHOLDER = "[image]"

SCHEMA_NOTE = ("examples.json: generated_at, registry_hash (16 hex; *_full), visual_budget {default, doc}, "
               "types{wemm_type: query_template, candidate_template, templates_by_sig, notes}, pooling (the shared "
               "candidate-pool mechanism with file:line citations), datasets{id: category, wemm_type, modality_sig, "
               "task_subtype, geometry, instruction_key, instruction, target_instruction, neg{primary, fallback, k_text, "
               "k_image}, rows_clean, share_pct, source{card_path, build_id, shard_uri, ordinal, ...}, example{query, "
               "target, negatives[<=3], keys}, status, error}")


# =========================================================================== rendering helpers (unit-tested)
def collapse_image_pads(ids: Sequence[int], decode: Callable[[Sequence[int]], str],
                        pad_id: int = pf.IMAGE_PAD_ID, marker: str = "<|image_pad|>×{n}") -> str:
    """Decode ``ids`` with ``decode`` (a whole-run decoder), collapsing every run of ``pad_id`` to ``marker``.

    Non-pad runs are decoded together (token by token would split multi-byte UTF-8 characters that byte-level
    BPE spreads over several tokens); special tokens stay visible because the caller's ``decode`` keeps them."""
    out: list[str] = []
    buf: list[int] = []
    run = 0
    for t in ids:
        t = int(t)
        if t == pad_id:
            if buf:
                out.append(decode(buf))
                buf = []
            run += 1
            continue
        if run:
            out.append(marker.format(n=run))
            run = 0
        buf.append(t)
    if run:
        out.append(marker.format(n=run))
    if buf:
        out.append(decode(buf))
    return "".join(out)


def render_ids(tok, ids: Sequence[int]) -> str:
    """Token ids -> the text the model sees, specials visible, ``<|image_pad|>`` runs collapsed to ``×N``."""
    return collapse_image_pads(ids, lambda run: tok.decode(list(run), skip_special_tokens=False))


def truncate(s: str, cap: int = TEXT_CAP) -> str:
    return s if len(s) <= cap else s[:cap] + "…"


def tail_ok(ids: Sequence[int]) -> bool:
    return len(ids) >= 2 and int(ids[-2]) == pf.IM_END_ID and int(ids[-1]) == pf.EMBEDDING_ID


def image_tokens_at_budget(data: bytes, lim: DocLimits) -> tuple[int, tuple[int, int], tuple[int, int]]:
    """Independent re-derivation of the processor's merged-token count for one image at ``lim``:
    ``(n_tokens, (orig_w, orig_h), (resized_w, resized_h))``. Mirrors ``SampleProcessor.image`` (cap rule) and
    ``image_processing.smart_resize`` but touches neither the processor nor the tokenizer."""
    cap = min(lim.image_max_tokens, lim.bin_len - IMAGE_DOC_TEMPLATE_TOKENS - MIN_TEXT_RESERVE)
    if lim.max_image_patches:
        cap = min(cap, lim.max_image_patches // 4)
    w, h = px.image_size(data)
    rh, rw = ip.smart_resize(h, w, min_pixels=lim.image_min_tokens * TOKENS_PER_PIXEL_UNIT,
                             max_pixels=cap * TOKENS_PER_PIXEL_UNIT)
    return (rh // ip.PATCH_SIZE) * (rw // ip.PATCH_SIZE) // (ip.MERGE_SIZE ** 2), (w, h), (rw, rh)


def thumb_b64(data: bytes, max_side: int = 160, quality: int = 60) -> tuple[str, tuple[int, int]]:
    """JPEG thumbnail (<= max_side px) of an encoded image, decoded like the training path (RGB, no EXIF)."""
    im = ip.load_image(data)
    w, h = im.size
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getvalue()).decode("ascii"), (w, h)


# =========================================================================== templates per wemm_type
def _fake_spec(sig: str, wemm_type: str) -> DatasetSpec:
    return DatasetSpec(name="x/template", category="qa", wemm_type=wemm_type, task_subtype="template",
                       modality_sig=sig, adapter="v2native", layout=None, sources=("gs://x/y",), enrich_family=None,
                       instruction_key="Q", target_instruction_key="T" if target_has_image(sig) else None)


def template_strings(tok, sig: str, wemm_type: str) -> dict:
    """Query / candidate templates of one (modality signature, wemm_type), rendered through the REAL parser rules
    (``processor.query_parser_kind`` / ``candidate_parser_kind`` -> ``prompt_format``) with placeholder text
    ``{inst}`` / ``{text}`` / ``{tgt_inst}`` and a one-token placeholder image shown as ``[image]``."""
    spec = _fake_spec(sig, wemm_type)
    q_side, t_side = sig.split(">")
    qkind, ckind = query_parser_kind(spec), candidate_parser_kind(spec)
    vision_1 = "<|vision_start|><|image_pad|>×1<|vision_end|>"
    q_item = pf.build_query_text(qkind, "{inst}", "{text}" if "t" in q_side else "")
    q_ids = pf.encode(tok, q_item, [1] if "i" in q_side else [])
    if t_side == "t":
        c_item = pf.build_candidate_text(ckind, "{text}")
    elif t_side == "i":
        c_item = pf.build_candidate_text(ckind, "", "{tgt_inst}", None, "")
    else:
        c_item = pf.build_candidate_text(ckind, "{text}", "{tgt_inst}", None, "{text}")
    c_ids = pf.encode(tok, c_item, [1] if "i" in t_side else [])
    return {"query": render_ids(tok, q_ids).replace(vision_1, IMAGE_PLACEHOLDER),
            "candidate": render_ids(tok, c_ids).replace(vision_1, IMAGE_PLACEHOLDER),
            "query_parser_kind": qkind, "candidate_parser_kind": ckind}


POOLING = {
    "step": "One dataset per global step (openembed/loader.py:5-8, loader.py:616-619 `dataset_for_step`; "
            "openembed/schedule.py:282). Every host packs R=512 rows of that dataset (configs/openembed/geometries_stage1.py "
            "`rows`); the per-chip document embeddings are all-gathered and the InfoNCE loss runs on the GLOBAL batch "
            "of all hosts in float32 (openembed/train_step.py:4-8, 173-181 `_loss`; openembed/losses.py:404-416 `infonce_loss`).",
    "columns": "A row's candidate pool = every valid column of the global batch: (1) the unique positives of all rows "
               "of the step -- positives are deduplicated on the exact target key c_key into one shared column "
               "(openembed/packer.py:66-68, 325-327 `_try_row`: `col_by_key.get(row.positive.c_key)`); (2) explicit "
               "negatives, one column each, flagged c_is_explicit with c_owner = the row that brought them "
               "(packer.py:328-332; identical negatives reuse a column, packer.py:329-330); (3) label-pool columns for "
               "label-pool datasets (packer.py:380-397: they fill only the capacity the rows left). Global offsets when "
               "hosts are concatenated: packer.py:585-607 `concat_host_batches`.",
    "explicit_negatives": "openembed/negatives.py:282-321 `select_negatives`: the spec's neg_primary then neg_fallback source "
                          "(text sources neg_text/cand_texts/neg_texts/sibling_qa -> rec.neg_texts; image sources "
                          "cand_neg_jpg/neg_images/source_image -> rec.neg_images; negatives.py:64-65), STORED ORDER, "
                          "deduplicated against the positive and each other (negatives.py:257-279), cut to k_train_text / "
                          "k_train_image (negatives.py:317-318; fewer is fine, `neg_below_k`). Rendering: text negatives "
                          "of text targets are raw text; image negatives = image + target instruction; text negatives of "
                          "it>it rows pair with the row's TARGET image (openembed/processor.py:360-374).",
    "visibility": "Explicit negatives are SHARED: LossConfig.visibility defaults to \"shared\" (openembed/losses.py:119) and "
                  "the training entry point keeps it (openembed/trainer.py:222 `LossConfig(tau_src=None, tau_tgt=None, "
                  "mrl_dims=...)`), so mask (f) (losses.py:291-292, private visibility only) is off: every row scores "
                  "against every other row's explicit negatives too.",
    "label_pool": "Datasets with neg_primary/neg_fallback = label_pool (negatives.py:106): the loader adds the dataset "
                  "label vocabulary (configs/openembed/label_vocab/<id>.json; loader.py:416-417, 606-614) as shared "
                  "candidate columns, at most label_pool_max=1024 labels per step (loader.py:104; negatives.py:146-168 "
                  "`label_pool_assignment`, mode global_partition: each pool label appears exactly once in the global "
                  "batch, partitioned over hosts), rendered as raw label text (processor.py:305-310 `label_doc`).",
    "masks": "Exact duplicate masks always on (openembed/losses.py:36-42, 241-364 `compute_masks`): (b) a column whose c_key "
             "equals the row's positive key is masked (losses.py:288), (c) the positive of another row with the same "
             "q_key is masked (losses.py:289); tau_src/tau_tgt cosine masks are OFF (trainer.py:222; LossConfig "
             "defaults losses.py:117-118). A row counts only with >= n_min_negs=8 unmasked negatives "
             "(losses.py:120, 348). Keys: q_key = negatives.py:72-84 `query_key_for` (image / normalized text / "
             "both), c_key = records.target_key_for for positives, negatives and labels alike (negatives.py:87-89).",
    "loss": "logits = exp(log_logit_scale) * cos(z_q, z_c) with masked entries at -1e9 (losses.py:381-383); mean over "
            "included rows of logsumexp - positive logit, averaged over MRL dims 64..2048 "
            "(losses.py:453-462; train_step.py:38 DEFAULT_MRL_DIMS; trainer.py:131).",
}

TYPE_NOTES = {
    "weak": "Web alt-text -> image (enrich/cap_web, t>i). No explicit negatives (k=0): the pool is the other rows' "
            "target images of the same step (unique by image content key) under the shared visibility above; masks "
            "(b)/(c) drop columns whose image or caption duplicates the row's own.",
    "caption": "Image -> dense caption (enrich/cap_dense, i>t). No explicit negatives: the pool is the other rows' "
               "captions (raw text columns); c_key = normalized caption text, q_key = image content key.",
    "retrieval": "Text/image retrieval in every signature (t>t, t>i, i>t, t>it, it>i, i>i, it>it). Pool = the other "
                 "rows' positives (deduplicated on c_key) + explicit negatives where the spec has them: stored text "
                 "negatives for text/* (k up to 12, msmarco), image negatives (the query's own SOURCE image for "
                 "composed/edit rows, other-region crops for grd/*_crop, a same-paper page for docbank_pages), and "
                 "same-image other-object expressions for grd/refexp_matching (it>it: each pairs with the target "
                 "image). Image candidates carry the registry target instruction (tgt_inst).",
    "classification": "Image (+ caption for N24News) -> label text. Positives are label strings, so many rows share "
                      "one column (dedup on c_key = normalized label). Negatives: label_pool columns (ImageNet-1K, "
                      "SUN397, VOC2007; N24News/places365/imagenet21k as fallback after their stored negatives: "
                      "1 curated wrong-domain, 6 confusable, sibling synsets) and HatefulMemes' other label; mask (b) "
                      "removes same-label columns so a row is never penalized against its own class.",
    "qa": "Image + question -> answer text (it>t). Pool = the other rows' answers (dedup on normalized answer; "
          "short answers like 'yes' collapse into one column) + explicit negatives where stored: 1 curated wrong "
          "answer (MMEB VQA twins), sibling-question answers on the same image (enrich/qa_*, llavanext, k=3/4), MCQ "
          "distractors (lov_tqa, k=3); GQA/TextVQA/ScienceQA/cauldron/gen/docmatix have none (in-batch only). "
          "q_key = image + normalized question, so the same image with different questions is NOT masked.",
}


# =========================================================================== shard heads (shared, read-only)
class ShardHeads:
    """First frames of a shard, streamed with the loader's byte source and killed after ``n`` records."""

    def __init__(self, source: S.ByteSource | None = None, verify: str = "auto", chunk: int = 16):
        self.source = source or S.LocalGcloudSource()
        self.verify = verify
        self.chunk = max(1, chunk)
        self._frames: dict[str, list[tuple[int, int, bytes]]] = {}
        self._eof: set[str] = set()
        self._lock = threading.Lock()

    def frames(self, uri: str, n: int) -> list[tuple[int, int, bytes]]:
        """The first ``min(n, available)`` frames ``(ordinal, offset, payload)`` of ``uri``."""
        with self._lock:
            have = self._frames.setdefault(uri, [])
            while len(have) < n and uri not in self._eof:
                start_ord = have[-1][0] + 1 if have else 0
                start_off = have[-1][1] + 16 + len(have[-1][2]) if have else 0
                want = max(self.chunk, n - len(have))
                handle = self.source.open(uri, start_off)
                got = 0
                try:
                    it = S.iter_frames(handle[0], offset=start_off, ordinal=start_ord, verify=self.verify)
                    for ordinal, offset, payload in it:
                        have.append((ordinal, offset, payload))
                        got += 1
                        if got >= want:
                            break
                    else:
                        failure = self.source.finish(handle) if hasattr(self.source, "finish") else None
                        if failure:
                            raise S.StreamError(f"{uri}: transfer failed at ordinal {start_ord + got}: {failure}")
                        self._eof.add(uri)
                finally:
                    self.source.close(handle)
                if got == 0:
                    self._eof.add(uri)
            return list(have[:n])


# =========================================================================== per-dataset sampling
@dataclasses.dataclass
class Context:
    instructions: Mapping[str, str]
    geometries: Mapping[str, Geometry]
    tok: Any
    lister: S.Lister
    heads: ShardHeads
    catalog: Mapping[str, Mapping]
    shares: Mapping[str, float]
    max_records: int = 256
    thumb_side: int = 160
    thumb_quality: int = 60
    label_pool_max: int = 1024


def _manifest_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _spec_source(spec: DatasetSpec) -> tuple[str, dict[str, str]]:
    base, filters = parse_source(spec.sources[0])
    return base, filters


def resolve_source(spec: DatasetSpec, ctx: Context) -> dict:
    """Card (current build), manifest and the first shard the loader would list for ``spec``."""
    ds_dir = L.dataset_dir(spec.name, spec.category)
    card_uri = L.card_uri(ds_dir)
    text = ctx.lister.read_text(card_uri)
    card = json.loads(text) if text else None
    reg_base, filters = _spec_source(spec)
    phys = (card or {}).get("physical") or {}
    manifest = phys.get("manifest") or (reg_base if reg_base.endswith(".txt") else None)
    manifest_from = "card" if phys.get("manifest") else ("registry" if manifest else "registry_glob")
    if manifest:
        mtext = ctx.lister.read_text(manifest)
        if mtext is None:
            raise FileNotFoundError(f"manifest {manifest} does not exist")
        uris = _manifest_lines(mtext)
    else:
        uris = [u for u, _ in ctx.lister.glob(reg_base)]
    if not uris:
        raise FileNotFoundError(f"{spec.name}: no shards ({manifest or reg_base})")
    build_id = phys.get("build_id") or (L.split_manifest_uri(manifest)[1] if manifest else None)
    frag = ("#" + "&".join(f"{k}={v}" for k, v in sorted(filters.items()))) if filters else ""
    spec_used, switched = spec, None
    if card and card.get("mode") == "rewritten" and card.get("status") == "ready" and spec.adapter != "v2native" \
            and phys.get("rows_exact") is True and phys.get("rows"):
        # The card names a finished rewritten build (RecordV2 shards) but the registry snapshot still carries the
        # legacy spec (its TREE_REWRITTEN_ROWS lacks this dataset yet). Apply the registry's own switch function
        # with the card's exact rows / build id, exactly what configs/openembed/stage1_registry.py does at load time.
        spec_used = SW.tree_spec(spec, rewritten_rows={spec.name: int(phys["rows"])},
                                 build_ids={spec.name: build_id} if build_id and build_id != L.BUILD_ID else None)
        if parse_source(spec_used.sources[0])[0] != manifest:
            raise RuntimeError(f"{spec.name}: tree_spec manifest {spec_used.sources[0]} != card manifest {manifest}")
        switched = (f"registry spec (adapter {spec.adapter}, {spec.sources[0]}) -> datasets_tree.switch.tree_spec: "
                    f"adapter v2native on the card's rewritten build {build_id} ({int(phys['rows']):,} rows); the "
                    f"registry's TREE_REWRITTEN_ROWS does not list this dataset yet")
    tree_spec = dataclasses.replace(spec_used, sources=(manifest + frag,)) if manifest else spec_used
    return {"card_path": card_uri if card else None, "card": card, "card_mode": (card or {}).get("mode"),
            "card_status": (card or {}).get("status"), "build_id": build_id, "manifest": manifest,
            "manifest_from": manifest_from, "registry_source": spec.sources[0], "n_shards": len(uris),
            "shard_uri": uris[0], "filters": filters, "tree_spec": tree_spec, "spec_used": spec_used,
            "spec_switched": switched, "manifest_matches_registry": (manifest == reg_base) if manifest else False}


def make_gate(spec: DatasetSpec, tree_spec: DatasetSpec, ctx: Context) -> tuple[Any, dict]:
    info: dict[str, Any] = {"kind": None, "complete": None, "error": None}
    try:
        bl = G.blocklist_for(tree_spec, read_text=ctx.lister.read_text)
    except Exception as e:  # noqa: BLE001 - recorded, the record is then read unscanned (smoke semantics)
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return None, info
    def kind_of(obj) -> str:                     # the card's own gate vocabulary (gate.py module docstring)
        return getattr(obj, "gate_kind", None) or ("source_blocklist" if isinstance(obj, BL.DatasetBlocklist)
                                                    else type(obj).__name__)
    info["kind"] = kind_of(bl)
    if isinstance(bl, G.SkipAwareBlocklist):
        info["kind"] = f"{kind_of(bl.inner)}+dedup_skip"
    try:
        bl.require_complete()
        info["complete"] = True
    except Exception as e:  # noqa: BLE001
        info["complete"] = False
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
    return bl, info


def _image_entry(data: bytes, im, lim: DocLimits, ctx: Context) -> dict:
    n_check, (w, h), (rw, rh) = image_tokens_at_budget(data, lim)
    b64, _ = thumb_b64(data, ctx.thumb_side, ctx.thumb_quality)
    if im is not None and int(im.n_tokens) != n_check:
        raise AssertionError(f"visual tokens: processor {im.n_tokens} != independent smart_resize {n_check}")
    return {"thumb_b64": b64, "w": w, "h": h, "resized_w": rw, "resized_h": rh,
            "grid_thw": [int(x) for x in im.grid] if im is not None else None,
            "visual_tokens": int(im.n_tokens) if im is not None else n_check,
            "budget_tokens": int(im.max_tokens) if im is not None else None,
            "bytes": len(data), "format": tp.image_kind(data)}


def _doc_entry(doc: Doc, row: ProcessedRow, raw_text: str, image_bytes: bytes | None, lim: DocLimits,
               ctx: Context) -> dict:
    ids = doc.ids.tolist()
    if not tail_ok(ids):
        raise AssertionError(f"document tail {ids[-2:]} != [<|im_end|>, <embedding>]")
    n_pads = sum(1 for t in ids if t == pf.IMAGE_PAD_ID)
    n_img = sum(int(row.images[s].n_tokens) for s in doc.image_slots)
    if n_pads != n_img:
        raise AssertionError(f"{n_pads} <|image_pad|> tokens but images hold {n_img}")
    entry: dict[str, Any] = {"image": None, "text": truncate(raw_text), "text_chars": len(raw_text),
                             "rendered": truncate(render_ids(ctx.tok, ids)), "n_tokens": len(ids),
                             "text_tokens_cut": int(doc.text_tokens_cut)}
    if doc.image_slots:
        if image_bytes is None:
            raise AssertionError("document has an image slot but no image bytes were given")
        entry["image"] = _image_entry(image_bytes, row.images[doc.image_slots[0]], lim, ctx)
    return entry


def build_example(spec: DatasetSpec, rec: R.RecordV2, row: ProcessedRow, lim: DocLimits, ctx: Context,
                  proc: SampleProcessor) -> dict:
    q_side, t_side = spec.modality_sig.split(">")
    query = _doc_entry(row.query, row, rec.query_text, rec.query_image if "i" in q_side else None, lim, ctx)
    target = _doc_entry(row.positive, row, rec.target_text, rec.target_image if "i" in t_side else None, lim, ctx)
    sel = N.select_negatives(spec, rec)                       # the processor's own selection, replayed
    n_text = int(row.stats.get("n_neg_text", 0))
    assert n_text == len(sel.texts) and int(row.stats.get("n_neg_image", 0)) == len(sel.images)
    negatives: list[dict] = []
    for i, d in enumerate(row.negatives[:MAX_NEGATIVES_SHOWN]):
        if i < n_text:
            text = sel.texts[i]
            shared = bool(d.image_slots)                      # it>it / t>it: pairs with the row's target image
            e = _doc_entry(d, row, text, rec.target_image if shared else None, lim, ctx)
            e.update(kind="text", source=spec.neg_primary if i < len(rec.neg_texts) else spec.neg_fallback,
                     image_shared_with_target=shared)
        else:
            data = sel.images[i - n_text]
            e = _doc_entry(d, row, "", data, lim, ctx)
            e.update(kind="image", source=spec.neg_primary or spec.neg_fallback)
        e["c_key"] = int(d.c_key)
        negatives.append(e)
    n_explicit_total = len(row.negatives)
    label_pool = None
    if N.label_pool_active(spec):
        vocab = load_label_vocab(spec.name)
        keys = {N.candidate_key_for(spec.modality_sig, b"", lab, answer_norm=spec.answer_norm): i  # the loader's key
                for i, lab in enumerate(vocab.labels)}
        idx = N.label_pool_assignment(len(vocab.labels), ctx.label_pool_max, seed=0, step=0, dataset_id=spec.name,
                                      host_index=0, n_hosts=1, mode="global_partition")
        label_pool = {"vocab_size": len(vocab.labels), "vocab_sha256": vocab.sha256[:16],
                      "label_pool_max": ctx.label_pool_max, "positive_label_index": keys.get(row.positive.c_key, -1),
                      "pool_step0_first_labels": [vocab.labels[int(i)] for i in idx[:5]], "shown": 0}
        for i in idx.tolist():
            if len(negatives) >= MAX_NEGATIVES_SHOWN:
                break
            lab = vocab.labels[int(i)]
            d = proc.label_doc(spec, lab)
            if d.c_key == row.positive.c_key or any(n["c_key"] == d.c_key for n in negatives):
                continue
            e = _doc_entry(d, row, lab, None, lim, ctx)
            e.update(kind="text", source="label_pool", c_key=int(d.c_key), image_shared_with_target=False)
            negatives.append(e)
            label_pool["shown"] += 1
    return {"query": query, "target": target, "negatives": negatives,
            "n_explicit_negatives": n_explicit_total, "label_pool": label_pool,
            "keys": {"src_key": int(row.q_key), "tgt_key": int(row.positive.c_key), "group_key": int(rec.group_key),
                     "record_key": int(rec.record_key), "neg_keys": [int(d.c_key) for d in row.negatives]},
            "row_stats": {k: int(v) for k, v in row.stats.items()},
            "row_tokens": int(row.n_tokens), "provenance": rec.provenance}


def sample_dataset(spec: DatasetSpec, ctx: Context) -> dict:
    t0 = time.time()
    g = ctx.geometries[spec.geometry]
    lim = DocLimits.from_geometry(g)
    cat = ctx.catalog.get(spec.name) or {}
    out: dict[str, Any] = {
        "category": spec.category, "wemm_type": spec.wemm_type, "modality_sig": spec.modality_sig,
        "task_subtype": spec.task_subtype, "geometry": spec.geometry, "adapter": spec.adapter, "layout": spec.layout,
        "eval_twin": spec.eval_twin, "visual_budget_tokens": None if spec.modality_sig == "t>t" else g.image_max_tokens,
        "limits": {"bin_len": lim.bin_len, "max_text_tokens": lim.max_text_tokens,
                   "image_min_tokens": lim.image_min_tokens, "max_image_patches": lim.max_image_patches},
        "instruction_key": spec.instruction_key, "instruction": ctx.instructions[spec.instruction_key],
        "target_instruction_key": spec.target_instruction_key,
        "target_instruction": ctx.instructions[spec.target_instruction_key] if spec.target_instruction_key else None,
        "neg": {"primary": spec.neg_primary, "fallback": spec.neg_fallback, "k_text": int(spec.k_train_text),
                "k_image": int(spec.k_train_image)},
        "rows_registry": int(spec.rows), "rows_clean": cat.get("rows"), "rows_exact": cat.get("rows_exact"),
        "records_exact": cat.get("records_exact"), "removed": cat.get("removed"),
        "share_pct": round(100.0 * float(ctx.shares.get(spec.name, 0.0)), 4),
        "source": None, "example": None, "status": "error", "error": None,
    }
    try:
        src = resolve_source(spec, ctx)
        tree_spec = src.pop("tree_spec")
        card = src.pop("card")
        spec = src.pop("spec_used")                       # == the registry spec unless the card is ahead of it
        out.update(adapter_used=spec.adapter, neg_used={"primary": spec.neg_primary, "fallback": spec.neg_fallback,
                                                        "k_text": int(spec.k_train_text),
                                                        "k_image": int(spec.k_train_image)})
        bl, gate = make_gate(spec, tree_spec, ctx)
        source = {k: v for k, v in src.items()}
        source.update(gate=gate, card_created_at=((card or {}).get("build") or {}).get("created_at"),
                      card_annotated_at=((card or {}).get("build") or {}).get("annotated_at"))
        out["source"] = source
        phys = (card or {}).get("physical") or {}
        if phys.get("rows"):                                # the live card beats the CATALOG snapshot read at start-up
            out.update(rows_clean=int(phys["rows"]), rows_exact=bool(phys.get("rows_exact")),
                       rows_clean_from="card.physical.rows")
        else:
            out["rows_clean_from"] = "CATALOG.json" if cat else None
        proc = SampleProcessor({spec.name: spec}, ctx.instructions, ctx.tok, limits={spec.name: lim}, decode_pixels=True)
        counters: dict[str, int] = {"records_scanned": 0, "blocked": 0, "dedup_skipped_records": 0,
                                    "dedup_skipped_rows": 0, "blocklist_unscanned": 0, "src_filtered": 0,
                                    "adapter_no_row": 0}
        rejected: dict[str, int] = {}
        adapter_stats: dict[str, int] = {}
        uri = src["shard_uri"]
        found = None
        n_want = ctx.heads.chunk
        while found is None:
            frames = ctx.heads.frames(uri, n_want)
            if len(frames) < n_want and len(frames) <= counters["records_scanned"]:
                break                                        # end of shard
            for ordinal, _offset, payload in frames[counters["records_scanned"]:]:
                counters["records_scanned"] += 1
                blocked = False
                rows_skip = None
                if bl is not None:
                    try:
                        blocked = bl.is_blocked(uri, ordinal, payload)
                    except BL.BlocklistError as e:
                        if "not scanned" in str(e):
                            counters["blocklist_unscanned"] += 1
                        else:
                            raise
                    dedup = getattr(bl, "dedup_skip", None)
                    if dedup is not None and not blocked:
                        rows_skip = dedup(uri, ordinal, payload)
                if blocked:
                    counters["blocked"] += 1
                    continue
                if rows_skip == "all":
                    counters["dedup_skipped_records"] += 1
                    continue
                skip = set(rows_skip or ())
                actx = A.AdapterContext().at(uri, ordinal, dict(src["filters"]))
                recs = list(A.adapt(spec, payload, instructions=ctx.instructions, ctx=actx))
                for k, v in actx.stats.items():
                    adapter_stats[k] = adapter_stats.get(k, 0) + int(v)
                if actx.stats.get("skip:src_filter"):
                    counters["src_filtered"] += 1
                    continue
                if not recs:
                    counters["adapter_no_row"] += 1
                    continue
                for i, rec in enumerate(recs):
                    if i in skip:
                        counters["dedup_skipped_rows"] += 1
                        continue
                    try:
                        row = proc.process(spec, rec)
                    except RowRejected as e:
                        rejected[e.reason] = rejected.get(e.reason, 0) + 1
                        continue
                    found = (ordinal, i, len(recs), rec, row)
                    break
                if found is not None or counters["records_scanned"] >= ctx.max_records:
                    break
            if counters["records_scanned"] >= ctx.max_records:
                break
            n_want = counters["records_scanned"] + ctx.heads.chunk
        source.update(counters=counters, rows_rejected=rejected, adapter_stats=adapter_stats)
        if found is None:
            raise RuntimeError(f"no training row in the first {counters['records_scanned']} records of {uri} "
                               f"(rejected={rejected}, counters={counters})")
        ordinal, row_index, rows_in_record, rec, row = found
        source.update(ordinal=ordinal, row_index=row_index, rows_in_record=rows_in_record,
                      record_first_non_blocked=(ordinal == 0 and row_index == 0))
        out["example"] = build_example(spec, rec, row, lim, ctx, proc)
        out["status"] = "ok"
    except Exception as e:  # noqa: BLE001 - one dataset must not kill the run
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1500:]
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


# =========================================================================== driver
def build_types(specs: Sequence[DatasetSpec], tok) -> dict:
    types: dict[str, dict] = {}
    for wt in sorted({s.wemm_type for s in specs}):
        members = [s for s in specs if s.wemm_type == wt]
        sigs: dict[str, list[str]] = {}
        for s in members:
            sigs.setdefault(s.modality_sig, []).append(s.name)
        by_sig = {}
        for sig, names in sorted(sigs.items(), key=lambda kv: -len(kv[1])):
            t = template_strings(tok, sig, wt)
            t["datasets"] = sorted(names)
            by_sig[sig] = t
        primary = next(iter(by_sig))
        types[wt] = {"query_template": by_sig[primary]["query"], "candidate_template": by_sig[primary]["candidate"],
                     "primary_sig": primary, "templates_by_sig": by_sig, "n_datasets": len(members),
                     "notes": TYPE_NOTES.get(wt, "")}
    return types


def load_catalog(lister: S.Lister) -> dict[str, dict]:
    try:
        text = lister.read_text(f"{L.TREE_ROOT}/CATALOG.json")
        if not text:
            return {}
        return {e["id"]: e for e in json.loads(text).get("datasets", [])}
    except Exception as e:  # noqa: BLE001
        print(f"WARNING: CATALOG.json unavailable: {e!r}", file=sys.stderr)
        return {}


def status_table(datasets: Mapping[str, Mapping]) -> str:
    lines = ["| dataset | type | sig | geometry | status | ordinal | q tokens | t tokens | negs shown | gate | note |",
             "|---|---|---|---|---|---:|---:|---:|---:|---|---|"]
    for name, d in datasets.items():
        ex, src = d.get("example") or {}, d.get("source") or {}
        gate = (src.get("gate") or {})
        gate_s = f"{gate.get('kind')}{'' if gate.get('complete') else ' (INCOMPLETE)'}" if gate else "-"
        note = d.get("error") or ""
        if d["status"] == "ok":
            c = src.get("counters") or {}
            skipped = c.get("blocked", 0) + c.get("dedup_skipped_records", 0) + c.get("adapter_no_row", 0) + \
                c.get("src_filtered", 0) + sum((src.get("rows_rejected") or {}).values())
            note = f"build {src.get('build_id')}; {skipped} record(s) skipped before it" if skipped else \
                f"build {src.get('build_id')}"
        lines.append(f"| {name} | {d['wemm_type']} | {d['modality_sig']} | {d['geometry']} | {d['status']} | "
                     f"{src.get('ordinal', '-')} | {(ex.get('query') or {}).get('n_tokens', '-')} | "
                     f"{(ex.get('target') or {}).get('n_tokens', '-')} | {len(ex.get('negatives') or [])} | {gate_s} | "
                     f"{note[:140]} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--geometries", default=DEFAULT_GEOMETRIES)
    ap.add_argument("--datasets", nargs="*", default=None, help="subset of enabled dataset ids")
    ap.add_argument("--max-records", type=int, default=256, help="records of the first shard to scan for a row")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--thumb", type=int, default=160)
    ap.add_argument("--quality", type=int, default=60)
    ap.add_argument("--status-md", default="", help="also write the markdown status table to this path")
    args = ap.parse_args(argv)

    mod = load_registry_module(args.registry)
    registry, instructions = tuple(mod.REGISTRY), dict(mod.INSTRUCTIONS)
    rhash = registry_hash(registry, instructions)
    enabled = [s for s in registry if s.enabled]
    if args.datasets:
        missing = sorted(set(args.datasets) - {s.name for s in enabled})
        if missing:
            raise SystemExit(f"not enabled / unknown: {missing}")
        enabled = [s for s in enabled if s.name in set(args.datasets)]
    geometries = load_geometry_table(args.geometries)
    tok = pf.load_tokenizer()
    with open(pf.DEFAULT_TOKENIZER_PATH, "rb") as fh:
        tok_sha = hashlib.sha256(fh.read()).hexdigest()
    lister = S.LocalGcloudLister()
    shares = capped_shares(registry, float(getattr(mod, "REFERENCE_BUDGET_PAIRS", 20_000_000)))
    ctx = Context(instructions=instructions, geometries=geometries, tok=tok, lister=lister, heads=ShardHeads(),
                  catalog=load_catalog(lister), shares=shares, max_records=args.max_records, thumb_side=args.thumb,
                  thumb_quality=args.quality)
    print(f"registry {rhash[:16]} ({len(enabled)} datasets), geometries {args.geometries}", flush=True)

    results: dict[str, dict] = {}
    t0 = time.time()
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {pool.submit(sample_dataset, s, ctx): s.name for s in enabled}
        for fut in cf.as_completed(futs):
            name = futs[fut]
            d = fut.result()
            results[name] = d
            ex = d.get("example") or {}
            print(f"[{len(results):3d}/{len(enabled)}] {name:28s} {d['status']:5s} {d['elapsed_s']:6.1f}s "
                  f"q={(ex.get('query') or {}).get('n_tokens', '-')} t={(ex.get('target') or {}).get('n_tokens', '-')} "
                  f"negs={len(ex.get('negatives') or [])} {d.get('error') or ''}", flush=True)
    datasets = {s.name: results[s.name] for s in enabled}
    mod_end = load_registry_module(args.registry)            # the registry file may be edited concurrently
    rhash_end = registry_hash(tuple(mod_end.REGISTRY), dict(mod_end.INSTRUCTIONS))
    doc = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schema_note": SCHEMA_NOTE,
        "registry_hash": rhash[:16], "registry_hash_full": rhash, "registry_path": os.path.relpath(args.registry, REPO),
        "registry_hash_at_end": rhash_end[:16],
        "n_enabled": len(enabled), "geometries_path": os.path.relpath(args.geometries, REPO),
        "visual_budget": {"default": geometries["it2t"].image_max_tokens, "doc": geometries["it2t_doc"].image_max_tokens},
        "versions": {"prompt_format": PROMPT_FORMAT_VERSION, "processor": PROCESSOR_VERSION,
                     "adapters": A.ADAPTER_VERSION, "streams": S.STREAMS_VERSION, "tokenizer_sha256": tok_sha[:16]},
        "thumbnails": {"max_side_px": args.thumb, "jpeg_quality": args.quality},
        "text_cap_chars": TEXT_CAP,
        "types": build_types(enabled, tok),
        "pooling": POOLING,
        "datasets": datasets,
        "elapsed_s": round(time.time() - t0, 1),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    n_ok = sum(1 for d in datasets.values() if d["status"] == "ok")
    print(f"\nwrote {args.out} ({os.path.getsize(args.out) / 1e6:.2f} MB): {n_ok} ok, {len(datasets) - n_ok} error, "
          f"{doc['elapsed_s']}s", flush=True)
    table = status_table(datasets)
    if args.status_md:
        with open(args.status_md, "w", encoding="utf-8") as fh:
            fh.write(table + "\n")
    print(table)
    return 0 if n_ok == len(datasets) else 1


if __name__ == "__main__":
    sys.exit(main())
