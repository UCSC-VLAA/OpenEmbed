"""OpenEmbed Stage-1 dataset registry: what trains, from which shards, in what proportion.

A registry is a tuple of frozen :class:`DatasetSpec` plus an instruction table
(``key -> instruction string``). This module owns the schema and everything that is a
pure function of it:

* :func:`validate` -- structural checks (names, enums, adapter/layout/modality
  compatibility, instruction keys, exact eval-instruction equality, shares).
* :func:`registry_hash` -- the fingerprint that goes into resume state.
* :func:`category_shares` / :func:`capped_shares` / :func:`implied_epochs` -- the
  share arithmetic the step scheduler consumes.
* :func:`load_registry` -- load a registry config file by path.

Standard library only (no numpy, TensorFlow or JAX), so the scheduler, CPU tests and
offline tools can import it anywhere.

Conventions that are not obvious from the field names
-----------------------------------------------------
* ``target_share`` is a percent of *batches* (steps); only ratios matter, values are
  normalized over enabled datasets.
* A source URI may carry a record filter after ``#``: ``gs://.../dir/*.tfrecord#src=X``
  keeps only records whose ``src`` feature equals ``X`` (one physical directory feeding
  several logical datasets, e.g. the v3 text-retrieval top-up).
* ``legacy_prefix`` is an exact string removed from the front of the stored query text
  (MMEB-train rows carry their instruction baked in); ``suffix_strip_regex`` is an
  end-anchored regex removed from the query text after that (answer-format suffixes,
  or a whole random template). The registry instruction is then applied separately.
* For ``legacy6`` layout ``img_anchor`` a ``t>i`` signature is allowed only when
  ``task_subtype`` ends in ``_flip``: the stored question becomes the query and the
  stored image becomes the target (e.g. DocVQA question -> page).
* ``target_instruction_key`` names the candidate-side instruction. WeMM's eval renders TEXT
  candidates as raw text but IMAGE candidates as image + ``tgt_inst`` (+ ``" " + caption`` for
  ``*>it`` targets), so the key is required exactly when the target side has an image. The
  stored value is the eval ``tgt_inst`` after :func:`parser_target_instruction`; for ``*>it``
  targets its trailing whitespace is significant (RefCOCO-Matching renders
  ``"...expressions:  \\"x\\""`` with two spaces), which is the only case where an instruction
  may end in whitespace.
* ``geometry`` is the static batch shape (one compiled program) the dataset trains in; the
  shapes themselves live in ``openembed.geometry``. ``shuffle_buffer`` is the per-dataset shuffle
  buffer in records (0 = loader default); large for class/image-contiguous shards.
"""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
import math
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping, Sequence

FORMAT_VERSION = "wemm_registry_v1"

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_REGISTRY_PATH = "configs/openembed/stage1_registry.py"

CATEGORIES = ("weak_caption", "t2t", "t2i_i2t", "knowledge_doc", "composed_i2i",
              "grounding", "classification", "qa")
OPENEMBED_TYPES = ("weak", "caption", "retrieval", "classification", "qa", "graded")
MODALITY_SIGS = ("t>t", "i>t", "it>t", "t>i", "it>i", "i>i", "t>it", "it>it")
ADAPTERS = ("legacy6", "distill", "v3", "enrich", "v2native", "caption_pool")

# What each legacy6 layout physically stores (verified by reading records)
# and therefore which directions it can emit.
#   img_anchor   jpg = query image, query_text = [prefix+]query, text = text target
#   t2i_in_jpg   jpg = TARGET image, text = [prefix+]query, query_text empty (reversed)
#   text_anchor  jpg empty, query_text = query, text = text target (or cand_jpg image)
#   img2img      jpg = query image, query_text = [prefix+]modifier, cand_jpg = target
LEGACY6_LAYOUT_SIGS: dict[str, tuple[str, ...]] = {
    "img_anchor": ("i>t", "it>t"),
    "t2i_in_jpg": ("t>i",),
    "text_anchor": ("t>t", "t>i"),
    "img2img": ("i>i", "it>i"),
}
LEGACY6_LAYOUTS = tuple(LEGACY6_LAYOUT_SIGS)
FLIP_SUFFIX = "_flip"

ADAPTER_SIGS: dict[str, tuple[str, ...]] = {
    "legacy6": tuple(sorted({s for v in LEGACY6_LAYOUT_SIGS.values() for s in v})),
    "distill": ("i>t", "it>t"),
    "v3": ("i>t", "it>t", "t>t", "t>i"),
    "enrich": ("t>i", "i>t", "it>t"),
    "v2native": MODALITY_SIGS,
    # Raw web-caption corpora read in place (Recap-DataComp-1B, DataComp-DFN, Penguin-Recap):
    # one record per image, the caption field is chosen per dataset (DatasetSpec.notes).
    "caption_pool": ("t>i", "i>t"),
}

# enrich_train_v1 subtype vocabulary (stage0/enrich_corpus_builder.py SUBTYPES, id order)
ENRICH_QA_SUBTYPES = ("object", "attribute", "count", "spatial", "action", "state", "ocr",
                      "entity", "knowledge", "other")
ENRICH_QA_GROUPS = {"misc": ("action", "entity", "knowledge", "other")}
ENRICH_FAMILY_SIGS: dict[str, tuple[str, ...]] = {
    "cap_web": ("t>i", "i>t"),
    "cap_dense": ("i>t", "t>i"),
    "ret": ("t>i",),
    **{f"qa_{s}": ("it>t",) for s in ENRICH_QA_SUBTYPES + tuple(ENRICH_QA_GROUPS)},
}

# Where hard negatives come from (neg_primary / neg_fallback).
NEG_SOURCES = {
    "neg_text": "the record's \\x1f-joined neg_text list",
    "cand_texts": "distill candidates (slot 0 is the positive; slots 1.. are negatives)",
    "label_pool": "other class labels of the same dataset",
    "source_image": "the query's own source image as an image negative (composed retrieval)",
    "cand_neg_jpg": "the record's cand_neg_jpg image list",
    "sibling_qa": "answers to the other questions on the same image (enrich)",
    "mined": "mined side-car negatives keyed by record_key (M4/M6, not built yet)",
    # RecordV2-native (v2native shards, e.g. the M2 grounding builds)
    "neg_images": "RecordV2 neg_images list (image negatives, e.g. other-region crops)",
    "neg_texts": "RecordV2 neg_texts list (for it>it rows each pairs with the shared target image)",
}

LABEL_MAPS = {
    "places365_eval": "v3 'bus station indoor' -> eval 'bus_station-indoor' via the 365 "
                      "eval labels normalized by '_'/'-' -> ' ' (injective, verified)",
    "strip_trailing_period": "drop one trailing '.' from short answers ('Yes.' -> 'Yes')",
    "mcq_letter_to_option": "replace an option letter target with its option text parsed "
                            "from the 'Choices:' block, removing that block from the query",
}

SOURCE_FILTER_KEYS = ("src",)

# Static batch geometries (``openembed.geometry`` owns the shapes) and the modality signatures each
# may host. ``*_doc`` = document / chart datasets (their own per-image token budget, 1280 in
# stage 1 vs 1024 for every other image geometry); ``*_large`` = the regular budget with a larger
# capacity tier (rows whose documents carry several large images, e.g. high-resolution edit triplets);
# ``*_hn`` = the datasets that ship MINED IMAGE negatives (P0-b). Those rows need (1 + k) candidate
# columns each instead of 1, and a packed step is bounded by rows = min(geo.rows, geo.cols / (1 + k)),
# so they cannot share a geometry with datasets that ship none: static shapes mean every member pays
# the columns and the vision slots, filled or not (measured 2026-09-19).
GEOMETRY_SIGS: dict[str, tuple[str, ...]] = {
    "t2t": ("t>t",),
    "it2t": ("i>t", "it>t"),
    "it2t_doc": ("i>t", "it>t"),
    "t2i": ("t>i", "t>it"),
    "t2i_doc": ("t>i", "t>it"),
    "t2i_neg_doc": ("t>i", "t>it"),     # 2026-10-12: t2i_doc at 256 rows, one explicit negative page per row
    "it2i": ("it>i", "i>i", "it>it"),
    "it2i_large": ("it>i", "i>i", "it>it"),
    "t2i_hn": ("t>i", "t>it"),
    "it2i_hn": ("it>i", "i>i", "it>it"),
    # Length tiers (2026-09-20): the short members of a geometry, packed into a smaller static capacity. Same
    # modality signatures, same rows and cols as the parent -- only the token budget shrinks. See
    # configs/openembed/stage1_registry.py SMALL_TIER for the membership and why.
    "t2t_s": ("t>t",),
    "it2t_s": ("i>t", "it>t"),
    "t2i_s": ("t>i", "t>it"),
    "it2i_s": ("it>i", "i>i", "it>it"),
}
GEOMETRY_IDS = tuple(GEOMETRY_SIGS)

# Bin tiers (2026-09-23): "<family>__b<n_bins>" is geometry <family> with FEWER token bins and every other dimension
# unchanged -- rows, cols, document slots, vision buckets, image budget, bin length -- so a tier can only remove
# padding, never a row, a column or a negative. Why: a geometry's LLM capacity is computed on every step whether it is
# filled or not (production it2t_s: cls/places365 at 24% token fill 3.81 s/step, enrich/cap_dense at 65% 3.85 s), and
# one dataset's per-step demand is stable (CV 0.1-4%), so a dataset on a tier sized to its own demand saves the
# padding outright. The id carries n_bins, so it is self-describing. Shapes: configs/openembed/geometries_stage1.py;
# membership: configs/openembed/stage1_registry.py BIN_TIER; sizing: src/openembed/tools/tier_check.py (real data path).
TIER_SEP = "__b"


def geometry_family(gid: str) -> str:
    """Base geometry of a bin tier ("it2i_large__b300" -> "it2i_large"); any other id maps to itself."""
    base, sep, n_bins = str(gid).partition(TIER_SEP)
    return base if sep and n_bins.isdigit() and base in GEOMETRY_SIGS else gid


def tier_bins(gid: str) -> int | None:
    """n_bins of a bin tier id, None for a base geometry."""
    base, sep, n_bins = str(gid).partition(TIER_SEP)
    return int(n_bins) if sep and n_bins.isdigit() and base in GEOMETRY_SIGS else None


def is_geometry_id(gid) -> bool:
    return isinstance(gid, str) and geometry_family(gid) in GEOMETRY_SIGS


def geometry_sigs(gid) -> tuple[str, ...]:
    """Modality signatures geometry ``gid`` (base or bin tier) may host."""
    return GEOMETRY_SIGS[geometry_family(gid)]

IMAGE_1_PLACEHOLDER = "<|image_1|>"

_NAME_RE = re.compile(r"^[a-z0-9_]+/[A-Za-z0-9_.+\-]+$")

_FLOAT_FIELDS = ("target_share", "epochs_cap")
_INT_FIELDS = ("rows", "k_train_text", "k_train_image", "shuffle_buffer")


class RegistryError(ValueError):
    """Raised by validate / capped_shares with every problem found."""


@dataclass(frozen=True)
class DatasetSpec:
    """One logical training dataset. See the module docstring for conventions."""

    name: str                       # dataset_id, e.g. "mmeb/ChartQA"
    category: str                   # one of CATEGORIES
    wemm_type: str                  # one of OPENEMBED_TYPES
    task_subtype: str
    modality_sig: str               # one of MODALITY_SIGS, query>target
    adapter: str                    # one of ADAPTERS
    layout: str | None              # legacy6 only: one of LEGACY6_LAYOUTS
    sources: tuple[str, ...]        # gs:// globs / dirs / manifest URIs (+ '#src=' filter)
    enrich_family: str | None       # enrich only: cap_web | cap_dense | ret | qa_<subtype>
    instruction_key: str            # key into the instruction table
    legacy_prefix: str = ""
    suffix_strip_regex: str = ""
    label_map: str | None = None    # one of LABEL_MAPS
    eval_twin: str | None = None    # MMEB-v2 task name whose qry_inst this must equal
    rows: int = 0
    rows_exact: bool = False
    target_share: float = 0.0       # percent of batches (relative)
    epochs_cap: float = 6.0
    neg_primary: str | None = None  # one of NEG_SOURCES
    neg_fallback: str | None = None
    k_train_text: int = 0
    k_train_image: int = 0
    target_dedup: bool = False
    answer_norm: bool = False       # loss-time candidate key uses records.answer_norm_text (short answers)
    group_key_field: str | None = None
    enabled: bool = True
    notes: str = ""
    target_instruction_key: str | None = None   # candidate instruction; required iff target has an image
    geometry: str | None = None                 # one of GEOMETRY_IDS or a bin tier of one; required when enabled
    shuffle_buffer: int = 0                     # records; 0 = loader default


# --------------------------------------------------------------------------- helpers
def target_has_image(modality_sig: str) -> bool:
    """``*>i`` / ``*>it``: the candidate carries an image (and therefore a target instruction)."""
    return modality_sig.split(">")[-1] in ("i", "it")


def target_has_text(modality_sig: str) -> bool:
    """``*>t`` / ``*>it``: the candidate carries text."""
    return "t" in modality_sig.split(">")[-1]


def parser_target_instruction(tgt_inst: str, *, with_text: bool) -> str:
    """The part of an MMEB ``tgt_inst`` that WeMM's image_t2i / image_i2i_vg parsers render.

    The parser builds ``"<|image_pad|> " + inst [+ " " + caption]`` with
    ``inst = tgt_inst.replace("<|image_1|>", "")``, applies ``.replace(" \\n", "\\n")`` and the
    processor strips the text item. Leading whitespace therefore never survives, and trailing
    whitespace survives only when a caption follows (``with_text``); e.g. RefCOCO-Matching's
    ``"...expressions: "`` renders as ``"...expressions:  <caption>"``.
    """
    s = tgt_inst.replace(IMAGE_1_PLACEHOLDER, "").replace(" \n", "\n").lstrip()
    return s if with_text else s.rstrip()
def parse_source(uri: str) -> tuple[str, dict[str, str]]:
    """'gs://a/b/*.tfrecord#src=x' -> ('gs://a/b/*.tfrecord', {'src': 'x'})."""
    base, sep, frag = uri.partition("#")
    filters: dict[str, str] = {}
    if sep:
        for part in frag.split("&"):
            key, eq, val = part.partition("=")
            if not eq or not key or not val:
                raise RegistryError(f"bad source filter {part!r} in {uri!r}")
            filters[key] = val
    return base, filters


def _spec_fields(spec) -> tuple[str, ...]:
    return tuple(f.name for f in dataclasses.fields(spec))


_SPEC_FIELD_NAMES = tuple(f.name for f in dataclasses.fields(DatasetSpec))


def _is_spec(obj) -> bool:
    # Tolerate the same class loaded under another module name (src.wemm vs wemm).
    return isinstance(obj, DatasetSpec) or (
        dataclasses.is_dataclass(obj) and not isinstance(obj, type)
        and type(obj).__name__ == "DatasetSpec" and _spec_fields(obj) == _SPEC_FIELD_NAMES)


def spec_to_dict(spec: DatasetSpec) -> dict:
    """Canonical plain-JSON form of a spec (tuples -> lists, numeric types normalized)."""
    out = {}
    for name in _SPEC_FIELD_NAMES:
        val = getattr(spec, name)
        if name == "sources":
            val = list(val)
        elif name in _FLOAT_FIELDS:
            val = float(val)
        elif name in _INT_FIELDS:
            val = int(val)
        out[name] = val
    return out


def _finite_number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


# --------------------------------------------------------------------------- validate
def _target_key_usage(registry: Sequence[DatasetSpec]) -> tuple[set[str], set[str], set[str]]:
    """(keys used as query instructions, target keys used by *>it specs, target keys used by *>i specs)."""
    q_keys, t_text, t_img = set(), set(), set()
    for spec in registry:
        if not _is_spec(spec):
            continue
        if isinstance(spec.instruction_key, str):
            q_keys.add(spec.instruction_key)
        tk = getattr(spec, "target_instruction_key", None)
        if isinstance(tk, str) and isinstance(spec.modality_sig, str) and spec.modality_sig in MODALITY_SIGS:
            (t_text if target_has_text(spec.modality_sig) else t_img).add(tk)
    return q_keys, t_text, t_img


def validate(registry: Sequence[DatasetSpec], instructions: Mapping[str, str],
             eval_qry_inst: Mapping[str, str] | None = None, *,
             instruction_eval_tasks: Mapping[str, Iterable[str]] | None = None,
             eval_tgt_inst: Mapping[str, str] | None = None,
             target_instruction_eval_tasks: Mapping[str, Iterable[str]] | None = None) -> None:
    """Raise RegistryError listing every problem; return None when the registry is valid.

    ``eval_qry_inst`` maps MMEB task -> the harness instruction (``qry_inst`` with the
    ``<|image_1|>`` placeholder removed and stripped). When given, every spec with an
    ``eval_twin`` must use an instruction string exactly equal to it. The optional
    ``instruction_eval_tasks`` maps instruction key -> tasks it must equal, which also
    covers eval strings used by datasets that are not twins (e.g. edits using CIRR's).

    ``eval_tgt_inst`` maps MMEB task -> the RAW eval ``tgt_inst`` (placeholder and whitespace
    included). When given, every image-target eval twin must use a target instruction equal to
    ``parser_target_instruction(raw, with_text=<target has text>)``;
    ``target_instruction_eval_tasks`` (key -> tasks) does the same for keys shared with tasks
    that have no training twin. With both tables given, a non-twin spec whose query
    instruction key is bound to eval tasks (``instruction_eval_tasks``) whose candidates are
    images must also use those tasks' target instruction (e.g. doc page retrieval borrowing
    Wiki-SS-NQ's query instruction borrows its ``"Represent the given image"`` too).
    """
    errors: list[str] = []
    err = errors.append

    if not isinstance(instructions, Mapping):
        raise RegistryError("instructions must be a mapping key -> string")
    for s_ in registry:                     # answer_norm rewrites the TEXT half of the candidate key
        if s_.answer_norm and not target_has_text(s_.modality_sig):
            err(f"{s_.name}: answer_norm needs a text target, not {s_.modality_sig}")
    q_keys, t_text_keys, t_img_keys = _target_key_usage(registry)
    bound_keys = set(instruction_eval_tasks or ())
    # keys that only ever precede a caption (*>it targets): trailing whitespace is rendered
    trailing_ok = t_text_keys - q_keys - t_img_keys - bound_keys
    # keys that only ever describe a bare image candidate may be the empty string (2026-10-10: the MMEB-V2 VisDoc
    # harness gives its candidate pages no text at all; image_t2i with an empty instruction renders exactly that)
    empty_ok = t_img_keys - q_keys - t_text_keys
    for key, text in instructions.items():
        if not isinstance(key, str) or not key:
            err(f"instruction key {key!r} is not a non-empty string")
        if isinstance(text, str) and text == "" and key in empty_ok:
            continue
        if not isinstance(text, str) or not text.strip():
            err(f"instruction {key!r} is empty or not a string")
        elif key in trailing_ok:
            if text != text.lstrip():
                err(f"instruction {key!r} has leading whitespace (the processor strips it)")
        elif text != text.strip():
            err(f"instruction {key!r} has leading/trailing whitespace (the harness strips it)")

    seen: set[str] = set()
    for idx, spec in enumerate(registry):
        if not _is_spec(spec):
            err(f"registry[{idx}] is not a DatasetSpec: {type(spec).__name__}")
            continue
        n = spec.name if isinstance(spec.name, str) else repr(spec.name)
        where = f"{n}:"
        if not isinstance(spec.name, str) or not _NAME_RE.match(spec.name):
            err(f"{where} name must look like 'family/name'")
        if spec.name in seen:
            err(f"{where} duplicate name")
        seen.add(spec.name)

        if spec.category not in CATEGORIES:
            err(f"{where} category {spec.category!r} not in {CATEGORIES}")
        if spec.wemm_type not in OPENEMBED_TYPES:
            err(f"{where} wemm_type {spec.wemm_type!r} not in {OPENEMBED_TYPES}")
        if spec.modality_sig not in MODALITY_SIGS:
            err(f"{where} modality_sig {spec.modality_sig!r} not in {MODALITY_SIGS}")
        if not isinstance(spec.task_subtype, str) or not spec.task_subtype:
            err(f"{where} task_subtype must be a non-empty string")

        # adapter / layout / modality compatibility
        if spec.adapter not in ADAPTERS:
            err(f"{where} adapter {spec.adapter!r} not in {ADAPTERS}")
        elif spec.adapter == "legacy6":
            if spec.layout not in LEGACY6_LAYOUT_SIGS:
                err(f"{where} legacy6 needs layout in {LEGACY6_LAYOUTS}, got {spec.layout!r}")
            else:
                ok = spec.modality_sig in LEGACY6_LAYOUT_SIGS[spec.layout]
                flip = (spec.layout == "img_anchor" and spec.modality_sig == "t>i"
                        and str(spec.task_subtype).endswith(FLIP_SUFFIX))
                if not (ok or flip):
                    err(f"{where} layout {spec.layout} cannot emit {spec.modality_sig} "
                        f"(allowed {LEGACY6_LAYOUT_SIGS[spec.layout]}; img_anchor t>i needs "
                        f"task_subtype ending '{FLIP_SUFFIX}')")
        else:
            if spec.layout is not None:
                err(f"{where} layout is only meaningful for legacy6 (got {spec.layout!r})")
            if spec.modality_sig not in ADAPTER_SIGS[spec.adapter]:
                err(f"{where} adapter {spec.adapter} cannot emit {spec.modality_sig}")

        if spec.adapter == "enrich":
            fam_sigs = ENRICH_FAMILY_SIGS.get(spec.enrich_family or "")
            if fam_sigs is None:
                err(f"{where} enrich_family {spec.enrich_family!r} not in "
                    f"{sorted(ENRICH_FAMILY_SIGS)}")
            elif spec.modality_sig not in fam_sigs:
                err(f"{where} enrich_family {spec.enrich_family} cannot emit {spec.modality_sig}")
        elif spec.enrich_family is not None:
            err(f"{where} enrich_family set but adapter is {spec.adapter}")
        if spec.adapter in ("enrich", "v2native") and (spec.legacy_prefix or spec.suffix_strip_regex):
            err(f"{where} adapter {spec.adapter} has no baked text to strip")

        # sources
        if not isinstance(spec.sources, tuple) or not spec.sources:
            err(f"{where} sources must be a non-empty tuple")
        else:
            if len(set(spec.sources)) != len(spec.sources):
                err(f"{where} duplicate source")
            for src in spec.sources:
                if not isinstance(src, str) or not src.startswith("gs://"):
                    err(f"{where} source {src!r} is not a gs:// URI")
                    continue
                try:
                    _, filt = parse_source(src)
                except RegistryError as e:
                    err(f"{where} {e}")
                    continue
                for key in filt:
                    if key not in SOURCE_FILTER_KEYS:
                        err(f"{where} unknown source filter key {key!r}")

        # instructions
        if spec.instruction_key not in instructions:
            err(f"{where} instruction_key {spec.instruction_key!r} missing from instructions")
        elif spec.eval_twin is not None and eval_qry_inst is not None:
            if spec.eval_twin not in eval_qry_inst:
                err(f"{where} eval_twin {spec.eval_twin!r} not in eval_qry_inst")
            elif instructions[spec.instruction_key] != eval_qry_inst[spec.eval_twin]:
                err(f"{where} instruction {spec.instruction_key!r}="
                    f"{instructions[spec.instruction_key]!r} != eval qry_inst of "
                    f"{spec.eval_twin}={eval_qry_inst[spec.eval_twin]!r}")
        if spec.eval_twin is not None and not isinstance(spec.eval_twin, str):
            err(f"{where} eval_twin must be a string or None")

        # target instruction (candidate side)
        tkey = spec.target_instruction_key
        sig_ok = spec.modality_sig in MODALITY_SIGS
        if tkey is not None and not isinstance(tkey, str):
            err(f"{where} target_instruction_key must be a string or None")
        elif sig_ok and target_has_image(spec.modality_sig):
            if tkey is None:
                err(f"{where} image target ({spec.modality_sig}) needs a target_instruction_key "
                    f"(WeMM renders image candidates as image + tgt_inst)")
            elif tkey not in instructions:
                err(f"{where} target_instruction_key {tkey!r} missing from instructions")
            elif spec.eval_twin is not None and eval_tgt_inst is not None:
                if spec.eval_twin not in eval_tgt_inst:
                    err(f"{where} eval_twin {spec.eval_twin!r} not in eval_tgt_inst")
                else:
                    want = parser_target_instruction(eval_tgt_inst[spec.eval_twin],
                                                     with_text=target_has_text(spec.modality_sig))
                    if not want:
                        err(f"{where} eval twin {spec.eval_twin} has no tgt_inst but the target is an image")
                    elif instructions[tkey] != want:
                        err(f"{where} target instruction {tkey!r}={instructions[tkey]!r} != eval tgt_inst of "
                            f"{spec.eval_twin} after parser normalization={want!r}")
        elif sig_ok and tkey is not None:
            err(f"{where} text target ({spec.modality_sig}) must not have a target_instruction_key "
                f"(WeMM renders text candidates as raw text)")

        # geometry / shuffle buffer
        geo = spec.geometry
        if geo is not None and not is_geometry_id(geo):
            err(f"{where} geometry {geo!r} not in {GEOMETRY_IDS} (or a '<id>{TIER_SEP}<n_bins>' tier of one)")
        elif geo is not None and sig_ok and spec.modality_sig not in geometry_sigs(geo):
            err(f"{where} geometry {geo} cannot host {spec.modality_sig} (allowed {geometry_sigs(geo)})")
        elif geo is None and spec.enabled is True:
            err(f"{where} enabled dataset needs a geometry in {GEOMETRY_IDS}")
        sb = spec.shuffle_buffer
        if not isinstance(sb, int) or isinstance(sb, bool) or sb < 0:
            err(f"{where} shuffle_buffer must be a non-negative int")

        # text surgery
        if not isinstance(spec.legacy_prefix, str):
            err(f"{where} legacy_prefix must be a string")
        if spec.suffix_strip_regex:
            try:
                re.compile(spec.suffix_strip_regex)
            except re.error as e:
                err(f"{where} suffix_strip_regex does not compile: {e}")
            if not spec.suffix_strip_regex.endswith("$"):
                err(f"{where} suffix_strip_regex must be end-anchored with '$'")
        if spec.label_map is not None and spec.label_map not in LABEL_MAPS:
            err(f"{where} label_map {spec.label_map!r} not in {sorted(LABEL_MAPS)}")

        # numbers
        if not isinstance(spec.rows, int) or isinstance(spec.rows, bool) or spec.rows < 0:
            err(f"{where} rows must be a non-negative int")
        if not _finite_number(spec.target_share) or spec.target_share < 0:
            err(f"{where} target_share must be a finite number >= 0")
        if not _finite_number(spec.epochs_cap) or spec.epochs_cap <= 0:
            err(f"{where} epochs_cap must be a finite number > 0")
        for fld in ("k_train_text", "k_train_image"):
            val = getattr(spec, fld)
            if not isinstance(val, int) or isinstance(val, bool) or val < 0:
                err(f"{where} {fld} must be a non-negative int")
        if spec.enabled:
            if _finite_number(spec.target_share) and spec.target_share <= 0:
                err(f"{where} enabled dataset needs target_share > 0")
            if isinstance(spec.rows, int) and spec.rows <= 0:
                err(f"{where} enabled dataset needs rows > 0 (epoch caps divide by rows)")

        # negatives
        for fld in ("neg_primary", "neg_fallback"):
            val = getattr(spec, fld)
            if val is not None and val not in NEG_SOURCES:
                err(f"{where} {fld} {val!r} not in {sorted(NEG_SOURCES)}")
        if spec.neg_fallback is not None and spec.neg_primary is None:
            err(f"{where} neg_fallback without neg_primary")
        k_total = (spec.k_train_text if isinstance(spec.k_train_text, int) else 0) + \
                  (spec.k_train_image if isinstance(spec.k_train_image, int) else 0)
        if (k_total > 0) != (spec.neg_primary is not None):
            err(f"{where} neg_primary must be set exactly when k_train_text + k_train_image > 0")

        for fld in ("rows_exact", "target_dedup", "enabled"):
            if not isinstance(getattr(spec, fld), bool):
                err(f"{where} {fld} must be a bool")
        if spec.group_key_field is not None and not isinstance(spec.group_key_field, str):
            err(f"{where} group_key_field must be a string or None")
        if not isinstance(spec.notes, str):
            err(f"{where} notes must be a string")

    if instruction_eval_tasks is not None:
        for key, tasks in instruction_eval_tasks.items():
            if key not in instructions:
                err(f"instruction_eval_tasks: {key!r} missing from instructions")
                continue
            if eval_qry_inst is None:
                err("instruction_eval_tasks given without eval_qry_inst")
                break
            for task in tasks:
                if task not in eval_qry_inst:
                    err(f"instruction_eval_tasks: task {task!r} not in eval_qry_inst")
                elif instructions[key] != eval_qry_inst[task]:
                    err(f"instruction {key!r}={instructions[key]!r} != eval qry_inst of "
                        f"{task}={eval_qry_inst[task]!r}")

    if target_instruction_eval_tasks is not None:
        task_to_tkey: dict[str, str] = {}
        for key, tasks in target_instruction_eval_tasks.items():
            if key not in instructions:
                err(f"target_instruction_eval_tasks: {key!r} missing from instructions")
                continue
            if eval_tgt_inst is None:
                err("target_instruction_eval_tasks given without eval_tgt_inst")
                break
            with_text = key in t_text_keys
            for task in tasks:
                task_to_tkey[task] = key
                if task not in eval_tgt_inst:
                    err(f"target_instruction_eval_tasks: task {task!r} not in eval_tgt_inst")
                    continue
                want = parser_target_instruction(eval_tgt_inst[task], with_text=with_text)
                if instructions[key] != want:
                    err(f"target instruction {key!r}={instructions[key]!r} != eval tgt_inst of "
                        f"{task} after parser normalization={want!r}")
        # non-twins that borrow an eval task's query instruction borrow its target instruction too
        if instruction_eval_tasks is not None:
            for spec in registry:
                if not _is_spec(spec) or spec.eval_twin is not None or spec.modality_sig not in MODALITY_SIGS:
                    continue
                if not target_has_image(spec.modality_sig) or spec.target_instruction_key is None:
                    continue
                img_tasks = [t for t in instruction_eval_tasks.get(spec.instruction_key, ())
                             if t in task_to_tkey]
                wanted = {task_to_tkey[t] for t in img_tasks}
                if len(wanted) == 1 and spec.target_instruction_key not in wanted:
                    err(f"{spec.name}: borrows the query instruction of {img_tasks} and must borrow its "
                        f"target instruction {sorted(wanted)[0]!r}, not {spec.target_instruction_key!r}")

    if errors:
        raise RegistryError(f"{len(errors)} registry problem(s):\n  - " + "\n  - ".join(errors))


# --------------------------------------------------------------------------- hashing
def registry_hash(registry: Sequence[DatasetSpec], instructions: Mapping[str, str]) -> str:
    """sha256 over canonical JSON (sorted keys) of FORMAT_VERSION, all specs (in registry
    order, disabled ones included) and the full instruction table."""
    payload = {
        "format_version": FORMAT_VERSION,
        "instructions": {str(k): v for k, v in instructions.items()},
        "registry": [spec_to_dict(s) for s in registry],
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- shares
def _enabled(registry: Sequence[DatasetSpec]) -> list[DatasetSpec]:
    return [s for s in registry if s.enabled]


def category_shares(registry: Sequence[DatasetSpec], *, enabled_only: bool = True
                    ) -> dict[str, float]:
    """Category -> fraction of target share (normalized to sum 1; every category listed)."""
    specs = _enabled(registry) if enabled_only else list(registry)
    total = sum(float(s.target_share) for s in specs)
    out = {c: 0.0 for c in CATEGORIES}
    if total <= 0:
        return out
    for s in specs:
        out[s.category] += float(s.target_share) / total
    return out


def capped_shares(registry: Sequence[DatasetSpec], budget_pairs: float, *,
                  tol: float = 1e-12) -> dict[str, float]:
    """Enabled dataset name -> final share of batches after epoch caps (sums to 1).

    share_i starts at target_share_i normalized over enabled datasets and is capped at
    ``epochs_cap_i * rows_i / budget_pairs``. Excess from capped datasets goes first to
    the uncapped datasets of the same category in proportion to their current shares,
    then (when a category has none left) to all uncapped datasets in proportion to their
    current shares. Repeats until no share exceeds its cap. Raises RegistryError when the
    caps cannot hold the budget.
    """
    if not _finite_number(budget_pairs) or budget_pairs <= 0:
        raise RegistryError(f"budget_pairs must be > 0, got {budget_pairs!r}")
    specs = _enabled(registry)
    if not specs:
        raise RegistryError("no enabled datasets")
    total = sum(float(s.target_share) for s in specs)
    if total <= 0:
        raise RegistryError("enabled target_share sums to 0")
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise RegistryError("duplicate dataset names")
    cat = {s.name: s.category for s in specs}
    cap = {s.name: float(s.epochs_cap) * float(s.rows) / float(budget_pairs) for s in specs}
    if sum(cap.values()) < 1.0 - 1e-9:
        raise RegistryError(
            f"infeasible: epoch caps hold only {sum(cap.values()):.6f} of the budget "
            f"({budget_pairs:,.0f} pairs); raise caps/rows or lower the budget")
    share = {s.name: float(s.target_share) / total for s in specs}
    capped: set[str] = set()

    for _ in range(len(specs) + 1):
        over = [n for n in names if n not in capped and share[n] - cap[n] > tol]
        if not over:
            break
        excess_by_cat: dict[str, float] = defaultdict(float)
        for n in over:
            excess_by_cat[cat[n]] += share[n] - cap[n]
            share[n] = cap[n]
            capped.add(n)
        pool = 0.0
        for c, ex in excess_by_cat.items():
            recv = [n for n in names if cat[n] == c and n not in capped]
            weight = sum(share[n] for n in recv)
            if recv and weight > 0:
                for n in recv:
                    share[n] += ex * share[n] / weight
            else:
                pool += ex
        if pool > 0:
            recv = [n for n in names if n not in capped]
            weight = sum(share[n] for n in recv)
            if not recv or weight <= 0:
                raise RegistryError("infeasible: every dataset is capped before the budget is filled")
            for n in recv:
                share[n] += pool * share[n] / weight
    else:  # pragma: no cover - each pass caps at least one new dataset
        raise RegistryError("capped_shares did not converge")

    # absorb float drift in the uncapped datasets so the result sums to 1. The capped shares are summed in the
    # registry's order: summed over the set `capped`, the order of that float sum followed the process's string-hash
    # seed (PYTHONHASHSEED), so two processes of one recipe could get shares a few ulps apart (another
    # shares_digest, and a resume refused)
    uncapped = [n for n in names if n not in capped]
    if uncapped:
        resid = 1.0 - sum(share[n] for n in names if n in capped)
        weight = sum(share[n] for n in uncapped)
        if weight > 0:
            for n in uncapped:
                share[n] *= resid / weight
    s = sum(share.values())
    if abs(s - 1.0) > 1e-9:
        raise RegistryError(f"shares sum to {s!r}, expected 1")
    return {n: share[n] for n in names}


def implied_epochs(registry: Sequence[DatasetSpec], shares: Mapping[str, float],
                   budget_pairs: float) -> dict[str, float]:
    """Dataset name -> epochs implied by ``shares`` at ``budget_pairs`` seen pairs."""
    rows = {s.name: s.rows for s in registry}
    return {n: (sh * budget_pairs / rows[n] if rows.get(n) else math.inf)
            for n, sh in shares.items()}


# --------------------------------------------------------------------------- loading
def _resolve(path: str) -> str:
    if os.path.isabs(path) or os.path.exists(path):
        return os.path.abspath(path)
    return os.path.join(REPO_ROOT, path)


def load_registry_module(path: str = DEFAULT_REGISTRY_PATH):
    """Execute a registry config file (by path) and return the module object."""
    full = _resolve(path)
    if not os.path.exists(full):
        raise FileNotFoundError(full)
    mod_name = "wemm_registry_config_" + hashlib.sha1(full.encode()).hexdigest()[:12]
    spec = importlib.util.spec_from_file_location(mod_name, full)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load registry config {full}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_registry(path: str = DEFAULT_REGISTRY_PATH
                  ) -> tuple[tuple[DatasetSpec, ...], dict[str, str]]:
    """Load ``(REGISTRY, INSTRUCTIONS)`` from a registry config file."""
    module = load_registry_module(path)
    return tuple(module.REGISTRY), dict(module.INSTRUCTIONS)
