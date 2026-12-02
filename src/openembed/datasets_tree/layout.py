"""Tree layout, modes and curated metadata of every registry dataset (standard library only).

Tree (``TREE_ROOT`` = ``$B/datasets``)::

    README.md, CATALOG.json
    <category_dir>/<dataset_id>/card.json
    <category_dir>/<dataset_id>/manifest.txt          shard URIs (tree shards, or frozen originals)
    <category_dir>/<dataset_id>/shards/part-XXXXX-of-YYYYY.tfrecord   (rewritten / relocated)
    <category_dir>/<dataset_id>/removed/{contamination,duplicates,invalid}.jsonl  (rewritten)
    <category_dir>/<dataset_id>/_COMPLETE.json
    <category_dir>/<dataset_id>/vN/{manifest.txt, shards/, removed/, _COMPLETE.json}   a rebuild (card -> current)
    _hashes/<dataset_id>/<shard_basename>.jsonl.gz    per-record hashes (dedup audit; rebuilds under vN/)

``dataset_id`` is the registry name verbatim (``mmeb/ChartQA``), so a dataset lives at e.g.
``$B/datasets/qa/mmeb/ChartQA/``. Build state (plans, per-source indexes, done markers) lives under
``BUILD_ROOT`` = ``$B/v2data/datasets_tree/<build_id>/`` so the tree holds only canonical objects.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import posixpath
import re

TREE_VERSION = "wemm_datasets_tree_v1"
CARD_SCHEMA = "wemm_dataset_card_v1"
CATALOG_SCHEMA = "wemm_datasets_catalog_v1"
COMPLETE_SCHEMA = "wemm_dataset_complete_v1"

B = f"{OPENEMBED_ROOT}"
TREE_ROOT = f"{B}/datasets"
V2DATA = f"{B}/v2data"
BUILD_ROOT = f"{V2DATA}/datasets_tree"
HASHES_DIRNAME = "_hashes"
WRITE_PREFIXES = (TREE_ROOT + "/", V2DATA + "/")

BUILD_ID = "v1"
BUILD_SEED = 20260915
TARGET_SHARD_MIB = 384          # shards 256-512 MiB
MIN_SHARDS = 16                 # file-level split over 8 hosts (streams.split_mode_for: n >= 2 * hosts)

# registry category -> readable directory name
CATEGORY_DIRS: dict[str, str] = {
    "weak_caption": "caption",
    "t2t": "text",
    "t2i_i2t": "image_text",
    "knowledge_doc": "document",
    "composed_i2i": "composed",
    "grounding": "grounding",
    "classification": "classification",
    "qa": "qa",
}

MODES = ("rewritten", "relocated", "in_place", "pool", "unavailable")

# ----------------------------------------------------------------------------- modes
REWRITTEN_SMALL = (
    # mmeb/* (B1 / _hn / extra / cand directories)
    "mmeb/MSCOCO_t2i", "mmeb/MSCOCO_i2t", "mmeb/VisualNews_t2i", "mmeb/VisualNews_i2t", "mmeb/VisDial",
    "mmeb/CIRR", "mmeb/NIGHTS", "mmeb/MSCOCO_grd", "mmeb/ImageNet-1K", "mmeb/N24News", "mmeb/SUN397",
    "mmeb/VOC2007", "mmeb/HatefulMemes", "mmeb/OK-VQA", "mmeb/A-OKVQA", "mmeb/DocVQA", "mmeb/InfographicsVQA",
    "mmeb/ChartQA", "mmeb/Visual7W", "mmeb/GQA", "mmeb/TextVQA", "mmeb/ScienceQA",
    # text/*
    "text/msmarco_passage", "text/msmarco_v21", "text/hotpotqa", "text/nq", "text/gooaq", "text/paq",
    "text/allnli", "text/quora_dup",
    # ext/* (small) and doc/*
    "ext/cauldron_vqav2", "ext/cauldron_dvqa", "ext/cauldron_st_vqa", "ext/lov_ai2d", "ext/lov_tqa",
    "ext/docmatix",
    "doc/docvqa_q2page", "doc/docbank_spans", "doc/docbank_pages", "doc/colpali_train",
    # classification
    "cls/places365",
)
M5_BUILDS = ("text/fever", "text/trivia_qa")
M1_BUILDS = ("mmeb/WebQA",)
RELOCATED = ("grd/refexp_crop", "grd/oi_crop", "grd/refexp_matching")
IN_PLACE = (
    "enrich/cap_web", "enrich/cap_dense", "enrich/ret", "enrich/qa_attribute", "enrich/qa_spatial",
    "enrich/qa_object", "enrich/qa_ocr", "enrich/qa_count", "enrich/qa_state", "enrich/qa_misc",
    "edit/anyedit", "edit/aurora", "edit/crispedit", "edit/dressed", "edit/gptimageedit_hqedit",
    "edit/gptimageedit_ultraedit", "edit/hqedit", "edit/humanedit", "edit/ip2p", "edit/magicbrush", "edit/nein",
    "edit/imgedit", "edit/nhredit", "edit/nhredit2", "edit/omniedit", "edit/pica", "edit/picobanana", "edit/pipe",
    "edit/refedit", "edit/scaleedit", "edit/ultraedit", "edit/weave",
    # step 3 (2026-09-18): converted from the raw bucket with dedup baked in; read in place like the other edit corpora
    "edit/ultraedit_v2", "edit/seededit", "edit/unicedit", "edit/gptimageedit_omniedit",
    "gen/vqa", "gen/cls_attr", "gen/ocr_count_spatial", "cls/imagenet21k",
    # 2026-09-28: training splits of the held-out benchmark tasks (builders/ood_twins.py). RecordV2 shards uploaded
    # write-once to $B/v2data/ood_twins/<build>/<dataset>/<group>/ and read in place: the tree manifest lists those
    # URIs, the contamination gate is the scan of those shards (source_blocklist).
    "mmeb/EDIS", "mmeb/OVEN", "mmeb/FashionIQ", "mmeb/Country211", "mmeb/Wiki-SS-NQ",
    "kb/oven_text", "kb/infoseek", "kb/infoseek_text",
    "mmeb/VizWiz", "mmeb/Visual7W-Pointing",          # 2026-09-29, same builder and staging root
    "ext/visualnews_t2i", "ext/visualnews_i2t",       # 2026-10-02, the full VisualNews release (build b20261001)
    "ext/geode_obj", "ext/geode_country", "ext/osv5m_country", "ext/uco3d_obj",   # 2026-10-03, recognition data
    "ext/uco3d_full", "ext/country211_valid", "ext/mapqa",   # 2026-10-03 evening, build b20261004 (final run C)
    # 2026-10-10: question -> document page sets for the VisDoc push (builders/visdoc_train.py, build b20261010)
    "visdoc/colpali_pdf", "visdoc/colpali_docvqa", "visdoc/colpali_tatdqa", "visdoc/colpali_infovqa",
    "visdoc/colpali_arxivqa", "visdoc/visrag_plotqa", "visdoc/visrag_arxivqa", "visdoc/visrag_infovqa",
    "visdoc/visrag_mpdocvqa", "visdoc/visrag_slidevqa", "visdoc/visrag_chartqa", "visdoc/visrag_syn",
    "visdoc/docmatix_ir", "visdoc/vdr_en", "visdoc/vdr_es", "visdoc/vdr_it", "visdoc/vdr_de", "visdoc/vdr_fr",
    # 2026-10-12: the same-document-negative variants (builders/visdoc_train.py --negatives, build b20261012)
    "visdoc/colpali_pdf_hn", "visdoc/colpali_arxivqa_hn", "visdoc/docmatix_ir_hn", "visdoc/vdr_en_hn",
    "visdoc/vdr_es_hn", "visdoc/vdr_it_hn", "visdoc/vdr_de_hn", "visdoc/vdr_fr_hn",
    # 2026-10-24: synthetic maps in ScienceQA's map templates (builders/ood_twins.py, builds b20261024c and, for the
    # capital set with state-free questions, b20261024d)
    "ext/sqa_synth_capital", "ext/sqa_synth_state", "ext/sqa_synth_country", "ext/sqa_synth_ocean",
    "ext/sqa_synth_continent", "ext/sqa_synth_colony",
    # 2026-10-24: cross-lingual questions on the _hn pages (builders/visdoc_xling.py, build b20261024)
    "visdoc/colpali_pdf_hn_xl", "visdoc/vdr_en_hn_xl", "visdoc/docmatix_ir_hn_xl",
)
# in-place datasets rewritten into the tree later (their v1 is the frozen original manifest; the rewrite is build v2):
# ext/llavanext_vqa (2026-09-15: remove its exact second copies and its eval-twin repeats at build)
REWRITTEN_FROM_IN_PLACE = ("ext/llavanext_vqa",)
POOLS = ("recap/dc1b_raw", "recap/dc1b_dense", "recap/dc1b_short", "dfn/raw", "dfn/dense", "penguin/dense")
NEEDS_DOWNLOAD = ("text/squad", "text/eli5", "text/s2orc", "text/specter")

# WebQA M1: B1 WebQA rows are reversed and carry no target caption, and no raw MMEB-train WebQA existed anywhere we
# could read. So TIGER-Lab/MMEB-train WebQA is downloaded (2026-09-15):
# the dataset is a rewritten build (src/openembed/datasets_tree/m1.py) pending that download.
BLOCKED: dict[str, str] = {}
PENDING_NOTES: dict[str, str] = {
    "mmeb/WebQA": ("M1 rebuild (t>it targets = Wikipedia image + caption) from TIGER-Lab/MMEB-train WebQA (parquet + "
                   "images_zip/WebQA.zip); B1 WebQA is reversed and has no caption. Download approved by the user "
                   "(relayed 2026-09-15); pending the download on a central1 host, then build; stays disabled until "
                   "the contamination agent scans the tree shards."),
    "text/fever": "M5 staging from stage0/topup/retrieval/fever.parquet; stays disabled until its tree shards are scanned.",
    "text/trivia_qa": ("M5 staging from stage0/topup/retrieval/triviaqa_rc.parquet; stays disabled until its tree "
                       "shards are scanned."),
}
# built into the tree without contamination removal; the contamination agent scans the tree shards afterwards
SCAN_AFTER_BUILD = ("mmeb/WebQA", "text/fever", "text/trivia_qa")


def mode_for(dataset_id: str) -> str:
    if dataset_id in REWRITTEN_SMALL or dataset_id in M5_BUILDS or dataset_id in M1_BUILDS or \
            dataset_id in REWRITTEN_FROM_IN_PLACE:
        return "rewritten"
    if dataset_id in RELOCATED:
        return "relocated"
    if dataset_id in IN_PLACE:
        return "in_place"
    if dataset_id in POOLS:
        return "pool"
    if dataset_id in NEEDS_DOWNLOAD:
        return "unavailable"
    raise KeyError(f"{dataset_id}: no tree mode assigned")


def check_modes(dataset_ids) -> list[str]:
    """Problems with the mode tables against a registry's dataset ids (empty = consistent)."""
    ids = list(dataset_ids)
    groups = (REWRITTEN_SMALL, M5_BUILDS, M1_BUILDS, REWRITTEN_FROM_IN_PLACE, RELOCATED, IN_PLACE, POOLS, NEEDS_DOWNLOAD)
    listed = [x for g in groups for x in g]
    problems = []
    dup = sorted({x for x in listed if listed.count(x) > 1})
    if dup:
        problems.append(f"listed in several mode tables: {dup}")
    missing = sorted(set(ids) - set(listed))
    if missing:
        problems.append(f"registry datasets without a mode: {missing}")
    extra = sorted(set(listed) - set(ids))
    if extra:
        problems.append(f"mode tables name datasets not in the registry: {extra}")
    return problems


# ----------------------------------------------------------------------------- paths
def category_dir(category: str) -> str:
    try:
        return CATEGORY_DIRS[category]
    except KeyError:
        raise KeyError(f"unknown registry category {category!r}") from None


def dataset_dir(dataset_id: str, category: str, root: str = TREE_ROOT) -> str:
    if not dataset_id or dataset_id.startswith("/") or ".." in dataset_id.split("/") or dataset_id.count("/") != 1:
        raise ValueError(f"bad dataset_id {dataset_id!r}")
    return f"{root.rstrip('/')}/{category_dir(category)}/{dataset_id}"


def is_build_id(name: str) -> bool:
    return bool(re.fullmatch(r"v[1-9][0-9]*", name or ""))


def build_id_of_manifest(uri: str) -> str:
    """The build a tree manifest belongs to: ``<ds_dir>/<build_id>/manifest.txt`` -> ``build_id``, anything else
    (the dataset directory's own manifest, a legacy glob) -> ``BUILD_ID``. Lets in_place rebuilds keep their
    per-record hashes under ``hashes_dir(ds, root, build_id)`` instead of the flat v1 directory, where the lines of
    a superseded build would otherwise be read alongside the current one."""
    parts = uri.split("#")[0].rstrip("/").split("/")
    if len(parts) >= 2 and parts[-1] == "manifest.txt" and is_build_id(parts[-2]):
        return parts[-2]
    return BUILD_ID


def build_tree_dir(ds_dir: str, build_id: str = BUILD_ID) -> str:
    """Directory of one build's write-once objects (manifest.txt, shards/, removed/, _COMPLETE.json): the dataset
    directory itself for the first build (v1), ``<ds_dir>/<build_id>/`` for a rebuild. ``card.json`` always stays at
    the dataset directory and names the current build (``physical.build_id`` / ``physical.manifest``); superseded
    builds are kept (no deletes) and listed in the card's ``superseded_builds``."""
    if not is_build_id(build_id):
        raise ValueError(f"bad build_id {build_id!r}")
    return ds_dir if build_id == BUILD_ID else f"{ds_dir}/{build_id}"


def split_manifest_uri(manifest: str) -> tuple[str, str]:
    """``<ds_dir>/manifest.txt`` -> (ds_dir, "v1"); ``<ds_dir>/vN/manifest.txt`` -> (ds_dir, "vN")."""
    if not manifest.endswith("/manifest.txt"):
        raise ValueError(f"not a manifest uri: {manifest!r}")
    parent = manifest[: -len("/manifest.txt")]
    head, _, leaf = parent.rpartition("/")
    if is_build_id(leaf) and leaf != BUILD_ID and head.count("/") >= 2:
        return head, leaf
    return parent, BUILD_ID


def card_uri(ds_dir: str) -> str:
    return f"{ds_dir}/card.json"


def manifest_uri(ds_dir: str) -> str:
    return f"{ds_dir}/manifest.txt"


def complete_uri(ds_dir: str) -> str:
    return f"{ds_dir}/_COMPLETE.json"


def shards_dir(ds_dir: str) -> str:
    return f"{ds_dir}/shards"


def removed_uri(ds_dir: str, kind: str) -> str:
    if kind not in ("contamination", "duplicates", "invalid"):
        raise ValueError(f"unknown removal kind {kind!r}")
    return f"{ds_dir}/removed/{kind}.jsonl"


def shard_name(index: int, count: int) -> str:
    return f"part-{index:05d}-of-{count:05d}.tfrecord"


def hashes_dir(dataset_id: str, root: str = TREE_ROOT, build_id: str = BUILD_ID) -> str:
    """Per-record hash lines of a dataset (a rebuild's tree shards: ``<dataset_id>/<build_id>/``)."""
    base = f"{root.rstrip('/')}/{HASHES_DIRNAME}/{dataset_id}"
    if not is_build_id(build_id):
        raise ValueError(f"bad build_id {build_id!r}")
    return base if build_id == BUILD_ID else f"{base}/{build_id}"


def hashes_uri(dataset_id: str, shard_uri: str, root: str = TREE_ROOT, scheme: str = "basename",
               build_id: str = BUILD_ID) -> str:
    parts = shard_uri.rstrip("/").split("/")
    name = parts[-1] if scheme == "basename" else f"{parts[-2]}__{parts[-1]}"
    return f"{hashes_dir(dataset_id, root, build_id)}/{name}.jsonl.gz"


def build_dir(build_id: str = BUILD_ID, root: str = BUILD_ROOT) -> str:
    return f"{root.rstrip('/')}/{build_id}"


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def within_tree(uri: str, root: str = TREE_ROOT) -> bool:
    return posixpath.normpath(uri).startswith(posixpath.normpath(root) + "/")


# ----------------------------------------------------------------------------- curated metadata
# (description, upstream dataset, license or None). Licenses only where the upstream states one
# plainly; None means "see upstream" (MMEB-train mixes per-task terms; web corpora vary per image).
_MMEB = "TIGER-Lab/MMEB-train"
META: dict[str, tuple[str, str, str | None]] = {
    "enrich/cap_web": ("DataComp web alt-text -> image (enrich corpus, HTML-unescaped).",
                       "DataComp-DFN (enrich_train_v1, Gemma-annotated)", None),
    # 2026-09-28 correction: this text is NOT Gemma output. The enrich builder copies the Recap-DataComp-1B dense caption
    # through (stage0/enrich_tfrecord_reader.py: field llava_llama3_condition_True_dense_weighted_topk) and gives it to
    # Gemma only as a hint for the other families.
    "enrich/cap_dense": ("Image -> Recap-DataComp-1B dense caption (LLaVA-1.5 on LLaMA-3-8B), carried by the enrich corpus.",
                         "UCSC-VLAA/Recap-DataComp-1B", "CC BY 4.0 (captions generated with a Llama 3 based model)"),
    "enrich/ret": ("Gemma search query -> image (conf >= 0.8).", "DataComp-DFN + gemma-4-31B-it", None),
    **{f"enrich/qa_{f}": (f"Image + Gemma question -> answer, subtype {f}; sibling answers as negatives.",
                          "DataComp-DFN + gemma-4-31B-it", None)
       for f in ("attribute", "spatial", "object", "ocr", "count", "state", "misc")},
    "recap/dc1b_raw": ("Raw DataComp alt-text -> image (Recap-DataComp-1B images outside enrich).",
                       "Recap-DataComp-1B", None),
    "recap/dc1b_dense": ("Image -> LLaMA-3 dense recaption.", "Recap-DataComp-1B", None),
    "recap/dc1b_short": ("Image -> short LLaVA recaption (low weight).", "Recap-DataComp-1B", None),
    "dfn/raw": ("Raw alt-text -> image, DataComp-DFN shards beyond the cp prefix.", "DataComp-DFN", None),
    "dfn/dense": ("Image -> dense recaption, DataComp-DFN beyond the cp prefix.", "DataComp-DFN", None),
    "penguin/dense": ("Image -> Penguin dense caption (DataComp/COYO images).", "Penguin-Recap", None),
    "text/msmarco_passage": ("Web query -> MS MARCO passage, 12 curated negatives.", "MS MARCO passage",
                             "MS MARCO terms (non-commercial research)"),
    "text/msmarco_v21": ("Web query -> MS MARCO v2.1 passage, 8 lexical negatives.", "MS MARCO v2.1",
                         "MS MARCO terms (non-commercial research)"),
    "text/hotpotqa": ("Multi-hop question -> supporting paragraph, 8 negatives.", "HotpotQA", "CC BY-SA 4.0"),
    "text/nq": ("Question -> Wikipedia passage (no negatives).", "Natural Questions", "CC BY-SA 3.0"),
    "text/trivia_qa": ("Trivia question -> evidence passage (rc pull).", "TriviaQA (rc)", None),
    "text/squad": ("Question -> Wikipedia paragraph.", "SQuAD", "CC BY-SA 4.0"),
    "text/eli5": ("Question -> top-voted ELI5 answer.", "ELI5", None),
    "text/gooaq": ("Google query -> answer snippet, 8 in-corpus negatives.", "GooAQ", None),
    "text/paq": ("Generated question -> Wikipedia passage, 8 negatives.", "PAQ", None),
    "text/s2orc": ("Paper title -> abstract.", "S2ORC", None),
    "text/specter": ("Paper title -> related paper titles.", "SPECTER", None),
    "text/allnli": ("Premise -> entailed hypothesis; contradictions as negatives.", "AllNLI (SNLI + MultiNLI)", None),
    "text/quora_dup": ("Question -> duplicate question, 1 negative.", "Quora duplicate questions", None),
    "text/fever": ("Claim -> Wikipedia evidence that supports or refutes it.", "FEVER", "CC BY-SA 3.0"),
    "mmeb/MSCOCO_t2i": ("COCO caption -> image (MMEB-train, capped 50K).", f"MSCOCO via {_MMEB}", None),
    "mmeb/MSCOCO_i2t": ("COCO image -> caption.", f"MSCOCO via {_MMEB}", None),
    "mmeb/VisualNews_t2i": ("News caption -> photo (capped 50K).", f"VisualNews via {_MMEB}", None),
    "mmeb/VisualNews_i2t": ("News photo -> caption.", f"VisualNews via {_MMEB}", None),
    "mmeb/VisDial": ("Dialogue about an image -> image.", f"VisDial via {_MMEB}", "CC BY 4.0"),
    "mmeb/WebQA": ("Question -> Wikipedia image + caption.", f"WebQA via {_MMEB}", None),
    "doc/docvqa_q2page": ("Document question -> page image (DocVQA, InfographicsVQA, docmatix pages).",
                          f"DocVQA/InfographicsVQA via {_MMEB} + Docmatix", None),
    "doc/docbank_spans": ("DocBank text span -> page image (no negatives).", "DocBank", None),
    "doc/docbank_pages": ("DocBank text span -> page image, one same-paper negative page.", "DocBank", None),
    "doc/colpali_train": ("Query -> document page (ColPali train).", "vidore/colpali_train_set", None),
    "mmeb/CIRR": ("Reference image + modification -> target image; reference as negative.",
                  f"CIRR via {_MMEB}", None),
    "mmeb/NIGHTS": ("Image -> perceptually similar image.", f"NIGHTS via {_MMEB}", None),
    **{f"edit/{s}": (f"Source image + edit instruction -> edited image ({s}); source as negative.", s, None)
       for s in ("anyedit", "aurora", "crispedit", "dressed", "gptimageedit_hqedit", "gptimageedit_ultraedit",
                 "hqedit", "humanedit", "imgedit", "ip2p", "magicbrush", "nein", "nhredit", "nhredit2", "omniedit",
                 "pica", "picobanana", "pipe", "refedit", "scaleedit", "ultraedit", "weave",
                 "ultraedit_v2", "seededit", "unicedit", "gptimageedit_omniedit")},
    "mmeb/MSCOCO_grd": ("COCO image + object label -> region crop.", f"MSCOCO via {_MMEB}", None),
    "grd/refexp_crop": ("Image + referring expression -> tight crop; other regions as negatives.",
                        "LLaVA region data (COCO/VG) via stage0/v3/grounding_llava", None),
    "grd/oi_crop": ("Image + label -> largest-instance crop (OpenImages).", "Nemotron OpenImages regions", None),
    "grd/refexp_matching": ("Image + expression -> same image + another expression of the object.",
                            "LLaVA region data (COCO/VG)", None),
    "mmeb/ImageNet-1K": ("Image -> full ImageNet lemma list.", f"ImageNet-1K via {_MMEB}", None),
    "mmeb/N24News": ("News image + caption -> news domain.", f"N24News via {_MMEB}", None),
    "mmeb/SUN397": ("Scene image -> SUN397 label.", f"SUN397 via {_MMEB}", None),
    "mmeb/VOC2007": ("Image -> VOC object label.", f"VOC2007 via {_MMEB}", None),
    "mmeb/HatefulMemes": ("Meme image -> Yes/No hateful.", f"Hateful Memes via {_MMEB}", None),
    "cls/places365": ("Scene image -> Places365 label (eval spelling), 6 confusable negatives.",
                      "Places365-Standard via stage0/v3", None),
    "cls/imagenet21k": ("Image -> first WordNet lemma, sibling-synset negatives.", "ImageNet-21K via stage0/v3",
                        None),
    "mmeb/OK-VQA": ("Image + knowledge question -> answer.", f"OK-VQA via {_MMEB}", None),
    "mmeb/A-OKVQA": ("Image + knowledge question -> answer.", f"A-OKVQA via {_MMEB}", "Apache-2.0"),
    "mmeb/DocVQA": ("Document page + question -> answer.", f"DocVQA via {_MMEB}", None),
    "mmeb/InfographicsVQA": ("Infographic + question -> answer.", f"InfographicsVQA via {_MMEB}", None),
    "mmeb/ChartQA": ("Chart + question -> answer.", f"ChartQA via {_MMEB}", "GPL-3.0"),
    "mmeb/Visual7W": ("Image + question -> answer.", f"Visual7W via {_MMEB}", None),
    "mmeb/GQA": ("Image + question -> full-sentence answer.", "GQA (mmeb_extra)", "CC BY 4.0"),
    "mmeb/TextVQA": ("Image + OCR question -> answer.", "TextVQA (mmeb_extra)", "CC BY 4.0"),
    "mmeb/ScienceQA": ("Science diagram + question -> answer.", "ScienceQA (mmeb_extra)", "CC BY-NC-SA 4.0"),
    "ext/cauldron_vqav2": ("COCO image + question -> short answer (format line and period stripped).",
                           "HuggingFaceM4/the_cauldron vqav2", None),
    "ext/cauldron_dvqa": ("Synthetic bar chart + question -> answer.", "HuggingFaceM4/the_cauldron dvqa", None),
    "ext/cauldron_st_vqa": ("Scene-text image + question -> answer.", "HuggingFaceM4/the_cauldron st_vqa", None),
    "ext/lov_ai2d": ("AI2D science diagram + question -> option text; distractors as negatives.",
                     "AI2D via LLaVA-OneVision-Data", None),
    "ext/lov_tqa": ("Textbook diagram + question -> option text; distractors as negatives.",
                    "lmms-lab/LLaVA-OneVision-Data (tqa)", None),
    "ext/docmatix": ("First document page + question -> full-sentence answer.", "HuggingFaceM4/Docmatix", "MIT"),
    "ext/llavanext_vqa": ("Image + question -> answer (LLaVA-NeXT / LLaVA-1.5 mix); sibling answers as negatives.",
                          "LLaVA-NeXT + LLaVA-1.5 instruction data via stage0/v3", None),
    "gen/vqa": ("DataComp image + generated question -> answer.", "stage0/v3 vqa_generated", None),
    "gen/cls_attr": ("DataComp image + generated class/attribute question -> answer.",
                     "stage0/v3 vqa_generated", None),
    "gen/ocr_count_spatial": ("DataComp image + generated OCR/count/spatial question -> answer.",
                              "stage0/v3 vqa_generated", None),
    "mmeb/EDIS": ("News caption -> news image + headline (one row per positive).",
                  "EDIS train via TIGER-Lab/M-BEIR", "academic research only (EDIS paper)"),
    "mmeb/OVEN": ("Image + question -> the entity's Wikipedia image + summary.",
                  "OVEN train (task 8) via TIGER-Lab/M-BEIR", None),
    "kb/oven_text": ("Image + question -> a Wikipedia passage of the entity.",
                     "OVEN train (task 6) via TIGER-Lab/M-BEIR", None),
    "kb/infoseek": ("Image + question about the entity -> Wikipedia image + passage.",
                    "InfoSeek train (task 8) via TIGER-Lab/M-BEIR", None),
    "kb/infoseek_text": ("Image + question about the entity -> Wikipedia passage.",
                         "InfoSeek train (task 6) via TIGER-Lab/M-BEIR", None),
    "mmeb/FashionIQ": ("Reference garment image + style note -> target image; reference as negative.",
                       "FashionIQ train via TIGER-Lab/M-BEIR", None),
    "mmeb/Country211": ("Photo -> country name (eval spelling).", "Country211 train split (OpenAI CLIP, YFCC100M)",
                        None),
    "mmeb/Wiki-SS-NQ": ("Question -> Wikipedia page screenshot, BM25 hard-negative pages.",
                        "Tevatron/wiki-ss-nq + Tevatron/wiki-ss-corpus", None),
    "mmeb/VizWiz": ("Photo taken by a blind person + question -> the most frequent crowd answer.",
                    "VizWiz-VQA train (vizwiz.org)", "CC BY 4.0"),
    "mmeb/Visual7W-Pointing": ("Image + question -> crop of the answer box; the wrong choices as negatives.",
                               "Visual7W pointing QA, train split (images: MS COCO)", None),
    "ext/visualnews_t2i": ("News caption -> its photo.", "VisualNews full release (Liu et al. 2021)", None),
    "ext/visualnews_i2t": ("News photo -> its caption.", "VisualNews full release (Liu et al. 2021)", None),
    "ext/geode_obj": ("Everyday-object photo -> object name (40 classes).", "GeoDE (Ramaswamy et al. 2023)", "CC BY 4.0"),
    "ext/geode_country": ("Everyday-object photo -> country it was taken in.", "GeoDE (Ramaswamy et al. 2023)",
                          "CC BY 4.0"),
    "ext/osv5m_country": ("Street-level photo -> country it was taken in.", "OpenStreetView-5M (Astruc et al. 2024)",
                          "CC BY-SA 4.0"),
    "ext/uco3d_obj": ("Turn-table video frame of an object -> its category name.", "uCO3D (Liu et al. 2025)", "CC BY 4.0"),
    "ext/uco3d_full": ("Turn-table video frame of an object -> its category name (all 112 archives).",
                       "uCO3D (Liu et al. 2025)", "CC BY 4.0"),
    "ext/country211_valid": ("Photo -> country it was taken in (Country211 valid split).",
                             "Country211 (OpenAI CLIP; YFCC100M photos)", None),
    "ext/mapqa": ("US state choropleth map + question -> the states or the value range.",
                  "MapQA (Chang et al. 2022)", "CC BY-SA 4.0"),
    **{f"ext/sqa_synth_{t}": (desc, "synthetic (ours): Natural Earth maps drawn by render_sqa_maps.py",
                              "public domain map data (Natural Earth); questions ours")
       for t, desc in (("capital", "US map with one state highlighted + a question that never names it -> the capital."),
                       ("state", "US map with one state highlighted + ScienceQA's state question -> the state."),
                       ("country", "Regional map with one country highlighted + ScienceQA's question -> the country."),
                       ("ocean", "World map with one ocean highlighted + ScienceQA's question -> the ocean."),
                       ("continent", "World map with one continent highlighted + ScienceQA's question -> the continent."),
                       ("colony", "Map of the 13 colonies with one highlighted + ScienceQA's question -> the colony."))},
    **{f"{src}_xl": (f"French, Spanish or German translation of the English question -> {what} (same-document negative kept).",
                     f"{origin}; questions translated by Qwen2.5-VL-7B-Instruct (ours)", lic)
       for src, what, origin, lic in (
           ("visdoc/colpali_pdf_hn", "web PDF page", "vidore/colpali_train_set (ColPali training set)", None),
           ("visdoc/vdr_en_hn", "web PDF page", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
           ("visdoc/docmatix_ir_hn", "its Docmatix page", "Tevatron/docmatix-ir + HuggingFaceM4/Docmatix", "MIT"))},
    "visdoc/colpali_pdf": ("Question -> web PDF page (Claude-written questions).", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/colpali_docvqa": ("Question -> DocVQA page.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/colpali_tatdqa": ("Question -> TAT-DQA financial report page.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/colpali_infovqa": ("Question -> InfographicVQA infographic.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/colpali_arxivqa": ("Question -> ArxivQA figure.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/visrag_plotqa": ("Question -> PlotQA plot.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_arxivqa": ("Question -> ArxivQA figure.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_infovqa": ("Question -> InfographicVQA infographic.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_mpdocvqa": ("Question -> MP-DocVQA page.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_slidevqa": ("Question -> SlideVQA slide.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_chartqa": ("Question -> ChartQA chart.", "openbmb/VisRAG-Ret-Train-In-domain-data", None),
    "visdoc/visrag_syn": ("GPT-4o question -> textbook, paper or manual page.",
                          "openbmb/VisRAG-Ret-Train-Synthetic-data", None),
    "visdoc/docmatix_ir": ("Filtered Docmatix question -> its page (one question per page).",
                           "Tevatron/docmatix-ir + HuggingFaceM4/Docmatix", "MIT"),
    "visdoc/vdr_en": ("English question -> web PDF page.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_es": ("Spanish question -> web PDF page.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_it": ("Italian question -> web PDF page.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_de": ("German question -> web PDF page.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_fr": ("French question -> web PDF page.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    # 2026-10-12: the same-document-negative variants (builders/visdoc_train.py --negatives, build b20261012)
    "visdoc/colpali_pdf_hn": ("Question -> web PDF page (Claude-written questions). One same-document negative page per row.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/colpali_arxivqa_hn": ("Question -> ArxivQA figure. One same-document negative page per row.", "vidore/colpali_train_set (ColPali training set)", None),
    "visdoc/docmatix_ir_hn": ("Filtered Docmatix question -> its page (one question per page). One same-document negative page per row.",
                           "Tevatron/docmatix-ir + HuggingFaceM4/Docmatix", "MIT"),
    "visdoc/vdr_en_hn": ("English question -> web PDF page. One same-document negative page per row.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_es_hn": ("Spanish question -> web PDF page. One same-document negative page per row.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_it_hn": ("Italian question -> web PDF page. One same-document negative page per row.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_de_hn": ("German question -> web PDF page. One same-document negative page per row.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
    "visdoc/vdr_fr_hn": ("French question -> web PDF page. One same-document negative page per row.", "llamaindex/vdr-multilingual-train", "Apache-2.0"),
}
