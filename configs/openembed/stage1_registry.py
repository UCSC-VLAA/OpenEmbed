"""OpenEmbed Stage-1 dataset registry, v1.

Every row count, prefix, layout and flag below was checked by reading records
with src/openembed/tools/tfrecord_peek.py.

* ``target_share`` = percent of batches at the 20M-pair reference budget (relative; the
  scheduler normalizes over enabled datasets). Disabled rows keep their design share so the
  intent stays recorded.
* ``epochs_cap`` = 6 for eval twins (and as the default elsewhere; nothing else binds at 20M).
* ``rows_exact`` = True only for counts read record-by-record (by the audit, the 2026-08-13
  phase4 per-shard count, or a build log); everything else is an estimate.
* ``group_key_field``: ``sha1:<field>`` = content hash of that image field; ``uid``/``wnid``
  = record fields.
* Source URIs may end in ``#src=<value>`` to keep only records with that ``src``.
* ``V2DATA`` paths are the planned outputs of builds M1/M2/M5; they do not exist yet and
  every dataset reading them is disabled.

Loaded by path: ``openembed.registry.load_registry("configs/openembed/stage1_registry.py")``.
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import dataclasses
import math
import os
import sys

_SRC = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from openembed.registry import TIER_SEP, DatasetSpec, target_has_text  # noqa: E402

B = f"{OPENEMBED_ROOT}"
S = f"{B}/OpenEmbed-Stage2-Data"
V3 = f"{B}/stage0/v3"
V2DATA = f"{B}/v2data"                    # planned M1/M2/M5 outputs (not written yet)
OOD_TWINS = f"{V2DATA}/ood_twins/b20260928"   # builders/ood_twins.py uploads (training splits of held-out tasks)
OOD_TWINS_VN = f"{V2DATA}/ood_twins/b20261001"   # the full VisualNews release, same builder (2026-10-01)
OOD_TWINS_RECOG = f"{V2DATA}/ood_twins/b20261003"   # recognition data for ObjectNet / Country211 (2026-10-03)
OOD_TWINS_MORE = f"{V2DATA}/ood_twins/b20261004"    # more recognition / map data: uCO3D full, Country211 valid, MapQA
OOD_TWINS_SQA = f"{V2DATA}/ood_twins/b20261024c"    # synthetic ScienceQA map-template sets (2026-10-24)
OOD_TWINS_SQA_CAPITAL = f"{V2DATA}/ood_twins/b20261024d"   # their capital set rebuilt with state-free questions
VISDOC_TRAIN = f"{V2DATA}/visdoc_train/b20261010"   # builders/visdoc_train.py uploads (VisDoc push, 2026-10-10)
VISDOC_TRAIN_HN = f"{V2DATA}/visdoc_train/b20261012"   # the same-document-negative variants (--negatives, 2026-10-12)
VISDOC_XLING = f"{V2DATA}/visdoc_xling/b20261024"   # cross-lingual questions on the _hn pages (builders/visdoc_xling.py)

REFERENCE_BUDGET_PAIRS = 20_000_000
EVAL_TWIN_EPOCHS_CAP = 6.0
DEFAULT_EPOCHS_CAP = 6.0

# --------------------------------------------------------------------------- eval strings
# MMEB-v2 image tasks as evaluated by the official harness: `qry_inst` of the HF dataset
# ziyjiang/MMEB_Test_Instruct (config=<task>, split=test) after
# `.replace("<|image_1|>", "").strip()` (Qwen3-VL-Embedding
# src/evaluation/mmeb_v2/data/datasets/image_*.py). Fetched 2026-09-14 from
# https://datasets-server.huggingface.co/rows?dataset=ziyjiang/MMEB_Test_Instruct&config=<task>&split=test&offset={0,500}&length={3,2}
# (5 rows per task; every task has exactly one distinct qry_inst). Generated from the
# fetched JSON, not retyped. NOTE: the harness later appends "." when the instruction does
# not end in punctuation (qwen3_vl_embedding.py:231-234); these are the pre-append strings.
EVAL_QRY_INST: dict[str, str] = {
    'ImageNet-1K': 'Represent the given image for classification',
    'ImageNet-A': 'Represent the given image for classification',
    'ImageNet-R': 'Represent the given image for classification',
    'ObjectNet': 'Identify the object shown in the image',
    'Country211': 'Identify the country depicted in the image',
    'N24News': 'Represent the given news image with the following caption for domain classification:',
    'HatefulMemes': 'Represent the given image for binary classification to determine whether it constitutes hateful speech or not',
    'VOC2007': 'Identify the object shown in the image',
    'SUN397': 'Identify the scene shown in the image',
    'Place365': 'Identify the scene shown in the image',
    'OK-VQA': 'Represent the given image with the following question:',
    'A-OKVQA': 'Represent the given image with the following question:',
    'DocVQA': 'Represent the given image with the following question:',
    'InfographicsVQA': 'Represent the given image with the following question:',
    'ChartQA': 'Represent the given image with the following question:',
    'Visual7W': 'Represent the given image with the following question:',
    'ScienceQA': 'Represent the given image with the following question:',
    'VizWiz': 'Represent the given image with the following question:',
    'GQA': 'Represent the given image with the following question:',
    'TextVQA': 'Represent the given image with the following question:',
    'VisDial': 'Represent the given dialogue about an image, which is used for image retrieval:',
    'CIRR': 'Given an image, find a similar everyday image with the described changes:',
    'VisualNews_t2i': 'Retrieve an image of this news caption.',
    'VisualNews_i2t': 'Find a caption for the news in the given photo.',
    'MSCOCO_t2i': 'Find me an everyday image that matches the given caption:',
    'MSCOCO_i2t': 'Find an image caption describing the given everyday image.',
    'NIGHTS': 'Find a day-to-day image that looks similar to the provided image.',
    'WebQA': 'Find a Wikipedia image that answers this question:',
    'FashionIQ': 'Find an image to match the fashion image and style note:',
    'Wiki-SS-NQ': 'Find the document image that can answer the given query:',
    'OVEN': 'Retrieve a Wikipedia image-description pair that provides evidence for the question of this image:',
    'EDIS': 'Find a news image that matches the provided caption:',
    'MSCOCO': 'Crop the image to to isolate the object labeled as',
    'RefCOCO': 'Select the portion of the image that follows the language expressions.',
    'RefCOCO-Matching': 'Select the portion of the image that follows the language expressions:',
    'Visual7W-Pointing': 'Select the portion of the image that answers the question',
}

# `tgt_inst` from the same rows (placeholder removed, stripped). In the Qwen3-VL-Embedding harness
# (historical ruler) all five image loaders comment the candidate instruction out, so candidates
# are encoded with the embedder default "Represent the user's input." (models.py:48,
# arguments.py:15-18). WeMM's own mmeb_v3_eval pipeline (the ruler of the new line, gate G1) DOES
# render image candidates as image + tgt_inst; see EVAL_TGT_INST_RAW / TARGET_INSTRUCTIONS below.
EVAL_TGT_INST: dict[str, str] = {
    'ImageNet-1K': '',
    'ImageNet-A': '',
    'ImageNet-R': '',
    'ObjectNet': '',
    'Country211': '',
    'N24News': '',
    'HatefulMemes': '',
    'VOC2007': '',
    'SUN397': '',
    'Place365': '',
    'OK-VQA': '',
    'A-OKVQA': '',
    'DocVQA': '',
    'InfographicsVQA': '',
    'ChartQA': '',
    'Visual7W': '',
    'ScienceQA': '',
    'VizWiz': '',
    'GQA': '',
    'TextVQA': '',
    'VisDial': 'Represent the given image',
    'CIRR': 'Represent the given image.',
    'VisualNews_t2i': 'Represent the given image.',
    'VisualNews_i2t': '',
    'MSCOCO_t2i': 'Represent the given image.',
    'MSCOCO_i2t': '',
    'NIGHTS': 'Represent the given image.',
    'WebQA': 'Represent the given Wikipedia image with related text information:',
    'FashionIQ': 'Represent the given image.',
    'Wiki-SS-NQ': 'Represent the given image',
    'OVEN': 'Represent the given Wikipedia image with related text information:',
    'EDIS': 'Represent the given image with related text information:',
    'MSCOCO': 'Represent the given cropped image of the object',
    'RefCOCO': 'Represent the given cropped image of the object',
    'RefCOCO-Matching': 'Select the portion of the image that follows the language expressions:',
    'Visual7W-Pointing': 'Represent the given cropped image of the object',
}

# RAW `tgt_inst` exactly as stored in the MMEB test rows (placeholder + whitespace kept), copied
# from tests/fixtures/wemm_prompt_goldens.json (generated from WeMM's real parsers on eval-host;
# every task has one distinct value). The whitespace matters when a caption follows: WeMM's
# image_t2i / image_i2i_vg parsers render `inst + " " + caption`, so RefCOCO-Matching candidates read
# 'Select the portion of the image that follows the language expressions:  "<expr>"' (two spaces).
EVAL_TGT_INST_RAW: dict[str, str] = {
    'ImageNet-1K': '',
    'ImageNet-A': '',
    'ImageNet-R': '',
    'ObjectNet': '',
    'Country211': '',
    'N24News': '',
    'HatefulMemes': '',
    'VOC2007': '',
    'SUN397': '',
    'Place365': '',
    'OK-VQA': '',
    'A-OKVQA': '',
    'DocVQA': '',
    'InfographicsVQA': '',
    'ChartQA': '',
    'Visual7W': '',
    'ScienceQA': '',
    'VizWiz': '',
    'GQA': '',
    'TextVQA': '',
    'VisDial': '<|image_1|>\nRepresent the given image',
    'CIRR': '<|image_1|>\nRepresent the given image.\n',
    'VisualNews_t2i': '<|image_1|>\nRepresent the given image.\n',
    'VisualNews_i2t': '',
    'MSCOCO_t2i': '<|image_1|>\nRepresent the given image.\n',
    'MSCOCO_i2t': '',
    'NIGHTS': '<|image_1|>\nRepresent the given image.\n',
    'WebQA': '<|image_1|>\nRepresent the given Wikipedia image with related text information:',
    'FashionIQ': '<|image_1|>\nRepresent the given image.\n',
    'Wiki-SS-NQ': '<|image_1|>\nRepresent the given image\n',
    'OVEN': '<|image_1|>\nRepresent the given Wikipedia image with related text information:',
    'EDIS': '<|image_1|>\nRepresent the given image with related text information:',
    'MSCOCO': '<|image_1|>\nRepresent the given cropped image of the object',
    'RefCOCO': '<|image_1|>\nRepresent the given cropped image of the object',
    'RefCOCO-Matching': '<|image_1|>\nSelect the portion of the image that follows the language expressions: ',
    'Visual7W-Pointing': '<|image_1|>\nRepresent the given cropped image of the object',
}

# --------------------------------------------------------------------------- instructions
INSTRUCTIONS: dict[str, str] = {
    # eval-twin strings (must equal EVAL_QRY_INST exactly; enforced by validate)
    "I-CLS": "Represent the given image for classification",
    "I-N24": "Represent the given news image with the following caption for domain classification:",
    "I-HM": "Represent the given image for binary classification to determine whether it constitutes hateful speech or not",
    "I-OBJ": "Identify the object shown in the image",
    "I-SCENE": "Identify the scene shown in the image",
    "I-COUNTRY": "Identify the country depicted in the image",
    "I-VQA": "Represent the given image with the following question:",
    "I-COCOi2t": "Find an image caption describing the given everyday image.",
    "I-VNi2t": "Find a caption for the news in the given photo.",
    "I-VISDIAL": "Represent the given dialogue about an image, which is used for image retrieval:",
    "I-COCOt2i": "Find me an everyday image that matches the given caption:",
    "I-VNt2i": "Retrieve an image of this news caption.",
    "I-WEBQA": "Find a Wikipedia image that answers this question:",
    "I-EDIS": "Find a news image that matches the provided caption:",
    "I-WIKISS": "Find the document image that can answer the given query:",
    "I-CIRR": "Given an image, find a similar everyday image with the described changes:",
    "I-NIGHTS": "Find a day-to-day image that looks similar to the provided image.",
    "I-FIQ": "Find an image to match the fashion image and style note:",
    "I-OVEN": "Retrieve a Wikipedia image-description pair that provides evidence for the question of this image:",
    "I-COCOGRD": "Crop the image to to isolate the object labeled as",   # eval typo is real
    "I-REFCOCO": "Select the portion of the image that follows the language expressions.",
    "I-REFM": "Select the portion of the image that follows the language expressions:",
    "I-V7WP": "Select the portion of the image that answers the question",
    # non-eval strings
    "N-WEBTXT": "Find an image that matches the given text:",
    "N-DENSE": "Find a detailed caption describing the given image.",
    "N-SEARCH": "Find an image that matches the given search query:",
    "N-MARCO": "Given a web search query, retrieve relevant passages that answer the query:",
    "N-HOTPOT": "Given a multi-hop question, retrieve documents that can help answer the question:",
    "N-WIKIQA": "Given a question, retrieve Wikipedia passages that answer the question:",
    "N-ELI5": "Given a question, retrieve the highest voted answers from the ELI5 forum:",
    "N-GOOAQ": "Given a web search query, retrieve the answer snippet:",
    "N-S2ORC": "Given a paper title, retrieve the paper abstract:",
    "N-SPECTER": "Given a paper title, retrieve titles of related papers:",
    "N-NLI": "Given a premise, retrieve a hypothesis that is entailed by the premise:",
    "N-QUORA": "Given a question, retrieve questions that are semantically equivalent to it:",
    "N-FEVER": "Given a claim, retrieve documents that support or refute the claim:",
    "N-DOCSPAN": "Find the document page that contains the given text:",
    "N-WIKIPARA": "Retrieve a Wikipedia paragraph that provides an answer to the given query about the image:",
    # MMEB-V2 VisDoc eval strings (2026-10-10, VisDoc push): the query instruction of the harness's vidore / visrag
    # datasets (TASK_INST_QRY, period included; the harness composes "<instruction> <query>"), rendered byte for byte
    # by parser kind image_t2i. The 36 image tasks never use it.
    "V-VISDOC": "Find a document image that matches the given query.",
    # target (candidate-side) instructions: image candidates only. Value = eval tgt_inst after
    # registry.parser_target_instruction; T-REFM keeps its trailing space (a caption follows).
    "T-IMG": "Represent the given image.",
    "T-IMG-NP": "Represent the given image",
    # VisDoc candidates are bare pages: the harness gives them no instruction, so the training target carries no text
    # either (image_t2i with an empty instruction renders the eval candidate byte for byte; 2026-10-10).
    "T-NONE": "",
    "T-CROP": "Represent the given cropped image of the object",
    "T-WIKI-IT": "Represent the given Wikipedia image with related text information:",
    "T-IT": "Represent the given image with related text information:",
    "T-REFM": "Select the portion of the image that follows the language expressions: ",
}

# Every target-instruction key -> the MMEB tasks whose tgt_inst it must equal (after parser
# normalization). Covers all 14 image-candidate tasks exactly once. Defaults for image-target
# datasets without an eval correspondence: T-IMG (generic), T-CROP (crop grounding).
TARGET_INSTRUCTION_EVAL_TASKS: dict[str, tuple[str, ...]] = {
    "T-IMG": ("MSCOCO_t2i", "VisualNews_t2i", "CIRR", "NIGHTS", "FashionIQ"),
    "T-IMG-NP": ("VisDial", "Wiki-SS-NQ"),
    "T-CROP": ("MSCOCO", "RefCOCO", "Visual7W-Pointing"),
    "T-WIKI-IT": ("WebQA", "OVEN"),
    "T-IT": ("EDIS",),
    "T-REFM": ("RefCOCO-Matching",),
}

# modality signature -> default geometry (openembed.geometry owns the shapes); capacity tiers (it2i_large)
# are set per spec.
DEFAULT_GEOMETRY: dict[str, str] = {
    "t>t": "t2t", "i>t": "it2t", "it>t": "it2t", "t>i": "t2i", "t>it": "t2i",
    "it>i": "it2i", "i>i": "it2i", "it>it": "it2i",
}

# Document / chart datasets (2026-09-15: 1280 merged tokens per image for these, 1024 for
# every other image dataset; the budget lives on the geometry, so membership = the *_doc geometries).
# Derived from the registry's own task_subtype labels, never set per spec by hand:
#   doc_vqa / chart_vqa:           DocVQA, InfographicsVQA, docmatix (ChartQA, cauldron DVQA: exceptions below)
#   q2page_flip / q2page / span2page: doc q->page flip, ColPali pages, DocBank spans/pages
# Not by category: knowledge_doc also holds WebQA (Wikipedia photos). Natural-image OCR (TextVQA, ST-VQA,
# enrich/gen OCR), diagrams (lov_tqa, ScienceQA) and the mixed OneVision VQA stay at 1024
# (after a review of the borderline cases).
DOC_CHART_SUBTYPES = frozenset({"doc_vqa", "chart_vqa", "q2page_flip", "q2page", "span2page"})
DOC_GEOMETRY: dict[str, str] = {"i>t": "it2t_doc", "it>t": "it2t_doc", "t>i": "t2i_doc", "t>it": "t2i_doc"}
# Explicit exceptions to the subtype rule (2026-09-15): regular geometry, 1024 budget.
# Measured image tokens per image (<= 1000-record samples):
# ChartQA p50/p95/p99 425/750/875, cauldron DVQA 196 on every row, identical at 1024 and 1280.
DOC_CHART_EXCEPTIONS: dict[str, str] = {
    "mmeb/ChartQA": "images never exceed 1024 tokens in measurements; moved for compute",
    "ext/cauldron_dvqa": "images never exceed 1024 tokens in measurements; moved for compute",
}


def is_doc_chart(category: str, subtype: str, name: str | None = None) -> bool:
    return subtype in DOC_CHART_SUBTYPES and name not in DOC_CHART_EXCEPTIONS

# Every eval-derived instruction key -> the MMEB tasks whose qry_inst it must equal. Covers
# all 36 image tasks exactly once, including tasks with no training twin.
INSTRUCTION_EVAL_TASKS: dict[str, tuple[str, ...]] = {
    "I-CLS": ("ImageNet-1K", "ImageNet-A", "ImageNet-R"),
    "I-N24": ("N24News",),
    "I-HM": ("HatefulMemes",),
    "I-OBJ": ("VOC2007", "ObjectNet"),
    "I-SCENE": ("SUN397", "Place365"),
    "I-COUNTRY": ("Country211",),
    "I-VQA": ("OK-VQA", "A-OKVQA", "DocVQA", "InfographicsVQA", "ChartQA", "Visual7W",
              "ScienceQA", "VizWiz", "GQA", "TextVQA"),
    "I-COCOi2t": ("MSCOCO_i2t",),
    "I-VNi2t": ("VisualNews_i2t",),
    "I-VISDIAL": ("VisDial",),
    "I-COCOt2i": ("MSCOCO_t2i",),
    "I-VNt2i": ("VisualNews_t2i",),
    "I-WEBQA": ("WebQA",),
    "I-EDIS": ("EDIS",),
    "I-WIKISS": ("Wiki-SS-NQ",),
    "I-CIRR": ("CIRR",),
    "I-NIGHTS": ("NIGHTS",),
    "I-FIQ": ("FashionIQ",),
    "I-OVEN": ("OVEN",),
    "I-COCOGRD": ("MSCOCO",),
    "I-REFCOCO": ("RefCOCO",),
    "I-REFM": ("RefCOCO-Matching",),
    "I-V7WP": ("Visual7W-Pointing",),
}

# --------------------------------------------------------------------------- baked text
# Exact strings found at the front of stored query text (audit §records (b)). Whole-field
# ones leave an empty query text after stripping.
P_VQA = "Represent the given image with the following question: "
P_N24 = "Represent the given news image with the following caption for domain classification: "
P_COCO_T2I = "Find me an everyday image that matches the given caption: "
P_VN_T2I = "Retrieve an image of this news caption. "
P_VISDIAL = "Represent the given dialogue about an image, which is used for image retrieval: "
P_CIRR = "Given an image, find a similar everyday image with the described changes: "
P_COCO_GRD = "Select the portion of the image that isolates the object labeled as "  # leaves '"dog"'
P_CLS = "Represent the given image for classification"
P_HM = ("Represent the given image for binary classification to determine whether it "
        "constitutes hateful speech or not")
P_SCENE = "Identify the scene shown in the image"
P_OBJ = "Identify the object shown in the image"
P_COCO_I2T = "Find an image caption describing the given everyday image."
P_VN_I2T = "Find a caption for the news in the given photo."
P_NIGHTS = "Find a day-to-day image that looks similar to the provided image."
P_V3_TXT = "Find the passage that answers this question: "

# end-anchored strips (whole random template, or an answer-format line)
RX_PLACES_TEMPLATES = (r"^(?:What kind of place is shown in this image\?|"
                       r"Identify the scene in this photo\.|Where was this picture taken\?)$")
RX_IN21K_TEMPLATES = (r"^(?:What object is shown in this image\?|"
                      r"Identify the main subject of this photo\.|What is this a picture of\?)$")
RX_LAST_LINE = r"\n[^\n]*$"
RX_LLAVA_SHORT = r"\nAnswer the question using a single word or phrase\.$"


# --------------------------------------------------------------------------- length tiers
# A geometry's static token capacity is set by its LONGEST member, and the spread inside a geometry is
# large: `it2t` reserves 442,368 tokens/host because mmeb/TextVQA needs 426,446 (p99), while 27 of its 33
# members fit in 163,840. Every step of those 27 therefore computes ~74% padding. These sets move the
# short members to a smaller tier of the SAME geometry -- `rows` (4096 global) and `cols` (the candidate
# columns, i.e. the negatives) are unchanged, so the batch and the contrastive difficulty are identical;
# only the padding goes away. Guard when validating: rows_dropped ~ 0 and fill_rows == 100%.
# Membership from the measured p99 step tokens, cut share-optimally
# (src/openembed/tools/measure_lengths.py --from-json re-derives the capacities).
# The two *_doc geometries are deliberately NOT split: they are already 85-96% full and splitting them
# would save ~0.8% of the weighted total for two more compiled programs.
SMALL_TIER: dict[str, str] = {
    # it2t -> it2t_s: cap 163,840 vs 442,368; 27 datasets, 35.5% of the mixture, 57% off this geometry
    'cls/imagenet21k': 'it2t' + "_s",
    'cls/places365': 'it2t' + "_s",
    'enrich/cap_dense': 'it2t' + "_s",
    'enrich/qa_attribute': 'it2t' + "_s",
    'enrich/qa_count': 'it2t' + "_s",
    'enrich/qa_misc': 'it2t' + "_s",
    'enrich/qa_object': 'it2t' + "_s",
    'enrich/qa_ocr': 'it2t' + "_s",
    'enrich/qa_spatial': 'it2t' + "_s",
    'enrich/qa_state': 'it2t' + "_s",
    'ext/cauldron_dvqa': 'it2t' + "_s",
    'ext/cauldron_st_vqa': 'it2t' + "_s",
    'ext/cauldron_vqav2': 'it2t' + "_s",
    'ext/llavanext_vqa': 'it2t' + "_s",
    'ext/lov_tqa': 'it2t' + "_s",
    'gen/cls_attr': 'it2t' + "_s",
    'gen/ocr_count_spatial': 'it2t' + "_s",
    'gen/vqa': 'it2t' + "_s",
    'mmeb/A-OKVQA': 'it2t' + "_s",
    'mmeb/GQA': 'it2t' + "_s",
    'mmeb/ImageNet-1K': 'it2t' + "_s",
    'mmeb/MSCOCO_i2t': 'it2t' + "_s",
    'mmeb/OK-VQA': 'it2t' + "_s",
    'mmeb/ScienceQA': 'it2t' + "_s",
    'mmeb/VOC2007': 'it2t' + "_s",
    'mmeb/Visual7W': 'it2t' + "_s",
    'mmeb/VisualNews_i2t': 'it2t' + "_s",
    'ext/visualnews_i2t': 'it2t' + "_s",
    # t2i -> t2i_s: cap 90,112 vs 245,760; 5 datasets, 17.4% of the mixture, 58% off this geometry
    'enrich/cap_web': 't2i' + "_s",
    'enrich/ret': 't2i' + "_s",
    'mmeb/MSCOCO_t2i': 't2i' + "_s",
    'mmeb/VisualNews_t2i': 't2i' + "_s",
    'ext/visualnews_t2i': 't2i' + "_s",
    'mmeb/WebQA': 't2i' + "_s",
    # it2i -> it2i_s: cap 262,144 vs 589,824; 4 datasets, 5.0% of the mixture, 28% off this geometry
    'grd/refexp_crop': 'it2i' + "_s",
    'mmeb/CIRR': 'it2i' + "_s",
    'mmeb/MSCOCO_grd': 'it2i' + "_s",
    'mmeb/NIGHTS': 'it2i' + "_s",
    # it2i_large is deliberately NOT split. Measured on the pod 2026-09-20: its tier shipped only
    # 320 of 512 rows for edit/weave (244 carried, token fill 84.9%) -- the bootstrap that sized it
    # under-estimated, and a short step means a SMALLER contrastive batch, which is the one thing
    # these tiers must not do. Growing it to fit 512 rows needs micro-batches 5 instead of 3, and
    # it is 1.9% of the mixture, so the remaining gain is noise. Trust the loader over the bootstrap.
    # t2t -> t2t_s: cap 133,120 vs 712,704; 5 datasets, 3.3% of the mixture, 33% off this geometry
    'text/allnli': 't2t' + "_s",
    'text/fever': 't2t' + "_s",
    'text/nq': 't2t' + "_s",
    'text/quora_dup': 't2t' + "_s",
    'text/trivia_qa': 't2t' + "_s",
    # 2026-09-28, training splits of the held-out tasks (enabled 2026-09-28). Bootstrap p99 step tokens per
    # host: EDIS 88k (WebQA 88k), Country211 100k, FashionIQ 156k
    # (CIRR 168k), OVEN 166k, InfoSeek 183k. M-BEIR images are 256 px on the short side, about 90 tokens each.
    # tier_check.py replayed the real loader on each of them before they were enabled (smallest bin count that still
    # ships every row, of the tier's bins): EDIS 24 of 28,
    # Country211 28 of 44, FashionIQ 40 of 68, OVEN 44 of 68, InfoSeek 48 of 68, oven_text 32 of 44,
    # infoseek_text 36 of 44.
    'mmeb/EDIS': 't2i' + "_s",
    'mmeb/Country211': 'it2t' + "_s",
    'ext/country211_valid': 'it2t' + "_s",   # 2026-10-03: the same photos as mmeb/Country211's train split
    'mmeb/FashionIQ': 'it2i' + "_s",
    'mmeb/OVEN': 'it2i' + "_s",
    'kb/infoseek': 'it2i' + "_s",
    'kb/oven_text': 'it2t' + "_s",          # 128k
    'kb/infoseek_text': 'it2t' + "_s",      # 131k
    # 2026-09-29: 4 images per row (query, answer crop, 2 wrong-choice crops), query image about 190 tokens, crops
    # about 72. Loader replay: 512 rows on every step,
    # 238k tokens, 2,030 images, 1,530 columns, smallest bin count 60 of 68.
    'mmeb/Visual7W-Pointing': 'it2i' + "_s",
}

# --------------------------------------------------------------------------- bin tiers (2026-09-23)
# dataset -> n_bins of its bin tier "<geometry>__b<n_bins>" (registry.TIER_SEP): the geometry it already has (after
# SMALL_TIER) with fewer token bins and every other dimension unchanged -- same rows (4096 global), same columns and
# negatives, same vision slots -- so only padding goes away. The tier shapes are configs/openembed/geometries_stage1.py
# BIN_TIERS. Unlike the 2026-09-20 tiers this is NOT sized from a bootstrap of the first records of 3 shards (stale for
# 14 datasets, edit/weave 3.2x): src/openembed/tools/tier_check.py replays the real loader on each dataset and counts, per
# candidate bin count, whether every step still ships all 512 rows.
# OPENEMBED_BIN_TIERS=0 puts every dataset back on its family (the A/B arm "off", scripts/train_multihost.sh tier_ab).
# It changes dataset -> geometry, so it changes the registry hash and the loader fingerprint: not a resume-time knob.
BIN_TIERS_ON = os.environ.get("OPENEMBED_BIN_TIERS", "1") != "0"
BIN_TIER: dict[str, int] = {
    # it2i_large__b128
    'edit/aurora': 128,
    # it2i_large__b304
    'edit/magicbrush': 304,
    'edit/picobanana': 304,
    'edit/seededit': 304,
    # it2i_large__b400
    'edit/dressed': 400,
    'edit/gptimageedit_hqedit': 400,
    'edit/gptimageedit_omniedit': 400,
    'edit/hqedit': 400,
    'edit/humanedit': 400,
    'edit/nhredit': 400,
    'edit/pica': 400,
    'edit/scaleedit': 400,
    # it2i_large__b420
    'edit/imgedit': 420,
    'edit/nhredit2': 420,
    'edit/omniedit': 420,
    # it2i_large__b480
    'edit/crispedit': 480,
    'edit/weave': 480,
    # t2i_doc__b112
    'doc/docbank_spans': 112,
    # t2i_doc__b176
    'doc/colpali_train': 176,
    'doc/docvqa_q2page': 176,
    # mmeb/Wiki-SS-NQ (enabled 2026-09-28) stays on t2i_doc (224 bins) for its first run: tier_check.py needs 132 bins,
    # so t2i_doc__b176 would hold it, but at 18 of 2000 steps the saving is about 0.2% of the run. Candidate for the
    # scale stage.
    # it2t_s__b28
    'cls/places365': 28,
    'enrich/qa_attribute': 28,
    'enrich/qa_count': 28,
    'enrich/qa_misc': 28,
    'enrich/qa_object': 28,
    'enrich/qa_ocr': 28,
    'enrich/qa_spatial': 28,
    'enrich/qa_state': 28,
    'ext/lov_tqa': 28,
    'mmeb/MSCOCO_i2t': 28,
    'mmeb/ScienceQA': 28,
    'mmeb/VOC2007': 28,
    'mmeb/VisualNews_i2t': 28,
    # it2t_s__b36
    'cls/imagenet21k': 36,
    'enrich/cap_dense': 36,
    'ext/cauldron_dvqa': 36,
    'gen/cls_attr': 36,
    'gen/ocr_count_spatial': 36,
    'gen/vqa': 36,
    'mmeb/GQA': 36,
    'mmeb/ImageNet-1K': 36,
    # t2t__b256
    'text/gooaq': 256,
    'text/hotpotqa': 256,
    'text/msmarco_v21': 256,
    # it2i__b120
    'edit/anyedit': 120,
    'edit/gptimageedit_ultraedit': 120,
    'edit/ip2p': 120,
    'edit/nein': 120,
    'edit/pipe': 120,
    'edit/ultraedit_v2': 120,
    # it2i__b168  # MORE bins: token tail 1.8 sd from it2i's 144 (max step 98% full)
    'grd/refexp_matching': 168,
    # it2t__b128  # MORE bins: every photo uses the full image budget, 512 rows overflow it2t's 112 bins
    'mmeb/VizWiz': 128,
    # 2026-10-03: full-size phone photos / video frames, same reason (loader replay at 128 bins: min feasible GeoDE
    # 112-120, uCO3D 112; at 112 bins GeoDE does not ship 512 rows)
    'ext/geode_obj': 128,
    'ext/geode_country': 128,
    'ext/uco3d_full': 128,       # 2026-10-03 evening: the same frames over all archives (ext/uco3d_obj, now disabled, was here)
    # it2t__b80
    'ext/lov_ai2d': 80,
    'ext/osv5m_country': 80,     # 2026-10-03: street-view thumbnails, min feasible 56 at 512 rows
    'mmeb/ChartQA': 80,
    'mmeb/HatefulMemes': 80,
    'mmeb/N24News': 80,
    'mmeb/SUN397': 80,
    # it2i_s__b80  # MORE bins (+ it2i_s cols/docs/slots): overflowed it2i_s in production
    'grd/refexp_crop': 80,
}


# --------------------------------------------------------------------------- constructors
def _spec(name, category, wemm_type, subtype, sig, adapter, layout, sources, instr, *,
          enrich_family=None, **kw):
    kw.setdefault("epochs_cap", DEFAULT_EPOCHS_CAP)
    if is_doc_chart(category, subtype, name):
        # 2026-10-12: another *_doc geometry may be named explicitly (t2i_neg_doc for the visdoc/*_hn sets, whose rows
        # carry an explicit negative page); the default stays DOC_GEOMETRY[sig]
        if sig not in DOC_GEOMETRY or not kw.get("geometry", DOC_GEOMETRY[sig]).endswith("_doc"):
            raise ValueError(f"{name}: document/chart dataset ({category}/{subtype}, {sig}) needs a *_doc geometry")
        kw.setdefault("geometry", DOC_GEOMETRY[sig])
    kw.setdefault("geometry", DEFAULT_GEOMETRY[sig])
    if name in SMALL_TIER and kw["geometry"] + "_s" == SMALL_TIER[name]:
        kw["geometry"] = SMALL_TIER[name]
    if name in BIN_TIER and BIN_TIERS_ON:
        kw["geometry"] = f"{kw['geometry']}{TIER_SEP}{BIN_TIER[name]}"
    kw.setdefault("target_instruction_key", "T-IMG" if sig.split(">")[1] in ("i", "it") else None)
    return DatasetSpec(name=name, category=category, wemm_type=wemm_type, task_subtype=subtype,
                       modality_sig=sig, adapter=adapter, layout=layout, sources=tuple(sources),
                       enrich_family=enrich_family, instruction_key=instr, **kw)


def _legacy(name, category, wemm_type, subtype, sig, layout, sources, instr, **kw):
    return _spec(name, category, wemm_type, subtype, sig, "legacy6", layout, sources, instr, **kw)


def _twin(name, category, wemm_type, subtype, sig, layout, sources, instr, eval_twin, **kw):
    kw.setdefault("epochs_cap", EVAL_TWIN_EPOCHS_CAP)
    return _legacy(name, category, wemm_type, subtype, sig, layout, sources, instr,
                   eval_twin=eval_twin, **kw)


def _v3(name, category, wemm_type, subtype, sig, sources, instr, **kw):
    return _spec(name, category, wemm_type, subtype, sig, "v3", None, sources, instr, **kw)


def _enrich(name, category, wemm_type, subtype, sig, family, instr, **kw):
    return _spec(name, category, wemm_type, subtype, sig, "enrich", None,
                 (f"{B}/stage0/enrich_train/manifest_200Mu.txt",), instr,
                 enrich_family=family, group_key_field="uid", **kw)


def _capool(name, subtype, sig, sources, instr, **kw):
    """Large raw caption pool read in place (adapter 'caption_pool'). Disabled until the C'1
    adapter + C'2 v2_verify + C'5 contamination blocklists exist (see plan section C'')."""
    kw.setdefault("enabled", False)
    kw.setdefault("rows_exact", False)
    return _spec(name, "weak_caption", "weak" if sig == "t>i" else "caption", subtype, sig,
                 "caption_pool", None, sources, instr, group_key_field="sha256", **kw)


def _planned(name, category, wemm_type, subtype, sig, planned_source, instr, enabled=False, **kw):
    """Needs a new build (M1/M2/M5 or a download): disabled until its shards exist (``enabled=True`` once its
    canonical-tree build is complete and contamination-clean)."""
    return _spec(name, category, wemm_type, subtype, sig, "v2native", None, (planned_source,),
                 instr, enabled=enabled, **kw)


# --------------------------------------------------------------------------- edit sources
# Estimated rows = shards x rows/shard (1024 from the raw edit shards; scaleedit 2048 per the
# raw shard census), minus tail shards the audit
# counted. aurora-s03-00000 counted at exactly 1024. Shares split 5.8% in proportion to sqrt(rows).
# anyedit / crispedit / scaleedit are EXACT since 2026-09-17: the step-2 rebuild staged and converted the
# shards the v1 freeze had missed (1310 -> 2069 / 2129 / 2817), and the contamination scan
# `edit_step2_20260917` counted every record of the full shard list (9.01 TB, 0 decode failures).
EDIT_ROWS_EST: dict[str, int] = {
    "anyedit": 2_115_137,       # exact, cleaned v3 2026-09-17: 218 exact duplicates removed physically
    "aurora": 166 * 1024,
    "crispedit": 2_176_812,     # exact, cleaned v3 2026-09-17: 29 duplicates + 20 contamination rows removed
    "dressed": 258 * 1024 + 210,
    "gptimageedit_hqedit": 88 * 1024,
    "gptimageedit_ultraedit": 98 * 1024,
    "hqedit": 197_330,          # exact, v2 2026-09-18: the 09-15 cross-dataset drop (89,586 rows, "same image + same
                                # question" vs gptimageedit_hqedit) was the VQA rule misapplied to edit data -- every
                                # matched pair has a DIFFERENT edited image -- and is reverted; only its own 20 exact
                                # duplicates were removed physically
    "humanedit": 6 * 1024,
    # converted 2026-08-11 alongside the other 19 but never registered (found 2026-09-16); last-shard
    # counts measured directly, everything else is a full 1024-row shard.
    "imgedit": 640_152,         # exact, cleaned v2 2026-09-17: 29,673 exact duplicates + 10 contamination rows removed
    "ip2p": 307 * 1024,
    "magicbrush": 9 * 1024,
    "nein": 670 * 1024,
    "nhredit": 260 * 1024,
    "nhredit2": 320_990,        # exact, v2 2026-09-18: of the 3,000 rows dropped 09-15 vs nhredit, 635 are pixel-verified
                                # duplicates (same source, instruction AND target) and were removed physically; 2,365 restored
    "omniedit": 1_197_062,      # exact, cleaned v2 2026-09-17: 1,246 exact duplicates removed physically
    "pica": 305 * 1024 + 93,
    "picobanana": 479 * 1024 + 265,
    "pipe": 866 * 1024 + 27 + 31 + 39,
    "refedit": 18 * 1024,
    "scaleedit": 4_455_692,     # exact, cleaned v3 2026-09-17: 1,307,931 exact duplicates (s06 repeats s01, s07
                                # repeats s05) + 5 contamination rows removed physically
    "ultraedit": 30 * 1024,     # RETIRED 2026-09-18 (EDIT_DISABLED): the 30-shard early subset of UltraEdit; every one of
                                # its 30,720 rows is byte-identical to a row of edit/ultraedit_v2, which supersedes it
    "weave": 194 * 1024 + 996,
    # Step 3, 2026-09-18: the four corpora that had never been converted. Converted straight from the raw bucket
    # (no edit_raw staging copy) with dedup baked into the conversion: within-corpus exact duplicates and exact
    # matches against every registered edit corpus were dropped while converting.
    "ultraedit_v2": 3_996_699,           # 3,997,081 raw - 382 duplicates
    "seededit": 1_487_789,               # 1,553,828 raw - 66,039 duplicates (mirrored forward/backward pairs)
    "unicedit": 1_679_962,               # 1,680,000 raw - 38 duplicates
    "gptimageedit_omniedit": 967_424,    # 967,424 raw, 0 duplicates (re-edits of omniedit's requests, not copies)
}
# Retired edit sources: still described (their tree cards and superseded builds stay) but disabled and given no share.
EDIT_DISABLED = frozenset({"ultraedit"})
# Edit sources whose rows carry ~3 large images (query + target + source negative) at the 1280-token
# budget: a 512-row step needs 0.76-1.9M tokens/host (measured
# 2026-09-14 by src/openembed/tools/measure_lengths.py), > 2x the other composed/grounding sets -> own capacity
# tier "it2i_large" (aurora / magicbrush: 256-token p50 but 1024-token p95 tails).
EDIT_LARGE = frozenset({"aurora", "crispedit", "dressed", "gptimageedit_hqedit", "hqedit", "humanedit", "imgedit",
                        "magicbrush", "nhredit", "nhredit2", "omniedit", "pica", "picobanana", "refedit",
                        "scaleedit", "weave",
                        # step 3 (2026-09-18), placed by measure_lengths (bootstrap 512-row step p99 tokens at 1024):
                        # seededit 0.91M, unicedit 1.60M, gptimageedit_omniedit 1.49M -> large (crispedit 1.56M);
                        # ultraedit_v2 0.42M == anyedit 0.43M -> it2i, NOT here
                        "seededit", "unicedit", "gptimageedit_omniedit"})
# Mixture v1 (2026-09-18): six groups change; every other dataset keeps its target_share. Paired effects measured on
# an earlier stack (direction only) put cap_web / cap_dense up and enrich/qa_* down; enrich/ret down and doc/* up are
# judgment calls; the edit corpora go up because their negatives help (CIRR 0.198 -> 0.360 held out), by a guessed amount.
EDIT_SHARE_TOTAL = 14.0          # mixture v1: 5.8 -> 14.0 (the 25 edit corpora: 5.86% -> 13.6% of steps)
_EDIT_SQRT_SUM = sum(math.sqrt(r) for s, r in EDIT_ROWS_EST.items() if s not in EDIT_DISABLED)
EDIT_SHARES: dict[str, float] = {
    s: (round(EDIT_SHARE_TOTAL * math.sqrt(r) / _EDIT_SQRT_SUM, 6) if s not in EDIT_DISABLED else 0.0)
    for s, r in EDIT_ROWS_EST.items()
}

# enrich: 202.6M unique images in manifest_200Mu (inventory, rounded). Per-family rows are
# estimates from a 300-image sample of shard 000004 (QA examples per image by subtype).
ENRICH_IMAGES = 202_600_000

# --------------------------------------------------------------------------- registry
REGISTRY: tuple[DatasetSpec, ...] = (
    # ======================= weak / caption (design 15%) =======================
    _enrich("enrich/cap_web", "weak_caption", "weak", "web_caption", "t>i", "cap_web", "N-WEBTXT",
            rows=ENRICH_IMAGES, target_share=10.0,   # mixture v1: 7.0 -> 10.0
            notes="web_caption text -> image. web_caption carries HTML entities (e.g. '&#39;'): "
                  "unescape. No src field in enrich records (dataset identity = enrich_family)."),
    _enrich("enrich/cap_dense", "weak_caption", "caption", "dense_caption", "i>t", "cap_dense", "N-DENSE",
            rows=ENRICH_IMAGES, target_share=10.0,   # mixture v1: 8.0 -> 10.0
            notes="image -> detailed_caption = the Recap-DataComp-1B dense caption (LLaVA-1.5 on LLaMA-3-8B), which the "
                  "enrich builder carries through unchanged; it is NOT Gemma output (corrected 2026-09-28). Mean ~400 "
                  "chars in sample."),

    # ---- large caption pools (2026-09-14). DISABLED until the
    # caption_pool adapter, v2_verify and contamination blocklists exist. Image-level partition
    # so no image is used by two families: enrich keeps its 30,519 source shards; recap/* reads
    # the remaining cp_from_jax prefix shards; dfn/* reads datacomp_dfn shards >= 140147 only;
    # penguin/* is deduped against the DataComp pool by image sha256 (C'5 hash table).
    # Weak/caption category total capped at 15-20% of batches; the split between enrich and
    # these pools is decided by the pilot ablation (enrich-only vs enrich+pools, equal budget).
    # Record fields verified 2026-09-14 by tfrecord_peek:
    #   cp_from_jax: txt(=caption) raw web caption, llava_caption (short recap, sometimes wrong),
    #                llava_llama3_condition_True_dense_weighted_topk (dense recap), sha256, uid, jpg
    #   datacomp_dfn: txt(=caption), llava_llama3_condition_True_dense_weighted_topk, sha256, uid, jpg
    #   penguin: jpg, prompt ('<image>\n...details...'), response (dense caption), source_subset
    #            'datacomp_coyo_penguin', task_type 'dense_caption', image_relpath
    _capool("recap/dc1b_raw", "web_caption", "t>i",
            (f"{B}/v2data/manifests/recap_dc1b_minus_enrich.txt",), "N-WEBTXT",
            rows=725_000_000, target_share=0.8,
            notes="cp_from_jax field txt; filters: status=='success', min image side >= 64, caption "
                  "5..512 tokens; multilingual raw captions kept as weak signal. rows = 927.3M x "
                  "(140147-30519)/140147 (estimate). Manifest to be generated in C'1."),
    _capool("recap/dc1b_dense", "dense_recap", "i>t",
            (f"{B}/v2data/manifests/recap_dc1b_minus_enrich.txt",), "N-DENSE",
            rows=725_000_000, target_share=1.2,
            notes="cp_from_jax field llava_llama3_condition_True_dense_weighted_topk (preferred recap)."),
    _capool("recap/dc1b_short", "short_recap", "i>t",
            (f"{B}/v2data/manifests/recap_dc1b_minus_enrich.txt",), "N-DENSE",
            rows=725_000_000, target_share=0.3,
            notes="cp_from_jax field llava_caption; LOW weight: sampled record described a train car as "
                  "'a row of identical figures in black suits' (short recap can be wrong)."),
    _capool("dfn/raw", "web_caption", "t>i",
            (f"{B}/v2data/manifests/dfn_beyond_cp_prefix.txt",), "N-WEBTXT",
            rows=930_000_000, target_share=0.8,
            notes="datacomp_dfn shards 140147..331155 only (the prefix duplicates cp_from_jax images). "
                  "rows ~930M (C'2: ~4.9K rows/shard x 191,009 shards). Manifest uploaded 2026-09-14 "
                  "(sha256 6a29dcfc...)."),
    _capool("dfn/dense", "dense_recap", "i>t",
            (f"{B}/v2data/manifests/dfn_beyond_cp_prefix.txt",), "N-DENSE",
            rows=930_000_000, target_share=1.2,
            notes="datacomp_dfn field llava_llama3_condition_True_dense_weighted_topk."),
    _capool("penguin/dense", "dense_recap", "i>t",
            (f"{S}/stage2_v1_tfrecord_penguin/*.tfrecord",), "N-DENSE",
            rows=13_000_000, target_share=0.7,
            notes="Penguin-Recap dense captions over DataComp/COYO images (field response; ignore "
                  "prompt). 1,500 shards / 1.54 TB; C'2: ~7.6K-13.2K rows/shard => ~10-16M rows. "
                  "Caption cap 1,024 tokens (512 would drop 33%; 1,024 keeps 95.6%); ~66% survive filters. "
                  "Dedupe vs DataComp pool by image sha256; drop blank/placeholder images."),

    # ======================= text -> text (design 11%) =======================
    _legacy("text/msmarco_passage", "t2t", "retrieval", "passage_retrieval", "t>t", "text_anchor",
            (f"{S}/text_retrieval_tfrecords/msmarco-passage/*.tfrecord",), "N-MARCO",
            rows=300_000, target_share=1.5, neg_primary="neg_text", k_train_text=12,
            notes="15 shards x 20,000 (uniform sizes, not counted). Bare query in query_text; "
                  "neg_text 12 parts in 297/300 sampled rows; src 'msmarco-passage/default'."),
    _v3("text/msmarco_v21", "t2t", "retrieval", "passage_retrieval", "t>t",
        (f"{V3}/text_retrieval_msmarco/*.tfrecord",), "N-MARCO",
        legacy_prefix=P_V3_TXT, rows=499_868, rows_exact=True, target_share=1.5,
        neg_primary="neg_text", k_train_text=8,
        notes="build-log count 499,868 (shard p10 recounted = 20,000). Fixed prefix, not random "
              "templates. Dedupe queries against text/msmarco_passage (both MS MARCO train)."),
    _v3("text/hotpotqa", "t2t", "retrieval", "multihop_retrieval", "t>t",
        (f"{V3}/text_retrieval_topup/*.tfrecord#src=retrieval/hotpotqa",), "N-HOTPOT",
        legacy_prefix=P_V3_TXT, rows=169_032, rows_exact=True, target_share=0.9,
        neg_primary="neg_text", k_train_text=8,
        shuffle_buffer=16384, notes="shards 0-7 + 9,032 rows of boundary shard 8 (counted). Sequential writer, "
              "20,000 rows/shard."),
    _legacy("text/nq", "t2t", "retrieval", "wiki_passage_retrieval", "t>t", "text_anchor",
            (f"{B}/data/text_pairs_data/natural-questions/*.tfrecord",), "N-WIKIQA",
            rows=100_000, target_share=0.9,
            notes="SUBSTITUTED SOURCE: v3 text_retrieval_topup contains no NQ rows (builder hit "
                  "--target inside gooaq). Family F natural-questions: 5 x 20,000 (one shard "
                  "counted), no negatives, no src field."),
    _planned("text/trivia_qa", "t2t", "retrieval", "wiki_passage_retrieval", "t>t",
             f"{V2DATA}/m5/triviaqa", "N-WIKIQA", rows=138_000, target_share=0.7, enabled=True,
             notes="NOT ON GCS as shards: absent from v3 topup. M5 input "
                   "stage0/topup/retrieval/triviaqa.parquet (+ triviaqa_rc.parquet). ENABLED 2026-09-15 "
                   "(coordinator decision): canonical-tree build v2 with the contamination scan of its v1 tree "
                   "shards removed at build (3 blocked records)."),
    _planned("text/squad", "t2t", "retrieval", "wiki_passage_retrieval", "t>t",
             f"{V2DATA}/text/squad", "N-WIKIQA", rows=0, target_share=0.5,
             notes="NOT ON GCS in any form (absent from v3 topup). Needs download + build."),
    _planned("text/eli5", "t2t", "retrieval", "forum_answer_retrieval", "t>t",
             f"{V2DATA}/text/eli5", "N-ELI5", rows=0, target_share=0.6,
             notes="NOT ON GCS in any form (absent from v3 topup). Needs download + build."),
    _v3("text/gooaq", "t2t", "retrieval", "web_answer_retrieval", "t>t",
        (f"{V3}/text_retrieval_topup/*.tfrecord#src=retrieval/gooaq",), "N-GOOAQ",
        legacy_prefix=P_V3_TXT, rows=1_210_968, rows_exact=True, target_share=0.6,
        neg_primary="neg_text", k_train_text=8,
        notes="10,968 rows of shard 8 + shards 9-68 x 20,000 (shard 19 and last shard 68 "
              "counted). Negatives are in-corpus lexical mines (pair source)."),
    _v3("text/paq", "t2t", "retrieval", "wiki_passage_retrieval", "t>t",
        (f"{V3}/text_retrieval_topup2/*.tfrecord#src=retrieval/paq",), "N-WIKIQA",
        legacy_prefix=P_V3_TXT, rows=1_200_000, target_share=1.0,
        neg_primary="neg_text", k_train_text=8,
        notes="all 60 topup2 shards are paq (first record of every shard read); 60 x 20,000, "
              "uniform sizes, not counted."),
    _planned("text/s2orc", "t2t", "retrieval", "title_abstract", "t>t",
             f"{V2DATA}/text/s2orc", "N-S2ORC", rows=0, target_share=0.6,
             notes="NOT ON GCS: v3 topup2 holds only paq (builder hit --target first)."),
    _planned("text/specter", "t2t", "retrieval", "title_related_titles", "t>t",
             f"{V2DATA}/text/specter", "N-SPECTER", rows=0, target_share=0.4,
             notes="NOT ON GCS: v3 topup2 holds only paq (builder hit --target first)."),
    _legacy("text/allnli", "t2t", "retrieval", "nli_entailment", "t>t", "text_anchor",
            (f"{B}/data/text_pairs_data/all-nli/*.tfrecord",), "N-NLI",
            rows=70_000, rows_exact=False, target_share=1.0, neg_primary="neg_text", k_train_text=1,
            target_dedup=True,
            shuffle_buffer=65536, notes="all 8 shards counted (7x20,000 + 10,000). query_text=premise, text=entailment, "
                  "neg_text=contradiction. No src field. Premises repeat (922 distinct/20,000). C'2: 52.9% of rows "
                  "share record_key (same premise+hypothesis, different contradiction) => dedupe by "
                  "record_key and merge contradictions as neg_texts; ~70K distinct pairs."),
    _legacy("text/quora_dup", "t2t", "retrieval", "duplicate_question", "t>t", "text_anchor",
            (f"{B}/data/text_pairs_data/quora-duplicates/*.tfrecord",), "N-QUORA",
            rows=100_000, rows_exact=True, target_share=0.5, neg_primary="neg_text", k_train_text=1,
            target_dedup=True, notes="all 5 shards counted. 1 negative/row. No src field."),
    _planned("text/fever", "t2t", "retrieval", "fact_verification", "t>t",
             f"{V2DATA}/m5/fever", "N-FEVER", rows=228_000, target_share=0.3, enabled=True,
             notes="M5 input stage0/topup/retrieval/fever.parquet (exists, 48.6 MB; ~228K rows "
                   "per gap analysis). ENABLED 2026-09-15 (coordinator decision): canonical-tree build v2 "
                   "(contamination scan of its v1 tree shards: 0 blocked)."),

    # ======================= text <-> image (design 15%) =======================
    _enrich("enrich/ret", "t2i_i2t", "retrieval", "search_query", "t>i", "ret", "N-SEARCH",
            rows=200_400_000, target_share=4.5,      # mixture v1: 7.0 -> 4.5
            notes="keep ret_conf >= 0.8 and non-empty ret_query (295/300 sampled images pass)."),
    _twin("mmeb/MSCOCO_t2i", "t2i_i2t", "retrieval", "caption_t2i", "t>i", "t2i_in_jpg",
          (f"{S}/mmeb_train_tfrecords/MSCOCO_t2i/*.tfrecord",), "I-COCOt2i", "MSCOCO_t2i",
          legacy_prefix=P_COCO_T2I, rows=50_000, rows_exact=True, target_share=1.5,
          target_dedup=True, group_key_field="sha1:jpg",
          notes="REVERSED: jpg=target image, text=prefix+caption, query_text empty (300/300). "
                "Capped build (MMEB-train has 100K; uncapped = M1). Several captions per image."),
    _twin("mmeb/MSCOCO_i2t", "t2i_i2t", "retrieval", "caption_i2t", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/MSCOCO_i2t/*.tfrecord",), "I-COCOi2t", "MSCOCO_i2t",
          legacy_prefix=P_COCO_I2T, rows=100_000, rows_exact=True, target_share=1.5,
          group_key_field="sha1:jpg",
          notes="query_text is exactly the instruction; neg_text empty (300/300)."),
    _twin("mmeb/VisualNews_t2i", "t2i_i2t", "retrieval", "news_t2i", "t>i", "t2i_in_jpg",
          (f"{S}/mmeb_train_tfrecords/VisualNews_t2i/*.tfrecord",), "I-VNt2i", "VisualNews_t2i",
          legacy_prefix=P_VN_T2I, rows=50_000, rows_exact=True, target_share=1.5,
          notes="REVERSED (300/300). Capped build (MMEB-train has 100K; uncapped = M1)."),
    _twin("mmeb/VisualNews_i2t", "t2i_i2t", "retrieval", "news_i2t", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/VisualNews_i2t/*.tfrecord",), "I-VNi2t", "VisualNews_i2t",
          legacy_prefix=P_VN_I2T, rows=100_000, rows_exact=True, target_share=1.5,
          notes="query_text is exactly the instruction; neg_text empty."),
    _twin("mmeb/VisDial", "t2i_i2t", "retrieval", "dialog_t2i", "t>i", "t2i_in_jpg",
          (f"{S}/mmeb_train_tfrecords_hn/VisDial/*.tfrecord",), "I-VISDIAL", "VisDial",
          legacy_prefix=P_VISDIAL, rows=100_000, rows_exact=True, target_share=2.0,
          target_instruction_key="T-IMG-NP", notes="REVERSED in _hn too (300/300): jpg=image, text=prefix+'Q:..\\nA:..' dialogue."),

    # ======================= knowledge / document (design 6%) =======================
    _planned("mmeb/WebQA", "knowledge_doc", "retrieval", "wiki_image_text_qa", "t>it",
             f"{V2DATA}/m1/WebQA", "I-WEBQA", eval_twin="WebQA", epochs_cap=EVAL_TWIN_EPOCHS_CAP,
             rows=17_166, rows_exact=True, target_share=0.5, enabled=True,
             target_instruction_key="T-WIKI-IT", notes="M1: B1 WebQA is REVERSED and has no target text (keys jpg/query_text/src/text "
                   "only; text=prefix+question) -- make_mmeb_train_tfrecords.py:102-103 drops "
                   "pos_text. Count is the existing B1 rows. ENABLED 2026-09-15 (coordinator decision): "
                   "canonical-tree build v2 from TIGER-Lab/MMEB-train WebQA with the contamination scan of its "
                   "v1 tree shards removed at build (1,918 of 17,166 records hold WebQA eval images)."),
    _legacy("doc/docvqa_q2page", "knowledge_doc", "retrieval", "q2page_flip", "t>i", "img_anchor",
            (f"{S}/mmeb_train_tfrecords_hn/DocVQA/*.tfrecord",
             f"{S}/mmeb_train_tfrecords_hn/InfographicsVQA/*.tfrecord",
             f"{B}/data/docmatix_data/*.tfrecord"), "I-WIKISS",
            legacy_prefix=P_VQA, rows=111_409, target_share=2.9091, target_dedup=True,   # mixture v1: 2.0 -> 2.9091
            group_key_field="sha1:jpg",
            target_instruction_key="T-IMG-NP", shuffle_buffer=16384, notes="FLIP: query = question (prefix stripped), target = jpg page; answer unused. "
                  "39,463 + 23,946 (exact) + 48,000 docmatix (est). Several questions per page. "
                  "Docmatix page is the first page of a multi-page doc. Same pages as the QA twins."),
    _v3("doc/docbank_spans", "knowledge_doc", "retrieval", "span2page", "t>i",
        (f"{V3}/document/*.tfrecord",), "N-DOCSPAN",
        rows=876_000, target_share=3.0545, target_dedup=True, group_key_field="sha1:cand_jpg",   # mixture v1: 2.1 -> 3.0545
        shuffle_buffer=16384, notes="<= 219 shards x 4,000. Written by v2_docbank_pages.py --no-negatives (src "
              "'doc_layout/page_retrieval', no license, cand_neg_jpg=[b'']), not v3_document.py. "
              "Query = raw DocBank span, no instruction. Same corpus as doc/docbank_pages."),
    _v3("doc/docbank_pages", "knowledge_doc", "retrieval", "span2page", "t>i",
        (f"{B}/stage0/topup/docbank_pages/*.tfrecord",), "N-DOCSPAN",
        rows=264_000, target_share=1.7455, neg_primary="cand_neg_jpg", k_train_image=1,   # mixture v1: 1.2 -> 1.7455
        target_dedup=True, group_key_field="sha1:cand_jpg",
        shuffle_buffer=16384, notes="66 x 4,000 (gap-analysis count). One same-paper negative page per row "
              "(cand_neg_jpg non-empty). May share pages with doc/docbank_spans."),
    _legacy("doc/colpali_train", "knowledge_doc", "retrieval", "q2page", "t>i", "t2i_in_jpg",
            (f"{B}/data/colpali_data/*.tfrecord",), "I-WIKISS",
            rows=8_000, target_share=0.2909, group_key_field="sha1:jpg",   # mixture v1: 0.2 -> 0.2909
            target_instruction_key="T-IMG-NP", notes="REVERSED: jpg=page, text=query, query_text empty (20/20). 4 x 2,000 "
                  "(gap-analysis count). src 'colpali'. Orphan in inventory."),

    # ======================= composed / image -> image (design 7%) =======================
    _twin("mmeb/CIRR", "composed_i2i", "retrieval", "composed_edit", "it>i", "img2img",
          (f"{S}/mmeb_train_cand_tfrecords/CIRR/*.tfrecord",), "I-CIRR", "CIRR",
          legacy_prefix=P_CIRR, rows=26_116, rows_exact=True, target_share=0.75,
          neg_primary="source_image", k_train_image=1, group_key_field="sha1:jpg",
          notes="13 x 2,000 + 116 (tail counted). Source image as explicit negative."),
    _twin("mmeb/NIGHTS", "composed_i2i", "retrieval", "image_similarity", "i>i", "img2img",
          (f"{S}/mmeb_train_cand_tfrecords/NIGHTS/*.tfrecord",), "I-NIGHTS", "NIGHTS",
          legacy_prefix=P_NIGHTS, rows=15_941, rows_exact=True, target_share=0.45,
          notes="7 x 2,000 + 1,941 (tail counted). query_text is exactly the instruction."),
    *(
        _legacy(f"edit/{src}", "composed_i2i", "retrieval", "composed_edit", "it>i", "img2img",
                (f"{B}/edit_cand/{src}/*.tfrecord",), "I-CIRR",
                rows=rows, target_share=EDIT_SHARES[src], neg_primary="source_image",
                k_train_image=1, group_key_field="sha1:jpg",
                geometry="it2i_large" if src in EDIT_LARGE else "it2i",
                enabled=src not in EDIT_DISABLED,
                notes="CIRR schema; query_text = raw edit instruction (no baked prefix); "
                      + ("RETIRED: superseded by edit/ultraedit_v2 (byte-identical subset)." if src in EDIT_DISABLED
                         else "rows estimated from shard count."))
        for src, rows in EDIT_ROWS_EST.items()
    ),

    # ======================= grounding (design 6%) =======================
    _twin("mmeb/MSCOCO_grd", "grounding", "retrieval", "label_crop", "it>i", "img2img",
          (f"{S}/mmeb_train_cand_tfrecords/MSCOCO/*.tfrecord",), "I-COCOGRD", "MSCOCO",
          legacy_prefix=P_COCO_GRD, rows=50_000, rows_exact=True, target_share=2.0,
          target_instruction_key="T-CROP", notes="TRAIN WORDING DIFFERS: 'Select the portion of the image that isolates the object "
                "labeled as \"x\"' vs eval 'Crop the image to to isolate...'. Stripping the prefix "
                "leaves '\"x\"', the eval qry_text format. Capped build (MMEB-train has 100K)."),
    # M2 grounding builds (DONE 2026-09-14). Enabled, but
    # contamination is HIGH (COCO/VG/OpenImages vs RefCOCO*/V7W-Pointing/MSCOCO eval): gate G2
    # perceptual-hash blocklists MUST be applied by the adapter before any training use.
    _spec("grd/refexp_crop", "grounding", "retrieval", "refexp_crop", "it>i", "v2native", None,
          (f"{V2DATA}/m2/refexp_crop/manifest.txt",), "I-REFCOCO", eval_twin="RefCOCO",
          epochs_cap=EVAL_TWIN_EPOCHS_CAP, rows=261_038, rows_exact=True, target_share=2.0,
          neg_primary="neg_images", k_train_image=3,
          target_instruction_key="T-CROP", notes="Built from stage0/v3/grounding_llava, deduped by image across shards (the v3 source "
                "stores every record twice: 529,604 records = 110,010 unique images). Tight unresized "
                "crops q95 (eval convention), min side 8 px (18% < 32 px vs eval MSCOCO 24%), "
                "negatives = other regions of the same image, IoU < 0.5, containment <= 0.9. "
                "150 files / 64.1 GB. COCO/VG images: G2 dHash/pHash blocklist mandatory."),
    _spec("grd/oi_crop", "grounding", "retrieval", "label_crop", "it>i", "v2native", None,
          (f"{V2DATA}/m2/oi_crop/manifest.txt",), "I-COCOGRD", rows=1_000_004, rows_exact=True,
          target_share=2.0, neg_primary="neg_images", k_train_image=3,
          target_instruction_key="T-CROP", notes="Built from stage0/v3/grounding (nemotron OpenImages; 1.66M unique images with boxes, "
                "each stored in two shards; 1.16M box-free records skipped), image subsample 0.2623 -> "
                "437,645 images -> 1,000,004 rows. One crop per (image, label), largest instance, min "
                "side 8 px. Negative rules beyond spec: drop labels that systematically nest with the "
                "query label (rate >= 0.3 over all 1.66M images; 4,715 label pairs) and negatives that "
                "contain/sit inside another box of the query label => 52% of rows have no explicit "
                "negative (in-batch negatives still apply). 567 files / 392.4 GB."),
    _spec("grd/refexp_matching", "grounding", "retrieval", "refexp_matching", "it>it", "v2native",
          None, (f"{V2DATA}/m2/refexp_matching/manifest.txt",), "I-REFM",
          eval_twin="RefCOCO-Matching", epochs_cap=EVAL_TWIN_EPOCHS_CAP, rows=72_376,
          rows_exact=True, target_share=1.0, neg_primary="neg_texts", k_train_text=3,
          target_instruction_key="T-REFM", notes="User-approved 2026-09-14. (image, box) pairs with >= 2 distinct expressions (matched "
                "across shards): query = full image + '\"expr1\"', target = SAME image bytes + "
                "'\"expr2\"' (it>it; tgt_inst added at train time), neg_texts = expressions of other "
                "objects of the same image (the loader pairs each neg_text with the shared target "
                "image). 77 files / 36.0 GB. COCO/VG images: G2 blocklist mandatory."),

    # ======================= classification (design 12%) =======================
    _twin("mmeb/ImageNet-1K", "classification", "classification", "object_label", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/ImageNet_1K/*.tfrecord",), "I-CLS", "ImageNet-1K",
          legacy_prefix=P_CLS, rows=100_000, rows_exact=True, target_share=2.0,
          neg_primary="label_pool", k_train_text=8, target_dedup=True,
          notes="labels are full lemma lists ('tow truck, tow car, wrecker') = eval format. "
                "neg_text empty (300/300)."),
    _twin("mmeb/N24News", "classification", "classification", "news_domain", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/N24News/*.tfrecord",), "I-N24", "N24News",
          legacy_prefix=P_N24, rows=48_988, rows_exact=True, target_share=1.4,
          neg_primary="neg_text", neg_fallback="label_pool", k_train_text=8, target_dedup=True,
          notes="query text = caption after prefix; 1 curated wrong-domain negative per row."),
    _twin("mmeb/SUN397", "classification", "classification", "scene_label", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/SUN397/*.tfrecord",), "I-SCENE", "SUN397",
          legacy_prefix=P_SCENE, rows=19_850, rows_exact=True, target_share=0.6,
          neg_primary="label_pool", k_train_text=8, target_dedup=True,
          notes="labels 'art studio' (spaces) = eval format. neg_text empty."),
    _twin("mmeb/VOC2007", "classification", "classification", "object_label", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/VOC2007/*.tfrecord",), "I-OBJ", "VOC2007",
          legacy_prefix=P_OBJ, rows=7_844, rows_exact=True, target_share=0.24,
          neg_primary="label_pool", k_train_text=8, target_dedup=True,
          notes="both shards counted (5,000 + 2,844). 20 labels. neg_text empty."),
    _twin("mmeb/HatefulMemes", "classification", "classification", "binary_hateful", "i>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/HatefulMemes/*.tfrecord",), "I-HM", "HatefulMemes",
          legacy_prefix=P_HM, rows=8_500, rows_exact=True, target_share=0.25,
          neg_primary="neg_text", k_train_text=1, target_dedup=True,
          notes="targets 'Yes'/'No'; neg_text is the other label."),
    _v3("cls/places365", "classification", "classification", "scene_label", "i>t",
        (f"{V3}/classify_places365/*.tfrecord",), "I-SCENE", eval_twin="Place365",
        epochs_cap=EVAL_TWIN_EPOCHS_CAP, suffix_strip_regex=RX_PLACES_TEMPLATES,
        label_map="places365_eval", rows=1_803_460, rows_exact=True, target_share=2.0,
        neg_primary="neg_text", neg_fallback="label_pool", k_train_text=6, target_dedup=True,
        shuffle_buffer=65536, notes="query_text is one of 3 random templates (dropped). Label 'wind farm' -> eval "
              "'wind_farm' / 'bus_station-indoor'. SHARDS ARE CLASS-SORTED (a 4,000-row shard "
              "holds 2 labels): needs wide shuffle. 6 SigLIP-confusable negatives."),
    _v3("cls/imagenet21k", "classification", "classification", "object_label", "i>t",
        (f"{V3}/classify_imagenet21k/*.tfrecord",), "I-OBJ",
        suffix_strip_regex=RX_IN21K_TEMPLATES, rows=13_000_000, target_share=5.51,
        neg_primary="neg_text", neg_fallback="label_pool", k_train_text=8, target_dedup=True,
        group_key_field="wnid",
        notes="<= 3,270 x 4,000. Label = FIRST WordNet lemma ('display window'), not IN-1K's "
              "full lemma list; instruction I-OBJ (ObjectNet/VOC style) is a choice to confirm. "
              "3 random templates dropped. Sibling-synset negatives (0-8)."),

    # ======================= QA (design 28%) =======================
    _twin("mmeb/OK-VQA", "qa", "qa", "knowledge_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/OK-VQA/*.tfrecord",), "I-VQA", "OK-VQA",
          legacy_prefix=P_VQA, rows=9_007, rows_exact=True, target_share=0.27,
          neg_primary="neg_text", k_train_text=1, target_dedup=True,
          notes="1 curated negative/row."),
    _twin("mmeb/A-OKVQA", "qa", "qa", "knowledge_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/A-OKVQA/*.tfrecord",), "I-VQA", "A-OKVQA",
          legacy_prefix=P_VQA, rows=17_055, rows_exact=True, target_share=0.5,
          neg_primary="neg_text", k_train_text=1, target_dedup=True, notes="1 curated negative/row."),
    _twin("mmeb/DocVQA", "qa", "qa", "doc_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/DocVQA/*.tfrecord",), "I-VQA", "DocVQA",
          legacy_prefix=P_VQA, rows=39_463, rows_exact=True, target_share=1.5,
          neg_primary="mined", neg_fallback="neg_text", k_train_text=7, target_dedup=True,
          notes="mined side-car (refilter_v1, 8B teacher) 19.96 negs/row; 1 curated negative as fallback."),
    _twin("mmeb/InfographicsVQA", "qa", "qa", "doc_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/InfographicsVQA/*.tfrecord",), "I-VQA", "InfographicsVQA",
          legacy_prefix=P_VQA, rows=23_946, rows_exact=True, target_share=1.0,
          neg_primary="mined", neg_fallback="neg_text", k_train_text=7, target_dedup=True,
          notes="mined side-car (refilter_v1, 8B teacher) 19.47 negs/row; 1 curated negative as fallback."),
    _twin("mmeb/ChartQA", "qa", "qa", "chart_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/ChartQA/*.tfrecord",), "I-VQA", "ChartQA",
          legacy_prefix=P_VQA, rows=28_299, rows_exact=True, target_share=0.9,
          neg_primary="mined", neg_fallback="neg_text", k_train_text=7, target_dedup=True,
          notes="mined side-car (refilter_v1, 8B teacher) 17.76 negs/row, 10.6% of rows left with none "
                "(numeric answers: the equivalence rules drop near-duplicates); curated negative as fallback."),
    _twin("mmeb/Visual7W", "qa", "qa", "general_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_train_tfrecords_hn/Visual7W/*.tfrecord",), "I-VQA", "Visual7W",
          legacy_prefix=P_VQA, rows=69_817, rows_exact=True, target_share=2.0,
          neg_primary="neg_text", k_train_text=1, target_dedup=True, notes="1 curated negative/row."),
    _twin("mmeb/GQA", "qa", "qa", "general_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_extra_tfrecords/GQA/*.tfrecord",), "I-VQA", "GQA",
          legacy_prefix=P_VQA, rows=48_000, rows_exact=True, target_share=1.4, target_dedup=True,
          shuffle_buffer=8192, notes="full-sentence answers (fullAnswer), matching eval candidates. neg_text empty."),
    _twin("mmeb/TextVQA", "qa", "qa", "ocr_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_extra_tfrecords/TextVQA/*.tfrecord",), "I-VQA", "TextVQA",
          legacy_prefix=P_VQA, rows=31_317, rows_exact=True, target_share=0.9, target_dedup=True,
          shuffle_buffer=8192, neg_primary="mined", k_train_text=7,
          notes="neg_text empty; mined side-car (refilter_v1, 8B teacher) 19.56 negs/row is the only "
                "explicit negative source."),
    _twin("mmeb/ScienceQA", "qa", "qa", "science_vqa", "it>t", "img_anchor",
          (f"{S}/mmeb_extra_tfrecords/ScienceQA/*.tfrecord",), "I-VQA", "ScienceQA",
          legacy_prefix=P_VQA, rows=6_218, rows_exact=True, target_share=0.3, target_dedup=True,
          notes="all 4 shards counted: 6,218 rows (design assumed ~10K), so the 6-epoch cap binds."),
    _legacy("ext/cauldron_vqav2", "qa", "qa", "general_vqa", "it>t", "img_anchor",
            (f"{S}/vqa_tfrecords/cauldron_vqav2/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, suffix_strip_regex=RX_LAST_LINE, label_map="strip_trailing_period",
            rows=400_000, target_share=1.5, target_dedup=True,
            shuffle_buffer=32768, notes="80 x ~5,000 (uniform sizes). Query ends with an answer-format line "
                  "('\\nConcise answer only.') in 100/100; answers capitalized with a period "
                  "('Net.'). COCO images: contamination check vs OK-VQA/A-OKVQA eval (G2)."),
    _legacy("ext/cauldron_dvqa", "qa", "qa", "chart_vqa", "it>t", "img_anchor",
            (f"{S}/vqa_tfrecords/cauldron_dvqa/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, suffix_strip_regex=RX_LAST_LINE, label_map="strip_trailing_period",
            rows=255_000, target_share=0.5, target_dedup=True,
            shuffle_buffer=32768, notes="51 shards (non-contiguous indices) x ~5,000 by size; design said 40K. Same "
                  "answer-format suffix/period issue as vqav2."),
    _legacy("ext/cauldron_st_vqa", "qa", "qa", "ocr_vqa", "it>t", "img_anchor",
            (f"{S}/vqa_tfrecords/cauldron_st_vqa/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, suffix_strip_regex=RX_LAST_LINE, label_map="strip_trailing_period",
            rows=23_100, target_share=0.5, target_dedup=True,
            notes="4 x 5,000 + tail by size. Same answer-format suffix/period issue."),
    _legacy("ext/lov_ai2d", "qa", "qa", "diagram_mcq", "it>t", "img_anchor",
            (f"{S}/vqa_tfrecords_v8/lov_ai2d/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, label_map="mcq_letter_to_option", rows=7_438, rows_exact=True,
            target_share=0.1, neg_primary="neg_text", k_train_text=3,
            notes="AI2D science diagrams, same v8 export and schema as ext/lov_tqa (src "
                  "'vqa/LLaVA-OneVision-Data'), listed as 'add' by the 2026-09-15 unused-data audit but never "
                  "registered. Added 2026-09-16. Rows counted exactly (5,000 + 2,440 over 2 shards). Parser check "
                  "on 1,000 records: mcq_letter_to_option resolved 1,000/1,000 (lov_tqa: 66%), 998 rows carry 3 "
                  "distractor negatives and 2 carry 2; no open-ended rows."),
    _legacy("ext/lov_tqa", "qa", "qa", "diagram_mcq", "it>t", "img_anchor",
            (f"{S}/vqa_tfrecords_v8/lov_tqa/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, label_map="mcq_letter_to_option", rows=29_800,
            target_share=0.4, neg_primary="neg_text", k_train_text=3,
            notes="ENABLED 2026-09-14 after C'2: mcq_letter_to_option resolved 666/666 MCQ rows "
                  "(1.9 distractor negatives/row), kept 334 open questions, 0 rejections. Targets were "
                  "option letters in raw rows. src 'vqa/LLaVA-OneVision-Data'. 2026-09-15 (user decision): "
                  "the MCQ distractors (the other options, option order) are text negatives, k=3. Real-GCS "
                  "check, 900 records over all 6 shards: 599 MCQ (all letter answers resolved, rewrite equals "
                  "an independent re-parse), 301 open; distractors differ from the answer after "
                  "normalize_text and from each other in 599/599; raw neg_text empty; negatives per row "
                  "0/1/2/3 = 301/281/150/168 (4-distractor rows keep options in order)."),
    _legacy("ext/docmatix", "qa", "qa", "doc_vqa", "it>t", "img_anchor",
            (f"{B}/data/docmatix_data/*.tfrecord",), "I-VQA",
            legacy_prefix=P_VQA, rows=48_000, target_share=0.8, target_dedup=True,
            shuffle_buffer=16384, notes="24 x 2,000 (gap-analysis count). Answers are full sentences (mean ~114 chars), "
                  "unlike DocVQA eval; first page of multi-page docs."),
    _v3("ext/llavanext_vqa", "qa", "qa", "general_vqa", "it>t",
        (f"{V3}/vqa_onevision/*.tfrecord",), "I-VQA",
        suffix_strip_regex=RX_LLAVA_SHORT, rows=880_000, target_share=1.0,
        neg_primary="neg_text", k_train_text=4, target_dedup=True,
        shuffle_buffer=8192, notes="0.83-1.15M by size (<= 144 x 8,000). Mixed src vqa/open_llavanext (76 shards) + "
              "vqa/llava1.5 (68); llava1.5 answers can be sentences. Negatives = sibling-turn answers."),
    _v3("gen/vqa", "qa", "qa", "generated_vqa", "it>t",
        tuple(f"{V3}/{d}/*.tfrecord#src=stage0/vqa"
              for d in ("vqa_generated", "vqa_generated2", "vqa_generated3")), "I-VQA",
        rows=13_490_000, target_share=0.7, target_dedup=True,
        shuffle_buffer=16384, notes="bare generated questions (no template); 44.8% of 1,449 sampled rows. No negatives."),
    _v3("gen/cls_attr", "qa", "qa", "generated_cls_attr", "it>t",
        tuple(f"{V3}/{d}/*.tfrecord#src=stage0/cls_attr"
              for d in ("vqa_generated", "vqa_generated2", "vqa_generated3")), "I-VQA",
        rows=9_380_000, target_share=0.4, target_dedup=True,
        shuffle_buffer=16384, notes="31.1% of sampled rows. No negatives."),
    _v3("gen/ocr_count_spatial", "qa", "qa", "generated_ocr_count_spatial", "it>t",
        tuple(f"{V3}/{d}/*.tfrecord#src=stage0/ocr_count_spatial"
              for d in ("vqa_generated", "vqa_generated2", "vqa_generated3")), "I-VQA",
        rows=7_260_000, target_share=0.43, target_dedup=True,
        shuffle_buffer=16384, notes="24.1% of sampled rows. No negatives."),
    *(
        _enrich(f"enrich/qa_{fam}", "qa", "qa", f"qa_{fam}", "it>t", f"qa_{fam}", "I-VQA",
                rows=rows, target_share=share, neg_primary="sibling_qa", k_train_text=3,
                target_dedup=True,
                notes="qa_conf >= 0.8 and ann_status == 0; QA examples estimated from a 300-image "
                      "sample" + ("; misc = action+entity+knowledge+other" if fam == "misc" else ""))
        # mixture v1: 13.0 -> 4.0 in total (same relative shape, x 0.30769)
        for fam, rows, share in (
            ("attribute", 236_900_000, 0.8000),
            ("spatial", 170_900_000, 0.6769),
            ("object", 133_600_000, 0.5538),
            ("ocr", 113_300_000, 0.7385),
            ("count", 86_600_000, 0.4923),
            ("state", 58_200_000, 0.3385),
            ("misc", 31_700_000, 0.4000),
        )
    ),

    # ======================= training splits of the held-out benchmark tasks (2026-09-28) =======================
    # The MMEB paper keeps 16 of its 36 image tasks for evaluation only; 10 of them had no training data here.
    # Downloaded and used from 2026-09-28 (the release
    # is open: dataset manifest, blocklists and training code are published with the checkpoint, and results are
    # reported with and without these datasets). Built by src/openembed/builders/ood_twins.py on eval-host from
    # TIGER-Lab/M-BEIR, Tevatron/wiki-ss-nq (+ wiki-ss-corpus) and the CLIP country211 archive, uploaded write-once to
    # $B/v2data/ood_twins/b20260928/<dataset>/<group>/. Rows whose QUERY is an eval query are never built. The groups
    # say how a row's positive relates to the eval rows of its twin: g0 none, g1 it appears among eval candidates,
    # g2 it is an eval row's positive (Country211: g0 = train split, gv = valid split). The manifest named here is the
    # contamination policy; rows = its rows.
    # Contamination policy (2026-09-28): mmeb/OVEN and kb/infoseek use the MIDDLE rule for shared
    # candidate pools (scan --pool-policy eval_answers:OVEN, manifests g0 + g1): no eval query is seen and no eval answer
    # was ever a training target, while entities that only appear among eval distractors may be trained on. Every other
    # dataset here is on the strict rule (manifest g0). Licenses: the common practice (keep, disclose per
    # dataset).
    # ENABLED 2026-09-28 (the first experiment with these data, all eight on). Shares:
    # 1.0 for each of the five MMEB twins, 0.5 for each kb/* set = 6.5 of 109.7 = 5.9% of the steps; every dataset
    # that was already enabled keeps its target_share and so shrinks to 94.1% of its former step share. At 2000 steps
    # x 4096 pairs a share of 1.0 is 18 steps: FashionIQ 4.7 epochs, Country211 2.4, Wiki-SS-NQ 1.9, EDIS 1.4,
    # OVEN 0.6, the kb/* sets 0.3 each. Scans: v2data/contamination, ids ood_twins_{a,b,c,d}_20260928, all complete.
    _planned("mmeb/EDIS", "knowledge_doc", "retrieval", "news_t2it", "t>it",
             f"{OOD_TWINS}/mmeb__EDIS/manifest_g0.txt", "I-EDIS", eval_twin="EDIS", epochs_cap=EVAL_TWIN_EPOCHS_CAP,
             enabled=True, rows=57_288, rows_exact=True, target_share=1.0, target_instruction_key="T-IT",
             notes="M-BEIR edis train (25,917 captions, task 2): caption -> news image + headline, one row per positive "
                   "(<= 4 per caption, 2.2 on average). 1 caption dropped (eval query); g1 10 rows, g2 7 rows. No "
                   "explicit negatives: the source's partial matches are image + headline pairs, which RecordV2 "
                   "cannot hold. Images 256 px (short side). License: academic research only (EDIS paper). Strict "
                   "scan ood_twins_a_20260928: 2,552 records blocked (4.5%): 1,814 carry a headline or caption of an "
                   "eval EDIS row, 644 a VisualNews eval caption or photo, 32 an eval EDIS image (re-encoded)."),
    _planned("mmeb/OVEN", "knowledge_doc", "retrieval", "entity_it2it", "it>it",
             f"{OOD_TWINS}/mmeb__OVEN/manifest_g0g1.txt", "I-OVEN", eval_twin="OVEN", epochs_cap=EVAL_TWIN_EPOCHS_CAP,
             enabled=True, rows=132_565, rows_exact=True, target_share=1.0, target_instruction_key="T-WIKI-IT",
             notes="M-BEIR oven train, task 8 (154,460 queries, 2,483 entities): image + question -> the entity's "
                   "Wikipedia image + 'Title. summary' (the OVEN pool entry, as in the eval). The candidate pool is "
                   "shared with the eval: every positive is an eval candidate (g0 is empty; g1 132,565 rows), 14% "
                   "are an eval row's positive (g2, 21,888 rows). 4 rows dropped (eval query images). The strict "
                   "rule (no eval image in a training row) leaves nothing, so this entry is on the middle rule. "
                   "Scan ood_twins_d_20260928 (eval_answers:OVEN): 421 records blocked (367 carry a WebQA eval image, "
                   "25 a text of an eval OVEN row), 77,081 reported as pool candidates and kept."),
    _planned("kb/oven_text", "knowledge_doc", "retrieval", "entity_it2t", "it>t",
             f"{OOD_TWINS}/kb__oven_text/manifest_g0.txt", "N-WIKIPARA", rows=150_749, rows_exact=True,
             enabled=True, target_share=0.5,
             notes="M-BEIR oven train, task 6 (150,753 queries): image + question -> one Wikipedia passage of the "
                   "entity (chosen by hash among the listed positives). Every row is g0: the task-6 entities have no "
                   "Wikipedia image, so none of them is among the eval candidates (which all carry an image). "
                   "Strict scan ood_twins_a_20260928: 90 records blocked (COCO / Visual Genome photos of other tasks)."),
    _planned("kb/infoseek", "knowledge_doc", "retrieval", "entity_it2it", "it>it",
             f"{OOD_TWINS}/kb__infoseek/manifest_g0g1.txt", "I-OVEN", rows=124_490, rows_exact=True,
             enabled=True, target_share=0.5, target_instruction_key="T-WIKI-IT",
             notes="M-BEIR infoseek train, task 8 (143,131 queries, 1,573 entities): OVEN images + a question about "
                   "the entity -> Wikipedia image + passage (chosen by hash among the listed positives). Not an MMEB "
                   "task; same images and entity pool as OVEN, so it is grouped against the OVEN eval rows: g0 "
                   "empty, g1 124,490, g2 18,635, 4 rows dropped (eval query images). Middle rule, scan "
                   "ood_twins_d_20260928: 392 records blocked (391 carry a WebQA eval image)."),
    _planned("kb/infoseek_text", "knowledge_doc", "retrieval", "entity_it2t", "it>t",
             f"{OOD_TWINS}/kb__infoseek_text/manifest_g0.txt", "N-WIKIPARA", rows=141_251, rows_exact=True,
             enabled=True, target_share=0.5,
             notes="M-BEIR infoseek train, task 6 (141,256 queries): image + question -> Wikipedia passage. Every "
                   "row is g0 (see kb/oven_text). Strict scan ood_twins_b_20260928: 6 records blocked."),
    _planned("mmeb/FashionIQ", "composed_i2i", "retrieval", "composed_fashion", "it>i",
             f"{OOD_TWINS}/mmeb__FashionIQ/manifest_g0.txt", "I-FIQ", eval_twin="FashionIQ",
             epochs_cap=EVAL_TWIN_EPOCHS_CAP, enabled=True, rows=15_775, rows_exact=True, target_share=1.0,
             neg_primary="neg_images", k_train_image=1,
             notes="M-BEIR fashioniq train (16,176 queries, task 7): reference image + style note -> target image; "
                   "the reference image is the explicit negative (CIRR recipe). 44 rows dropped (their reference "
                   "image is an eval query image, found by sha256 under another file name); g1 296, g2 60. "
                   "Strict scan ood_twins_a_20260928: 35 records blocked (re-encoded copies of eval images)."),
    _planned("mmeb/Country211", "classification", "classification", "country_label", "i>t",
             f"{OOD_TWINS}/mmeb__Country211/manifest_g0.txt", "I-COUNTRY", eval_twin="Country211",
             epochs_cap=EVAL_TWIN_EPOCHS_CAP, enabled=True, rows=31_650, rows_exact=True, target_share=1.0,
             neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="CLIP country211 train split (150 photos per country, YFCC100M): photo -> country name in the eval "
                   "spelling (builder table COUNTRY_NAMES, checked as a bijection onto the 211 eval labels). The "
                   "valid split (10,550) is built as group gv and not listed in this manifest. The eval photos are "
                   "re-encoded copies, so only the contamination scan can match them: strict scan "
                   "ood_twins_a_20260928 blocked 1 record."),
    _planned("mmeb/Wiki-SS-NQ", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{OOD_TWINS}/mmeb__Wiki-SS-NQ/manifest_g0.txt", "I-WIKISS", eval_twin="Wiki-SS-NQ",
             epochs_cap=EVAL_TWIN_EPOCHS_CAP, enabled=True, rows=40_365, rows_exact=True, target_share=1.0,
             target_instruction_key="T-IMG-NP",
             notes="Tevatron/wiki-ss-nq train (44,002 questions) with page screenshots from Tevatron/wiki-ss-corpus: "
                   "question -> screenshot, <= 2 BM25 hard-negative pages stored (never a positive of the row, never "
                   "an eval candidate). THE 1,000 MMEB EVAL QUESTIONS ARE ROWS OF THIS TRAIN FILE: they are dropped "
                   "at build. The row's target is its FIRST listed positive page: g0 40,365, g1 1,328 (the page is an "
                   "eval candidate), g2 1,306 (it is an eval row's positive). The corpus stores PNG; the eval copies "
                   "are JPEG, byte-identical to PIL quality 75 / 4:2:0 of the corpus image (64 of 64 checked), and "
                   "that encoding is what the shards hold. Strict scan ood_twins_c_20260928: 20 records blocked. "
                   "k_train_image = 0 for now: a page is 961 image tokens, "
                   "so one explicit negative per row makes a step of 1.008M tokens per host, more than t2i_doc holds "
                   "(224 bins = 917k); without it the step is 515k and fits t2i_doc (and t2i_doc__b176). The 2 stored "
                   "negatives per row wait for a geometry of their own."),
    # 2026-09-29: the two held-out tasks that still had a training split to download.
    # Same builder, same staging root, strict rule (manifest g0). ENABLED 2026-09-29 04:08 UTC (share
    # 1.0 each, in round 1 of the at-scale recipe): share sum 109.7 -> 111.7, every other dataset keeps its
    # target_share and so 98.2% of its former step share.
    _planned("mmeb/VizWiz", "qa", "qa", "vqa_vizwiz", "it>t",
             f"{OOD_TWINS}/mmeb__VizWiz/manifest_g0.txt", "I-VQA", eval_twin="VizWiz", epochs_cap=EVAL_TWIN_EPOCHS_CAP,
             enabled=True, rows=20_519, rows_exact=True, target_share=1.0, target_dedup=True,
             notes="VizWiz-VQA train (vizwiz.org, CC BY 4.0; 20,523 questions on photos taken by blind people): photo + "
                   "question -> the MOST FREQUENT of the ten crowd answers, which is how the eval positives were made "
                   "(425 of 425 uniquely matched eval rows; ties go to the answer given first). 'unanswerable' is a "
                   "regular answer (27% of the rows; 21% of the eval positives). Questions verbatim. The eval rows are "
                   "val-split questions, so no training row shares an image file with them (0 dropped at build); "
                   "strict scan ood_twins_e_20260929: 47 records blocked (the same photo as an eval row, taken "
                   "again or re-encoded). No explicit negatives. The photos are large: every image uses the full "
                   "budget (972 to 999 tokens), a step of 512 rows is 458k tokens on average and 473k at p99, more "
                   "than it2t holds (112 bins = 459k, 484 to 512 rows shipped): it sits on the bin tier it2t__b128."),
    _planned("mmeb/Visual7W-Pointing", "grounding", "retrieval", "pointing_crop", "it>i",
             f"{OOD_TWINS}/mmeb__Visual7W-Pointing/manifest_g0.txt", "I-V7WP", eval_twin="Visual7W-Pointing",
             epochs_cap=EVAL_TWIN_EPOCHS_CAP, enabled=True, rows=93_803, rows_exact=True, target_share=1.0,
             neg_primary="neg_images", k_train_image=2, target_instruction_key="T-CROP",
             notes="Visual7W pointing QA, train split (12,881 images, 93,813 questions; the val split, 36,989 rows, "
                   "is built as group gv and not listed in this manifest; the eval rows are TEST-split questions): "
                   "image + the question inside double quotes -> the answer box cut out of the image. The crop is "
                   "the box clamped to the image, JPEG quality 95 / 4:2:0, which reproduces the eval candidate files "
                   "byte for byte (64 of 64 at build, 200 of 200 in the analysis). The three wrong choices of the "
                   "question are stored as explicit negatives; k_train_image = 2 uses the first two, because "
                   "512 rows with three negatives each need 2,048 columns and 2,560 image slots, more than any "
                   "it2i geometry holds (it2i_s: 1,664 columns; with all three a step would ship 416 rows). Images "
                   "are MS COCO photos. Strict scan ood_twins_e_20260929 (train + val shards): 1,173 records "
                   "blocked, 796 of them in the train split (photos of the RefCOCO, RefCOCO-Matching and MSCOCO "
                   "grounding eval rows; 7 near-duplicates of Visual7W-Pointing eval photos). No license stated by "
                   "the source."),
    # 2026-10-02: the full VisualNews release (downloaded and built 2026-10-01).
    # Enabled 2026-10-02 with share 1.5 each (the VisualNews
    # distillation probe: 77.68, VisualNews_i2t +1.4, t2i +0.2); share 3.0 each from 2026-10-03 for the final
    # distillation run. Eval-style instructions of the MMEB VisualNews twins, their geometries.
    _planned("ext/visualnews_t2i", "t2i_i2t", "retrieval", "news_t2i", "t>i",
             f"{OOD_TWINS_VN}/ext__visualnews_t2i/manifest_g0.txt", "I-VNt2i", enabled=True, rows=1_236_464,
             rows_exact=True, target_share=3.0, target_instruction_key="T-IMG",
             notes="VisualNews full release (1,259,732 captioned photos of guardian / usa_today / bbc / washington_post; "
                   "no license stated): caption -> photo, images verbatim. Overlap groups against BOTH MMEB VisualNews "
                   "eval tasks (captions compared by vn_text_key): eval queries dropped (1,019), g0 = no contact "
                   "(1,236,464 rows, this manifest), g1 = caption or photo among the eval candidates (19,437, not "
                   "listed). Strict scan vn_20261001: 3,547 records blocked (EDIS look-alike photos 2,289, VisualNews "
                   "eval photos / captions 1,172)."),
    _planned("ext/visualnews_i2t", "t2i_i2t", "retrieval", "news_i2t", "i>t",
             f"{OOD_TWINS_VN}/ext__visualnews_i2t/manifest_g0.txt", "I-VNi2t", enabled=True, rows=1_236_464,
             rows_exact=True, target_share=3.0,
             notes="The same pairs as ext/visualnews_t2i, reversed: photo -> caption (same groups, same scan verdicts)."),
    # 2026-10-03: recognition data for the held-out ObjectNet / Country211 (downloaded 2026-10-02;
    # builders/ood_twins.py, build b20261003; strict scan recog_20261003). Share 1.0 each (2026-10-03,
    # the recognition-data probe). Label pools: GeoDE's 40 object names; the 211 Country211 countries.
    _planned("ext/geode_obj", "classification", "classification", "object_label", "i>t",
             f"{OOD_TWINS_RECOG}/ext__geode_obj/manifest_g0.txt", "I-OBJ", enabled=True, rows=61_925, rows_exact=True,
             target_share=1.0, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="GeoDE (CC BY 4.0, via the Hugging Face mirror MLap/GeoDE): phone photos of 40 everyday objects taken "
                   "by paid crowd workers in ~20 countries -> the object's readable name. Photos verbatim (about 1.1 MB "
                   "each). Strict scan recog_20261003: 0 of 61,925 records blocked."),
    _planned("ext/geode_country", "classification", "classification", "country_label", "i>t",
             f"{OOD_TWINS_RECOG}/ext__geode_country/manifest_g0.txt", "I-COUNTRY", enabled=True, rows=61_922,
             rows_exact=True, target_share=1.0, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="The same GeoDE photos -> the country they were taken in (the worker's IP country) in the Country211 "
                   "spelling; 3 photos from non-Country211 countries dropped. Strict scan recog_20261003: 0 of 61,922 "
                   "records blocked."),
    _planned("ext/osv5m_country", "classification", "classification", "country_label", "i>t",
             f"{OOD_TWINS_RECOG}/ext__osv5m_country/manifest_g0.txt", "I-COUNTRY", enabled=True, rows=48_483,
             rows_exact=True, target_share=1.0, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="OpenStreetView-5M train (CC BY-SA 4.0, Mapillary street-level photos) -> country in the Country211 "
                   "spelling: at most 300 photos per country (seeded hash) and 2 per capture sequence, 202 countries "
                   "(4.89M photos read, 9,597 outside Country211's countries). Small thumbnails (~50 KB). Strict scan "
                   "recog_osv_20261003."),
    _planned("ext/uco3d_obj", "classification", "classification", "object_label", "i>t",
             f"{OOD_TWINS_RECOG}/ext__uco3d_obj/manifest_g0.txt", "I-OBJ", enabled=False, rows=54_886, rows_exact=True,
             target_share=1.0, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="uCO3D (CC BY 4.0): turn-table videos of objects filmed by crowd workers; 4 evenly spaced frames per "
                   "video (other sides and camera heights), downscaled to <= 1.5 MP, JPEG q90 -> the LVIS category name. "
                   "42 archives of the 10 super-categories closest to ObjectNet: 13,741 videos, 106 categories (78 "
                   "identical frames dropped). Strict scan recog_uco3d_20261003. DISABLED 2026-10-03 evening: superseded "
                   "by ext/uco3d_full (the same source over all archives; never enable both)."),
    # 2026-10-03 evening: more data for ObjectNet / Country211 / ScienceQA's maps (2026-10-03,
    # for final run C; builders/ood_twins.py, build b20261004).
    _planned("ext/uco3d_full", "classification", "classification", "object_label", "i>t",
             f"{OOD_TWINS_MORE}/ext__uco3d_full/manifest_g0.txt", "I-OBJ", enabled=True, rows=141_884, rows_exact=True,
             target_share=1.0, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="uCO3D (CC BY 4.0) over all 112 archives of the 10 super-categories closest to ObjectNet: "
                   "35,489 videos, 216 categories, 4 evenly spaced frames per video downscaled to <= 1.5 MP "
                   "JPEG q90 -> the LVIS category name; replaces ext/uco3d_obj (42 archives). Strict scan uco3d_full_20261003: "
                   "0 of 141,884 records blocked."),
    _planned("ext/country211_valid", "classification", "classification", "country_label", "i>t",
             f"{OOD_TWINS_MORE}/ext__country211_valid/manifest_g0.txt", "I-COUNTRY", enabled=True, rows=10_550,
             rows_exact=True, target_share=0.33, neg_primary="label_pool", k_train_text=8, target_dedup=True,
             notes="CLIP Country211 VALID split (50 photos per country, YFCC100M) -> country name in the eval spelling; "
                   "the train split is mmeb/Country211 (a dataset of its own because that tree manifest is write-once "
                   "and records carry their dataset id). Share 0.33 = the same passes per photo as the train split. "
                   "Strict scan c211valid_20261003: 0 of 10,550 records blocked (strict policy: 1 like a GQA image)."),
    _planned("ext/mapqa", "qa", "qa", "vqa_map", "it>t",
             f"{OOD_TWINS_MORE}/ext__mapqa/manifest_g0.txt", "I-VQA", enabled=True, rows=78_056, rows_exact=True,
             target_share=1.0, target_dedup=True,
             notes="MapQA (Chang et al. 2022, CC BY-SA 4.0) MapQA_S (synthetic data) + MapQA_V (maps regenerated from "
                   "KFF data) train + dev; MapQA_U (KFF's own map images) not used: US state choropleth map (700 x 500) "
                   "+ question -> the states (sorted, comma-joined, at most 8) or the legend range; yes / no and legend "
                   "questions dropped; at most 2 state and 1 value questions per map. For ScienceQA's US-map items. "
                   "Strict scan mapqa_20261003: 0 of 78,056 records blocked, no strict-policy match."),
    # 2026-10-24: synthetic maps in ScienceQA's map templates. The questions reuse the eval's sentence patterns with
    # rewrites; the capitals set does not name the state, so the map has to be read. Built, scanned and spot-checked;
    # registered for a finishing arm at a total share of 0.6. builders/ood_twins.py from
    # Natural Earth maps (public domain). DISABLED
    # here: stage1_registry_docs_hn_fin.py enables them at the plan's shares only under OPENEMBED_FIN_SQA_SYNTH=1, so every
    # recipe that does not ask for them is unchanged. Label pools: each template's own answer set.
    *(_planned(f"ext/sqa_synth_{t}", "qa", "qa", "vqa_map_synth", "it>t",
               f"{OOD_TWINS_SQA_CAPITAL if t == 'capital' else OOD_TWINS_SQA}/ext__sqa_synth_{t}/manifest_g0.txt", "I-VQA",
               enabled=False, rows=n, rows_exact=True, target_share=0.0, neg_primary="label_pool", k_train_text=8,
               target_dedup=True,
               notes=f"Synthetic map (Natural Earth, drawn unlike the eval's IXL maps) + {what} -> {ans}; {n:,} rows. "
                     "Strict scan " + ("sqa_synth_20261024d" if t == "capital" else "sqa_synth_20261024c")
                     + ": 0 blocked, no image hit; image-only WeMM-2B cosine to the eval maps at most 0.874 (tau_src 0.97).")
      for t, n, what, ans in (
          ("capital", 3_000, "a question that never names the state (the map says which one)", "the state's capital"),
          ("state", 1_500, "ScienceQA's state question (its own sentence for 60% of the rows)", "the highlighted state"),
          ("country", 2_910, "ScienceQA's country question", "the highlighted country (194 sovereign states)"),
          ("ocean", 500, "ScienceQA's ocean question", "the highlighted ocean (5)"),
          ("continent", 560, "ScienceQA's continent question", "the highlighted continent (7)"),
          ("colony", 780, "ScienceQA's colony question", "the highlighted one of the 13 colonies"))),
    # 2026-10-10: question -> document page sets for the VisDoc push (a v5p-64 pod for VisDoc,
    # 2026-10-10). builders/visdoc_train.py, build b20261010, strict
    # manifests (g0). All DISABLED here: the arm registries (stage1_registry_visdoc_*.py) enable them with shares.
    _planned("visdoc/visrag_arxivqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_arxivqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=22_454,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, ArxivQA train (arXiv figures): question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 22,454, g1 2,759 "
                   "(page is an eval corpus page), g2 416 (an eval positive page); rows whose question is a VisDoc eval "
                   "query were dropped at build (1,013 in the family). Prompt = the VisDoc eval format byte for byte "
                   "(V-VISDOC query, bare page)."),
    _planned("visdoc/visrag_chartqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_chartqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=4_216,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, ChartQA train: question -> page (builders/visdoc_train.py, build "
                   "b20261010). Groups against the 24 VisDoc eval sets: g0 4,216, g1 6 (page is an eval corpus page), g2 2 "
                   "(an eval positive page); rows whose question is a VisDoc eval query were dropped at build (1,013 in the "
                   "family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/visrag_infovqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_infovqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=17_655,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, InfographicVQA train: question -> page (builders/visdoc_train.py, build "
                   "b20261010). Groups against the 24 VisDoc eval sets: g0 17,655, g1 0 (page is an eval corpus page), g2 0 "
                   "(an eval positive page); rows whose question is a VisDoc eval query were dropped at build (1,013 in the "
                   "family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/visrag_mpdocvqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_mpdocvqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=10_553,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, MP-DocVQA train (multi-page industry documents): question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 10,553, g1 5 "
                   "(page is an eval corpus page), g2 4 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (1,013 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC "
                   "query, bare page)."),
    _planned("visdoc/visrag_plotqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_plotqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=55_440,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, PlotQA train (scientific plots): question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 55,440, g1 8 "
                   "(page is an eval corpus page), g2 1 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (1,013 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC "
                   "query, bare page)."),
    _planned("visdoc/visrag_slidevqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_slidevqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=8_158,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG in-domain training set, SlideVQA train (slide decks): question -> page (builders/visdoc_train.py, "
                   "build b20261010). Groups against the 24 VisDoc eval sets: g0 8,158, g1 7 (page is an eval corpus page), "
                   "g2 1 (an eval positive page); rows whose question is a VisDoc eval query were dropped at build (1,013 in "
                   "the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/colpali_pdf", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__colpali_pdf/manifest_g0.txt", "V-VISDOC", enabled=False, rows=45_676,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="ColPali training set, web PDFs (energy, government, healthcare, AI, shift reports) with Claude queries: "
                   "question -> page (builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 "
                   "45,676, g1 24 (page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a "
                   "VisDoc eval query were dropped at build (412 in the family). Prompt = the VisDoc eval format byte for "
                   "byte (V-VISDOC query, bare page)."),
    _planned("visdoc/colpali_docvqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__colpali_docvqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=39_276,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="ColPali training set, DocVQA train questions on their pages: question -> page (builders/visdoc_train.py, "
                   "build b20261010). Groups against the 24 VisDoc eval sets: g0 39,276, g1 9 (page is an eval corpus page), "
                   "g2 17 (an eval positive page); rows whose question is a VisDoc eval query were dropped at build (412 in "
                   "the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/colpali_tatdqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__colpali_tatdqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=12_409,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="ColPali training set, TAT-DQA train (financial report pages): question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 12,409, g1 0 "
                   "(page is an eval corpus page), g2 508 (an eval positive page); rows whose question is a VisDoc eval "
                   "query were dropped at build (412 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC "
                   "query, bare page)."),
    _planned("visdoc/colpali_infovqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__colpali_infovqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=10_037,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="ColPali training set, InfographicVQA train: question -> page (builders/visdoc_train.py, build "
                   "b20261010). Groups against the 24 VisDoc eval sets: g0 10,037, g1 0 (page is an eval corpus page), g2 0 "
                   "(an eval positive page); rows whose question is a VisDoc eval query were dropped at build (412 in the "
                   "family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/colpali_arxivqa", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__colpali_arxivqa/manifest_g0.txt", "V-VISDOC", enabled=False, rows=7_932,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="ColPali training set, ArxivQA train (arXiv figures, GPT-4V questions): question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 7,932, g1 1,732 "
                   "(page is an eval corpus page), g2 160 (an eval positive page); rows whose question is a VisDoc eval "
                   "query were dropped at build (412 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC "
                   "query, bare page)."),
    # Built after the in-domain sets (rows are estimates until their builds finish; arm D1 enables them).
    _planned("visdoc/visrag_syn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__visrag_syn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=239_141,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="VisRAG synthetic training set: OpenStax textbooks, ICML / NeurIPS 2023 papers, manualslib manuals, "
                   "GPT-4o queries: question -> page (builders/visdoc_train.py, build b20261010). Groups against the 24 "
                   "VisDoc eval sets: g0 239,141, g1 0 (page is an eval corpus page), g2 0 (an eval positive page); rows "
                   "whose question is a VisDoc eval query were dropped at build (65 in the family). Prompt = the VisDoc eval "
                   "format byte for byte (V-VISDOC query, bare page)."),
    _planned("visdoc/docmatix_ir", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__docmatix_ir/manifest_g0.txt", "V-VISDOC", enabled=False, rows=999_996,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="Docmatix-IR queries on Docmatix pages (PDFA documents), one query per page: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 999,996, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (4 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    # vdr-multilingual-train (Apache-2.0), one dataset per query language; rows are the card's until the build ends.
    _planned("visdoc/vdr_en", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__vdr_en/manifest_g0.txt", "V-VISDOC", enabled=False, rows=53_497,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="vdr-multilingual-train, English queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 53,497, g1 1 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    _planned("visdoc/vdr_es", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__vdr_es/manifest_g0.txt", "V-VISDOC", enabled=False, rows=58_734,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="vdr-multilingual-train, Spanish queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 58,734, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    _planned("visdoc/vdr_it", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__vdr_it/manifest_g0.txt", "V-VISDOC", enabled=False, rows=54_938,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="vdr-multilingual-train, Italian queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 54,938, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    _planned("visdoc/vdr_de", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__vdr_de/manifest_g0.txt", "V-VISDOC", enabled=False, rows=58_211,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="vdr-multilingual-train, German queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 58,211, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    _planned("visdoc/vdr_fr", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN}/visdoc__vdr_fr/manifest_g0.txt", "V-VISDOC", enabled=False, rows=55_251,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             notes="vdr-multilingual-train, French queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261010). Groups against the 24 VisDoc eval sets: g0 55,251, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page)."),
    _planned("visdoc/colpali_pdf_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__colpali_pdf_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=45_676,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="ColPali training set, web PDFs (energy, government, healthcare, AI, shift reports) with Claude queries: "
                   "question -> page (builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 "
                   "45,676, g1 24 (page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a "
                   "VisDoc eval query were dropped at build (142 in the family). Prompt = the VisDoc eval format byte for "
                   "byte (V-VISDOC query, bare page). Same-document negatives (--negatives): one explicit negative page per "
                   "row, another page of the same web PDF, never an eval corpus page; 43,777 of 45,700 built rows carry one."),
    _planned("visdoc/colpali_arxivqa_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__colpali_arxivqa_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=7_932,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="ColPali training set, ArxivQA train (arXiv figures, GPT-4V questions): question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 7,932, g1 1,732 "
                   "(page is an eval corpus page), g2 160 (an eval positive page); rows whose question is a VisDoc eval "
                   "query were dropped at build (142 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC "
                   "query, bare page). Same-document negatives (--negatives): one explicit negative page per row, another "
                   "figure of the same paper, never an eval corpus page; 1,600 of 9,824 built rows carry one."),
    _planned("visdoc/docmatix_ir_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__docmatix_ir_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=999_996,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="Docmatix-IR queries on Docmatix pages (PDFA documents), one query per page: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 999,996, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (4 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, another page of "
                   "the same Docmatix example, never an eval corpus page; 725,076 of 999,996 built rows carry one."),
    _planned("visdoc/vdr_en_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__vdr_en_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=53_497,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="vdr-multilingual-train, English queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 53,497, g1 1 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, the first of the "
                   "dataset's own mined negatives with a stored page, never an eval corpus page; 53,495 of 53,498 built rows "
                   "carry one."),
    _planned("visdoc/vdr_es_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__vdr_es_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=58_734,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="vdr-multilingual-train, Spanish queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 58,734, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, the first of the "
                   "dataset's own mined negatives with a stored page, never an eval corpus page; 58,733 of 58,734 built rows "
                   "carry one."),
    _planned("visdoc/vdr_it_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__vdr_it_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=54_938,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="vdr-multilingual-train, Italian queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 54,938, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, the first of the "
                   "dataset's own mined negatives with a stored page, never an eval corpus page; 54,937 of 54,938 built rows "
                   "carry one."),
    _planned("visdoc/vdr_de_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__vdr_de_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=58_211,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="vdr-multilingual-train, German queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 58,211, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, the first of the "
                   "dataset's own mined negatives with a stored page, never an eval corpus page; 58,210 of 58,211 built rows "
                   "carry one."),
    _planned("visdoc/vdr_fr_hn", "knowledge_doc", "retrieval", "q2page", "t>i",
             f"{VISDOC_TRAIN_HN}/visdoc__vdr_fr_hn/manifest_g0.txt", "V-VISDOC", enabled=False, rows=55_251,
             rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
             shuffle_buffer=16384,
             neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
             notes="vdr-multilingual-train, French queries on public web PDF pages: question -> page "
                   "(builders/visdoc_train.py, build b20261012). Groups against the 24 VisDoc eval sets: g0 55,251, g1 0 "
                   "(page is an eval corpus page), g2 0 (an eval positive page); rows whose question is a VisDoc eval query "
                   "were dropped at build (0 in the family). Prompt = the VisDoc eval format byte for byte (V-VISDOC query, "
                   "bare page). Same-document negatives (--negatives): one explicit negative page per row, the first of the "
                   "dataset's own mined negatives with a stored page, never an eval corpus page; 55,250 of 55,251 built rows "
                   "carry one."),
    # 2026-10-24: cross-lingual questions (built, registered disabled):
    # the English rows of three _hn sets with the question translated into ONE of French / Spanish / German by
    # Qwen2.5-VL-7B-Instruct (builders/visdoc_xling.py, build b20261024); page and same-document negative unchanged.
    # The three multilingual ViDoRe v2 tasks ask in en / fr / es / de over English pages. Off here; the finishing
    # registry turns them on with OPENEMBED_FIN_XLING=1. Not in any teacher store (not distilled).
    *(_planned(f"{src}_xl", "knowledge_doc", "retrieval", "q2page", "t>i",
               f"{VISDOC_XLING}/visdoc__{src.split('/')[1]}_xl/manifest_g0.txt", "V-VISDOC", enabled=False, rows=n,
               rows_exact=True, target_share=0.0, target_instruction_key="T-NONE", target_dedup=True,
               shuffle_buffer=16384,
               neg_primary="neg_images", k_train_image=1, geometry="t2i_neg_doc",
               notes=f"{src} with the English question replaced by its French, Spanish or German translation (one language "
                     f"per row, a seeded hash of the source record key; {by_lang}); the page and its same-document negative "
                     "page are the source's. Translated questions checked against every VisDoc eval query (the visdoc_train "
                     "text test): 0 hits. Scan visdoc_xling_20261024: 0 blocked. Prompt = the VisDoc eval format (V-VISDOC "
                     "query, bare page).")
      for src, n, by_lang in (("visdoc/colpali_pdf_hn", 45_552, "fr 15,207, es 15,123, de 15,222"),
                              ("visdoc/vdr_en_hn", 53_337, "fr 17,814, es 17,845, de 17,678"),
                              ("visdoc/docmatix_ir_hn", 50_006, "fr 16,898, es 16,572, de 16,536; a seeded sample of "
                                                                 "whole source files"))),
)

# --------------------------------------------------------------------------- canonical dataset tree (data curation M6)
# 2026-09-15: every dataset reads its directory in the canonical tree $B/datasets/<category_dir>/<dataset_id>/
# (manifest.txt next to card.json; layout, cards and verification: $B/datasets/README.md).
# The specs above stay the LEGACY definitions: they record where each dataset
# came from and every read-time transform, and they are what the tree builds replayed (registry snapshot
# 3dd9e8ca49236cb6). `tree_registry` (src/openembed/datasets_tree/switch.py) maps them to the tree:
#   * rewritten datasets whose tree build passed its equivalence gate (TREE_REWRITTEN_ROWS, exact rows from their
#     _COMPLETE.json): adapter v2native on cleaned RecordV2 shards (transforms baked, contamination rows and exact
#     duplicates removed at build; the loader's blocklist gate accepts the card's "applied_at_build");
#   * rewritten datasets not built yet keep their legacy spec unchanged (none left: all 43 built 2026-09-15);
#   * rebuilds (TREE_BUILD_IDS): the dataset reads <dataset dir>/<build_id>/manifest.txt; the dataset root card names
#     the current build and the loader refuses any other manifest (superseded builds are kept, never read).
#     v2 of mmeb/WebQA, text/fever, text/trivia_qa: contamination scan of their v1 tree shards removed at build
#     (enabled 2026-09-15); v2 of text/paq: one more OVEN block (neg_text#5) published after its v1 build;
#   * relocated (grd/*): the byte-identical tree copy of the M2 builds;
#   * in_place / pool: the frozen tree manifest of the SAME original shard URIs (+ the original #src filter);
#   * unavailable: their (empty) tree directory, still disabled.
from openembed.datasets_tree.switch import tree_registry  # noqa: E402

TREE_REWRITTEN_ROWS: dict[str, int] = {
    "cls/places365": 1_802_452,
    "ext/lov_ai2d": 7_438,          # built 2026-09-16 (gate: 7438 rows, 16 shards, 1563 sampled, 0 mismatches)
    "doc/colpali_train": 7_609,
    "doc/docbank_pages": 248_673,
    "doc/docbank_spans": 612_913,
    "doc/docvqa_q2page": 110_582,
    "ext/cauldron_dvqa": 255_000,
    "ext/cauldron_st_vqa": 23_083,
    "ext/cauldron_vqav2": 253_457,
    "ext/docmatix": 47_228,
    "ext/llavanext_vqa": 450_944,
    "ext/lov_tqa": 29_834,
    "mmeb/A-OKVQA": 17_052,
    "mmeb/CIRR": 25_892,
    "mmeb/ChartQA": 28_127,
    "mmeb/DocVQA": 39_460,
    "mmeb/GQA": 47_981,
    "mmeb/HatefulMemes": 8_500,
    "mmeb/ImageNet-1K": 100_000,
    "mmeb/InfographicsVQA": 23_944,
    "mmeb/MSCOCO_grd": 27_782,
    "mmeb/MSCOCO_i2t": 99_997,
    "mmeb/MSCOCO_t2i": 50_000,
    "mmeb/N24News": 48_544,
    "mmeb/NIGHTS": 15_941,
    "mmeb/OK-VQA": 9_007,
    "mmeb/SUN397": 19_666,
    "mmeb/ScienceQA": 4_622,
    "mmeb/TextVQA": 31_303,
    "mmeb/VOC2007": 7_844,
    "mmeb/VisDial": 99_196,
    "mmeb/Visual7W": 69_756,
    "mmeb/VisualNews_i2t": 99_883,
    "mmeb/VisualNews_t2i": 49_938,
    "mmeb/WebQA": 17_165,
    "text/allnli": 55_345,
    "text/fever": 186_580,
    "text/gooaq": 1_210_960,
    "text/hotpotqa": 169_022,
    "text/msmarco_passage": 299_997,
    "text/msmarco_v21": 499_865,
    "text/nq": 99_239,
    "text/paq": 1_199_997,
    "text/quora_dup": 99_997,
    "text/trivia_qa": 77_082,
}
TREE_BUILD_IDS: dict[str, str] = {
    # 2026-09-17 in_place rebuilds. v2 of anyedit / crispedit / scaleedit: the v1 freeze captured 1310 staged
    # shards of each corpus while the raw bucket held 2069 / 2129 / 2817 (staged, converted, scanned
    # edit_step2_20260917). v3 (and v2 of imgedit / omniedit): the PHYSICAL clean -- exact duplicate training
    # pairs (record_key over raw bytes, byte-verified) and contamination-blocked rows removed frame for frame
    # into <stem>.<build>.tfrecord objects; the superseded shards were deleted.
    # Their read-time dedup skip lists are gone with them.
    "edit/anyedit": "v3",
    "edit/crispedit": "v3",
    "edit/scaleedit": "v3",
    "edit/imgedit": "v2",
    "edit/omniedit": "v2",
    "edit/hqedit": "v2",
    "edit/nhredit2": "v2",
    "ext/cauldron_st_vqa": "v3",
    "ext/cauldron_vqav2": "v3",
    "ext/llavanext_vqa": "v3",
    "mmeb/WebQA": "v3",
    "text/fever": "v2",
    "text/paq": "v3",
    "text/trivia_qa": "v3",
    "doc/docvqa_q2page": "v2",
    "mmeb/A-OKVQA": "v2",
    "mmeb/CIRR": "v2",
    "mmeb/ChartQA": "v2",
    "mmeb/DocVQA": "v2",
    "mmeb/GQA": "v2",
    "mmeb/ImageNet-1K": "v2",
    "mmeb/MSCOCO_grd": "v2",
    "mmeb/MSCOCO_i2t": "v2",
    "mmeb/MSCOCO_t2i": "v2",
    "mmeb/N24News": "v2",
    "mmeb/OK-VQA": "v2",
    "mmeb/SUN397": "v2",
    "mmeb/ScienceQA": "v2",
    "mmeb/TextVQA": "v2",
    "mmeb/VisDial": "v2",
    "mmeb/Visual7W": "v2",
    "mmeb/VisualNews_i2t": "v2",
    "mmeb/VisualNews_t2i": "v2",
    "text/hotpotqa": "v2",
    "text/msmarco_passage": "v2",
    "text/msmarco_v21": "v2",
    "text/nq": "v2",
}
TREE_DEDUP_SKIP: dict[str, dict] = {
    "cls/imagenet21k": {"rows": 247_331, "sha256": "ddd8d3e8adf3a761c81d5eb1438f52fc80f688cb244284072bf9a78a818b5e79"},
    "edit/aurora": {"rows": 8_659, "sha256": "389140ad0214a86f1e6769e75cad4d3247b252a0b54eb7399b8dc9b4ee47f752"},
    "edit/pica": {"rows": 13, "sha256": "eafa1a9936e602c2fb4e619e53fff6c490a12cb65e9948cd3eefe01e26dc9a01"},
    "edit/refedit": {"rows": 24, "sha256": "5a47d643ef11cdfd25e6f1d0b739d36aa2d9f41ba8242eb25ca0e9980cac8e2f"},
    "enrich/cap_dense": {"rows": 1_001, "sha256": "b06a8d47c49e2b84f7cecd2003b0167c7be436af1938edcbd258df8b4e1592a8"},
    "enrich/cap_web": {"rows": 137_140, "sha256": "b41ddb7ab7701ad66f394421377aae397c423625fa5bd0077baccf96633c67c2"},
    "enrich/qa_attribute": {"rows": 180_079, "sha256": "df718f8bd651a43e118c3209096053805cd5529a1ec50a52ae98fa0a8a168816"},
    "enrich/qa_count": {"rows": 55_201, "sha256": "e6342fa2b4e55c77d1a44989162d8f966a9799505934aec63237f32030979abd"},
    "enrich/qa_misc": {"rows": 18_339, "sha256": "ddf2bbc86a11be0b38730b8b464b927a3e398d90005e4230ff6b885def0c4a7a"},
    "enrich/qa_object": {"rows": 60_034, "sha256": "30cc5a6962d2e48f35f3ebb999fad0a8f3225c82dc72c8014d89e12464f95027"},
    "enrich/qa_ocr": {"rows": 103_101, "sha256": "85b1b02e6c7b2f66d49ea5f7bcd35298fb4ff9d2109284c8e5b1f59331b8ed4b"},
    "enrich/qa_spatial": {"rows": 81_101, "sha256": "9d40ddaf8045fa87ea3cc4cc83985be22ea9af5396bcdbf82b434af4a1b0051f"},
    "enrich/qa_state": {"rows": 32_357, "sha256": "b78fe173202ab35b1a36ab860eaefb79248d038ef1e521653de6d833289a6a9e"},
    "enrich/ret": {"rows": 59_917, "sha256": "c7e22b7901a664d676a87e41fa8d1fb2e29368f7083a9d1061bcddb777f7853a"},
    "gen/cls_attr": {"rows": 231, "sha256": "56c8bf6f38c1fa10f8e182c75c6f4da121bad77b908157c60061668c6eda9d4e"},
    "gen/ocr_count_spatial": {"rows": 150, "sha256": "30770045497a7e0b52ca182b0c17d69edf3779f24154fa6b44a0c67ec9b19478"},
    "gen/vqa": {"rows": 525, "sha256": "e66cd454df2e3e9ff3fdd1ce1e53722dd2d011836374804c0fec8dfdb0d3e11f"},
}
# --- short-answer canonicalization (records.answer_norm_text) -------------------------------------
# Measured on the 14 mining candidate pools: answers that mean the
# same but are written differently ('2.' / 'Two.', '001' / '1' / 'one', 'orange' / 'oranges') get
# DIFFERENT candidate keys today, so each is the other's in-batch false negative -- and the tau_dup
# calibration showed a cosine threshold cannot catch them (they sit BELOW genuine hard negatives).
# Enabled for short-answer QA only. NOT for classification: cls/imagenet21k's vocabulary has 32
# collisions under the canonical form ('quoit'/'quoits'), which would make a label unpickable, while
# the five MMEB label sets have none, so enabling them would change nothing.
ANSWER_NORM_TYPES: frozenset[str] = frozenset({"qa"})
REGISTRY = tuple(dataclasses.replace(s, answer_norm=True)
                 if (s.wemm_type in ANSWER_NORM_TYPES and target_has_text(s.modality_sig)) else s
                 for s in REGISTRY)

LEGACY_REGISTRY: tuple[DatasetSpec, ...] = REGISTRY
REGISTRY = tree_registry(LEGACY_REGISTRY, rewritten_rows=TREE_REWRITTEN_ROWS, build_ids=TREE_BUILD_IDS,
                         dedup_skip=TREE_DEDUP_SKIP)
