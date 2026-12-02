"""Builders for the training splits of benchmark tasks that had no training data in the registry.

Downloaded on 2026-09-28. Every build runs on a host that holds the raw files locally
(eval-host), writes RecordV2 shards to a local directory and never touches GCS; the upload is a separate step.

Datasets
--------
================  =====  ==========================================================================
dataset_id        sig    rows
================  =====  ==========================================================================
mmeb/EDIS         t>it   M-BEIR edis train: news caption -> image + headline (one row per positive)
mmeb/OVEN         it>it  M-BEIR oven train, task 8: image + question -> Wikipedia image + summary
kb/oven_text      it>t   M-BEIR oven train, task 6: image + question -> Wikipedia passage
kb/infoseek       it>it  M-BEIR infoseek train, task 8
kb/infoseek_text  it>t   M-BEIR infoseek train, task 6
mmeb/FashionIQ    it>i   M-BEIR fashioniq train: reference image + note -> target image
mmeb/Country211   i>t    CLIP country211 train (+ valid as group ``gv``): photo -> country name
ext/country211_valid  i>t  the same, valid split only, as its own dataset (2026-10-03)
mmeb/Wiki-SS-NQ   t>i    Tevatron/wiki-ss-nq train: question -> Wikipedia page screenshot
mmeb/VizWiz       it>t   VizWiz-VQA train: photo taken by a blind person + question -> most frequent answer
mmeb/Visual7W-Pointing  it>i  Visual7W pointing train (+ val as ``gv``): image + question -> crop of the answer box
ext/mapqa         it>t   MapQA_S + MapQA_V train/dev (2026-10-03): US choropleth map + question -> states or a range
================  =====  ==========================================================================

The last two were downloaded on 2026-09-29. Their eval rows were reverse-engineered from the sources:
* VizWiz: the eval rows are val-split questions; the target is the MOST FREQUENT of the ten crowd answers (425 of 425
  uniquely matched rows), "unanswerable" included (214 of the 1000 eval rows). Questions are kept verbatim.
* Visual7W-Pointing: the eval rows are test-split questions written inside double quotes; the target is the answer
  box cut out of the image, clamped to the image and saved as JPEG quality 95 with 4:2:0 subsampling (``JPEG_CROP``):
  200 of 200 eval positives reproduced byte for byte. The three wrong choices of a question are stored as explicit
  negatives (the eval does not use them: its candidates are the other questions' answer boxes).

Text and image bytes are taken verbatim from the sources (the MMEB eval rows of EDIS, OVEN and FashionIQ are
M-BEIR test rows, so the training rows have the eval format by construction). ``instruction`` stays empty: the
registry supplies the instructions at train time.

One exception to "verbatim": the Wiki-SS corpus stores its 980 x 980 screenshots as PNG, and the MMEB eval copies are
JPEG. They are byte-identical to ``PIL`` saving the corpus image with quality 75 and 4:2:0 subsampling (checked on
eval candidates, 2026-09-28), so the builder stores exactly that encoding (``to_eval_jpeg``) and the plan records how
many eval candidates it reproduced byte for byte.

Overlap with the evaluation set -> groups
-----------------------------------------
Every row is compared with the MMEB eval rows of its twin task (``kb/*`` rows with OVEN, whose images and
entities they share). Identity is the source's own id (image file stem, entity id, document id), the sha256 of
the encoded image bytes where the eval image files are available, and the normalized text of text targets.

* **dropped**: the row's QUERY is an eval query: the normalized text for ``t>*`` rows, the image for ``i*>*`` rows.
* **g2**: the row's positive is the positive of some eval row (same entity / document / image / text).
* **g1**: the row's positive appears among the eval candidates, or (composed retrieval) its reference image does.
* **g0**: no overlap.

The groups are written to separate shard sets, so the contamination policy is a choice of manifest and needs no
rebuild: strict = g0; "never trained on an eval answer" = g0 + g1; "eval queries removed" = g0 + g1 + g2.
Near-duplicate images (re-encodes, resizes) are NOT detected here; that is the contamination scan's job.

Pipeline: ``plan`` (row descriptors, overlap groups, shard assignment; images are only hashed) -> ``build`` (one task
per output shard) -> ``_COMPLETE.json``.

    PYTHONPATH=src python3 -m openembed.builders.ood_twins plan  --dataset mmeb/EDIS --out O --procs 64
    PYTHONPATH=src python3 -m openembed.builders.ood_twins build --dataset mmeb/EDIS --out O --procs 64
"""
from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Mapping, Sequence

from openembed import records as R

SCHEMA = "wemm_ood_twins_build_v1"
SEED = 20260928
TARGET_SHARD_BYTES = 384 << 20
MIN_SHARDS = 16                  # a file-level split over 8 hosts needs >= 2 x hosts shards
GROUPS = ("g0", "g1", "g2", "gv")
MAX_POS_EDIS = 4                 # positives per caption (EDIS lists up to 12 equally relevant images)
MAX_NEG_WIKISS = 2               # hard-negative screenshots stored per row
JPEG_EVAL = {"format": "JPEG", "quality": 75, "subsampling": 2}   # the encoding of the MMEB Wiki-SS-NQ eval copies
JPEG_CROP = {"format": "JPEG", "quality": 95, "subsampling": 2}   # the encoding of the MMEB Visual7W-Pointing crops

# Defaults = where the 2026-09-28 build ran (eval-host); every one of them is a command line option.
RAW = "/data/omni_data_raw"
BUILD = "/data/omni_build"
EVAL_ROWS = os.path.expanduser("~/mmeb_eval/data/image-query")
EVAL_IMAGES = "/data/MMEB/image-tasks"

L_MBEIR = "via TIGER-Lab/M-BEIR (card: MIT); upstream terms apply"
L_VISUALNEWS = ("VisualNews (Liu et al. 2021, www.cs.rice.edu/~vo9/visualnews, full release origin.tar): no license "
                "stated; news photos and captions of The Guardian, BBC, USA Today and The Washington Post")
LICENSES = {
    "mmeb/EDIS": f"EDIS: academic research only (paper, ethics statement); {L_MBEIR}",
    "mmeb/OVEN": f"OVEN: annotations Apache-2.0, Wikipedia text and images CC BY-SA; {L_MBEIR}",
    "kb/oven_text": f"OVEN: annotations Apache-2.0, Wikipedia text CC BY-SA; {L_MBEIR}",
    "kb/infoseek": f"InfoSeek: annotations Apache-2.0, Wikipedia text and images CC BY-SA; {L_MBEIR}",
    "kb/infoseek_text": f"InfoSeek: annotations Apache-2.0, Wikipedia text CC BY-SA; {L_MBEIR}",
    "mmeb/FashionIQ": f"FashionIQ: annotations CDLA-Permissive-1.0, product images owned by their sellers; {L_MBEIR}",
    "mmeb/Country211": "Country211 (OpenAI CLIP): YFCC100M photos, each under its uploader's Creative Commons license",
    "ext/country211_valid": "Country211 (OpenAI CLIP), valid split: YFCC100M photos, each under its uploader's Creative "
                            "Commons license",
    "mmeb/Wiki-SS-NQ": "Tevatron/wiki-ss-nq: Wikipedia screenshots CC BY-SA, Natural Questions CC BY-SA 3.0",
    "mmeb/VizWiz": "VizWiz-VQA (vizwiz.org): CC BY 4.0",
    "mmeb/Visual7W-Pointing": "Visual7W (ai.stanford.edu/~yukez/visual7w): no license stated; images from MS COCO "
                              "(Flickr photos under their uploaders' licenses)",
    "ext/visualnews_t2i": L_VISUALNEWS,
    "ext/visualnews_i2t": L_VISUALNEWS,
    "ext/geode_obj": "GeoDE (Ramaswamy et al. 2023, geodiverse-data-collection.cs.princeton.edu): CC BY 4.0; "
                     "photos commissioned from paid crowd workers; via the Hugging Face mirror MLap/GeoDE",
    "ext/geode_country": "GeoDE (Ramaswamy et al. 2023, geodiverse-data-collection.cs.princeton.edu): CC BY 4.0; "
                         "photos commissioned from paid crowd workers; via the Hugging Face mirror MLap/GeoDE",
    "ext/osv5m_country": "OpenStreetView-5M (Astruc et al. 2024, huggingface.co/datasets/osv5m/osv5m): CC BY-SA 4.0; "
                         "Mapillary street-level images",
    "ext/uco3d_obj": "uCO3D (Liu et al. 2025, github.com/facebookresearch/uco3d): CC BY 4.0; frames extracted from the "
                     "turn-table RGB videos (4 per video, downscaled, JPEG)",
    "ext/uco3d_full": "uCO3D (Liu et al. 2025, github.com/facebookresearch/uco3d): CC BY 4.0; frames extracted from the "
                      "turn-table RGB videos (4 per video, downscaled, JPEG); all 112 archives of 10 super-categories",
    "ext/mapqa": "MapQA (Chang et al. 2022, github.com/OSU-slatelab/MapQA): CC BY-SA 4.0; MapQA_S (synthetic data) and "
                 "MapQA_V (maps regenerated from KFF data); MapQA_U (map images scraped from KFF) not used; train + dev",
    **{f"ext/sqa_synth_{t}": ("synthetic (ours, 2026-10-24): maps drawn from Natural Earth vector data (public domain, "
                              "naturalearthdata.com) by artifacts/sqa_synth_plan_2026-10-24/render_sqa_maps.py; questions "
                              + ("about the highlighted state's capital that never name the state (the map decides)"
                                 if t == "capital" else "in ScienceQA's map templates (its own sentences and paraphrases)")
                              + ", answers are public facts")
       for t in ("capital", "state", "country", "ocean", "continent", "colony")},
}
SQA_SYNTH_DIR = "sqa_synth_v3"   # under RAW: render_sqa_maps.py output (img/, rows.jsonl); v2 = framing and marking fixes after
                                 # the spot check (b20261024c); v3 = v2 with state-free capital questions, pictures byte-identical

# 2026-10-02 recognition data for ObjectNet / Country211. GeoDE's 40 object names as
# readable labels (the mirror stores snake_case ids), and the two country spellings that differ from Country211's.
GEODE_OBJECT_NAMES: dict[str, str] = {
    "bag": "bag", "chair": "chair", "hairbrush_comb": "hairbrush or comb", "plate_of_food": "plate of food",
    "toothbrush": "toothbrush", "medicine": "medicine", "hat": "hat", "cleaning_equipment": "cleaning equipment",
    "tree": "tree", "car": "car", "spices": "spices", "toy": "toy", "stove": "stove",
    "toothpaste_toothpowder": "toothpaste or tooth powder", "hand_soap": "hand soap", "light_switch": "light switch",
    "dustbin": "dustbin", "cooking_pot": "cooking pot", "bicycle": "bicycle", "streetlight_lantern": "streetlight or lantern",
    "road_sign": "road sign", "fence": "fence", "front_door": "front door", "jug": "jug", "house": "house",
    "light_fixture": "light fixture", "lighter": "lighter", "truck": "truck", "storefront": "storefront",
    "candle": "candle", "backyard": "backyard", "dog": "dog", "waste_container": "waste container",
    "religious_building": "religious building", "bus": "bus", "flag": "flag", "stall": "stall",
    "monument": "monument", "boat": "boat", "wheelbarrow": "wheelbarrow",
}
GEODE_COUNTRY_FIX = {"United_Arab_Emirates": "United Arab Emirates", "United_Kingdom": "United Kingdom"}
OSV_PER_COUNTRY = 300            # street-view photos kept per country (OSV-5M follows population density: cap it)


@dataclass(frozen=True)
class Twin:
    dataset_id: str
    wemm_type: str
    task_subtype: str
    sig: str
    eval_task: str | None        # MMEB task whose eval rows define the overlap groups
    source: str                  # planner family: mbeir | country211 | wikiss | vizwiz | v7w | visualnews | geode | osv5m | uco3d | mapqa
    mbeir_name: str = ""         # M-BEIR dataset name (train file, pools)
    mbeir_task: int = -1         # M-BEIR task id kept from the train file
    pos_prefix: str = ""         # M-BEIR: candidate id prefix the positive must have ("" = any)


DATASETS: dict[str, Twin] = {t.dataset_id: t for t in (
    Twin("mmeb/EDIS", "retrieval", "news_t2it", "t>it", "EDIS", "mbeir", "edis", 2),
    Twin("mmeb/OVEN", "retrieval", "entity_it2it", "it>it", "OVEN", "mbeir", "oven", 8, "5:"),
    Twin("kb/oven_text", "retrieval", "entity_it2t", "it>t", "OVEN", "mbeir", "oven", 6),
    Twin("kb/infoseek", "retrieval", "entity_it2it", "it>it", "OVEN", "mbeir", "infoseek", 8),
    Twin("kb/infoseek_text", "retrieval", "entity_it2t", "it>t", "OVEN", "mbeir", "infoseek", 6),
    Twin("mmeb/FashionIQ", "retrieval", "composed_fashion", "it>i", "FashionIQ", "mbeir", "fashioniq", 7),
    Twin("mmeb/Country211", "classification", "country_label", "i>t", "Country211", "country211"),
    # the VALID split as a dataset of its own (2026-10-03, build b20261004): mmeb/Country211's tree manifest is
    # write-once (train only) and records carry their dataset id, so the gv shards of b20260928 cannot be reused
    Twin("ext/country211_valid", "classification", "country_label", "i>t", "Country211", "country211"),
    Twin("mmeb/Wiki-SS-NQ", "retrieval", "q2page", "t>i", "Wiki-SS-NQ", "wikiss"),
    Twin("mmeb/VizWiz", "qa", "vqa_vizwiz", "it>t", "VizWiz", "vizwiz"),
    Twin("mmeb/Visual7W-Pointing", "retrieval", "pointing_crop", "it>i", "Visual7W-Pointing", "v7w"),
    # the full VisualNews release (downloaded 2026-10-01); overlap groups against BOTH VisualNews eval tasks
    Twin("ext/visualnews_t2i", "retrieval", "news_t2i", "t>i", None, "visualnews"),
    Twin("ext/visualnews_i2t", "retrieval", "news_i2t", "i>t", None, "visualnews"),
    # recognition data for the held-out ObjectNet / Country211 (2026-10-02); no eval twin: the contamination scan
    # compares them with every eval image
    Twin("ext/geode_obj", "classification", "object_label", "i>t", None, "geode"),
    Twin("ext/geode_country", "classification", "country_label", "i>t", None, "geode"),
    Twin("ext/osv5m_country", "classification", "country_label", "i>t", None, "osv5m"),
    Twin("ext/uco3d_obj", "classification", "object_label", "i>t", None, "uco3d"),
    # the same source over all 112 archives of the 10 super-categories (2026-10-03, build b20261004): a new id because
    # the tree manifest of ext/uco3d_obj is write-once and records carry their dataset id
    Twin("ext/uco3d_full", "classification", "object_label", "i>t", None, "uco3d"),
    # map questions for ScienceQA's US-map items (2026-10-03); no eval twin either
    Twin("ext/mapqa", "qa", "vqa_map", "it>t", None, "mapqa"),
    # synthetic map questions in ScienceQA's map templates (2026-10-24): Natural Earth maps drawn
    # in a style unlike the eval's, one dataset per template. No
    # eval twin: the answers ARE the templates' answer sets by design (state capitals, countries, ...), so grouping by
    # answer text would drop every row; the contamination scan compares every map with every eval image.
    *(Twin(f"ext/sqa_synth_{t}", "qa", "vqa_map_synth", "it>t", None, "sqa_synth") for t in
      ("capital", "state", "country", "ocean", "continent", "colony")),
)}

MBEIR_POOLS = {
    "edis": ("mbeir_edis_task2_cand_pool.jsonl",),
    "fashioniq": ("mbeir_fashioniq_task7_cand_pool.jsonl",),
    "oven": ("mbeir_oven_task6_cand_pool.jsonl", "mbeir_oven_task8_cand_pool.jsonl",
             "mbeir_infoseek_task6_cand_pool.jsonl", "mbeir_infoseek_task8_cand_pool.jsonl"),
    "infoseek": ("mbeir_oven_task6_cand_pool.jsonl", "mbeir_oven_task8_cand_pool.jsonl",
                 "mbeir_infoseek_task6_cand_pool.jsonl", "mbeir_infoseek_task8_cand_pool.jsonl"),
}

# ISO 3166-1 alpha-2 folder name -> the MMEB Country211 candidate string (the CLIP class names). ``validate_countries``
# checks that this is a bijection onto the 211 eval labels before anything is built.
COUNTRY_NAMES: dict[str, str] = {
    "AD": "Andorra", "AE": "United Arab Emirates", "AF": "Afghanistan", "AG": "Antigua and Barbuda", "AI": "Anguilla",
    "AL": "Albania", "AM": "Armenia", "AO": "Angola", "AQ": "Antarctica", "AR": "Argentina", "AT": "Austria",
    "AU": "Australia", "AW": "Aruba", "AX": "Aland Islands", "AZ": "Azerbaijan", "BA": "Bosnia and Herzegovina",
    "BB": "Barbados", "BD": "Bangladesh", "BE": "Belgium", "BF": "Burkina Faso", "BG": "Bulgaria", "BH": "Bahrain",
    "BJ": "Benin", "BM": "Bermuda", "BN": "Brunei Darussalam", "BO": "Bolivia",
    "BQ": "Bonaire, Saint Eustatius and Saba", "BR": "Brazil", "BS": "Bahamas", "BT": "Bhutan", "BW": "Botswana",
    "BY": "Belarus", "BZ": "Belize", "CA": "Canada", "CD": "DR Congo", "CF": "Central African Republic",
    "CH": "Switzerland", "CI": "Cote d'Ivoire", "CK": "Cook Islands", "CL": "Chile", "CM": "Cameroon", "CN": "China",
    "CO": "Colombia", "CR": "Costa Rica", "CU": "Cuba", "CV": "Cabo Verde", "CW": "Curacao", "CY": "Cyprus",
    "CZ": "Czech Republic", "DE": "Germany", "DK": "Denmark", "DM": "Dominica", "DO": "Dominican Republic",
    "DZ": "Algeria", "EC": "Ecuador", "EE": "Estonia", "EG": "Egypt", "ES": "Spain", "ET": "Ethiopia", "FI": "Finland",
    "FJ": "Fiji", "FK": "Falkland Islands", "FO": "Faeroe Islands", "FR": "France", "GA": "Gabon",
    "GB": "United Kingdom", "GD": "Grenada", "GE": "Georgia", "GF": "French Guiana", "GG": "Guernsey", "GH": "Ghana",
    "GI": "Gibraltar", "GL": "Greenland", "GM": "Gambia", "GP": "Guadeloupe", "GR": "Greece",
    "GS": "South Georgia and South Sandwich Is.", "GT": "Guatemala", "GU": "Guam", "GY": "Guyana", "HK": "Hong Kong",
    "HN": "Honduras", "HR": "Croatia", "HT": "Haiti", "HU": "Hungary", "ID": "Indonesia", "IE": "Ireland",
    "IL": "Israel", "IM": "Isle of Man", "IN": "India", "IQ": "Iraq", "IR": "Iran", "IS": "Iceland", "IT": "Italy",
    "JE": "Jersey", "JM": "Jamaica", "JO": "Jordan", "JP": "Japan", "KE": "Kenya", "KG": "Kyrgyz Republic",
    "KH": "Cambodia", "KN": "St. Kitts and Nevis", "KP": "North Korea", "KR": "South Korea", "KW": "Kuwait",
    "KY": "Cayman Islands", "KZ": "Kazakhstan", "LA": "Laos", "LB": "Lebanon", "LC": "St. Lucia",
    "LI": "Liechtenstein", "LK": "Sri Lanka", "LR": "Liberia", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia",
    "LY": "Libya", "MA": "Morocco", "MC": "Monaco", "MD": "Moldova", "ME": "Montenegro", "MF": "Saint-Martin",
    "MG": "Madagascar", "MK": "Macedonia", "ML": "Mali", "MM": "Myanmar", "MN": "Mongolia", "MO": "Macau",
    "MQ": "Martinique", "MR": "Mauritania", "MT": "Malta", "MU": "Mauritius", "MV": "Maldives", "MW": "Malawi",
    "MX": "Mexico", "MY": "Malaysia", "MZ": "Mozambique", "NA": "Namibia", "NC": "New Caledonia", "NG": "Nigeria",
    "NI": "Nicaragua", "NL": "Netherlands", "NO": "Norway", "NP": "Nepal", "NZ": "New Zealand", "OM": "Oman",
    "PA": "Panama", "PE": "Peru", "PF": "French Polynesia", "PG": "Papua New Guinea", "PH": "Philippines",
    "PK": "Pakistan", "PL": "Poland", "PR": "Puerto Rico", "PS": "Palestine", "PT": "Portugal", "PW": "Palau",
    "PY": "Paraguay", "QA": "Qatar", "RE": "Reunion", "RO": "Romania", "RS": "Serbia", "RU": "Russia", "RW": "Rwanda",
    "SA": "Saudi Arabia", "SB": "Solomon Islands", "SC": "Seychelles", "SD": "Sudan", "SE": "Sweden",
    "SG": "Singapore", "SH": "St. Helena", "SI": "Slovenia", "SJ": "Svalbard and Jan Mayen Islands", "SK": "Slovakia",
    "SL": "Sierra Leone", "SM": "San Marino", "SN": "Senegal", "SO": "Somalia", "SS": "South Sudan",
    "SV": "El Salvador", "SX": "Sint Maarten", "SY": "Syria", "SZ": "Eswatini", "TG": "Togo", "TH": "Thailand",
    "TJ": "Tajikistan", "TL": "Timor-Leste", "TM": "Turkmenistan", "TN": "Tunisia", "TO": "Tonga", "TR": "Turkey",
    "TT": "Trinidad and Tobago", "TW": "Taiwan", "TZ": "Tanzania", "UA": "Ukraine", "UG": "Uganda",
    "US": "United States", "UY": "Uruguay", "UZ": "Uzbekistan", "VA": "Vatican", "VE": "Venezuela",
    "VG": "British Virgin Islands", "VI": "United States Virgin Islands", "VN": "Vietnam", "VU": "Vanuatu",
    "WS": "Samoa", "XK": "Kosovo", "YE": "Yemen", "ZA": "South Africa", "ZM": "Zambia", "ZW": "Zimbabwe",
}


# ============================================================================ small helpers
def norm(s: str | None) -> str:
    return R.normalize_text(s or "")


def _u64(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def stem(path: str | None) -> str:
    return os.path.splitext(os.path.basename(path or ""))[0]


def slug(dataset_id: str) -> str:
    return dataset_id.replace("/", "__")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha_size(path: str) -> tuple[str, str, int]:
    try:
        return path, sha256_file(path), os.path.getsize(path)
    except OSError:
        return path, "", -1


def hash_files(paths: Iterable[str], procs: int) -> dict[str, tuple[str, int]]:
    """path -> (sha256 hex, size); a missing file maps to ("", -1)."""
    paths = sorted(set(paths))
    if not paths:
        return {}
    if procs <= 1 or len(paths) < 64:
        return {p: (s, n) for p, s, n in map(_sha_size, paths)}
    with mp.Pool(procs) as pool:
        return {p: (s, n) for p, s, n in pool.imap_unordered(_sha_size, paths, chunksize=256)}


# ============================================================================ eval rows
@dataclass
class EvalIndex:
    """What the twin task's eval rows contain, in the identities the planners compare with."""

    task: str
    rows: int = 0
    query_texts: set = field(default_factory=set)      # normalized
    query_ids: set = field(default_factory=set)        # image file stems
    pos_ids: set = field(default_factory=set)
    cand_ids: set = field(default_factory=set)
    pos_texts: set = field(default_factory=set)        # normalized, non-empty
    cand_texts: set = field(default_factory=set)
    query_sha: set = field(default_factory=set)        # sha256 hex of the eval image files (may be empty)
    pos_sha: set = field(default_factory=set)
    cand_sha: set = field(default_factory=set)
    images_hashed: int = 0
    images_missing: int = 0

    def summary(self) -> dict:
        return {"task": self.task, "rows": self.rows, "query_texts": len(self.query_texts),
                "query_images": len(self.query_ids), "positives": len(self.pos_ids),
                "candidates": len(self.cand_ids), "candidate_texts": len(self.cand_texts),
                "images_hashed": self.images_hashed, "images_missing": self.images_missing}


_DOCID = re.compile(r"^image_(.+)$")


def eval_id(path: str | None, task: str) -> str:
    """Identity of an eval image path: the file stem; Wiki-SS-NQ 'image_<docid>' -> '<docid>'."""
    s = stem(path)
    if task == "Wiki-SS-NQ":
        m = _DOCID.match(s)
        return m.group(1) if m else s
    return s


def eval_index_from_rows(task: str, rows: Sequence[Mapping]) -> EvalIndex:
    ev = EvalIndex(task=task, rows=len(rows))
    for r in rows:
        q = norm(r.get("qry_text"))
        if q:
            ev.query_texts.add(q)
        if r.get("qry_img_path"):
            ev.query_ids.add(eval_id(r["qry_img_path"], task))
        texts = list(r.get("tgt_text") or [])
        imgs = list(r.get("tgt_img_path") or [])
        for i in range(max(len(texts), len(imgs))):
            t = norm(texts[i]) if i < len(texts) else ""
            p = imgs[i] if i < len(imgs) else ""
            if p:
                ev.cand_ids.add(eval_id(p, task))
                if i == 0:
                    ev.pos_ids.add(eval_id(p, task))
            if t:
                ev.cand_texts.add(t)
                if i == 0:
                    ev.pos_texts.add(t)
    return ev


def load_eval_index(task: str, *, rows_root: str = EVAL_ROWS, images_root: str = EVAL_IMAGES, procs: int = 16,
                    hash_images: bool = True) -> EvalIndex:
    import pyarrow.parquet as pq
    files = sorted(glob.glob(f"{rows_root}/{task}/test-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no eval parquet under {rows_root}/{task}")
    rows = []
    for f in files:
        rows += pq.read_table(f).to_pylist()
    ev = eval_index_from_rows(task, rows)
    if hash_images:
        roles: dict[str, set] = collections.defaultdict(set)
        for r in rows:
            if r.get("qry_img_path"):
                roles[r["qry_img_path"]].add("q")
            for i, p in enumerate(r.get("tgt_img_path") or []):
                if p:
                    roles[p].add("p" if i == 0 else "c")
        hashed = hash_files((os.path.join(images_root, p) for p in roles), procs)
        for p, rs in roles.items():
            sha, size = hashed.get(os.path.join(images_root, p), ("", -1))
            if size < 0:
                ev.images_missing += 1
                continue
            ev.images_hashed += 1
            if "q" in rs:
                ev.query_sha.add(sha)
            if "p" in rs:
                ev.pos_sha.add(sha)
            if rs & {"p", "c"}:
                ev.cand_sha.add(sha)
    return ev


# ============================================================================ plan rows
@dataclass
class Row:
    """One planned record: references only, no image bytes."""

    rid: str                                  # stable id inside the dataset
    group: str = "g0"
    query_text: str = ""
    query_image: str = ""                     # local path, or "arrow:<file>#<row>"
    target_text: str = ""
    target_image: str = ""
    neg_images: list = field(default_factory=list)
    source: str = "query"                     # which image is the row's source image (group_key): query | target
    provenance: str = ""
    est_bytes: int = 0
    shard: int = 0
    order: int = 0


def overlap_group(*, pos_ids: Iterable[str] = (), pos_sha: Iterable[str] = (), pos_texts: Iterable[str] = (),
                  side_ids: Iterable[str] = (), side_sha: Iterable[str] = (), ev: EvalIndex) -> str:
    """g2 / g1 / g0 for a row whose positive has the given identities; ``side_*`` are images of the row that are not
    its positive (a composed-retrieval reference image): they can only raise the group to g1."""
    pos_ids, pos_sha, pos_texts = set(pos_ids) - {""}, set(pos_sha) - {""}, set(pos_texts) - {""}
    if pos_ids & ev.pos_ids or pos_sha & ev.pos_sha or pos_texts & ev.pos_texts:
        return "g2"
    if pos_ids & ev.cand_ids or pos_sha & ev.cand_sha or pos_texts & ev.cand_texts:
        return "g1"
    if (set(side_ids) - {""}) & ev.cand_ids or (set(side_sha) - {""}) & ev.cand_sha:
        return "g1"
    return "g0"


def query_is_eval(*, text: str = "", image_id: str = "", image_sha: str = "", sig: str, ev: EvalIndex) -> str:
    """'' when the row's query is not an eval query, else the reason. ``t>*`` rows are identified by their text,
    ``i*>*`` rows by their image (question templates and style notes repeat across unrelated images)."""
    q = sig.split(">")[0]
    if "i" in q:
        if image_id and image_id in ev.query_ids:
            return "query_image_id"
        if image_sha and image_sha in ev.query_sha:
            return "query_image_sha256"
        return ""
    return "query_text" if text and norm(text) in ev.query_texts else ""


def assign_shards(rows: list[Row], *, target_bytes: int = TARGET_SHARD_BYTES, min_shards: int = MIN_SHARDS,
                  seed: int = SEED) -> dict[str, int]:
    """Set ``shard`` and ``order`` of every row; returns {group: shard count}."""
    by_group: dict[str, list[Row]] = collections.defaultdict(list)
    for r in rows:
        by_group[r.group].append(r)
    counts = {}
    for g, rs in by_group.items():
        total = sum(max(r.est_bytes, 1) for r in rs)
        n = max(min_shards, math.ceil(total / target_bytes))
        n = max(1, min(n, len(rs)))
        counts[g] = n
        for r in rs:
            r.shard = _u64(f"{seed}|shard|{r.rid}") % n
            r.order = _u64(f"{seed}|pos|{r.rid}")
    return counts


# ---------------------------------------------------------------------------- M-BEIR
def load_mbeir_pool(raw: str, names: Sequence[str]) -> dict[str, dict]:
    pool = {}
    for n in names:
        with open(f"{raw}/mbeir/cand_pool/local/{n}", encoding="utf-8") as fh:
            for line in fh:
                c = json.loads(line)
                pool[c["did"]] = c
    return pool


def pick(seq: Sequence, key: str, seed: int = SEED):
    """Deterministic choice that does not depend on the order of ``seq``'s siblings elsewhere."""
    return seq[_u64(f"{seed}|pick|{key}") % len(seq)]


def plan_mbeir(tw: Twin, queries: Iterable[Mapping], pool: Mapping[str, Mapping], ev: EvalIndex, *,
               image_root: str, sha: Mapping[str, tuple[str, int]] | None = None
               ) -> tuple[list[Row], collections.Counter]:
    """M-BEIR train queries -> rows. ``sha`` maps an image path (under ``image_root``) to (sha256, size); without it
    only ids and texts are compared and sizes are unknown."""
    sha = sha or {}
    counts: collections.Counter = collections.Counter()
    rows: list[Row] = []
    seen: set[str] = set()
    q_side, t_side = tw.sig.split(">")

    def img(rel: str | None) -> tuple[str, str, int]:
        if not rel:
            return "", "", 0
        path = os.path.join(image_root, rel)
        s, n = sha.get(path, ("", 0))
        return path, s, max(n, 0)

    for q in queries:
        if q.get("task_id") != tw.mbeir_task:
            continue
        counts["queries"] += 1
        qtext = (q.get("query_txt") or "").strip()
        qpath, qsha, qsize = img(q.get("query_img_path"))
        if ("i" in q_side) != bool(qpath) or ("t" in q_side) != bool(qtext):
            counts["drop:query_modality"] += 1
            continue
        if qpath and sha and sha.get(qpath, ("", -1))[1] < 0:
            counts["drop:query_image_missing"] += 1
            continue
        why = query_is_eval(text=qtext, image_id=stem(qpath), image_sha=qsha, sig=tw.sig, ev=ev)
        if why:
            counts[f"drop:eval_{why}"] += 1
            continue
        src = json.loads(q.get("query_src_content") or "{}")
        entity = str(src.get("entity_id") or "")
        want_mod = {"t": "text", "i": "image", "it": "image,text"}[t_side]
        cands = [d for d in q.get("pos_cand_list") or []
                 if d in pool and pool[d]["modality"] == want_mod and d.startswith(tw.pos_prefix)]
        if not cands:
            counts["drop:no_positive"] += 1
            continue
        if tw.mbeir_name == "edis":
            chosen = cands[:MAX_POS_EDIS]
        elif tw.pos_prefix or tw.mbeir_name == "fashioniq":
            chosen = cands[:1]
        else:
            chosen = [pick(cands, q["qid"])]
        for did in chosen:
            c = pool[did]
            ttext = (c.get("txt") or "").strip() if "t" in t_side else ""
            tpath, tsha, tsize = img(c.get("img_path")) if "i" in t_side else ("", "", 0)
            if "t" in t_side and not ttext:
                counts["drop:target_text_empty"] += 1
                continue
            if tpath and sha and sha.get(tpath, ("", -1))[1] < 0:
                counts["drop:target_image_missing"] += 1
                continue
            rid = f"{q['qid']}|{did}"
            if rid in seen:
                counts["drop:duplicate_pair"] += 1
                continue
            seen.add(rid)
            # OVEN / InfoSeek positives are identified by their entity (the eval candidate images are named by it)
            pos_ids = [entity] if entity else [stem(tpath)]
            group = overlap_group(pos_ids=pos_ids, pos_sha=[tsha], pos_texts=[norm(ttext)] if t_side == "t" else [],
                                  side_ids=[stem(qpath)] if t_side == "i" else [],
                                  side_sha=[qsha] if t_side == "i" else [], ev=ev)
            row = Row(rid=rid, group=group, query_text=qtext, query_image=qpath, target_text=ttext,
                      target_image=tpath, source="query" if qpath else "target",
                      provenance=f"mbeir:{tw.mbeir_name}_train|qid={q['qid']}|pos={did}"
                                 + (f"|entity={entity}" if entity else "") + f"|group={group}",
                      est_bytes=qsize + tsize + len(qtext) + len(ttext) + 512)
            if tw.mbeir_name == "fashioniq":          # the reference image is the explicit negative (CIRR recipe)
                row.neg_images = [qpath]
                row.est_bytes += qsize
            rows.append(row)
            counts[f"rows:{group}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


def mbeir_image_paths(tw: Twin, queries: Iterable[Mapping], pool: Mapping[str, Mapping], image_root: str) -> set[str]:
    """Every image a plan of ``tw`` can reference (hashed before planning)."""
    out = set()
    t_side = tw.sig.split(">")[1]
    for q in queries:
        if q.get("task_id") != tw.mbeir_task:
            continue
        if q.get("query_img_path"):
            out.add(os.path.join(image_root, q["query_img_path"]))
        if "i" in t_side:
            for d in q.get("pos_cand_list") or []:
                c = pool.get(d)
                if c and c.get("img_path") and d.startswith(tw.pos_prefix):
                    out.add(os.path.join(image_root, c["img_path"]))
    return out


# ---------------------------------------------------------------------------- Country211
def validate_countries(codes: Iterable[str], eval_labels: Iterable[str]) -> list[str]:
    """Problems of COUNTRY_NAMES against the folder codes and the eval labels (empty = a bijection)."""
    codes, labels = set(codes), set(eval_labels)
    problems = []
    missing = sorted(codes - set(COUNTRY_NAMES))
    if missing:
        problems.append(f"folder codes without a name: {missing}")
    names = [COUNTRY_NAMES[c] for c in codes if c in COUNTRY_NAMES]
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        problems.append(f"names used by several codes: {dup}")
    unknown = sorted(set(names) - labels)
    if unknown:
        problems.append(f"names that are not eval labels: {unknown}")
    unused = sorted(labels - set(names))
    if unused:
        problems.append(f"eval labels without a folder: {unused}")
    return problems


COUNTRY211_SPLITS = {"mmeb/Country211": (("train", "g0"), ("valid", "gv")), "ext/country211_valid": (("valid", "g0"),)}


def plan_country211(root: str, ev: EvalIndex, *, splits: Mapping[str, str] = (("train", "g0"), ("valid", "gv")),
                    sha: Mapping[str, tuple[str, int]] | None = None) -> tuple[list[Row], collections.Counter]:
    sha = sha or {}
    counts: collections.Counter = collections.Counter()
    rows = []
    for split, group in dict(splits).items():
        for path in sorted(glob.glob(f"{root}/{split}/*/*")):
            code = os.path.basename(os.path.dirname(path))
            counts["images"] += 1
            if code not in COUNTRY_NAMES:
                counts["drop:unknown_code"] += 1
                continue
            s, n = sha.get(path, ("", 0))
            if query_is_eval(image_id="", image_sha=s, sig="i>t", ev=ev):
                counts["drop:eval_query_image_sha256"] += 1
                continue
            rows.append(Row(rid=f"{split}/{code}/{os.path.basename(path)}", group=group, query_image=path,
                            target_text=COUNTRY_NAMES[code], source="query",
                            provenance=f"country211:{split}/{code}/{os.path.basename(path)}|group={group}",
                            est_bytes=max(n, 0) + 512))
            counts[f"rows:{group}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------------------- VizWiz
def vizwiz_answer(answers: Sequence[Mapping]) -> str:
    """The most frequent of the crowd answers; ties go to the one given first (the order of the annotation file)."""
    texts = [str(a.get("answer", "")) for a in answers]
    texts = [t for t in texts if t.strip()]
    if not texts:
        return ""
    count = collections.Counter(texts)
    best = max(count.values())
    return next(t for t in texts if count[t] == best)


def plan_vizwiz(entries: Iterable[Mapping], image_dir: str, ev: EvalIndex, *, split: str = "train", group: str = "g0",
                sha: Mapping[str, tuple[str, int]] | None = None) -> tuple[list[Row], collections.Counter]:
    """One row per question. The answer TEXT is not compared with the eval answers: short answers ('white', 'yes',
    'unanswerable') are the label space of the task, not a leak; the image is what identifies an eval query."""
    sha = sha or {}
    counts: collections.Counter = collections.Counter()
    rows = []
    for e in entries:
        counts["questions"] += 1
        path = os.path.join(image_dir, e["image"])
        s, n = sha.get(path, ("", 0))
        if n < 0:
            counts["drop:image_missing"] += 1
            continue
        if not str(e.get("question", "")).strip():
            counts["drop:empty_question"] += 1
            continue
        answer = vizwiz_answer(e.get("answers") or ())
        if not answer:
            counts["drop:no_answer"] += 1
            continue
        why = query_is_eval(image_id="", image_sha=s, sig="it>t", ev=ev)
        if why:
            counts[f"drop:eval_{why}"] += 1
            continue
        rows.append(Row(rid=f"{split}/{e['image']}", group=group, query_image=path, query_text=e["question"],
                        target_text=answer, source="query",
                        provenance=f"vizwiz:{split}/{e['image']}|answer_type={e.get('answer_type')}|group={group}",
                        est_bytes=max(n, 0) + 512))
        counts[f"rows:{group}"] += 1
        counts[f"answer_type:{e.get('answer_type')}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------------------- VisualNews (full release)
VN_EVAL_TASKS = ("VisualNews_t2i", "VisualNews_i2t")
_VN_EVAL_FILE = re.compile(r"^(.+)_images_([^_]+)_(.+)$")
_VN_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def vn_text_key(s: str | None) -> str:
    """Caption identity for VisualNews: lowercase ASCII letters and digits only. The MMEB eval copies of the
    captions have their punctuation removed ('08/10/2015' -> '08102015', "Brady's" -> 'Brady s'): 0 of the 19,995 eval
    candidate captions equal a release caption after ``normalize_text``, 19,995 of 19,995 do under this key
    (checked 2026-10-01). Empty for a caption without ASCII letters or digits (never matched)."""
    return _VN_NON_ALNUM.sub("", (s or "").lower())


def visualnews_raw_id(image_path: str) -> str:
    """data.json ``./washington_post/images/0374/729.jpg`` -> ``washington_post/images/0374/729``."""
    p = image_path[2:] if image_path.startswith("./") else image_path.lstrip("/")
    return os.path.splitext(p)[0]


def visualnews_eval_id(path: str) -> str:
    """MMEB eval file ``VisualNews_t2i/washington_post_images_0374_729.jpg`` -> ``washington_post/images/0374/729``
    (the eval copies are named by the release path with "/" replaced by "_")."""
    s = stem(path)
    m = _VN_EVAL_FILE.match(s)
    return f"{m.group(1)}/images/{m.group(2)}/{m.group(3)}" if m else s


def visualnews_eval_index(t2i_rows: Sequence[Mapping], i2t_rows: Sequence[Mapping],
                          sha: Mapping[str, tuple[str, int]] | None = None, images_root: str = "") -> EvalIndex:
    """ONE index over both VisualNews eval tasks, which share photos and captions: a training pair (caption, photo)
    serves both directions, so it is compared with everything either task shows.
      eval queries   : t2i query captions (``query_texts``), i2t query photos (``query_ids`` / ``query_sha``)
      eval positives : t2i positive photos (``pos_ids``), i2t positive captions (``pos_texts``)
      eval candidates: t2i candidate photos (``cand_ids``), i2t candidate captions (``cand_texts``)"""
    sha = sha or {}
    ev = EvalIndex(task="+".join(VN_EVAL_TASKS), rows=len(t2i_rows) + len(i2t_rows))

    def sha_of(p):
        s, n = sha.get(os.path.join(images_root, p), ("", -1)) if p else ("", -1)
        if p and n >= 0:
            ev.images_hashed += 1
        elif p:
            ev.images_missing += 1
        return s
    for r in t2i_rows:
        ev.query_texts.add(vn_text_key(r.get("qry_text")))
        for i, p in enumerate(r.get("tgt_img_path") or []):
            if not p:
                continue
            pid, s = visualnews_eval_id(p), sha_of(p)
            if i == 0:
                ev.pos_ids.add(pid)
                ev.pos_sha.add(s)
            ev.cand_ids.add(pid)
            ev.cand_sha.add(s)
    for r in i2t_rows:
        if r.get("qry_img_path"):
            ev.query_ids.add(visualnews_eval_id(r["qry_img_path"]))
            ev.query_sha.add(sha_of(r["qry_img_path"]))
        for i, t in enumerate(r.get("tgt_text") or []):
            n = vn_text_key(t)
            if n:
                if i == 0:
                    ev.pos_texts.add(n)
                ev.cand_texts.add(n)
    for st in (ev.query_texts, ev.query_sha, ev.pos_sha, ev.cand_sha):
        st.discard("")
    return ev


def plan_visualnews(entries: Iterable[Mapping], image_root: str, ev: EvalIndex, *, direction: str,
                    sizes: Mapping[str, int] | None = None) -> tuple[list[Row], collections.Counter]:
    """One row per captioned photo of the release (``data.json``): t2i = caption -> photo, i2t = photo -> caption.
    A row that shows an eval QUERY of either task (the caption of a t2i eval query, the photo of an i2t eval query)
    is dropped; otherwise g2 if the caption or photo is an eval positive, g1 if it is an eval candidate, else g0.
    Captions compare by ``vn_text_key`` (the eval copies have no punctuation), photos by release path id (byte or
    near duplicates under other paths are the contamination scan's job). ``sizes``: path -> bytes (-1 = missing);
    unknown paths are stat'ed."""
    if direction not in ("t2i", "i2t"):
        raise ValueError(direction)
    sizes = sizes or {}
    counts: collections.Counter = collections.Counter()
    rows = []
    seen: set = set()
    for e in entries:
        counts["entries"] += 1
        cap = str(e.get("caption") or "").strip()
        if not cap:
            counts["drop:empty_caption"] += 1
            continue
        rid_path = visualnews_raw_id(str(e.get("image_path") or ""))
        path = os.path.join(image_root, rid_path + os.path.splitext(str(e["image_path"]))[1])
        n = sizes.get(path)
        if n is None:
            n = os.path.getsize(path) if os.path.exists(path) else -1
        if n < 0:
            counts["drop:image_missing"] += 1
            continue
        if path in seen:
            counts["drop:duplicate_photo"] += 1
            continue
        seen.add(path)
        c = vn_text_key(cap) or "\x00"           # a caption without ASCII alphanumerics never matches
        if c in ev.query_texts or rid_path in ev.query_ids:
            counts["drop:eval_query"] += 1
            continue
        if c in ev.pos_texts or rid_path in ev.pos_ids:
            g = "g2"
        elif c in ev.cand_texts or rid_path in ev.cand_ids:
            g = "g1"
        else:
            g = "g0"
        prov = f"visualnews:{rid_path}|id={e.get('id')}|source={e.get('source')}|topic={e.get('topic')}|group={g}"
        if direction == "t2i":
            rows.append(Row(rid=f"{e.get('id')}", group=g, query_text=cap, target_image=path, source="target",
                            provenance=prov, est_bytes=n + len(cap) + 256))
        else:
            rows.append(Row(rid=f"{e.get('id')}", group=g, query_image=path, target_text=cap, source="query",
                            provenance=prov, est_bytes=n + len(cap) + 256))
        counts[f"rows:{g}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------------------- Visual7W pointing
# ---------------------------------------------------------------------------- GeoDE / OpenStreetView-5M (2026-10-02)
def _image_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return "jpg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp"
    return "bin"


def _extract_geode_file(task: tuple) -> str:
    """Write the images of one GeoDE parquet file verbatim to ``out_dir`` and their labels to ``<stem>.jsonl``
    (idempotent: a finished file is skipped)."""
    path, out_dir = task
    import pyarrow.parquet as pq
    stem = os.path.basename(path).rsplit(".", 1)[0]
    meta = os.path.join(out_dir, f"{stem}.jsonl")
    if os.path.exists(meta):
        return meta
    out, i = [], 0
    pf = pq.ParquetFile(path)
    for rg in range(pf.num_row_groups):
        for r in pf.read_row_group(rg, columns=["image", "object", "region", "ip_country"]).to_pylist():
            data = (r.get("image") or {}).get("bytes") or b""
            if data:
                f = os.path.join(out_dir, f"{stem}_{i:05d}.{_image_ext(data)}")
                if not os.path.exists(f):
                    with open(f + ".tmp", "wb") as fh:
                        fh.write(data)
                    os.replace(f + ".tmp", f)
                out.append({"path": f, "bytes": len(data), "object": r.get("object") or "",
                            "region": r.get("region") or "", "country": r.get("ip_country") or ""})
            i += 1
    with open(meta + ".tmp", "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(meta + ".tmp", meta)
    return meta


def extract_geode(raw_dir: str, out_dir: str, procs: int) -> list[dict]:
    files = sorted(glob.glob(f"{raw_dir}/data/*.parquet"))
    if not files:
        raise FileNotFoundError(f"no GeoDE parquet files under {raw_dir}/data")
    os.makedirs(out_dir, exist_ok=True)
    with mp.Pool(max(1, min(procs, len(files)))) as pool:
        metas = pool.map(_extract_geode_file, [(f, out_dir) for f in files])
    return [r for m in metas for r in _read_jsonl(m)]


def plan_geode(entries: Iterable[Mapping], *, target: str, country_labels: set) -> tuple[list[Row], collections.Counter]:
    """GeoDE photo -> its object name (``target="object"``) or the country it was taken in (``"country"``, kept only
    where that is a Country211 label). No eval twin: everything is g0."""
    counts: collections.Counter = collections.Counter()
    rows = []
    for e in entries:
        counts["images"] += 1
        if target == "object":
            text = GEODE_OBJECT_NAMES.get(e["object"], "")
            if not text:
                counts["drop:unknown_object"] += 1
                continue
        else:
            text = GEODE_COUNTRY_FIX.get(e["country"], e["country"])
            if text not in country_labels:
                counts["drop:country_not_a_country211_label"] += 1
                continue
        rid = os.path.basename(e["path"]).rsplit(".", 1)[0]
        rows.append(Row(rid=rid, group="g0", query_image=e["path"], target_text=text, source="query",
                        provenance=f"geode:{rid}|object={e['object']}|region={e['region']}|country={e['country']}",
                        est_bytes=int(e["bytes"]) + 512))
        counts["rows:g0"] += 1
    counts["rows"] = len(rows)
    return rows, counts


def osv_country_code(value: str) -> str:
    """OSV-5M's country field -> ISO 3166-1 alpha-2 of ``COUNTRY_NAMES`` ('' when it is not a Country211 country)."""
    v = (value or "").strip()
    if v.upper() in COUNTRY_NAMES:
        return v.upper()
    by_name = {n.lower(): c for c, n in COUNTRY_NAMES.items()}
    return by_name.get(v.lower(), "")


def select_osv5m(meta_rows: Iterable[Mapping], *, per_country: int = OSV_PER_COUNTRY, per_sequence: int = 2,
                 seed: int = SEED) -> tuple[dict[str, str], collections.Counter]:
    """{image id: country code}: at most ``per_country`` images per Country211 country, chosen by a seeded hash, and
    at most ``per_sequence`` from one Mapillary capture sequence (consecutive frames of one drive look alike)."""
    counts: collections.Counter = collections.Counter()
    by_cc: dict[str, dict[str, str]] = collections.defaultdict(dict)
    for r in meta_rows:
        counts["images"] += 1
        cc = osv_country_code(r.get("country", ""))
        if not cc:
            counts["drop:country_not_a_country211_label"] += 1
            continue
        by_cc[cc][str(r["id"])] = str(r.get("sequence") or r["id"])
    keep: dict[str, str] = {}
    for cc, seq_of in by_cc.items():
        per_seq: collections.Counter = collections.Counter()
        n = 0
        for i in sorted(seq_of, key=lambda x: _u64(f"{seed}|osv|{x}")):
            if n >= per_country:
                break
            if per_seq[seq_of[i]] >= per_sequence:
                continue
            per_seq[seq_of[i]] += 1
            keep[i] = cc
            n += 1
        counts["drop:over_country_cap"] += len(seq_of) - n
    counts["countries"] = len(by_cc)
    return keep, counts


def _extract_osv_zip(task: tuple) -> list[tuple[str, str, int]]:
    zpath, wanted, out_dir = task
    import zipfile
    got = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            stem = os.path.basename(name).rsplit(".", 1)[0]
            if not stem or stem not in wanted:
                continue
            f = os.path.join(out_dir, os.path.basename(name))
            if not os.path.exists(f):
                data = z.read(name)
                with open(f + ".tmp", "wb") as fh:
                    fh.write(data)
                os.replace(f + ".tmp", f)
            got.append((stem, f, os.path.getsize(f)))
    return got


def plan_osv5m(raw_dir: str, out_dir: str, *, procs: int, per_country: int = OSV_PER_COUNTRY
               ) -> tuple[list[Row], collections.Counter]:
    """OSV-5M street-level photo -> its country in the Country211 spelling, capped per country; the chosen images
    are copied verbatim out of the zip archives."""
    import csv
    with open(f"{raw_dir}/train.csv", newline="", encoding="utf-8") as fh:
        keep, counts = select_osv5m(csv.DictReader(fh), per_country=per_country)
    os.makedirs(out_dir, exist_ok=True)
    zips = sorted(glob.glob(f"{raw_dir}/images/train/*.zip"))
    wanted = frozenset(keep)
    with mp.Pool(max(1, min(procs, len(zips)))) as pool:
        found = [x for part in pool.imap_unordered(_extract_osv_zip, [(z, wanted, out_dir) for z in zips]) for x in part]
    counts["missing_in_archives"] = len(keep) - len(found)
    rows = []
    for stem, path, size in sorted(found):
        cc = keep[stem]
        rows.append(Row(rid=stem, group="g0", query_image=path, target_text=COUNTRY_NAMES[cc], source="query",
                        provenance=f"osv5m:{stem}|country={cc}", est_bytes=size + 512))
    counts["rows:g0"] = counts["rows"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------------------- uCO3D frames (2026-10-02)
UCO3D_FRAMES = 4                 # frames per turn-table video, evenly spaced: different sides and camera heights
UCO3D_MAX_PIXELS = 1_572_864     # frames are stored downscaled to 1.5x the largest image budget (1024 tokens)
JPEG_FRAME = {"format": "JPEG", "quality": 90}


def uco3d_label(category: str) -> str:
    """LVIS category folder name -> label text ('frying_pan' -> 'frying pan')."""
    return re.sub(r"\s+", " ", category.replace("_", " ")).strip()


def _video_frames(data: bytes, k: int) -> list[bytes]:
    """``k`` frames of an mp4 at evenly spaced positions (centres of k equal segments), each downscaled to at most
    ``UCO3D_MAX_PIXELS`` and encoded with ``JPEG_FRAME``."""
    import av
    from PIL import Image
    images = []
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        tb = float(stream.time_base) if stream.time_base else 0.0
        duration = float(stream.duration * stream.time_base) if stream.duration and tb else \
            (container.duration / 1e6 if container.duration else 0.0)
        if duration > 0 and tb > 0:
            # seek to the keyframe before each target time and decode forward to it: a few dozen frames per pick
            # instead of the whole video (2026-10-03: 9.4 s -> about 1 s for a 38 s 1080p clip)
            for j in range(k):
                t = (j + 0.5) * duration / k
                container.seek(int(t / tb), stream=stream, backward=True, any_frame=False)
                for f in container.decode(stream):
                    if f.pts is None or f.pts * tb >= t - 1e-3:
                        images.append(f.to_image())
                        break
    if not images:                                               # no usable timing: decode in order
        with av.open(io.BytesIO(data)) as container:
            frames = list(container.decode(container.streams.video[0]))
        picks = sorted({min(len(frames) - 1, int((j + 0.5) * len(frames) / k)) for j in range(k)}) if frames else []
        images = [frames[p].to_image() for p in picks]
    out = []
    for im in images:
        im = im.convert("RGB")
        w, h = im.size
        if w * h > UCO3D_MAX_PIXELS:
            s = (UCO3D_MAX_PIXELS / (w * h)) ** 0.5
            im = im.resize((max(2, int(w * s)), max(2, int(h * s))), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, **JPEG_FRAME)
        out.append(buf.getvalue())
    return out


def _extract_uco3d_zip(task: tuple) -> list[dict]:
    """Frames of every video of one part archive -> ``out_dir/<super>/<category>/<sequence>_<j>.jpg`` plus a
    ``<archive>.frames.jsonl`` (idempotent per archive)."""
    zpath, out_dir, k = task
    import zipfile
    meta = os.path.join(out_dir, os.path.basename(zpath) + ".frames.jsonl")
    if os.path.exists(meta):
        return _read_jsonl(meta)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            parts = name.split("/")
            if len(parts) != 4 or parts[-1] != "rgb_video.mp4":
                continue
            sup, cat, seq = parts[:3]
            try:
                frames = _video_frames(z.read(name), k)
            except Exception as e:  # noqa: BLE001 - a broken video is skipped and counted
                rows.append({"video": name, "error": f"{type(e).__name__}"})
                continue
            d = os.path.join(out_dir, sup, cat)
            os.makedirs(d, exist_ok=True)
            for j, data in enumerate(frames):
                f = os.path.join(d, f"{seq}_{j}.jpg")
                with open(f + ".tmp", "wb") as fh:
                    fh.write(data)
                os.replace(f + ".tmp", f)
                rows.append({"path": f, "bytes": len(data), "super": sup, "category": cat, "sequence": seq, "frame": j})
    with open(meta + ".tmp", "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    os.replace(meta + ".tmp", meta)
    return rows


def plan_uco3d(raw_dir: str, out_dir: str, *, procs: int, k: int = UCO3D_FRAMES,
               archives: Sequence[str] | None = None) -> tuple[list[Row], collections.Counter]:
    """uCO3D frame -> its LVIS category name. Only complete archives are read (a zip whose central directory does
    not open is skipped and counted), so the plan can run while the download is still going."""
    import zipfile
    zips = list(archives) if archives else sorted(glob.glob(f"{raw_dir}/part_rgb_videos_*.zip"))
    ok = []
    counts: collections.Counter = collections.Counter()
    for z in zips:
        try:
            with zipfile.ZipFile(z):
                ok.append(z)
        except (zipfile.BadZipFile, OSError):
            counts["archives_incomplete"] += 1
    counts["archives"] = len(ok)
    os.makedirs(out_dir, exist_ok=True)
    with mp.Pool(max(1, min(procs, len(ok)))) as pool:
        entries = [r for part in pool.imap_unordered(_extract_uco3d_zip, [(z, out_dir, k) for z in ok]) for r in part]
    rows = []
    for e in entries:
        if "error" in e:
            counts["videos_undecodable"] += 1
            continue
        rid = f"{e['category']}/{e['sequence']}/{e['frame']}"
        rows.append(Row(rid=rid, group="g0", query_image=e["path"], target_text=uco3d_label(e["category"]),
                        source="query", provenance=f"uco3d:{e['super']}/{rid}", est_bytes=int(e["bytes"]) + 512))
    counts["videos"] = len({(r.rid.rsplit("/", 1)[0]) for r in rows})
    counts["rows:g0"] = counts["rows"] = len(rows)
    return rows, counts


# ---------------------------------------------------------------------------- MapQA (2026-10-03, ScienceQA's maps)
# US state choropleth maps with templated questions (Chang et al. 2022, github.com/OSU-slatelab/MapQA, CC BY-SA 4.0).
# MapQA_S = synthetic data, MapQA_V = maps regenerated from the KFF data (the README's MapQA-R); MapQA_U, the map images
# scraped from KFF itself, is not used. Only questions answered by states or by a legend range are kept: yes / no and
# legend-style questions leave a contrastive target nothing to tell apart.
MAPQA_VARIANTS = ("MapQA_S", "MapQA_V")
MAPQA_SPLITS = ("train", "dev")              # the MapQA test split stays out
MAPQA_STATE_TEMPLATES = frozenset({"relational_0", "relational_1", "relational_2", "relational_3", "relational_4",
                                   "relational_5", "retrieval_1"})
MAPQA_VALUE_TEMPLATES = frozenset({"retrieval_0", "relational_6", "relational_7", "relational_8", "relational_9",
                                   "relational_10", "relational_11"})
MAPQA_MAX_STATES = 8                         # longer state lists are dropped (12 or more states: ~1/5 of list answers)
MAPQA_PER_MAP = {"state": 2, "value": 1}     # questions kept per map and answer kind, chosen by a seeded hash


def mapqa_question(q: str) -> str:
    """'Which states hav the highest value in the South ?' -> 'Which states have the highest value in the South?'"""
    q = re.sub(r"\s+", " ", f" {q} ".replace(" hav ", " have ")).strip()
    return re.sub(r"\s+([?,.])", r"\1", q)


def mapqa_answer(answer) -> str:
    """A state list -> the names sorted and comma-joined ('' when empty or longer than ``MAPQA_MAX_STATES``); a legend
    range ('15-17', '27.3%-28.0%') is kept as written."""
    if isinstance(answer, (list, tuple)):
        names = sorted({str(a).strip() for a in answer if str(a).strip()})
        return ", ".join(names) if 0 < len(names) <= MAPQA_MAX_STATES else ""
    return str(answer or "").strip()


def _extract_mapqa_images(task: tuple) -> list[dict]:
    """PNG maps of one archive chunk -> ``out_dir/<variant>/<file>.png``, RGB composited on white (idempotent)."""
    zpath, names, out_dir = task
    import zipfile
    from PIL import Image
    rows = []
    with zipfile.ZipFile(zpath) as z:
        for name in names:
            variant, base = name.split("/")[0], os.path.basename(name)
            d = os.path.join(out_dir, variant)
            os.makedirs(d, exist_ok=True)
            f = os.path.join(d, base)
            if not os.path.exists(f):
                with Image.open(io.BytesIO(z.read(name))) as im:
                    im = im.convert("RGBA")
                    rgb = Image.new("RGB", im.size, (255, 255, 255))
                    rgb.paste(im, mask=im.split()[3])
                buf = io.BytesIO()
                rgb.save(buf, format="PNG")
                with open(f + ".tmp", "wb") as fh:
                    fh.write(buf.getvalue())
                os.replace(f + ".tmp", f)
            rows.append({"variant": variant, "map": base, "path": f, "bytes": os.path.getsize(f)})
    return rows


def plan_mapqa(raw_dir: str, out_dir: str, *, procs: int, variants: Sequence[str] = MAPQA_VARIANTS,
               splits: Sequence[str] = MAPQA_SPLITS) -> tuple[list[Row], collections.Counter]:
    """MapQA map + question -> answer text (states or a legend range), at most ``MAPQA_PER_MAP`` questions per map.
    No eval twin: everything is g0 (the contamination scan compares the maps with every eval image)."""
    import zipfile
    counts: collections.Counter = collections.Counter()
    rows = []
    for variant in variants:
        zpath = os.path.join(raw_dir, f"{variant}.zip")
        with zipfile.ZipFile(zpath) as z:
            names = sorted(n for n in z.namelist() if n.startswith(f"{variant}/images/") and n.endswith(".png"))
            questions = {sp: json.loads(z.read(f"{variant}/questions/{sp}-QA.json")) for sp in splits}
        chunks = [names[i:i + 500] for i in range(0, len(names), 500)]
        with mp.Pool(max(1, min(procs, len(chunks)))) as pool:
            images = {e["map"]: e for part in pool.imap_unordered(
                _extract_mapqa_images, [(zpath, c, out_dir) for c in chunks]) for e in part}
        counts[f"images:{variant}"] = len(images)
        for sp, qa in questions.items():
            by_map: dict = collections.defaultdict(list)
            for q in qa:
                counts["questions"] += 1
                tid = q.get("question_template_id", "")
                kind = "state" if tid in MAPQA_STATE_TEMPLATES else "value" if tid in MAPQA_VALUE_TEMPLATES else ""
                if not kind:
                    counts["drop:template"] += 1
                    continue
                answer = mapqa_answer(q.get("answer"))
                if not answer:
                    counts["drop:answer_empty_or_too_many_states"] += 1
                    continue
                if q.get("map_id") not in images:
                    counts["drop:image_missing"] += 1
                    continue
                by_map[(q["map_id"], kind)].append((q, answer))
            for (map_id, kind), cands in sorted(by_map.items()):
                cands.sort(key=lambda c: hashlib.sha256(f"{variant}/{sp}/{c[0]['question_id']}".encode()).hexdigest())
                keep = cands[:MAPQA_PER_MAP[kind]]
                counts[f"drop:over_per_map_cap:{kind}"] += len(cands) - len(keep)
                img = images[map_id]
                for q, answer in keep:
                    rid = f"{variant}/{sp}/{map_id.rsplit('.', 1)[0]}/{q['question_id']}"
                    rows.append(Row(rid=rid, group="g0", query_image=img["path"], query_text=mapqa_question(q["question"]),
                                    target_text=answer, source="query",
                                    provenance=f"mapqa:{rid}|template={q['question_template_id']}",
                                    est_bytes=int(img["bytes"]) + 512))
                    counts[f"rows:{kind}"] += 1
    counts["rows:g0"] = counts["rows"] = len(rows)
    return rows, counts


def plan_sqa_synth(render_dir: str, template: str) -> tuple[list[Row], collections.Counter]:
    """render_sqa_maps.py rows of one template -> map + question -> answer. No eval twin: everything is g0."""
    counts: collections.Counter = collections.Counter()
    rows = []
    for e in _read_jsonl(os.path.join(render_dir, "rows.jsonl")):
        if e["template"] != template:
            continue
        path = os.path.join(render_dir, e["image"])
        if not os.path.isfile(path):
            counts["drop:image_missing"] += 1
            continue
        st = e.get("style") or {}
        rows.append(Row(rid=e["rid"], group="g0", query_image=path, query_text=e["question"], target_text=e["answer"],
                        source="query",
                        provenance=(f"sqa_synth:{e['rid']}|original_sentence={int(bool(e.get('original_sentence')))}"
                                    f"|palette={st.get('palette')}|method={st.get('method')}|proj={st.get('proj')}"),
                        est_bytes=os.path.getsize(path) + 256))
        counts["rows:original_sentence" if e.get("original_sentence") else "rows:paraphrase"] += 1
    counts["rows:g0"] = counts["rows"] = len(rows)
    return rows, counts


def clamp_box(box: Mapping, width: int, height: int) -> tuple[int, int, int, int] | None:
    """(x0, y0, x1, y1) of a Visual7W box inside the image, None when nothing of it is inside."""
    x0, y0 = max(0, int(box["x"])), max(0, int(box["y"]))
    x1 = min(int(width), int(box["x"]) + int(box["width"]))
    y1 = min(int(height), int(box["y"]) + int(box["height"]))
    return (x0, y0, x1, y1) if x1 - x0 >= 2 and y1 - y0 >= 2 else None


def crop_ref(path: str, rect: Sequence[int]) -> str:
    return f"crop:{path}#{','.join(str(int(v)) for v in rect)}"


def crop_jpeg(data: bytes, rect: Sequence[int]) -> bytes:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").crop(tuple(int(v) for v in rect)).save(buf, **JPEG_CROP)
    return buf.getvalue()


def _image_size(path: str) -> tuple[str, int, int]:
    from PIL import Image
    try:
        with Image.open(path) as im:
            return path, im.size[0], im.size[1]
    except Exception:  # noqa: BLE001 - an image that cannot be opened has no size
        return path, -1, -1


def image_sizes(paths: Iterable[str], procs: int) -> dict[str, tuple[int, int]]:
    paths = sorted(set(paths))
    if procs <= 1 or len(paths) < 64:
        return {p: (w, h) for p, w, h in map(_image_size, paths)}
    with mp.Pool(procs) as pool:
        return {p: (w, h) for p, w, h in pool.imap_unordered(_image_size, paths, chunksize=256)}


def plan_v7w(data: Mapping, image_dir: str, ev: EvalIndex, *, splits: Mapping[str, str] = (("train", "g0"), ("val", "gv")),
             sha: Mapping[str, tuple[str, int]] | None = None,
             sizes: Mapping[str, tuple[int, int]] | None = None) -> tuple[list[Row], collections.Counter]:
    """One row per pointing question of the given splits (the MMEB eval rows are test-split questions, which are
    never planned). Query text = the question inside double quotes, as in the eval rows."""
    sha, sizes, splits = sha or {}, sizes or {}, dict(splits)
    boxes = {b["box_id"]: b for b in data["boxes"]}
    counts: collections.Counter = collections.Counter()
    rows = []
    for im in data["images"]:
        group = splits.get(im.get("split"))
        if group is None:
            counts[f"skip:split_{im.get('split')}"] += len(im["qa_pairs"])
            continue
        path = os.path.join(image_dir, im["filename"])
        s, n = sha.get(path, ("", 0))
        w, h = sizes.get(path, (-1, -1))
        for q in im["qa_pairs"]:
            counts["questions"] += 1
            if n < 0 or w < 2 or h < 2:
                counts["drop:image_missing"] += 1
                continue
            if query_is_eval(image_id=stem(path), image_sha=s, sig="it>i", ev=ev):
                counts["drop:eval_query_image"] += 1
                continue
            rect = clamp_box(boxes[q["answer"]], w, h) if q.get("answer") in boxes else None
            if rect is None:
                counts["drop:answer_box_outside_or_missing"] += 1
                continue
            negs = []
            for b in q.get("multiple_choices") or ():
                r = clamp_box(boxes[b], w, h) if b in boxes else None
                if r is None or r == rect:
                    counts["neg:dropped"] += 1
                    continue
                negs.append(crop_ref(path, r))
            rows.append(Row(rid=f"{im['split']}/{q['qa_id']}", group=group, query_image=path,
                            query_text=f'"{q["question"]}"', target_image=crop_ref(path, rect), neg_images=negs,
                            source="query",
                            provenance=f"visual7w:{im['split']}/image={im['image_id']}/qa={q['qa_id']}"
                                       f"/box={q['answer']}|group={group}",
                            est_bytes=max(n, 0) + 4096 * (1 + len(negs)) + 512))
            counts[f"rows:{group}"] += 1
            counts[f"negs:{len(negs)}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


def check_crop_encoding(data: Mapping, image_dir: str, eval_rows: Sequence[Mapping], *, images_root: str = EVAL_IMAGES,
                        limit: int = 64) -> dict:
    """Cut the answer boxes of up to ``limit`` eval questions and compare with the eval candidate files."""
    boxes = {b["box_id"]: b for b in data["boxes"]}
    qa = {(im["image_id"], q["question"].strip()): (im["filename"], q) for im in data["images"] for q in im["qa_pairs"]}
    out = {"checked": 0, "identical_bytes": 0, "unmatched": 0}
    for r in list(eval_rows)[:limit]:
        try:
            image_id = int(stem(r["qry_img_path"]).split("_")[1])
        except (IndexError, ValueError):
            out["unmatched"] += 1
            continue
        hit = qa.get((image_id, str(r["qry_text"]).strip().strip('"')))
        want = os.path.join(images_root, r["tgt_img_path"][0])
        if hit is None or not os.path.exists(want):
            out["unmatched"] += 1
            continue
        path = os.path.join(image_dir, hit[0])
        _, w, h = _image_size(path)
        rect = clamp_box(boxes[hit[1]["answer"]], w, h)
        if rect is None:
            out["unmatched"] += 1
            continue
        with open(want, "rb") as fh:
            out["identical_bytes"] += int(read_image(crop_ref(path, rect)) == fh.read())
        out["checked"] += 1
    return out


# ---------------------------------------------------------------------------- Wiki-SS-NQ
def arrow_ref(path: str, row: int, *, as_jpeg: bool = False) -> str:
    """Reference to the image of row ``row`` of an arrow file; ``as_jpeg`` = re-encoded with ``JPEG_EVAL``."""
    return f"{'arrowjpeg' if as_jpeg else 'arrow'}:{path}#{row}"


def to_eval_jpeg(data: bytes) -> bytes:
    from PIL import Image
    with Image.open(io.BytesIO(data)) as im:
        buf = io.BytesIO()
        im.convert("RGB").save(buf, **JPEG_EVAL)
    return buf.getvalue()


def check_eval_encoding(doc_ref: Mapping[str, str], ev: "EvalIndex", *, images_root: str = EVAL_IMAGES,
                        limit: int = 64) -> dict:
    """Read up to ``limit`` eval candidate pages through their corpus reference and compare with the eval files."""
    out = {"checked": 0, "identical_bytes": 0, "missing_eval_file": 0}
    for d in sorted(ev.cand_ids & set(doc_ref), key=lambda x: _u64(f"{SEED}|enc|{x}"))[:limit]:
        path = os.path.join(images_root, "Wiki-SS-NQ", f"image_{d}.jpg")
        if not os.path.exists(path):
            out["missing_eval_file"] += 1
            continue
        with open(path, "rb") as fh:
            want = fh.read()
        out["checked"] += 1
        out["identical_bytes"] += int(read_image(doc_ref[d]) == want)
    return out


def plan_wikiss(train_rows: Iterable[Mapping], doc_ref: Mapping[str, str], ev: EvalIndex, *,
                max_neg: int = MAX_NEG_WIKISS, est_image_bytes: int = 190_000
                ) -> tuple[list[Row], collections.Counter]:
    """``doc_ref``: docid -> image reference (``arrow:<file>#<row>``). One row per question, first positive page;
    negatives = the first ``max_neg`` listed hard negatives that are neither a positive of the row nor an eval
    candidate (so that no eval page enters through the negative side)."""
    counts: collections.Counter = collections.Counter()
    rows = []
    seen = set()
    for r in train_rows:
        counts["queries"] += 1
        qtext = (r.get("query") or "").strip()
        if not qtext:
            counts["drop:query_empty"] += 1
            continue
        if query_is_eval(text=qtext, sig="t>i", ev=ev):
            counts["drop:eval_query_text"] += 1
            continue
        pos = [str(p["docid"]) for p in r.get("positive_passages") or []]
        pos = [d for d in pos if d in doc_ref]
        if not pos:
            counts["drop:no_positive_in_corpus"] += 1
            continue
        key = norm(qtext)
        if key in seen:
            counts["drop:duplicate_query"] += 1
            continue
        seen.add(key)
        d = pos[0]
        group = overlap_group(pos_ids=[d], ev=ev)
        negs = []
        for n in r.get("negative_passages") or []:
            nd = str(n["docid"])
            if nd in pos or nd in ev.cand_ids or nd not in doc_ref or nd in negs:
                continue
            negs.append(nd)
            if len(negs) >= max_neg:
                break
        counts[f"negatives:{len(negs)}"] += 1
        rows.append(Row(rid=str(r.get("query_id")), group=group, query_text=qtext, target_image=doc_ref[d],
                        neg_images=[doc_ref[n] for n in negs], source="target",
                        provenance=f"wiki-ss-nq:{r.get('query_id')}|pos={d}|neg={','.join(negs)}|group={group}",
                        est_bytes=(1 + len(negs)) * est_image_bytes + len(qtext) + 512))
        counts[f"rows:{group}"] += 1
    counts["rows"] = len(rows)
    return rows, counts


def index_arrow_corpus(files: Sequence[str], procs: int = 16, *, as_jpeg: bool = True) -> dict[str, str]:
    """docid -> image reference over the Hugging Face arrow files of Tevatron/wiki-ss-corpus (first occurrence of a
    docid in file order, so the result does not depend on the pool's completion order)."""
    with mp.Pool(min(procs, max(1, len(files)))) as pool:
        per_file = dict(pool.imap_unordered(_arrow_docids, files))
    out = {}
    for path in sorted(per_file):
        for i, d in enumerate(per_file[path]):
            out.setdefault(str(d), arrow_ref(path, i, as_jpeg=as_jpeg))
    return out


def _arrow_docids(path: str) -> tuple[str, list]:
    import pyarrow as pa
    with pa.memory_map(path) as src:
        table = pa.ipc.open_stream(src).read_all().select(["docid"])
    return path, table.column("docid").to_pylist()


_ARROW_CACHE: dict[str, object] = {}


def read_image(ref: str) -> bytes:
    """Bytes of an image reference: a local path, ``arrow:<file>#<row>`` (stored bytes), ``arrowjpeg:<file>#<row>``
    (the stored image re-encoded with ``JPEG_EVAL``) or ``crop:<file>#x0,y0,x1,y1`` (that rectangle of the image,
    encoded with ``JPEG_CROP``)."""
    kind, sep, rest = ref.partition(":")
    if sep and kind == "crop":
        path, _, rect = rest.rpartition("#")
        with open(path, "rb") as fh:
            return crop_jpeg(fh.read(), [int(v) for v in rect.split(",")])
    if not sep or kind not in ("arrow", "arrowjpeg"):
        with open(ref, "rb") as fh:
            return fh.read()
    data = _read_arrow_image(rest)
    return to_eval_jpeg(data) if kind == "arrowjpeg" else data


def _read_arrow_image(where: str) -> bytes:
    import pyarrow as pa
    ref = where
    path, _, row = where.rpartition("#")
    col = _ARROW_CACHE.get(path)
    if col is None:
        if len(_ARROW_CACHE) >= 4:
            _ARROW_CACHE.clear()
        table = pa.ipc.open_stream(pa.memory_map(path)).read_all()
        col = _ARROW_CACHE[path] = table.column("image")
    cell = col[int(row)].as_py()
    data = cell.get("bytes") if isinstance(cell, dict) else cell
    if not data:
        raise ValueError(f"{ref}: no image bytes")
    return bytes(data)


# ============================================================================ build
def image_problem(data: bytes) -> str:
    """'' for an image PIL can open and verify with both sides >= 2 px, else a short reason."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(data)) as im:
            w, h = im.size
            im.verify()
    except Exception as e:  # noqa: BLE001 - any decoder failure is a reason to drop the row
        return f"undecodable:{type(e).__name__}"
    return "" if min(w, h) >= 2 else f"too_small:{w}x{h}"


def make_record(tw: Twin, row: Row, *, read=read_image, check_images: bool = True) -> tuple[R.RecordV2 | None, str]:
    """(record, '') or (None, reason)."""
    images = {}
    for name, ref in (("query", row.query_image), ("target", row.target_image)):
        if ref:
            try:
                images[name] = read(ref)
            except (OSError, ValueError) as e:
                return None, f"{name}_image_unreadable:{type(e).__name__}"
            if check_images:
                why = image_problem(images[name])
                if why:
                    return None, f"{name}_image_{why}"
    negs = []
    for ref in row.neg_images:
        try:
            b = images["query"] if ref == row.query_image and "query" in images else read(ref)
        except (OSError, ValueError):
            continue
        if check_images and image_problem(b):
            continue
        if b != images.get("target") and b not in negs:
            negs.append(b)
    rec = R.RecordV2(dataset_id=tw.dataset_id, wemm_type=tw.wemm_type, task_subtype=tw.task_subtype,
                     modality_sig=tw.sig, query_image=images.get("query", b""), query_text=row.query_text,
                     target_image=images.get("target", b""), target_text=row.target_text, neg_images=negs,
                     license=LICENSES[tw.dataset_id], provenance=row.provenance)
    try:
        R.assign_keys(rec, source_image=images[row.source])
    except (R.RecordError, KeyError) as e:
        return None, f"keys:{type(e).__name__}"
    problems = R.record_problems(rec)
    if problems:
        return None, "record_problem:" + problems[0][:80]
    return rec, ""


def shard_path(out_dir: str, group: str, index: int, count: int) -> str:
    return os.path.join(out_dir, group, f"part-{index:05d}-of-{count:05d}.tfrecord")


def build_shard(task: tuple) -> dict:
    dataset_id, out_dir, group, index, count, rows = task
    tw = DATASETS[dataset_id]
    path = shard_path(out_dir, group, index, count)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    done = path + ".done.json"
    if os.path.exists(path) and os.path.exists(done):
        with open(done) as fh:
            return json.load(fh)
    counts: collections.Counter = collections.Counter()
    keys = set()
    rows = sorted((Row(**r) for r in rows), key=lambda r: (r.order, r.rid))
    with R.TFRecordShardWriter(path, overwrite=True) as w:
        for row in rows:
            rec, why = make_record(tw, row)
            if rec is None:
                counts[f"drop:{why}"] += 1
                continue
            if rec.record_key in keys:
                counts["drop:duplicate_record_key"] += 1
                continue
            keys.add(rec.record_key)
            w.write(rec)
        n, nbytes = w.records, w.bytes_written
    info = {"group": group, "file": os.path.relpath(path, out_dir), "rows": n, "bytes": nbytes,
            "sha256": sha256_file(path), "planned": len(rows), "counts": dict(counts)}
    with open(done + ".tmp", "w") as fh:
        json.dump(info, fh)
    os.replace(done + ".tmp", done)
    return info


def run_build(dataset_id: str, out_root: str, procs: int, log=print) -> dict:
    out_dir = os.path.join(out_root, slug(dataset_id))
    with open(os.path.join(out_dir, "plan.json")) as fh:
        plan = json.load(fh)
    tasks: dict[tuple, list] = collections.defaultdict(list)
    with open(os.path.join(out_dir, "plan.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            tasks[(r["group"], r["shard"])].append(r)
    jobs = [(dataset_id, out_dir, g, i, plan["shards"][g], rows) for (g, i), rows in sorted(tasks.items())]
    t0 = time.time()
    files = []
    with mp.Pool(procs) as pool:
        for k, info in enumerate(pool.imap_unordered(build_shard, jobs), 1):
            files.append(info)
            if k % 16 == 0 or k == len(jobs):
                log(f"[build] {dataset_id}: {k}/{len(jobs)} shards, {sum(f['rows'] for f in files):,} rows, "
                    f"{time.time() - t0:.0f} s")
    files.sort(key=lambda f: f["file"])
    drops: collections.Counter = collections.Counter()
    for f in files:
        drops.update(f["counts"])
    groups = {}
    for g in GROUPS:
        fs = [f for f in files if f["group"] == g]
        if fs:
            groups[g] = {"rows": sum(f["rows"] for f in fs), "bytes": sum(f["bytes"] for f in fs), "shards": len(fs)}
    comp = {"schema": SCHEMA, "dataset_id": dataset_id, "spec": asdict(DATASETS[dataset_id]),
            "license": LICENSES[dataset_id], "rows": sum(f["rows"] for f in files),
            "bytes": sum(f["bytes"] for f in files), "groups": groups, "plan": plan, "build_drops": dict(drops),
            "files": files, "seed": SEED, "host": os.uname().nodename,
            "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with open(os.path.join(out_dir, "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh, indent=1)
    log(f"[build] {dataset_id}: {comp['rows']:,} rows, {comp['bytes'] / 1e9:.2f} GB, groups "
        f"{ {g: v['rows'] for g, v in groups.items()} }, build drops {dict(drops)}")
    return comp


# ============================================================================ plan driver
def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def run_plan(dataset_id: str, out_root: str, procs: int, *, raw: str = RAW, build: str = BUILD,
             eval_rows: str = EVAL_ROWS, eval_images: str = EVAL_IMAGES, log=print) -> dict:
    """``raw``: the downloads (``mbeir/``, ``wiki_ss_nq/``, ``wiki_ss_corpus/``); ``build``: the extracted images
    (``mbeir_images/``, ``country211/``); ``eval_rows`` / ``eval_images``: the MMEB eval parquets and image tree."""
    tw = DATASETS[dataset_id]
    out_dir = os.path.join(out_root, slug(dataset_id))
    os.makedirs(out_dir, exist_ok=True)
    ev = load_eval_index(tw.eval_task, rows_root=eval_rows, images_root=eval_images, procs=procs) \
        if tw.eval_task else EvalIndex(task="")
    log(f"[plan] {dataset_id}: eval index {ev.summary()}")
    extra = {}
    if tw.source == "mbeir":
        image_root = f"{build}/mbeir_images"
        queries = _read_jsonl(f"{raw}/mbeir/query/train/mbeir_{tw.mbeir_name}_train.jsonl")
        pool = load_mbeir_pool(raw, MBEIR_POOLS[tw.mbeir_name])
        sha = hash_files(mbeir_image_paths(tw, queries, pool, image_root), procs)
        log(f"[plan] {dataset_id}: {len(queries):,} train queries, pool {len(pool):,}, images hashed {len(sha):,}")
        rows, counts = plan_mbeir(tw, queries, pool, ev, image_root=image_root, sha=sha)
    elif tw.source == "country211":
        root = f"{build}/country211"
        codes = sorted(os.path.basename(p) for p in glob.glob(f"{root}/train/*"))
        import pyarrow.parquet as pq
        labels = set()
        for f in sorted(glob.glob(f"{eval_rows}/Country211/test-*.parquet")):
            for r in pq.read_table(f, columns=["tgt_text"]).to_pylist():
                labels.update(r["tgt_text"])
        problems = validate_countries(codes, labels)
        if problems:
            raise SystemExit(f"country names do not match the eval labels: {problems}")
        sha = hash_files(glob.glob(f"{root}/train/*/*") + glob.glob(f"{root}/valid/*/*"), procs)
        rows, counts = plan_country211(root, ev, sha=sha, splits=COUNTRY211_SPLITS[dataset_id])
        extra = {"codes": len(codes), "eval_labels": len(labels)}
    elif tw.source == "vizwiz":
        image_dir = f"{raw}/vizwiz/train"
        with open(f"{raw}/vizwiz/ann/train.json", encoding="utf-8") as fh:
            entries = json.load(fh)
        sha = hash_files((os.path.join(image_dir, e["image"]) for e in entries), procs)
        log(f"[plan] {dataset_id}: {len(entries):,} questions, images hashed {len(sha):,}")
        rows, counts = plan_vizwiz(entries, image_dir, ev, sha=sha)
    elif tw.source == "visualnews":
        image_root = f"{build}/visualnews/origin"
        with open(f"{image_root}/data.json", encoding="utf-8") as fh:
            entries = json.load(fh)
        import pyarrow.parquet as pq
        ev_rows = {}
        for t in VN_EVAL_TASKS:
            ev_rows[t] = []
            for f in sorted(glob.glob(f"{eval_rows}/{t}/test-*.parquet")):
                ev_rows[t] += pq.read_table(f).to_pylist()
        ev_paths = {p for r in ev_rows["VisualNews_t2i"] for p in (r.get("tgt_img_path") or []) if p} | \
            {r["qry_img_path"] for r in ev_rows["VisualNews_i2t"] if r.get("qry_img_path")}
        sha = hash_files((os.path.join(eval_images, p) for p in ev_paths), procs)
        ev = visualnews_eval_index(ev_rows["VisualNews_t2i"], ev_rows["VisualNews_i2t"], sha=sha,
                                   images_root=eval_images)
        log(f"[plan] {dataset_id}: {len(entries):,} captioned photos; eval index {ev.summary()}")
        rows, counts = plan_visualnews(entries, image_root, ev, direction=tw.sig.replace(">", "2"))
        extra = {"eval_tasks": list(VN_EVAL_TASKS)}
    elif tw.source == "geode":
        entries = extract_geode(f"{raw}/geode", f"{build}/geode/images", procs)
        rows, counts = plan_geode(entries, target="object" if tw.task_subtype == "object_label" else "country",
                                  country_labels=set(COUNTRY_NAMES.values()))
        extra = {"labels": sorted({r.target_text for r in rows})}
        log(f"[plan] {dataset_id}: {len(entries):,} GeoDE photos, {len(extra['labels'])} labels")
    elif tw.source == "osv5m":
        rows, counts = plan_osv5m(f"{raw}/osv5m", f"{build}/osv5m/images", procs=procs)
        extra = {"per_country": OSV_PER_COUNTRY, "labels": sorted({r.target_text for r in rows})}
        log(f"[plan] {dataset_id}: {counts['rows']:,} street-view photos over {len(extra['labels'])} countries")
    elif tw.source == "uco3d":
        rows, counts = plan_uco3d(f"{raw}/uco3d", f"{build}/uco3d/frames", procs=procs)
        extra = {"frames_per_video": UCO3D_FRAMES, "max_pixels": UCO3D_MAX_PIXELS, "jpeg": dict(JPEG_FRAME),
                 "labels": sorted({r.target_text for r in rows})}
        log(f"[plan] {dataset_id}: {counts['rows']:,} frames of {counts['videos']:,} videos, "
            f"{len(extra['labels'])} categories, {counts['archives']} archives")
    elif tw.source == "mapqa":
        rows, counts = plan_mapqa(f"{raw}/mapqa", f"{build}/mapqa/images", procs=procs)
        extra = {"variants": list(MAPQA_VARIANTS), "splits": list(MAPQA_SPLITS), "per_map": dict(MAPQA_PER_MAP),
                 "max_states": MAPQA_MAX_STATES}
        log(f"[plan] {dataset_id}: {counts['rows']:,} questions kept of {counts['questions']:,}")
    elif tw.source == "sqa_synth":
        render_dir = os.path.join(raw, SQA_SYNTH_DIR)
        rows, counts = plan_sqa_synth(render_dir, dataset_id.rsplit("_", 1)[1])
        extra = {"render_dir": render_dir, "rows_jsonl_sha256": sha256_file(os.path.join(render_dir, "rows.jsonl")),
                 "labels": sorted({r.target_text for r in rows})}
        log(f"[plan] {dataset_id}: {counts['rows']:,} questions, {len(extra['labels'])} answers")
    elif tw.source == "v7w":
        image_dir = f"{raw}/visual7w/images"
        with open(f"{raw}/visual7w/ann/dataset_v7w_pointing.json", encoding="utf-8") as fh:
            data = json.load(fh)
        paths = [os.path.join(image_dir, im["filename"]) for im in data["images"] if im.get("split") in ("train", "val")]
        sha = hash_files(paths, procs)
        sizes = image_sizes(paths, procs)
        log(f"[plan] {dataset_id}: {len(data['images']):,} images, {len(data['boxes']):,} boxes, hashed {len(sha):,}")
        rows, counts = plan_v7w(data, image_dir, ev, sha=sha, sizes=sizes)
        import pyarrow.parquet as pq
        ev_rows = []
        for f in sorted(glob.glob(f"{eval_rows}/Visual7W-Pointing/test-*.parquet")):
            ev_rows += pq.read_table(f, columns=["qry_text", "qry_img_path", "tgt_img_path"]).to_pylist()
        extra = {"image_encoding": dict(JPEG_CROP),
                 "eval_encoding_check": check_crop_encoding(data, image_dir, ev_rows, images_root=eval_images)}
        log(f"[plan] {dataset_id}: eval encoding check {extra['eval_encoding_check']}")
    else:
        files = sorted(glob.glob(f"{raw}/wiki_ss_corpus/train/data-*.arrow"))
        doc_ref = index_arrow_corpus(files, procs)
        log(f"[plan] {dataset_id}: corpus {len(files)} files, {len(doc_ref):,} documents")
        with open(f"{raw}/wiki_ss_nq/train.jsonl", encoding="utf-8") as fh:
            rows, counts = plan_wikiss((json.loads(line) for line in fh), doc_ref, ev)
        extra = {"corpus_files": len(files), "corpus_documents": len(doc_ref), "image_encoding": dict(JPEG_EVAL),
                 "eval_encoding_check": check_eval_encoding(doc_ref, ev, images_root=eval_images)}
        log(f"[plan] {dataset_id}: eval encoding check {extra['eval_encoding_check']}")
    shards = assign_shards(rows)
    with open(os.path.join(out_dir, "plan.jsonl"), "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")
    plan = {"schema": SCHEMA, "dataset_id": dataset_id, "counts": dict(counts), "shards": shards,
            "eval": ev.summary(), "est_bytes": sum(r.est_bytes for r in rows), **extra}
    with open(os.path.join(out_dir, "plan.json"), "w") as fh:
        json.dump(plan, fh, indent=1)
    log(f"[plan] {dataset_id}: {json.dumps(plan['counts'])} shards {shards} est {plan['est_bytes'] / 1e9:.2f} GB")
    return plan


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=("plan", "build", "all"))
    ap.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    ap.add_argument("--out", default=f"{BUILD}/twins")
    ap.add_argument("--procs", type=int, default=64)
    ap.add_argument("--raw", default=RAW, help="downloads: mbeir/, wiki_ss_nq/, wiki_ss_corpus/")
    ap.add_argument("--build", default=BUILD, help="extracted images: mbeir_images/, country211/")
    ap.add_argument("--eval-rows", default=EVAL_ROWS, help="MMEB eval parquets, <task>/test-*.parquet")
    ap.add_argument("--eval-images", default=EVAL_IMAGES, help="MMEB eval image tree, <task>/<file>")
    args = ap.parse_args(argv)

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    if args.cmd in ("plan", "all"):
        run_plan(args.dataset, args.out, args.procs, raw=args.raw, build=args.build, eval_rows=args.eval_rows,
                 eval_images=args.eval_images, log=log)
    if args.cmd in ("build", "all"):
        run_build(args.dataset, args.out, args.procs, log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
