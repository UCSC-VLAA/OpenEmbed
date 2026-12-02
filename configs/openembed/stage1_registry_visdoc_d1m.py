"""stage1_registry_visdoc_d1.py plus vdr-multilingual: arm D1m of the VisDoc push (2026-10-10).

Arm D1 (every VisDoc question -> page set: the ColPali and VisRAG in-domain sets, VisRAG synthetic, Docmatix-IR) plus
the five languages of llamaindex/vdr-multilingual-train (en, es, it, de, fr; questions in each language against
pages of that language), one pass each. Same share rule as D1a / D1 (each set's steps at N's share-per-step, so the
image mixture keeps its 4,000 steps); not distilled. D1m - D1 = what the multilingual sets add (the ViDoRe v2 tasks
of the VisDoc evaluation have French, Spanish and German queries).
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_visdoc_d1m.py TRAIN_STEPS=<4000 + EXTRA_STEPS>."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry.py")
_s = importlib.util.spec_from_file_location("stage1_registry_live", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})

PAIRS_PER_STEP = 2048                  # finishing: TRAIN_ROWS=256 x 8 hosts, no row caps
BASE_SHARE_PER_STEP = 93.0 / 4000      # N's finishing: share sum 93.0 (enrich/ and gen/ at 1e-6), 4,000 steps
PASSES = {
    "visdoc/visrag_plotqa": 3, "visdoc/visrag_arxivqa": 3, "visdoc/visrag_infovqa": 3, "visdoc/visrag_mpdocvqa": 3,
    "visdoc/visrag_slidevqa": 3, "visdoc/visrag_chartqa": 3,
    "visdoc/colpali_pdf": 3, "visdoc/colpali_tatdqa": 3, "visdoc/colpali_infovqa": 3, "visdoc/colpali_arxivqa": 3,
    "visdoc/colpali_docvqa": 2,        # DocVQA pages are already in doc/docvqa_q2page
    "visdoc/visrag_syn": 1.5,
    "visdoc/docmatix_ir": 0.6,
    "visdoc/vdr_en": 1, "visdoc/vdr_es": 1, "visdoc/vdr_it": 1, "visdoc/vdr_de": 1, "visdoc/vdr_fr": 1,
}
ROWS = {s.name: s.rows for s in _m.LEGACY_REGISTRY if s.name in PASSES}
assert set(ROWS) == set(PASSES) and all(ROWS.values()), "VisDoc sets missing from the live registry"
STEPS = {n: PASSES[n] * ROWS[n] / PAIRS_PER_STEP for n in PASSES}
SHARES = {n: round(STEPS[n] * BASE_SHARE_PER_STEP, 4) for n in PASSES}
EXTRA_STEPS = round(sum(STEPS.values()))


def _on(s):
    return dataclasses.replace(s, enabled=True, target_share=SHARES[s.name]) if s.name in SHARES else s


REGISTRY = tuple(_on(s) for s in _m.REGISTRY)
LEGACY_REGISTRY = tuple(_on(s) for s in _m.LEGACY_REGISTRY)
