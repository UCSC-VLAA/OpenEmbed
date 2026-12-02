"""stage1_registry.py with the in-domain VisDoc training sets enabled: arm D1a of the VisDoc push (2026-10-10).

2026-10-10: a v5p-64 pod for pushing the MMEB-V2 VisDoc score, with new downloads and several finishing arms.
D1a = N's finishing (from N's stage-1 end, the no-web multipliers, C's finishing settings) plus the
ColPali and VisRAG in-domain question -> page sets (builders/visdoc_train.py, strict manifests), prompted in the VisDoc
eval format (V-VISDOC query, bare page). Each set gets about PASSES passes in steps of 2,048 pairs; its share is that
many steps at N's share-per-step (share sum 93.0 over 4,000 steps), so the image mixture keeps its 4,000 steps and the
run is 4,000 + EXTRA_STEPS steps. The new sets are not distilled (no teacher rows).
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_visdoc_d1a.py TRAIN_STEPS=<4000 + EXTRA_STEPS>."""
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
