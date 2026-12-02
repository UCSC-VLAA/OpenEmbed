"""The finishing-stage registry of the clean document recipe WITH the same-document negatives (2026-10-14, from the
negatives' stage 1): stage1_registry_docs_fin.py (the finishing shares of every document set, distillation on all
rows) with the eight sets swapped for their ``_hn`` variants at the same shares, exactly as stage1_registry_docs_hn.py
swaps them in stage 1. The finishing starts from step 7862 of that stage-1 run and distills the ``_hn``
rows from teacher store qwen3vl8b_rows_v5 (v4 + the eight ``_hn`` sets encoded under their own ids).
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_docs_hn_fin.py TRAIN_STEPS=<4000 + EXTRA_STEPS>."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry_docs_fin.py")
_s = importlib.util.spec_from_file_location("stage1_registry_docs_fin_live", _p)
_fin = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_fin)
globals().update({k: getattr(_fin, k) for k in dir(_fin) if not k.startswith("_")})

HN = {"visdoc/colpali_pdf", "visdoc/colpali_arxivqa", "visdoc/docmatix_ir",
      "visdoc/vdr_en", "visdoc/vdr_es", "visdoc/vdr_it", "visdoc/vdr_de", "visdoc/vdr_fr"}
HN_SHARES = {n + "_hn": _fin.FIN_SHARES[n] for n in HN}      # the originals' finishing shares


def _swap(s):
    if s.name in HN:
        return dataclasses.replace(s, enabled=False, target_share=0.0)
    if s.name in HN_SHARES:
        return dataclasses.replace(s, enabled=True, target_share=HN_SHARES[s.name])
    return s


REGISTRY = tuple(_swap(s) for s in _fin.REGISTRY)
LEGACY_REGISTRY = tuple(_swap(s) for s in _fin.LEGACY_REGISTRY)

# 2026-10-24: the synthetic ScienceQA map sets (ext/sqa_synth_*, registered DISABLED in stage1_registry.py) for the
# finishing arm. On only when the launch env sets OPENEMBED_FIN_SQA_SYNTH=1, so every other
# finishing that reads this file is unchanged. 0.6 in all, split
# by rows so that every set gets the same passes. Like OPENEMBED_BIN_TIERS it changes the registry hash: launch-time only.
SQA_SYNTH_ON = os.environ.get("OPENEMBED_FIN_SQA_SYNTH", "0") == "1"
SQA_SYNTH_TOTAL = 0.6
SQA_SYNTH_ROWS = {s.name: int(s.rows) for s in REGISTRY if s.name.startswith("ext/sqa_synth_")}
assert len(SQA_SYNTH_ROWS) == 6 and all(SQA_SYNTH_ROWS.values()), SQA_SYNTH_ROWS
SQA_SYNTH_SHARES = {n: round(SQA_SYNTH_TOTAL * r / sum(SQA_SYNTH_ROWS.values()), 4) for n, r in SQA_SYNTH_ROWS.items()}


def _sqa(s):
    return dataclasses.replace(s, enabled=True, target_share=SQA_SYNTH_SHARES[s.name]) \
        if SQA_SYNTH_ON and s.name in SQA_SYNTH_SHARES else s


REGISTRY = tuple(_sqa(s) for s in REGISTRY)
LEGACY_REGISTRY = tuple(_sqa(s) for s in LEGACY_REGISTRY)

# 2026-10-24: the cross-lingual question sets (visdoc/*_hn_xl, registered DISABLED in stage1_registry.py) for the
# finishing arm (its new rows not distilled). On only when the launch env sets OPENEMBED_FIN_XLING=1.
# One pass each: passes x rows / PAIRS_PER_STEP steps of the finishing's 4000 + EXTRA_STEPS (= 4,753),
# the share solved against the enabled share sum (BASE_SHARE_PER_STEP, N's 93 / 4,000,
# would give the sets only ~56 steps here: this registry's share sum is ~140). About 72.7 steps, 1.5% of the run, taken
# pro rata from the other sets. Not in the teacher store, so not distilled. Changes the registry hash when on.
XLING_ON = os.environ.get("OPENEMBED_FIN_XLING", "0") == "1"
XLING_PASSES = 1.0
XLING_ROWS = {s.name: int(s.rows) for s in REGISTRY if s.name.startswith("visdoc/") and s.name.endswith("_hn_xl")}
assert len(XLING_ROWS) == 3 and all(XLING_ROWS.values()), XLING_ROWS
XLING_STEPS = {n: XLING_PASSES * r / PAIRS_PER_STEP for n, r in XLING_ROWS.items()}
_XL_REST = sum(s.target_share for s in REGISTRY if s.enabled)          # every other enabled set, as launched
_XL_RUN_STEPS = 4000 + EXTRA_STEPS
XLING_SHARES = {n: round(st * _XL_REST / (_XL_RUN_STEPS - sum(XLING_STEPS.values())), 4) for n, st in XLING_STEPS.items()}


def _xl(s):
    return dataclasses.replace(s, enabled=True, target_share=XLING_SHARES[s.name]) \
        if XLING_ON and s.name in XLING_SHARES else s


REGISTRY = tuple(_xl(s) for s in REGISTRY)
LEGACY_REGISTRY = tuple(_xl(s) for s in LEGACY_REGISTRY)
