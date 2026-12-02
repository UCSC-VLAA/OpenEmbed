"""stage1_registry.py with the question -> page sets in STAGE 1 (2026-10-11).

The VisDoc arms D1a / D1b / D1 / D1m put the new document sets into the finishing stage, undistilled (+2.2 VisDoc over N,
the in-domain sets carry nearly all of it; VisRAG synthetic adds nothing). The clean recipe puts every contrastive set in
stage 1 and keeps the finishing stage for distillation, so this registry is N's stage-1 registry plus:

* the 11 in-domain sets (ColPali, VisRAG train splits) at 3 passes (ColPali DocVQA 2: its pages are in doc/docvqa_q2page
  too), Docmatix-IR at 0.6 of a pass, vdr-multilingual (5 languages) at one pass; VisRAG synthetic stays off;
* the two old question -> page sets (doc/docvqa_q2page, doc/colpali_train) rendered like the VisDoc evaluation: the
  eval query instruction (V-VISDOC) and bare candidate pages (T-NONE instead of "Represent the given image"). Their
  teacher vectors must be recomputed (the dataset identity changes with the instruction texts). The DocBank sets keep
  their span -> page format (a different task; 860k rows that would otherwise need re-encoding by the teacher).

Shares: a document set's pairs are ADDED to N's stage-1 budget (P0 = 24,576,000 pairs, share sum S0 under N's
multipliers), so the image mixture keeps exactly its pairs: share_i = S0 * passes_i * rows_i / P0 and
TRAIN_PAIRS = P0 + EXTRA_PAIRS (the launcher reads EXTRA_PAIRS below). Launch with
  TRAIN_REGISTRY=configs/openembed/stage1_registry_docs.py TRAIN_PAIRS=<P0 + EXTRA_PAIRS> TRAIN_SHARE_MULT=<N's multipliers>."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry.py")
_s = importlib.util.spec_from_file_location("stage1_registry_live", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})

P0 = 24_576_000                        # N's stage 1, 6,988 steps
MULT = "edit/:0.1,enrich/:1e-6,gen/:1e-6"   # N's TRAIN_SHARE_MULT (the launcher must pass the same)
PASSES = {
    "visdoc/visrag_plotqa": 3, "visdoc/visrag_arxivqa": 3, "visdoc/visrag_infovqa": 3, "visdoc/visrag_mpdocvqa": 3,
    "visdoc/visrag_slidevqa": 3, "visdoc/visrag_chartqa": 3,
    "visdoc/colpali_pdf": 3, "visdoc/colpali_tatdqa": 3, "visdoc/colpali_infovqa": 3, "visdoc/colpali_arxivqa": 3,
    "visdoc/colpali_docvqa": 2,
    "visdoc/docmatix_ir": 0.6,
    "visdoc/vdr_en": 1, "visdoc/vdr_es": 1, "visdoc/vdr_it": 1, "visdoc/vdr_de": 1, "visdoc/vdr_fr": 1,
}
# (query instruction key or None = unchanged, target instruction key)
EVAL_FORMAT = {"doc/docvqa_q2page": ("V-VISDOC", "T-NONE"), "doc/colpali_train": ("V-VISDOC", "T-NONE")}


def _s0():
    from openembed.run_plan_inputs import parse_share_multipliers, training_shares
    shares, _ = training_shares(_m.REGISTRY, 0.0, parse_share_multipliers(MULT))
    return sum(shares.values())


S0 = _s0()
ROWS = {s.name: s.rows for s in _m.LEGACY_REGISTRY if s.name in PASSES}
assert set(ROWS) == set(PASSES) and all(ROWS.values()), "document sets missing from the live registry"
PAIRS = {n: PASSES[n] * ROWS[n] for n in PASSES}
SHARES = {n: round(S0 * PAIRS[n] / P0, 4) for n in PASSES}
EXTRA_PAIRS = round(sum(PAIRS.values()))
TRAIN_PAIRS = P0 + EXTRA_PAIRS


def _adapt(s):
    if s.name in SHARES:
        return dataclasses.replace(s, enabled=True, target_share=SHARES[s.name])
    if s.name in EVAL_FORMAT:
        q, t = EVAL_FORMAT[s.name]
        return dataclasses.replace(s, target_instruction_key=t, **({"instruction_key": q} if q else {}))
    return s


REGISTRY = tuple(_adapt(s) for s in _m.REGISTRY)
LEGACY_REGISTRY = tuple(_adapt(s) for s in _m.LEGACY_REGISTRY)
