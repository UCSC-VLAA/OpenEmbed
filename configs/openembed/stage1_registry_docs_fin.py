"""The finishing-stage registry of the clean document recipe (2026-10-11): stage1_registry_docs.py (every document set
enabled, the two old question -> page sets in the VisDoc eval format) with the document shares of the finishing stage.

Stage 2 distills everything, document rows included (teacher store qwen3vl8b_rows_v4). The document sets get the share
rule of the VisDoc arms (D1 / D1m): each set's steps at N's share-per-step, so the image mixture keeps its 4,000 steps
and the document sets see the same passes as in D1m (3 in-domain, 2 ColPali DocVQA, 0.6 Docmatix-IR, 1 vdr); the
difference to D1m is then stage-1 placement, the eval format of the old sets and distillation on the document rows.
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_docs_fin.py TRAIN_STEPS=<4000 + EXTRA_STEPS>."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry_docs.py")
_s = importlib.util.spec_from_file_location("stage1_registry_docs_live", _p)
_docs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_docs)
# public names only: the docs registry's own ``_m`` is the base registry, which must not shadow ``_docs`` here
globals().update({k: getattr(_docs, k) for k in dir(_docs) if not k.startswith("_")})

PAIRS_PER_STEP = 2048                  # finishing: TRAIN_ROWS=256 x 8 hosts, no row caps
BASE_SHARE_PER_STEP = 93.0 / 4000      # N's finishing: share sum 93.0 (enrich/ and gen/ at 1e-6), 4,000 steps
FIN_PASSES = dict(_docs.PASSES)        # the stage-1 passes table of the document sets
FIN_STEPS = {n: FIN_PASSES[n] * _docs.ROWS[n] / PAIRS_PER_STEP for n in FIN_PASSES}
FIN_SHARES = {n: round(FIN_STEPS[n] * BASE_SHARE_PER_STEP, 4) for n in FIN_PASSES}
EXTRA_STEPS = round(sum(FIN_STEPS.values()))


def _fin(s):
    return dataclasses.replace(s, enabled=True, target_share=FIN_SHARES[s.name]) if s.name in FIN_SHARES else s


REGISTRY = tuple(_fin(s) for s in _docs.REGISTRY)
LEGACY_REGISTRY = tuple(_fin(s) for s in _docs.LEGACY_REGISTRY)
