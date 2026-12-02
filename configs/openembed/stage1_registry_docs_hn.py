"""stage1_registry_docs.py with the same-document-negative variants (2026-10-12).

The counterpart of the stage-1 run of stage1_registry_docs.py: the same 122 datasets,
shares and pairs, except that eight document sets are replaced by their ``_hn`` variants (builders/visdoc_train.py
--negatives, build b20261012): ColPali web PDFs and ArxivQA, Docmatix-IR and the five vdr-multilingual languages,
whose rows carry one explicit negative page of the same document (geometry t2i_neg_doc: 256 rows and two pages per row,
the page load of t2i_doc; the planner doubles their steps, so their passes are the originals'). The two sets without a
document structure in the raw data (VisRAG in-domain, the other ColPali sources) stay as they are. The difference
between the two runs is the negatives alone.
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_docs_hn.py TRAIN_PAIRS=<TRAIN_PAIRS below> and N's multipliers."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry_docs.py")
_s = importlib.util.spec_from_file_location("stage1_registry_docs_live", _p)
_docs = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_docs)
globals().update({k: getattr(_docs, k) for k in dir(_docs) if not k.startswith("_")})

HN = {"visdoc/colpali_pdf", "visdoc/colpali_arxivqa", "visdoc/docmatix_ir",
      "visdoc/vdr_en", "visdoc/vdr_es", "visdoc/vdr_it", "visdoc/vdr_de", "visdoc/vdr_fr"}
HN_SHARES = {n + "_hn": _docs.SHARES[n] for n in HN}          # the originals' shares (same passes, rows and pairs)


def _swap(s):
    if s.name in HN:                                          # the original: off
        return dataclasses.replace(s, enabled=False, target_share=0.0)
    if s.name in HN_SHARES:                                   # its _hn variant: on, at the original's share
        return dataclasses.replace(s, enabled=True, target_share=HN_SHARES[s.name])
    return s


REGISTRY = tuple(_swap(s) for s in _docs.REGISTRY)
LEGACY_REGISTRY = tuple(_swap(s) for s in _docs.LEGACY_REGISTRY)
