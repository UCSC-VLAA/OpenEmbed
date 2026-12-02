"""stage1_registry.py as round 1 of stage 1 trained it, for the
2026-10-05 probe pair on the value of the DataComp group: the 8 datasets added after round 1 are
disabled and the row counts of the 29 datasets rebuilt for the middle contamination policy on 2026-10-02 go back to
round 1's (they set the epoch caps; launch WITHOUT CONTAMINATION_OVERLAY, i.e. round 1's strict lists). Shares and caps of
the other datasets were never changed. Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_round1.py."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry.py")
_s = importlib.util.spec_from_file_location("stage1_registry_live", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
ADDED_AFTER_ROUND1 = ('ext/country211_valid', 'ext/geode_country', 'ext/geode_obj', 'ext/mapqa', 'ext/osv5m_country', 'ext/uco3d_full', 'ext/visualnews_i2t', 'ext/visualnews_t2i')
ROUND1_ROWS = {'doc/docvqa_q2page': 110581, 'ext/cauldron_st_vqa': 22802, 'ext/cauldron_vqav2': 250687, 'ext/llavanext_vqa': 447087, 'mmeb/A-OKVQA': 16578, 'mmeb/CIRR': 25660, 'mmeb/ChartQA': 28109, 'mmeb/DocVQA': 39456, 'mmeb/GQA': 47126, 'mmeb/ImageNet-1K': 99997, 'mmeb/MSCOCO_grd': 27667, 'mmeb/MSCOCO_i2t': 99971, 'mmeb/MSCOCO_t2i': 49988, 'mmeb/N24News': 48522, 'mmeb/OK-VQA': 8935, 'mmeb/SUN397': 19665, 'mmeb/ScienceQA': 3620, 'mmeb/TextVQA': 31298, 'mmeb/VisDial': 99181, 'mmeb/Visual7W': 68661, 'mmeb/VisualNews_i2t': 99552, 'mmeb/VisualNews_t2i': 49771, 'mmeb/WebQA': 15248, 'text/hotpotqa': 168849, 'text/msmarco_passage': 299994, 'text/msmarco_v21': 499862, 'text/nq': 99227, 'text/paq': 1198174, 'text/trivia_qa': 77080}


def _round1(s):
    if s.name in ADDED_AFTER_ROUND1:
        return dataclasses.replace(s, enabled=False)
    if s.name in ROUND1_ROWS:
        return dataclasses.replace(s, rows=ROUND1_ROWS[s.name])
    return s


REGISTRY = tuple(_round1(s) for s in _m.REGISTRY)
LEGACY_REGISTRY = tuple(_round1(s) for s in _m.LEGACY_REGISTRY)
