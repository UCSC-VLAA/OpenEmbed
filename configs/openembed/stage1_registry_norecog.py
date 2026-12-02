"""stage1_registry.py with the four recognition datasets disabled (2026-10-03).

The final distillation run's fallback: a rule fixed in advance (recognition probe vs the VisualNews probe at step
3000: ObjectNet + Country211 mean up and the 36-task mean not more than 0.2 lower -> include the four sets, else
leave them out). This file is that "leave them out" registry; everything else is the live registry, unchanged.
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_norecog.py."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry.py")
_s = importlib.util.spec_from_file_location("stage1_registry_live", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
RECOG = ("ext/geode_obj", "ext/geode_country", "ext/osv5m_country", "ext/uco3d_obj")
REGISTRY = tuple(dataclasses.replace(s, enabled=False) if s.name in RECOG else s for s in _m.REGISTRY)
LEGACY_REGISTRY = tuple(dataclasses.replace(s, enabled=False) if s.name in RECOG else s for s in _m.LEGACY_REGISTRY)
