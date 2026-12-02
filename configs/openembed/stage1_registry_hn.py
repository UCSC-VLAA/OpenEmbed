"""stage1_registry.py as run C trained it, plus mined hard negatives for
ext/visualnews_t2i, for the hard-negative run H (2026-10-05).
Only that dataset changes: it reads the build of the same records
with two mined negative photos per row inside (ood_twins b20261005hn;
record keys equal to b20261001), uses them as explicit image negatives
(neg_primary neg_images, k_train_image 2) and moves to the geometry for rows with mined image negatives (t2i_hn).
Launch with TRAIN_REGISTRY=configs/openembed/stage1_registry_hn.py, the contamination overlay and the teacher store made for
this build (see the run's chain script)."""
import dataclasses
import importlib.util
import os

_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stage1_registry.py")
_s = importlib.util.spec_from_file_location("stage1_registry_live", _p)
_m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(_m)
globals().update({k: getattr(_m, k) for k in dir(_m) if not k.startswith("__")})
HN_DATASET = "ext/visualnews_t2i"
HN_MANIFEST = f"{_m.V2DATA}/ood_twins/b20261005hn/ext__visualnews_t2i/manifest_g0.txt"


def _hn(s):
    if s.name != HN_DATASET:
        return s
    return dataclasses.replace(s, sources=(HN_MANIFEST,), neg_primary="neg_images", k_train_image=2, geometry="t2i_hn",
                               notes=s.notes + " RUN H: the b20261005hn build (two mined negative photos per row).")


REGISTRY = tuple(_hn(s) for s in _m.REGISTRY)
LEGACY_REGISTRY = tuple(_hn(s) for s in _m.LEGACY_REGISTRY)
assert sum(s.name == HN_DATASET for s in REGISTRY) == 1
