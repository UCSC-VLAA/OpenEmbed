#!/usr/bin/env python3
"""``tools/measure_lengths.py`` with mined side-cars joined, for the geometry refresh after a registry switch
to ``neg_primary="mined"``.

    PYTHONPATH=src python3 -m openembed.mining.measure_with_sidecars --datasets mmeb/OK-VQA ... \\
        --merge-json wemm_length_measurements.json --json wemm_length_measurements.json \\
        --markdown wemm_length_tables.md [--mined-root gs://.../v2data/mined]

``measure_lengths.measure_rows`` builds its own ``SampleProcessor`` and calls ``process(spec, rec)`` without a
side-car entry, so a ``mined`` dataset would be measured with its fallback negatives only (k=1 instead of
k=7) and the geometry would be under-sized. This wrapper does not edit the tool: it substitutes, for the
duration of the run, a ``SampleProcessor`` subclass whose ``process`` joins the record's side-car entry
(loaded once per dataset from the mined root through ``openembed.mining.sidecar``). Everything else
(sampling, bootstrap, tables, merge, geometry config) is the tool's own code.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import processor as PR  # noqa: E402
from openembed.mining import sidecar as SC  # noqa: E402
from openembed.tools import measure_lengths as M  # noqa: E402

_CACHE: dict[str, object] = {}


def _sidecar_for(dataset_id: str):
    if dataset_id not in _CACHE:
        try:
            _CACHE[dataset_id], _ = SC.load_sidecar(dataset_id)
        except FileNotFoundError:
            _CACHE[dataset_id] = None
    return _CACHE[dataset_id]


class _JoinedProcessor(PR.SampleProcessor):
    def process(self, spec, rec, *, mined=None, resolver=None):
        if mined is None and "mined" in (spec.neg_primary, spec.neg_fallback):
            side = _sidecar_for(spec.name)
            if side is None:
                raise RuntimeError(f"{spec.name}: neg source 'mined' but no side-car at {SC.dataset_dir(spec.name)}")
            mined = side.get(rec.record_key)
        return super().process(spec, rec, mined=mined, resolver=resolver)


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--mined-root" in argv:
        i = argv.index("--mined-root")
        os.environ["OPENEMBED_MINED_ROOT"] = argv[i + 1]
        del argv[i:i + 2]
    M.SampleProcessor = _JoinedProcessor          # the tool builds its processors from this module attribute
    return M.main(argv)


if __name__ == "__main__":
    sys.exit(main())
