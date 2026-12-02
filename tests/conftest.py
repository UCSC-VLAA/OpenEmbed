"""pytest setup for tests/: put src/ on the import path, so `python -m pytest tests/` works without PYTHONPATH.

Most test modules add src/ themselves; the builder tests (test_ood_twins.py, test_visdoc_xling.py) import
the package directly and failed to import without PYTHONPATH=src (2026-11-12, found by the release test run).
"""
import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
