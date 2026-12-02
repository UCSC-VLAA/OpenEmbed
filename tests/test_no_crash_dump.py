"""trainer.no_crash_dump: a trainer killed by a fatal signal must not be written to disk."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import trainer as TW  # noqa: E402


def run(code: str, **env) -> str:
    e = dict(os.environ, PYTHONPATH=os.path.join(REPO, "src"), **env)
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, env=e, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    return r.stdout.strip()


def test_switch_off_changes_nothing():
    assert TW.no_crash_dump(enabled=False) == {"enabled": False, "rlimit_core": None, "dumpable": None}
    out = run("""
        import resource
        from openembed import trainer as TW
        before = resource.getrlimit(resource.RLIMIT_CORE)
        print(TW.no_crash_dump(), resource.getrlimit(resource.RLIMIT_CORE) == before)
    """, OPENEMBED_NO_CORE_DUMP="0")
    assert out == "{'enabled': False, 'rlimit_core': None, 'dumpable': None} True"


def test_default_sets_the_core_limit_to_zero():
    out = run("""
        import resource
        from openembed import trainer as TW
        r = TW.no_crash_dump()
        print(r["enabled"], r["rlimit_core"], resource.getrlimit(resource.RLIMIT_CORE)[0])
    """)
    assert out == "True 0 0"


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="prctl(PR_SET_DUMPABLE) is Linux only")
def test_linux_process_is_not_dumpable_and_a_spawned_child_is_again():
    out = run("""
        import ctypes, subprocess, sys
        from openembed import trainer as TW
        libc = ctypes.CDLL(None)
        before = libc.prctl(TW.PR_GET_DUMPABLE, 0, 0, 0, 0)
        r = TW.no_crash_dump()
        after = libc.prctl(TW.PR_GET_DUMPABLE, 0, 0, 0, 0)
        child = subprocess.run([sys.executable, "-c",
                                "import ctypes; print(ctypes.CDLL(None).prctl(3, 0, 0, 0, 0))"],
                               capture_output=True, text=True).stdout.strip()
        print(before, r["dumpable"], after, child)
    """)
    assert out == "1 0 0 1"


@pytest.mark.skipif(sys.platform.startswith("linux"), reason="the other platforms have no prctl")
def test_other_platforms_leave_dumpable_alone():
    assert TW.no_crash_dump(enabled=True)["dumpable"] is None
