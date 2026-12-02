"""The compile-only HBM probe with ``--fsdp 1`` (step 5 of the FSDP plan):
``src/openembed/tools/hbm_probe.py`` on 4 CPU devices, the tiny Qwen3.5 config of the train-step tests (shapes from a fresh
init), two geometries scaled to 8 rows, every leaf that can be split split (``--fsdp_min_elements 1``).

Pinned:
  * both layouts compile every case; with FSDP the program's arguments are smaller by exactly what the split takes off
    a chip (frozen tree and train state, the record's ``*_bytes`` fields from ``openembed.fsdp.plan_report``)
  * the whole-copy records carry no FSDP fields (what every probe so far wrote)
  * ``--fsdp 1`` refuses a case with the GradCache pass-1 stash
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
_SRC = os.path.join(_REPO, "src")
for _p in (_SRC, os.path.join(_REPO, "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

CASES = "t2t:1:nothing_saveable:xla_sdpa:0,it2i:2:nothing_saveable:xla_sdpa:0"


def _probe(cfg, out, cases, *extra):
    cmd = [sys.executable, os.path.join(_SRC, "openembed", "tools", "hbm_probe.py"), "--topology", "local",
           "--weights_mode", "init", "--threads", "2", "--scale_rows", "8", "--cases", cases, "--out", str(out),
           "--run_id", "probe", "--out_dir", str(out.parent / "o"), "--weights", "/nonexistent", "--hf_config", str(cfg),
           "--gdn_impl", "chunked", "--gdn_chunk_size", "4", "--attention_impl", "xla_sdpa", "--vision_attention",
           "dense", "--lora_rank", "4", "--lora_alpha", "4", "--mrl_dims", "8,32", *extra]
    env = dict(os.environ, XLA_FLAGS="--xla_force_host_platform_device_count=4", JAX_PLATFORMS="cpu")
    r = subprocess.run(cmd, cwd=_REPO, env=env, capture_output=True, text=True, timeout=1200)
    recs = [json.loads(x) for x in open(out)] if out.exists() else []
    return r.returncode, recs, r.stdout + r.stderr


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    import test_train_step as T

    d = tmp_path_factory.mktemp("probe")
    cfg = d / "config.json"
    cfg.write_text(json.dumps(T.TINY_REAL))
    return {"whole": _probe(cfg, d / "whole.jsonl", CASES),
            "fsdp": _probe(cfg, d / "fsdp.jsonl", CASES, "--fsdp", "1", "--fsdp_min_elements", "1"),
            "stash": _probe(cfg, d / "stash.jsonl", "it2i:2:nothing_saveable:xla_sdpa:-1", "--fsdp", "1"),
            "cfg": cfg}


def test_both_layouts_compile_every_case(runs):
    for name in ("whole", "fsdp"):
        rc, recs, log = runs[name]
        assert rc == 0, log[-3000:]
        assert sorted(r["geometry"] for r in recs) == ["it2i", "t2t"], log[-2000:]
        assert all(r["ok"] for r in recs), [r.get("error") for r in recs]


def test_fsdp_arguments_shrink_by_the_split(runs):
    whole = {r["geometry"]: r for r in runs["whole"][1]}
    fsdp = {r["geometry"]: r for r in runs["fsdp"][1]}
    for g, f in fsdp.items():
        w = whole[g]
        assert f["fsdp"] == 1 and f["fsdp_min_elements"] == 1
        saved = (f["frozen_bytes"] - f["frozen_chip_bytes"]) + (f["state_bytes"] - f["state_chip_bytes"])
        assert saved > 0
        # the decoder stack splits; the word embedding (most of the tiny model's frozen bytes) stays whole
        assert f["frozen_chip_bytes"] < f["frozen_bytes"] and f["state_chip_bytes"] < 0.5 * f["state_bytes"]
        drop = w["argument_size_in_bytes"] - f["argument_size_in_bytes"]
        assert abs(drop - saved) <= 0.01 * saved + 4096, (g, drop, saved)


def test_whole_records_carry_no_fsdp_fields(runs):
    for r in runs["whole"][1]:
        assert not any(k.startswith("fsdp") or k.endswith("chip_bytes") or k.endswith("chip_gib") for k in r), r.keys()


def test_fsdp_refuses_the_stash(runs):
    rc, recs, log = runs["stash"]
    assert rc != 0 and not recs
    assert "refuses the pass-1 stash" in log
