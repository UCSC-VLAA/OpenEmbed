"""CPU tests for the WeMM registry (src/openembed/registry.py), the Stage-1 registry config
(configs/openembed/stage1_registry.py) and the pure-Python TFRecord reader
(src/openembed/tools/tfrecord_peek.py). No TensorFlow, no network.

    /opt/anaconda3/bin/python3 -m pytest -q tests/test_registry.py
"""
import dataclasses
import os
import random
import struct
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(REPO, "src")
REGISTRY_PATH = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
sys.path.insert(0, SRC)

from openembed import registry as R  # noqa: E402
from openembed.registry import DatasetSpec, RegistryError  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

MMEB_IMAGE_TASKS = (
    "ImageNet-1K", "ImageNet-A", "ImageNet-R", "ObjectNet", "Country211", "N24News",
    "HatefulMemes", "VOC2007", "SUN397", "Place365",
    "OK-VQA", "A-OKVQA", "DocVQA", "InfographicsVQA", "ChartQA", "Visual7W", "ScienceQA",
    "VizWiz", "GQA", "TextVQA",
    "VisDial", "CIRR", "VisualNews_t2i", "VisualNews_i2t", "MSCOCO_t2i", "MSCOCO_i2t",
    "NIGHTS", "WebQA", "FashionIQ", "Wiki-SS-NQ", "OVEN", "EDIS",
    "MSCOCO", "RefCOCO", "RefCOCO-Matching", "Visual7W-Pointing",
)


@pytest.fixture(scope="module")
def cfg():
    return R.load_registry_module(REGISTRY_PATH)


@pytest.fixture(scope="module")
def loaded():
    return R.load_registry(REGISTRY_PATH)


def _validate_full(registry, instructions, cfg):
    R.validate(registry, instructions, cfg.EVAL_QRY_INST,
               instruction_eval_tasks=cfg.INSTRUCTION_EVAL_TASKS,
               eval_tgt_inst=cfg.EVAL_TGT_INST_RAW,
               target_instruction_eval_tasks=cfg.TARGET_INSTRUCTION_EVAL_TASKS)


# =========================================================================== registry load
def test_registry_loads_and_validates(loaded, cfg):
    registry, instructions = loaded
    assert isinstance(registry, tuple) and len(registry) > 50
    assert all(isinstance(s, DatasetSpec) for s in registry)
    assert instructions == cfg.INSTRUCTIONS
    _validate_full(registry, instructions, cfg)
    # the default relative path resolves from the repo root regardless of cwd
    reg2, ins2 = R.load_registry()
    assert R.registry_hash(reg2, ins2) == R.registry_hash(registry, instructions)


def test_eval_instruction_table_covers_all_36_tasks(cfg):
    assert set(cfg.EVAL_QRY_INST) == set(MMEB_IMAGE_TASKS)
    assert set(cfg.EVAL_TGT_INST) == set(MMEB_IMAGE_TASKS)
    listed = [t for tasks in cfg.INSTRUCTION_EVAL_TASKS.values() for t in tasks]
    assert sorted(listed) == sorted(MMEB_IMAGE_TASKS)          # every task exactly once
    for s in cfg.EVAL_QRY_INST.values():
        assert s == s.strip() and "<|image_1|>" not in s
    # spot checks that pin known quirks of the eval strings
    assert cfg.EVAL_QRY_INST["MSCOCO"] == "Crop the image to to isolate the object labeled as"
    assert cfg.EVAL_QRY_INST["RefCOCO"].endswith("expressions.")
    assert cfg.EVAL_QRY_INST["RefCOCO-Matching"].endswith("expressions:")


def test_eval_twins_use_exact_eval_strings(loaded, cfg):
    registry, instructions = loaded
    twins = [s for s in registry if s.eval_twin]
    assert len(twins) >= 20
    for s in twins:
        assert instructions[s.instruction_key] == cfg.EVAL_QRY_INST[s.eval_twin], s.name
        assert s.epochs_cap == cfg.EVAL_TWIN_EPOCHS_CAP, s.name


def test_validate_rejects_bad_registries(loaded, cfg):
    registry, instructions = loaded
    # the layout / adapter rules are exercised on the legacy specs (the canonical-tree switch turns built
    # datasets into v2native, which has no layout to get wrong)
    registry = tuple(getattr(cfg, "LEGACY_REGISTRY", registry))
    _validate_full(registry, instructions, cfg)
    by_name = {s.name: i for i, s in enumerate(registry)}

    def with_spec(name, **changes):
        reg = list(registry)
        reg[by_name[name]] = dataclasses.replace(reg[by_name[name]], **changes)
        return tuple(reg)

    # eval instruction differs by one character (the harness compares nothing, we must)
    bad_ins = dict(instructions, **{"I-VQA": "Represent the given image with the following question"})
    with pytest.raises(RegistryError, match="eval qry_inst"):
        _validate_full(registry, bad_ins, cfg)
    # whitespace the harness would strip
    with pytest.raises(RegistryError, match="whitespace"):
        _validate_full(registry, dict(instructions, **{"N-NLI": instructions["N-NLI"] + " "}), cfg)
    # reversed t2i rows cannot be read as img_anchor
    with pytest.raises(RegistryError, match="cannot emit"):
        _validate_full(with_spec("mmeb/MSCOCO_t2i", layout="img_anchor"), instructions, cfg)
    # img_anchor t>i is only legal as an explicit flip
    with pytest.raises(RegistryError, match="_flip"):
        _validate_full(with_spec("doc/docvqa_q2page", task_subtype="q2page"), instructions, cfg)
    # layout on a non-legacy adapter
    with pytest.raises(RegistryError, match="only meaningful for legacy6"):
        _validate_full(with_spec("text/paq", layout="text_anchor"), instructions, cfg)
    # enrich family / modality mismatch
    with pytest.raises(RegistryError, match="enrich_family"):
        _validate_full(with_spec("enrich/qa_ocr", modality_sig="t>i"), instructions, cfg)
    # unknown instruction key
    with pytest.raises(RegistryError, match="missing from instructions"):
        _validate_full(with_spec("text/allnli", instruction_key="N-NOPE"), instructions, cfg)
    # enabled datasets need a positive share
    with pytest.raises(RegistryError, match="target_share > 0"):
        _validate_full(with_spec("text/allnli", target_share=0.0), instructions, cfg)
    # negatives declared without a count
    with pytest.raises(RegistryError, match="neg_primary"):
        _validate_full(with_spec("text/allnli", k_train_text=0), instructions, cfg)
    # duplicate names
    with pytest.raises(RegistryError, match="duplicate name"):
        _validate_full(registry + (registry[0],), instructions, cfg)
    # source filters must parse
    with pytest.raises(RegistryError, match="filter"):
        _validate_full(with_spec("text/paq", sources=("gs://b/x/*.tfrecord#lang=en",)), instructions, cfg)
    # unanchored strip regex
    with pytest.raises(RegistryError, match="end-anchored"):
        _validate_full(with_spec("ext/cauldron_vqav2", suffix_strip_regex=r"\n[^\n]*"), instructions, cfg)


# =========================================================================== target instructions
GOLDEN_PATH = os.path.join(REPO, "tests", "fixtures", "wemm_prompt_goldens.json")


def _golden_candidates():
    import json
    with open(GOLDEN_PATH) as fh:
        samples = json.load(fh)["samples"]
    return [s for s in samples if s["kind"] == "mmeb" and s["side"] == "cand"]


def test_eval_tgt_inst_raw_matches_goldens_and_stripped_table(cfg):
    raw = {}
    for s in _golden_candidates():
        raw.setdefault(s["task"], set()).add(s["raw"]["tgt_inst"])
    assert set(raw) == set(MMEB_IMAGE_TASKS)
    assert {t: v.pop() for t, v in raw.items()} == cfg.EVAL_TGT_INST_RAW
    for task, r in cfg.EVAL_TGT_INST_RAW.items():
        assert r.replace("<|image_1|>", "").strip() == cfg.EVAL_TGT_INST[task], task
    image_tasks = [t for t, r in cfg.EVAL_TGT_INST_RAW.items() if r]
    listed = [t for tasks in cfg.TARGET_INSTRUCTION_EVAL_TASKS.values() for t in tasks]
    assert sorted(listed) == sorted(image_tasks) and len(image_tasks) == 14   # each exactly once


def test_target_instructions_reproduce_golden_candidate_text(cfg):
    """Registry target instruction + WeMM's candidate builder == the golden eval candidate text,
    including RefCOCO-Matching's double space before the expression."""
    sys.path.insert(0, SRC)
    from openembed import prompt_format as pf
    task_key = {t: k for k, ts in cfg.TARGET_INSTRUCTION_EVAL_TASKS.items() for t in ts}
    n = 0
    for s in _golden_candidates():
        if s["parser"] not in ("image_t2i", "image_i2i_vg"):
            continue
        raw = s["raw"]
        inst = cfg.INSTRUCTIONS[task_key[s["task"]]]
        golden = "".join(it["text"] for it in s["conv"][0]["content"] if it["type"] == "text")
        got = pf.build_candidate_text(s["parser"], raw["tgt_text"], inst, s["task"], raw["row_first_tgt_text"])
        assert got == golden, (s["id"], got, golden)
        n += 1
    assert n == 28                                    # 14 tasks x 2 golden candidates
    assert cfg.INSTRUCTIONS["T-REFM"].endswith(": ")
    # the stripped eval string would NOT reproduce RefCOCO-Matching
    s = next(x for x in _golden_candidates() if x["task"] == "RefCOCO-Matching")
    stripped = pf.build_candidate_text(s["parser"], s["raw"]["tgt_text"], cfg.EVAL_TGT_INST["RefCOCO-Matching"],
                                       "RefCOCO-Matching", s["raw"]["row_first_tgt_text"])
    assert "expressions:  " not in stripped


def test_parser_target_instruction_normalization():
    raw = "<|image_1|>\nSelect the portion of the image that follows the language expressions: "
    assert R.parser_target_instruction(raw, with_text=True).endswith("expressions: ")
    assert R.parser_target_instruction(raw, with_text=False).endswith("expressions:")
    assert R.parser_target_instruction("<|image_1|>\nRepresent the given image.\n", with_text=False) == \
        "Represent the given image."
    assert R.target_has_image("t>it") and R.target_has_image("it>i") and not R.target_has_image("i>t")
    assert R.target_has_text("it>it") and not R.target_has_text("t>i")


def test_validate_target_instruction_and_geometry_rules(loaded, cfg):
    registry, instructions = loaded
    by_name = {s.name: i for i, s in enumerate(registry)}

    def with_spec(name, **changes):
        reg = list(registry)
        reg[by_name[name]] = dataclasses.replace(reg[by_name[name]], **changes)
        return tuple(reg)

    enabled_image_targets = [s for s in registry if s.enabled and R.target_has_image(s.modality_sig)]
    assert enabled_image_targets and all(s.target_instruction_key for s in enabled_image_targets)
    assert all(s.target_instruction_key is None for s in registry if not R.target_has_image(s.modality_sig))
    assert all(R.is_geometry_id(s.geometry) for s in registry if s.enabled)
    assert all(R.geometry_family(s.geometry) in R.GEOMETRY_IDS for s in registry if s.enabled)
    # image target without a target instruction
    with pytest.raises(RegistryError, match="needs a target_instruction_key"):
        _validate_full(with_spec("mmeb/MSCOCO_t2i", target_instruction_key=None), instructions, cfg)
    # text target with one
    with pytest.raises(RegistryError, match="must not have a target_instruction_key"):
        _validate_full(with_spec("mmeb/OK-VQA", target_instruction_key="T-IMG"), instructions, cfg)
    # eval twin with the wrong eval string (VisDial has no final period)
    with pytest.raises(RegistryError, match="eval tgt_inst of VisDial"):
        _validate_full(with_spec("mmeb/VisDial", target_instruction_key="T-IMG"), instructions, cfg)
    # RefCOCO-Matching without its trailing space
    stripped = dict(instructions, **{"T-REFM": instructions["T-REFM"].rstrip()})
    with pytest.raises(RegistryError, match="RefCOCO-Matching"):
        _validate_full(registry, stripped, cfg)
    # trailing whitespace is only legal for *>it target-only keys
    with pytest.raises(RegistryError, match="whitespace"):
        _validate_full(registry, dict(instructions, **{"T-IMG": instructions["T-IMG"] + " "}), cfg)
    with pytest.raises(RegistryError, match="leading whitespace"):
        _validate_full(registry, dict(instructions, **{"T-REFM": " " + instructions["T-REFM"]}), cfg)
    # a non-twin that borrows Wiki-SS-NQ's query instruction must borrow its target instruction
    with pytest.raises(RegistryError, match="borrows the query instruction"):
        _validate_full(with_spec("doc/docvqa_q2page", target_instruction_key="T-IMG"), instructions, cfg)
    # geometry: required when enabled, known id, compatible with the signature
    with pytest.raises(RegistryError, match="needs a geometry"):
        _validate_full(with_spec("text/paq", geometry=None), instructions, cfg)
    with pytest.raises(RegistryError, match="not in"):
        _validate_full(with_spec("text/paq", geometry="g_nope"), instructions, cfg)
    with pytest.raises(RegistryError, match="cannot host"):
        _validate_full(with_spec("text/paq", geometry="it2t"), instructions, cfg)
    with pytest.raises(RegistryError, match="shuffle_buffer"):
        _validate_full(with_spec("text/paq", shuffle_buffer=-1), instructions, cfg)
    # disabled specs may omit a geometry
    disabled = next(s.name for s in registry if not s.enabled)
    _validate_full(with_spec(disabled, geometry=None), instructions, cfg)


# =========================================================================== hashing
_HASH_SNIPPET = (
    "import sys; sys.path.insert(0, {src!r});"
    "from openembed.registry import load_registry, registry_hash;"
    "r, i = load_registry({path!r}); print(registry_hash(r, i))"
)


def test_doc_chart_geometry_membership_is_derived_from_task_subtype(loaded, cfg):
    """2026-09-15: document / chart datasets (1280-token images) = the *_doc geometries. Membership
    comes from task_subtype only (knowledge_doc also holds WebQA's Wikipedia photos), and a doc/chart spec that
    asks for another geometry is refused at config load."""
    registry, _ = loaded
    by_name = {s.name: s for s in registry}
    # a bin tier (registry.TIER_SEP, 2026-09-23) keeps its family's budget: classify by the family
    doc = {s.name for s in registry if s.geometry and R.geometry_family(s.geometry).endswith("_doc")}
    assert doc == {s.name for s in registry if s.task_subtype in cfg.DOC_CHART_SUBTYPES} - set(cfg.DOC_CHART_EXCEPTIONS)
    assert {s.name for s in registry if s.enabled and s.name in doc} == {
        "mmeb/DocVQA", "mmeb/InfographicsVQA", "ext/docmatix",
        "doc/docvqa_q2page", "doc/docbank_spans", "doc/docbank_pages", "doc/colpali_train",
        "mmeb/Wiki-SS-NQ"}                                # page screenshots (q2page), enabled 2026-09-28
    # explicit, documented exceptions (2026-09-15): natively small chart images stay at 1024
    assert cfg.DOC_CHART_EXCEPTIONS == {
        "mmeb/ChartQA": "images never exceed 1024 tokens in measurements; moved for compute",
        "ext/cauldron_dvqa": "images never exceed 1024 tokens in measurements; moved for compute"}
    for name in cfg.DOC_CHART_EXCEPTIONS:
        # The point is that they are NOT on a *_doc geometry (they stay at the 1024 budget). WHICH length tier
        # of it2t they land in is SMALL_TIER's (2026-09-20) and BIN_TIER's (2026-09-23) business, so strip both.
        assert by_name[name].task_subtype in cfg.DOC_CHART_SUBTYPES
        assert R.geometry_family(by_name[name].geometry).removesuffix("_s") == "it2t", by_name[name].geometry
    # ext/lov_tqa: MCQ distractors are text negatives (2026-09-15); the canonical-tree build stores them
    # as RecordV2 neg_texts (adapter v2native), the legacy spec reads the raw neg_text field
    lov = by_name["ext/lov_tqa"]
    assert (lov.neg_primary, lov.k_train_text) == ("neg_texts" if lov.adapter == "v2native" else "neg_text", 3)
    for name in ("mmeb/WebQA", "mmeb/TextVQA", "ext/cauldron_st_vqa", "ext/lov_tqa", "mmeb/ScienceQA",
                 "enrich/qa_ocr", "gen/ocr_count_spatial", "ext/llavanext_vqa"):
        assert name not in doc, name
    with pytest.raises(ValueError, match="needs a \\*_doc geometry"):
        cfg._legacy("x/chart", "qa", "qa", "chart_vqa", "it>t", "img_anchor", ("gs://b/x/*.tfrecord",), "I-VQA",
                    geometry="it2t")


def test_registry_hash_is_stable_across_runs_and_hash_seeds(loaded):
    registry, instructions = loaded
    here = R.registry_hash(registry, instructions)
    assert len(here) == 64 and here == R.registry_hash(registry, instructions)
    code = _HASH_SNIPPET.format(src=SRC, path=REGISTRY_PATH)
    seen = set()
    for seed in ("0", "1", "987654321"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                             text=True, check=True, cwd="/")
        seen.add(out.stdout.strip())
    assert seen == {here}


def test_registry_hash_changes_with_any_instruction_or_spec(loaded):
    registry, instructions = loaded
    base = R.registry_hash(registry, instructions)
    # insertion order of the instruction table does not matter
    assert R.registry_hash(registry, dict(reversed(list(instructions.items())))) == base
    hashes = {base}
    for key in instructions:
        changed = dict(instructions, **{key: instructions[key] + "!"})
        h = R.registry_hash(registry, changed)
        assert h != base, key
        hashes.add(h)
    assert len(hashes) == len(instructions) + 1
    # spec edits, including disabled datasets and order, move the hash too
    reg = list(registry)
    reg[0] = dataclasses.replace(reg[0], target_share=reg[0].target_share + 0.01)
    assert R.registry_hash(tuple(reg), instructions) != base
    disabled = next(i for i, s in enumerate(registry) if not s.enabled)
    reg = list(registry)
    reg[disabled] = dataclasses.replace(reg[disabled], notes=reg[disabled].notes + ".")
    assert R.registry_hash(tuple(reg), instructions) != base
    assert R.registry_hash(tuple(reversed(registry)), instructions) != base
    # int vs float spelling of the same number does not
    reg = list(registry)
    reg[0] = dataclasses.replace(reg[0], epochs_cap=int(reg[0].epochs_cap))
    assert R.registry_hash(tuple(reg), instructions) == base


# =========================================================================== shares
def _mk(name, category, share, rows, cap=6.0, enabled=True):
    return DatasetSpec(name=name, category=category, wemm_type="qa", task_subtype="t",
                       modality_sig="it>t", adapter="legacy6", layout="img_anchor",
                       sources=(f"gs://bucket/{name}/*.tfrecord",), enrich_family=None,
                       instruction_key="K", rows=rows, target_share=share, epochs_cap=cap,
                       enabled=enabled)


def test_capped_shares_real_registry_sums_to_one_and_respects_caps(loaded):
    registry, _ = loaded
    budget = 20_000_000
    shares = R.capped_shares(registry, budget)
    enabled = [s for s in registry if s.enabled]
    assert list(shares) == [s.name for s in enabled]
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    for s in enabled:
        assert shares[s.name] > 0
        assert shares[s.name] <= s.epochs_cap * s.rows / budget + 1e-12, s.name
    epochs = R.implied_epochs(registry, shares, budget)
    assert max(epochs.values()) <= 6.0 + 1e-9
    assert epochs["mmeb/ScienceQA"] == pytest.approx(6.0)        # 6,218 rows: cap binds
    cats = R.category_shares(registry)
    assert sum(cats.values()) == pytest.approx(1.0) and set(cats) == set(R.CATEGORIES)


def test_capped_shares_redistributes_within_category_first():
    budget = 1000
    reg = (
        _mk("qa/a1", "qa", 40, rows=10),        # cap 6*10/1000 = 0.06
        _mk("qa/a2", "qa", 10, rows=10**6),
        _mk("qa/a3", "qa", 30, rows=10**6),
        _mk("t2t/b1", "t2t", 20, rows=10**6),
    )
    sh = R.capped_shares(reg, budget)
    assert sh["qa/a1"] == pytest.approx(0.06)
    # the 0.34 excess goes only to qa, split 1:3 by the receivers' shares
    assert sh["qa/a2"] == pytest.approx(0.10 + 0.34 * 0.25)
    assert sh["qa/a3"] == pytest.approx(0.30 + 0.34 * 0.75)
    assert sh["t2t/b1"] == pytest.approx(0.20)
    assert sum(sh.values()) == pytest.approx(1.0)


def test_capped_shares_goes_global_when_category_is_exhausted():
    reg = (
        _mk("qa/a1", "qa", 50, rows=10),        # only qa dataset, capped at 0.06
        _mk("t2t/b1", "t2t", 30, rows=10**6),
        _mk("classification/c1", "classification", 20, rows=10**6),
        _mk("grounding/d1", "grounding", 99, rows=10**6, enabled=False),
    )
    sh = R.capped_shares(reg, 1000)
    assert set(sh) == {"qa/a1", "t2t/b1", "classification/c1"}
    assert sh["qa/a1"] == pytest.approx(0.06)
    assert sh["t2t/b1"] == pytest.approx(0.30 + 0.44 * 0.6)
    assert sh["classification/c1"] == pytest.approx(0.20 + 0.44 * 0.4)
    assert sum(sh.values()) == pytest.approx(1.0)


def test_capped_shares_cascades_until_stable():
    reg = (
        _mk("qa/a1", "qa", 40, rows=10),        # cap 0.06
        _mk("qa/a2", "qa", 10, rows=50),        # cap 0.30; receives qa excess, then caps
        _mk("t2t/b1", "t2t", 50, rows=10**6),
    )
    sh = R.capped_shares(reg, 1000)
    assert sh == pytest.approx({"qa/a1": 0.06, "qa/a2": 0.30, "t2t/b1": 0.64})


def test_capped_shares_raises_when_infeasible():
    reg = (_mk("qa/a1", "qa", 50, rows=10), _mk("t2t/b1", "t2t", 50, rows=10))
    with pytest.raises(RegistryError, match="infeasible"):
        R.capped_shares(reg, 1000)
    with pytest.raises(RegistryError):
        R.capped_shares(reg, 0)


_SHARES_SNIPPET = (
    "import sys; sys.path.insert(0, {src!r}); import importlib.util as u;"
    "from openembed.registry import load_registry;"
    "from openembed.run_plan_inputs import parse_share_multipliers, training_shares;"
    "s = u.spec_from_file_location('r', {path!r}); m = u.module_from_spec(s); s.loader.exec_module(m);"
    "r, _ = load_registry({path!r});"
    "sh, held = training_shares(r, float(m.TRAIN_PAIRS), parse_share_multipliers({mult!r}));"
    "print(hash('wemm-probe')); print(len(held), repr(sorted(sh.items())))"
)


def test_capped_shares_are_the_same_floats_under_every_hash_seed():
    """2026-10-18: the docs_hn stage-1 shares (its TRAIN_PAIRS with the epoch caps and the S1 chain's multipliers, as
    trainer computes them for the loader) are the same floats in fresh interpreters with other string-hash seeds.
    capped_shares' drift absorb used to sum the capped shares over a set, and about one seed in ten gave shares 1-3
    ulps apart (another shares_digest, so the process refused to resume a checkpoint written by another): under
    Python 3.11 the seeds 12, 13 and 25 among them, under 3.9 and 3.10 (another string hash) 5, 24 and 41. Python
    3.12's sum() is compensated, and there no seed changed these floats."""
    path = os.path.join(REPO, "configs", "openembed", "stage1_registry_docs_hn.py")
    code = _SHARES_SNIPPET.format(src=SRC, path=path, mult="edit/:0.1,enrich/:1e-6,gen/:1e-6")
    seeds = ("0", "5", "12", "13", "24", "25", "41", "987654321")
    probes, seen = set(), set()
    for seed in seeds:
        env = dict(os.environ, PYTHONHASHSEED=seed)
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True,
                             text=True, check=True, cwd="/")
        probe, shares = out.stdout.strip().split("\n")
        probes.add(probe)
        seen.add(shares)
    assert len(probes) == len(seeds)                                # every seed took effect
    assert len(seen) == 1, sorted(s[:200] for s in seen)
    assert next(iter(seen)).split(" ", 1)[0] != "0"                 # the caps bind: the drift absorb runs


# =========================================================================== tfrecord_peek
# First record of data/text_pairs_data/all-nli/part-00000.tfrecord, written by TensorFlow's
# own TFRecordWriter (length, masked CRCs and payload exactly as stored on GCS).
TF_WRITTEN_FRAME = bytes.fromhex(
    "c800000000000000fdaa90780ac5010a3d0a086e65675f7465787412310a2f0a2d4120706572736f6e20697320617420"
    "612064696e65722c206f72646572696e6720616e206f6d656c657474652e0a2d0a047465787412250a230a2141207065"
    "72736f6e206973206f7574646f6f72732c206f6e206120686f7273652e0a0b0a036a706712040a020a000a480a0a7175"
    "6572795f74657874123a0a380a364120706572736f6e206f6e206120686f727365206a756d7073206f76657220612062"
    "726f6b656e20646f776e20616972706c616e652e5503bd4f"
)


def test_crc32c_known_vectors_and_block_path():
    # RFC 3720 B.4 + the classic check value
    assert tp.crc32c(b"") == 0
    assert tp.crc32c(b"123456789") == 0xE3069283
    assert tp.crc32c(bytes(32)) == 0x8A9136AA
    assert tp.crc32c(b"\xff" * 32) == 0x62A8AB43
    assert tp.crc32c(bytes(range(32))) == 0x46DD794E
    assert tp.crc32c(bytes(range(31, -1, -1))) == 0x113FDB5C
    rng = random.Random(7)
    for n in (tp._NUMPY_MIN, tp._NUMPY_MIN + 4095, 3 * tp._NUMPY_MIN + 17):
        buf = bytes(rng.getrandbits(8) for _ in range(n))
        slow = tp._crc_update(0xFFFFFFFF, buf) ^ 0xFFFFFFFF
        assert tp.crc32c(buf) == slow, n


def test_reads_tensorflow_written_record(tmp_path):
    path = tmp_path / "tf.tfrecord"
    path.write_bytes(TF_WRITTEN_FRAME * 3)
    with tp.RecordSource(str(path)) as stream:
        payloads = list(tp.iter_tfrecord(stream, verify="full"))
    assert len(payloads) == 3
    ex = tp.parse_example(payloads[0])
    assert ex == {
        "jpg": ("bytes", [b""]),
        "neg_text": ("bytes", [b"A person is at a diner, ordering an omelette."]),
        "query_text": ("bytes", [b"A person on a horse jumps over a broken down airplane."]),
        "text": ("bytes", [b"A person is outdoors, on a horse."]),
    }
    # TF wrote the map in insertion order, and parse_example keeps file order, so our
    # encoder reproduces TF's serialization byte for byte when not sorting
    assert list(ex) == ["neg_text", "text", "jpg", "query_text"]
    assert tp.encode_example(ex, sort_keys=False) == payloads[0]
    assert tp.encode_example(ex) != payloads[0]
    assert tp.parse_example(tp.encode_example(ex)) == ex
    assert tp.frame_record(payloads[0]) == TF_WRITTEN_FRAME


def test_hand_built_example_bytes():
    golden = b"\n\x0c\n\n\n\x01a\x12\x05\x1a\x03\n\x01\x01"    # {"a": int64_list [1]}, packed
    assert tp.parse_example(golden) == {"a": ("int64", [1])}
    assert tp.encode_example({"a": ("int64", [1])}) == golden


def _unpacked_feature(kind, values):
    """Independent hand-rolled unpacked encoding (does not use tfrecord_peek's encoder)."""
    def varint(n):
        n &= (1 << 64) - 1
        out = bytearray()
        while True:
            b, n = n & 0x7F, n >> 7
            out.append(b | (0x80 if n else 0))
            if not n:
                return bytes(out)

    def ld(field, payload):
        return varint(field << 3 | 2) + varint(len(payload)) + payload

    if kind == "float":
        body = b"".join(b"\x0d" + struct.pack("<f", v) for v in values)      # field 1, wire 5
        return ld(2, body)
    if kind == "int64":
        body = b"".join(b"\x08" + varint(v) for v in values)                 # field 1, wire 0
        return ld(3, body)
    raise ValueError(kind)


def test_tfrecord_roundtrip_packed_and_unpacked(tmp_path):
    jpeg = b"\xff\xd8\xff\xe0" + bytes(range(256)) * 40
    floats = [0.0, -1.5, 3.25, 1e-8, 123456.789, float("inf")]
    ints = [0, 1, -1, 300, 2**31, -(2**31), 2**63 - 1, -(2**63)]
    feats = {
        "jpg": ("bytes", [jpeg]),
        "multi": ("bytes", [b"", "héllo 世界".encode(), b"a\x1fb\x1fc"]),
        "scores": ("float", floats),
        "ids": ("int64", ints),
        "empty_f": ("float", []),
        "empty_i": ("int64", []),
    }
    packed = tp.encode_example(feats, packed=True)
    unpacked = tp.encode_example(feats, packed=False)
    assert packed != unpacked
    # an Example assembled by hand with unpacked lists
    entries = b""
    for name, kind, vals in (("f", "float", floats), ("i", "int64", ints)):
        body = b"\x0a" + bytes([len(name)]) + name.encode()
        fe = _unpacked_feature(kind, vals)
        body += b"\x12" + tp._enc_varint(len(fe)) + fe
        entries += b"\x0a" + tp._enc_varint(len(body)) + body
    hand = b"\x0a" + tp._enc_varint(len(entries)) + entries

    path = tmp_path / "synthetic.tfrecord"
    with open(path, "wb") as fh:
        for payload in (packed, unpacked, hand, packed):
            fh.write(tp.frame_record(payload))

    with tp.RecordSource(str(path)) as stream:
        records = [tp.parse_example(p) for p in tp.iter_tfrecord(stream, verify="full")]
    assert len(records) == 4
    want_floats = np.asarray(floats, dtype=np.float32).tolist()
    for ex in (records[0], records[1], records[3]):
        assert ex["jpg"] == ("bytes", [jpeg])
        assert ex["multi"] == ("bytes", feats["multi"][1])
        assert ex["scores"] == ("float", want_floats)
        assert ex["ids"] == ("int64", ints)
        assert ex["empty_f"] == ("float", []) and ex["empty_i"] == ("int64", [])
    assert records[2] == {"f": ("float", want_floats), "i": ("int64", ints)}
    assert tp.image_kind(jpeg) == "jpeg"

    with open(path, "rb") as fh:
        assert tp.count_tfrecords(fh, verify="length") == 4
    with open(path, "rb") as fh:
        assert tp.count_tfrecords(fh, verify="full") == 4
    assert len(tp.read_examples(str(path), n=2)) == 2


def test_corruption_and_truncation_are_detected(tmp_path):
    frame = tp.frame_record(tp.encode_example({"t": ("bytes", [b"payload bytes"])}))
    bad = bytearray(frame)
    bad[20] ^= 0x01                                   # inside the payload
    path = tmp_path / "bad.tfrecord"
    path.write_bytes(bytes(bad))
    with open(path, "rb") as fh, pytest.raises(tp.TFRecordError, match="data CRC"):
        list(tp.iter_tfrecord(fh, verify="full"))
    with open(path, "rb") as fh:                      # length-only verification skips it
        assert len(list(tp.iter_tfrecord(fh, verify="length"))) == 1
    path.write_bytes(frame + frame[:-3])              # second record truncated
    with open(path, "rb") as fh, pytest.raises(tp.TFRecordError, match="truncated"):
        list(tp.iter_tfrecord(fh))
    path.write_bytes(b"not a tfrecord at all")
    with open(path, "rb") as fh, pytest.raises(tp.TFRecordError, match="length CRC"):
        list(tp.iter_tfrecord(fh))


def test_cli_peek_and_count(tmp_path, capsys, monkeypatch):
    path = tmp_path / "cli.tfrecord"
    with open(path, "wb") as fh:
        for i in range(7):
            fh.write(tp.frame_record(tp.encode_example({
                "jpg": ("bytes", [b"\xff\xd8\xff" + bytes(100)]),
                "query_text": ("bytes", [f"question {i}".encode()]),
                "teacher_scores": ("float", [-1.0] * 9),
            })))
    assert tp.main([str(path), "--n", "2", "--count"]) == 0
    out = capsys.readouterr().out
    assert "-- record 1" in out and "-- record 2" not in out
    assert "records: 7" in out and "<jpeg 103 B>" in out and '"question 0"' in out
    monkeypatch.setattr(tp, "COUNT_MAX_BYTES", 10)
    assert tp.main([str(path), "--count"]) == 2
