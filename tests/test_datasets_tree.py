"""Dataset tree (src/openembed/datasets_tree): layout/modes, card schema, rewrite pipeline + equivalence gate, removal
logging, manifest freezing, catalog consistency, relocation verification and the loader's card-aware gate.

Everything runs on local files (tree root, build root, contamination root and sources in tmp dirs) through the
REAL code paths: adapters, records, contamination blocklists, streams, loader.
"""
from __future__ import annotations

import collections
import dataclasses
import gzip
import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import adapters as A  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed import streams as S  # noqa: E402
from openembed.contamination import blocklist as BL  # noqa: E402
from openembed.datasets_tree import build as BD  # noqa: E402
from openembed.datasets_tree import cards as C  # noqa: E402
from openembed.datasets_tree import gcs as G  # noqa: E402
from openembed.datasets_tree import hashes as H  # noqa: E402
from openembed.datasets_tree import layout as L  # noqa: E402
from openembed.registry import load_registry_module  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

MOD = load_registry_module(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
INST = dict(MOD.INSTRUCTIONS)
LEGACY = tuple(getattr(MOD, "LEGACY_REGISTRY", MOD.REGISTRY))     # pre-tree specs: legacy raw fixtures need these


def _img(seed: int, w: int = 40, h: int = 32) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


IMAGES = [_img(i, 32 + 8 * (i % 3), 32 + 4 * (i % 4)) for i in range(30)]


def _ex(**fields) -> bytes:
    return tp.encode_example({k: ("bytes", [v.encode() if isinstance(v, str) else v]) for k, v in fields.items()})


# --------------------------------------------------------------------------- fixtures
def write_vqa_shards(d: str, n_shards: int = 3, per: int = 60) -> list[str]:
    """mmeb/OK-VQA-like legacy rows: prefix-baked questions, curated negatives, a few duplicates, one reject."""
    os.makedirs(d, exist_ok=True)
    out = []
    for j in range(n_shards):
        path = os.path.join(d, f"part-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(per):
                q, a = f"question {j}-{o}?", f"answer {(j * 7 + o) % 23}"
                if j == 1 and o < 4:                       # exact duplicates of shard 0 rows (other negatives)
                    q, a = f"question 0-{o}?", f"answer {(0 * 7 + o) % 23}"
                    img = IMAGES[o % len(IMAGES)]
                else:
                    img = IMAGES[(j * 5 + o) % len(IMAGES)]
                qt = MOD.P_VQA + q
                if j == 2 and o == 7:
                    qt = MOD.P_VQA + "   "                    # blank query after the prefix -> adapter rejects
                fh.write(tp.frame_record(_ex(jpg=img, query_text=qt, text=a,
                                             neg_text=f"wrong {j}-{o}\x1fwrong again {j}-{o}")))
        out.append(path)
    return out


def write_blocklists(root: str, dataset_id: str, shards: list[str], blocked: dict[str, list[int]]) -> str:
    bl_root = os.path.join(root, "contamination")
    d = BL.dataset_dir(dataset_id, root=bl_root)
    os.makedirs(d, exist_ok=True)
    info = {}
    for uri in shards:
        entries = []
        ords = blocked.get(uri, [])
        with open(uri, "rb") as fh:
            for o, p in enumerate(tp.iter_tfrecord(fh)):
                if o in ords:
                    entries.append(BL.make_entry(o, BL.record_content_hash(p), "OK-VQA", "dhash", 3,
                                                 rule="same_type_image"))
        fname = BL.shard_file_name(uri)
        with open(os.path.join(d, fname), "w") as fh:
            fh.write(BL.encode_lines(entries))
        info[uri] = {"file": fname, "records": 0, "blocked": len(entries)}
    with open(os.path.join(d, "_summary.json"), "w") as fh:
        json.dump({"version": BL.BLOCKLIST_VERSION, "dataset_id": dataset_id, "coverage": "full", "complete": True,
                   "shards": info}, fh)
    return bl_root


def write_snapshot(root: str, specs_src: str) -> str:
    path = os.path.join(root, "registry_snapshot.py")
    with open(path, "w") as fh:
        fh.write("import os, sys\n"
                 f"sys.path.insert(0, {os.path.join(REPO, 'src')!r})\n"
                 "from openembed.registry import DatasetSpec, load_registry_module\n"
                 f"_BASE = load_registry_module({os.path.join(REPO, 'configs', 'openembed', 'stage1_registry.py')!r})\n"
                 "INSTRUCTIONS = dict(_BASE.INSTRUCTIONS)\n"
                 "_BASE.REGISTRY = tuple(getattr(_BASE, 'LEGACY_REGISTRY', _BASE.REGISTRY))\n"
                 + specs_src)
    return path


@pytest.fixture
def vqa_env(tmp_path):
    root = str(tmp_path)
    shards = write_vqa_shards(os.path.join(root, "src", "okvqa"))
    blocked = {shards[0]: [10, 11], shards[2]: [3]}
    bl_root = write_blocklists(root, "mmeb/OK-VQA", shards, blocked)
    spec_src = ("import dataclasses\n"
                "_S = {s.name: s for s in _BASE.REGISTRY}\n"
                f"REGISTRY = (dataclasses.replace(_S['mmeb/OK-VQA'], sources=({os.path.join(root, 'src', 'okvqa', '*.tfrecord')!r},)),)\n")
    snap = write_snapshot(root, spec_src)
    args = dict(tree_root=os.path.join(root, "tree"), build_root=os.path.join(root, "build"),
                blocklist_root=bl_root, stage_root=os.path.join(root, "stage"), local_dir=os.path.join(root, "cache"))
    return {"root": root, "shards": shards, "blocked": blocked, "snap": snap, **args}


def _plan(env, dataset_id="mmeb/OK-VQA", n_out=4, **kw):
    lister = BD._Lister()
    plan = BD.make_plan(dataset_id, env["snap"], env["snap"], tree_root=env["tree_root"], build_root=env["build_root"],
                        blocklist_root=env["blocklist_root"], lister=lister, n_out=n_out, **kw)
    return plan


def _build_all(env, plan, procs=2):
    BD.run_build(plan, procs=procs, stage_root=env["stage_root"], local_dir=env["local_dir"], log=lambda m: None)
    report = BD.gate(plan, procs=procs, local_dir=env["local_dir"], log=lambda m: None)
    if report["passed"]:
        BD.complete(plan, report, local_dir=env["local_dir"], log=lambda m: None)
    else:
        assert not os.path.exists(L.manifest_uri(plan["paths"]["tree_dir"]))   # nothing write-once before the gate
    return report


def _adapter_rows(spec, shards):
    out = []
    for uri in shards:
        with open(uri, "rb") as fh:
            for o, p in enumerate(tp.iter_tfrecord(fh)):
                ctx = A.AdapterContext().at(uri, o, {})
                out.extend((uri, o, r) for r in A.adapt(spec, p, instructions=INST, ctx=ctx))
    return out


# --------------------------------------------------------------------------- layout / modes
def test_modes_cover_registry_exactly():
    names = [s.name for s in MOD.REGISTRY]
    assert L.check_modes(names) == []
    counts = collections.Counter(L.mode_for(n) for n in names)
    # 2026-09-16: +3 in_place edit corpora (imgedit/picobanana/weave) and +1 rewritten (ext/lov_ai2d)
    # 2026-09-28: +8 in_place, the training splits of the held-out benchmark tasks (builders/ood_twins.py)
    # 2026-09-29: +2 in_place, mmeb/VizWiz and mmeb/Visual7W-Pointing (enabled the same day)
    # 2026-10-02: +2 in_place, ext/visualnews_t2i and ext/visualnews_i2t (the full VisualNews release, disabled)
    assert counts == {"rewritten": 45, "in_place": 94, "pool": 6, "relocated": 3, "unavailable": 4}   # 2026-10-03: + 4 recognition sets, + 3 (b20261004); 10-10: + 18 VisDoc sets; 10-12: + 8 same-document-negative variants; 10-24: + 6 synthetic ScienceQA map sets; 10-24: + 3 cross-lingual _hn_xl sets
    assert len(L.REWRITTEN_SMALL) == 41
    for n in names:
        assert n in L.META, n
    assert L.dataset_dir("mmeb/ChartQA", "qa").endswith("/datasets/qa/mmeb/ChartQA")
    assert L.dataset_dir("text/hotpotqa", "t2t").endswith("/datasets/text/text/hotpotqa")
    with pytest.raises(ValueError):
        L.dataset_dir("../x/y", "qa")


def test_write_guard_refuses_outside_prefixes():
    with pytest.raises(G.GcsError):
        G.GUARD.check("gs://openembed-release/v1/stage0/x.json")
    G.GUARD.check(L.TREE_ROOT + "/qa/mmeb/ChartQA/card.json")
    G.GUARD.check(L.V2DATA + "/datasets_tree/v1/plans/x.json")


# --------------------------------------------------------------------------- rewrite pipeline + gate
def test_rewrite_equivalence_gate_and_removal_logs(vqa_env):
    env = vqa_env
    plan = _plan(env)
    assert plan["blocklist"]["complete"] and plan["n_out"] == 4
    report = _build_all(env, plan)
    assert report["passed"], report
    spec = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    rows = _adapter_rows(spec, env["shards"])
    adapter_keys = collections.Counter(r.record_key for _, _, r in rows)
    # removals: 3 blocked raw records, 4 duplicate occurrences, 1 invalid raw record (no row)
    assert report["removed"]["removed_contamination"] == 3
    assert report["removed"]["removed_duplicates"] == 4
    assert report["adapter_rows"] == sum(adapter_keys.values()) == 3 * 60 - 1
    assert report["rows"] == report["expected_rows"] == 3 * 60 - 1 - 3 - 4
    tree = BD.build_paths("mmeb/OK-VQA", "qa", tree_root=env["tree_root"], build_root=env["build_root"])["tree_dir"]
    man = open(L.manifest_uri(tree)).read().split()
    assert len(man) == 4 and all(os.path.exists(u) for u in man)
    # new shards: every key once, equal to adapter output minus the logged removals
    new = collections.Counter()
    by_key = {}
    for u in man:
        for rec in R.iter_records(u):
            new[rec.record_key] += 1
            by_key[rec.record_key] = rec
    removed = collections.Counter()
    logs = {k: [json.loads(x) for x in open(L.removed_uri(tree, k))] for k in ("contamination", "duplicates", "invalid")}
    for x in logs["contamination"]:
        removed[x["record_key"]] += 1
    for x in logs["duplicates"]:
        removed[x["record_key"]] += 1
    assert new == adapter_keys - removed
    assert len(logs["invalid"]) == 1 and "query_text_must_be_non_blank" in logs["invalid"][0]["reason"]
    assert {(x["ordinal"]) for x in logs["contamination"]} == {10, 11, 3}
    # merged negatives: kept row of a duplicate has the dropped occurrence's negatives appended
    d = logs["duplicates"][0]
    kept = by_key[d["record_key"]]
    assert d["merged_neg_texts"] == 2 and len(kept.neg_texts) == 4
    # full field equality against the adapter (non-duplicated rows; provenance included)
    ref = {r.record_key: r for _, _, r in rows}
    dup_keys = {x["record_key"] for x in logs["duplicates"]}
    for rk, rec in by_key.items():
        if rk not in dup_keys:
            assert R.encode_example(ref[rk]) == R.encode_example(rec)
        assert rec.instruction == ""
    # v2native read-back is the identity (provenance gets the tree uri prepended)
    v2 = dataclasses.replace(spec, adapter="v2native", layout=None, legacy_prefix="", suffix_strip_regex="",
                             sources=(L.manifest_uri(tree),))
    back = []
    for u in man:
        with open(u, "rb") as fh:
            for o, p in enumerate(tp.iter_tfrecord(fh)):
                ctx = A.AdapterContext().at(u, o, {})
                back.extend(A.adapt(v2, p, instructions=INST, ctx=ctx))
    assert collections.Counter(r.record_key for r in back) == new
    assert all(r.provenance.split("|", 1)[1] == by_key[r.record_key].provenance for r in back)
    # shuffle: rows of one source shard are spread over every output shard
    spread = collections.Counter()
    for u in man:
        for rec in R.iter_records(u):
            spread[(u, rec.provenance.split("#")[0])] += 1
    assert len(spread) == 4 * 3
    # hashes are shard-aligned with the manifest
    for u in man:
        h_uri = L.hashes_uri("mmeb/OK-VQA", u, root=env["tree_root"])
        lines = list(H.decode_lines(open(h_uri, "rb").read()))
        assert [ln["rk"] for ln in lines] == [rec.record_key for rec in R.iter_records(u)]


def test_gate_detects_a_corrupted_shard(vqa_env):
    env = vqa_env
    plan = _plan(env)
    report = _build_all(env, plan)
    assert report["passed"]
    tree = plan["paths"]["tree_dir"]
    man = open(L.manifest_uri(tree)).read().split()
    # rewrite one shard with a record whose negatives were tampered (keys stay valid)
    recs = list(R.iter_records(man[0]))
    recs[0].neg_texts = recs[0].neg_texts[:1]
    os.remove(man[0])
    with R.TFRecordShardWriter(man[0]) as w:
        for r in recs:
            w.write(r)
    samples = {r.record_key: None for r in recs}
    per_shard, exp = BD.expected_keys(plan, BD.load_state(plan))
    res = BD.verify_shard(plan, 0, per_shard[0], {r.record_key: exp["occ"][r.record_key] for r in recs},
                          local_dir=env["local_dir"], write_hashes=False)
    assert res["field_mismatches"] >= 1 and res["keys_equal"]
    # drop a record -> key set differs
    os.remove(man[0])
    with R.TFRecordShardWriter(man[0]) as w:
        for r in recs[1:]:
            w.write(r)
    res = BD.verify_shard(plan, 0, per_shard[0], {}, local_dir=env["local_dir"], write_hashes=False)
    assert not res["keys_equal"]
    del samples


def test_build_resumes_without_rewriting(vqa_env):
    env = vqa_env
    plan = _plan(env)
    BD.run_build(plan, procs=2, stage_root=env["stage_root"], local_dir=env["local_dir"], log=lambda m: None)
    first = {k: os.path.getmtime(u) for k, u in enumerate(open(L.manifest_uri(plan["paths"]["tree_dir"])).read().split())} \
        if os.path.exists(L.manifest_uri(plan["paths"]["tree_dir"])) else None
    logs = []
    BD.run_build(plan, procs=2, stage_root=env["stage_root"], local_dir=env["local_dir"], log=logs.append)
    assert any("already built" in m for m in logs)
    del first


def test_stage_b_merge_skips_scored_negatives():
    a = R.RecordV2(target_text="x", neg_texts=["a"], neg_scores=[0.1])
    b = R.RecordV2(target_text="x", neg_texts=["b"], neg_scores=[0.2])
    assert BD.merge_negatives(a, [b]) == [(0, 0)] and a.neg_texts == ["a"]
    a = R.RecordV2(target_text="x", neg_texts=["a"])
    b = R.RecordV2(target_text="x", neg_texts=["A ", "x", "b"])
    assert BD.merge_negatives(a, [b]) == [(1, 0)] and a.neg_texts == ["a", "b"]


def test_shard_routing_is_deterministic_and_uniform():
    ks = [R.content_key(str(i).encode()) for i in range(20000)]
    c = collections.Counter(BD.shard_of(k, 7, 16) for k in ks)
    assert len(c) == 16 and max(c.values()) < 1.15 * 20000 / 16
    assert [BD.shard_of(k, 7, 16) for k in ks[:50]] == [BD.shard_of(k, 7, 16) for k in ks[:50]]
    assert sum(BD.sampled(k, 7, 0.1) for k in ks) in range(1800, 2200)


# --------------------------------------------------------------------------- complete: card + _COMPLETE.json
def _built(env):
    plan = _plan(env)
    report = _build_all(env, plan)
    card = BD.complete(plan, report, local_dir=env["local_dir"], default_budget={"it2t": 1024}, log=lambda m: None)
    return plan, report, card


def test_complete_writes_valid_card_and_complete_json(vqa_env):
    plan, report, card = _built(vqa_env)
    tree = plan["paths"]["tree_dir"]
    on_disk = json.load(open(L.card_uri(tree)))
    assert on_disk == json.loads(json.dumps(card))
    assert C.card_problems(on_disk, instructions=INST) == []
    assert on_disk["mode"] == "rewritten" and on_disk["status"] == "ready"
    assert on_disk["contamination"]["gate"] == "applied_at_build"
    assert on_disk["physical"]["rows"] == report["rows"] == 172 and on_disk["physical"]["rows_exact"]
    removed = on_disk["cleaning"]["removed"]
    assert removed["contamination"]["rows"] == 3 and removed["contamination"]["by_eval_task"] == {"OK-VQA": 3}
    assert removed["duplicates_within"]["rows"] == 4 and removed["invalid"]["raw_records"] == 1
    assert on_disk["registry"]["instruction_key"] == "I-VQA" and "Represent the given" not in json.dumps(on_disk)
    comp = json.load(open(L.complete_uri(tree)))
    assert comp["rows"] == 172 and len(comp["files"]) == 4 and comp["gate"]["passed"]
    assert sum(f["rows"] for f in comp["files"]) == 172
    # a failed gate never writes _COMPLETE.json
    with pytest.raises(BD.BuildError):
        BD.complete(plan, dict(report, passed=False), local_dir=vqa_env["local_dir"], log=lambda m: None)


def test_card_schema_rejects_instruction_strings_and_bad_modes():
    spec = {s.name: s for s in LEGACY}["mmeb/ChartQA"]
    card = C.base_card(spec, mode="in_place", status="ready", instructions=INST)
    card["physical"] = {"shards": 1, "manifest": "x"}
    card["cleaning"]["transforms"] = C.transforms_for(spec, applied="at_read_time", instructions=INST)
    card["contamination"]["gate"] = "source_blocklist"
    assert C.card_problems(card, instructions=INST, spec=spec) == []
    bad = json.loads(json.dumps(card))
    bad["registry"]["instruction_key"] = INST["I-VQA"]
    assert any("not an instruction KEY" in p for p in C.card_problems(bad, instructions=INST))
    bad = json.loads(json.dumps(card))
    bad["description"] = "rows say " + INST["I-VQA"]
    assert any("instruction string" in p for p in C.card_problems(bad, instructions=INST))
    bad = json.loads(json.dumps(card))
    bad["mode"] = "rewritten"
    bad["status"] = "ready"
    probs = C.card_problems(bad, instructions=INST)
    assert any("equivalence" in p for p in probs) and any("applied_at_build" in p for p in probs)
    assert not any(INST["I-VQA"] in t for t in card["cleaning"]["transforms"])


# --------------------------------------------------------------------------- loader gate
def _switched(spec, manifest):
    return dataclasses.replace(spec, adapter="v2native", layout=None, legacy_prefix="", suffix_strip_regex="",
                               label_map=None, group_key_field=None, sources=(manifest,))


def test_gate_build_applied_card_is_accepted_by_the_loader(vqa_env, monkeypatch):
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.datasets_tree import gate as GT
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import test_loader as TL
    plan, report, card = _built(vqa_env)
    spec0 = {s.name: s for s in load_registry_module(vqa_env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    spec = _switched(spec0, L.manifest_uri(plan["paths"]["tree_dir"]))
    bl = GT.blocklist_for(spec, read_text=G.read_text, contamination_root=vqa_env["blocklist_root"])
    assert isinstance(bl, GT.BuildAppliedBlocklist)
    bl.require_complete()
    man = open(L.manifest_uri(plan["paths"]["tree_dir"])).read().split()
    assert bl.is_blocked(man[0], 0, b"anything") is False
    with pytest.raises(BL.BlocklistError, match="not scanned"):
        bl.is_blocked(env_shard := vqa_env["shards"][0], 10)
    del env_shard
    # the loader's DEFAULT factory (blocklist_factory=None) takes the card path end to end
    monkeypatch.setattr(GT, "CONTAMINATION_ROOT", vqa_env["blocklist_root"])
    tok = pf.load_tokenizer()
    cfg = LD.LoaderConfig(seed=3, shares={"mmeb/OK-VQA": 1.0}, schedule_block=10, lookahead_steps=2,
                          interleave_cycle=2, interleave_block=4, run_id="t")
    loader = LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), cfg, tokenizer=tok, log=None)
    seen = set()
    for _ in range(12):
        b = loader.next_batch()
        assert b["meta"]["counts"]["rows_valid"] > 0
        seen.update(b["meta"]["row_record_keys"])
    assert loader.fingerprint()["incomplete_blocklists"] == []
    assert len(seen) > 60
    loader.close()


def _overlay_root(root: str, dataset_ids, shards, blocked, written_for: str = "mmeb/OK-VQA") -> str:
    """A middle-policy root (exact_items write layout): blocklists of ``written_for`` + an index naming ``dataset_ids``."""
    ov_root = write_blocklists(root, written_for, shards, blocked)
    with open(os.path.join(ov_root, "blocklists", "_index.json"), "w") as fh:
        json.dump({"version": BL.BLOCKLIST_VERSION, "policy": "exact_items", "policy_version": "test",
                   "datasets": {d: {"dir": f"blocklists/{d}"} for d in dataset_ids}}, fh)
    return ov_root


def test_contamination_overlay_swaps_the_root_of_listed_datasets(vqa_env):
    from openembed.datasets_tree import gate as GT
    env = vqa_env
    strict = env["blocklist_root"]                                  # blocks shard 0 [10, 11] and shard 2 [3]
    s0, s2 = env["shards"][0], env["shards"][2]
    p0, p2 = _payloads(s0), _payloads(s2)
    ov_root = _overlay_root(os.path.join(env["root"], "exact"), ["mmeb/OK-VQA"], env["shards"], {s0: [10]})
    ov = GT.ContaminationOverlay(ov_root, G.read_text)
    assert ov.datasets == {"mmeb/OK-VQA"} and ov.fingerprint()["policy"] == "exact_items"
    spec = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    plain = GT.blocklist_for(spec, read_text=G.read_text, contamination_root=strict)
    assert plain.is_blocked(s0, 11, p0[11]) and plain.is_blocked(s2, 3, p2[3])
    assert GT.policy_root(plain) == strict.rstrip("/")
    bl = GT.blocklist_for(spec, read_text=G.read_text, contamination_root=strict, overlay=ov)
    bl.require_complete()
    assert GT.policy_root(bl) == ov.root
    assert bl.is_blocked(s0, 10, p0[10])                            # the exact item stays blocked
    assert not bl.is_blocked(s0, 11, p0[11]) and not bl.is_blocked(s2, 3, p2[3])     # released
    # a dataset the overlay index does not name keeps the default root
    ov_other = GT.ContaminationOverlay(_overlay_root(os.path.join(env["root"], "exact2"), ["mmeb/GQA"],
                                                     env["shards"], {}), G.read_text)
    assert GT.policy_root(GT.blocklist_for(spec, read_text=G.read_text, contamination_root=strict,
                                           overlay=ov_other)) == strict.rstrip("/")
    with pytest.raises(BL.BlocklistError, match="_index.json missing"):
        GT.ContaminationOverlay(os.path.join(env["root"], "nowhere"), G.read_text)
    # a rewritten dataset applied its list at build: the overlay does not reach it, policy_root says so
    plan, report, card = _built(env)
    built = GT.blocklist_for(_switched(spec, L.manifest_uri(plan["paths"]["tree_dir"])), read_text=G.read_text,
                             contamination_root=strict, overlay=ov)
    assert isinstance(built, GT.BuildAppliedBlocklist) and GT.policy_root(built) == strict


def test_loader_reads_the_contamination_overlay_and_records_it(vqa_env, monkeypatch):
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.datasets_tree import gate as GT
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import test_loader as TL
    env = vqa_env
    s0 = env["shards"][0]
    monkeypatch.setattr(GT, "CONTAMINATION_ROOT", env["blocklist_root"])
    ov_root = _overlay_root(os.path.join(env["root"], "exact"), ["mmeb/OK-VQA"], env["shards"], {s0: [10]})
    spec = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    tok = pf.load_tokenizer()
    cfg = LD.LoaderConfig(seed=3, shares={"mmeb/OK-VQA": 1.0}, schedule_block=10, lookahead_steps=2,
                          interleave_cycle=2, interleave_block=4, run_id="t")
    loader = LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), cfg, tokenizer=tok, log=None)
    assert "contamination_overlay" not in loader.fingerprint()
    assert GT.policy_root(loader._ds["mmeb/OK-VQA"].blocklist) == env["blocklist_root"].rstrip("/")
    loader.close()
    loader = LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), dataclasses.replace(cfg, contamination_overlay=ov_root),
                           tokenizer=tok, log=None)
    fp = loader.fingerprint()["contamination_overlay"]
    assert fp["root"] == ov_root.rstrip("/") and fp["datasets"] == ["mmeb/OK-VQA"] and fp["not_applied"] == []
    assert GT.policy_root(loader._ds["mmeb/OK-VQA"].blocklist) == ov_root.rstrip("/")
    assert loader.next_batch()["meta"]["counts"]["rows_valid"] > 0
    loader.close()
    # a rewritten dataset built with the strict list is reported as not following the overlay
    plan, report, card = _built(env)
    built = _switched(spec, L.manifest_uri(plan["paths"]["tree_dir"]))
    loader = LD.OpenEmbedLoader([built], INST, TL.mini_geometries(), dataclasses.replace(cfg, contamination_overlay=ov_root),
                           tokenizer=tok, log=None)
    assert loader.overlay_not_applied == ["mmeb/OK-VQA"]
    assert loader.fingerprint()["contamination_overlay"]["not_applied"] == ["mmeb/OK-VQA"]
    loader.close()
    loader = LD.OpenEmbedLoader([built], INST, TL.mini_geometries(), cfg, tokenizer=tok, log=None)
    assert loader.foreign_policy_datasets == []                    # built with the default lists: no mixed policy
    loader.close()


def test_loader_warns_when_a_rebuilt_dataset_follows_another_policy_without_the_overlay(vqa_env, monkeypatch):
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.datasets_tree import gate as GT
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import test_loader as TL
    env = vqa_env
    ov_root = _overlay_root(os.path.join(env["root"], "exact"), ["mmeb/OK-VQA"], env["shards"], {env["shards"][0]: [10]})
    monkeypatch.setattr(GT, "CONTAMINATION_ROOT", env["blocklist_root"])
    plan, report, card = _built(dict(env, blocklist_root=ov_root))       # built with the middle-policy lists
    spec = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    built = _switched(spec, L.manifest_uri(plan["paths"]["tree_dir"]))
    logs = []
    cfg = LD.LoaderConfig(seed=3, shares={"mmeb/OK-VQA": 1.0}, run_id="t")
    loader = LD.OpenEmbedLoader([built], INST, TL.mini_geometries(), cfg, tokenizer=pf.load_tokenizer(), log=logs.append)
    assert loader.foreign_policy_datasets == ["mmeb/OK-VQA"]
    assert any("mixed contamination policy" in m for m in logs)
    loader.close()
    loader = LD.OpenEmbedLoader([built], INST, TL.mini_geometries(), dataclasses.replace(cfg, contamination_overlay=ov_root),
                           tokenizer=pf.load_tokenizer(), log=None)
    assert loader.foreign_policy_datasets == [] and loader.overlay_not_applied == []
    loader.close()


def test_gate_refuses_an_uncertified_card(vqa_env, monkeypatch):
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.datasets_tree import gate as GT
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import test_loader as TL
    plan, report, card = _built(vqa_env)
    tree = plan["paths"]["tree_dir"]
    bad = json.load(open(L.card_uri(tree)))
    bad["results"]["equivalence"]["passed"] = False
    with open(L.card_uri(tree), "w") as fh:
        json.dump(bad, fh)
    spec0 = {s.name: s for s in load_registry_module(vqa_env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    spec = _switched(spec0, L.manifest_uri(tree))
    monkeypatch.setattr(GT, "CONTAMINATION_ROOT", vqa_env["blocklist_root"])
    cfg = LD.LoaderConfig(seed=3, shares={"mmeb/OK-VQA": 1.0}, run_id="t")
    with pytest.raises(LD.LoaderError, match="blocklist not complete"):
        LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), cfg, tokenizer=pf.load_tokenizer(), log=None)
    # the smoke flag still works and is recorded
    cfg = dataclasses.replace(cfg, allow_incomplete_blocklists=True)
    loader = LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), cfg, tokenizer=pf.load_tokenizer(), log=None)
    assert loader.fingerprint()["incomplete_blocklists"] == ["mmeb/OK-VQA"]
    loader.close()
    # a card of another dataset next to the manifest is refused
    bad["id"] = "mmeb/GQA"
    with open(L.card_uri(tree), "w") as fh:
        json.dump(bad, fh)
    with pytest.raises(BL.BlocklistError, match="not this dataset's card"):
        GT.blocklist_for(spec, read_text=G.read_text)


def test_gate_relocated_maps_to_the_original_blocklist(tmp_path):
    from openembed.datasets_tree import gate as GT
    root = str(tmp_path)
    shards = write_vqa_shards(os.path.join(root, "m2"), n_shards=2, per=20)
    bl_root = write_blocklists(root, "grd/refexp_crop", shards, {shards[1]: [5]})
    tree_dir = os.path.join(root, "tree", "grounding", "grd", "refexp_crop")
    os.makedirs(os.path.join(tree_dir, "shards"))
    uri_map = {}
    for u in shards:
        dest = os.path.join(tree_dir, "shards", os.path.basename(u))
        G.copy_object(u, dest)
        uri_map[dest] = u
    with open(os.path.join(tree_dir, "manifest.txt"), "w") as fh:
        fh.write("".join(d + "\n" for d in uri_map))
    spec = dataclasses.replace({s.name: s for s in LEGACY}["grd/refexp_crop"],
                               sources=(os.path.join(tree_dir, "manifest.txt"),))
    card = C.base_card(spec, mode="relocated", status="ready", root=os.path.join(root, "tree"))
    card["contamination"] = {"gate": "relocated", "uri_map": uri_map}
    with open(os.path.join(tree_dir, "card.json"), "w") as fh:
        json.dump(card, fh)
    bl = GT.blocklist_for(spec, read_text=G.read_text, contamination_root=bl_root)
    assert isinstance(bl, GT.RelocatedBlocklist)
    bl.require_complete()
    tree1 = os.path.join(tree_dir, "shards", os.path.basename(shards[1]))
    with open(tree1, "rb") as fh:
        payloads = list(tp.iter_tfrecord(fh))
    assert bl.is_blocked(tree1, 5, payloads[5]) is True
    assert bl.is_blocked(tree1, 4, payloads[4]) is False
    with pytest.raises(BL.BlocklistError, match="checksum"):
        bl.is_blocked(tree1, 5, payloads[4])
    with pytest.raises(BL.BlocklistError, match="not scanned"):
        bl.is_blocked(shards[1], 5, payloads[5])
    # stream-level: the loader stream skips exactly the blocked record through the map
    st = S.DatasetStream("grd/refexp_crop", [S.ShardRef(d) for d in uri_map], seed=1, blocklist=bl, cycle=2,
                         block=4, shuffle_buffer=1)
    got = [st.next() for _ in range(39)]
    assert st.counters["blocked"] == 1 and all(not (r.uri == tree1 and r.ordinal == 5) for r in got)
    # in_place card -> plain DatasetBlocklist; no card -> plain DatasetBlocklist
    card["contamination"] = {"gate": "source_blocklist"}
    card["mode"] = "in_place"
    with open(os.path.join(tree_dir, "card.json"), "w") as fh:
        json.dump(card, fh)
    assert isinstance(GT.blocklist_for(spec, read_text=G.read_text, contamination_root=bl_root), BL.DatasetBlocklist)
    os.remove(os.path.join(tree_dir, "card.json"))
    assert isinstance(GT.blocklist_for(spec, read_text=G.read_text, contamination_root=bl_root), BL.DatasetBlocklist)


# --------------------------------------------------------------------------- manifests + catalog
def test_manifest_freezing_is_write_once(tmp_path):
    from openembed.datasets_tree import catalog as K
    spec = {s.name: s for s in LEGACY}["gen/vqa"]
    shards = [S.ShardRef(f"gs://b/x/part-{i}.tfrecord", (("src", "stage0/vqa"),)) for i in range(3)]
    text = K.manifest_text(spec, shards, rhash16="abc", created="now")
    assert K.manifest_uris(text) == [s.uri for s in shards]
    assert text.splitlines() == [s.uri for s in shards]          # pure list: other tools read every line
    path = str(tmp_path / "manifest.txt")
    open(path, "w").write("# old header\n" + text)
    assert K.write_manifest(path, text).startswith("reformatted") and open(path).read() == text
    assert K.write_manifest(path, text) == "exists"
    with pytest.raises(RuntimeError, match="different shard list"):
        K.write_manifest(path, K.manifest_text(spec, shards[:2], rhash16="abc", created="now"))
    # the registry source form <manifest>#src=... resolves to the same shards and filters
    local = [S.ShardRef(str(tmp_path / f"p{i}.tfrecord"), (("src", "stage0/vqa"),)) for i in range(3)]
    for s in local:
        open(s.uri, "wb").close()
    man = str(tmp_path / "m2.txt")
    open(man, "w").write(K.manifest_text(spec, local, rhash16="abc", created="now"))
    got = S.resolve_dataset_shards(dataclasses.replace(spec, sources=(man + "#src=stage0/vqa",)), S.LocalGcloudLister())
    assert [(s.uri, s.filters) for s in got] == [(s.uri, s.filters) for s in local]


def test_catalog_counts_modes_and_entries():
    from openembed.datasets_tree import catalog as K
    cards = []
    for spec in MOD.REGISTRY:
        mode = L.mode_for(spec.name)
        status = {"unavailable": "blocked" if spec.name in L.BLOCKED else "needs_download",
                  "pool": "waiting_contamination_scan"}.get(mode, "ready")
        card = C.base_card(spec, mode=mode, status=status, instructions=INST)
        card["physical"] = {"shards": 2, "rows": spec.rows, "manifest": "m", "bytes": 10}
        cards.append(card)
    cat = K.build_catalog(cards, rhash16="deadbeef")
    assert cat["counts"]["datasets"] == len(MOD.REGISTRY) == 152      # 2026-10-02: + VisualNews x2; 10-03: + 4 recognition sets, + 3 (b20261004); 10-10: + 18 VisDoc sets; 10-12: + 8 _hn variants; 10-24: + 6 synthetic ScienceQA map sets, + 3 cross-lingual _hn_xl sets
    assert cat["counts"]["modes"] == {"rewritten": 45, "in_place": 94, "pool": 6, "relocated": 3, "unavailable": 4}
    ids = [e["id"] for e in cat["datasets"]]
    assert sorted(ids) == sorted(s.name for s in MOD.REGISTRY) and len(set(ids)) == 152
    e = next(x for x in cat["datasets"] if x["id"] == "mmeb/ChartQA")
    assert e["card"].endswith("/datasets/qa/mmeb/ChartQA/card.json") and e["category_dir"] == "qa"
    readme = K.readme_text(cat)
    assert "## Layout" in readme and "applied_at_build" in readme or "rewritten" in readme


def test_relocation_verifies_bytes_and_rows(tmp_path, monkeypatch):
    from openembed.datasets_tree import catalog as K
    from openembed.datasets_tree import relocate as RL
    root = str(tmp_path)
    m2 = os.path.join(root, "m2", "refexp_crop")
    shards = write_vqa_shards(m2, n_shards=2, per=10)
    files = []
    for u in shards:
        stem = u[:-len(".tfrecord")]
        with open(stem + ".index.jsonl", "w") as fh:
            fh.write("".join(json.dumps({"i": i}) + "\n" for i in range(10)))
        files.append({"uri": u, "rows": 10, "bytes": os.path.getsize(u)})
    open(os.path.join(m2, "manifest.txt"), "w").write("".join(u + "\n" for u in shards))
    json.dump({"dataset_id": "grd/refexp_crop", "files": files, "rows": 20, "stats": {}},
              open(os.path.join(m2, "_COMPLETE.json"), "w"))
    spec = dataclasses.replace({s.name: s for s in LEGACY}["grd/refexp_crop"], rows=20)
    tree = os.path.join(root, "tree")
    res = RL.relocate("grd/refexp_crop", tree_root=tree, m2_root=os.path.join(root, "m2"), spec=spec,
                      contam_root=os.path.join(root, "nocontam"), log=lambda m: None)
    assert res["passed"] and res["copied_now"] == 4
    ds_dir = L.dataset_dir("grd/refexp_crop", "grounding", tree)
    card = json.load(open(L.card_uri(ds_dir)))
    assert card["mode"] == "relocated" and card["physical"]["rows"] == 20
    assert set(card["contamination"]["uri_map"].values()) == set(shards)
    for dest, orig in card["contamination"]["uri_map"].items():
        assert open(dest, "rb").read() == open(orig, "rb").read()
    # re-running is idempotent; a tampered copy is detected
    assert RL.relocate("grd/refexp_crop", tree_root=tree, m2_root=os.path.join(root, "m2"), spec=spec,
                       contam_root=os.path.join(root, "nocontam"), log=lambda m: None)["copied_now"] == 0
    first = next(iter(card["contamination"]["uri_map"]))
    with open(first, "ab") as fh:
        fh.write(b"x")
    with pytest.raises(RuntimeError, match="size/crc32c"):
        RL.relocate("grd/refexp_crop", tree_root=tree, m2_root=os.path.join(root, "m2"), spec=spec,
                    contam_root=os.path.join(root, "nocontam"), log=lambda m: None)


# --------------------------------------------------------------------------- M5 row mapping
class _Col:
    def __init__(self, v):
        self.v = v

    def to_pylist(self):
        return list(self.v)


class _Table:
    def __init__(self, **cols):
        self.cols = cols

    def column(self, name):
        return _Col(self.cols[name])


def test_m5_fever_and_trivia_mapping():
    from openembed.datasets_tree import m5 as M5
    t = _Table(claim=["Gabrielle Union was in a movie.", "X is Y.", "Nothing here.", "Two pages."],
               label=["SUPPORTS", "REFUTES", "NOT ENOUGH INFO", "SUPPORTS"],
               evidence=[[["Gabrielle_Union", "8", "She co-starred in film The Birth -LRB- 2016 -RRB- ."]],
                         [["X_-LRB-band-RRB-", "2", "Second ."], ["X_-LRB-band-RRB-", "1", "First ."]],
                         [],
                         [["A", "0", "a0"], ["B", "3", "b3"], ["A", "1", "a1"]]])
    rows, counts = M5.fever_rows(t)
    assert counts["drop:label_not_enough_info"] == 1 and counts["emit:supports"] == 3 and counts["emit:refutes"] == 1
    assert rows[0] == (0, "Gabrielle Union was in a movie.", "Gabrielle Union\nShe co-starred in film The Birth ( 2016 ) .")
    assert rows[1][2] == "X (band)\nFirst . Second ."
    assert [r[2] for r in rows[2:]] == ["A\na0 a1", "B\nb3"]
    rec = M5.make_record("text/fever", "fact_verification", "CC BY-SA 3.0", "p#row=0", rows[0][1], rows[0][2])
    assert R.record_problems(rec) == [] and rec.group_key != 0 and rec.instruction == ""
    spec = {s.name: s for s in MOD.REGISTRY}["text/fever"]
    back = list(A.adapt(spec, R.encode_example(rec), instructions=INST, ctx=A.AdapterContext().at("u", 0, {})))
    assert len(back) == 1 and back[0].record_key == rec.record_key
    t = _Table(question=["Where?", "  ", "Who?"], passage=["York is a city.", "p", " "])
    rows, counts = M5.trivia_rows(t)
    assert rows == [(0, "Where?", "York is a city.")] and counts["drop:blank_question_or_passage"] == 2


# --------------------------------------------------------------------------- dedup analysis (synthetic)
def test_dedup_overlaps_actions_and_report():
    from openembed.datasets_tree import dedup_analysis as DA
    specs = {s.name: s for s in MOD.REGISTRY}
    rng = np.random.default_rng(1)
    shared = rng.integers(1, 2**62, 50)
    ds = {
        "text/msmarco_passage": {"pk": np.concatenate([shared, rng.integers(1, 2**62, 950)])},
        "text/msmarco_v21": {"pk": np.concatenate([shared[:30], rng.integers(1, 2**62, 500)])},
        "mmeb/GQA": {"pk": np.concatenate([shared[40:], rng.integers(1, 2**62, 100)])},
        "ext/llavanext_vqa": {"pk": np.concatenate([shared[40:], rng.integers(1, 2**62, 900)])},
        "gen/vqa": {"pk": np.concatenate([shared[40:45], rng.integers(1, 2**62, 900)])},
    }
    sets = {k: np.unique(v["pk"]) for k, v in ds.items()}
    pairs = DA.overlap_pairs({**sets, "mmeb/NIGHTS": np.zeros(0, dtype=np.int64)})      # an empty set in between
    assert pairs[("text/msmarco_passage", "text/msmarco_v21")] == 30
    assert pairs[("ext/llavanext_vqa", "mmeb/GQA")] == 10
    res = {"generated": "now", "seconds": 1, "datasets": {k: {"mode": L.mode_for(k), "rows": len(v["pk"]), "files": 1,
            "blocked_or_contamination_removed": 0, "record_key_dups": DA.dup_stats(v["pk"]),
            "pair_key_dups": DA.dup_stats(v["pk"]), "images": 0, "texts": 0, "perceptual_images": 0}
                                             for k, v in ds.items()},
           "overlap": {"pair": [{"a": a, "b": b, "count": c, "frac_a": c / len(sets[a]), "frac_b": c / len(sets[b])}
                                for (a, b), c in pairs.items()], "undirected_pair": [], "image": [], "text": []},
           "set_sizes": {"pair": {k: len(v) for k, v in sets.items()}}, "near": [], "enrich": {}}
    acts = DA.propose_actions(res, specs)
    by = {(r["a"], r["b"]): r for r in acts}
    gqa = by[("ext/llavanext_vqa", "mmeb/GQA")]
    assert gqa["keep"] == "mmeb/GQA" and gqa["drop_from"] == "ext/llavanext_vqa" and "rebuild" in gqa["applicability"]
    gen = by[("gen/vqa", "mmeb/GQA")]                              # in-place datasets: read-time skip list
    assert gen["keep"] == "mmeb/GQA" and gen["drop_from"] == "gen/vqa" and "read-time" in gen["applicability"]
    marco = by[("text/msmarco_passage", "text/msmarco_v21")]
    assert marco["keep"] == "text/msmarco_passage" and marco["rule"] == "keep the richer explicit negatives"
    assert "rebuild" in marco["applicability"] and marco["status"].startswith("pending")
    assert marco["decision"] and marco["status"] == DA.PENDING_USER
    text = DA.render_report(res, specs, acts)
    assert "Decisions needed" in text and "Full action table" in text and "`text/msmarco_v21`" in text
    # same image + same question across datasets: a decision item with the same priority rule
    res["overlap"]["query"] = [{"a": "ext/llavanext_vqa", "b": "mmeb/GQA", "count": 17, "frac_a": 0.01, "frac_b": 0.1},
                               {"a": "text/msmarco_passage", "b": "text/msmarco_v21", "count": 30, "frac_a": 0.03,
                                "frac_b": 0.05}]
    res["set_sizes"]["query"] = {"ext/llavanext_vqa": 700, "mmeb/GQA": 70}
    res["datasets"]["ext/llavanext_vqa"]["dup_structure"] = {"keys_with_copies": 2, "copies_per_key": {"2": 2},
                                                             "extra_copies": 2, "extra_copies_in_the_same_file": 1,
                                                             "same_file_rate": 0.5}
    acts = DA.propose_actions(res, specs)
    q = {(a["a"], a["b"]): a for a in acts if a["level"].startswith("query")}
    gq = q[("ext/llavanext_vqa", "mmeb/GQA")]                   # 17 shared queries, 10 of them exact records
    assert gq["keep"] == "mmeb/GQA" and gq["drop_from"] == "ext/llavanext_vqa" and gq["decision"]
    assert gq["rows_to_drop"] == 7
    mq = q[("text/msmarco_passage", "text/msmarco_v21")]         # all shared queries are the exact records
    assert not mq["decision"] and mq["status"] == "covered by the exact-record item"
    text = DA.render_report(res, specs, acts)
    assert "## Focus: `ext/llavanext_vqa`" in text and "same image + question" in text


# --------------------------------------------------------------------------- registry switch
def test_registry_switch_maps_every_mode_and_validates():
    from openembed import registry as RG
    from openembed.datasets_tree import switch as SW
    rows = {n: 1000 for n in L.REWRITTEN_SMALL + L.M5_BUILDS + L.M1_BUILDS + L.REWRITTEN_FROM_IN_PLACE}
    new = SW.tree_registry(LEGACY, rewritten_rows=rows)
    RG.validate(new, MOD.INSTRUCTIONS, MOD.EVAL_QRY_INST, instruction_eval_tasks=MOD.INSTRUCTION_EVAL_TASKS,
                eval_tgt_inst=MOD.EVAL_TGT_INST_RAW, target_instruction_eval_tasks=MOD.TARGET_INSTRUCTION_EVAL_TASKS)
    by_old = {s.name: s for s in LEGACY}
    for s in new:
        old = by_old[s.name]
        mode = L.mode_for(s.name)
        assert len(s.sources) == 1 and "/datasets/" in s.sources[0] and "/manifest.txt" in s.sources[0], s.name
        assert (s.enabled, s.instruction_key, s.target_instruction_key, s.geometry, s.eval_twin, s.k_train_text,
                s.k_train_image, s.target_share) == (old.enabled, old.instruction_key, old.target_instruction_key,
                                                     old.geometry, old.eval_twin, old.k_train_text, old.k_train_image,
                                                     old.target_share)
        if mode == "rewritten" and s.name in rows:
            assert s.adapter == "v2native" and not s.legacy_prefix and not s.suffix_strip_regex and s.label_map is None
            assert "#" not in s.sources[0] and s.rows == 1000 and s.rows_exact and s.shuffle_buffer == 0
        elif mode in ("in_place", "pool"):
            assert s.adapter == old.adapter and s.layout == old.layout and s.legacy_prefix == old.legacy_prefix
            frag = {k: v for src in old.sources for k, v in RG.parse_source(src)[1].items()}
            assert RG.parse_source(s.sources[0])[1] == frag
        elif mode == "relocated":
            assert s.adapter == "v2native"
    assert {s.name: s.neg_primary for s in new}["mmeb/CIRR"] == "neg_images"
    assert {s.name: s.neg_primary for s in new}["cls/places365"] == "neg_texts"
    assert {s.name: s.neg_fallback for s in new}["cls/places365"] == "label_pool"
    # a rewritten dataset without a finished build keeps its legacy spec
    partial = SW.tree_registry(LEGACY, rewritten_rows={"mmeb/OK-VQA": 5})
    assert {s.name: s for s in partial}["mmeb/ChartQA"] == by_old["mmeb/ChartQA"]


def test_cross_dataset_drop_decision_is_applied_logged_and_gated(vqa_env):
    env = vqa_env
    plan = _plan(env)
    spec = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    rows = _adapter_rows(spec, env["shards"])
    blocked = {(env["shards"][0], 10), (env["shards"][0], 11), (env["shards"][2], 3)}
    victims = [r for u, o, r in rows if (u, o) not in blocked][20:25]
    keys = [H.row_line(r, 0)["pk"] for r in victims]
    os.makedirs(os.path.dirname(plan["paths"]["cross_drop"]), exist_ok=True)
    with open(plan["paths"]["cross_drop"], "w") as fh:
        json.dump({"dataset_id": "mmeb/OK-VQA", "keep_dataset": "ext/cauldron_vqav2", "rule": "test",
                   "decided_by": "test", "pair_keys": keys}, fh)
    BD._CTX.clear()
    report = _build_all(env, plan)
    assert report["passed"], report
    assert report["removed"]["removed_cross_dataset"] == 5
    assert report["rows"] == 172 - 5
    tree = plan["paths"]["tree_dir"]
    got = {rec.record_key for u in open(L.manifest_uri(tree)).read().split() for rec in R.iter_records(u)}
    assert not got & {r.record_key for r in victims}
    dups = [json.loads(x) for x in open(L.removed_uri(tree, "duplicates"))]
    cross = [d for d in dups if d.get("scope") == "cross_dataset"]
    assert len(cross) == 5 and cross[0]["decision"]["keep_dataset"] == "ext/cauldron_vqav2"
    card = json.load(open(L.card_uri(tree)))
    assert card["cleaning"]["removed"]["duplicates_cross_dataset"]["rows"] == 5
    assert card["cleaning"]["removed"]["duplicates_cross_dataset"]["status"] == "applied"
    BD._CTX.clear()


# --------------------------------------------------------------------------- hash job + analysis loaders (local)
def test_hash_job_and_analysis_loaders_on_local_shards(vqa_env):
    import concurrent.futures as cf
    from openembed.datasets_tree import dedup as DD
    from openembed.datasets_tree import dedup_analysis as DA
    env = vqa_env
    specs, inst, _ = BD.load_snapshot(env["snap"])
    groups = DD.shard_groups(specs, ["mmeb/OK-VQA"], BD._Lister())
    assert len(groups) == 3 and groups[0]["readers"][0]["name"] == "part-00000.tfrecord.jsonl.gz"
    DD._HCTX.clear()
    tree = env["tree_root"]
    try:
        for g in groups:
            r = DD.hash_physical_shard(g, snapshot=env["snap"], tree_root=tree, local_dir=env["local_dir"],
                                       perceptual={"mmeb/OK-VQA": "query"}, blocklist_root=env["blocklist_root"])
            assert r["counts"]["physical"] == 60
        again = DD.hash_physical_shard(groups[0], snapshot=env["snap"], tree_root=tree, local_dir=env["local_dir"],
                                       perceptual={}, blocklist_root=env["blocklist_root"])
        assert again.get("skipped")
    finally:
        DD._HCTX.clear()
    files = sorted(glob_local(os.path.join(L.hashes_dir("mmeb/OK-VQA", tree), "*.jsonl.gz")))
    lines = [ln for f in files for ln in H.decode_lines(open(f, "rb").read())]
    assert len(lines) == 3 * 60 - 1 and sum(1 for ln in lines if ln.get("b")) == 3
    assert all("qd" in ln and "off" in ln for ln in lines)
    with cf.ThreadPoolExecutor(max_workers=2) as pool:
        ds = DA.load_dataset("mmeb/OK-VQA", "in_place", build_root=env["build_root"], tree_root=tree, pool=pool,
                             log=lambda m: None)
    assert len(ds["rk"]) == 3 * 60 - 1 - 3 and ds["blocked_or_removed"] == 3
    assert DA.dup_stats(ds["rk"])["duplicate_rows"] == 4
    ps = DA.perceptual_side(ds, 0)
    assert len(ps["sha"]) == len(np.unique(ds["qi"]))
    near = DA.near_duplicates(ps, ps)
    assert near["near_pairs"] == 0                   # identical images are exact (sha) matches, never near dups


def test_near_duplicates_bands_thresholds_sampling_and_threads():
    from openembed.contamination import hashing as HS
    from openembed.datasets_tree import dedup_analysis as DA
    rng = np.random.default_rng(7)
    n = 3000
    d = rng.integers(0, 256, size=(n, 32), dtype=np.uint8)
    assert np.array_equal(DA.band_values(d, check=0), HS.dhash_band_values(d))       # shift version == reference
    p = rng.integers(0, 2**63, size=n, dtype=np.uint64)
    sha = rng.integers(1, 2**62, size=n, dtype=np.int64)
    a = {"sha": sha, "d": d, "p": p, "row": np.arange(n)}

    def flip(x, k):
        bits = np.unpackbits(x.copy())
        bits[rng.choice(bits.size, size=k, replace=False)] ^= 1
        return np.packbits(bits)

    bd, bp, bs = [], [], []
    for i in range(40):                     # near: dHash 1..8 bits, pHash 3 bits
        bd.append(flip(d[i], 1 + i % 8)); bp.append(p[i] ^ np.uint64(0b111)); bs.append(10**12 + i)
    for i in range(40, 45):                 # dHash close but pHash 20 bits away
        bd.append(flip(d[i], 2)); bp.append(p[i] ^ np.uint64((1 << 20) - 1)); bs.append(10**12 + i)
    for i in range(45, 50):                 # dHash 13+ bits away
        bd.append(flip(d[i], 13 + i % 5)); bp.append(p[i]); bs.append(10**12 + i)
    for i in range(50, 60):                 # the same image (sha) is an exact match, never a near duplicate
        bd.append(d[i]); bp.append(p[i]); bs.append(sha[i])
    b = {"sha": np.asarray(bs, dtype=np.int64), "d": np.stack(bd), "p": np.asarray(bp, dtype=np.uint64),
         "row": np.arange(60)}
    r1 = DA.near_duplicates(a, b, chunk=7, threads=4)
    assert (r1["near_pairs"], r1["a_with_near"], r1["b_with_near"]) == (40, 40, 40)
    assert r1["a_sample_rate"] == 1.0 and r1["b_frac"] == round(40 / 60, 6) and r1["dhash_hist"][0] == 0
    ex1 = DA.near_duplicates(a, b, chunk=60, threads=1)["examples"]
    assert len(ex1) == 20 and all(ai == bi < 40 for ai, bi in ex1)     # B image i is the near copy of A image i
    sub, rate = DA._sample_by_sha(a, 1500)
    r2 = DA.near_duplicates(a, b, chunk=11, threads=3, max_a=1500)
    expect = len(set(sub["sha"].tolist()) & set(sha[:40].tolist()))
    assert r2["a_indexed"] == len(sub["sha"]) < n and r2["a_sample_rate"] == round(rate, 6) and r2["b_frac"] is None
    assert r2["near_pairs"] == r2["a_with_near"] == expect > 0
    assert DA._sample_by_sha(a, 1500)[0]["sha"].tolist() == sub["sha"].tolist()       # deterministic


def test_query_keys_and_duplicate_structure():
    from openembed.datasets_tree import dedup_analysis as DA
    ds = {"qi": np.array([5, 5, 5, 0, 7], dtype=np.int64), "qt": np.array([9, 9, 8, 9, 9], dtype=np.int64),
          "rk": np.array([1, 1, 2, 3, 1], dtype=np.int64), "file_of_row": np.array([0, 0, 0, 1, 1], dtype=np.int32)}
    k = DA.query_keys(ds)
    assert k[0] == k[1] != 0 and k[2] not in (0, k[0]) and k[3] == 0 and k[4] not in (0, k[0])
    assert len(DA.query_set(ds)) == 3
    st = DA.dup_structure(ds)
    assert st["keys_with_copies"] == 1 and st["copies_per_key"] == {"3": 1}
    assert st["extra_copies"] == 2 and st["extra_copies_in_the_same_file"] == 1


def test_near_query_matches_counts_rows_with_the_same_question():
    from openembed.datasets_tree import dedup_analysis as DA
    a = {"qi": np.array([11, 11, 12, 13], dtype=np.int64), "qt": np.array([1, 2, 1, 3], dtype=np.int64)}
    b = {"qi": np.array([21, 21, 21, 22, 13, 13], dtype=np.int64), "qt": np.array([1, 1, 5, 2, 3, 3], dtype=np.int64)}
    got = DA.near_query_matches(a, b, np.array([[11, 21], [12, 22]], dtype=np.int64))
    # (11, q1) ~ (21, q1) twice; (12, q1) vs (22, q2) differ; image 13 identical in both with q3 twice
    assert got["b_rows_matched"] == 4 and got["b_queries_matched"] == 2 and got["a_queries_matched"] == 2
    assert got["b_rows"] == 6 and got["image_pairs_checked"] == 3
    keys = set()
    DA.near_query_matches(a, b, np.array([[11, 21]], dtype=np.int64), keys_out=keys)
    b["rk"] = np.array([7, 7, 8, 9, 10, 10], dtype=np.int64)          # rows 0-1 and 4-5 are exact duplicates
    u = DA.near_query_union(b, keys)
    assert u == {"rows": 4, "distinct_records": 2, "rows_total": 6, "distinct_records_total": 4}


def glob_local(pattern):
    import glob
    return glob.glob(pattern)


def test_m1_webqa_mapping():
    import zipfile
    from openembed.datasets_tree import m1 as M1
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("WebQA/Train/a.jpg", IMAGES[0])
        zf.writestr("WebQA/Train/b.jpg", IMAGES[1])
    zf = zipfile.ZipFile(io.BytesIO(buf.getvalue()))
    q_inst, t_inst = INST["I-WEBQA"], INST["T-WIKI-IT"]
    t = _Table(qry=[f"{q_inst} Which bridge is red?", f"{q_inst} No image here?", "", f"{q_inst} What color?"],
               pos_text=[f"<|image_1|>\n{t_inst} Golden Gate Bridge at dusk", f"{t_inst} cap", f"{t_inst} x", "<|image_1|>\n"],
               pos_image_path=["images/WebQA/Train/a.jpg", "images/WebQA/Train/zzz.jpg", "WebQA/Train/b.jpg",
                               "WebQA/Train/b.jpg"])
    recs, counts = M1.rows_from_table(t, zf, INST, "gs://x/WebQA/train.parquet")
    assert counts["emit"] == 1 and counts["drop:image_missing_in_zip"] == 1 and counts["drop:no_question"] == 1
    assert counts["drop:no_caption"] == 1
    r = recs[0]
    assert (r.query_text, r.target_text, r.target_image) == ("Which bridge is red?", "Golden Gate Bridge at dusk", IMAGES[0])
    assert R.record_problems(r) == [] and r.group_key == R.content_key(IMAGES[0])
    spec = {s.name: s for s in MOD.REGISTRY}["mmeb/WebQA"]
    back = list(A.adapt(spec, R.encode_example(r), instructions=INST, ctx=A.AdapterContext().at("u", 0, {})))
    assert len(back) == 1 and back[0].record_key == r.record_key       # no instruction residue left


def test_live_registry_is_the_tree_switch_of_the_legacy_specs():
    from openembed import registry as RG
    from openembed.datasets_tree import switch as SW
    if not hasattr(MOD, "LEGACY_REGISTRY"):
        pytest.skip("registry not switched")
    assert tuple(MOD.REGISTRY) == SW.tree_registry(MOD.LEGACY_REGISTRY, rewritten_rows=MOD.TREE_REWRITTEN_ROWS,
                                                   build_ids=getattr(MOD, "TREE_BUILD_IDS", None),
                                                   dedup_skip=getattr(MOD, "TREE_DEDUP_SKIP", None))
    RG.validate(tuple(MOD.REGISTRY), MOD.INSTRUCTIONS, MOD.EVAL_QRY_INST,
                instruction_eval_tasks=MOD.INSTRUCTION_EVAL_TASKS, eval_tgt_inst=MOD.EVAL_TGT_INST_RAW,
                target_instruction_eval_tasks=MOD.TARGET_INSTRUCTION_EVAL_TASKS)
    live = {s.name: s for s in MOD.REGISTRY}
    for name in MOD.TREE_REWRITTEN_ROWS:
        assert L.mode_for(name) == "rewritten" and live[name].adapter == "v2native" and live[name].rows_exact
    assert all("/datasets/" in s.sources[0] for s in MOD.REGISTRY if L.mode_for(s.name) != "rewritten"
               or s.name in MOD.TREE_REWRITTEN_ROWS)
    for name, bid in getattr(MOD, "TREE_BUILD_IDS", {}).items():          # rebuilds read their build directory
        assert L.split_manifest_uri(live[name].sources[0])[1] == bid != L.BUILD_ID


def test_scan_after_build_dataset_gets_a_waiting_card(tmp_path):
    root = str(tmp_path)
    d = os.path.join(root, "src", "fever")
    os.makedirs(d)
    from openembed.datasets_tree import m5 as M5
    with R.TFRecordShardWriter(os.path.join(d, "part-00000-of-00001.tfrecord")) as w:
        for i in range(40):
            w.write(M5.make_record("text/fever", "fact_verification", "CC BY-SA 3.0", f"p#row={i}",
                                   f"claim {i % 37}", f"Page {i % 37}\nevidence {i % 37}"))
    spec_src = ("import dataclasses\n_S = {s.name: s for s in _BASE.REGISTRY}\n"
                f"REGISTRY = (dataclasses.replace(_S['text/fever'], sources=({d!r},)),)\n")
    snap = write_snapshot(root, spec_src)
    env = dict(tree_root=os.path.join(root, "tree"), build_root=os.path.join(root, "build"),
               blocklist_root=os.path.join(root, "nocontam"), stage_root=os.path.join(root, "stage"),
               local_dir=os.path.join(root, "cache"), snap=snap)
    with pytest.raises(BD.BuildError, match="no complete contamination blocklist"):
        _plan(env, dataset_id="text/fever", n_out=2)
    BD._CTX.clear()
    plan = _plan(env, dataset_id="text/fever", n_out=2, require_blocklist=False)
    assert plan["blocklist"] is None
    report = _build_all(env, plan)
    assert report["passed"] and report["rows"] == 37 and report["removed"]["removed_duplicates"] == 3
    card = json.load(open(L.card_uri(plan["paths"]["tree_dir"])))
    assert card["status"] == "waiting_contamination_scan" and card["contamination"]["gate"] == "source_blocklist"
    assert C.card_problems(card, instructions=INST) == []
    BD._CTX.clear()
    # any other dataset refuses to build without a blocklist
    spec_src2 = ("import dataclasses\n_S = {s.name: s for s in _BASE.REGISTRY}\n"
                 f"REGISTRY = (dataclasses.replace(_S['text/quora_dup'], sources=({d!r},)),)\n")
    os.makedirs(os.path.join(root, "snap2"))
    snap2 = write_snapshot(os.path.join(root, "snap2"), spec_src2)
    with pytest.raises(BD.BuildError, match="only allowed for"):
        BD.make_plan("text/quora_dup", snap2, snap2, tree_root=env["tree_root"], build_root=env["build_root"],
                     blocklist_root=env["blocklist_root"], lister=BD._Lister(), n_out=2, require_blocklist=False)


def _fever_env(root: str) -> dict:
    """text/fever staging (40 rows: claims 0-2 appear twice) + a snapshot pointing at it; v1 build state under
    builds/v1 (rebuilds find the current build's plan through its gate report)."""
    from openembed.datasets_tree import m5 as M5
    d = os.path.join(root, "src", "fever")
    os.makedirs(d)
    with R.TFRecordShardWriter(os.path.join(d, "part-00000-of-00001.tfrecord")) as w:
        for i in range(40):
            w.write(M5.make_record("text/fever", "fact_verification", "CC BY-SA 3.0", f"p#row={i}",
                                   f"claim {i % 37}", f"Page {i % 37}\nevidence {i % 37}"))
    spec_src = ("import dataclasses\n_S = {s.name: s for s in _BASE.REGISTRY}\n"
                f"REGISTRY = (dataclasses.replace(_S['text/fever'], sources=({d!r},)),)\n")
    snap = write_snapshot(root, spec_src)
    return dict(root=root, tree_root=os.path.join(root, "tree"), build_root=os.path.join(root, "builds", "v1"),
                blocklist_root=os.path.join(root, "nocontam"), stage_root=os.path.join(root, "stage"),
                local_dir=os.path.join(root, "cache"), snap=snap)


def test_rebuild_removes_records_blocked_in_the_scanned_tree_build_and_supersedes_it(tmp_path):
    from openembed.datasets_tree import gate as GT
    from openembed.datasets_tree import switch as SW
    env = _fever_env(str(tmp_path))
    BD._CTX.clear()
    plan1 = _plan(env, dataset_id="text/fever", n_out=2, require_blocklist=False)
    G.write_json(plan1["paths"]["plan"], plan1)
    rep1 = _build_all(env, plan1)
    assert rep1["passed"] and rep1["rows"] == 37
    tree1 = plan1["paths"]["tree_dir"]
    man1 = open(L.manifest_uri(tree1)).read().split()
    # the contamination scan runs on the v1 TREE shards: block "claim 0" (2 staging rows) and "claim 5" (1 row)
    where = {}
    for u in man1:
        for o, rec in enumerate(R.iter_records(u)):
            where[rec.query_text] = (u, o, rec.record_key)
    blocked = collections.defaultdict(list)
    for q in ("claim 0", "claim 5"):
        blocked[where[q][0]].append(where[q][1])
    bl_root = write_blocklists(os.path.join(str(tmp_path), "scan"), "text/fever", man1, dict(blocked))
    BD._CTX.clear()
    env2 = dict(env, build_root=os.path.join(str(tmp_path), "builds", "v2"), blocklist_root=bl_root)
    plan2 = BD.make_plan("text/fever", env["snap"], env["snap"], tree_root=env["tree_root"],
                         build_root=env2["build_root"], blocklist_root=bl_root, lister=BD._Lister(), build_id="v2",
                         keyed_from="v1", reason="test: scanned v1 tree shards", log=lambda m: None)
    assert plan2["n_out"] == 2 and plan2["blocklist"]["mode"] == "record_key"
    assert plan2["blocklist"]["keyed_from"]["blocked_tree_records"] == 2 and plan2["previous_build"]["build_id"] == "v1"
    rep2 = _build_all(env2, plan2)
    assert rep2["passed"], rep2
    assert rep2["rows"] == 35 and rep2["keyed_blocklist"]["rows_removed"] == 3
    assert rep2["keyed_blocklist"]["keys_missing_from_adapter_output"] == 0
    pc = rep2["previous_build_check"]
    assert pc["passed"] and pc["dropped_removed"] == 2 and pc["identical"] == 35 and pc["added"] == 0
    tree2 = plan2["paths"]["tree_dir"]
    assert tree2 == tree1 + "/v2" and os.path.exists(L.manifest_uri(tree1))          # v1 kept
    removed = [json.loads(x) for x in open(L.removed_uri(tree2, "contamination"))]
    assert len(removed) == 3 and {x["scope"] for x in removed} == {"record_key"}
    assert {x["record_key"] for x in removed} == {where["claim 0"][2], where["claim 5"][2]}
    card = json.load(open(L.card_uri(tree1)))                                           # root card -> v2
    assert card["status"] == "ready" and card["contamination"]["gate"] == "applied_at_build"
    assert card["physical"]["build_id"] == "v2" and card["physical"]["manifest"] == L.manifest_uri(tree2)
    assert [b["build_id"] for b in card["superseded_builds"]] == ["v1"]
    assert card["cleaning"]["removed"]["contamination"]["distinct_keys"] == 2
    assert C.card_problems(card, instructions=INST) == []
    assert glob_local(os.path.join(L.hashes_dir("text/fever", env["tree_root"], "v2"), "*.jsonl.gz"))
    # the loader gate accepts the current build and refuses the superseded one
    spec0 = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["text/fever"]
    bl = GT.blocklist_for(_switched(spec0, L.manifest_uri(tree2)), read_text=G.read_text, contamination_root=bl_root)
    assert isinstance(bl, GT.BuildAppliedBlocklist)
    bl.require_complete()
    with pytest.raises(BL.BlocklistError, match="not the current build"):
        GT.blocklist_for(_switched(spec0, L.manifest_uri(tree1)), read_text=G.read_text, contamination_root=bl_root)
    # swapping the builds makes the comparison fail (v1 holds records v2 removed)
    swapped = dict(plan2, previous_build=dict(plan2["previous_build"], tree_dir=tree2),
                   paths=dict(plan2["paths"], tree_dir=tree1))
    res = [BD.compare_with_previous(swapped, k, frozenset()) for k in range(2)]
    assert sum(r["added"] for r in res) == 2
    # the registry switch reads a rebuild through its build directory
    legacy = {s.name: s for s in LEGACY}
    got = SW.tree_spec(legacy["text/fever"], rewritten_rows={"text/fever": 35}, build_ids={"text/fever": "v2"})
    assert got.sources[0].endswith("/text/text/fever/v2/manifest.txt") and got.rows == 35
    assert L.split_manifest_uri(got.sources[0])[1] == "v2"
    # 2026-09-16: in_place datasets may be re-frozen as vN too (the staging layer gained shards after the v1
    # freeze), so a build_id on an in_place dataset now resolves to <ds>/vN/manifest.txt instead of raising.
    ip = SW.tree_spec(legacy["edit/aurora"], rewritten_rows={}, build_ids={"edit/aurora": "v2"})
    assert ip.sources[0].endswith("/composed/edit/aurora/v2/manifest.txt")
    assert L.split_manifest_uri(ip.sources[0])[1] == "v2"
    assert ip.adapter == legacy["edit/aurora"].adapter        # still read in place, not rewritten
    with pytest.raises(ValueError):                           # modes without a rebuild concept still refuse
        SW.tree_spec(legacy["recap/dc1b_raw"], rewritten_rows={}, build_ids={"recap/dc1b_raw": "v2"})
    skipped = SW.tree_spec(legacy["edit/aurora"], rewritten_rows={},
                           dedup_skip={"edit/aurora": {"rows": 100, "sha256": "ab" * 32}})
    assert skipped.rows == legacy["edit/aurora"].rows - 100 and "dedup skip list abababababababab" in skipped.notes
    with pytest.raises(ValueError, match="in-place datasets only"):
        SW.tree_registry(LEGACY, rewritten_rows={}, dedup_skip={"mmeb/GQA": {"rows": 1, "sha256": "00"}})
    BD._CTX.clear()


def test_rebuild_under_a_lighter_blocklist_adds_back_exactly_the_released_records(vqa_env):
    """Middle policy (2026-10-01): a rebuild whose list blocks fewer records adds those rows back, nothing else."""
    env = dict(vqa_env, build_root=os.path.join(vqa_env["root"], "builds", "v1"))
    BD._CTX.clear()
    plan1 = _plan(env)
    G.write_json(plan1["paths"]["plan"], plan1)
    assert _build_all(env, plan1)["rows"] == 172                 # 3 records blocked: shard 0 [10, 11], shard 2 [3]
    s0, s2 = env["shards"][0], env["shards"][2]
    light = write_blocklists(os.path.join(env["root"], "exact"), "mmeb/OK-VQA", env["shards"], {s0: [10]})

    def rebuild(build_id, **kw):
        BD._CTX.clear()
        e = dict(env, build_root=os.path.join(env["root"], "builds", build_id), blocklist_root=light)
        plan = BD.make_plan("mmeb/OK-VQA", env["snap"], env["snap"], tree_root=env["tree_root"],
                            build_root=e["build_root"], blocklist_root=light, lister=BD._Lister(), build_id=build_id,
                            reason="test: middle policy", log=lambda m: None, **kw)
        G.write_json(plan["paths"]["plan"], plan)
        return plan, _build_all(e, plan)

    _, rep_v2 = rebuild("v2")                                     # without the flag, added rows fail the comparison
    assert not rep_v2["passed"] and rep_v2["previous_build_check"]["added"] == 2
    plan3, rep3 = rebuild("v3", allow_released=True)
    assert plan3["previous_build"]["build_id"] == "v1" and plan3["previous_build"]["allow_released"] is True
    assert rep3["passed"], rep3
    pc = rep3["previous_build_check"]
    assert rep3["rows"] == 174 and pc["passed"] and pc["released_keys"] == 2
    assert pc["added"] == pc["added_released"] == 2 and pc["added_unexpected"] == 0 and pc["identical"] == 172
    released = {r.record_key for u, o, r in _adapter_rows({s.name: s for s in load_registry_module(env["snap"])
                                                            .REGISTRY}["mmeb/OK-VQA"], [s0, s2])
                if (u, o) in ((s0, 11), (s2, 3))}
    v3_keys = {rec.record_key for u in open(L.manifest_uri(plan3["paths"]["tree_dir"])).read().split()
               for rec in R.iter_records(u)}
    assert len(released) == 2 and released <= v3_keys
    card = json.load(open(L.card_uri(plan3["paths"]["card_dir"])))
    assert card["physical"]["build_id"] == "v3" and card["contamination"]["blocklist"]["root"] == light
    # a stray added row (not released by the new list) still fails the comparison
    res = [BD.compare_with_previous(plan3, k, frozenset(), frozenset(list(released)[:1])) for k in range(4)]
    assert sum(r["added_unexpected"] for r in res) == 1 and sum(r["added_released"] for r in res) == 1
    BD._CTX.clear()


def test_keyed_rebuild_from_a_superseded_build_adds_back_released_records(tmp_path):
    """Scan-after-build datasets (WebQA, trivia_qa): the lists were scanned on v1's tree shards, v2 removed the blocked
    records by key; a v3 under the lighter list keys its removals from v1 and adds the released records back."""
    env = _fever_env(str(tmp_path))
    BD._CTX.clear()
    plan1 = _plan(env, dataset_id="text/fever", n_out=2, require_blocklist=False)
    G.write_json(plan1["paths"]["plan"], plan1)
    assert _build_all(env, plan1)["rows"] == 37
    man1 = open(L.manifest_uri(plan1["paths"]["tree_dir"])).read().split()
    where = {rec.query_text: (u, o) for u in man1 for o, rec in enumerate(R.iter_records(u))}

    def scan(root, claims):
        blocked = collections.defaultdict(list)
        for q in claims:
            blocked[where[q][0]].append(where[q][1])
        return write_blocklists(os.path.join(str(tmp_path), root), "text/fever", man1, dict(blocked))

    def rebuild(build_id, bl_root, **kw):
        BD._CTX.clear()
        e = dict(env, build_root=os.path.join(str(tmp_path), "builds", build_id), blocklist_root=bl_root)
        plan = BD.make_plan("text/fever", env["snap"], env["snap"], tree_root=env["tree_root"],
                            build_root=e["build_root"], blocklist_root=bl_root, lister=BD._Lister(),
                            build_id=build_id, keyed_from="v1", log=lambda m: None, **kw)
        G.write_json(plan["paths"]["plan"], plan)
        return plan, _build_all(e, plan)

    _, rep2 = rebuild("v2", scan("strict", ("claim 0", "claim 5")))
    assert rep2["passed"] and rep2["rows"] == 35                  # claim 0 has 2 staging rows, claim 5 one
    light = scan("exact", ("claim 5",))
    BD._CTX.clear()
    with pytest.raises(BD.BuildError, match="must name the current build"):
        BD.make_plan("text/fever", env["snap"], env["snap"], tree_root=env["tree_root"],
                     build_root=os.path.join(str(tmp_path), "builds", "v3"), blocklist_root=light,
                     lister=BD._Lister(), build_id="v3", keyed_from="v1", log=lambda m: None)
    plan3, rep3 = rebuild("v3", light, allow_released=True)
    assert plan3["previous_build"]["build_id"] == "v2" and plan3["blocklist"]["keyed_from"]["build_id"] == "v1"
    assert rep3["passed"], rep3
    pc = rep3["previous_build_check"]
    assert rep3["rows"] == 36 and rep3["keyed_blocklist"]["rows_removed"] == 1
    assert pc["passed"] and pc["added_released"] == 1 and pc["added_unexpected"] == 0 and pc["dropped_removed"] == 0
    BD._CTX.clear()


def test_rebuild_with_an_updated_source_blocklist_removes_only_the_new_block(vqa_env):
    env = dict(vqa_env, build_root=os.path.join(vqa_env["root"], "builds", "v1"))
    BD._CTX.clear()
    plan1 = _plan(env)
    G.write_json(plan1["paths"]["plan"], plan1)
    assert _build_all(env, plan1)["rows"] == 172
    blocked = dict(env["blocked"])
    blocked[env["shards"][1]] = [20]                              # one more block published after the build
    bl2 = write_blocklists(os.path.join(env["root"], "scan2"), "mmeb/OK-VQA", env["shards"], blocked)
    BD._CTX.clear()
    env2 = dict(env, build_root=os.path.join(env["root"], "builds", "v2"), blocklist_root=bl2)
    plan2 = BD.make_plan("mmeb/OK-VQA", env["snap"], env["snap"], tree_root=env["tree_root"],
                         build_root=env2["build_root"], blocklist_root=bl2, lister=BD._Lister(), build_id="v2",
                         reason="test: new block", log=lambda m: None)
    G.write_json(plan2["paths"]["plan"], plan2)
    rep2 = _build_all(env2, plan2)
    assert rep2["passed"], rep2
    assert rep2["rows"] == 171 and rep2["removed"]["removed_contamination"] == 4
    pc = rep2["previous_build_check"]
    assert pc["passed"] and pc["dropped_removed"] == 1 and pc["identical"] == 171
    card = json.load(open(L.card_uri(plan2["paths"]["card_dir"])))
    assert card["physical"]["build_id"] == "v2" and [b["build_id"] for b in card["superseded_builds"]] == ["v1"]
    assert card["provenance"]["rebuild_of"] == {"build_id": "v1", "reason": "test: new block"}
    BD._CTX.clear()
    with pytest.raises(BD.BuildError, match="must name the current build"):
        BD.make_plan("mmeb/OK-VQA", env["snap"], env["snap"], tree_root=env["tree_root"],
                     build_root=os.path.join(env["root"], "builds", "v3"), blocklist_root=bl2, lister=BD._Lister(),
                     build_id="v3", keyed_from="v1", log=lambda m: None)
    with pytest.raises(BD.BuildError, match="already the current build"):
        BD.make_plan("mmeb/OK-VQA", env["snap"], env["snap"], tree_root=env["tree_root"],
                     build_root=env2["build_root"], blocklist_root=bl2, lister=BD._Lister(), build_id="v2",
                     log=lambda m: None)
    BD._CTX.clear()


# --------------------------------------------------------------------------- dedup application (2026-09-15)
def _payloads(uri):
    with open(uri, "rb") as fh:
        return list(tp.iter_tfrecord(fh))


def _inplace_okvqa(env, tree_root=None):
    """An in-place OK-VQA dataset directory (manifest of the raw fixture shards + card with gate source_blocklist)."""
    from openembed.datasets_tree import catalog as K
    tree_root = tree_root or env["tree_root"]
    spec0 = {s.name: s for s in load_registry_module(env["snap"]).REGISTRY}["mmeb/OK-VQA"]
    ds_dir = L.dataset_dir("mmeb/OK-VQA", spec0.category, tree_root)
    os.makedirs(ds_dir, exist_ok=True)
    man = L.manifest_uri(ds_dir)
    with open(man, "w") as fh:
        fh.write("".join(u + "\n" for u in env["shards"]))
    card = C.base_card(spec0, mode="in_place", status="ready", root=tree_root, instructions=INST)
    card["physical"] = {"shards": 3, "rows": 180, "manifest": man}
    card["cleaning"]["transforms"] = C.transforms_for(spec0, applied="at_read_time", instructions=INST)
    card["contamination"] = {"gate": "source_blocklist"}
    return spec0, ds_dir, man, card, K


def test_dedup_skip_list_gate_stream_and_loader(vqa_env, monkeypatch):
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.datasets_tree import dedup_apply as DP
    from openembed.datasets_tree import gate as GT
    sys.path.insert(0, os.path.join(REPO, "tests"))
    import test_loader as TL
    env = vqa_env
    spec0, ds_dir, man, card, K = _inplace_okvqa(env)
    sh = env["shards"]
    p0, p1, p2 = (_payloads(u) for u in sh)
    spec_rows = {}
    for u, pl in zip(sh, (p0, p1, p2)):
        for o, p in enumerate(pl):
            recs = list(A.adapt(spec0, p, instructions=INST, ctx=A.AdapterContext().at(u, o, {})))
            spec_rows[(u, o)] = [int(r.record_key) for r in recs]
    entries = [
        {"shard": sh[1], "ordinal": 0, "record_content_hash": BL.record_content_hash(p1[0]), "rows": "all", "record_rows": 1,
         "skipped": [{"row": 0, "record_key": spec_rows[(sh[1], 0)][0], "reason": "within_dataset", "item": 1,
                      "keep": {"shard": sh[0], "ordinal": 0, "row": 0}}]},
        {"shard": sh[2], "ordinal": 30, "record_content_hash": BL.record_content_hash(p2[30]), "rows": "all",
         "record_rows": 1, "skipped": [{"row": 0, "record_key": spec_rows[(sh[2], 30)][0], "reason": "cross_dataset",
                                        "item": 2, "keep": {"dataset": "mmeb/GQA"}}]},
        {"shard": sh[2], "ordinal": 40, "record_content_hash": BL.record_content_hash(p2[40]), "rows": [1],
         "record_rows": 2, "skipped": [{"row": 1, "record_key": 7, "reason": "within_dataset", "item": 1, "keep": {}}]},
    ]
    summ = DP.write_skip_list(ds_dir, "mmeb/OK-VQA", entries, decisions=[{"item": 1}], stats={})
    assert summ["rows_skipped"] == 3 and summ["records_fully_skipped"] == 2 and summ["entries"] == 3
    again = DP.write_skip_list(ds_dir, "mmeb/OK-VQA", list(reversed(entries)), decisions=[{"item": 1}], stats={})
    assert again["file_sha256"] == summ["file_sha256"]                       # write-once, deterministic
    K.apply_dedup_skip(card, summ)
    with open(L.card_uri(ds_dir), "w") as fh:
        json.dump(card, fh)
    spec = dataclasses.replace(spec0, sources=(man,))
    bl = GT.blocklist_for(spec, read_text=G.read_text, contamination_root=env["blocklist_root"])
    assert isinstance(bl, GT.SkipAwareBlocklist)
    bl.require_complete()
    assert bl.is_blocked(sh[0], 10, p0[10]) and not bl.is_blocked(sh[1], 0, p1[0])   # contamination unchanged
    assert bl.dedup_skip(sh[1], 0, p1[0]) == "all" and bl.dedup_skip(sh[2], 40, p2[40]) == (1,)
    assert bl.dedup_skip(sh[0], 1, p0[1]) is None
    with pytest.raises(GT.DedupSkipError, match="checksum"):
        bl.dedup_skip(sh[1], 0, p1[1])
    # streams: fully skipped records are not emitted, partial rows join skip_rows
    stream = S.DatasetStream("mmeb/OK-VQA", [S.ShardRef(u) for u in sh], seed=1, blocklist=bl, cycle=1, block=1,
                             shuffle_buffer=1)
    got = [stream.read_raw() for _ in range(180 - 3 - 2)]
    keys = {(r.uri, r.ordinal): r for r in got}
    assert (sh[1], 0) not in keys and (sh[2], 30) not in keys and keys[(sh[2], 40)].skip_rows == (1,)
    assert stream.counters["dedup_skipped_records"] == 2 and stream.counters["dedup_skipped_rows"] == 1
    assert stream.counters["blocked"] == 3
    # a skip list whose checksum does not match the shard fails loudly
    bad_root = os.path.join(env["root"], "tree_bad")
    spec_b, dir_b, man_b, card_b, _ = _inplace_okvqa(env, bad_root)
    bad = [dict(entries[0], record_content_hash=BL.record_content_hash(b"not this record"))]
    K.apply_dedup_skip(card_b, DP.write_skip_list(dir_b, "mmeb/OK-VQA", bad, decisions=[], stats={}))
    with open(L.card_uri(dir_b), "w") as fh:
        json.dump(card_b, fh)
    bl_b = GT.blocklist_for(dataclasses.replace(spec0, sources=(man_b,)), read_text=G.read_text,
                            contamination_root=env["blocklist_root"])
    stream_b = S.DatasetStream("mmeb/OK-VQA", [S.ShardRef(u) for u in sh], seed=1, blocklist=bl_b, cycle=1, block=1,
                               shuffle_buffer=1)
    with pytest.raises(GT.DedupSkipError):
        for _ in range(180):
            stream_b.read_raw()
    # the same list with "record_check": "ordinal" in its summary (released metadata of approximately rebuilt
    # shards, 2026-11-12) skips by (shard, ordinal) and does not compare the checksum; unknown values are refused
    summ_uri = card_b["cleaning"]["dedup_skip"]["summary"]
    with open(summ_uri) as fh:
        summ_b = json.load(fh)
    with open(summ_uri, "w") as fh:
        json.dump(dict(summ_b, record_check="ordinal"), fh)
    bl_o = GT.blocklist_for(dataclasses.replace(spec0, sources=(man_b,)), read_text=G.read_text,
                            contamination_root=env["blocklist_root"])
    assert bl_o.dedup_skip(sh[1], 0, p1[1]) == "all" and bl_o.dedup_skip(sh[1], 0, None) == "all"
    stream_o = S.DatasetStream("mmeb/OK-VQA", [S.ShardRef(u) for u in sh], seed=1, blocklist=bl_o, cycle=1,
                               block=1, shuffle_buffer=1)
    got_o = {(r.uri, r.ordinal) for r in (stream_o.read_raw() for _ in range(180 - 3 - 1))}
    assert (sh[1], 0) not in got_o and stream_o.counters["dedup_skipped_records"] == 1
    with open(summ_uri, "w") as fh:
        json.dump(dict(summ_b, record_check="sha256"), fh)
    with pytest.raises(GT.DedupSkipError, match="record_check"):
        GT.blocklist_for(dataclasses.replace(spec0, sources=(man_b,)), read_text=G.read_text,
                         contamination_root=env["blocklist_root"])
    # the loader's DEFAULT factory applies the skip list end to end
    monkeypatch.setattr(GT, "CONTAMINATION_ROOT", env["blocklist_root"])
    cfg = LD.LoaderConfig(seed=3, shares={"mmeb/OK-VQA": 1.0}, schedule_block=10, lookahead_steps=2,
                          interleave_cycle=2, interleave_block=4, run_id="t")
    loader = LD.OpenEmbedLoader([spec], INST, TL.mini_geometries(), cfg, tokenizer=pf.load_tokenizer(), log=None)
    seen, counters = set(), {}
    for _ in range(30):
        b = loader.next_batch()
        seen.update(b["meta"]["row_record_keys"])
        counters = b["meta"]["stream_counters"]
    loader.close()
    # several epochs were read: 3 blocked and 2 dedup-skipped records per epoch
    assert counters["dedup_skipped_records"] >= 2 and abs(counters["blocked"] / 3 - counters["dedup_skipped_records"] / 2) <= 1.5
    assert spec_rows[(sh[2], 30)][0] not in seen                           # the dropped record never ships
    assert spec_rows[(sh[1], 0)][0] in seen                                # its kept twin (shard 0 #0) does


def test_query_pair_cross_drop_and_in_place_to_rewritten_conversion(vqa_env):
    from openembed.datasets_tree import gate as GT
    env = vqa_env
    spec0, ds_dir, man, card, K = _inplace_okvqa(env)
    with open(L.card_uri(ds_dir), "w") as fh:
        json.dump(card, fh)
    rows = _adapt_rows_all(spec0, env["shards"])
    victims = [rec for (u, o), recs in rows.items() for rec in recs if u == env["shards"][2] and 40 <= o < 44]
    qpairs = sorted({H.query_pair(H.row_line(r, 0)) for r in victims})
    build_v2 = os.path.join(env["root"], "builds", "v2")
    os.makedirs(os.path.join(build_v2, "cross_drop"))
    with open(os.path.join(build_v2, "cross_drop", "mmeb__OK-VQA.json"), "w") as fh:
        json.dump({"dataset_id": "mmeb/OK-VQA", "decisions": [
            {"item": 13, "keep_dataset": "mmeb/GQA", "rule": "test", "decided_by": "test",
             "query_pairs": [list(q) for q in qpairs]}]}, fh)
    BD._CTX.clear()
    plan = BD.make_plan("mmeb/OK-VQA", env["snap"], env["snap"], tree_root=env["tree_root"], build_root=build_v2,
                        blocklist_root=env["blocklist_root"], lister=BD._Lister(), n_out=4, build_id="v2",
                        reason="test conversion", log=lambda m: None)
    assert plan["previous_build"]["mode"] == "in_place" and plan["previous_build"]["compare"] is False
    G.write_json(plan["paths"]["plan"], plan)
    report = _build_all(dict(env, build_root=build_v2), plan)
    assert report["passed"], report
    assert report["removed"]["removed_cross_dataset"] == 4 and "previous_build_check" not in report
    tree2 = plan["paths"]["tree_dir"]
    cross = [json.loads(x) for x in open(L.removed_uri(tree2, "duplicates")) if '"cross_dataset"' in x]
    assert len(cross) == 4 and {c["match"] for c in cross} == {"query_pair"} and {c["item"] for c in cross} == {13}
    new_card = json.load(open(L.card_uri(ds_dir)))
    assert new_card["mode"] == "rewritten" and new_card["physical"]["build_id"] == "v2"
    assert new_card["superseded_builds"][0]["mode"] == "in_place" and new_card["superseded_builds"][0]["manifest"] == man
    assert new_card["cleaning"]["removed"]["duplicates_cross_dataset"]["rows_by_keep_dataset"] == {"mmeb/GQA": 4}
    with pytest.raises(BL.BlocklistError, match="not the current build"):              # the in-place manifest is stale
        GT.blocklist_for(dataclasses.replace(spec0, sources=(man,)), read_text=G.read_text,
                         contamination_root=env["blocklist_root"])
    BD._CTX.clear()


def _adapt_rows_all(spec, shards):
    out = {}
    for uri in shards:
        for o, p in enumerate(_payloads(uri)):
            out[(uri, o)] = list(A.adapt(spec, p, instructions=INST, ctx=A.AdapterContext().at(uri, o, {})))
    return out


def test_enrich_loader_reduces_families_in_order(tmp_path):
    import concurrent.futures as cf
    from openembed.datasets_tree import dedup_analysis as DA
    root = str(tmp_path / "tree")
    d = os.path.join(root, L.HASHES_DIRNAME, "_shared", "enrich_train_200Mu")
    os.makedirs(d)
    sha = lambda i: H.sha256_hex(bytes([i % 256]) * 8)  # noqa: E731
    for f in range(3):
        lines = []
        for o in range(5):
            i = f * 5 + o
            ln = {"o": o, "off": 0, "len": 1, "qi": sha(i if i != 7 else 2), "qd": "00" * 32, "qp": i, "qs": 10.0,
                  "f": {"cw": [[0, 100 + i, 0, 900 + i, 0]], "qa_object": [[0, 200 + i, 0, 300, 400 + (i % 2)],
                                                                       [1, 200 + i if i != 3 else 204, 0, 301, 402]]}}
            if i == 4:
                ln["b"] = ["cw"]
            lines.append(ln)
        open(os.path.join(d, f"{f:06d}.tfrecord.jsonl.gz"), "wb").write(H.encode_lines(lines))
    with cf.ThreadPoolExecutor(2) as pool:
        e = DA.load_enrich(root, pool, log=lambda m: None, chunksize=1)
    assert len(e["qi"]) == 15 and e["blocked_any"] == 1
    assert e["fam_stats"]["cw"]["rows"] == 14 and e["fam_stats"]["qa_object"]["rows"] == 30
    assert e["fam_stats"]["qa_object"]["record_key_dups"]["duplicate_rows"] == 15      # 30 rows, 15 distinct keys
    assert set(e["fam_texts"]["cw"].tolist()) == {900 + i for i in range(15) if i != 4}
    assert e["p_sha"].tolist() == e["qi"].tolist() and e["p_row"].tolist() == list(range(15))
    assert len(np.unique(e["qi"])) == 14
