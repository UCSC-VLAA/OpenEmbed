"""Mining P0-a: pools, the false-negative filter, side-car objects and the loader hook (CPU, synthetic data)."""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import negatives as N  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.mining import pools as P  # noqa: E402
from openembed.mining import sidecar as SC  # noqa: E402
from openembed.registry import load_registry_module  # noqa: E402

MOD = load_registry_module()
SPECS = {s.name: s for s in MOD.REGISTRY}


def _rec(ds, sig, qimg, qtext, target, key_img=None):
    rec = R.RecordV2(dataset_id=ds, wemm_type="qa", task_subtype="x", modality_sig=sig, query_image=qimg,
                     query_text=qtext, target_text=target)
    return R.assign_keys(rec, source_image=key_img or qimg)


def _write_shard(path, recs):
    with R.TFRecordShardWriter(path) as w:
        for r in recs:
            w.write(r)


# --------------------------------------------------------------------------- pools
def test_pool_parts_merge_deterministically_and_labels_pool_keeps_vocab_order(tmp_path):
    a, b = P.PoolPart(), P.PoolPart()
    for t in ("Yes", "no", "  yes ", "Red car"):
        a.add(t)
    for t in ("NO", "blue", "red  car"):
        b.add(t)
    m1 = P.Pool.from_parts("d", [a, b])
    m2 = P.Pool.from_parts("d", [b, a])
    assert m1.to_json() == m2.to_json() and m1.sha256() == m2.sha256()
    assert m1.norms == ["blue", "no", "red car", "yes"]
    assert m1.texts == ["blue", "NO", "Red car", "Yes"]          # smallest raw variant represents a norm
    assert m1.counts == [1, 2, 2, 2] and m1.rows == 7
    vocab = N.LabelVocab("d", ("Yes", "No"))
    lp = P.Pool.from_vocab("d", vocab, [a, b])
    assert lp.texts[:2] == ["Yes", "No"] and lp.n_vocab == 2 and lp.n_extra == 2
    assert lp.norms == ["yes", "no", "blue", "red car"] and lp.counts == [2, 2, 1, 2]
    back = P.Pool.from_json(json.loads(json.dumps(lp.to_json())))
    assert back.sha256() == lp.sha256() and back.index["red car"] == 3


def test_read_shard_yields_loss_query_keys(tmp_path):
    img1, img2 = b"\xff\xd8img1", b"\xff\xd8img2"
    recs = [_rec("mmeb/GQA", "it>t", img1, "What color?", "red"), _rec("mmeb/GQA", "it>t", img1, "what  COLOR?", "Red."),
            _rec("mmeb/GQA", "it>t", img1, "Is it big?", "yes"), _rec("mmeb/GQA", "it>t", img2, "What color?", "blue"),
            _rec("mmeb/OTHER", "it>t", img2, "x", "y")]
    path = str(tmp_path / "s.tfrecord")
    _write_shard(path, recs)
    rows = list(P.read_shard("mmeb/GQA", path, 3, verify="full"))
    assert [q.ordinal for q, _ in rows] == [0, 1, 2, 3] and all(q.shard == 3 for q, _ in rows)
    q0, q1, q2, q3 = (q for q, _ in rows)
    assert q0.q_key == q1.q_key != q2.q_key                      # same image + same normalized question
    assert q0.group_key == q1.group_key == q2.group_key != q3.group_key
    assert q0.target_norm == "red" and q1.target_norm == "red." and q2.target_norm == "yes"
    assert {q.record_key for q, _ in rows} == {r.record_key for r in recs[:4]}


# --------------------------------------------------------------------------- filter
def test_select_negatives_filter_rule():
    scores = np.array([0.90, 0.88, 0.86, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20], np.float32)
    pos = 0
    sel = P.select_negatives(scores, pos, exclude=[2], same_image=[3], top_k=8, keep=3)
    # thr = min(0.95*0.9, 0.89) = 0.855: idx1 (0.88) and idx2 (excluded) dropped, idx3 (0.80) kept + flagged
    assert sel.top_ids.tolist() == list(range(8)) and sel.thr == pytest.approx(0.855)
    assert sel.neg_ids == [3, 4, 5] and sel.neg_scores == pytest.approx([0.80, 0.70, 0.60], abs=1e-6)
    assert sel.n_same_query_dropped == 1 and sel.n_fn_dropped == 1 and sel.same_image_ids == [3]
    assert sel.pos_rank == 1
    # positive not the best: exact rank among non-excluded candidates
    sel2 = P.select_negatives(scores, 4, exclude=[0, 1], top_k=100, keep=20)
    assert sel2.pos_rank == 3 and sel2.neg_ids == [5, 6, 7, 8, 9] and 2 not in sel2.neg_ids and 3 not in sel2.neg_ids
    # negative s_pos: min() handles the sign correctly
    sel3 = P.select_negatives(np.array([-0.5, -0.2, -0.9]), 0, keep=20)
    assert sel3.thr == pytest.approx(-0.51) and sel3.neg_ids == [2]
    with pytest.raises(ValueError):
        P.select_negatives(scores, 42)


def test_entry_json_is_a_valid_mined_entry_and_round_trips_through_the_loader_reader(tmp_path):
    pool = P.Pool("d", "answers", ["a", "b", "c", "d"], ["a", "b", "c", "d"], [1, 1, 1, 1])
    sel = P.select_negatives(np.array([0.9, 0.5, 0.4, 0.3]), 0, keep=2)
    line = json.dumps(P.entry_json(1234, sel, pool, pos_idx=0, excluded=[]))
    side = N.JsonlMinedSidecar([line])
    e = side.get(1234)
    assert e is not None and not N.validate_mined_entry(e)
    assert e.neg_texts == ("b", "c") and e.top_ids == (0, 1, 2, 3) and e.pos_score == pytest.approx(0.9)
    obj = json.loads(line)
    assert obj["pos_rank"] == 1 and obj["pos_idx"] == 0 and obj["thr"] == pytest.approx(0.855)


# --------------------------------------------------------------------------- side-car objects + loader hook
def _make_sidecar_dir(root, ds, entries, *, teacher="t", pool_sha="p", dataset_rows=None):
    d = os.path.join(root, ds)
    os.makedirs(d, exist_ok=True)
    lines = "\n".join(json.dumps(e) for e in entries) + "\n"
    data = lines.encode("utf-8")
    with open(os.path.join(d, "sidecar.jsonl"), "wb") as fh:
        fh.write(data)
    comp = SC.complete_record(ds, data, rows=len(entries), dataset_rows=dataset_rows or len(entries), teacher_id=teacher,
                              pool_sha256=pool_sha, pool_size=3, registry_hash="r", gate={"pass": True})
    with open(os.path.join(d, "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh)
    return comp


def test_sidecar_load_verifies_complete_json(tmp_path):
    root = str(tmp_path / "mined")
    entries = [{"record_key": 1, "neg_texts": ["x"], "neg_text_scores": [0.5], "pos_score": 0.9, "top_ids": [0, 1], "top_scores": [0.9, 0.5]},
               {"record_key": 2, "neg_texts": [], "pos_score": 0.8}]
    comp = _make_sidecar_dir(root, "mmeb/OK-VQA", entries)
    assert comp["coverage"] == 1.0 and comp["sidecar"]["sha256"] == hashlib.sha256(open(os.path.join(root, "mmeb/OK-VQA/sidecar.jsonl"), "rb").read()).hexdigest()
    side, got = SC.load_sidecar("mmeb/OK-VQA", root)
    assert len(side) == 2 and side.get(1).neg_texts == ("x",) and got["teacher_id"] == "t"
    with open(os.path.join(root, "mmeb/OK-VQA/sidecar.jsonl"), "a") as fh:            # tampered side-car
        fh.write(json.dumps({"record_key": 3}) + "\n")
    with pytest.raises(ValueError, match="sha256"):
        SC.load_sidecar("mmeb/OK-VQA", root)
    side, _ = SC.load_sidecar("mmeb/OK-VQA", root, verify=False) if False else (None, None)  # verify=False still checks rows
    with pytest.raises(ValueError, match="rows"):
        SC.load_sidecar("mmeb/OK-VQA", root, verify=False)


def test_default_mined_sidecars_and_env_root(tmp_path, monkeypatch):
    root = str(tmp_path / "mined")
    monkeypatch.setenv("OPENEMBED_MINED_ROOT", root)
    assert SC.mined_root() == root and SC.sidecar_uri("mmeb/GQA") == f"{root}/mmeb/GQA/sidecar.jsonl"
    spec = dataclasses.replace(SPECS["mmeb/GQA"], neg_primary="mined", neg_fallback=None, k_train_text=7)
    other = SPECS["mmeb/OK-VQA"]
    _make_sidecar_dir(root, "mmeb/GQA", [{"record_key": 7, "neg_texts": ["n1", "n2"]}])
    sides, fp = SC.default_mined_sidecars([spec, other])
    assert list(sides) == ["mmeb/GQA"] and sides["mmeb/GQA"].get(7).neg_texts == ("n1", "n2")
    assert fp["mmeb/GQA"]["rows"] == 1 and len(fp["mmeb/GQA"]["sha256"]) == 64
    missing = dataclasses.replace(other, neg_primary="mined", k_train_text=7)
    with pytest.raises(FileNotFoundError):
        SC.default_mined_sidecars([missing])


def test_select_negatives_combines_mined_with_label_pool_semantics():
    """CLS after mining: primary mined (explicit hardest labels), fallback label_pool (step-level columns)."""
    spec = dataclasses.replace(SPECS["mmeb/VOC2007"], neg_primary="mined", neg_fallback="label_pool", k_train_text=7)
    assert N.label_pool_active(spec)
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="i>t", query_image=b"\xff\xd8x", target_text="cat"))
    entry = N.MinedEntry(record_key=rec.record_key, neg_texts=tuple(f"l{i}" for i in range(20)),
                         neg_text_scores=tuple(0.5 - i * 0.01 for i in range(20)))
    sel = N.select_negatives(spec, rec, mined=entry)
    assert sel.texts == [f"l{i}" for i in range(7)] and sel.images == []
    miss = N.select_negatives(spec, rec, mined=None)
    assert miss.texts == [] and miss.stats.get("mined_miss") == 1     # label pool columns still come from the packer


def test_loader_resolves_sidecars_from_the_mined_root(tmp_path, monkeypatch):
    """OpenEmbedLoader built without ``mined=`` loads the side-car of every ``mined`` dataset, ships the mined
    negatives (counted in the row stats) and records the side-car sha256 in its fingerprint."""
    from openembed import loader as LD
    from openembed import prompt_format as pf
    from openembed.geometry import Geometry, default_bucket_lengths
    ds = "sim/mined_vqa"
    spec = dataclasses.replace(SPECS["mmeb/OK-VQA"], name=ds, adapter="v2native", layout=None, legacy_prefix="",
                               sources=(str(tmp_path / "shards" / "*.tfrecord"),), neg_primary="mined",
                               neg_fallback="neg_texts", k_train_text=7, rows=8, rows_exact=True, geometry="it2t")
    from PIL import Image
    import io
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), (10, 20, 30)).save(buf, format="JPEG")
    img = buf.getvalue()
    recs = []
    for i in range(8):
        r = R.RecordV2(dataset_id=ds, wemm_type=spec.wemm_type, task_subtype=spec.task_subtype, modality_sig="it>t",
                       query_image=img, query_text=f"question {i}?", target_text=f"answer {i}", neg_texts=[f"curated {i}"])
        recs.append(R.assign_keys(r, source_image=img))
    os.makedirs(tmp_path / "shards")
    _write_shard(str(tmp_path / "shards" / "part-0.tfrecord"), recs)
    root = str(tmp_path / "mined")
    monkeypatch.setenv("OPENEMBED_MINED_ROOT", root)
    entries = [{"record_key": r.record_key, "neg_texts": [f"mined {i} {j}" for j in range(10)],
                "neg_text_scores": [0.6 - 0.01 * j for j in range(10)], "pos_score": 0.9} for i, r in enumerate(recs[:6])]
    _make_sidecar_dir(root, ds, entries, dataset_rows=8)
    tok = pf.load_tokenizer()
    geo = Geometry("it2t", rows=4, cols=64, n_bins=8, bin_len=4096, max_docs=80, n_shards=1, max_text_tokens=512,
                   vision_buckets=tuple((p, 16) for p in default_bucket_lengths(256)), image_max_tokens=256).validate()
    cfg = LD.LoaderConfig(shares={ds: 1.0}, run_id="t", allow_incomplete_blocklists=True, lookahead_steps=1,
                          candidate_margin=0.0)
    from openembed.contamination import blocklist as BL
    empty_root = str(tmp_path / "bl")
    os.makedirs(empty_root)
    ld = LD.OpenEmbedLoader([spec], MOD.INSTRUCTIONS, {"it2t": geo}, cfg, tokenizer=tok,
                       blocklist_factory=lambda name: BL.DatasetBlocklist(name, root=empty_root), log=None)
    assert list(ld.mined) == [ds] and len(ld.mined[ds]) == 6
    fp = ld.fingerprint()
    assert fp["mined_sidecars"][ds]["rows"] == 6 and len(fp["mined_sidecars"][ds]["sha256"]) == 64
    n_mined = n_fallback = 0
    seen = set()
    for _ in range(4):
        b = ld.next_batch()
        for row in ld._ds[ds].packer_last_rows if hasattr(ld._ds[ds], "packer_last_rows") else []:
            pass
        seen.update(k for k in b["meta"]["row_uids"])
        stats = b["meta"]["counts"]
        assert stats["rows_valid"] > 0
    ld.close()
    # explicit check through the processor path the loader uses
    from openembed.loader import process_raw_batch
    w = ld._inline_worker
    payload = R.encode_example(recs[0])
    (key, rows, rejected, _), = process_raw_batch(ds, [((0, 0, 0), "u", 0, payload, {}, ())], w)
    assert rows and rows[0].stats["n_neg_text"] == 7 and "mined_miss" not in rows[0].stats
    payload = R.encode_example(recs[7])                                      # no side-car entry: fallback
    (key, rows, rejected, _), = process_raw_batch(ds, [((0, 0, 7), "u", 7, payload, {}, ())], w)
    assert rows and rows[0].stats["n_neg_text"] == 1 and rows[0].stats["mined_miss"] == 1


# --------------------------------------------------------------------------- judge parsing / summary (no model)
def test_judge_parsers_and_summary_gate():
    from openembed.mining import judge as J
    assert J.parse_verdict('{"answers": "yes", "related": "no"}') == (True, False)
    assert J.parse_verdict('Sure. answers: no, related: yes') == (False, True)
    assert J.parse_verdict("maybe") is None
    assert J.parse_related('{"type_of_A": "US state", "type_of_B": "US state", "related": "yes"}') == (True, "US state", "US state")
    assert J.parse_related("related: no") == (False, "", "")
    assert J.parse_related("") is None
    mk = lambda kind, a, r, rank=0, same=False: {"kind": kind, "answers": a, "related": r, "neg_rank": rank, "neg_same_image": same}  # noqa: E731
    res = [mk("ctrl_positive", True, True)] * 10 + [mk("ctrl_unrelated", False, False)] * 10
    res += [mk("real", False, True, rank=i % 7) for i in range(50)] + [mk("real", False, False)] * 46 + [mk("real", True, False, same=True)] * 4
    s = J.summarize(res)
    assert s["controls"]["judge_usable"] and s["n_real"] == 100
    assert s["false_negative_rate"] == pytest.approx(0.04) and s["effective_hard_rate"] == pytest.approx(0.50)
    assert s["gate"]["PASS"] and s["same_image_negatives"] == {"n": 4, "false_negative_rate": 1.0}
    bad = [mk("ctrl_positive", False, True)] * 10 + [mk("ctrl_unrelated", False, False)] * 10 + [mk("real", False, True)] * 100
    assert not J.summarize(bad)["controls"]["judge_usable"] and not J.summarize(bad)["gate"]["PASS"]
    weak = [mk("ctrl_positive", True, True)] * 10 + [mk("ctrl_unrelated", False, False)] * 10 + [mk("real", False, False)] * 100
    assert J.summarize(weak)["gate"] == {"fn_le_8pct": True, "hard_ge_45pct": False, "PASS": False}


# --------------------------------------------------------------------------- P0-b: image candidates
def _img_rec(ds, sig, qimg, qtext, timg, negs=()):
    rec = R.RecordV2(dataset_id=ds, wemm_type="retrieval", task_subtype="x", modality_sig=sig, query_image=qimg,
                     query_text=qtext, target_image=timg, neg_images=list(negs))
    return R.assign_keys(rec, source_image=qimg or timg)


def test_image_pool_parts_merge_owner_dhash_and_near_duplicates():
    a, b = P.ImagePoolPart(), P.ImagePoolPart()
    a.add("c1", 3, 10, "ff" * 32)
    a.add("c2", 3, 11, "00" * 32)
    b.add("c1", 1, 5, "ff" * 32)            # earlier occurrence -> becomes the owner
    b.add("c3", 1, 6, "")                   # undecodable image: no dhash
    b.add("c4", 1, 7, "0f" + "00" * 31)     # 4 bits away from c2
    pool = P.ImagePool.from_parts("d", [a, b])
    pool2 = P.ImagePool.from_parts("d", [b, a])
    assert pool.sha256() == pool2.sha256() and pool.ids == ["c1", "c2", "c3", "c4"]
    assert pool.owner_shard[pool.index["c1"]] == 1 and pool.owner_ordinal[pool.index["c1"]] == 5
    assert pool.counts[pool.index["c1"]] == 2 and pool.rows == 5
    assert pool.dhash[pool.index["c3"]] == ""
    assert pool.near_duplicates(pool.index["c2"], range(len(pool))) == [pool.index["c4"]]
    assert pool.near_duplicates(pool.index["c3"], range(len(pool))) == []          # no dhash -> never near
    back = P.load_pool_json(json.loads(json.dumps(dict(pool.to_json(), sha256="x"))))
    assert isinstance(back, P.ImagePool) and back.sha256() == pool.sha256()


def test_read_shard_image_kind_yields_cand_ids_and_exclusions(tmp_path):
    q1, t1, t2, n1 = b"\xff\xd8q1", b"\xff\xd8t1", b"\xff\xd8t2", b"\xff\xd8n1"
    recs = [_img_rec("mmeb/CIRR", "it>i", q1, "make it red", t1, negs=[n1]),
            _img_rec("mmeb/MSCOCO_t2i", "t>i", b"", "a cat on a mat", t2)]      # other dataset: skipped, ordinal kept
    path = str(tmp_path / "s.tfrecord")
    _write_shard(path, recs)
    rows = list(P.read_shard("mmeb/CIRR", path, 2, verify="full", kind="images"))
    assert [q.ordinal for q, _ in rows] == [0]
    q0, rec0 = rows[0]
    assert q0.target_norm == P.image_cand_id(t1) and rec0.target_image == t1
    assert set(q0.exclude_cands) == {P.image_cand_id(q1), P.image_cand_id(n1)}
    rows = list(P.read_shard("mmeb/MSCOCO_t2i", path, 2, verify="full", kind="images"))
    assert len(rows) == 1 and rows[0][0].exclude_cands == () and rows[0][0].target_norm == P.image_cand_id(t2)


def test_select_negatives_drops_near_duplicates_and_keeps_at_most_eight_images():
    scores = np.array([0.90, 0.88, 0.87, 0.86, 0.85, 0.84, 0.83, 0.82, 0.81, 0.80, 0.79, 0.50])
    sel = P.select_negatives(scores, pos_idx=0, exclude=[1], same_image=(), keep=P.KEEP_IMAGE, near_dup=[2, 3])
    assert sel.n_same_query_dropped == 1 and sel.n_near_dup_dropped == 2 and sel.near_dup_ids == [2, 3]
    assert sel.pos_rank == 1                                         # near-duplicates do not outrank the positive
    assert sel.neg_ids == [4, 5, 6, 7, 8, 9, 10, 11][:8] and len(sel.neg_ids) <= P.KEEP_IMAGE
    assert all(s < sel.thr for s in sel.neg_scores)


def test_entry_json_images_is_a_valid_mined_entry():
    pool = P.ImagePool("d", ["a", "b", "c"], [0, 1, 1], [7, 3, 4], [1, 1, 1], ["", "", ""])
    scores = np.array([0.9, 0.7, 0.6])
    sel = P.select_negatives(scores, 0, keep=P.KEEP_IMAGE)
    e = P.entry_json_images(42, sel, pool, ["gs://b/s0.tfrecord", "gs://b/s1.tfrecord"], pos_idx=0, excluded=[])
    assert e["neg_image_refs"] == ["gs://b/s1.tfrecord#3", "gs://b/s1.tfrecord#4"] and e["neg_image_ids"] == [1, 2]
    ent = N.MinedEntry.from_json(json.loads(json.dumps(e)))
    assert not N.validate_mined_entry(ent) and ent.neg_image_refs == tuple(e["neg_image_refs"]) and ent.neg_texts == ()


def test_judge_images_parser_jobs_and_gate():
    from openembed.mining import judge_images as JI
    assert JI.parse_verdict("MATCH: no; RELATED: yes; REASON: same kind of dog") == (False, True)
    assert JI.parse_verdict("match: Yes ; related: no") == (True, False)
    assert JI.parse_verdict("I think so") is None
    rows = [{"dataset_id": "d", "record_key": i, "neg_image_b64": "n", "positive_b64": "p", "unrelated_b64": "u",
             "neg_rank": i % 3} for i in range(10)]
    jobs = JI.build_jobs(rows, n=4, controls=2, rng=__import__("random").Random(0))
    kinds = collections.Counter(j["kind"] for j in jobs)
    assert kinds == {"real": 4, "ctrl_positive": 2, "ctrl_unrelated": 2}
    res = ([{"kind": "ctrl_positive", "match": True, "related": True, "neg_rank": -1}] * 5
           + [{"kind": "ctrl_unrelated", "match": False, "related": False, "neg_rank": -1}] * 5
           + [{"kind": "real", "match": False, "related": True, "neg_rank": 0}] * 9
           + [{"kind": "real", "match": True, "related": True, "neg_rank": 1}] * 1)
    s = JI.summarize(res)
    assert s["controls"]["judge_usable"] and abs(s["false_negative_rate"] - 0.1) < 1e-9 and s["effective_hard_rate"] == 0.9
    assert s["gate"]["hard_ge_45pct"] and not s["gate"]["fn_le_8pct"] and not s["gate"]["PASS"]


# --------------------------------------------------------------------------- P0-b delivery (inline_images)
def _inline_dataset(tmp_path, n_shards=2, per_shard=4):
    """A tiny local stand-in for a tree build: shards, a pool over their target images and a plan."""
    from openembed.mining import inline_images as II

    ds = "mmeb/Fake_t2i"
    tree = tmp_path / "tree"
    ds_dir = tree / "image_text" / "mmeb" / "Fake_t2i"
    (ds_dir / "shards").mkdir(parents=True)
    uris, ids, own_s, own_o, recs_by_shard = [], [], [], [], []
    for k in range(n_shards):
        recs = []
        for i in range(per_shard):
            img = f"IMAGE-{k}-{i}".encode() * 4
            rec = R.RecordV2(dataset_id=ds, wemm_type="retrieval", task_subtype="t2i", modality_sig="t>i",
                             query_text=f"a photo of {k}-{i}", target_image=img)
            recs.append(R.assign_keys(rec, source_image=img))
            ids.append(P.image_cand_id(img))
            own_s.append(k)
            own_o.append(i)
        path = str(ds_dir / "shards" / f"part-{k:05d}-of-{n_shards:05d}.tfrecord")
        _write_shard(path, recs)
        uris.append(path)
        recs_by_shard.append(recs)
    order = sorted(range(len(ids)), key=lambda i: ids[i])
    pool = P.ImagePool(ds, [ids[i] for i in order], [own_s[i] for i in order], [own_o[i] for i in order],
                       [1] * len(ids), [""] * len(ids), rows=len(ids))
    plan = {"schema": II.TOOL_VERSION, "dataset_id": ds, "ds_dir": str(ds_dir), "tree_root": str(tree),
            "src_build": "v1", "src_manifest": str(ds_dir / "manifest.txt"), "src_shards": uris,
            "out_build": "v2", "out_dir": str(ds_dir / "v2"), "out_manifest": str(ds_dir / "v2" / "manifest.txt"),
            "k": 2, "keep_existing": True, "verify_cand_id": True, "hashes": "skip",
            "mining_version": "m", "teacher_id": "t", "registry_hash": "r",
            "sidecar": {}, "pool": {}, "gate": {}, "needed": {}, "use": {}, "scores": {}}
    return II, plan, recs_by_shard, pool


def test_inline_images_appends_mined_negatives_and_keeps_every_other_field(tmp_path):
    II, plan, recs, pool = _inline_dataset(tmp_path)
    # row 0 of shard 0 gets the two images that live at shard 1 ordinals 0 and 2
    picks = [(1, 0), (1, 2)]
    keys = [pool.ids[pool.index[P.image_cand_id(recs[s][o].target_image)]] for s, o in picks]
    plan["needed"] = {k: list(p) for k, p in zip(keys, picks)}
    plan["use"] = {str(recs[0][0].record_key): keys}
    plan["scores"] = {str(recs[0][0].record_key): [0.9, 0.8]}
    work = str(tmp_path / "work")
    os.makedirs(os.path.join(work, "out"))
    os.makedirs(os.path.join(work, "stats"))

    idx = II.collect(plan, work)
    assert idx["images"] == 2
    res = II.write_shard(plan, 0, work, II.Blobs(work), commit=False, verify="full")
    assert res["rows"] == 4 and res["rows_with_mined"] == 1 and res["negatives_added"] == 2
    assert res["neg_images_max"] == 2 and res["rows_with_neg_images"] == 1

    out = list(R.iter_records(os.path.join(work, "out", os.path.basename(plan["src_shards"][0]))))
    assert [r.record_key for r in out] == [r.record_key for r in recs[0]]          # order and keys preserved
    assert [bytes(b) for b in out[0].neg_images] == [recs[1][0].target_image, recs[1][2].target_image]
    assert all(not r.neg_images for r in out[1:])
    for new, old in zip(out, recs[0]):                                             # nothing else moved
        for f, _k, _c in R.FIELDS:
            if f not in ("neg_images", "neg_scores"):
                assert getattr(new, f) == getattr(old, f), f
        assert not R.record_problems(new, check_keys=True)


def test_inline_images_refuses_a_candidate_whose_bytes_are_not_the_pool_image(tmp_path):
    II, plan, recs, pool = _inline_dataset(tmp_path)
    plan["needed"] = {"0" * 64: [1, 0]}                                            # wrong sha256 for that owner
    plan["use"] = {str(recs[0][0].record_key): ["0" * 64]}
    work = str(tmp_path / "work")
    os.makedirs(os.path.join(work, "out"))
    with pytest.raises(SystemExit, match="pool candidate"):
        II.collect(plan, work)


def test_inline_images_keeps_an_existing_negative_first_and_can_replace_it(tmp_path):
    II, plan, recs, pool = _inline_dataset(tmp_path)
    curated = b"CURATED-NEGATIVE-IMAGE"
    rec = recs[0][0]
    rec.neg_images = [curated]
    _write_shard(plan["src_shards"][0] + ".tmp", recs[0])
    os.replace(plan["src_shards"][0] + ".tmp", plan["src_shards"][0])
    key = pool.ids[pool.index[P.image_cand_id(recs[1][0].target_image)]]
    plan["needed"] = {key: [1, 0]}
    plan["use"] = {str(rec.record_key): [key]}
    work = str(tmp_path / "work")
    os.makedirs(os.path.join(work, "out"))
    os.makedirs(os.path.join(work, "stats"))
    II.collect(plan, work)
    II.write_shard(plan, 0, work, II.Blobs(work), commit=False, verify="full")
    out = list(R.iter_records(os.path.join(work, "out", os.path.basename(plan["src_shards"][0]))))
    assert [bytes(b) for b in out[0].neg_images] == [curated, recs[1][0].target_image]

    plan["keep_existing"] = False
    os.remove(os.path.join(work, "stats", os.path.basename(plan["src_shards"][0]) + ".json"))
    II.write_shard(plan, 0, work, II.Blobs(work), commit=False, verify="full")
    out = list(R.iter_records(os.path.join(work, "out", os.path.basename(plan["src_shards"][0]))))
    assert [bytes(b) for b in out[0].neg_images] == [recs[1][0].target_image]


def test_inline_images_drops_a_negative_that_is_the_positive_or_a_duplicate(tmp_path):
    II, plan, recs, pool = _inline_dataset(tmp_path)
    rec = recs[0][1]
    own = pool.ids[pool.index[P.image_cand_id(rec.target_image)]]                  # the row's own target image
    other = pool.ids[pool.index[P.image_cand_id(recs[1][1].target_image)]]
    plan["needed"] = {own: [0, 1], other: [1, 1]}
    plan["use"] = {str(rec.record_key): [own, other, other]}                       # positive + duplicate
    plan["k"] = 3
    work = str(tmp_path / "work")
    os.makedirs(os.path.join(work, "out"))
    os.makedirs(os.path.join(work, "stats"))
    II.collect(plan, work)
    res = II.write_shard(plan, 0, work, II.Blobs(work), commit=False, verify="full")
    assert res["negatives_added"] == 1
    assert res["dropped"] == {"equals_positive": 1, "duplicate": 1, "not_collected": 0}


def test_inline_images_parse_ref():
    from openembed.mining import inline_images as II
    assert II.parse_ref("gs://b/d/part-00003-of-00016.tfrecord#417") == ("gs://b/d/part-00003-of-00016.tfrecord", 417)
    for bad in ("gs://b/s.tfrecord", "gs://b/s.tfrecord#", "#4", "gs://b/s.tfrecord#x"):
        with pytest.raises(ValueError):
            II.parse_ref(bad)


def test_judge_images_gate_divides_the_false_negative_rate_by_the_measured_sensitivity():
    from openembed.mining import judge_images as JI
    # a blunt judge: it recognises only 60% of known positives, so 6% measured false negatives are really 10%
    res = ([{"kind": "ctrl_positive", "match": True, "related": True, "neg_rank": -1}] * 6
           + [{"kind": "ctrl_positive", "match": False, "related": True, "neg_rank": -1}] * 4
           + [{"kind": "ctrl_unrelated", "match": False, "related": False, "neg_rank": -1}] * 10
           + [{"kind": "real", "match": True, "related": True, "neg_rank": 0}] * 6
           + [{"kind": "real", "match": False, "related": True, "neg_rank": 0}] * 94)
    s = JI.summarize(res)
    assert s["sensitivity"] == 0.6 and s["controls"]["judge_usable"]           # above the 0.50 floor
    assert abs(s["false_negative_rate"] - 0.06) < 1e-9                         # would have passed the raw 8% gate
    assert abs(s["false_negative_rate_corrected"] - 0.10) < 1e-9 and not s["gate"]["fn_le_8pct"]
    blind = [dict(r, match=False) for r in res if r["kind"] == "ctrl_positive"] + \
            [r for r in res if r["kind"] != "ctrl_positive"]
    assert not JI.summarize(blind)["controls"]["judge_usable"]                 # 0% sensitivity is not usable
