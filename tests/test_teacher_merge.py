"""CPU tests of src/openembed/mining/teacher_merge.py (the similarity-averaging merge of two teacher stores, 2026-10-04).

Pinned:
  * merged cosine of any query / positive pair == the mean of the two teachers' cosines at their prefix widths
    (each prefix re-normalised); merged vectors are unit norm and have width da + db
  * rows = the intersection of the key sets (a row A lacks is left out and counted), one merged part per B part
  * a dataset only B holds: B alone at width da + db, ``kind: "b_only"``
  * label tables merged the same way; vocabulary / identity / shard-fingerprint disagreements are refused
  * ``list-objects`` names both manifests and every _COMPLETE.json, part and label table the merge reads
  * the training-side ``TeacherStore`` loads the merged store (identity, vocabulary and row-count checks pass) and its
    vectors give the averaged cosines
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
if os.path.join(_REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "src"))

from openembed.mining import teacher_merge as M  # noqa: E402

DIM = 16          # stored width of both toy stores
DA = DB = 8       # merged widths (the real merge: 512 + 512 of 1024)


def _unit(x):
    x = np.asarray(x, np.float64)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _write(root, ds, keys, q, p, *, ident="id1", fp="fp1", vocab=None, labels=None, n_parts=2, tid="t"):
    d = os.path.join(root, ds)
    os.makedirs(d, exist_ok=True)
    parts = []
    for i, sl in enumerate(np.array_split(np.arange(len(keys)), n_parts)):
        path = os.path.join(d, f"part-{i:05d}.npz")
        np.savez(path, record_key=keys[sl], q=q[sl].astype(np.float16), p=p[sl].astype(np.float16))
        parts.append(path)
    lab = None
    if labels is not None:
        lab = os.path.join(d, "labels.npz")
        np.savez(lab, labels=labels.astype(np.float16), vocab_sha256=np.asarray(vocab))
    comp = {"dataset_id": ds, "store_dim": DIM, "registry_hash": "reg", "dataset_identity": ident,
            "shards_fingerprint": fp, "n_shards": n_parts, "rows": len(keys), "encoded": len(keys), "parts": parts,
            "labels": lab, "teacher_id": tid, "version": "wemm_teacher_rows_v1", "failures": {},
            "label_vocab": {"sha256": vocab, "n": len(labels)} if vocab else None}
    with open(os.path.join(d, "_COMPLETE.json"), "w") as fh:
        json.dump(comp, fh)
    return comp


def _manifest(root, datasets):
    with open(os.path.join(root, "MANIFEST.json"), "w") as fh:
        json.dump({"complete": [{"dataset_id": ds} for ds in datasets]}, fh)


@pytest.fixture()
def stores(tmp_path):
    rng = np.random.default_rng(0)
    a_root, b_root = str(tmp_path / "a"), str(tmp_path / "b")
    n = 40
    keys = rng.permutation(np.arange(1000, 1000 + n, dtype=np.int64))
    vecs = {k: _unit(rng.normal(size=(n, DIM))) for k in ("aq", "ap", "bq", "bp")}
    la, lb = _unit(rng.normal(size=(5, DIM))), _unit(rng.normal(size=(5, DIM)))
    # dataset X: both stores, A lacks the last 3 rows, labels in both; Y: only B
    _write(a_root, "mmeb/X", keys[:-3], vecs["aq"][:-3], vecs["ap"][:-3], vocab="v1", labels=la, n_parts=3, tid="a")
    _write(b_root, "mmeb/X", keys, vecs["bq"], vecs["bp"], vocab="v1", labels=lb, n_parts=2, tid="b")
    yk = np.arange(5000, 5020, dtype=np.int64)
    ybq, ybp = _unit(rng.normal(size=(20, DIM))), _unit(rng.normal(size=(20, DIM)))
    _write(b_root, "ext/Y", yk, ybq, ybp, ident="idY", fp="fpY", n_parts=1, tid="b")
    _manifest(a_root, ["mmeb/X"])
    _manifest(b_root, ["mmeb/X", "ext/Y"])
    return dict(a=a_root, b=b_root, keys=keys, la=la, lb=lb, yk=yk, ybq=ybq, ybp=ybp, out=str(tmp_path / "out"), **vecs)


def _run(s, datasets=("mmeb/X", "ext/Y")):
    return M.main(["--a", s["a"], "--b", s["b"], "--datasets", *datasets, "--dims", str(DA), str(DB),
                   "--out-dir", s["out"], "--out-uri", s["out"], "--teacher-id", "ens_test"])


def _load_merged(out, ds):
    comp = json.load(open(os.path.join(out, ds, "_COMPLETE.json")))
    ks, qs, ps = [], [], []
    for u in comp["parts"]:
        z = np.load(u)
        ks.append(z["record_key"]), qs.append(z["q"].astype(np.float64)), ps.append(z["p"].astype(np.float64))
    return comp, np.concatenate(ks), np.concatenate(qs), np.concatenate(ps)


def test_merged_cosine_is_the_mean_of_the_teachers_cosines(stores):
    s = stores
    assert _run(s) == 0
    comp, k, q, p = _load_merged(s["out"], "mmeb/X")
    assert comp["kind"] == "ensemble" and comp["store_dim"] == DA + DB and comp["teacher_id"] == "ens_test"
    assert comp["encoded"] == len(s["keys"]) - 3 and comp["failures"]["missing_in_a"] == 3
    assert len(comp["parts"]) == 2                                   # one merged part per B part
    assert set(k.tolist()) == set(s["keys"][:-3].tolist())
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=2e-3)
    pos = {int(x): i for i, x in enumerate(s["keys"])}
    idx = np.asarray([pos[int(x)] for x in k])

    def cos(x, y, w):
        return np.sum(_unit(x[:, :w]) * _unit(y[:, :w]), axis=1)

    for shift in (0, 1, 7):                                          # matched and mismatched query / positive pairs
        j = np.roll(np.arange(len(k)), shift)
        want = 0.5 * (cos(s["aq"][idx], s["ap"][idx[j]], DA) + cos(s["bq"][idx], s["bp"][idx[j]], DB))
        got = np.sum(q * p[j], axis=1)
        assert np.max(np.abs(got - want)) < 4e-3


def test_b_only_dataset_and_labels(stores):
    s = stores
    assert _run(s) == 0
    comp, k, q, p = _load_merged(s["out"], "ext/Y")
    assert comp["kind"] == "b_only" and comp["encoded"] == 20 and "missing_in_a" not in comp["failures"]
    order = np.argsort(k)
    assert np.array_equal(k[order], s["yk"])
    assert np.allclose(q[order], _unit(s["ybq"][:, : DA + DB]), atol=2e-3)
    cx = json.load(open(os.path.join(s["out"], "mmeb/X", "_COMPLETE.json")))
    z = np.load(cx["labels"])
    assert str(z["vocab_sha256"]) == "v1" and z["labels"].shape == (5, DA + DB)
    want = np.concatenate([_unit(s["la"][:, :DA]), _unit(s["lb"][:, :DB])], 1) / np.sqrt(2)
    assert np.allclose(z["labels"].astype(np.float64), want, atol=2e-3)
    man = json.load(open(os.path.join(s["out"], "MANIFEST.json")))
    assert [c["dataset_id"] for c in man["complete"]] == ["mmeb/X", "ext/Y"] and not man["problems"]


def test_refusals(stores):
    s = stores
    path = os.path.join(s["a"], "mmeb/X", "_COMPLETE.json")
    comp = json.load(open(path))
    for field, value in (("dataset_identity", "other"), ("shards_fingerprint", "other"),
                         ("label_vocab", {"sha256": "v2", "n": 5})):
        bad = dict(comp, **{field: value})
        json.dump(bad, open(path, "w"))
        assert _run(s, ("mmeb/X",)) == 1
        man = json.load(open(os.path.join(s["out"], "MANIFEST.json")))
        assert man["problems"] and not man["complete"]
    json.dump(comp, open(path, "w"))
    assert _run(s, ("mmeb/X",)) == 0
    with pytest.raises(M.MergeError):
        M.merge_vectors(np.zeros((2, 4)), np.zeros((2, DIM)), DA, DB)        # A narrower than its prefix
    assert M.main(["--a", s["a"], "--b", s["b"], "--datasets", "mmeb/Nope", "--out-dir", s["out"],
                   "--out-uri", s["out"]]) == 1                              # B does not hold it


def test_list_objects(stores):
    s = stores
    read = M.make_reader(None)
    objs = M.list_objects(s["a"], s["b"], ["mmeb/X", "ext/Y"], read)
    ca = json.load(open(os.path.join(s["a"], "mmeb/X", "_COMPLETE.json")))
    cb = json.load(open(os.path.join(s["b"], "mmeb/X", "_COMPLETE.json")))
    cy = json.load(open(os.path.join(s["b"], "ext/Y", "_COMPLETE.json")))
    want = {os.path.join(s["a"], "MANIFEST.json"), os.path.join(s["b"], "MANIFEST.json"),
            os.path.join(s["a"], "mmeb/X", "_COMPLETE.json"), os.path.join(s["b"], "mmeb/X", "_COMPLETE.json"),
            os.path.join(s["b"], "ext/Y", "_COMPLETE.json"), ca["labels"], cb["labels"],
            *ca["parts"], *cb["parts"], *cy["parts"]}
    assert set(objs) == want


def test_mirror_reader_maps_gs_uris(tmp_path):
    mirror = tmp_path / "m"
    (mirror / "some/path").mkdir(parents=True)
    (mirror / "some/path/f.json").write_text('{"x": 1}')
    read = M.make_reader(str(mirror))
    assert json.loads(read("gs://bucket/some/path/f.json")) == {"x": 1}


def test_training_store_loads_the_merged_store(stores):
    from openembed.teacher_store import TeacherStore
    s = stores
    assert _run(s) == 0

    def local(uri):
        with open(uri, "rb") as fh:
            return fh.read()

    st = TeacherStore(s["out"], ["mmeb/X", "ext/Y"], dim=DA + DB, registry_hash="reg",
                      dataset_identities={"mmeb/X": "id1", "ext/Y": "idY"},
                      shards_fingerprints={"mmeb/X": "fp1", "ext/Y": "fpY"}, label_vocab_sha256={"mmeb/X": "v1"},
                      reader=local, log=None)
    assert st.label_vectors("mmeb/X").shape == (5, DA + DB)
    assert st.fingerprint()["datasets"]["mmeb/X"]["teacher_id"] == "ens_test"

    class Row:
        def __init__(self, k):
            self.record_key, self.teacher_q, self.teacher_p = int(k), None, None

    rows = [Row(x) for x in s["keys"]]
    assert st.attach("mmeb/X", rows) == len(s["keys"]) - 3              # the rows A lacks stay out
    r = next(r for r in rows if r.teacher_q is not None)
    i = int(np.flatnonzero(s["keys"] == r.record_key)[0])
    want = 0.5 * ((_unit(s["aq"][i:i + 1, :DA]) @ _unit(s["ap"][i:i + 1, :DA]).T).item()
                  + (_unit(s["bq"][i:i + 1, :DB]) @ _unit(s["bp"][i:i + 1, :DB]).T).item())
    got = float(r.teacher_q.astype(np.float64) @ r.teacher_p.astype(np.float64))
    assert abs(got - want) < 4e-3


def test_duplicate_keys_in_a_are_kept_once_when_identical(stores):
    s = stores
    path = os.path.join(s["a"], "mmeb/X", "part-00000.npz")
    z = dict(np.load(path))
    dup = {k: np.concatenate([v, v[:2]]) for k, v in z.items()}      # the first two rows once more
    np.savez(path, **dup)
    assert _run(s, ("mmeb/X",)) == 0
    comp, k, q, p = _load_merged(s["out"], "mmeb/X")
    assert comp["encoded"] == len(s["keys"]) - 3
    bad = dict(dup)
    bad["q"] = bad["q"].copy()
    bad["q"][-1] = -bad["q"][-1]                                      # a duplicate key with another vector
    np.savez(path, **bad)
    assert _run(s, ("mmeb/X",)) == 1

