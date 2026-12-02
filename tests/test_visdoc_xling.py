"""openembed.builders.visdoc_xling: export the English questions of a source set, rebuild its rows with translated
questions, the page and the same-document negative unchanged, new dataset ids and keys, eval-overlap drops."""
import io
import json
import os

import pytest

from openembed import records as R
from openembed.builders import visdoc_xling as X


def _png(color):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), color).save(buf, format="PNG")
    return buf.getvalue()


def _source(root, n=4):
    d = os.path.join(root, "visdoc__colpali_pdf_hn")
    os.makedirs(os.path.join(d, "g0"))
    path = os.path.join(d, "g0", "part-00000-of-00001.tfrecord")
    recs = []
    with R.TFRecordShardWriter(path) as w:
        for i in range(n):
            rec = R.RecordV2(dataset_id="visdoc/colpali_pdf_hn", wemm_type="retrieval", task_subtype="q2page",
                             modality_sig="t>i", query_text=f"What is the revenue of company {i} in 2019?",
                             target_image=_png((10 * i + 5, 0, 0)), neg_images=[_png((0, 10 * i + 5, 0))],
                             license="test", provenance=f"src {i}")
            R.assign_keys(rec, source_image=rec.target_image)
            w.write(rec)
            recs.append(rec)
    json.dump({"groups": {"g0": {"rows": n}}, "files": [{"group": "g0", "file": "g0/part-00000-of-00001.tfrecord",
                                                          "rows": n}]},
              open(os.path.join(d, "_COMPLETE.json"), "w"))
    return recs


class _Overlap:
    def __init__(self, hits):
        self.hits = hits

    def text_dropped(self, queries):
        return ["text_exact" if q in self.hits else "" for q in queries]


@pytest.fixture
def env(tmp_path, monkeypatch):
    src = tmp_path / "hn"
    out = tmp_path / "out"
    recs = _source(str(src))
    monkeypatch.setattr(X, "HN_BUILD", str(src))
    monkeypatch.setattr(X, "SOURCES", ("visdoc/colpali_pdf_hn",))
    return recs, str(out)


def test_export_lists_every_question_with_one_language(env):
    recs, out = env
    s = X.run_export(out, 50_000, procs=1, log=lambda m: None)
    rows = [json.loads(l) for l in open(os.path.join(out, "queries.jsonl"))]
    assert s["rows"] == len(rows) == len(recs)
    assert [r["key"] for r in rows] == [int(r.record_key) for r in recs]
    assert [r["query"] for r in rows] == [r.query_text for r in recs]
    assert all(r["lang"] in X.LANGS and r["lang"] == X.lang_for(r["key"]) for r in rows)
    assert {r["file"] for r in rows} == {"part-00000-of-00001.tfrecord"}


def test_build_swaps_the_question_and_keeps_pages(env, monkeypatch):
    recs, out = env
    X.run_export(out, 50_000, procs=1, log=lambda m: None)
    rows = [json.loads(l) for l in open(os.path.join(out, "queries.jsonl"))]
    tr = os.path.join(out, "translations.jsonl")
    with open(tr, "w") as fh:
        for i, r in enumerate(rows):
            ok = i != 3                                    # one rejected translation
            fh.write(json.dumps({"key": r["key"], "src": r["src"], "file": r["file"], "lang": r["lang"], "ok": ok,
                                 "text": f"Quel est le chiffre d'affaires de la société {i} en 2019 ?"}) + "\n")
    hit = "Quel est le chiffre d'affaires de la société 1 en 2019 ?"       # one eval-overlap drop
    monkeypatch.setattr(X, "OVERLAP_FACTORY", lambda: _Overlap({hit}))
    s = X.run_build(out, tr, procs=1, log=lambda m: None)
    target = "visdoc/colpali_pdf_hn_xl"
    assert s[target]["rows"] == 2
    assert s[target]["counts"]["drop:eval_query_text_exact"] == 1
    done = json.load(open(os.path.join(out, "visdoc__colpali_pdf_hn_xl", "_COMPLETE.json")))
    assert done["source_dataset"] == "visdoc/colpali_pdf_hn" and done["rows"] == 2 and len(done["files"]) == 1
    got = list(R.iter_records(os.path.join(out, "visdoc__colpali_pdf_hn_xl", done["files"][0]["file"])))
    by_page = {r.target_image: r for r in recs}
    for g in got:
        src = by_page[g.target_image]
        assert g.dataset_id == target
        assert g.query_text.startswith("Quel est") and g.query_text != src.query_text
        assert g.neg_images == src.neg_images and g.target_image == src.target_image
        assert g.record_key != src.record_key and g.target_key == src.target_key and g.group_key == src.group_key
        assert "translated from English" in g.provenance
        assert R.record_problems(g) == []
