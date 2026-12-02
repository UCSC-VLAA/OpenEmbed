"""openembed.builders.ood_twins: overlap groups, planners and the record build, on synthetic rows."""
import io
import json
import os

import pytest

from openembed import records as R
from openembed.builders import ood_twins as T

PIL = pytest.importorskip("PIL.Image")


def jpeg(color, size=(24, 16)) -> bytes:
    buf = io.BytesIO()
    PIL.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def write(path, data: bytes) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        fh.write(data)
    return str(path)


def eval_rows_oven():
    # row 0: positive entity Q1, distractor Q2; row 1: positive Q3, distractor Q1
    return [
        {"qry_text": "What is the name of this place?", "qry_img_path": "OVEN/oven_09.jpg",
         "tgt_text": ["Alpha. first", "Beta. second"], "tgt_img_path": ["OVEN/Q1.jpg", "OVEN/Q2.jpg"]},
        {"qry_text": "What is this?", "qry_img_path": "OVEN/oven_10.jpg",
         "tgt_text": ["Gamma. third", "Alpha. first"], "tgt_img_path": ["OVEN/Q3.jpg", "OVEN/Q1.jpg"]},
    ]


def test_eval_index_roles_and_ids():
    ev = T.eval_index_from_rows("OVEN", eval_rows_oven())
    assert ev.rows == 2
    assert ev.query_ids == {"oven_09", "oven_10"}
    assert ev.pos_ids == {"Q1", "Q3"}
    assert ev.cand_ids == {"Q1", "Q2", "Q3"}
    assert ev.pos_texts == {"alpha. first", "gamma. third"}
    assert "beta. second" in ev.cand_texts and "beta. second" not in ev.pos_texts


def test_eval_id_strips_the_wikiss_prefix_only_for_that_task():
    assert T.eval_id("Wiki-SS-NQ/image_16472.jpg", "Wiki-SS-NQ") == "16472"
    assert T.eval_id("Country211/image_s0006086.jpg", "Country211") == "image_s0006086"


def test_overlap_group_prefers_the_strongest_overlap():
    ev = T.eval_index_from_rows("OVEN", eval_rows_oven())
    assert T.overlap_group(pos_ids=["Q1"], ev=ev) == "g2"
    assert T.overlap_group(pos_ids=["Q2"], ev=ev) == "g1"
    assert T.overlap_group(pos_ids=["Q9"], ev=ev) == "g0"
    assert T.overlap_group(pos_ids=["Q9"], pos_texts=["beta. second"], ev=ev) == "g1"
    assert T.overlap_group(pos_ids=["Q9"], side_ids=["Q2"], ev=ev) == "g1"      # a reference image among candidates
    assert T.overlap_group(pos_ids=[""], ev=ev) == "g0"                         # empty ids never match


def test_query_is_eval_uses_text_for_text_queries_and_the_image_otherwise():
    ev = T.eval_index_from_rows("OVEN", eval_rows_oven())
    ev.query_sha.add("abc")
    assert T.query_is_eval(text="what is THIS?", sig="t>it", ev=ev) == "query_text"
    assert T.query_is_eval(text="something else", sig="t>it", ev=ev) == ""
    # a question template shared with an eval row is not an eval query when the image differs
    assert T.query_is_eval(text="What is this?", image_id="oven_77", sig="it>it", ev=ev) == ""
    assert T.query_is_eval(text="new", image_id="oven_10", sig="it>it", ev=ev) == "query_image_id"
    assert T.query_is_eval(text="new", image_id="x", image_sha="abc", sig="it>i", ev=ev) == "query_image_sha256"


def oven_fixture(tmp_path):
    root = tmp_path / "img"
    paths = {n: write(root / "mbeir_images" / "oven_images" / f"{n}.jpg", jpeg(c))
             for n, c in (("oven_01", "red"), ("oven_02", "green"), ("oven_10", "blue"), ("Q1", "white"),
                          ("Q2", "black"), ("Q7", "yellow"))}
    pool = {
        "5:1": {"did": "5:1", "txt": "Alpha. first", "img_path": "mbeir_images/oven_images/Q1.jpg", "modality": "image,text"},
        "5:2": {"did": "5:2", "txt": "Beta. second", "img_path": "mbeir_images/oven_images/Q2.jpg", "modality": "image,text"},
        "5:7": {"did": "5:7", "txt": "Eta. seventh", "img_path": "mbeir_images/oven_images/Q7.jpg", "modality": "image,text"},
        "6:70": {"did": "6:70", "txt": "Eta. a passage", "img_path": "mbeir_images/oven_images/Q7.jpg", "modality": "image,text"},
        "5:100": {"did": "5:100", "txt": "Eta. text only passage", "img_path": None, "modality": "text"},
    }

    def q(qid, img, entity, pos, task=8):
        return {"qid": qid, "query_txt": "What is this?", "query_img_path": f"mbeir_images/oven_images/{img}.jpg",
                "query_modality": "image,text", "pos_cand_list": pos, "neg_cand_list": [], "task_id": task,
                "query_src_content": json.dumps({"entity_id": entity})}

    queries = [q("5:1", "oven_01", "Q1", ["5:1"]), q("5:2", "oven_02", "Q2", ["5:2"]),
               q("5:3", "oven_01", "Q7", ["6:70", "5:7"]), q("5:4", "oven_10", "Q7", ["5:7"]),
               q("5:5", "oven_02", "Q7", ["5:100"], task=6), q("5:6", "oven_02", "Q7", ["6:70"])]
    sha = T.hash_files(paths.values(), 1)
    return str(root), pool, queries, sha


def test_plan_mbeir_oven_groups_drops_and_positive_choice(tmp_path):
    root, pool, queries, sha = oven_fixture(tmp_path)
    ev = T.eval_index_from_rows("OVEN", eval_rows_oven())
    rows, counts = T.plan_mbeir(T.DATASETS["mmeb/OVEN"], queries, pool, ev, image_root=root, sha=sha)
    by = {r.rid: r for r in rows}
    assert by["5:1|5:1"].group == "g2"                  # entity Q1 is an eval positive
    assert by["5:2|5:2"].group == "g1"                  # entity Q2 is only an eval distractor
    assert by["5:3|5:7"].group == "g0"                  # the OVEN entry ("5:") is the positive, not "6:70"
    assert by["5:3|5:7"].target_text == "Eta. seventh"
    assert "5:4|5:7" not in by and counts["drop:eval_query_image_id"] == 1      # oven_10 is an eval query image
    assert counts["drop:no_positive"] == 1              # 5:6 has no OVEN entry among its positives
    assert counts["queries"] == 5                       # the task-6 query is not counted
    assert all(r.est_bytes > 512 and r.source == "query" for r in rows)


def test_plan_mbeir_text_targets_are_compared_by_text(tmp_path):
    root, pool, queries, sha = oven_fixture(tmp_path)
    ev = T.eval_index_from_rows("OVEN", eval_rows_oven())
    ev.cand_texts.add(T.norm("Eta. text only passage"))
    rows, counts = T.plan_mbeir(T.DATASETS["kb/oven_text"], queries, pool, ev, image_root=root, sha=sha)
    assert [r.rid for r in rows] == ["5:5|5:100"]
    assert rows[0].group == "g1" and rows[0].target_image == "" and rows[0].target_text == "Eta. text only passage"


def test_plan_mbeir_edis_one_row_per_positive_and_text_query_drop(tmp_path):
    root = tmp_path / "img"
    for n in ("a", "b", "c"):
        write(root / "mbeir_images" / "edis_images" / f"{n}.jpg", jpeg("red" if n == "a" else "blue" if n == "b" else "green"))
    pool = {f"3:{i}": {"did": f"3:{i}", "txt": f"Headline {i}", "img_path": f"mbeir_images/edis_images/{n}.jpg",
                       "modality": "image,text"} for i, n in enumerate("abc", 1)}
    queries = [{"qid": "3:1", "query_txt": " A caption. ", "query_img_path": None, "query_modality": "text",
                "pos_cand_list": ["3:1", "3:2"], "neg_cand_list": ["3:3"], "task_id": 2, "query_src_content": "{}"},
               {"qid": "3:2", "query_txt": "An EVAL caption", "query_img_path": None, "query_modality": "text",
                "pos_cand_list": ["3:3"], "neg_cand_list": [], "task_id": 2, "query_src_content": "{}"}]
    ev = T.eval_index_from_rows("EDIS", [{"qry_text": "an eval caption", "qry_img_path": "",
                                         "tgt_text": ["x", "Headline 2"], "tgt_img_path": ["EDIS/z.jpg", "EDIS/b.jpg"]}])
    sha = T.hash_files([str(root / "mbeir_images" / "edis_images" / f"{n}.jpg") for n in "abc"], 1)
    rows, counts = T.plan_mbeir(T.DATASETS["mmeb/EDIS"], queries, pool, ev, image_root=str(root), sha=sha)
    assert [(r.rid, r.group) for r in rows] == [("3:1|3:1", "g0"), ("3:1|3:2", "g1")]
    assert rows[0].query_text == "A caption." and rows[0].source == "target" and rows[0].query_image == ""
    assert counts["drop:eval_query_text"] == 1


def test_plan_mbeir_fashioniq_reference_is_the_negative(tmp_path):
    root = tmp_path / "img"
    for n, c in (("ref", "red"), ("tgt", "blue")):
        write(root / "mbeir_images" / "fashioniq_images" / f"{n}.jpg", jpeg(c))
    pool = {"7:1": {"did": "7:1", "txt": None, "img_path": "mbeir_images/fashioniq_images/tgt.jpg", "modality": "image"}}
    queries = [{"qid": "7:9", "query_txt": "Is blue.", "query_img_path": "mbeir_images/fashioniq_images/ref.jpg",
                "query_modality": "image,text", "pos_cand_list": ["7:1"], "neg_cand_list": [], "task_id": 7,
                "query_src_content": "{}"}]
    ev = T.eval_index_from_rows("FashionIQ", [{"qry_text": "Is blue.", "qry_img_path": "FashionIQ/other.jpg",
                                              "tgt_text": ["", ""], "tgt_img_path": ["FashionIQ/p.jpg", "FashionIQ/ref.jpg"]}])
    rows, _ = T.plan_mbeir(T.DATASETS["mmeb/FashionIQ"], queries, pool, ev, image_root=str(root),
                           sha=T.hash_files([str(p) for p in (root / "mbeir_images" / "fashioniq_images").iterdir()], 1))
    assert len(rows) == 1 and rows[0].group == "g1"        # the reference image is an eval candidate
    assert rows[0].neg_images == [rows[0].query_image] and rows[0].target_text == ""
    rec, why = T.make_record(T.DATASETS["mmeb/FashionIQ"], rows[0])
    assert why == "" and rec.neg_images == [rec.query_image] and rec.modality_sig == "it>i"
    assert R.record_problems(rec) == []


def test_country_names_are_a_bijection_onto_211_labels():
    assert len(T.COUNTRY_NAMES) == 211 and len(set(T.COUNTRY_NAMES.values())) == 211
    labels = set(T.COUNTRY_NAMES.values())
    assert T.validate_countries(T.COUNTRY_NAMES, labels) == []
    bad = T.validate_countries(list(T.COUNTRY_NAMES) + ["ZZ"], labels - {"Fiji"} | {"Atlantis"})
    assert any("ZZ" in p for p in bad) and any("Fiji" in p for p in bad) and any("Atlantis" in p for p in bad)


def test_plan_country211_groups_by_split(tmp_path):
    root = tmp_path / "country211"
    a = write(root / "train" / "FJ" / "1.jpg", jpeg("red"))
    write(root / "valid" / "FJ" / "2.jpg", jpeg("blue"))
    write(root / "train" / "ZZ" / "3.jpg", jpeg("green"))
    ev = T.EvalIndex(task="Country211")
    rows, counts = T.plan_country211(str(root), ev)
    assert sorted((r.group, r.target_text) for r in rows) == [("g0", "Fiji"), ("gv", "Fiji")]
    assert counts["drop:unknown_code"] == 1
    ev.query_sha.add(T.sha256_file(a))
    rows, counts = T.plan_country211(str(root), ev, sha=T.hash_files([a], 1))
    assert [r.group for r in rows] == ["gv"] and counts["drop:eval_query_image_sha256"] == 1


def test_plan_wikiss_drops_eval_questions_and_keeps_eval_pages_out_of_the_negatives():
    ev = T.eval_index_from_rows("Wiki-SS-NQ", [{"qry_text": "who needs to know about the jet stream", "qry_img_path": "",
                                               "tgt_text": ["", ""],
                                               "tgt_img_path": ["Wiki-SS-NQ/image_16472.jpg", "Wiki-SS-NQ/image_5.jpg"]}])
    ref = {d: T.arrow_ref("/c/data-0.arrow", i) for i, d in enumerate(["16472", "5", "7", "8", "9", "10"])}
    P = lambda *ds: [{"docid": d, "text": "", "title": ""} for d in ds]
    train = [
        {"query_id": "train_1", "query": "Who needs to know about the JET stream", "positive_passages": P("16472"),
         "negative_passages": P("7")},
        {"query_id": "train_2", "query": "another question", "positive_passages": P("16472", "9"),
         "negative_passages": P("5", "9", "7", "8", "10")},
        {"query_id": "train_3", "query": "third question", "positive_passages": P("5"), "negative_passages": P("7")},
        {"query_id": "train_4", "query": "fourth question", "positive_passages": P("7"), "negative_passages": []},
        {"query_id": "train_5", "query": "fifth question", "positive_passages": P("404"), "negative_passages": []},
        {"query_id": "train_6", "query": "Fourth  question", "positive_passages": P("8"), "negative_passages": []},
    ]
    rows, counts = T.plan_wikiss(train, ref, ev, max_neg=2)
    by = {r.rid: r for r in rows}
    assert set(by) == {"train_2", "train_3", "train_4"}
    assert by["train_2"].group == "g2" and by["train_3"].group == "g1" and by["train_4"].group == "g0"
    # 5 is an eval candidate and 9 is a positive of the row: neither may be a negative
    assert by["train_2"].neg_images == [ref["7"], ref["8"]]
    assert counts["drop:eval_query_text"] == 1 and counts["drop:no_positive_in_corpus"] == 1
    assert counts["drop:duplicate_query"] == 1


def test_assign_shards_is_deterministic_and_bounded():
    rows = [T.Row(rid=f"r{i}", group="g0" if i % 3 else "g1", est_bytes=1000) for i in range(100)]
    n = T.assign_shards(rows, target_bytes=10_000, min_shards=4)
    assert n == {"g0": 7, "g1": 4}
    assert all(0 <= r.shard < n[r.group] for r in rows)
    again = [T.Row(rid=f"r{i}", group="g0" if i % 3 else "g1", est_bytes=1000) for i in reversed(range(100))]
    T.assign_shards(again, target_bytes=10_000, min_shards=4)
    assert {r.rid: (r.shard, r.order) for r in rows} == {r.rid: (r.shard, r.order) for r in again}
    few = [T.Row(rid="a", group="g2"), T.Row(rid="b", group="g2")]
    assert T.assign_shards(few) == {"g2": 2}                       # never more shards than rows


def test_image_problem_and_make_record_reject_broken_images(tmp_path):
    good = write(tmp_path / "g.jpg", jpeg("red"))
    bad = write(tmp_path / "b.jpg", b"not an image")
    assert T.image_problem(open(good, "rb").read()) == ""
    assert T.image_problem(b"not an image").startswith("undecodable")
    tw = T.DATASETS["mmeb/Country211"]
    rec, why = T.make_record(tw, T.Row(rid="x", query_image=good, target_text="Fiji", source="query"))
    assert why == "" and rec.target_text == "Fiji" and rec.group_key == R.group_key_for(rec.query_image)
    assert rec.license == T.LICENSES["mmeb/Country211"] and rec.instruction == ""
    rec, why = T.make_record(tw, T.Row(rid="y", query_image=bad, target_text="Fiji", source="query"))
    assert rec is None and why.startswith("query_image_undecodable")
    rec, why = T.make_record(tw, T.Row(rid="z", query_image=str(tmp_path / "missing.jpg"), target_text="Fiji"))
    assert rec is None and why.startswith("query_image_unreadable")


def test_build_shard_writes_valid_deduplicated_records(tmp_path):
    a = write(tmp_path / "a.jpg", jpeg("red"))
    b = write(tmp_path / "b.jpg", jpeg("blue"))
    rows = [T.Row(rid="1", query_image=a, target_text="Fiji", source="query", provenance="p1", order=2),
            T.Row(rid="2", query_image=b, target_text="Peru", source="query", provenance="p2", order=1),
            T.Row(rid="3", query_image=a, target_text="Fiji", source="query", provenance="p3", order=3)]
    out = tmp_path / "out"
    info = T.build_shard(("mmeb/Country211", str(out), "g0", 0, 1, [T.asdict(r) for r in rows]))
    assert info["rows"] == 2 and info["planned"] == 3 and info["counts"] == {"drop:duplicate_record_key": 1}
    recs = list(R.iter_records(str(out / info["file"])))
    assert [r.target_text for r in recs] == ["Peru", "Fiji"]             # ordered by the plan's order key
    assert all(R.record_problems(r, check_keys=True) == [] for r in recs)
    assert all(r.dataset_id == "mmeb/Country211" and r.modality_sig == "i>t" for r in recs)
    assert T.build_shard(("mmeb/Country211", str(out), "g0", 0, 1, [])) == info   # a finished shard is kept


def test_every_dataset_has_a_license_and_a_valid_signature():
    assert set(T.DATASETS) == set(T.LICENSES)
    for tw in T.DATASETS.values():
        assert tw.sig in R.MODALITY_SIGS and tw.source in ("mbeir", "country211", "wikiss", "vizwiz", "v7w",
                                                           "visualnews", "geode", "osv5m", "uco3d", "mapqa", "sqa_synth")


def test_sqa_synth_rows_one_template_and_valid_records(tmp_path):
    from PIL import Image
    d = tmp_path / "render"
    (d / "img" / "capital").mkdir(parents=True)
    for name in ("Ohio_000.jpg", "Utah_000.png"):
        Image.new("RGB", (64, 48), (200, 60, 50)).save(d / "img" / "capital" / name)
    rows = [                                    # capital questions never name the state (render_sqa_maps.py QUESTIONS)
        {"rid": "capital/Ohio/000/0", "template": "capital", "image": "img/capital/Ohio_000.jpg",
         "question": "What is the capital of the highlighted state?", "answer": "Columbus", "original_sentence": False,
         "style": {"palette": 1}},
        {"rid": "state/Ohio/000/2", "template": "state", "image": "img/capital/Ohio_000.jpg",
         "question": "Which state is highlighted?", "answer": "Ohio", "original_sentence": True, "style": {}},
        {"rid": "capital/Utah/000/1", "template": "capital", "image": "img/capital/Utah_000.png",
         "question": "Which city is the capital of the state shown on the map?", "answer": "Salt Lake City",
         "original_sentence": False, "style": {}},
        {"rid": "capital/Iowa/000/0", "template": "capital", "image": "img/capital/Iowa_000.jpg",
         "question": "Name the capital of the highlighted state.", "answer": "Des Moines", "original_sentence": False,
         "style": {}},
    ]
    (d / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    planned, counts = T.plan_sqa_synth(str(d), "capital")
    assert [r.target_text for r in planned] == ["Columbus", "Salt Lake City"]       # the state row and the missing image out
    assert counts["drop:image_missing"] == 1 and counts["rows:original_sentence"] == 0 and counts["rows:paraphrase"] == 2
    assert all(r.group == "g0" and r.source == "query" for r in planned)
    states, counts_s = T.plan_sqa_synth(str(d), "state")                            # same picture, its own dataset
    assert [r.target_text for r in states] == ["Ohio"] and counts_s["rows:original_sentence"] == 1
    for r in planned:
        r.order = int(T._u64(r.rid) % 1000)
    out = tmp_path / "out"
    info = T.build_shard(("ext/sqa_synth_capital", str(out), "g0", 0, 1, [T.asdict(r) for r in planned]))
    recs = list(R.iter_records(str(out / info["file"])))
    assert info["rows"] == 2 and all(R.record_problems(r, check_keys=True) == [] for r in recs)
    assert {r.query_text for r in recs} == {"What is the capital of the highlighted state?",
                                            "Which city is the capital of the state shown on the map?"}
    assert all(r.dataset_id == "ext/sqa_synth_capital" and r.modality_sig == "it>t" for r in recs)


def test_arrow_references_and_eval_jpeg_encoding(tmp_path):
    pa = pytest.importorskip("pyarrow")
    png = io.BytesIO()
    PIL.new("RGB", (40, 30), "navy").save(png, format="PNG")
    table = pa.table({"image": [{"bytes": png.getvalue(), "path": None}, {"bytes": jpeg("red"), "path": None}],
                      "docid": ["7", "8"], "text": ["a", "b"], "title": ["A", "B"]})
    path = str(tmp_path / "data-00000-of-00001.arrow")
    with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as w:
        w.write_table(table)
    assert T._arrow_docids(path) == (path, ["7", "8"])
    ref = T.index_arrow_corpus([path], procs=1)
    assert ref == {"7": f"arrowjpeg:{path}#0", "8": f"arrowjpeg:{path}#1"}
    assert T.index_arrow_corpus([path], procs=1, as_jpeg=False)["7"] == f"arrow:{path}#0"
    assert T.read_image(f"arrow:{path}#0") == png.getvalue()
    got = T.read_image(ref["7"])
    want = io.BytesIO()
    PIL.open(io.BytesIO(png.getvalue())).convert("RGB").save(want, format="JPEG", quality=75, subsampling=2)
    assert got == want.getvalue() == T.to_eval_jpeg(png.getvalue())
    im = PIL.open(io.BytesIO(got))
    assert im.format == "JPEG" and im.size == (40, 30)
    # the eval encoding check compares with the eval files by document id
    ev = T.EvalIndex(task="Wiki-SS-NQ", cand_ids={"7", "8", "9"})
    root = tmp_path / "eval"
    write(root / "Wiki-SS-NQ" / "image_7.jpg", got)
    write(root / "Wiki-SS-NQ" / "image_8.jpg", b"something else")
    assert T.check_eval_encoding(ref, ev, images_root=str(root)) == {"checked": 2, "identical_bytes": 1,
                                                                   "missing_eval_file": 0}


def test_vizwiz_answer_is_the_most_frequent_and_ties_go_to_the_first():
    A = lambda *xs: [{"answer": x, "answer_confidence": "yes"} for x in xs]
    assert T.vizwiz_answer(A("white", "grey", "white", "unanswerable")) == "white"
    assert T.vizwiz_answer(A("grey", "white", "white", "grey")) == "grey"
    assert T.vizwiz_answer(A("unanswerable", "unanswerable", "coke")) == "unanswerable"
    assert T.vizwiz_answer(A("", " ")) == "" and T.vizwiz_answer([]) == ""


def test_plan_vizwiz_keeps_unanswerable_rows_and_drops_eval_images(tmp_path):
    d = tmp_path / "train"
    a = write(d / "VizWiz_train_00000000.jpg", jpeg("red"))
    b = write(d / "VizWiz_train_00000001.jpg", jpeg("blue"))
    c = write(d / "VizWiz_train_00000002.jpg", jpeg("green"))
    A = lambda *xs: [{"answer": x} for x in xs]
    entries = [
        {"image": "VizWiz_train_00000000.jpg", "question": "What color is this? ", "answers": A("red", "red", "maroon"),
         "answer_type": "other", "answerable": 1},
        {"image": "VizWiz_train_00000001.jpg", "question": "Is it on?", "answers": A("unanswerable", "unanswerable", "no"),
         "answer_type": "unanswerable", "answerable": 0},
        {"image": "VizWiz_train_00000002.jpg", "question": "What is this?", "answers": A("can", "soda"),
         "answer_type": "other", "answerable": 1},
        {"image": "VizWiz_train_00000003.jpg", "question": "Missing image?", "answers": A("yes"), "answer_type": "yes/no"},
        {"image": "VizWiz_train_00000000.jpg", "question": " ", "answers": A("x"), "answer_type": "other"},
        {"image": "VizWiz_train_00000001.jpg", "question": "No answers", "answers": [], "answer_type": "other"},
    ]
    sha = T.hash_files([a, b, c, str(d / "VizWiz_train_00000003.jpg")], 1)
    ev = T.EvalIndex(task="VizWiz")
    ev.query_sha.add(T.sha256_file(c))
    rows, counts = T.plan_vizwiz(entries, str(d), ev, sha=sha)
    assert [(r.query_text, r.target_text, r.group) for r in rows] == [
        ("What color is this? ", "red", "g0"), ("Is it on?", "unanswerable", "g0")]     # the question is kept verbatim
    assert rows[0].query_image == a and rows[0].source == "query" and rows[0].rid == "train/VizWiz_train_00000000.jpg"
    assert counts["drop:eval_query_image_sha256"] == 1 and counts["drop:image_missing"] == 1
    assert counts["drop:empty_question"] == 1 and counts["drop:no_answer"] == 1 and counts["rows"] == 2
    rec, why = T.make_record(T.DATASETS["mmeb/VizWiz"], rows[1])
    assert why == "" and rec.modality_sig == "it>t" and rec.target_text == "unanswerable"
    assert R.record_problems(rec, check_keys=True) == []


def quadrants(size=(64, 48)) -> bytes:
    im = PIL.new("RGB", size, "white")
    w, h = size[0] // 2, size[1] // 2
    for x, y, c in ((0, 0, "red"), (w, 0, "green"), (0, h, "blue"), (w, h, "yellow")):
        im.paste(c, (x, y, x + w, y + h))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def v7w_fixture(tmp_path):
    d = tmp_path / "images"
    for n in (11, 12, 13):
        write(d / f"v7w_{n}.jpg", quadrants())
    B = lambda i, x, y, w, h: {"box_id": i, "x": x, "y": y, "width": w, "height": h, "name": f"b{i}"}
    data = {"boxes": [B(1, 0, 0, 32, 24), B(2, 32, 0, 40, 24), B(3, -4, 24, 36, 30), B(4, 32, 24, 32, 24),
                      B(5, 70, 0, 10, 10), B(6, 0, 0, 32, 24)],
            "images": [
                {"image_id": 11, "filename": "v7w_11.jpg", "split": "train", "qa_pairs": [
                    {"qa_id": 100, "question": "Which one is red?", "answer": 1, "multiple_choices": [2, 3, 4]},
                    {"qa_id": 101, "question": "Which is outside?", "answer": 5, "multiple_choices": [1, 2, 3]},
                    {"qa_id": 102, "question": "Which is green?", "answer": 2, "multiple_choices": [5, 6, 2]}]},
                {"image_id": 12, "filename": "v7w_12.jpg", "split": "val", "qa_pairs": [
                    {"qa_id": 200, "question": "Which is blue?", "answer": 3, "multiple_choices": [1, 2, 4]}]},
                {"image_id": 13, "filename": "v7w_13.jpg", "split": "test", "qa_pairs": [
                    {"qa_id": 300, "question": "Which is yellow?", "answer": 4, "multiple_choices": [1, 2, 3]}]}]}
    return data, str(d)


def test_clamp_box_and_crop_reference(tmp_path):
    assert T.clamp_box({"x": -4, "y": 24, "width": 36, "height": 30}, 64, 48) == (0, 24, 32, 48)
    assert T.clamp_box({"x": 32, "y": 0, "width": 40, "height": 24}, 64, 48) == (32, 0, 64, 24)
    assert T.clamp_box({"x": 70, "y": 0, "width": 10, "height": 10}, 64, 48) is None
    assert T.clamp_box({"x": 10, "y": 10, "width": 1, "height": 20}, 64, 48) is None       # one pixel wide
    src = write(tmp_path / "a#b" / "v7w_1.jpg", quadrants())                                  # a '#' in the path is fine
    ref = T.crop_ref(src, (32, 0, 64, 24))
    assert ref == f"crop:{src}#32,0,64,24"
    got = T.read_image(ref)
    want = io.BytesIO()
    PIL.open(src).convert("RGB").crop((32, 0, 64, 24)).save(want, format="JPEG", quality=95, subsampling=2)
    assert got == want.getvalue()
    im = PIL.open(io.BytesIO(got))
    assert im.format == "JPEG" and im.size == (32, 24)
    r, g, b = im.convert("RGB").getpixel((16, 12))
    assert g > 100 and r < 60 and b < 60                                                     # the green quadrant
    with pytest.raises(OSError):
        T.read_image(T.crop_ref(str(tmp_path / "missing.jpg"), (0, 0, 4, 4)))


def test_plan_v7w_rows_negatives_and_splits(tmp_path):
    data, d = v7w_fixture(tmp_path)
    paths = [os.path.join(d, f"v7w_{n}.jpg") for n in (11, 12, 13)]
    sizes = T.image_sizes(paths, 1)
    assert sizes == {p: (64, 48) for p in paths}
    rows, counts = T.plan_v7w(data, d, T.EvalIndex(task="Visual7W-Pointing"), sha=T.hash_files(paths, 1), sizes=sizes)
    by = {r.rid: r for r in rows}
    assert set(by) == {"train/100", "train/102", "val/200"}
    assert counts["skip:split_test"] == 1 and counts["drop:answer_box_outside_or_missing"] == 1
    a = by["train/100"]
    assert a.query_text == '"Which one is red?"' and a.group == "g0" and a.query_image == paths[0]
    assert a.target_image == f"crop:{paths[0]}#0,0,32,24"
    assert a.neg_images == [f"crop:{paths[0]}#32,0,64,24", f"crop:{paths[0]}#0,24,32,48", f"crop:{paths[0]}#32,24,64,48"]
    # of the choices 5, 6, 2: box 5 is outside the image and box 2 is the answer's own rectangle; box 6 stays
    assert by["train/102"].neg_images == [f"crop:{paths[0]}#0,0,32,24"] and counts["neg:dropped"] == 2
    assert by["val/200"].group == "gv" and by["val/200"].target_image == f"crop:{paths[1]}#0,24,32,48"
    # an image that is an eval query image is never planned, by id or by content
    ev = T.EvalIndex(task="Visual7W-Pointing", query_ids={"v7w_12"})
    rows, counts = T.plan_v7w(data, d, ev, sha=T.hash_files(paths, 1), sizes=sizes)
    assert {r.rid for r in rows} == {"train/100", "train/102"} and counts["drop:eval_query_image"] == 1
    # no size (the image could not be opened) = no row
    rows, counts = T.plan_v7w(data, d, T.EvalIndex(task=""), sizes={paths[0]: (64, 48)})
    assert {r.rid for r in rows} == {"train/100", "train/102"} and counts["drop:image_missing"] == 1


def test_v7w_records_hold_the_crops_and_the_wrong_choices(tmp_path):
    data, d = v7w_fixture(tmp_path)
    paths = [os.path.join(d, f"v7w_{n}.jpg") for n in (11, 12, 13)]
    rows, _ = T.plan_v7w(data, d, T.EvalIndex(task=""), sizes=T.image_sizes(paths, 1))
    tw = T.DATASETS["mmeb/Visual7W-Pointing"]
    rec, why = T.make_record(tw, rows[0])
    assert why == "" and rec.modality_sig == "it>i" and rec.query_text == '"Which one is red?"'
    assert rec.query_image == open(paths[0], "rb").read()
    assert rec.target_image == T.read_image(rows[0].target_image) and len(rec.neg_images) == 3
    assert [PIL.open(io.BytesIO(b)).size for b in [rec.target_image] + list(rec.neg_images)] == [(32, 24)] * 4
    assert R.record_problems(rec, check_keys=True) == [] and rec.group_key == R.group_key_for(rec.query_image)
    out = tmp_path / "out"
    info = T.build_shard((tw.dataset_id, str(out), "g0", 0, 1, [T.asdict(r) for r in rows if r.group == "g0"]))
    assert info["rows"] == 2 and info["counts"] == {}
    recs = list(R.iter_records(str(out / info["file"])))
    assert sorted(r.query_text for r in recs) == ['"Which is green?"', '"Which one is red?"']


def test_check_crop_encoding_compares_with_the_eval_files(tmp_path):
    data, d = v7w_fixture(tmp_path)
    root = tmp_path / "eval"
    src = os.path.join(d, "v7w_13.jpg")
    write(root / "Visual7W-Pointing" / "7.jpg", T.read_image(T.crop_ref(src, (32, 24, 64, 48))))
    write(root / "Visual7W-Pointing" / "8.jpg", b"something else")
    ev_rows = [
        {"qry_text": '"Which is yellow?"', "qry_img_path": "Visual7W-Pointing/v7w_13.jpg",
         "tgt_img_path": ["Visual7W-Pointing/7.jpg", "Visual7W-Pointing/8.jpg"]},
        {"qry_text": '"Which is blue?"', "qry_img_path": "Visual7W-Pointing/v7w_12.jpg",
         "tgt_img_path": ["Visual7W-Pointing/8.jpg"]},
        {"qry_text": '"Not a question of the source"', "qry_img_path": "Visual7W-Pointing/v7w_12.jpg",
         "tgt_img_path": ["Visual7W-Pointing/7.jpg"]},
        {"qry_text": '"Which is blue?"', "qry_img_path": "Visual7W-Pointing/odd.jpg",
         "tgt_img_path": ["Visual7W-Pointing/7.jpg"]},
    ]
    assert T.check_crop_encoding(data, d, ev_rows, images_root=str(root)) == {"checked": 2, "identical_bytes": 1,
                                                                            "unmatched": 2}
    assert T.check_crop_encoding(data, d, ev_rows, images_root=str(root), limit=1)["checked"] == 1


# ---------------------------------------------------------------------------- VisualNews (full release)
def test_visualnews_ids_match_the_eval_file_names():
    assert T.visualnews_raw_id("./washington_post/images/0374/729.jpg") == "washington_post/images/0374/729"
    assert T.visualnews_eval_id("VisualNews_t2i/washington_post_images_0374_729.jpg") == "washington_post/images/0374/729"
    assert T.visualnews_eval_id("VisualNews_i2t/usa_today_images_0012_003.jpg") == "usa_today/images/0012/003"
    assert T.visualnews_eval_id("bbc_images_0000_306.jpg") == "bbc/images/0000/306"


def _vn_eval():
    t2i = [{"qry_text": "Caption of eval query one", "tgt_img_path": ["VisualNews_t2i/bbc_images_0001_001.jpg",
                                                                     "VisualNews_t2i/bbc_images_0001_002.jpg"]}]
    i2t = [{"qry_img_path": "VisualNews_i2t/guardian_images_0002_001.jpg",
            "tgt_text": ["Positive caption of the i2t eval row", "Another candidate caption"]}]
    return T.visualnews_eval_index(t2i, i2t)


def test_visualnews_eval_index_unions_both_tasks():
    ev = _vn_eval()
    assert ev.query_texts == {T.vn_text_key("Caption of eval query one")}
    assert ev.query_ids == {"guardian/images/0002/001"}
    assert ev.pos_ids == {"bbc/images/0001/001"} and ev.cand_ids == {"bbc/images/0001/001", "bbc/images/0001/002"}
    assert T.vn_text_key("Positive caption of the i2t eval row") in ev.pos_texts
    assert T.vn_text_key("Another candidate caption") in ev.cand_texts


def test_visualnews_caption_key_ignores_the_punctuation_the_eval_copies_dropped():
    assert T.vn_text_key("On 08/10/2015, Brady's team won.") == T.vn_text_key("On 08102015 Brady s team won")
    assert T.vn_text_key("...") == "" and T.vn_text_key(None) == ""
    t2i = [{"qry_text": "Rahul Gandhi addresses the session in New Delhi on April 4 2013", "tgt_img_path": []}]
    i2t = [{"qry_img_path": "", "tgt_text": ["Lucrative farms 08102015 in the Ica Valley"]}]
    ev = T.visualnews_eval_index(t2i, i2t)
    entries = [{"id": 1, "caption": "Rahul Gandhi addresses the session in New Delhi on April 4, 2013.",
                "image_path": "./bbc/images/0001/111.jpg"},
               {"id": 2, "caption": "Lucrative farms (08/10/2015) in the Ica Valley", "image_path": "./bbc/images/0001/112.jpg"}]
    rows, counts = T.plan_visualnews(entries, "/nonexistent", ev, direction="t2i",
                                     sizes={"/nonexistent/bbc/images/0001/111.jpg": 10,
                                            "/nonexistent/bbc/images/0001/112.jpg": 10})
    assert counts["drop:eval_query"] == 1 and [(r.rid, r.group) for r in rows] == [("2", "g2")]


def test_plan_visualnews_drops_eval_queries_and_groups_the_rest(tmp_path):
    root = tmp_path / "origin"
    entries = [
        {"id": 1, "caption": "A fresh caption", "image_path": "./bbc/images/0009/001.jpg", "source": "bbc"},
        {"id": 2, "caption": "caption of eval query ONE", "image_path": "./bbc/images/0009/002.jpg"},       # eval query text
        {"id": 3, "caption": "Some caption", "image_path": "./guardian/images/0002/001.jpg"},             # eval query photo
        {"id": 4, "caption": "Caption four", "image_path": "./bbc/images/0001/001.jpg"},                  # eval positive photo
        {"id": 5, "caption": "Another candidate caption", "image_path": "./bbc/images/0009/005.jpg"},     # eval candidate text
        {"id": 6, "caption": "  ", "image_path": "./bbc/images/0009/006.jpg"},                             # empty caption
        {"id": 7, "caption": "No photo", "image_path": "./bbc/images/0009/007.jpg"},                       # missing file
    ]
    for e in entries:
        if e["id"] != 7:
            write(str(root / e["image_path"][2:]), jpeg("red"))
    ev = _vn_eval()
    rows, counts = T.plan_visualnews(entries, str(root), ev, direction="t2i")
    assert [(r.rid, r.group) for r in rows] == [("1", "g0"), ("4", "g2"), ("5", "g1")]
    assert counts["drop:eval_query"] == 2 and counts["drop:empty_caption"] == 1 and counts["drop:image_missing"] == 1
    r0 = rows[0]
    assert r0.query_text == "A fresh caption" and r0.target_image.endswith("bbc/images/0009/001.jpg") and r0.source == "target"
    rec, why = T.make_record(T.DATASETS["ext/visualnews_t2i"], r0)
    assert why == "" and rec.modality_sig == "t>i" and rec.query_text == "A fresh caption" and rec.target_image
    rows2, _ = T.plan_visualnews(entries, str(root), ev, direction="i2t")
    assert [(r.rid, r.group) for r in rows2] == [("1", "g0"), ("4", "g2"), ("5", "g1")]
    rec2, why2 = T.make_record(T.DATASETS["ext/visualnews_i2t"], rows2[0])
    assert why2 == "" and rec2.modality_sig == "i>t" and rec2.target_text == "A fresh caption" and rec2.query_image


# ---------------------------------------------------------------------------- GeoDE / OpenStreetView-5M (2026-10-02)
def _jpeg(color=(10, 20, 30), size=(8, 6)):
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def test_geode_object_names_are_distinct_labels():
    names = list(T.GEODE_OBJECT_NAMES.values())
    assert len(names) == 40 and len({R.normalize_text(n) for n in names}) == 40


def test_extract_and_plan_geode(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    raw = tmp_path / "geode"
    (raw / "data").mkdir(parents=True)
    img = _jpeg()
    tab = pa.table({"image": [{"bytes": img, "path": "a.jpg"}, {"bytes": img, "path": "b.jpg"},
                              {"bytes": img, "path": "c.jpg"}, {"bytes": b"", "path": "d.jpg"}],
                    "object": ["hairbrush_comb", "bag", "unicorn", "bag"],
                    "region": ["Europe", "Africa", "Europe", "Europe"],
                    "ip_country": ["United_Kingdom", "Nigeria", "Atlantis", "Spain"]})
    pq.write_table(tab, raw / "data" / "train-00000-of-00001.parquet")
    entries = T.extract_geode(str(raw), str(tmp_path / "images"), procs=1)
    assert len(entries) == 3 and all(e["path"].endswith(".jpg") and os.path.exists(e["path"]) for e in entries)
    assert open(entries[0]["path"], "rb").read() == img                       # bytes verbatim
    assert T.extract_geode(str(raw), str(tmp_path / "images"), procs=1) == entries   # idempotent
    labels = set(T.COUNTRY_NAMES.values())
    rows, counts = T.plan_geode(entries, target="object", country_labels=labels)
    assert [r.target_text for r in rows] == ["hairbrush or comb", "bag"] and counts["drop:unknown_object"] == 1
    rows, counts = T.plan_geode(entries, target="country", country_labels=labels)
    assert [r.target_text for r in rows] == ["United Kingdom", "Nigeria"]
    assert counts["drop:country_not_a_country211_label"] == 1 and all(r.group == "g0" for r in rows)


def test_osv_country_code_and_capped_selection():
    assert T.osv_country_code("fr") == "FR" and T.osv_country_code("France") == "FR"
    assert T.osv_country_code("XX") == "" and T.osv_country_code("") == ""
    meta = [{"id": str(i), "country": "FR"} for i in range(10)] + [{"id": "a", "country": "JP"},
                                                                     {"id": "b", "country": "ZZ"}]
    keep, counts = T.select_osv5m(meta, per_country=4)
    assert sum(1 for c in keep.values() if c == "FR") == 4 and keep["a"] == "JP" and "b" not in keep
    assert counts["drop:over_country_cap"] == 6 and counts["drop:country_not_a_country211_label"] == 1
    assert T.select_osv5m(meta, per_country=4)[0] == keep                     # deterministic
    one_drive = [{"id": str(i), "country": "FR", "sequence": "s1"} for i in range(10)] + \
        [{"id": "x", "country": "FR", "sequence": "s2"}]
    keep2, _ = T.select_osv5m(one_drive, per_country=4, per_sequence=2)
    assert len(keep2) == 3 and "x" in keep2                                     # 2 from s1 + the only one of s2


def test_plan_osv5m_copies_the_chosen_images_out_of_the_zips(tmp_path):
    import zipfile
    raw = tmp_path / "osv5m"
    (raw / "images" / "train").mkdir(parents=True)
    with open(raw / "train.csv", "w") as fh:
        fh.write("id,latitude,longitude,country\n1,0,0,FR\n2,0,0,FR\n3,0,0,ZZ\n4,0,0,JP\n")
    img = _jpeg()
    with zipfile.ZipFile(raw / "images" / "train" / "00.zip", "w") as z:
        for i in ("1", "2", "3", "4"):
            z.writestr(f"00/{i}.jpg", img)
    rows, counts = T.plan_osv5m(str(raw), str(tmp_path / "out"), procs=1, per_country=1)
    assert sorted(r.target_text for r in rows) == ["France", "Japan"] and counts["missing_in_archives"] == 0
    assert all(open(r.query_image, "rb").read() == img for r in rows)


def test_uco3d_label_and_frames_from_a_synthetic_video(tmp_path):
    av = pytest.importorskip("av")
    np = pytest.importorskip("numpy")
    import zipfile
    assert T.uco3d_label("frying_pan") == "frying pan" and T.uco3d_label("hand_towel") == "hand towel"
    vid = tmp_path / "v.mp4"
    with av.open(str(vid), "w") as c:
        st = c.add_stream("mpeg4", rate=10)
        st.width, st.height, st.pix_fmt = 64, 48, "yuv420p"
        for i in range(20):
            frame = av.VideoFrame.from_ndarray(np.full((48, 64, 3), i * 10, np.uint8), format="rgb24")
            for p in st.encode(frame):
                c.mux(p)
        for p in st.encode():
            c.mux(p)
    frames = T._video_frames(vid.read_bytes(), 4)
    assert len(frames) == 4 and all(f[:3] == b"\xff\xd8\xff" for f in frames)
    raw = tmp_path / "uco3d"
    raw.mkdir()
    with zipfile.ZipFile(raw / "part_rgb_videos_0001.zip", "w") as z:
        z.writestr("bathroom_items/hand_towel/1-2-3/rgb_video.mp4", vid.read_bytes())
        z.writestr("bathroom_items/hand_towel/1-2-3/notes.txt", b"x")
    (raw / "part_rgb_videos_0002.zip").write_bytes(b"not a zip yet")          # still downloading
    rows, counts = T.plan_uco3d(str(raw), str(tmp_path / "frames"), procs=1)
    assert counts["archives"] == 1 and counts["archives_incomplete"] == 1 and counts["videos"] == 1
    assert len(rows) == 4 and {r.target_text for r in rows} == {"hand towel"}
    assert all(os.path.exists(r.query_image) for r in rows)


def test_mapqa_question_answer_and_plan(tmp_path):
    import zipfile
    from PIL import Image
    assert T.mapqa_question("Which states hav the highest value in the South ?") == \
        "Which states have the highest value in the South?"
    assert T.mapqa_answer(["Ohio", "Iowa", "Ohio"]) == "Iowa, Ohio" and T.mapqa_answer("27.3%-28.0%") == "27.3%-28.0%"
    assert T.mapqa_answer([f"S{i}" for i in range(T.MAPQA_MAX_STATES + 1)]) == "" and T.mapqa_answer([]) == ""

    def png(alpha):
        im = Image.new("RGBA", (6, 4), (10, 20, 30, 255))
        im.putpixel((0, 0), (0, 0, 0, alpha))
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        return buf.getvalue()

    def q(i, mid, tid, question, answer):
        return {"question_id": i, "map_id": mid, "question_template_id": tid, "question": question, "answer": answer}

    train = [q(0, "map_0.png", "relational_0", "Which states have the lowest value in the USA ?", ["Ohio", "Iowa"]),
             q(1, "map_0.png", "retrieval_1", "Name the states that have a value in the range 1-2 ?",
               [f"S{i}" for i in range(9)]),
             q(2, "map_0.png", "relational_2", "Which states have the lowest value in the MidWest ?", ["Ohio"]),
             q(3, "map_0.png", "relational_3", "Which states hav the highest value in the South ?", ["Texas"]),
             q(4, "map_0.png", "retrieval_0", "What is the value of Florida ?", "15-17"),
             q(5, "map_0.png", "relational_12", "Does Iowa have the lowest value in the USA ?", "Yes"),
             q(6, "map_9.png", "relational_0", "Which states have the lowest value in the USA ?", ["Utah"])]
    dev = [q(0, "map_1.png", "relational_7", "What is the highest value in the USA ?", "2-11")]
    raw = tmp_path / "mapqa"
    raw.mkdir()
    with zipfile.ZipFile(raw / "MapQA_S.zip", "w") as z:
        z.writestr("MapQA_S/images/map_0.png", png(0))
        z.writestr("MapQA_S/images/map_1.png", png(255))
        z.writestr("MapQA_S/questions/train-QA.json", json.dumps(train))
        z.writestr("MapQA_S/questions/dev-QA.json", json.dumps(dev))
        z.writestr("MapQA_S/questions/test-QA.json", json.dumps(dev))
    out = tmp_path / "images"
    rows, counts = T.plan_mapqa(str(raw), str(out), procs=1, variants=("MapQA_S",))
    assert counts["images:MapQA_S"] == 2 and counts["questions"] == 8 and counts["drop:template"] == 1
    assert counts["drop:answer_empty_or_too_many_states"] == 1 and counts["drop:image_missing"] == 1
    assert counts["rows:state"] == 2 and counts["rows:value"] == 2 and counts["drop:over_per_map_cap:state"] == 1
    assert len(rows) == 4 and all(r.group == "g0" and r.source == "query" for r in rows)
    assert {r.target_text for r in rows if r.rid.endswith(("/4",)) or "dev" in r.rid} == {"15-17", "2-11"}
    assert all(r.target_text in ("Iowa, Ohio", "Ohio", "Texas", "15-17", "2-11") for r in rows)
    assert all("?" in r.query_text and " ?" not in r.query_text and " hav " not in r.query_text for r in rows)
    with Image.open(rows[0].query_image) as im:
        assert im.mode == "RGB" and im.size == (6, 4)
    with Image.open(str(out / "MapQA_S" / "map_0.png")) as im:
        assert im.getpixel((0, 0)) == (255, 255, 255)                 # transparent pixel composited on white
    again, _ = T.plan_mapqa(str(raw), str(out), procs=1, variants=("MapQA_S",))
    assert [r.rid for r in again] == [r.rid for r in rows]          # deterministic choice per map


def test_country211_valid_is_its_own_dataset(tmp_path):
    assert set(T.COUNTRY211_SPLITS) == {d for d, tw in T.DATASETS.items() if tw.source == "country211"}
    root = tmp_path / "country211"
    for split in ("train", "valid"):
        (root / split / "FR").mkdir(parents=True)
        (root / split / "FR" / f"{split}_1.jpg").write_bytes(_jpeg())
    ev = T.EvalIndex(task="")
    rows, counts = T.plan_country211(str(root), ev, splits=T.COUNTRY211_SPLITS["ext/country211_valid"])
    assert [r.rid for r in rows] == ["valid/FR/valid_1.jpg"] and rows[0].group == "g0" and counts["rows:g0"] == 1
    rows, _ = T.plan_country211(str(root), ev, splits=T.COUNTRY211_SPLITS["mmeb/Country211"])
    assert sorted((r.rid.split("/")[0], r.group) for r in rows) == [("train", "g0"), ("valid", "gv")]
