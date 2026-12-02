"""CPU tests for the read-time adapters (src/openembed/adapters.py) and v2_verify helpers.

No TensorFlow, no network. Real raw rows come from tests/fixtures/adapters/real_rows.tfrecord
(41 records copied from the GCS shards named in real_rows.json; text fields verbatim, image
fields re-encoded to 72 px thumbnails except the Penguin blank placeholder PNG).

    /opt/anaconda3/bin/python3 -m pytest -q tests/test_adapters.py
"""
import hashlib
import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image, ImageDraw

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(REPO, "src")
sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.registry import (ENRICH_QA_GROUPS, ENRICH_QA_SUBTYPES, DatasetSpec,  # noqa: E402
                           load_registry_module, parse_source)
from openembed.tools import tfrecord_peek as tp  # noqa: E402
from openembed.tools import v2_verify as V  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures", "adapters")
MOD = load_registry_module(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
REG = {s.name: s for s in getattr(MOD, "LEGACY_REGISTRY", MOD.REGISTRY)}   # legacy raw fixtures: pre-tree specs
INST = dict(MOD.INSTRUCTIONS)
EXTRA = {s.name: s for s in V.extra_specs(MOD)}


# --------------------------------------------------------------------------- fixtures / helpers
def _load_rows():
    meta = json.load(open(os.path.join(FIX, "real_rows.json")))["records"]
    with open(os.path.join(FIX, "real_rows.tfrecord"), "rb") as fh:
        payloads = list(tp.iter_tfrecord(fh))
    assert len(meta) == len(payloads)
    rows = {}
    for m, p in zip(meta, payloads):
        rows.setdefault(m["label"], []).append((m, p))
    return rows


ROWS = _load_rows()


def row(label, k=0):
    return ROWS[label][k]


def run(spec, payload, *, uri="fixture://shard.tfrecord", ordinal=0, filters=None, ctx=None, **ctx_kw):
    spec = REG.get(spec) or EXTRA.get(spec) if isinstance(spec, str) else spec
    ctx = ctx or A.AdapterContext(**ctx_kw)
    ctx.at(uri, ordinal, filters if filters is not None else {})
    return list(A.adapt(spec, payload, instructions=INST, ctx=ctx)), ctx


def field(payload, name):
    kind, vals = tp.parse_example(payload)[name]
    return vals


def make_ex(**fields) -> bytes:
    feats = {}
    for k, v in fields.items():
        vals = list(v) if isinstance(v, (list, tuple)) else [v]
        if vals and isinstance(vals[0], float):
            feats[k] = (tp.KIND_FLOAT, vals)
        elif vals and isinstance(vals[0], int) and not isinstance(vals[0], bool):
            feats[k] = (tp.KIND_INT64, vals)
        else:
            feats[k] = (tp.KIND_BYTES, [x.encode() if isinstance(x, str) else x for x in vals])
    return tp.encode_example(feats)


def img_bytes(kind="noise", size=(96, 80), fmt="JPEG", seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    w, h = size
    if kind == "noise":
        arr = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        im = Image.fromarray(arr)
    elif kind == "solid":
        im = Image.new("RGB", size, (120, 180, 200))
    elif kind == "gradient":
        x = np.linspace(205, 255, w, dtype=np.float32)[None, :].repeat(h, 0)
        im = Image.fromarray(np.stack([x] * 3, -1).astype(np.uint8))
    elif kind == "text":
        im = Image.new("RGB", size, (255, 255, 255))
        d = ImageDraw.Draw(im)
        for i in range(4):
            d.rectangle([8 + 20 * i, 30, 18 + 20 * i, 50], fill=(200, 0, 120))
    else:
        raise ValueError(kind)
    out = io.BytesIO()
    im.save(out, fmt)
    return out.getvalue()


def assert_valid(rec):
    R.validate_record(rec, check_keys=True)
    assert rec.instruction == ""
    assert rec.group_key != 0


# --------------------------------------------------------------------------- registry coverage
def test_every_registry_spec_has_an_implemented_adapter_path():
    implemented_maps = {"places365_eval", "strip_trailing_period", "mcq_letter_to_option"}
    for s in MOD.REGISTRY:
        assert s.adapter in A.ADAPTERS, s.name
        if s.adapter == "legacy6":
            assert s.layout in ("img_anchor", "t2i_in_jpg", "text_anchor", "img2img"), s.name
        if s.label_map is not None:
            assert s.label_map in implemented_maps, s.name
        if s.adapter == "enrich" and s.enrich_family.startswith("qa_"):
            ids = A._enrich_family_ids(s.enrich_family)
            assert ids and all(0 <= i < len(ENRICH_QA_SUBTYPES) for i in ids)
        if s.adapter == "caption_pool":
            assert A._caption_fields(s), s.name
    misc = A._enrich_family_ids("qa_misc")
    assert misc == {ENRICH_QA_SUBTYPES.index(x) for x in ENRICH_QA_GROUPS["misc"]}


def test_places365_table_equals_eval_vocabulary_fixture():
    labels = json.load(open(os.path.join(FIX, "eval_label_sets.json")))["tasks"]["Place365"]
    assert list(A.PLACES365_EVAL_LABELS) == labels["labels"]
    assert hashlib.sha256("\n".join(A.PLACES365_EVAL_LABELS).encode()).hexdigest() == labels["sha256"]
    norm = {A._norm_label(x) for x in A.PLACES365_EVAL_LABELS}
    assert len(norm) == 365


def test_unknown_adapter_and_layout_raise():
    bad = DatasetSpec(name="x/y", category="qa", wemm_type="qa", task_subtype="t", modality_sig="it>t",
                      adapter="nope", layout=None, sources=("gs://b/x",), enrich_family=None,
                      instruction_key="I-VQA")
    with pytest.raises(A.AdapterError):
        list(A.adapt(bad, make_ex(jpg=b"x"), instructions=INST))
    bad2 = DatasetSpec(**{**bad.__dict__, "adapter": "legacy6", "layout": "sideways"})
    with pytest.raises(A.AdapterError):
        list(A.adapt(bad2, make_ex(jpg=b"x"), instructions=INST))


# --------------------------------------------------------------------------- legacy6
def test_img_anchor_whole_field_prefix_and_provenance():
    m, p = row("hatefulmemes", 0)
    recs, ctx = run("mmeb/HatefulMemes", p, uri=m["uri"], ordinal=m["ordinal"])
    assert len(recs) == 1
    r = recs[0]
    assert_valid(r)
    assert (r.dataset_id, r.modality_sig, r.wemm_type, r.task_subtype) == \
        ("mmeb/HatefulMemes", "i>t", "classification", "binary_hateful")
    assert r.query_image == field(p, "jpg")[0] and r.query_text == ""
    assert r.target_text == "Yes" and r.neg_texts == ["No"]
    assert r.provenance == f"{m['uri']}#0"
    assert r.group_key == R.content_key(r.query_image)
    assert ctx.stats["fix:prefix_stripped"] == 1 and ctx.stats["emit"] == 1


def test_img_anchor_vqa_prefix_strip_keeps_curated_negative():
    _, p = row("okvqa_hn")
    (r,), _ = run("mmeb/OK-VQA", p)
    assert_valid(r)
    assert r.modality_sig == "it>t"
    assert r.query_text == "What breed of horses are those?"
    assert r.target_text == "clydesdale" and r.neg_texts == ["herd"]


def test_t2i_in_jpg_reversal_swap():
    _, p = row("mscoco_t2i")
    jpg = field(p, "jpg")[0]
    (r,), ctx = run("mmeb/MSCOCO_t2i", p)
    assert_valid(r)
    assert r.modality_sig == "t>i"
    assert r.query_text == "A bunch of bananas hanging up on a stand."
    assert r.query_image == b"" and r.target_image == jpg and r.target_text == ""
    assert r.target_key == R.content_key(jpg) == r.group_key          # group_key_field sha1:jpg
    assert ctx.stats.get("warn:t2i_query_text_nonempty", 0) == 0

    _, p = row("visdial_hn")
    (r,), _ = run("mmeb/VisDial", p)
    assert r.query_text.startswith("Q:how old is he\nA:20s\nQ:is it daytime")
    assert "Represent the given dialogue" not in r.query_text

    _, p = row("colpali")                                               # reversed, no prefix
    (r,), _ = run("doc/colpali_train", p)
    assert r.query_text == field(p, "text")[0].decode() and r.target_image == field(p, "jpg")[0]


def test_docvqa_question_to_page_flip_and_qa_twin_from_same_row():
    _, p = row("docvqa_hn")
    (flip,), _ = run("doc/docvqa_q2page", p)
    assert_valid(flip)
    assert flip.modality_sig == "t>i" and flip.task_subtype.endswith("_flip")
    assert flip.query_text == "what is the rjr program no. mentioned ?"
    assert flip.target_image == field(p, "jpg")[0] and flip.target_text == "" and flip.neg_texts == []
    (qa,), _ = run("mmeb/DocVQA", p)
    assert qa.modality_sig == "it>t" and qa.target_text == "700422"
    assert qa.neg_texts == ["three to six year old"] and qa.query_image == flip.target_image


def test_text_anchor_negatives_and_text_group_key():
    _, p = row("msmarco_passage")
    (r,), _ = run("text/msmarco_passage", p)
    assert_valid(r)
    assert r.query_text == "where does george strait live in san antonio"
    assert len(r.neg_texts) == 12 and r.target_text.startswith("George Strait's House.")
    assert r.group_key == R.content_key(b"text", R.normalize_text(r.query_text).encode())
    _, p = row("allnli")
    (r,), _ = run("text/allnli", p)
    assert r.neg_texts == ["A person is at a diner, ordering an omelette."]


def test_img2img_source_image_negative_and_prefixes():
    _, p = row("cirr")
    jpg, cand = field(p, "jpg")[0], field(p, "cand_jpg")[0]
    (r,), _ = run("mmeb/CIRR", p)
    assert_valid(r)
    assert r.modality_sig == "it>i"
    assert r.query_text == "Take mirror effect of same image with bright lightening efect."
    assert r.query_image == jpg and r.target_image == cand and r.neg_images == [jpg]
    (r2,), _ = run("mmeb/CIRR", p, materialize_source_image_neg=False)
    assert r2.neg_images == [] and r2.record_key == r.record_key      # negatives are not key fields

    _, p = row("nights")
    (r,), _ = run("mmeb/NIGHTS", p)
    assert r.modality_sig == "i>i" and r.query_text == "" and r.neg_images == []

    _, p = row("mscoco_grd")
    (r,), _ = run("mmeb/MSCOCO_grd", p)
    assert r.query_text == '"person"'                                   # eval qry_text format

    _, p = row("edit_aurora")
    (r,), _ = run("edit/aurora", p)
    assert r.query_text == "Leave the door while standing closer" and r.neg_images == [field(p, "jpg")[0]]


def test_img2img_row_with_target_identical_to_source_is_dropped():
    im = img_bytes("noise")
    p = make_ex(jpg=im, cand_jpg=im, query_text="make it brighter", neg_text="", text="", src="edit/x")
    recs, ctx = run("edit/aurora", p)
    assert recs == [] and ctx.stats["drop:source_equals_target"] == 1
    recs, ctx = run("mmeb/NIGHTS", make_ex(jpg=im, cand_jpg=im, query_text=MOD.P_NIGHTS))
    assert recs == [] and ctx.stats["drop:source_equals_target"] == 1


def test_cauldron_answer_format_line_and_trailing_period():
    _, p = row("cauldron_vqav2")
    recs, ctx = run("ext/cauldron_vqav2", p, collect_examples=5)
    (r,) = recs
    assert_valid(r)
    assert r.query_text == "What is this photo taken looking through?" and r.target_text == "Net"
    assert ctx.stripped == {"Concise answer only.": 1}
    assert ctx.stats["fix:trailing_period"] == 1


@pytest.mark.parametrize("raw,want", [
    ("Yes.", "Yes"), ("7:27.", "7:27"), ("Alibaba.com.cn.", "Alibaba.com.cn"), ("Nationals Park.", "Nationals Park"),
    ("The man is holding a bat.", "The man is holding a bat."),        # 6 words: a sentence answer
    ("wait...", "wait..."), ("Yes. No.", "Yes. No."), (".", "."), ("no period", "no period"),
])
def test_strip_trailing_period_rules(raw, want):
    assert A.strip_trailing_period(raw) == want


def test_mcq_letter_to_option_real_row_and_edge_cases():
    _, p = row("lov_tqa")
    spec = DatasetSpec(**{**REG["ext/lov_tqa"].__dict__, "enabled": True})
    (r,), ctx = run(spec, p)
    assert_valid(r)
    assert r.query_text == "How many triangles are there?"
    assert r.target_text == "3" and r.neg_texts == ["2", "4", "1", "5"]
    assert ctx.stats["fix:mcq_letter_to_option"] == 1

    open_q = make_ex(jpg=img_bytes(), query_text=MOD.P_VQA + "How many airplanes are there?", text="18",
                     neg_text="", src="vqa/LLaVA-OneVision-Data")
    (r,), ctx = run(spec, open_q)
    assert r.target_text == "18" and ctx.stats["fix:mcq_open_question_kept"] == 1
    letter_only = make_ex(jpg=img_bytes(), query_text=MOD.P_VQA + "Which one?", text="B", neg_text="")
    recs, ctx = run(spec, letter_only)
    assert recs == [] and ctx.stats["drop:mcq_letter_without_choices"] == 1
    bad_letter = make_ex(jpg=img_bytes(), query_text=MOD.P_VQA + "Q?\nChoices:\nA. x\nB. y\nAnswer with the "
                         "option's letter from the given choices directly.", text="D", neg_text="")
    recs, ctx = run(spec, bad_letter)
    assert recs == [] and ctx.stats["drop:mcq_unresolved"] == 1
    assert A.mcq_letter_to_option("Q?\nChoices:\n(A) red\n(B) blue", "(B)") == ("Q?", "blue", ["red"])


def test_src_filters_from_registry_sources():
    spec_vqa, spec_attr = REG["gen/vqa"], REG["gen/cls_attr"]
    _, f_vqa = parse_source(spec_vqa.sources[0])
    _, f_attr = parse_source(spec_attr.sources[0])
    assert f_vqa == {"src": "stage0/vqa"} and f_attr == {"src": "stage0/cls_attr"}
    ctx_v, ctx_a = A.AdapterContext(), A.AdapterContext()
    got_v, got_a = [], []
    for m, p in ROWS["vqa_generated"]:
        got_v += run(spec_vqa, p, filters=f_vqa, ctx=ctx_v, ordinal=m["ordinal"])[0]
        got_a += run(spec_attr, p, filters=f_attr, ctx=ctx_a, ordinal=m["ordinal"])[0]
    assert [r.target_text for r in got_v] == ["a cup", "a ram", "pearls and crystals", "in the hair"]
    assert [r.target_text for r in got_a] == ["brown", "white"]
    assert ctx_v.stats["skip:src_filter"] == 2 and ctx_a.stats["skip:src_filter"] == 4
    assert ctx_v.stats["raw"] == 4 and ctx_a.stats["raw"] == 2

    _, p = row("topup_hotpotqa")
    _, f_hot = parse_source(REG["text/hotpotqa"].sources[0])
    _, f_goo = parse_source(REG["text/gooaq"].sources[0])
    assert len(run("text/hotpotqa", p, filters=f_hot)[0]) == 1
    recs, ctx = run("text/gooaq", p, filters=f_goo)
    assert recs == [] and ctx.stats["skip:src_filter"] == 1


def test_iter_adapted_over_local_shard_with_filter(tmp_path):
    path = tmp_path / "gen.tfrecord"
    with open(path, "wb") as fh:
        for _, p in ROWS["vqa_generated"]:
            fh.write(tp.frame_record(p))
    ctx = A.AdapterContext()
    recs = list(A.iter_adapted(REG["gen/cls_attr"], str(path), instructions=INST, ctx=ctx,
                               source_filters={"src": "stage0/cls_attr"}))
    assert [r.provenance for r in recs] == [f"{path}#1", f"{path}#5"]


# --------------------------------------------------------------------------- v3
def test_v3_places365_template_removed_and_labels_mapped():
    _, p = row("places365")
    (r,), ctx = run("cls/places365", p, collect_examples=3)
    assert_valid(r)
    assert r.query_text == "" and r.target_text == "airfield" and r.license == "Places365 (research use)"
    assert r.neg_texts == ["runway", "airport_terminal", "heliport", "army_base", "parking_lot", "industrial_area"]
    assert set(r.neg_texts) <= set(A.PLACES365_EVAL_LABELS)
    assert ctx.stripped == {"What kind of place is shown in this image?": 1}


def test_places365_map_function_and_unmapped_rows():
    assert A.map_places365("bus station indoor") == "bus_station-indoor"
    assert A.map_places365("wind farm") == "wind_farm"
    assert A.map_places365("apartment building outdoor") == "apartment_building-outdoor"
    assert A.map_places365("underwater ocean deep") == "underwater-ocean_deep"
    assert A.map_places365("Bus_Station-Indoor") == "bus_station-indoor"
    assert A.map_places365("moon base") is None
    tmpl = "Where was this picture taken?"
    recs, ctx = run("cls/places365", make_ex(jpg=img_bytes(), query_text=tmpl, text="moon base",
                                             neg_text="runway", src="classify/places365"))
    assert recs == [] and ctx.stats["drop:label_map_miss"] == 1
    (r,), ctx = run("cls/places365", make_ex(jpg=img_bytes(), query_text=tmpl, text="wind farm",
                                             neg_text="moon base\x1fbus station indoor"))
    assert r.target_text == "wind_farm" and r.neg_texts == ["bus_station-indoor"]
    assert ctx.stats["neg_drop:label_map_miss"] == 1


def test_v3_template_mismatch_is_rejected_not_silently_kept():
    recs, ctx = run("cls/places365", make_ex(jpg=img_bytes(), query_text="Name this scene.", text="airfield"))
    assert recs == [] and ctx.stats["warn:suffix_regex_nomatch"] == 1
    assert ctx.stats["invalid:query_text_must_be_empty"] == 1 and ctx.stats["emit_invalid"] == 1


def test_v3_imagenet21k_first_lemma_policy_and_wnid_group():
    _, p = row("in21k")
    (r,), _ = run("cls/imagenet21k", p)
    assert_valid(r)
    assert r.target_text == "display window" and len(r.neg_texts) == 8
    assert r.group_key == R.content_key(b"wnid", b"n03211789")
    tmpl = "What is this a picture of?"
    (r,), ctx = run("cls/imagenet21k", make_ex(jpg=img_bytes(), query_text=tmpl, text="display window, shop window",
                                               neg_text="shop window, show window\x1fdormer", wnid="n1"))
    assert r.target_text == "display window" and r.neg_texts == ["shop window", "dormer"]
    assert ctx.stats["fix:first_lemma"] == 1
    assert A.first_lemma("tow truck, tow car, wrecker") == "tow truck"


def test_v3_text_retrieval_fixed_prefix():
    _, p = row("topup_hotpotqa")
    (r,), _ = run("text/hotpotqa", p)
    assert_valid(r)
    assert r.query_text == "What country of origin does House of Cosbys and Bill Cosby have in common?"
    assert len(r.neg_texts) == 8 and r.license == "CC BY-SA 4.0" and r.neg_scores == []
    _, p = row("msmarco_v21")
    (r,), _ = run("text/msmarco_v21", p)
    assert r.query_text.startswith(")what was the immediate impact")


def test_v3_docbank_pages_and_spans():
    _, p = row("docbank_pages")
    (r,), _ = run("doc/docbank_pages", p)
    assert_valid(r)
    assert r.modality_sig == "t>i" and r.target_image == field(p, "cand_jpg")[0]
    assert r.neg_images == [field(p, "cand_neg_jpg")[0]] and r.group_key == R.content_key(r.target_image)
    _, p = row("docbank_spans")
    (r,), _ = run("doc/docbank_spans", p)
    assert r.neg_images == [] and r.query_text.startswith("Same as in Fig.2")


def test_v3_llava_short_answer_suffix_and_uid_group():
    spec = REG["ext/llavanext_vqa"]
    q = "Is this a cat?\nAnswer the question using a single word or phrase."
    (r,), ctx = run(spec, make_ex(jpg=img_bytes(), query_text=q, text="Yes", neg_text="No\x1fDog",
                                  src="vqa/open_llavanext", uid="abc"))
    assert r.query_text == "Is this a cat?" and r.neg_texts == ["No", "Dog"]
    assert r.group_key == R.content_key(b"uid", b"abc")
    (r,), ctx = run(spec, make_ex(jpg=img_bytes(), query_text="What is shown?", text="A cat", neg_text=""))
    assert r.query_text == "What is shown?" and ctx.stats["warn:suffix_regex_nomatch"] == 1


# --------------------------------------------------------------------------- enrich
def test_enrich_family_expansion_on_a_real_image():
    _, p = row("enrich", 0)
    jpg = field(p, "jpg")[0]
    out = {}
    for fam in ("cap_web", "cap_dense", "ret", "qa_attribute", "qa_count", "qa_spatial", "qa_object",
                "qa_ocr", "qa_state", "qa_misc"):
        out[fam], _ = run(f"enrich/{fam}", p, uri="gs://e/000004.tfrecord", ordinal=0)
        for r in out[fam]:
            assert_valid(r)
            assert r.group_key == R.content_key(jpg)                  # image content key, not uid
    assert [len(out[f]) for f in out] == [1, 1, 1, 1, 1, 1, 1, 0, 0, 0]
    assert out["cap_web"][0].query_text == "BMW 428i Cabriolet M-Sport Steptronic complet"
    assert out["cap_web"][0].target_image == jpg and out["cap_web"][0].modality_sig == "t>i"
    assert out["cap_dense"][0].target_text.startswith("The image features a silver BMW 428i")
    assert out["ret"][0].query_text == "silver luxury coupe parked next to red flowers and a beige wall"
    att = out["qa_attribute"][0]
    assert att.query_text == "What color are the window shutters on the building?" and att.target_text == "green"
    assert att.neg_texts == ["2", "behind the front left", "yellow plate"]
    assert att.provenance == "gs://e/000004.tfrecord#0|qa=0"
    assert out["qa_count"][0].target_text == "2" and out["qa_count"][0].provenance.endswith("|qa=1")
    assert out["qa_object"][0].neg_texts == ["green", "2", "behind the front left"]


def test_enrich_web_caption_html_unescape():
    _, p = row("enrich", 1)
    (r,), ctx = run("enrich/cap_web", p)
    assert r.query_text == "Handmade Flat Weave Geometric Pattern Red/ Orange Rug (8' x 10')"
    assert ctx.stats["fix:html_unescape"] == 1
    assert A._unescape("a &amp;#39; b") == "a ' b"                    # double-escaped


def _enrich_ex(**over):
    base = dict(jpg=img_bytes(), uid="u1", web_caption="cap", detailed_caption="dense", ret_query="query",
                ret_conf=[0.9], ann_status=[0],
                qa_question=["What color?", "How many?", "What is he doing?", "Who is it?", "Color again?"],
                qa_answer=["red", "2", "running", "Obama", "Red"],
                qa_subtype=[1, 2, 4, 7, 1], qa_conf=[0.95, 0.5, 0.9, 0.85, 0.99])
    base.update(over)
    return make_ex(**base)


def test_enrich_gates_and_sibling_negatives():
    p = _enrich_ex()
    recs, ctx = run("enrich/qa_attribute", p)
    assert [r.target_text for r in recs] == ["red", "Red"]
    # "2" is below the 0.8 confidence gate: neither a positive nor a negative; "Red" == "red" normalized
    assert recs[0].neg_texts == ["running", "Obama"] and recs[1].neg_texts == ["running", "Obama"]
    assert ctx.stats["warn:qa_examples_gated"] == 1
    assert run("enrich/qa_count", p)[0] == []
    misc, _ = run("enrich/qa_misc", p)                                    # action + entity (+knowledge+other)
    assert [r.target_text for r in misc] == ["running", "Obama"]
    for fam in ("cap_web", "ret", "qa_attribute"):
        recs, ctx = run(f"enrich/{fam}", _enrich_ex(ann_status=[2]))
        assert recs == [] and ctx.stats["drop:ann_status"] == 1
    recs, ctx = run("enrich/ret", _enrich_ex(ret_conf=[0.79]))
    assert recs == [] and ctx.stats["drop:ret_conf"] == 1
    recs, ctx = run("enrich/ret", _enrich_ex(ret_query=""))
    assert recs == [] and ctx.stats["drop:ret_empty"] == 1
    recs, ctx = run("enrich/qa_attribute", _enrich_ex(qa_conf=[0.9, 0.9]))
    assert recs == [] and ctx.stats["drop:qa_array_length_mismatch"] == 1
    f32_gate = _enrich_ex(qa_conf=[float(np.float32(0.8))] * 5)
    assert len(run("enrich/qa_attribute", f32_gate)[0]) == 2             # float32(0.8) passes >= 0.8


# --------------------------------------------------------------------------- caption_pool
def test_caption_pool_field_choice_and_group_keys():
    tok = _tokenizer()
    _, p = row("cp_from_jax", 0)
    sha = field(p, "sha256")[0]
    (raw,), _ = run("recap/dc1b_raw", p, tokenizer=tok)
    assert raw.modality_sig == "t>i" and raw.query_text == field(p, "txt")[0].decode()
    (dense,), _ = run("recap/dc1b_dense", p, tokenizer=tok)
    assert dense.modality_sig == "i>t"
    assert dense.target_text == field(p, "llava_llama3_condition_True_dense_weighted_topk")[0].decode()
    (short,), _ = run("recap/dc1b_short", p, tokenizer=tok)
    assert short.target_text == field(p, "llava_caption")[0].decode()
    for r in (raw, dense, short):
        assert_valid(r)
        assert r.group_key == R.content_key(b"sha256", sha)
    _, p = row("dfn", 0)
    (r,), _ = run("dfn/dense", p, tokenizer=tok)
    assert r.target_text.startswith("The image features a black and yellow lawn mower")
    _, p = row("penguin", 1)
    (r,), ctx = run("penguin/dense", p, tokenizer=tok)
    assert r.target_text == field(p, "response")[0].decode() and "<image>" not in r.target_text
    assert r.group_key == R.content_key(r.query_image) and ctx.stats["fix:group_key_from_image"] == 1


_TOK = None


def _tokenizer():
    global _TOK
    if _TOK is None:
        from openembed import prompt_format as pf
        _TOK = pf.load_tokenizer()
    return _TOK


def test_caption_pool_filters():
    tok = _tokenizer()
    _, p = row("cp_from_jax", 1)                                          # "Lionel Richie"
    for kw in ({"tokenizer": tok}, {}):
        recs, ctx = run("recap/dc1b_raw", p, **kw)
        assert recs == [] and ctx.stats["drop:caption_too_short"] == 1
    _, p = row("penguin", 0)                                              # gradient placeholder PNG
    recs, ctx = run("penguin/dense", p, tokenizer=tok)
    assert recs == [] and ctx.stats["drop:blank_image"] == 1

    good = img_bytes("noise", (96, 80))
    base = dict(jpg=good, txt="A red bicycle leaning against a brick wall", status="success",
                sha256="ab" * 32)
    assert len(run("recap/dc1b_raw", make_ex(**base))[0]) == 1
    cases = {
        "drop:status": dict(status="failed_to_download"),
        "drop:small_image": dict(jpg=img_bytes("noise", (200, 40))),
        "drop:blank_image": dict(jpg=img_bytes("solid")),
        "drop:caption_too_long": dict(txt="word " * 700),
        "drop:caption_empty": dict(txt="   "),
        "drop:image_unreadable": dict(jpg=b"\xff\xd8" + b"\x00" * 200),
        "drop:blank_image_bytes": dict(jpg=b"GIF89a" + b"\x00" * 10),
    }
    for key, over in cases.items():
        recs, ctx = run("recap/dc1b_raw", make_ex(**{**base, **over}), tokenizer=tok)
        assert recs == [] and ctx.stats[key] == 1, (key, dict(ctx.stats))
    (r,), ctx = run("recap/dc1b_raw", make_ex(**{**base, "txt": "Jim &amp; Jack&#8217;s Grill on Main Street"}))
    assert r.query_text == "Jim & Jack’s Grill on Main Street" and ctx.stats["fix:html_unescape"] == 1
    # sha256 absent from a record that should have it -> image content key + warning
    no_sha = make_ex(**{k: v for k, v in base.items() if k != "sha256"})
    (r,), ctx = run("recap/dc1b_raw", no_sha)
    assert r.group_key == R.content_key(good) and ctx.stats["fix:group_key_from_image"] == 1


def test_blank_image_gate_calibration_points():
    cfg = A.CaptionPoolConfig()
    assert A._image_gate(img_bytes("solid"), cfg) == "blank_image"
    assert A._image_gate(img_bytes("gradient", (256, 200), fmt="PNG"), cfg) == "blank_image"
    assert A._image_gate(img_bytes("text", (120, 80), fmt="PNG"), cfg) is None
    assert A._image_gate(img_bytes("noise"), cfg) is None
    # fully transparent RGBA whose hidden RGB is noise: blank only after compositing on white
    arr = np.random.default_rng(1).integers(0, 256, (80, 96, 4), dtype=np.uint8)
    arr[..., 3] = 0
    buf = io.BytesIO()
    Image.fromarray(arr, "RGBA").save(buf, "PNG")
    assert A._image_gate(buf.getvalue(), cfg) == "blank_image_transparent"
    # a tiny but real flat graphic is not a placeholder (Penguin has a 94-byte French flag WebP)
    flag = Image.new("RGB", (220, 147))
    for i, c in enumerate([(0, 35, 149), (255, 255, 255), (237, 41, 57)]):
        flag.paste(c, (i * 73, 0, (i + 1) * 73 + 1, 147))
    buf = io.BytesIO()
    flag.save(buf, "WEBP", lossless=True)
    assert len(buf.getvalue()) < 256 and A._image_gate(buf.getvalue(), cfg) is None


# --------------------------------------------------------------------------- distill
def test_distill_false_negative_filter_on_real_rows():
    _, p = row("distill_aokvqa")
    scores = field(p, "teacher_scores")
    (r,), ctx = run("distill/A-OKVQA", p)
    assert_valid(r)
    assert r.query_text == "What is the man in deep water about to catch?" and r.target_text == "frisbee"
    assert r.neg_texts == ["frisby", "throw frisbee", "discus", "foul", "bat", "map"]
    assert r.pos_score == pytest.approx(scores[0]) and r.pos_rank == 0
    cands = field(p, "cand_texts")[0].decode().split("\x1f")
    assert r.neg_scores == pytest.approx([scores[cands.index(t)] for t in r.neg_texts])
    assert ctx.stats["neg_drop:distill_false_negative"] == 2                 # "A Frisbee.", "grabbing frisbee"
    assert all(s < 0.5 * r.pos_score and s < 0.3 for s in r.neg_scores)

    _, p = row("distill_gqa")
    (r,), ctx = run("distill_extra/GQA", p)
    assert r.neg_texts == ["No, the sky is cloudy.", "The sky is dark blue.", "Yes, the sky is cloudy.",
                           "Yes, the sky is light blue and cloudy."]
    assert ctx.stats["neg_drop:distill_false_negative"] == 4


def test_distill_drops_instruction_residue_candidate():
    _, p = row("distill_vn")
    assert "<|image_1|>\nRepresent the given image." in field(p, "cand_texts")[0].decode()
    (r,), ctx = run("distill/VisualNews_i2t", p)
    assert_valid(r)
    assert not any("Represent the given" in t or "<|" in t for t in r.neg_texts)
    assert ctx.stats["neg_drop:instruction_residue"] == 1
    assert len(r.neg_scores) == len(r.neg_texts)


def test_distill_rules_and_malformed_rows():
    assert A.distill_keep(0.29, 1.0) and not A.distill_keep(0.3, 1.0)       # absolute cap
    assert A.distill_keep(0.049, 0.1) and not A.distill_keep(0.05, 0.1)     # relative cap
    spec = EXTRA["distill/A-OKVQA"]
    q = MOD.P_VQA + "What?"
    recs, ctx = run(spec, make_ex(jpg=img_bytes(), query_text=q, text="cat", cand_texts="dog\x1fcat",
                                  teacher_scores=[0.9, 0.1]))
    assert recs == [] and ctx.stats["drop:distill_slot0_mismatch"] == 1
    (r,), ctx = run(spec, make_ex(jpg=img_bytes(), query_text=q, text="cat", cand_texts="cat\x1fdog\x1fcow",
                                  teacher_scores=[0.9, 0.1]))
    assert r.neg_texts == [] and r.neg_scores == [] and ctx.stats["warn:distill_score_count_mismatch"] == 1
    (r,), _ = run(spec, make_ex(jpg=img_bytes(), query_text=q, text="cat", cand_texts="cat\x1fdog\x1fcat",
                                teacher_scores=[0.2, 0.05, 0.01]))
    assert r.neg_texts == ["dog"] and r.neg_scores == pytest.approx([0.05])  # duplicate of the positive dropped
    assert r.pos_rank == 0


# --------------------------------------------------------------------------- v2native
def _v2_record(**over):
    q = img_bytes("noise", seed=3)
    rec = R.RecordV2(dataset_id="grd/refexp_crop", wemm_type="retrieval", task_subtype="grounding_refexp",
                     modality_sig="it>i", query_image=q, query_text='"little girl"',
                     target_image=img_bytes("noise", seed=4), neg_images=[img_bytes("noise", seed=5)],
                     neg_scores=[0.25], license="L", provenance="gs://x/y.tfrecord#7|img_sha256=ab")
    for k, v in over.items():
        setattr(rec, k, v)
    return R.assign_keys(rec, source_image=q)


def test_v2native_identity_roundtrip_and_spec_fields():
    rec = _v2_record()
    payload = R.encode_example(rec)
    (out,), ctx = run("grd/refexp_crop", payload, uri="gs://v2/shard", ordinal=3)
    assert_valid(out)
    for name in ("record_key", "target_key", "group_key", "query_image", "query_text", "target_image",
                 "neg_images", "license", "dataset_id", "modality_sig"):
        assert getattr(out, name) == getattr(rec, name), name
    assert out.neg_scores == pytest.approx([0.25])
    assert out.task_subtype == REG["grd/refexp_crop"].task_subtype and ctx.stats["fix:task_subtype_from_spec"] == 1
    assert out.provenance == "gs://v2/shard#3|gs://x/y.tfrecord#7|img_sha256=ab"
    (out2,), _ = run("grd/refexp_crop", tp.parse_example(payload), uri="gs://v2/shard", ordinal=3)
    assert out2.to_dict() == out.to_dict()                                  # peek-dict input form


def test_v2native_rejects_mismatched_or_stale_rows():
    recs, ctx = run("grd/oi_crop", R.encode_example(_v2_record()))
    assert recs == [] and ctx.stats["invalid:dataset_id_mismatch"] == 1
    recs, ctx = run("grd/refexp_crop", R.encode_example(_v2_record(modality_sig="it>it", target_text='"x"')))
    assert recs == [] and ctx.stats["invalid:modality_sig_mismatch"] == 1
    stale = _v2_record()
    stale.query_text = '"big girl"'                                          # keys no longer match
    recs, ctx = run("grd/refexp_crop", R.encode_example(stale))
    assert recs == [] and ctx.stats["emit_invalid"] == 1
    assert any(k.startswith("invalid:record_key") for k in ctx.stats)
    kept, _ = run("grd/refexp_crop", R.encode_example(stale), keep_invalid=True)
    assert len(kept) == 1
    inst = _v2_record(instruction="Select the portion")
    (out,), ctx = run("grd/refexp_crop", R.encode_example(inst))
    assert out.instruction == "" and ctx.stats["fix:instruction_cleared"] == 1


# --------------------------------------------------------------------------- invariants
def test_same_row_same_record_across_input_forms_and_runs():
    for label, name in (("okvqa_hn", "mmeb/OK-VQA"), ("enrich", "enrich/qa_attribute"), ("cirr", "mmeb/CIRR"),
                        ("places365", "cls/places365"), ("distill_gqa", "distill_extra/GQA")):
        m, p = row(label)
        a, _ = run(name, p, uri=m["uri"], ordinal=m["ordinal"])
        b, _ = run(name, p, uri=m["uri"], ordinal=m["ordinal"])
        peek = tp.parse_example(p)
        c, _ = run(name, peek, uri=m["uri"], ordinal=m["ordinal"])
        plain = {k: vals for k, (_, vals) in peek.items()}
        d, _ = run(name, plain, uri=m["uri"], ordinal=m["ordinal"])
        assert [r.to_dict() for r in a] == [r.to_dict() for r in b] == [r.to_dict() for r in c] == \
            [r.to_dict() for r in d], label


def test_keys_follow_the_records_spec_independently_recomputed():
    _, p = row("okvqa_hn")
    (r,), _ = run("mmeb/OK-VQA", p)
    jpg = field(p, "jpg")[0]
    parts = [b"mmeb/OK-VQA", b"it>t", jpg, b"What breed of horses are those?", b"", b"clydesdale"]
    h = hashlib.blake2b(b"\x1e".join(parts), digest_size=8).digest()
    assert r.record_key == int.from_bytes(h, "little", signed=True)
    assert r.target_key == R.content_key(b"clydesdale")
    # instruction text never enters a key: a different instruction table gives the same keys
    other = {k: v + " (changed)" for k, v in INST.items()}
    (r2,) = list(A.adapt(REG["mmeb/OK-VQA"], p, instructions=other, ctx=A.AdapterContext().at("fixture://shard.tfrecord", 0)))
    assert (r2.record_key, r2.target_key, r2.group_key) == (r.record_key, r.target_key, r.group_key)


def test_instruction_residue_rejects_query_and_drops_negative():
    doubled = MOD.P_VQA + MOD.P_VQA + "what is it?"
    recs, ctx = run("mmeb/OK-VQA", make_ex(jpg=img_bytes(), query_text=doubled, text="a cat", neg_text="a dog"))
    assert recs == [] and ctx.stats["invalid:instruction_residue"] == 1
    kept, _ = run("mmeb/OK-VQA", make_ex(jpg=img_bytes(), query_text=doubled, text="a cat"), keep_invalid=True)
    assert len(kept) == 1
    (r,), ctx = run("mmeb/OK-VQA", make_ex(jpg=img_bytes(), query_text=MOD.P_VQA + "what is it?", text="a cat",
                                           neg_text="<|image_1|>\nRepresent the given image.\x1fa dog\x1fA Cat"))
    assert r.neg_texts == ["a dog"]
    assert ctx.stats["neg_drop:instruction_residue"] == 1 and ctx.stats["neg_drop:equals_positive"] == 1


def test_invalid_rows_are_counted_and_dropped():
    recs, ctx = run("mmeb/OK-VQA", make_ex(jpg=img_bytes(), query_text=MOD.P_VQA + "what?", text="  "))
    assert recs == [] and ctx.stats["emit_invalid"] == 1
    assert ctx.stats["invalid:target_text_must_be_non_blank"] == 1
    recs, ctx = run("mmeb/OK-VQA", make_ex(jpg=b"", query_text=MOD.P_VQA + "what?", text="x"))
    assert recs == [] and ctx.stats["invalid:query_image_must_be_present"] == 1
    recs, ctx = run("mmeb/OK-VQA", make_ex(jpg=img_bytes(), query_text="what?", text="x"))
    assert len(recs) == 1 and ctx.stats["warn:prefix_missing"] == 1


def test_media_placeholders_are_removed_from_text():
    (r,), ctx = run("ext/llavanext_vqa", make_ex(jpg=img_bytes(), query_text="<image>\nWhat is this?", text="A cat"))
    assert r.query_text == "What is this?" and ctx.stats["fix:media_placeholder_stripped"] == 1


def test_every_fixture_row_adapts_to_valid_records_without_residue():
    label_to_specs = {
        "hatefulmemes": ["mmeb/HatefulMemes"], "okvqa_hn": ["mmeb/OK-VQA"], "mscoco_t2i": ["mmeb/MSCOCO_t2i"],
        "visdial_hn": ["mmeb/VisDial"], "mscoco_i2t_hn": ["mmeb/MSCOCO_i2t"], "imagenet1k_hn": ["mmeb/ImageNet-1K"],
        "n24news_hn": ["mmeb/N24News"], "docvqa_hn": ["mmeb/DocVQA", "doc/docvqa_q2page"],
        "msmarco_passage": ["text/msmarco_passage"], "allnli": ["text/allnli"], "nq": ["text/nq"],
        "colpali": ["doc/colpali_train"], "cirr": ["mmeb/CIRR"], "nights": ["mmeb/NIGHTS"],
        "mscoco_grd": ["mmeb/MSCOCO_grd"], "edit_aurora": ["edit/aurora"], "cauldron_vqav2": ["ext/cauldron_vqav2"],
        "places365": ["cls/places365"], "in21k": ["cls/imagenet21k"], "topup_hotpotqa": ["text/hotpotqa"],
        "msmarco_v21": ["text/msmarco_v21"], "vqa_generated": ["gen/vqa"], "docbank_spans": ["doc/docbank_spans"],
        "docbank_pages": ["doc/docbank_pages"], "enrich": [s for s in REG if s.startswith("enrich/")],
        "cp_from_jax": ["recap/dc1b_raw", "recap/dc1b_dense", "recap/dc1b_short"], "dfn": ["dfn/raw", "dfn/dense"],
        "penguin": ["penguin/dense"], "distill_aokvqa": ["distill/A-OKVQA"], "distill_gqa": ["distill_extra/GQA"],
        "distill_vn": ["distill/VisualNews_i2t"],
    }
    always, _ = V.global_needles(MOD)
    n = 0
    for label, specs in label_to_specs.items():
        for m, p in ROWS[label]:
            for name in specs:
                recs, ctx = run(name, p, uri=m["uri"], ordinal=m["ordinal"], tokenizer=_tokenizer())
                for r in recs:
                    assert_valid(r)
                    assert r.provenance.startswith(f"{m['uri']}#{m['ordinal']}")
                    texts = [r.query_text, r.target_text, *r.neg_texts]
                    assert not [x for _, x in always if any(x in t for t in texts)], (name, texts)
                    n += 1
    assert n >= 50


# --------------------------------------------------------------------------- v2_verify helpers
def test_spread_and_distribute():
    assert V.spread(69, 3) == [0, 34, 68]
    assert V.spread(2, 3) == [0, 1]
    assert V.spread(10, 1) == [0] and V.spread(0, 3) == []
    assert V.distribute(1000, [400, 5000, 5000]) == [334, 333, 333]
    assert V.distribute(1000, [100, 5000, 5000]) == [100, 450, 450]
    assert sum(V.distribute(7, [1, 1, 1])) == 3


def test_global_needles_scope_templates_to_their_datasets():
    always, by_regex = V.global_needles(MOD)
    texts = {t for _, t in always}
    assert MOD.P_VQA.strip() in texts and "Represent the given cropped image of the object" in texts
    assert "What object is shown in this image?" not in texts
    assert "What object is shown in this image?" in {t for _, t in by_regex[MOD.RX_IN21K_TEMPLATES]}


def test_store_reads_local_prefixes(tmp_path):
    store = V.Store(str(tmp_path / "cache"))
    path = os.path.join(FIX, "real_rows.tfrecord")
    p5, eof = store.read_prefix(path, 5)
    assert len(p5) == 5 and not eof
    pall, eof = store.read_prefix(path, 10_000)
    assert len(pall) == 41 and eof


class _SerialPool:
    def map(self, fn, it, chunksize=1):
        return map(fn, it)


def test_verify_dataset_end_to_end_on_fixture_rows():
    items = [(m["ordinal"], p) for m, p in ROWS["hatefulmemes"]]
    smp = V.ShardSample(uri="fixture://hm", filters={}, items=items, n_read=2, eof=True)
    labels = json.load(open(os.path.join(FIX, "eval_label_sets.json")))["tasks"]
    spec = REG["mmeb/HatefulMemes"]
    res = V.verify_dataset(spec, INST, [smp], tokenizer=_tokenizer(), decode_pool=_SerialPool(), labels=labels,
                           needles=V.global_needles(MOD))
    assert res["records"] == res["valid"] == 2 and res["pass_rate"] == 1.0 and res["leaked"] == 0
    assert res["labels"]["targets_in_vocab_frac"] == 1.0 and res["labels"]["negatives_in_vocab_frac"] == 1.0
    assert res["decode"]["unique_images"] == 2 and res["decode"]["failed_images"] == 0
    assert res["negatives"].get("text_equals_positive", 0) == 0
    assert res["tokens"]["query_text_p50_p99"][0] > 10 and not res["tokens"]["encode_errors"]
    res.update(status="ok", shards=[{"uri": "fixture://hm"}], available_shards=1, extra=False)
    verdict, fails, warns = V.judge(spec, res)
    assert verdict == "FAIL" and len(fails) == 1 and fails[0].startswith("sampled 2 raw records")
