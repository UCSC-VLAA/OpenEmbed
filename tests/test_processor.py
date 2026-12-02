"""SampleProcessor: WeMM-exact rendering of training rows, per-document positions, keys, negatives.

Golden equality: for every MMEB eval task, a RecordV2 is built from the golden raw row (the eval
query as the query side, the eval candidate as the target side) with the equivalent training
modality signature and the REGISTRY instructions; the processor's token ids must equal the golden
``input_ids_rle`` produced by WeMM's own pipeline at eval ``max_pixels``, image candidates with
their ``tgt_inst`` included. Real MMEB images are not in the repo; images of the recorded original
size are synthesized (token ids depend only on the resized grid, which is checked too).
"""
from __future__ import annotations

import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from models.qwen35_positions import hf_position_ids  # noqa: E402
from openembed import adapters as A  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.processor import (ROLE_LABEL, ROLE_NEGATIVE, ROLE_POSITIVE, ROLE_QUERY, DocLimits,  # noqa: E402
                            RowRejected, SampleProcessor)
from openembed.registry import DatasetSpec, load_registry_module  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures")
MOD = load_registry_module(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
INST = dict(MOD.INSTRUCTIONS)
REG = {s.name: s for s in getattr(MOD, "LEGACY_REGISTRY", MOD.REGISTRY)}   # legacy raw fixtures: pre-tree specs
with open(os.path.join(FIX, "wemm_prompt_goldens.json")) as _f:
    GOLDEN = json.load(_f)
MMEB = [s for s in GOLDEN["samples"] if s["kind"] == "mmeb"]

EVAL_LIMITS = DocLimits(bin_len=16384, max_text_tokens=10 ** 6, image_max_tokens=8192, image_min_tokens=64,
                        max_image_patches=0)
QKEY = {t: k for k, ts in MOD.INSTRUCTION_EVAL_TASKS.items() for t in ts}
TKEY = {t: k for k, ts in MOD.TARGET_INSTRUCTION_EVAL_TASKS.items() for t in ts}

PARSER_SIG = {"image_cls": "i>t", "image_qa": "it>t", "image_i2t": "i>t", "image_t2i": "t>i", "image_i2i_vg": "it>i"}
PARSER_TYPE = {"image_cls": "classification", "image_qa": "qa", "image_i2t": "retrieval", "image_t2i": "retrieval",
               "image_i2i_vg": "retrieval"}


@pytest.fixture(scope="module")
def tok():
    return pf.load_tokenizer()


def unrle(pairs):
    out = []
    for t, n in pairs:
        out.extend([t] * n)
    return out


_IMG_CACHE: dict = {}


def synth_image(ref: str, wh) -> bytes:
    """Deterministic noise PNG of the golden image's original size (one per distinct golden ref)."""
    key = (ref, tuple(wh))
    if key not in _IMG_CACHE:
        w, h = wh
        rng = np.random.default_rng(abs(hash(ref)) % (2 ** 32))
        buf = io.BytesIO()
        Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
        _IMG_CACHE[key] = buf.getvalue()
    return _IMG_CACHE[key]


def eval_sig(task: str, qry: dict, cand: dict) -> str:
    parser = qry["parser"]
    sig = PARSER_SIG[parser]
    if parser in ("image_cls", "image_i2t") and qry["raw"]["qry_text"]:
        sig = "it>t"                                   # N24News: image + caption
    if parser == "image_i2i_vg" and not qry["raw"]["qry_text"]:
        sig = "i>i"                                    # NIGHTS
    if parser in ("image_t2i", "image_i2i_vg") and cand["raw"]["tgt_text"].strip():
        sig = sig.replace(">i", ">it")                 # WebQA, EDIS, OVEN, RefCOCO-Matching
    return sig


def eval_spec(task: str, sig: str, parser: str) -> DatasetSpec:
    return DatasetSpec(name=f"mmeb_eval/{task}", category="qa", wemm_type=PARSER_TYPE[parser],
                       task_subtype="eval", modality_sig=sig, adapter="v2native", layout=None,
                       sources=("gs://x/y",), enrich_family=None, instruction_key=QKEY[task],
                       target_instruction_key=TKEY.get(task) if sig.split(">")[1] != "t" else None)


def golden_pairs():
    by_task: dict = {}
    for s in MMEB:
        by_task.setdefault(s["task"], {"qry": [], "cand": []})[s["side"]].append(s)
    out = []
    for task, d in sorted(by_task.items()):
        for cand in d["cand"]:
            out.append(pytest.param(task, d["qry"][0], cand, id=cand["id"]))
    return out


def record_from_golden(task, qry, cand, sig) -> R.RecordV2:
    q_side, t_side = sig.split(">")
    rec = R.RecordV2(dataset_id=f"mmeb_eval/{task}", modality_sig=sig)
    if "i" in q_side:
        im = qry["images"][0]
        rec.query_image = synth_image(im["ref"], im["orig_wh"])
    if "t" in q_side:
        rec.query_text = qry["raw"]["qry_text"]
    if "i" in t_side:
        im = cand["images"][0]
        rec.target_image = synth_image(im["ref"], im["orig_wh"])
    rec.target_text = cand["raw"]["tgt_text"]
    R.assign_keys(rec)
    return rec


@pytest.mark.parametrize("task,qry,cand", golden_pairs())
def test_processor_reproduces_golden_ids_query_and_candidate(task, qry, cand, tok):
    sig = eval_sig(task, qry, cand)
    spec = eval_spec(task, sig, qry["parser"])
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: EVAL_LIMITS}, decode_pixels=False)
    rec = record_from_golden(task, qry, cand, sig)
    row = proc.process(spec, rec)
    # candidate side: image candidates carry the registry target instruction (tgt_inst)
    assert row.positive.ids.tolist() == unrle(cand["input_ids_rle"]), cand["id"]
    got_grids = [row.images[s].grid for s in row.positive.image_slots]
    assert [list(g) for g in got_grids] == cand["image_grid_thw"]
    # query side (ImageNet-A's eval query uses a hardcoded instruction that has no training twin)
    if task != "ImageNet-A":
        assert row.query.ids.tolist() == unrle(qry["input_ids_rle"]), qry["id"]
        assert [list(row.images[s].grid) for s in row.query.image_slots] == qry["image_grid_thw"]
    for doc in (row.query, row.positive):
        assert doc.ids[-2:].tolist() == [pf.IM_END_ID, pf.EMBEDDING_ID]
        grids = [row.images[s].grid for s in doc.image_slots] or None
        want = hf_position_ids(doc.ids[None].astype(np.int64), None, grids)[:, 0, :]
        assert np.array_equal(doc.positions, want.astype(np.int32))


def test_golden_coverage_includes_image_candidates_with_tgt_inst():
    tasks = {c.values[0] for c in golden_pairs()}
    assert len(tasks) == 36
    img = [c for c in golden_pairs() if c.values[2]["images"]]
    assert len(img) == 28                              # 14 image-candidate tasks x 2
    assert any("expressions:  " in pf.render(c.values[2]["conv"]) for c in img)


def test_pixel_decode_path_gives_the_same_ids_and_uint8_patches(tok):
    pairs = [p.values for p in golden_pairs() if p.values[0] in ("CIRR", "RefCOCO-Matching", "OK-VQA", "MSCOCO")]
    for task, qry, cand in pairs:
        sig = eval_sig(task, qry, cand)
        spec = eval_spec(task, sig, qry["parser"])
        rec = record_from_golden(task, qry, cand, sig)
        sizes = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: EVAL_LIMITS},
                                decode_pixels=False).process(spec, rec)
        full = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: EVAL_LIMITS}).process(spec, rec)
        assert [d.ids.tolist() for d in full.docs()] == [d.ids.tolist() for d in sizes.docs()]
        for slot, im in full.images.items():
            assert im.patches is not None and im.patches.dtype == np.uint8
            assert im.patches.shape == (im.n_tokens * 4, 768)
            assert sizes.images[slot].patches is None and sizes.images[slot].grid == im.grid
        if task == "RefCOCO-Matching" and qry["images"][0]["ref"] == cand["images"][0]["ref"]:
            # the same eval image on both sides: one decode, one shared image slot
            assert len(full.images) == 1 and full.query.image_slots == full.positive.image_slots


# --------------------------------------------------------------------------- limits
def _mk_spec(name, sig, **kw):
    kw.setdefault("wemm_type", "retrieval")
    return DatasetSpec(name=name, category="t2t", task_subtype="x", modality_sig=sig, adapter="v2native",
                       layout=None, sources=("gs://x/y",), enrich_family=None,
                       instruction_key=kw.pop("instruction_key", "N-MARCO"), **kw)


def png(w, h, seed=0, fmt="PNG"):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format=fmt)
    return buf.getvalue()


def test_truncation_cuts_text_only_and_keeps_template_tail(tok):
    spec = _mk_spec("text/long", "t>t")
    lim = DocLimits(bin_len=96, max_text_tokens=1024, image_max_tokens=1280, image_min_tokens=64, max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim})
    long_text = " ".join(f"word{i}" for i in range(400))
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="t>t", query_text=long_text,
                                   target_text="short answer"))
    row = proc.process(spec, rec)
    assert row.query.n_tokens == 96 and row.query.text_tokens_cut > 0
    assert row.query.ids[-2:].tolist() == [pf.IM_END_ID, pf.EMBEDDING_ID]
    full = pf.encode(tok, pf.build_query_text("image_t2i", INST["N-MARCO"], long_text), [])
    assert row.query.ids[:94].tolist() == full[:94]    # the head and the first text tokens are kept
    assert row.positive.text_tokens_cut == 0 and row.stats["docs_text_truncated"] == 1
    # the geometry text cap applies even when the bin is large
    lim2 = DocLimits(bin_len=4096, max_text_tokens=50, image_max_tokens=1280, image_min_tokens=64, max_image_patches=0)
    row2 = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim2}).process(spec, rec)
    assert row2.query.n_tokens == 50 + 5


def test_oversized_image_is_resized_to_fit_and_counted(tok):
    spec = _mk_spec("mmeb/fake_vqa", "it>t", wemm_type="qa", instruction_key="I-VQA")
    lim = DocLimits(bin_len=300, max_text_tokens=1024, image_max_tokens=1280, image_min_tokens=64, max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim})
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="it>t", query_image=png(1024, 1024),
                                   query_text="what is shown?", target_text="noise"))
    row = proc.process(spec, rec)
    (im,) = row.images.values()
    assert im.resized_to_fit and im.n_tokens <= 300 - 6 - 64 and row.stats["image_resized_to_fit"] == 1
    assert row.query.n_tokens <= 300 and row.query.ids[-1] == pf.EMBEDDING_ID
    # the shard patch region caps the image too
    lim3 = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=1280, image_min_tokens=64,
                     max_image_patches=4 * 200)
    (im3,) = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim3}).process(spec, rec).images.values()
    assert im3.n_tokens <= 200 and im3.resized_to_fit


def test_aspect_ratio_and_undecodable_images_are_rejected(tok):
    spec = _mk_spec("mmeb/fake_vqa", "it>t", wemm_type="qa", instruction_key="I-VQA")
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=1280, image_min_tokens=64, max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim})
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="it>t", query_image=png(6567, 33),
                                   query_text="q?", target_text="a"))
    with pytest.raises(RowRejected) as ei:
        proc.process(spec, rec)
    assert ei.value.reason == "image_value_error"
    rec.query_image = b"\xff\xd8\xff\xe0 not really a jpeg" * 8
    with pytest.raises(RowRejected) as ei:
        proc.process(spec, rec)
    assert ei.value.reason == "image_decode_error"


# --------------------------------------------------------------------------- keys + negatives
def test_keys_follow_the_loss_key_rule(tok):
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    img_q, img_t = png(64, 48, 1), png(80, 60, 2)
    cases = [
        (_mk_spec("a/it2t", "it>t", wemm_type="qa", instruction_key="I-VQA"),
         R.RecordV2(modality_sig="it>t", query_image=img_q, query_text="What  Is it?", target_text="A Cat")),
        (_mk_spec("a/i2t", "i>t", instruction_key="I-COCOi2t"),
         R.RecordV2(modality_sig="i>t", query_image=img_q, target_text="caption")),
        (_mk_spec("a/t2i", "t>i", instruction_key="I-COCOt2i", target_instruction_key="T-IMG"),
         R.RecordV2(modality_sig="t>i", query_text="A dog", target_image=img_t)),
    ]
    for spec, rec in cases:
        rec.dataset_id = spec.name
        R.assign_keys(rec)
        row = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim}).process(spec, rec)
        q = spec.modality_sig.split(">")[0]
        norm = R.normalize_text(rec.query_text).encode()
        want_q = {"i": R.content_key(img_q), "t": R.content_key(norm), "it": R.content_key(img_q, norm)}[q]
        assert row.q_key == want_q
        assert row.q_key != rec.group_key or q == "i"
        assert row.positive.c_key == R.target_key_for(spec.modality_sig, rec.target_image, rec.target_text)
    k = N.split_key64_np(np.asarray([-1, 0, 2 ** 40 + 7, -(2 ** 63)], dtype=np.int64))
    assert k.dtype == np.int32 and k.shape == (4, 2)
    back = (k[:, 0].astype(np.int64) << 32) | (k[:, 1].astype(np.int64) & 0xFFFFFFFF)
    assert back.tolist() == [-1, 0, 2 ** 40 + 7, -(2 ** 63)]


def test_source_image_negative_shares_the_query_pixels(tok):
    spec = REG["mmeb/CIRR"]
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    src, tgt = png(96, 64, 3, "JPEG"), png(64, 96, 4, "JPEG")
    raw = tp.encode_example({"jpg": ("bytes", [src]), "cand_jpg": ("bytes", [tgt]),
                             "query_text": ("bytes", [(MOD.P_CIRR + "make it red").encode()])})
    (rec,) = list(A.adapt(spec, raw, instructions=INST, ctx=A.AdapterContext()))
    assert rec.neg_images and rec.neg_images[0] is rec.query_image
    row = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim}).process(spec, rec)
    assert len(row.negatives) == 1 and row.negatives[0].role == ROLE_NEGATIVE
    assert row.negatives[0].image_slots == row.query.image_slots          # one decode, shared patches
    assert len(row.images) == 2
    assert row.negatives[0].c_key == R.content_key(src) != row.positive.c_key
    # candidate-side rendering: image + "Represent the given image."
    want = pf.encode(tok, "Represent the given image.", [row.images[row.positive.image_slots[0]].n_tokens])
    assert row.positive.ids.tolist() == want


def test_refexp_matching_negatives_pair_with_the_shared_target_image(tok):
    spec = REG["grd/refexp_matching"]
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    image = png(120, 90, 5)
    rec = R.RecordV2(dataset_id=spec.name, modality_sig="it>it", query_image=image, query_text='"left dog"',
                     target_image=image, target_text='"brown dog on the left"',
                     neg_texts=['"cat"', '"table"', '"window"', '"extra beyond k"'])
    R.assign_keys(rec, source_image=image)
    row = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim}).process(spec, rec)
    assert len(row.images) == 1 and len(row.negatives) == spec.k_train_text == 3
    for neg, text in zip(row.negatives, rec.neg_texts):
        assert neg.image_slots == row.positive.image_slots
        assert neg.c_key == R.target_key_for("it>it", image, text)
        n_img = row.images[neg.image_slots[0]].n_tokens
        assert neg.ids.tolist() == pf.encode(tok, INST["T-REFM"] + " " + text, [n_img])
    assert "expressions:  " in pf.render(pf.user_messages(INST["T-REFM"] + " " + rec.target_text, 1))


def test_fewer_than_k_negatives_is_fine_and_counted(tok):
    spec = REG["cls/imagenet21k"]
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    rec = R.RecordV2(dataset_id=spec.name, modality_sig="i>t", query_image=png(64, 64, 6), target_text="dog",
                     neg_texts=["wolf", "fox"])
    R.assign_keys(rec)
    row = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim}).process(spec, rec)
    assert [d.role for d in row.docs()] == [ROLE_QUERY, ROLE_POSITIVE, ROLE_NEGATIVE, ROLE_NEGATIVE]
    assert row.stats["neg_below_k"] == 1 and row.stats["n_neg_text"] == 2


def test_label_docs_and_label_index(tok):
    spec = REG["mmeb/VOC2007"]
    labels = json.load(open(os.path.join(FIX, "adapters", "eval_label_sets.json")))["tasks"]["VOC2007"]["labels"]
    vocab = N.LabelVocab.from_json({"dataset_id": spec.name, "labels": labels})
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim}, label_vocabs={spec.name: vocab})
    doc = proc.label_doc(spec, labels[3])
    assert doc.role == ROLE_LABEL and doc.ids.tolist() == pf.encode(tok, labels[3], [])
    assert doc.c_key == R.target_key_for("i>t", b"", labels[3])
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="i>t", query_image=png(64, 64, 7),
                                   target_text=labels[5]))
    row = proc.process(spec, rec)
    assert row.label_index == 5 and row.positive.c_key == proc.label_doc(spec, labels[5]).c_key
    rec2 = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="i>t", query_image=png(64, 64, 8),
                                    target_text="not a voc label"))
    assert proc.process(spec, rec2).stats["label_not_in_vocab"] == 1


def test_label_pool_assignment_is_deterministic_global_once_partition():
    kw = dict(seed=3, step=17, dataset_id="mmeb/ImageNet-1K")
    parts = [N.label_pool_assignment(1000, 1024, host_index=h, n_hosts=8, **kw) for h in range(8)]
    allidx = np.concatenate(parts)
    assert sorted(allidx.tolist()) == list(range(1000))           # every label exactly once globally
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
    again = N.label_pool_assignment(1000, 1024, host_index=2, n_hosts=8, **kw)
    assert np.array_equal(again, parts[2])
    assert not np.array_equal(N.label_pool_assignment(1000, 1024, host_index=2, n_hosts=8, seed=3, step=18,
                                                      dataset_id="mmeb/ImageNet-1K"), parts[2])
    big = [N.label_pool_assignment(21000, 1024, host_index=h, n_hosts=4, **kw) for h in range(4)]
    union = np.concatenate(big)
    assert len(union) == 1024 and len(set(union.tolist())) == 1024 and union.max() < 21000
    full = N.label_pool_assignment(1000, 1024, host_index=5, n_hosts=8, mode="per_host_full", **kw)
    assert len(full) == 1000


def test_mined_sidecar_join_contract(tok):
    base = REG["text/msmarco_passage"]
    import dataclasses
    spec = dataclasses.replace(base, name="text/mined_demo", neg_primary="mined", neg_fallback="neg_text",
                               k_train_text=3)
    lim = DocLimits(bin_len=2048, max_text_tokens=1024, image_max_tokens=256, image_min_tokens=64, max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: lim})
    rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="t>t", query_text="what is rope",
                                   target_text="rope is a cord", neg_texts=["curated 1", "curated 2"]))
    line = json.dumps({"record_key": rec.record_key, "top_ids": list(range(100)), "top_scores": [0.5] * 100,
                       "pos_score": 0.9, "neg_texts": ["mined a", "Rope is a cord", "mined b", "mined c", "mined d"],
                       "neg_text_scores": [0.8, 0.89, 0.7, 0.6, 0.5]})
    side = N.JsonlMinedSidecar([line])
    entry = side.get(rec.record_key)
    row = proc.process(spec, rec, mined=entry)
    texts = [d.ids.tolist() for d in row.negatives]
    assert texts == [pf.encode(tok, t, []) for t in ("mined a", "mined b", "mined c")]  # positive dropped, k=3
    miss = proc.process(spec, rec, mined=None)                   # no entry: fallback source
    assert [d.ids.tolist() for d in miss.negatives] == [pf.encode(tok, t, []) for t in ("curated 1", "curated 2")]
    assert miss.stats["mined_miss"] == 1
    with pytest.raises(ValueError, match="more than 20"):
        N.JsonlMinedSidecar([json.dumps({"record_key": 1, "neg_texts": [f"n{i}" for i in range(21)]})])
    with pytest.raises(ValueError, match="duplicate"):
        N.JsonlMinedSidecar([line, line])
    other = N.MinedEntry(record_key=rec.record_key + 1, neg_texts=("x",))
    with pytest.raises(ValueError, match="joined to record"):
        proc.process(spec, rec, mined=other)


def test_real_adapter_rows_process_end_to_end(tok):
    meta = json.load(open(os.path.join(FIX, "adapters", "real_rows.json")))["records"]
    with open(os.path.join(FIX, "adapters", "real_rows.tfrecord"), "rb") as fh:
        payloads = list(tp.iter_tfrecord(fh))
    label_spec = {"okvqa_hn": "mmeb/OK-VQA", "mscoco_t2i": "mmeb/MSCOCO_t2i", "visdial_hn": "mmeb/VisDial",
                  "mscoco_i2t_hn": "mmeb/MSCOCO_i2t", "imagenet1k_hn": "mmeb/ImageNet-1K",
                  "n24news_hn": "mmeb/N24News", "docvqa_hn": "mmeb/DocVQA", "msmarco_passage": "text/msmarco_passage",
                  "hatefulmemes": "mmeb/HatefulMemes"}
    lim = DocLimits(bin_len=4096, max_text_tokens=1024, image_max_tokens=1280, image_min_tokens=64, max_image_patches=0)
    specs = {n: REG[n] for n in set(label_spec.values())}
    proc = SampleProcessor(specs, INST, tok, limits={n: lim for n in specs})
    done = 0
    for m, p in zip(meta, payloads):
        name = label_spec.get(m["label"])
        if name is None:
            continue
        ctx = A.AdapterContext().at(m["uri"], m["ordinal"])
        for rec in A.adapt(REG[name], p, instructions=INST, ctx=ctx):
            row = proc.process(REG[name], rec)
            for d in row.docs():
                assert d.ids[-1] == pf.EMBEDDING_ID and d.positions.shape == (3, d.n_tokens)
            assert len([d for d in row.negatives]) <= REG[name].k_train_text + REG[name].k_train_image
            done += 1
    assert done >= 9


def test_answer_norm_collapses_the_positive_and_an_equivalent_negative():
    """A short-answer dataset: '2' as the positive and 'Two.' as a shipped negative are the same answer.
    With answer_norm the negative gets the positive's candidate key (so mask (b) removes it) and
    select_negatives drops it from the shipped list; without the flag both survive as distinct columns."""
    import dataclasses
    from openembed import negatives as N
    spec = next(s for s in MOD.REGISTRY if s.name == "mmeb/GQA")
    assert spec.answer_norm and spec.modality_sig == "it>t"
    rec = R.RecordV2(dataset_id=spec.name, wemm_type="qa", task_subtype="x", modality_sig="it>t",
                     query_image=b"\xff\xd8fake", query_text="how many?", target_text="2",
                     neg_texts=["Two.", "three"])
    plain = dataclasses.replace(spec, answer_norm=False, k_train_text=2, neg_primary="neg_texts")
    on = dataclasses.replace(spec, answer_norm=True, k_train_text=2, neg_primary="neg_texts")
    assert [t for t in N.select_negatives(plain, rec).texts] == ["Two.", "three"]
    assert [t for t in N.select_negatives(on, rec).texts] == ["three"]      # 'Two.' == the positive
    assert N.candidate_key_for("it>t", b"", "Two.", answer_norm=True) == \
           N.candidate_key_for("it>t", b"", "2", answer_norm=True)


def test_compact_sidecar_returns_what_a_training_row_reads_and_pickles_small():
    """Every decode worker holds the side-cars: 2026-09-26 the parsed entries were 1.31 GiB per worker."""
    import pickle
    lines = []
    for k in (5, -7, 2 ** 62, -(2 ** 63), 11):
        lines.append(json.dumps({"record_key": k, "top_ids": list(range(100)), "top_scores": [0.5] * 100,
                                 "pos_score": 0.9, "neg_texts": [f"neg {k} {i} é中 tab\t nl\n bs\\ q\" end" for i in range(3)],
                                 "neg_text_scores": [0.1, 0.2, 0.3],
                                 "neg_image_refs": [f"gs://b/s-{k}.tfrecord#{i}" for i in range(2)]}))
    lines.append(json.dumps({"record_key": 99}))                                 # an entry without negatives
    full = N.JsonlMinedSidecar(lines)
    side = N.CompactMinedSidecar.from_sidecar(full)
    assert len(side) == len(full) == 6
    for k, e in full._by_key.items():
        got = side.get(k)
        assert got.record_key == e.record_key and got.neg_texts == e.neg_texts
        assert got.neg_image_refs == e.neg_image_refs
        assert got.top_ids == () and got.top_scores == () and got.neg_text_scores == ()
    for missing in (0, 6, 12, 2 ** 62 + 1, -(2 ** 63) + 1, 2 ** 63 - 1):
        assert side.get(missing) is None and full.get(missing) is None
    back = pickle.loads(pickle.dumps(side, protocol=pickle.HIGHEST_PROTOCOL))
    assert all(back.get(k) == side.get(k) for k in full._by_key)
    assert len(pickle.dumps(side)) < 0.5 * len(pickle.dumps(full))
    out = N.compact_sidecars({"a": full, "b": side, "c": object()})
    assert isinstance(out["a"], N.CompactMinedSidecar) and out["b"] is side and not hasattr(out["c"], "get")
    with pytest.raises(ValueError):
        N.CompactMinedSidecar(np.array([3, 1], np.int64), np.array([0, 1, 2], np.int64), b"ab")
