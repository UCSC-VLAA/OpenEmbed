"""CPU tests for RecordV2 and its pure-Python TFRecord codec (src/openembed/records.py).
No TensorFlow, no network.

    /opt/anaconda3/bin/python3 -m pytest -q tests/test_records.py
"""
import dataclasses
import hashlib
import json
import os
import random
import struct
import subprocess
import sys

import numpy as np
import pytest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(REPO, "src")
sys.path.insert(0, SRC)

from openembed import records as R  # noqa: E402
from openembed.records import RecordError, RecordV2  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

# Pinned spec values: blake2b-64, 0x1e join, little-endian signed.
GOLDEN_ABC = 6455300059550759896
GOLDEN_A_B = -5863482838596076521
GOLDEN_RECORD_KEY = 4302018464142393807
GOLDEN_TARGET_KEY = 4799698652872597218
GOLDEN_GROUP_KEY = -5592104972438384102

UNICODE_BITS = ["", "a", "é", "日本語", "🙂👍🏽", "é", "\x00", "\x1e", "\x1f", "line1\nline2",
                " ", "tab\tsep", '"quoted"', "Ω≈ç√∫", "﻿bom", "𝔘𝔫𝔦𝔠𝔬𝔡𝔢"]


def golden_record() -> RecordV2:
    q = b"\xff\xd8QUERY\xff\xd9"
    rec = RecordV2(dataset_id="grd/refexp_crop", wemm_type="retrieval",
                   task_subtype="grounding_refexp", modality_sig="it>i", query_image=q,
                   query_text='"little girl"', target_image=b"\xff\xd8CROP\xff\xd9",
                   neg_images=[b"\xff\xd8NEG\xff\xd9"], license="L",
                   provenance="gs://x/y.tfrecord#7|img_sha256=" + hashlib.sha256(q).hexdigest())
    return R.assign_keys(rec, source_image=q)


def rand_text(rng: random.Random, max_parts: int = 6) -> str:
    return "".join(rng.choice(UNICODE_BITS) for _ in range(rng.randint(0, max_parts)))


def rand_bytes(rng: random.Random, n: int) -> bytes:
    return rng.randbytes(n)


def f32(x: float) -> float:
    return float(np.float32(x))


def rand_record(rng: random.Random) -> RecordV2:
    sig = rng.choice(R.MODALITY_SIGS)
    q, t = sig.split(">")
    rec = RecordV2(
        dataset_id=rng.choice(["grd/refexp_crop", "mmeb/CIRR", "text/nq"]),
        wemm_type=rng.choice(["retrieval", "qa", ""]),
        task_subtype=rand_text(rng, 2),
        modality_sig=sig,
        query_image=rand_bytes(rng, rng.randint(1, 5000)) if "i" in q else b"",
        query_text=("q" + rand_text(rng)) if "t" in q else "",
        instruction=rand_text(rng, 3),
        target_image=rand_bytes(rng, rng.randint(1, 5000)) if "i" in t else b"",
        target_text=("t" + rand_text(rng)) if "t" in t else rng.choice(["", "caption"]),
        neg_texts=["n" + rand_text(rng) + str(i) for i in range(rng.randint(0, 4))],
        neg_images=[b"N" + rand_bytes(rng, rng.randint(0, 300)) for _ in range(rng.randint(0, 3))],
        pos_score=rng.choice([-1.0, 0.0, 0.123456789, 1e-8, -3.5e38 / 1.1]),
        pos_rank=rng.choice([-1, 0, 7, (1 << 62)]),
        graded_score=rng.choice([-1.0, 4.25, 1 / 3]),
        group_key=rng.choice([0, (1 << 63) - 1, -(1 << 63), rng.getrandbits(63)]),
        license=rand_text(rng, 2),
        provenance=rand_text(rng, 4),
    )
    n_neg = len(rec.neg_texts) + len(rec.neg_images)
    rec.neg_scores = [rng.uniform(-1, 1) for _ in range(n_neg)] if rng.random() < 0.5 else []
    return R.assign_keys(rec)


def as_float32(rec: RecordV2) -> RecordV2:
    return dataclasses.replace(rec, pos_score=f32(rec.pos_score), graded_score=f32(rec.graded_score),
                               neg_scores=[f32(x) for x in rec.neg_scores])


# --------------------------------------------------------------------------- schema
def test_fields_match_dataclass_and_registry():
    from openembed import registry
    assert tuple(f.name for f in dataclasses.fields(RecordV2)) == tuple(n for n, _, _ in R.FIELDS)
    assert R.MODALITY_SIGS == registry.MODALITY_SIGS
    assert set(R.RECORD_KEY_FIELDS) <= {n for n, _, _ in R.FIELDS}
    assert RecordV2().pos_score == -1.0 and RecordV2().pos_rank == -1 and RecordV2().graded_score == -1.0


# --------------------------------------------------------------------------- round trip
def test_roundtrip_random_records():
    rng = random.Random(20260914)
    for _ in range(300):
        rec = rand_record(rng)
        R.validate_record(rec)
        payload = R.encode_example(rec)
        back = R.decode_example(payload, strict=True)
        assert back == as_float32(rec)
        R.validate_record(back)                     # keys survive the round trip
        assert R.encode_example(back) == payload    # canonical: re-encoding is byte-identical


def test_roundtrip_empty_lists_and_defaults():
    rec = R.assign_keys(RecordV2(dataset_id="x/y", modality_sig="t>t", query_text="q",
                                 target_text="t"))
    back = R.decode_example(R.encode_example(rec))
    assert back == rec
    assert back.neg_texts == [] and back.neg_images == [] and back.neg_scores == []
    ex = tp.parse_example(R.encode_example(rec))
    assert set(ex) == {n for n, _, _ in R.FIELDS}               # every feature is written
    assert ex["neg_scores"] == (tp.KIND_FLOAT, []) and ex["neg_images"] == (tp.KIND_BYTES, [])
    assert ex["query_image"] == (tp.KIND_BYTES, [b""])          # scalars always carry one value


def test_roundtrip_large_bytes_and_unicode():
    rng = random.Random(7)
    big = rand_bytes(rng, 6 * 1024 * 1024 + 13)
    rec = RecordV2(dataset_id="grd/oi_crop", modality_sig="it>it", query_image=big,
                   query_text="".join(UNICODE_BITS) * 50, target_image=big[:3_000_001],
                   target_text="目標 🙂", neg_images=[big[5:2_000_000], b"\x1e" * 1000],
                   neg_texts=["\x00\x1f" * 3, "🙂" * 1000], neg_scores=[0.5, -0.25, 0.125, 1.0])
    R.assign_keys(rec, source_image=big)
    payload = R.encode_example(rec)
    assert R.decode_example(payload) == rec
    assert len(payload) > 11_000_000


def test_decode_with_tfrecord_peek_parse_example():
    rec = golden_record()
    rec.neg_texts, rec.neg_scores = ["other box"], [0.5, -1.0]
    R.assign_keys(rec)
    ex = tp.parse_example(R.encode_example(rec))
    assert ex["record_key"] == (tp.KIND_INT64, [rec.record_key])
    assert ex["group_key"] == (tp.KIND_INT64, [GOLDEN_GROUP_KEY])
    assert ex["query_text"] == (tp.KIND_BYTES, ['"little girl"'.encode()])
    assert ex["query_image"] == (tp.KIND_BYTES, [rec.query_image])
    assert ex["neg_images"] == (tp.KIND_BYTES, rec.neg_images)
    assert ex["neg_texts"] == (tp.KIND_BYTES, [b"other box"])
    assert ex["neg_scores"] == (tp.KIND_FLOAT, [0.5, -1.0])
    assert ex["pos_score"] == (tp.KIND_FLOAT, [-1.0]) and ex["pos_rank"] == (tp.KIND_INT64, [-1])
    assert ex["modality_sig"] == (tp.KIND_BYTES, [b"it>i"])


def _example_class():
    """tensorflow.Example built from a descriptor at runtime (protobuf, not TensorFlow).

    Needs the upb or pure-python protobuf backend: the legacy cpp backend cannot create
    classes for a private descriptor pool, so the test runs this in a subprocess."""
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    F = descriptor_pb2.FieldDescriptorProto
    fdp = descriptor_pb2.FileDescriptorProto(name="wemm_test_tf_example.proto",
                                             package="tensorflow", syntax="proto3")
    for name, typ in (("BytesList", F.TYPE_BYTES), ("FloatList", F.TYPE_FLOAT),
                      ("Int64List", F.TYPE_INT64)):
        m = fdp.message_type.add(name=name)
        fld = m.field.add(name="value", number=1, type=typ, label=F.LABEL_REPEATED)
        if typ != F.TYPE_BYTES:
            fld.options.packed = True
    feat = fdp.message_type.add(name="Feature")
    feat.oneof_decl.add(name="kind")
    for name, num, tname in (("bytes_list", 1, ".tensorflow.BytesList"),
                             ("float_list", 2, ".tensorflow.FloatList"),
                             ("int64_list", 3, ".tensorflow.Int64List")):
        feat.field.add(name=name, number=num, type=F.TYPE_MESSAGE, label=F.LABEL_OPTIONAL,
                       type_name=tname, oneof_index=0)
    feats = fdp.message_type.add(name="Features")
    entry = feats.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=F.TYPE_STRING, label=F.LABEL_OPTIONAL)
    entry.field.add(name="value", number=2, type=F.TYPE_MESSAGE, label=F.LABEL_OPTIONAL,
                    type_name=".tensorflow.Feature")
    feats.field.add(name="feature", number=1, type=F.TYPE_MESSAGE, label=F.LABEL_REPEATED,
                    type_name=".tensorflow.Features.FeatureEntry")
    ex = fdp.message_type.add(name="Example")
    ex.field.add(name="features", number=1, type=F.TYPE_MESSAGE, label=F.LABEL_OPTIONAL,
                 type_name=".tensorflow.Features")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("tensorflow.Example"))


def protobuf_reference_check(n: int = 40) -> int:
    """Parse our bytes with real protobuf and compare deterministic re-serialization."""
    Example = _example_class()
    rng = random.Random(11)
    for _ in range(n):
        rec = rand_record(rng)
        payload = R.encode_example(rec)
        msg = Example.FromString(payload)
        fm = msg.features.feature
        assert set(fm.keys()) == {n for n, _, _ in R.FIELDS}
        assert fm["record_key"].int64_list.value[0] == rec.record_key
        assert fm["group_key"].int64_list.value[0] == rec.group_key
        assert fm["query_text"].bytes_list.value[0] == rec.query_text.encode()
        assert list(fm["neg_images"].bytes_list.value) == rec.neg_images
        assert [f32(x) for x in fm["neg_scores"].float_list.value] == [f32(x) for x in rec.neg_scores]
        assert fm["neg_scores"].WhichOneof("kind") == "float_list"
        assert msg.SerializeToString(deterministic=True) == payload
    return n


def test_bytes_match_protobuf_reference():
    pytest.importorskip("google.protobuf")
    code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r);"
            "import test_records as T; print('checked', T.protobuf_reference_check())"
            % (SRC, os.path.dirname(__file__)))
    errors = []
    for impl in ("upb", "python"):
        env = dict(os.environ, PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=impl)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=env, cwd=REPO, timeout=300)
        if res.returncode == 0:
            assert "checked 40" in res.stdout
            return
        errors.append(f"[{impl}] {res.stderr[-1500:]}")
        if "AssertionError" in res.stderr:
            break                                   # a real mismatch: do not try another backend
    pytest.fail("protobuf reference check failed:\n" + "\n".join(errors))


# --------------------------------------------------------------------------- decode edge cases
def test_missing_and_empty_features_get_defaults():
    payload = tp.encode_example({"dataset_id": (tp.KIND_BYTES, [b"a/b"]),
                                 "query_text": (tp.KIND_BYTES, []),          # present, no values
                                 "pos_score": (tp.KIND_FLOAT, [])})
    rec = R.decode_example(payload)
    assert rec.dataset_id == "a/b" and rec.query_text == "" and rec.pos_score == -1.0
    assert rec.pos_rank == -1 and rec.neg_texts == [] and rec.record_key == 0
    assert R.decode_example(b"") == RecordV2()


def test_decode_rejects_contradictions():
    with pytest.raises(RecordError, match="schema says"):
        R.decode_example(tp.encode_example({"record_key": (tp.KIND_BYTES, [b"1"])}))
    with pytest.raises(RecordError, match="2 values"):
        R.decode_example(tp.encode_example({"query_text": (tp.KIND_BYTES, [b"a", b"b"])}))
    with pytest.raises(RecordError, match="utf-8"):
        R.decode_example(tp.encode_example({"query_text": (tp.KIND_BYTES, [b"\xff\xfe"])}))
    extra = tp.encode_example({"jpg": (tp.KIND_BYTES, [b"x"])})
    assert R.decode_example(extra) == RecordV2()
    with pytest.raises(RecordError, match="unknown feature"):
        R.decode_example(extra, strict=True)
    with pytest.raises(RecordError, match="malformed"):
        R.decode_example(b"\x0a\xff")


@pytest.mark.parametrize("field,value", [
    ("record_key", True), ("record_key", 1 << 63), ("record_key", 1.0), ("pos_rank", -(1 << 63) - 1),
    ("pos_score", float("nan")), ("pos_score", float("inf")), ("graded_score", 1e39),
    ("query_text", b"bytes"), ("query_text", "\ud800"), ("query_image", "str"),
    ("neg_texts", "not a list"), ("neg_images", [b"ok", "str"]), ("neg_scores", [0.1, None]),
])
def test_encode_rejects_bad_values(field, value):
    rec = golden_record()
    setattr(rec, field, value)
    with pytest.raises(RecordError):
        R.encode_example(rec)


# --------------------------------------------------------------------------- keys
def test_content_key_spec_and_golden():
    assert R.content_key(b"abc") == GOLDEN_ABC
    assert R.content_key(b"a", b"b") == GOLDEN_A_B
    manual = struct.unpack("<q", hashlib.blake2b(b"a\x1eb", digest_size=8).digest())[0]
    assert R.content_key(b"a", b"b") == manual
    big = random.Random(3).randbytes(3_000_000)
    joined = b"\x1e".join([big, b"", big[:10]])
    assert R.content_key(big, b"", memoryview(big[:10])) == R.content_key(joined)
    assert R.content_key(bytearray(b"abc")) == GOLDEN_ABC
    with pytest.raises(TypeError):
        R.content_key("abc")
    with pytest.raises(ValueError):
        R.content_key()


def test_record_key_golden_and_field_scope():
    rec = golden_record()
    assert (rec.record_key, rec.target_key, rec.group_key) == (
        GOLDEN_RECORD_KEY, GOLDEN_TARGET_KEY, GOLDEN_GROUP_KEY)
    assert rec.target_key == R.content_key(rec.target_image)
    # fields outside RECORD_KEY_FIELDS do not move the key
    other = dataclasses.replace(rec, neg_images=[], neg_texts=["x"], neg_scores=[0.3],
                                instruction="Select the portion", license="", provenance="p",
                                pos_score=0.9, pos_rank=3, graded_score=2.0, wemm_type="qa",
                                task_subtype="other", group_key=1)
    assert R.record_key_for(other) == GOLDEN_RECORD_KEY
    for name in R.RECORD_KEY_FIELDS:
        v = getattr(rec, name)
        changed = dataclasses.replace(rec, **{name: v + ("x" if isinstance(v, str) else b"x")})
        assert R.record_key_for(changed) != GOLDEN_RECORD_KEY, name


def test_keys_deterministic_across_processes_and_hashseed():
    code = (
        "import sys, json; sys.path.insert(0, %r); sys.path.insert(0, %r);"
        "import test_records as T; r = T.golden_record();"
        "print(json.dumps([r.record_key, r.target_key, r.group_key, T.R.content_key(b'abc'),"
        " hash('salt-check')]))" % (SRC, os.path.dirname(__file__)))
    outs = []
    for seed in ("0", "12345", "random"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                             env=env, cwd=REPO, timeout=120)
        assert res.returncode == 0, res.stderr
        outs.append(json.loads(res.stdout.strip().splitlines()[-1]))
    for o in outs:
        assert o[:4] == [GOLDEN_RECORD_KEY, GOLDEN_TARGET_KEY, GOLDEN_GROUP_KEY, GOLDEN_ABC]
    assert outs[0][4] != outs[1][4]           # the builtin hash really did change


def test_target_key_rules():
    k = R.target_key_for
    assert k("i>t", b"", "  Yes  please ") == k("t>t", b"", "yes please")
    assert k("t>t", b"", "ﬁle") == k("t>t", b"", "FILE")          # NFKC + casefold
    img = b"\xff\xd8img"
    assert k("it>i", img, "") == k("it>i", img, "ignored caption") == R.content_key(img)
    assert k("t>it", img, "Cap") == R.content_key(img, b"cap") != k("t>it", img, "other")
    with pytest.raises(RecordError):
        k("t>i", b"", "")
    with pytest.raises(RecordError):
        k("t>t", b"", "   ")
    with pytest.raises(RecordError):
        k("x>y", img, "")
    with pytest.raises(RecordError):
        R.group_key_for(b"")


def test_split_key64_compat():
    losses = pytest.importorskip("openembed.losses")
    rng = random.Random(5)
    keys = [R.content_key(rng.randbytes(16)) for _ in range(500)] + [
        GOLDEN_RECORD_KEY, GOLDEN_GROUP_KEY, -1, 0, (1 << 63) - 1, -(1 << 63)]
    arr = np.asarray(keys, dtype=np.int64)
    halves = losses.split_key64(arr)
    assert halves.shape == (len(keys), 2) and halves.dtype == np.int32
    hi = halves[:, 0].astype(np.int64)
    lo = halves[:, 1].view(np.uint32).astype(np.int64)
    rebuilt = ((hi << 32) | lo).astype(np.int64)
    assert rebuilt.tolist() == keys
    # equality of halves == equality of keys, pairwise on a block with forced duplicates
    dup = np.concatenate([arr[:50], arr[:50]])
    h2 = losses.split_key64(dup)
    eq_keys = dup[:, None] == dup[None, :]
    eq_halves = np.all(h2[:, None, :] == h2[None, :, :], axis=-1)
    assert np.array_equal(eq_keys, eq_halves)


# --------------------------------------------------------------------------- validation
def minimal(sig: str) -> RecordV2:
    q, t = sig.split(">")
    rec = RecordV2(dataset_id="x/y", modality_sig=sig,
                   query_image=b"QI" if "i" in q else b"", query_text="qt" if "t" in q else "",
                   target_image=b"TI" if "i" in t else b"", target_text="tt" if "t" in t else "")
    return R.assign_keys(rec)


@pytest.mark.parametrize("sig", R.MODALITY_SIGS)
def test_validate_modality_sigs(sig):
    q, t = sig.split(">")
    R.validate_record(minimal(sig))
    for side, letters in (("query", q), ("target", t)):
        for letter, fld, filler in (("i", "image", b"XX"), ("t", "text", "xx")):
            name = f"{side}_{fld}"
            rec = minimal(sig)
            if letter in letters:                                   # required: remove it
                setattr(rec, name, b"" if letter == "i" else "  ")
                assert R.record_problems(rec, check_keys=False), (sig, name, "missing")
            else:                                                   # absent: add it
                setattr(rec, name, filler)
                problems = R.record_problems(rec, check_keys=False)
                if side == "target" and letter == "t":              # optional when T == "i"
                    assert problems == [], (sig, name, problems)
                else:
                    assert problems, (sig, name, "forbidden")


def test_validate_it_i_spec_example():
    rec = minimal("it>i")
    rec.target_text = "optional caption"
    R.assign_keys(rec)
    R.validate_record(rec)
    for missing in ("query_image", "query_text", "target_image"):
        bad = dataclasses.replace(rec, **{missing: b"" if missing.endswith("image") else ""})
        with pytest.raises(RecordError, match=missing):
            R.validate_record(bad, check_keys=False)


def test_validate_negatives_keys_and_scores():
    rec = golden_record()
    R.validate_record(rec)
    assert "equals the target image" in " ".join(R.record_problems(
        dataclasses.replace(rec, neg_images=[rec.target_image])))
    assert "is empty" in " ".join(R.record_problems(dataclasses.replace(rec, neg_images=[b""])))
    assert "neg_scores" in " ".join(R.record_problems(dataclasses.replace(rec, neg_scores=[0.1, 0.2])))
    assert R.record_problems(dataclasses.replace(rec, neg_scores=[0.1])) == []
    assert "record_key" in " ".join(R.record_problems(dataclasses.replace(rec, query_text='"girl"')))
    assert R.record_problems(dataclasses.replace(rec, query_text='"girl"'), check_keys=False) == []
    assert "target_key" in " ".join(R.record_problems(dataclasses.replace(rec, target_key=1)))
    assert "pos_rank" in " ".join(R.record_problems(dataclasses.replace(rec, pos_rank=-2)))
    assert "dataset_id" in " ".join(R.record_problems(dataclasses.replace(rec, dataset_id=" ")))
    t = minimal("i>t")
    t.neg_texts = ["TT "]
    assert "equals the target text" in " ".join(R.record_problems(t))
    assert R.record_problems({"modality_sig": "it>i", "bogus": 1})


def matching_record() -> RecordV2:
    """RefCOCO-Matching style it>it row: target image IS the query image, negatives are other
    objects' expressions on that same image (stored as text only)."""
    img = b"\xff\xd8FULL-IMAGE\xff\xd9"
    rec = RecordV2(dataset_id="grd/refexp_matching", wemm_type="retrieval",
                   task_subtype="refexp_matching", modality_sig="it>it", query_image=img,
                   query_text='"little girl"', target_image=img, target_text='"pink"',
                   neg_texts=['"green woman"', '"child sitting on womans lap"'], license="L",
                   provenance="gs://x/a.tfrecord#1;gs://x/b.tfrecord#9|img_sha256="
                              + hashlib.sha256(img).hexdigest())
    return R.assign_keys(rec, source_image=img)


def test_validate_it_it_identical_target_image_with_text_negatives():
    rec = matching_record()
    assert R.record_problems(rec) == []
    assert rec.query_image is rec.target_image or rec.query_image == rec.target_image
    assert rec.target_key == R.content_key(rec.target_image, b'"pink"')
    assert rec.group_key == R.content_key(rec.query_image)
    back = R.decode_example(R.encode_example(rec), strict=True)
    assert back == rec and R.record_problems(back) == []
    # a text negative equal to the positive (same image, same normalized text) is flagged
    for dup in ('"pink"', '"Pink"', ' "PINK"  ', '"ｐｉｎｋ"'):          # case, outer space, NFKC
        bad = dataclasses.replace(rec, neg_texts=['"green woman"', dup])
        assert "neg_texts[1] equals the target text" in " ".join(R.record_problems(bad)), dup
    # quotes and inner spaces are part of the text: these are different candidate strings
    assert R.record_problems(dataclasses.replace(rec, neg_texts=["pink", '"pink "'])) == []
    # the schema does not compare negatives with the query text (the builder excludes them)
    assert R.record_problems(dataclasses.replace(rec, neg_texts=['"little girl"'])) == []
    # storing the shared image as an image negative WOULD equal the target image: not how
    # same-image negatives are stored
    assert "equals the target image" in " ".join(
        R.record_problems(dataclasses.replace(rec, neg_images=[rec.target_image])))
    # target text is required for it>it
    assert "target_text must be non-blank" in " ".join(
        R.record_problems(dataclasses.replace(rec, target_text=" "), check_keys=False))
    # the key changes with the target text, not with the (shared) negatives
    assert R.record_key_for(dataclasses.replace(rec, neg_texts=[])) == rec.record_key
    assert R.record_key_for(dataclasses.replace(rec, target_text='"adult"')) != rec.record_key


# --------------------------------------------------------------------------- fast CRC framing
FRAME_SIZES = (0, 1, 7, 8, 9, 255, 4095, 4096, 4097, 65_535, 262_143, 262_144, 262_145,
               1_000_003)


def _frame_payloads():
    rng = random.Random(1234)
    out = [rng.randbytes(n) for n in FRAME_SIZES]
    out += [b"\x00" * 300_000, b"\xff" * 5000, b"\x1e\x1f" * 70_000]
    return out


def _available_backends():
    names = []
    for name in R._CRC_BACKENDS:
        try:
            R._load_crc_backend(name)
            names.append(name)
        except ImportError:
            pass
    return names


def test_frame_record_fast_path_byte_identical():
    saved = R.fast_crc32c_backend()
    try:
        payloads = _frame_payloads()
        reference = [tp.frame_record(p) for p in payloads]
        assert R.set_fast_crc32c(False) is None
        assert [R.frame_record(p) for p in payloads] == reference
        backends = _available_backends()
        for name in backends:
            assert R.set_fast_crc32c(name) == name
            assert [R.frame_record(p) for p in payloads] == reference, name
            assert R.frame_record(bytearray(payloads[5])) == reference[5]
            assert R.frame_record(memoryview(payloads[9])) == reference[9]
        auto = R.set_fast_crc32c(True)
        assert auto == (backends[0] if backends else None)
        if not backends:
            pytest.skip("no C CRC-32C backend importable; only the fallback was checked")
    finally:
        R.set_fast_crc32c(saved if saved else False)


def test_writer_files_identical_with_and_without_fast_crc(tmp_path):
    saved = R.fast_crc32c_backend()
    rng = random.Random(4321)
    recs = [rand_record(rng) for _ in range(12)] + [matching_record()]
    try:
        paths = {}
        for label, backend in (("fallback", False), ("fast", True)):
            R.set_fast_crc32c(backend)
            paths[label] = str(tmp_path / f"{label}.tfrecord")
            with R.TFRecordShardWriter(paths[label]) as w:
                for r in recs:
                    w.write(r)
        with open(paths["fallback"], "rb") as a, open(paths["fast"], "rb") as b:
            assert a.read() == b.read()
        with open(paths["fast"], "rb") as fh:                   # both CRCs verified by the reader
            assert len(list(tp.iter_tfrecord(fh, verify="full"))) == len(recs)
    finally:
        R.set_fast_crc32c(saved if saved else False)


def test_fast_crc_env_switch_and_bad_backend():
    code = ("import sys; sys.path.insert(0, %r); from openembed import records as R;"
            "print(R.fast_crc32c_backend())" % SRC)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env=dict(os.environ, OPENEMBED_FAST_CRC32C="0"), cwd=REPO, timeout=120)
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "None"
    with pytest.raises(ValueError):
        R._load_crc_backend("zlib")


# --------------------------------------------------------------------------- writer
def test_writer_roundtrip_crc_and_atomicity(tmp_path):
    rng = random.Random(99)
    recs = [rand_record(rng) for _ in range(25)]
    path = str(tmp_path / "shard-00000.tfrecord")
    with R.TFRecordShardWriter(path) as w:
        for r in recs:
            w.write(r)
        assert not os.path.exists(path)                  # only the tmp file exists mid-write
    assert w.records == 25 and w.bytes_written == os.path.getsize(path)
    assert [p for p in os.listdir(tmp_path)] == ["shard-00000.tfrecord"]
    with open(path, "rb") as fh:
        payloads = list(tp.iter_tfrecord(fh, verify="full"))
    assert [R.decode_example(p) for p in payloads] == [as_float32(r) for r in recs]
    assert list(R.iter_records(path)) == [as_float32(r) for r in recs]
    assert len(list(R.iter_records(path, limit=3))) == 3

    with pytest.raises(FileExistsError):
        with R.TFRecordShardWriter(path):
            pass

    bad_path = str(tmp_path / "bad.tfrecord")
    bad = dataclasses.replace(recs[0], record_key=recs[0].record_key ^ 1)
    with pytest.raises(RecordError):
        with R.TFRecordShardWriter(bad_path) as w2:
            w2.write(recs[1])
            w2.write(bad)
    assert sorted(os.listdir(tmp_path)) == ["shard-00000.tfrecord"]   # no partial shard left

    with R.TFRecordShardWriter(bad_path, validate=False) as w3:     # opt-out writes it as-is
        w3.write(bad)
    assert next(R.iter_records(bad_path)).record_key == bad.record_key


# --------------------------------------------------------------------------- short-answer canonicalization
def test_answer_norm_text_merges_equivalent_answers_and_keeps_units_apart():
    a = R.answer_norm_text
    for group in (["1", "1.0", "001", "one", "1.", " One "],          # number words, zero padding, final dot
                  ["2.", "Two.", "002", "2.00"],
                  ["orange", "Oranges"],                               # plural
                  ["the vehicle is a car.", "The vehicle is cars."],   # article + plural inside a sentence
                  ["1,500", "1.5k", "1500"]):                          # thousands separator and k suffix
        keys = {a(x) for x in group}
        assert len(keys) == 1, f"{group} -> {keys}"
    apart = ["1", "1%", "$1.00", "40+", "0.01", "50 percent", "5 million"]
    assert len({a(x) for x in apart}) == len(apart), {x: a(x) for x in apart}
    assert a(".01") == a("0.010") != a("001")          # a leading point is a decimal, not a stray dot
    assert a("40+") == "40+" and a("40") != a("40+")   # '40 or more' is not the number 40

def test_answer_norm_text_is_an_equivalence_relation_on_the_real_pools():
    """A canonical form must be transitive; the pairwise mining rules (token subset, list containment,
    numeric tolerance) are not, which is why they are not reused for the key."""
    a = R.answer_norm_text
    for x in ("Two.", "1%", "boxes", "", "  ", "!", "a"):
        assert a(a(x)) == a(x) or a(x).startswith("#"), (x, a(x), a(a(x)))   # idempotent on plain forms
    assert a("") == "" and a("   ") == ""

def test_target_key_for_answer_norm_only_changes_the_text_half():
    img = b"\xff\xd8img"
    assert R.target_key_for("it>t", b"", "Two.") != R.target_key_for("it>t", b"", "2")
    assert R.target_key_for("it>t", b"", "Two.", answer_norm=True) == \
           R.target_key_for("it>t", b"", "2", answer_norm=True)
    # image-only targets ignore the flag entirely
    assert R.target_key_for("t>i", img, "") == R.target_key_for("t>i", img, "", answer_norm=True)
    # the STORED key never moves: assign_keys must not use the canonical form
    rec = R.RecordV2(dataset_id="d", wemm_type="qa", task_subtype="x", modality_sig="it>t",
                     query_image=img, query_text="how many?", target_text="Two.")
    R.assign_keys(rec, source_image=img)
    assert rec.target_key == R.target_key_for("it>t", b"", "Two.")
