"""CPU tests of src/openembed/mining/teacher_qwen35.py (the WeMM-Embedding-9B teacher) and ``teacher_rows --teacher wemm9b``.

A tiny random Qwen3.5 with the REAL WeMM special-token ids (vocab 248078, so real tokenizer output runs through it),
GDN with more value than key heads (the 9B has 16 / 32) and a vision head_dim that is not 64 (the 9B has 72).

Pinned:
  * session embeddings (packed production path) == ``FlaxQwen35ForEmbedding`` (the HF-proven port) on each document
    alone, unpacked, last-token readout -- text-only and image documents; == a direct ``model_tpu`` forward (one
    document per bin + the functional tower) for the same tokens
  * unit norm; the MRL prefix of ``teacher_rows.mrl_prefix`` is the re-normalised prefix
  * packing invariance (all documents in one step vs one document per step vs other lane shapes)
  * canary PASS on correct references, FAIL on a corrupted one
  * documents == ``SampleProcessor.process`` query / positive for every modality signature; labels == ``label_doc``
  * teacher ids: default (8B) id unchanged, ``wemm_emb9b_flax_<bf16|f32>`` otherwise; host refuses a foreign work.json
  * ``teacher_rows host --teacher wemm9b`` end to end with an in-memory GCS: parts / full parts / labels / markers in the
    store format, values == the session's embeddings of the student's documents
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, ".."))
for _p in (os.path.join(_REPO, "src"), os.path.join(_REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models.configuration_qwen3_5 import Qwen35Config  # noqa: E402
from models.modeling_qwen3_5 import FlaxQwen35ForEmbedding, build_vision_inputs, init_qwen35_params  # noqa: E402
from models.qwen35_positions import get_rope_index  # noqa: E402
from openembed import model_tpu as MT  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.mining import teacher_qwen35 as TQ  # noqa: E402
from openembed.mining import teacher_rows as TR  # noqa: E402
from openembed.pixels import normalize_patches_np  # noqa: E402

IM_START, IM_END, USER, NL = 248045, 248046, 846, 198
VS, VE, IMG, EMB = 248053, 248054, 248056, 248077

TINY = {
    "model_type": "qwen3_5", "tie_word_embeddings": False,
    "text_config": {
        "vocab_size": 248078, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 8,
        "layer_types": (["linear_attention"] * 3 + ["full_attention"]) * 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8,
        "linear_value_head_dim": 6, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5,
                            "mrope_section": [2, 1, 1]},
    },
    "vision_config": {"depth": 2, "hidden_size": 24, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32,
                      "num_position_embeddings": 16, "patch_size": 16, "spatial_merge_size": 2,
                      "temporal_patch_size": 2, "in_channels": 3},
}
LANES = (TQ.Lane("T", 256, 2, 6), TQ.Lane("I", 2048, 2, 6, ((256, 2), (1024, 2), (4096, 1))))
SESSION_KW = dict(devices=1, dtype="float32", attention_impl="xla", gdn_impl="chunked", gdn_chunk_size=16)


def tiny_config():
    return Qwen35Config.from_dict(TINY)


_PARAMS = {}


def tiny_params():
    if "p" not in _PARAMS:
        rng = np.random.default_rng(0)

        def rnd(path, x):
            name = "/".join(str(getattr(k, "key", k)) for k in path)
            x = np.asarray(x)
            if name.endswith("A_log"):
                v = np.log(rng.uniform(1.0, 8.0, x.shape))
            elif name.endswith("dt_bias"):
                v = rng.normal(1.0, 0.3, x.shape)
            elif x.ndim == 1:
                one = name.endswith("linear_attn/norm/weight") or name.endswith("scale")
                v = rng.normal(1.0 if one else 0.0, 0.2, x.shape)
            elif name.endswith("embedding"):
                v = rng.normal(0.0, 0.5, x.shape)
            else:
                v = rng.normal(0.0, int(np.prod(x.shape[:-1])) ** -0.5, x.shape)
            return v.astype(np.float32)

        _PARAMS["p"] = jax.tree_util.tree_map_with_path(rnd, init_qwen35_params(tiny_config(), jax.random.PRNGKey(0)))
    return _PARAMS["p"]


_SESSIONS = {}


def session(lanes=LANES):
    key = tuple(ln.to_json()["name"] + str(ln) for ln in lanes)
    if key not in _SESSIONS:
        _SESSIONS[key] = TQ.Qwen35TeacherSession(None, tiny_config(), params=tiny_params(), lanes=lanes,
                                                 log=lambda m: None, **SESSION_KW)
    return _SESSIONS[key]


def text_sample(n, seed):
    r = np.random.default_rng(seed)
    ids = np.concatenate([[IM_START, USER, NL], r.integers(10, 240000, n), [IM_END, EMB]]).astype(np.int32)
    return {"ids": ids, "pos": np.broadcast_to(np.arange(ids.size, dtype=np.int32), (3, ids.size)).copy(),
            "images": []}


def image_sample(gh, gw, n, seed):
    r = np.random.default_rng(seed)
    grid = (1, gh, gw)
    ids = np.concatenate([[IM_START, USER, VS], [IMG] * (gh * gw // 4), [VE], r.integers(10, 240000, n),
                          [IM_END, EMB]]).astype(np.int32)
    pos = get_rope_index(ids[None].astype(np.int64), image_grid_thw=np.asarray([grid]))[0][:, 0, :].astype(np.int32)
    return {"ids": ids, "pos": pos, "images": [(r.integers(0, 256, (gh * gw, 768), dtype=np.uint8), grid)]}


SAMPLES = [text_sample(5, 1), image_sample(16, 16, 7, 2), text_sample(60, 3), image_sample(8, 12, 3, 4),
           image_sample(32, 32, 0, 5), text_sample(1, 6), image_sample(16, 8, 20, 7)]


def reference_embedding(sample):
    """FlaxQwen35ForEmbedding (HF-proven port) on one unpacked document, last-token readout, float32."""
    cfg = tiny_config()
    kw = {}
    if sample["images"]:
        u8, grid = sample["images"][0]
        kw = dict(pixel_values=jnp.asarray(normalize_patches_np(u8)),
                  vision_inputs={k: jnp.asarray(v) for k, v in build_vision_inputs([grid], cfg.vision_config).items()})
    ids = jnp.asarray(sample["ids"][None])
    out = FlaxQwen35ForEmbedding(cfg, dtype=jnp.float32).apply(
        {"params": tiny_params()}, ids, jnp.ones(ids.shape, jnp.int32), jnp.asarray(sample["pos"][:, None, :]), **kw)
    return np.asarray(out["embeddings"][0])


def direct_model_tpu_embedding(sample):
    """``model_tpu`` itself on the same tokens: the functional tower per image, one document in one bin."""
    s = session()
    cfg = s.qcfg
    ids, pos = sample["ids"], sample["pos"]
    n = ids.size
    feats, vti = None, None
    if sample["images"]:
        u8, grid = sample["images"][0]
        npch = u8.shape[0]
        aux = MT._grid_aux(grid, cfg.vision_config, {})
        bk = {"u8": u8[None], "npatch": np.asarray([npch], np.int32), "pos_idx": aux["pos_idx"][None],
              "pos_w": aux["pos_w"][None], "rc": aux["rc"][None]}
        vparams = jax.tree_util.tree_map(jnp.asarray, tiny_params()["visual"])
        feats = MT.vision_features_for_shard(vparams, [bk], vision_config=cfg.vision_config, precision="f32",
                                             patch_norm="lut")
        vti = np.full((1, n), -1, np.int32)
        vti[0, ids == IMG] = np.arange(npch // 4)
    llm = MT.OpenEmbedQwen35LLM(cfg, scan_layers=True, dtype=jnp.float32)
    frozen = jax.tree_util.tree_map(jnp.asarray, MT.stack_superblocks(
        {k: v for k, v in tiny_params().items() if k != "visual"}, cfg.text_config))
    emb, valid, ok, _ = llm.apply({"params": frozen}, jnp.asarray(ids[None]), jnp.ones((1, n), jnp.int32),
                                  jnp.asarray(pos[:, None, :]), jnp.asarray([n - 1]), feats,
                                  None if vti is None else jnp.asarray(vti))
    assert bool(np.all(np.asarray(ok)))
    return np.asarray(emb[0])


# ----------------------------------------------------------------------------------------------------------- session
def test_session_matches_proven_port_and_model_tpu_text_and_image():
    s = session()
    got = s.encode_samples(SAMPLES)
    assert got.shape == (len(SAMPLES), 32) and got.dtype == np.float32
    assert s.stats["steps_T"] >= 1 and s.stats["steps_I"] >= 1           # both programs ran
    for i, smp in enumerate(SAMPLES):
        ref = reference_embedding(smp)
        err = float(np.max(np.abs(got[i] - ref)))
        cos = float(got[i] @ ref / np.linalg.norm(got[i]) / np.linalg.norm(ref))
        assert err <= 1e-4 and cos >= 0.99999, (i, err, cos)
        direct = direct_model_tpu_embedding(smp)
        assert float(np.max(np.abs(got[i] - direct))) <= 2e-5, i


def test_unit_norm_and_mrl_prefix_renormalised():
    got = session().encode_samples(SAMPLES)
    assert np.allclose(np.linalg.norm(got, axis=1), 1.0, atol=1e-5)
    for d in (8, 16):
        pre = TR.mrl_prefix(got, d)
        assert pre.shape == (len(SAMPLES), d)
        assert np.allclose(np.linalg.norm(pre, axis=1), 1.0, atol=1e-6)
        want = got[:, :d] / np.linalg.norm(got[:, :d], axis=1, keepdims=True)
        assert np.allclose(pre, want, atol=1e-7)


def test_packing_invariance():
    s = session()
    together = s.encode_samples(SAMPLES)
    alone = np.stack([s.encode_samples([smp])[0] for smp in SAMPLES])
    assert np.max(np.abs(together - alone)) <= 2e-5
    other = session((TQ.Lane("T", 128, 3, 3), TQ.Lane("I", 1536, 1, 3, ((1024, 3), (4096, 1)))))
    got = other.encode_samples(SAMPLES[::-1])[::-1]
    assert np.max(np.abs(together - got)) <= 2e-5


def test_pack_lane_and_overflow():
    lane = TQ.Lane("I", 128, 2, 3, ((64, 2), (256, 1)))
    small = image_sample(8, 8, 2, 11)          # 64 patches, 16 image tokens
    big = image_sample(16, 16, 2, 12)          # 256 patches: only the 256 bucket
    items = [(i, smp) for i, smp in enumerate([small, small, big, small])]
    placed, left = TQ.pack_lane(items, lane, n_devices=2)
    assert len(placed) == 4 and not left
    used = {(p.device, k, j) for p in placed for k, j in p.image_slots}
    assert len(used) == 4                                     # no slot given twice
    for p in placed:
        assert p.start + TQ.sample_tokens(p.sample) <= lane.bin_len
    q = TQ.PackQueue(session())
    list(q.add("too_long", text_sample(400, 13)))             # 405 tokens > every text bin of LANES
    assert q.overflow == ["too_long"]


def test_canary_pass_and_fail(tmp_path):
    arrays, items = {}, []
    for i, smp in enumerate(SAMPLES[:4]):
        k = f"c{i}"
        arrays[f"{k}/ids"], arrays[f"{k}/positions"] = smp["ids"], smp["pos"]
        arrays[f"{k}/emb"] = reference_embedding(smp)
        meta = {"key": k, "id": f"s{i}", "grid": None}
        if smp["images"]:
            arrays[f"{k}/u8"], arrays[f"{k}/grid"] = smp["images"][0][0], np.asarray(smp["images"][0][1])
            meta["grid"] = list(smp["images"][0][1])
        items.append(meta)
    good = str(tmp_path / "ref.npz")
    np.savez(good, meta_json=np.asarray(json.dumps({"items": items})), **arrays)
    res = TQ.canary(session(), good, threshold=0.99999, log=lambda m: None)
    assert res["PASS"] and res["n"] == 4 and res["min_cos"] >= 0.99999
    arrays["c1/emb"] = -arrays["c1/emb"]
    bad = str(tmp_path / "bad.npz")
    np.savez(bad, meta_json=np.asarray(json.dumps({"items": items})), **arrays)
    assert not TQ.canary(session(), bad, threshold=0.99999, log=lambda m: None)["PASS"]


def test_lanes_parse_and_teacher_ids():
    lanes = TQ.parse_lanes("T:4096x16d2048;I:4096x16d512v256x128,1024x96")
    assert lanes[0] == TQ.Lane("T", 4096, 16, 2048) and lanes[1].vision_buckets == ((256, 128), (1024, 96))
    assert TQ.parse_lanes("") == TQ.DEFAULT_LANES
    assert TQ.teacher_id_for("bfloat16") == "wemm_emb9b_flax_bf16"
    assert TQ.teacher_id_for("float32") == "wemm_emb9b_flax_f32"
    assert TQ.teacher_id_for("bfloat16", "f32") == "wemm_emb9b_flax_bf16"        # float32 tower = the default
    assert TQ.teacher_id_for("bfloat16", "bf16") == "wemm_emb9b_flax_bf16_vbf16"
    assert TQ.teacher_id_for("float32", "f32") == "wemm_emb9b_flax_f32"
    assert session().teacher_id == "wemm_emb9b_flax_f32"


# ------------------------------------------------------------------------------------------------- student documents
REAL_DATASETS = ("mmeb/NIGHTS", "mmeb/ImageNet-1K", "mmeb/MSCOCO_i2t", "mmeb/CIRR", "mmeb/OVEN", "mmeb/OK-VQA",
                 "mmeb/N24News", "mmeb/MSCOCO_t2i", "mmeb/WebQA", "text/nq", "mmeb/DocVQA", "kb/oven_text")


def _image_bytes(seed, size):
    from PIL import Image
    r = np.random.default_rng(seed)
    w, h = size
    img = Image.fromarray(r.integers(0, 256, (h, w, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def proc_specs():
    return TQ.make_processor()


def _record(spec, i):
    q_side, t_side = spec.modality_sig.split(">")
    return R.RecordV2(record_key=1000 + i, dataset_id=spec.name, modality_sig=spec.modality_sig,
                      query_text=("what is shown in the picture number %d?" % i) if "t" in q_side else "",
                      query_image=_image_bytes(i, (300 + 7 * i, 200)) if "i" in q_side else b"",
                      target_text=("a caption or answer %d" % i) if "t" in t_side else "",
                      target_image=_image_bytes(50 + i, (180, 260 + 5 * i)) if "i" in t_side else b"")


def test_documents_equal_the_student_processor(proc_specs):
    proc, specs = proc_specs
    for i, name in enumerate(REAL_DATASETS):
        spec = specs[name]
        rec = _record(spec, i)
        row = proc.process(spec, rec)
        q, q_imgs = TQ.query_doc(proc, spec, rec)
        p, p_imgs = TQ.positive_doc(proc, spec, rec)
        for got, want, imgs in ((q, row.query, q_imgs), (p, row.positive, p_imgs)):
            assert np.array_equal(got.ids, want.ids), name
            assert np.array_equal(got.positions, want.positions), name
            assert got.image_slots == want.image_slots, name
            for im in imgs:
                assert np.array_equal(im.patches, row.images[im.slot_key].patches), name
        # the item path the host uses (dedup items -> worker -> sample) gives the same arrays
        qi, pi = TQ.query_item(rec, name, spec), TQ.target_item(rec, name, spec)
        for item, want in ((qi, row.query), (pi, row.positive)):
            smp = TQ.build_sample(proc, specs, item)
            assert np.array_equal(smp["ids"], want.ids) and np.array_equal(smp["pos"], want.positions), name
            assert len(smp["images"]) == len(want.image_slots), name


def test_label_documents_and_item_lists(proc_specs):
    proc, specs = proc_specs
    spec = specs["mmeb/VOC2007"]
    smp = TQ.build_sample(proc, specs, TQ.label_item("mmeb/VOC2007", "aeroplane"))
    assert np.array_equal(smp["ids"], proc.label_doc(spec, "aeroplane").ids) and not smp["images"]
    rows = [_record(specs["mmeb/MSCOCO_t2i"], 0), _record(specs["mmeb/MSCOCO_t2i"], 0),
            R.RecordV2(record_key=7, dataset_id="mmeb/MSCOCO_t2i", modality_sig="t>i", query_text="  ")]
    items, q_uid, p_uid = TQ.build_item_lists(rows, "mmeb/MSCOCO_t2i", specs["mmeb/MSCOCO_t2i"])
    assert len(items) == 2 and q_uid.tolist() == [0, 0, -1] and p_uid.tolist() == [1, 1, -1]


# ------------------------------------------------------------------------------------------------------ teacher_rows
class FakeGCS:
    """In-memory stand-in for the ``gcsio`` calls teacher_rows makes."""

    def __init__(self):
        self.files: dict[str, bytes] = {}

    def install(self, monkeypatch):
        G = TR.G
        monkeypatch.setattr(G, "read_json", lambda uri: json.loads(self.files[uri].decode()))
        monkeypatch.setattr(G, "put_json", lambda uri, obj: self.files.__setitem__(uri, json.dumps(obj).encode()))
        monkeypatch.setattr(G, "put_bytes", lambda uri, data: self.files.__setitem__(uri, bytes(data)))
        monkeypatch.setattr(G, "exists", lambda uri: uri in self.files)
        monkeypatch.setattr(G, "guard_write", lambda uri: None)
        monkeypatch.setattr(G, "cp", lambda src, dst: None)
        monkeypatch.setattr(G, "is_gs", lambda uri: uri.startswith("gs://"))

        def ls(pattern):
            import fnmatch
            pat = pattern.replace("**", "*")
            return [u for u in self.files if fnmatch.fnmatch(u, pat)]
        monkeypatch.setattr(G, "ls", ls)


def _tiny_checkpoint(tmp_path):
    from flax import serialization
    hf = tmp_path / "hf"
    flax_dir = tmp_path / "flax"
    hf.mkdir()
    flax_dir.mkdir()
    (hf / "config.json").write_text(json.dumps(TINY))
    shutil.copy(os.path.join(_REPO, "local_qwen35_config", "tokenizer.json"), hf / "tokenizer.json")
    (flax_dir / "params.msgpack").write_bytes(serialization.msgpack_serialize(
        jax.tree_util.tree_map(np.asarray, tiny_params())))
    return str(hf), str(flax_dir)


HOST_DATASETS = ("mmeb/MSCOCO_t2i", "text/nq", "mmeb/VOC2007")


def _work(teacher_id):
    from openembed.loader import load_label_vocab
    from openembed.registry import load_registry_module, registry_hash
    module = load_registry_module(os.path.join(_REPO, "configs", "openembed", "stage1_registry.py"))
    specs = {s.name: s for s in module.REGISTRY}
    ds = []
    for name in HOST_DATASETS:
        spec = specs[name]
        lv = None
        if TR.has_label_pool(spec):
            v = load_label_vocab(name)
            lv = {"sha256": v.sha256, "n": len(v.labels)}
        ds.append({"dataset_id": name, "group": TR.group_of(name), "rows": 3, "modality_sig": spec.modality_sig,
                   "instruction_key": spec.instruction_key, "instruction": module.INSTRUCTIONS[spec.instruction_key],
                   "shards": [{"index": 0, "uri": f"gs://fake/{name}/s0.tfrecord", "filters": {}}],
                   "shards_fingerprint": "x", "label_vocab": lv})
    return {"version": TR.TEACHER_ROWS_VERSION, "teacher_id": teacher_id,
            "registry_hash": registry_hash(module.REGISTRY, module.INSTRUCTIONS), "store_dim": TR.STORE_DIM,
            "full_dim": TR.FULL_DIM, "groups": [], "datasets": ds}, specs


def _rows_for(spec, n=3):
    return [_record(spec, i) for i in range(n)]


def _host_argv(out, local, hf, flax_dir, extra=()):
    return ["host", "--teacher", "wemm9b", "--wemm-dtype", "float32", "--host-index", "0", "--n-hosts", "1",
            "--out-root", out, "--local", local, "--hf-dir", hf, "--flax-dir", flax_dir, "--canary", "unused.npz",
            "--skip-canary", "--devices", "1", "--prep-workers", "0", "--attention-impl", "xla", "--gdn-impl",
            "chunked", "--gdn-chunk", "16", "--lanes", "T:256x2d16;I:2048x2d8v256x4,1024x4,4096x2", *extra]


def test_teacher_rows_host_wemm9b_end_to_end(tmp_path, monkeypatch):
    fake = FakeGCS()
    fake.install(monkeypatch)
    out = "gs://fake/teacher9b_rows_test"
    work, specs = _work("wemm_emb9b_flax_f32")
    fake.files[f"{out}/work.json"] = json.dumps(work).encode()
    rows = {name: _rows_for(specs[name]) for name in HOST_DATASETS}
    monkeypatch.setattr(TR, "read_rows", lambda spec, uri, filters, inst, **kw: (rows[spec.name],
                                                                               {"raw_records": 3, "rows": 3}))
    hf, flax_dir = _tiny_checkpoint(tmp_path)
    assert TR.main(_host_argv(out, str(tmp_path / "local"), hf, flax_dir)) == 0
    proc, specs_p = TQ.make_processor()
    s = session((TQ.Lane("T", 256, 2, 16), TQ.Lane("I", 2048, 2, 8, ((256, 4), (1024, 4), (4096, 2)))))
    for name in HOST_DATASETS:
        marker = json.loads(fake.files[f"{out}/{name}/part-00000.json"])
        assert marker["teacher_id"] == "wemm_emb9b_flax_f32" and marker["counts"]["encoded"] == 3, marker
        full = np.load(io.BytesIO(fake.files[f"{out}/{name}/full-00000.npz"]))
        part = np.load(io.BytesIO(fake.files[f"{out}/{name}/part-00000.npz"]))
        assert full["record_key"].tolist() == [1000, 1001, 1002] and full["q"].dtype == np.float16
        assert part["q"].shape == (3, 32) and full["p"].shape == (3, 32)
        want_q = s.encode_samples([TQ.build_sample(proc, specs_p, TQ.query_item(r, name, specs[name]))
                                   for r in rows[name]])
        want_p = s.encode_samples([TQ.build_sample(proc, specs_p, TQ.target_item(r, name, specs[name]))
                                   for r in rows[name]])
        assert np.max(np.abs(full["q"].astype(np.float32) - want_q)) <= 2e-3
        assert np.max(np.abs(full["p"].astype(np.float32) - want_p)) <= 2e-3
    lab = np.load(io.BytesIO(fake.files[f"{out}/mmeb/VOC2007/labels.npz"]))
    assert lab["labels"].shape == (work["datasets"][2]["label_vocab"]["n"], 32)
    assert str(lab["vocab_sha256"]) == work["datasets"][2]["label_vocab"]["sha256"]
    done = json.loads(fake.files[f"{out}/hosts/h0-of-1_DONE.json"])
    assert done["teacher"]["teacher_id"] == "wemm_emb9b_flax_f32" and done["encoded_items"] == 3


def test_teacher_rows_host_refuses_foreign_work_list(tmp_path, monkeypatch):
    fake = FakeGCS()
    fake.install(monkeypatch)
    out = "gs://fake/teacher9b_rows_refuse"
    hf, flax_dir = _tiny_checkpoint(tmp_path)
    for tid in (TR.TEACHER_ID, "wemm_emb9b_flax_bf16"):        # the 8B id / the other precision
        work, _ = _work(tid)
        fake.files[f"{out}/work.json"] = json.dumps(work).encode()
        with pytest.raises(SystemExit, match="planned for teacher"):
            TR.main(_host_argv(out, str(tmp_path / "local"), hf, flax_dir))
    # and the 8B host refuses a WeMM-9B work list (its own work lists, TEACHER_ID, pass this check as before)
    work, _ = _work("wemm_emb9b_flax_bf16")
    fake.files[f"{out}/work.json"] = json.dumps(work).encode()
    with pytest.raises(SystemExit, match="planned for teacher"):
        TR.main(["host", "--host-index", "0", "--n-hosts", "1", "--out-root", out, "--local", str(tmp_path / "l8"),
                 "--hf-dir", hf, "--flax-dir", flax_dir, "--embedder-file", "x.py", "--canary", "x.npz"])


def test_plan_teacher_ids_and_default_unchanged(tmp_path, monkeypatch):
    from openembed import streams as S
    import argparse

    class Shard:
        def __init__(self, uri):
            self.uri, self.filters = uri, {}

    monkeypatch.setattr(S, "LocalGcloudLister", lambda: None)
    monkeypatch.setattr(S, "resolve_dataset_shards", lambda spec, lister: [Shard(f"gs://fake/{spec.name}/0")])
    monkeypatch.setattr(S, "shards_fingerprint", lambda shards: "fp")
    base = dict(groups="mmeb,supervised,text", datasets=["mmeb/MSCOCO_t2i", "text/nq"],
                registry=os.path.join(_REPO, "configs", "openembed", "stage1_registry.py"), force=False,
                include_disabled=False)
    for teacher, dtype, vision, want in ((None, None, None, TR.TEACHER_ID),
                                         ("qwen3vl8b", "bfloat16", "", TR.TEACHER_ID),
                                         ("wemm9b", "bfloat16", "", "wemm_emb9b_flax_bf16"),
                                         ("wemm9b", "bfloat16", "bf16", "wemm_emb9b_flax_bf16_vbf16"),
                                         ("wemm9b", "float32", "", "wemm_emb9b_flax_f32")):
        local = tmp_path / f"plan_{teacher}_{dtype}_{vision}"
        local.mkdir()
        a = argparse.Namespace(out_root=str(local / "root"), local=str(local), **base)
        if teacher is not None:
            a.teacher, a.wemm_dtype, a.wemm_vision = teacher, dtype, vision
        assert TR.cmd_plan(a) == 0
        work = json.loads((local / "teacher_rows_work.json").read_text())
        assert work["teacher_id"] == want and [d["dataset_id"] for d in work["datasets"]] == base["datasets"]
    a = argparse.Namespace(out_root=TR.OUT_ROOT_DEFAULT, local=str(tmp_path), teacher="wemm9b",
                           wemm_dtype="bfloat16", **base)
    with pytest.raises(SystemExit, match="own --out-root"):
        TR.cmd_plan(a)


def test_vision_features_f32_arithmetic_equals_the_table_path():
    """The f32 tower path normalises by division instead of model_tpu's table gather: the pixel values are the table's
    bit for bit; the features equal the table path's up to XLA's fusion rounding."""
    from openembed.pixels import NORM_LUT
    codes = np.tile(np.arange(256, dtype=np.uint8), 3)[None]                  # every code in every channel
    got = np.asarray(TQ.normalize_u8_f32(codes))
    assert np.array_equal(got, normalize_patches_np(codes))
    assert np.array_equal(got[0, :256], NORM_LUT)                              # channel 0, temporal frame 0
    cfg = tiny_config()
    vparams = jax.tree_util.tree_map(jnp.asarray, tiny_params()["visual"])
    rng = np.random.default_rng(3)
    buckets = []
    for P_, grids in ((256, [(1, 16, 16), None]), (1024, [(1, 32, 32), (1, 16, 24), None])):
        nb = len(grids)
        bk = {"u8": np.zeros((nb, P_, 768), np.uint8), "npatch": np.zeros((nb,), np.int32),
              "pos_idx": np.zeros((nb, P_, 4), np.int32), "pos_w": np.zeros((nb, P_, 4), np.float32),
              "rc": np.zeros((nb, P_, 2), np.int32)}
        for j, grid in enumerate(grids):
            if grid is None:
                continue
            n = grid[1] * grid[2]
            aux = MT._grid_aux(grid, cfg.vision_config, {})
            bk["u8"][j, :n] = rng.integers(0, 256, (n, 768), dtype=np.uint8)
            bk["npatch"][j] = n
            bk["pos_idx"][j, :n], bk["pos_w"][j, :n], bk["rc"][j, :n] = aux["pos_idx"], aux["pos_w"], aux["rc"]
        buckets.append(bk)
    ours = np.asarray(TQ.vision_features(vparams, buckets, vision_config=cfg.vision_config, precision="f32", group=2))
    ref = np.asarray(MT.vision_features_for_shard(vparams, buckets, vision_config=cfg.vision_config, precision="f32",
                                                  patch_norm="lut", group=2))
    assert ours.shape == ref.shape and float(np.max(np.abs(ours - ref))) <= 1e-5 * float(np.max(np.abs(ref)))
    assert np.array_equal(ours == 0, ref == 0)                                 # empty slots / groups exactly 0
