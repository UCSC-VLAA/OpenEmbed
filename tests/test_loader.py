"""OpenEmbedLoader end to end on a mini registry, through the REAL code paths (streams, adapters, processor,
producer, packer): 8 simulated hosts, schedule agreement, realized shares, fill, exactly-once, resume,
blocklist gate, fingerprint, process-pool producer (pickle and shm transport).

The mini registry has 3 datasets x 3 geometries in legacy raw formats, so the production adapters run:
``sim/text`` (t>t, 24 shards -> shard split), ``sim/vqa`` (it>t, 5 shards -> record split) and
``sim/cirr`` (it>i composed with the source image as negative, 16 shards = 2 x hosts -> shard split).
"""
from __future__ import annotations

import collections
import copy
import dataclasses
import io
import json
import os
import sys

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.join(REPO, "tests"))

from openembed import loader as LD  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import packer as PK  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed.contamination import blocklist as BL  # noqa: E402
from openembed.geometry import Geometry  # noqa: E402
from openembed.registry import DatasetSpec, geometry_family, load_registry_module, tier_bins  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

MOD = load_registry_module(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
INST = dict(MOD.INSTRUCTIONS)
N_HOSTS = 8
ROWS = 8
SHARES = {"sim/text": 0.5, "sim/vqa": 0.3, "sim/cirr": 0.2}


def _img(seed: int, w: int = 40, h: int = 32) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG", quality=80)
    return buf.getvalue()


IMAGE_POOL = [_img(i, 32 + 8 * (i % 3), 32 + 4 * (i % 4)) for i in range(40)]


def _ex(**fields) -> bytes:
    return tp.encode_example({k: ("bytes", [v.encode() if isinstance(v, str) else v]) for k, v in fields.items()})


def build_mini(root: str, *, text_records=(24, 30), vqa_records=(5, 160), cirr_records=(16, 30)) -> dict:
    """Write the three datasets' raw shards; returns {name: [shard paths]}."""
    out = {}
    n, per = text_records
    d = os.path.join(root, "text")
    os.makedirs(d, exist_ok=True)
    out["sim/text"] = []
    for j in range(n):
        path = os.path.join(d, f"part-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(per):
                fh.write(tp.frame_record(_ex(query_text=f"what is topic {j}-{o}?", text=f"passage about topic {j}-{o}",
                                             neg_text=f"unrelated passage {j}-{o}\x1fanother wrong passage {j}-{o}")))
        out["sim/text"].append(path)
    n, per = vqa_records
    d = os.path.join(root, "vqa")
    os.makedirs(d, exist_ok=True)
    out["sim/vqa"] = []
    for j in range(n):
        path = os.path.join(d, f"part-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(per):
                fh.write(tp.frame_record(_ex(jpg=IMAGE_POOL[(j * 7 + o) % len(IMAGE_POOL)],
                                             query_text=MOD.P_VQA + f"question {j}-{o}?",
                                             text=f"answer {j}-{o % 13}", neg_text=f"wrong answer {j}-{o}")))
        out["sim/vqa"].append(path)
    n, per = cirr_records
    d = os.path.join(root, "cirr")
    os.makedirs(d, exist_ok=True)
    out["sim/cirr"] = []
    for j in range(n):
        path = os.path.join(d, f"part-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(per):
                a, b = (j * 5 + o) % len(IMAGE_POOL), (j * 11 + 3 * o + 1) % len(IMAGE_POOL)
                if a == b:
                    b = (b + 1) % len(IMAGE_POOL)
                fh.write(tp.frame_record(_ex(jpg=IMAGE_POOL[a], cand_jpg=IMAGE_POOL[b],
                                             query_text=MOD.P_CIRR + f"make it {j}-{o}")))
        out["sim/cirr"].append(path)
    return out


def mini_specs(root: str) -> list[DatasetSpec]:
    base = dict(adapter="legacy6", enrich_family=None, rows=1000, target_share=1.0)
    return [
        DatasetSpec(name="sim/text", category="t2t", wemm_type="retrieval", task_subtype="passage", modality_sig="t>t",
                    layout="text_anchor", sources=(os.path.join(root, "text", "*.tfrecord"),), instruction_key="N-MARCO",
                    neg_primary="neg_text", k_train_text=2, geometry="t2t", shuffle_buffer=48, **base),
        DatasetSpec(name="sim/vqa", category="qa", wemm_type="qa", task_subtype="vqa", modality_sig="it>t",
                    layout="img_anchor", sources=(os.path.join(root, "vqa", "*.tfrecord"),), instruction_key="I-VQA",
                    legacy_prefix=MOD.P_VQA, neg_primary="neg_text", k_train_text=1, target_dedup=True,
                    geometry="it2t", shuffle_buffer=64, **base),
        DatasetSpec(name="sim/cirr", category="composed_i2i", wemm_type="retrieval", task_subtype="edit",
                    modality_sig="it>i", layout="img2img", sources=(os.path.join(root, "cirr", "*.tfrecord"),),
                    instruction_key="I-CIRR", legacy_prefix=MOD.P_CIRR, neg_primary="source_image", k_train_image=1,
                    target_instruction_key="T-IMG", geometry="it2i", shuffle_buffer=32, **base),
    ]


def mini_geometries(rows: int = ROWS) -> dict[str, Geometry]:
    """Sized from the measured mini data like production: a text row is ~72 tokens (29 + 15 + 2 x 14), so 8 rows
    need ~576 tokens; 4 x 128 = 512 would cap fill at 7/8 = 0.875 (the fill test catches exactly that)."""
    table = {
        "t2t": Geometry("t2t", rows=rows, cols=4 * rows, n_bins=8, bin_len=128, max_docs=5 * rows,
                        image_max_tokens=64, n_shards=2, max_text_tokens=64).validate(),
        "it2t": Geometry("it2t", rows=rows, cols=3 * rows, n_bins=4, bin_len=512, max_docs=4 * rows,
                         vision_buckets=((256, 2 * rows), (512, 2 * rows)), image_max_tokens=128, n_shards=2,
                         max_text_tokens=64).validate(),
        "it2i": Geometry("it2i", rows=rows, cols=3 * rows, n_bins=4, bin_len=768, max_docs=4 * rows,
                         vision_buckets=((256, 4 * rows), (512, 4 * rows)), image_max_tokens=128, n_shards=2,
                         max_text_tokens=64).validate(),
        # Length tiers: a smaller static capacity for the short members of a geometry (registry SMALL_TIER).
        # Tests that pull a spec from the REAL registry need them in the table -- mmeb/OK-VQA lives in it2t_s.
        "t2t_s": Geometry("t2t_s", rows=rows, cols=4 * rows, n_bins=4, bin_len=128, max_docs=5 * rows,
                          image_max_tokens=64, n_shards=2, max_text_tokens=64).validate(),
        "it2t_s": Geometry("it2t_s", rows=rows, cols=3 * rows, n_bins=2, bin_len=512, max_docs=4 * rows,
                           vision_buckets=((256, 2 * rows), (512, 2 * rows)), image_max_tokens=128, n_shards=2,
                           max_text_tokens=64).validate(),
        "it2i_s": Geometry("it2i_s", rows=rows, cols=3 * rows, n_bins=2, bin_len=768, max_docs=4 * rows,
                           vision_buckets=((256, 4 * rows), (512, 4 * rows)), image_max_tokens=128, n_shards=2,
                           max_text_tokens=64).validate(),
    }
    # Bin tiers (2026-09-23): a spec pulled from the REAL registry carries whatever tier it is on; derive each from its
    # mini family (the tier's bin count, everything else the family's), as configs/openembed/geometries_stage1.py does.
    for s in MOD.REGISTRY:
        fam = geometry_family(s.geometry) if s.geometry else None
        if fam and fam != s.geometry and fam in table and s.geometry not in table:
            table[s.geometry] = dataclasses.replace(table[fam], geometry_id=s.geometry,
                                                    n_bins=tier_bins(s.geometry)).validate()
    return table


def complete_blocklists(root: str, shards: dict[str, list[str]], blocked: dict | None = None) -> str:
    bl_root = os.path.join(root, "contamination")
    for name, uris in shards.items():
        d = BL.dataset_dir(name, root=bl_root)
        os.makedirs(d, exist_ok=True)
        entries_by_shard = {}
        for uri in uris:
            ords = (blocked or {}).get(uri, [])
            entries = []
            if ords:
                with open(uri, "rb") as fh:
                    for o, p in enumerate(tp.iter_tfrecord(fh)):
                        if o in ords:
                            entries.append(BL.make_entry(o, BL.record_content_hash(p), "T", "sha256", 0))
            fname = BL.shard_file_name(uri)
            with open(os.path.join(d, fname), "w") as fh:
                fh.write(BL.encode_lines(entries))
            entries_by_shard[uri] = {"file": fname, "records": 0, "blocked": len(entries)}
        with open(os.path.join(d, "_summary.json"), "w") as fh:
            json.dump({"version": BL.BLOCKLIST_VERSION, "dataset_id": name, "coverage": "full", "complete": True,
                       "shards": entries_by_shard}, fh)
    return bl_root


@pytest.fixture(scope="module")
def tok():
    return pf.load_tokenizer()


@pytest.fixture(scope="module")
def mini(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("mini"))
    shards = build_mini(root)
    blocked = {shards["sim/vqa"][0]: [3, 4], shards["sim/text"][2]: [0]}
    bl_root = complete_blocklists(root, shards, blocked)
    return {"root": root, "shards": shards, "bl_root": bl_root, "specs": mini_specs(root), "blocked": blocked}


def make_loader(mini, tok, host=0, n_hosts=N_HOSTS, state=None, **cfg_kw):
    cfg = dict(seed=11, host_index=host, n_hosts=n_hosts, shares=SHARES, schedule_block=100, lookahead_steps=4,
               interleave_cycle=4, interleave_block=4, run_id="test-run")
    cfg.update(cfg_kw)
    logs = []
    loader = LD.OpenEmbedLoader(mini["specs"], INST, mini_geometries(), LD.LoaderConfig(**cfg), tokenizer=tok,
                           blocklist_factory=lambda name: BL.DatasetBlocklist(name, root=mini["bl_root"]),
                           state=state, log=logs.append)
    loader.test_logs = logs
    return loader


def row_ids(batch):
    return [(u[0],) + tuple(u[1]) + (u[2],) for u in batch["meta"]["row_uids"]]


# --------------------------------------------------------------------------- 8-host simulation
def test_eight_host_simulation_real_code_paths(mini, tok):
    steps = 300
    geos = mini_geometries()
    per_host_seq, shipped_by_epoch, fills = [], collections.Counter(), collections.defaultdict(list)
    for h in range(N_HOSTS):
        loader = make_loader(mini, tok, host=h)
        seq = []
        for _ in range(steps):
            b = loader.next_batch()
            m = b["meta"]
            seq.append((m["step"], m["dataset_id"], m["geometry_id"]))
            assert PK.check_batch(b, geos[m["geometry_id"]]) == []
            c = m["counts"]
            assert c["rows_valid"] == int(b["row_valid"].sum())
            assert c["cols_valid"] == int(b["c_valid"].sum()) and c["cols_explicit"] == int(b["c_is_explicit"].sum())
            dc = m["dataset_counters"]
            assert dc["pulled"] == dc["shipped"] + dc["carried"] + dc["dropped_oversized"]
            if dc["steps"] > 5:                                           # steady state per dataset
                fills[m["geometry_id"]].append(c["rows_valid"] / geos[m["geometry_id"]].rows)
            for rid in row_ids(b):
                shipped_by_epoch[rid] += 1
        loader.close()
        per_host_seq.append(seq)
    # identical (step, dataset, geometry) on every host
    assert all(seq == per_host_seq[0] for seq in per_host_seq)
    # realized shares == the schedule (what the consumer shipped, not a model of it)
    realized = collections.Counter(d for _, d, _ in per_host_seq[0])
    for name, share in SHARES.items():
        assert realized[name] == round(share * steps)
    # fill >= 0.95 at steady state for every geometry (A1)
    for gid, vals in fills.items():
        assert len(vals) > 20 and float(np.mean(vals)) >= 0.95, (gid, float(np.mean(vals)))
    # every (dataset, epoch, shard, ordinal, row) shipped at most once across ALL hosts
    assert max(shipped_by_epoch.values()) == 1
    # blocked ordinals never ship
    for uri, ords in mini["blocked"].items():
        j = mini["shards"]["sim/vqa" if "/vqa/" in uri else "sim/text"].index(uri)
        for rid in shipped_by_epoch:
            assert not (rid[2] == j and rid[3] in ords and rid[0] == ("sim/vqa" if "/vqa/" in uri else "sim/text"))


def test_startup_logs_shard_counts_and_split_modes(mini, tok):
    loader = make_loader(mini, tok, host=3)
    text = "\n".join(loader.test_logs)
    assert "sim/text: 24 shards, split=shard" in text and "sim/vqa: 5 shards, split=record" in text
    assert "sim/cirr: 16 shards, split=shard" in text and mini["shards"]["sim/cirr"][0] in text
    prefix = loader._payload["shm_prefix"]
    assert prefix.startswith("w") and "h3p" in prefix                  # run-id digest + host + pid (A5)
    other = make_loader(mini, tok, host=3, run_id="another-run")
    assert other._payload["shm_prefix"] != prefix
    loader.close()
    other.close()


# --------------------------------------------------------------------------- resume
def _run(loader, n):
    out = []
    for _ in range(n):
        out.append(loader.next_batch())
    return out


def epoch0_drained(loader) -> bool:
    """Every dataset stream has moved past epoch 0 and no epoch-0 record is still in flight."""
    for ds in loader._ds.values():
        if ds.stream is None or ds.stream.epoch < 1:
            return False
        if any(key[0] == 0 for key in ds.tracker.inflight) or any(r.epoch == 0 for r in ds.stream.buffered()):
            return False
    return True


def run_until_epoch0_drained(loader, min_steps=0, max_steps=2000):
    out = []
    while len(out) < min_steps or not epoch0_drained(loader):
        out.append(loader.next_batch())
        assert len(out) < max_steps
    return out


def epoch0(rows):
    return [r for r in rows if r[1] == 0]


def test_resume_never_skips_never_replays_and_uses_the_saved_position(mini, tok):
    k = 25
    ref = make_loader(mini, tok, host=1, n_hosts=2)
    batches = run_until_epoch0_drained(ref, min_steps=k + 1)
    snap = json.loads(json.dumps(batches[k - 1]["meta"]["resume"]))  # last TRAINED batch = step k-1; as checkpointed
    before = [r for b in batches[:k] for r in row_ids(b)]
    ref_after = epoch0([r for b in batches[k:] for r in row_ids(b)])
    all_epoch0 = epoch0(before) + ref_after
    assert len(set(all_epoch0)) == len(all_epoch0)                     # the uninterrupted run itself is exact
    ref.close()

    resumed = make_loader(mini, tok, host=1, n_hosts=2, state=snap)
    assert resumed.step == k and resumed.resumed_from["next_step"] == k
    res_batches = run_until_epoch0_drained(resumed)
    assert [b["meta"]["step"] for b in res_batches] == list(range(k, k + len(res_batches)))
    n_common = min(len(res_batches), len(batches) - k)
    assert [b["meta"]["dataset_id"] for b in res_batches[:n_common]] == \
        [b["meta"]["dataset_id"] for b in batches[k:k + n_common]]
    res_rows = [r for b in res_batches for r in row_ids(b)]
    res_after = epoch0(res_rows)
    assert len(set(res_after)) == len(res_after)                       # no duplicates after resume
    assert not (set(res_rows) & set(before))                           # never replay what shipped before k
    assert set(res_after) == set(ref_after)                            # never skip (and exact) within the epoch
    # the saved positions were read back and used: each stream's first reads are its saved plan starts
    checked = 0
    for name, entry in snap["datasets"].items():
        st = resumed._ds[name].stream
        plans = entry["stream"]["plans"]
        assert st is not None and st.resumed_from["plans"] == plans
        if plans:
            starts = {(p["epoch"], p["shard"]) for p in plans}
            assert st.first_read and st.first_read[0][:2] in starts
            checked += 1
    assert checked >= 2
    # the first shipped rows after resume are not the head of a fresh stream
    fresh = make_loader(mini, tok, host=1, n_hosts=2)
    fresh_first = row_ids(fresh.next_batch())
    first_after = row_ids(res_batches[0])
    assert set(first_after) != set(fresh_first) and not (set(first_after) & set(before))
    # negative control: a position that is written but never consumed replays shipped rows
    ignored = make_loader(mini, tok, host=1, n_hosts=2)
    ignored.step = k
    replay = [r for b in _run(ignored, 40) for r in row_ids(b)]
    assert set(replay) & set(before)
    for ld in (resumed, fresh, ignored):
        ld.close()


def test_resume_refuses_a_different_fingerprint(mini, tok):
    loader = make_loader(mini, tok, host=0, n_hosts=2)
    snap = _run(loader, 3)[-1]["meta"]["resume"]
    loader.close()
    fp = snap["fingerprint"]
    for key in ("geometries", "dataset_geometry", "max_pixels", "label_pool_max", "k_train", "tokenizer_sha256",
                "registry_hash", "process_count", "versions"):
        assert key in fp
    with pytest.raises(LD.LoaderError, match="fingerprint"):
        make_loader(mini, tok, host=0, n_hosts=4, state=snap)            # different process_count
    with pytest.raises(LD.LoaderError, match="fingerprint"):
        make_loader(mini, tok, host=0, n_hosts=2, label_pool_max=512, state=snap)


def test_shared_fingerprint_digest_is_the_same_on_every_host(mini, tok):
    """The digest that goes INTO a checkpoint must not depend on which host wrote it.

    A multi-host checkpoint carries one metadata blob, written by one process and read back by all of them.
    `fingerprint_digest` embeds host_index, so storing it made every host but the writer fail resume with
    "checkpoint fingerprint mismatch in ['loader_fingerprint_digest']" -- which looked like a hang at
    `loader ready`, because all 8 raised SystemExit together (2026-09-20).
    """
    loaders = [make_loader(mini, tok, host=h, n_hosts=4) for h in range(4)]
    try:
        shared = {ld.shared_fingerprint_digest for ld in loaders}
        own = {ld.fingerprint_digest for ld in loaders}
        assert len(shared) == 1, f"shared digest differs per host: {shared}"
        assert len(own) == 4, "per-host digest should still distinguish hosts"
        assert "host_index" not in LD.drop_host_keys(loaders[0].fingerprint())
        # a real configuration difference must still change the shared digest
        other = make_loader(mini, tok, host=0, n_hosts=4, label_pool_max=512)
        try:
            assert other.shared_fingerprint_digest not in shared
        finally:
            other.close()
    finally:
        for ld in loaders:
            ld.close()


# --------------------------------------------------------------------------- gates and flags
def test_blocklist_gate_and_smoke_flag(mini, tok, tmp_path):
    specs = mini["specs"]
    empty_root = str(tmp_path / "no_blocklists")
    with pytest.raises(LD.LoaderError, match="blocklist"):
        LD.OpenEmbedLoader(specs, INST, mini_geometries(), LD.LoaderConfig(shares=SHARES, run_id="x"), tokenizer=tok,
                      blocklist_factory=lambda name: BL.DatasetBlocklist(name, root=empty_root), log=None)
    loader = LD.OpenEmbedLoader(specs, INST, mini_geometries(),
                           LD.LoaderConfig(shares=SHARES, run_id="x", allow_incomplete_blocklists=True,
                                           lookahead_steps=2),
                           tokenizer=tok, blocklist_factory=lambda name: BL.DatasetBlocklist(name, root=empty_root),
                           log=None)
    b = loader.next_batch()
    assert b["meta"]["flags"]["allow_incomplete_blocklists"] is True
    assert sorted(b["meta"]["flags"]["incomplete_blocklists"]) == sorted(SHARES)
    fp = b["meta"]["resume"]["fingerprint"]
    assert fp["allow_incomplete_blocklists"] is True and fp["incomplete_blocklists"] == sorted(SHARES)
    loader.close()


def test_blocklist_factory_errors_after_parallel_startup(mini, tok):
    """The blocklists are read on a thread pool and applied in order: a LoaderError from the factory propagates
    as is; any other factory error is 'no blocklist' (fatal, or listed as incomplete under the smoke flag)."""
    specs = mini["specs"]
    names = sorted(SHARES)

    def raising(exc):
        def factory(name):
            if name == names[-1]:
                raise exc
            return BL.DatasetBlocklist(name, root=mini["bl_root"])
        return factory
    with pytest.raises(LD.LoaderError, match="custom gate refusal"):
        LD.OpenEmbedLoader(specs, INST, mini_geometries(), LD.LoaderConfig(shares=SHARES, run_id="x"), tokenizer=tok,
                      blocklist_factory=raising(LD.LoaderError("custom gate refusal")), log=None)
    with pytest.raises(LD.LoaderError, match="no blocklist"):
        LD.OpenEmbedLoader(specs, INST, mini_geometries(), LD.LoaderConfig(shares=SHARES, run_id="x"), tokenizer=tok,
                      blocklist_factory=raising(RuntimeError("summary missing")), log=None)
    loader = LD.OpenEmbedLoader(specs, INST, mini_geometries(),
                           LD.LoaderConfig(shares=SHARES, run_id="x", allow_incomplete_blocklists=True),
                           tokenizer=tok, blocklist_factory=raising(RuntimeError("summary missing")), log=None)
    try:
        assert loader.incomplete_blocklists == [names[-1]]
        assert loader._ds[names[-1]].blocklist is None
        assert all(loader._ds[n].blocklist_complete for n in names[:-1])
    finally:
        loader.close()


def test_label_pool_dataset_through_the_loader(mini, tok, tmp_path):
    root = str(tmp_path)
    labels = json.load(open(os.path.join(REPO, "tests", "fixtures", "adapters", "eval_label_sets.json")))["tasks"]["VOC2007"]["labels"]
    d = os.path.join(root, "voc")
    os.makedirs(d)
    uris = []
    for j in range(2):
        path = os.path.join(d, f"part-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(60):
                fh.write(tp.frame_record(_ex(jpg=IMAGE_POOL[(o + j) % 40], query_text=MOD.P_OBJ,
                                             text=labels[(o * 3 + j) % 20])))
        uris.append(path)
    spec = DatasetSpec(name="sim/voc", category="classification", wemm_type="classification", task_subtype="obj",
                       modality_sig="i>t", adapter="legacy6", layout="img_anchor",
                       sources=(os.path.join(d, "*.tfrecord"),), enrich_family=None, instruction_key="I-OBJ",
                       legacy_prefix=MOD.P_OBJ, rows=120, target_share=1.0, neg_primary="label_pool",
                       k_train_text=8, target_dedup=True, geometry="it2t")
    vocab_dir = os.path.join(root, "vocab")
    os.makedirs(vocab_dir)
    with open(LD.label_vocab_path("sim/voc", vocab_dir), "w") as fh:
        json.dump(N.LabelVocab("sim/voc", tuple(labels), "test").to_json(), fh)
    bl_root = complete_blocklists(root, {"sim/voc": uris})
    geos = mini_geometries()
    geos["it2t"] = Geometry("it2t", rows=ROWS, cols=40, n_bins=4, bin_len=512, max_docs=64,
                            vision_buckets=((512, 2 * ROWS),), image_max_tokens=128, n_shards=2,
                            max_text_tokens=64).validate()
    hosts = []
    for h in range(2):
        ld = LD.OpenEmbedLoader([spec], INST, geos, LD.LoaderConfig(shares={"sim/voc": 1.0}, host_index=h, n_hosts=2,
                                                               label_vocab_dir=vocab_dir, run_id="voc"),
                           tokenizer=tok, blocklist_factory=lambda name: BL.DatasetBlocklist(name, root=bl_root), log=None)
        hosts.append(ld.next_batch())
        ld.close()
    union = set()
    for b in hosts:
        assert PK.check_batch(b, geos["it2t"]) == []
        assert b["c_is_label_pool"][b["pos_cid"][b["row_valid"]]].all()
        idx = np.flatnonzero(b["c_is_label_pool"])
        ids = b["input_ids"].reshape(-1)
        for k in idx:
            di = b["c_doc"][k]
            st = b["doc_bin"][di] * 512 + b["doc_start"][di]
            union.add(tok.decode(ids[st + 3: st + b["doc_len"][di] - 2].tolist()))
    assert union == set(labels)                                        # the whole vocabulary, across hosts


# --------------------------------------------------------------------------- process pool
@pytest.mark.parametrize("transport", ["pickle", "shm"])
def test_process_pool_producer(mini, tok, transport):
    geos = mini_geometries()
    inline = make_loader(mini, tok, host=0, n_hosts=2)
    ref = [inline.next_batch()["meta"] for _ in range(12)]
    inline.close()
    loader = make_loader(mini, tok, host=0, n_hosts=2, workers=2, transport=transport, raw_per_task=4)
    try:
        seen = set()
        for i in range(12):
            b = loader.next_batch()
            m = b["meta"]
            assert (m["step"], m["dataset_id"], m["geometry_id"]) == (ref[i]["step"], ref[i]["dataset_id"],
                                                                      ref[i]["geometry_id"])
            assert PK.check_batch(b, geos[m["geometry_id"]]) == []
            assert m["counts"]["rows_valid"] == ROWS
            if m["counts"]["images_used"]:                           # pixels crossed the process boundary
                assert any(b[k].any() for k in b if k.endswith("_patches_u8"))
            for rid in row_ids(b):
                assert rid not in seen
                seen.add(rid)
    finally:
        loader.close()
    if transport == "shm":
        assert LD.SHM_STATS["attached"] > 0 and LD.SHM_STATS["attached"] == LD.SHM_STATS["unlinked"]
        leftovers = [f for f in os.listdir("/dev/shm")] if os.path.isdir("/dev/shm") else []
        assert not [f for f in leftovers if f.startswith(loader._payload["shm_prefix"])]


# --------------------------------------------------------------------------- import hygiene
def test_modules_import_without_tensorflow_or_jax():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r); "
            "import openembed.registry, openembed.schedule, openembed.prompt_format, openembed.processor, openembed.geometry, "
            "openembed.packer, openembed.negatives, openembed.streams, openembed.loader, openembed.pixels; "
            "bad = [m for m in sys.modules if m.split('.')[0] in ('jax', 'tensorflow', 'flax', 'torch')]; "
            "print(bad); sys.exit(1 if bad else 0)") % os.path.join(REPO, "src")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


# --------------------------------------------------------------------------- label vocabularies + sizing tools
def test_label_vocab_files_cover_every_label_pool_dataset():
    labels = json.load(open(os.path.join(REPO, "tests", "fixtures", "adapters", "eval_label_sets.json")))["tasks"]
    twin_task = {"mmeb/ImageNet-1K": "ImageNet-1K", "mmeb/N24News": "N24News", "mmeb/SUN397": "SUN397",
                 "mmeb/VOC2007": "VOC2007", "cls/places365": "Place365", "mmeb/Country211": "Country211",
                 # 2026-10-03: the country datasets use Country211's label set as their pool
                 "ext/geode_country": "Country211", "ext/osv5m_country": "Country211",
                 "ext/country211_valid": "Country211"}    # 2026-10-03 evening
    own = {"ext/geode_obj": 40, "ext/uco3d_obj": 106,   # their own label sets (builders/ood_twins.py, build b20261003)
           "ext/uco3d_full": 216,                # build b20261004
           # 2026-10-24: each synthetic ScienceQA map template's own answer set (builds b20261024c / b20261024d)
           "ext/sqa_synth_capital": 50, "ext/sqa_synth_state": 50, "ext/sqa_synth_country": 194,
           "ext/sqa_synth_ocean": 5, "ext/sqa_synth_continent": 7, "ext/sqa_synth_colony": 13}
    n = 0
    for spec in MOD.REGISTRY:
        if not N.label_pool_active(spec):
            continue
        vocab = LD.load_label_vocab(spec.name)                          # sha256 + collision checks inside
        if spec.name in twin_task:
            assert list(vocab.labels) == labels[twin_task[spec.name]]["labels"]   # == eval label set, exactly
        elif spec.name in own:
            assert len(vocab.labels) == own[spec.name]
        else:
            assert spec.name == "cls/imagenet21k" and len(vocab.labels) > 19_000
            obj = json.load(open(LD.label_vocab_path(spec.name)))
            chk = obj.get("gcs_sample_check")
            assert chk and chk["positives_in_vocab"] == chk["positives"] >= 1000
        n += 1
    assert n == 19                     # 2026-09-28: + mmeb/Country211; 2026-10-03: + the 4 recognition datasets, + ext/uco3d_full and ext/country211_valid; 2026-10-24: + the 6 synthetic ScienceQA map sets


def test_measure_lengths_bootstrap_bucket_need_and_geometry_sizing():
    from openembed.tools import measure_lengths as M
    rng = np.random.default_rng(0)
    rows = [M.RowStat(q_tokens=int(t), pos_tokens=6, pos_key=int(rng.integers(20)), neg_tokens=[6], neg_keys=[1],
                      image_tokens=[int(t) - 20], q_image_tokens=int(t) - 20, t_image_tokens=0, q_text_cut=0,
                      label_index=int(rng.integers(20)))
            for t in rng.integers(100, 400, size=300)]
    plain = M.bootstrap_steps(rows, 64, n_steps=50)
    labeled = M.bootstrap_steps(rows, 64, n_steps=50, label_tokens=[6] * 1000, n_hosts=8)
    for k in ("tokens", "patches", "cols", "docs"):
        assert plain[k]["p50"] <= plain[k]["p95"] <= plain[k]["p99"]
    assert labeled["label_partition"] == 125 and labeled["cols"]["p50"] > plain["cols"]["p50"] - 64
    # compact rows: image tokens 200 (-> 1K bucket) and 700 (-> 4K bucket), one image per row
    compact = [[-1, 1, t, 3, t + 20, 0, -1, 0, 6, -1, i, 1, 6, -1, 1000 + i, 2] for i, t in enumerate([200, 700] * 50)]
    need = M.bucket_need_p99(compact, 64, (1024, 2048, 4096), n_steps=200)
    assert need[1] == 0 and 32 <= need[0] <= 64 and 32 <= need[2] <= 64 and need[0] + need[2] >= 64
    res = {"a/x": {"budgets": {"1024": {"steps": plain, "compact_rows": compact}}, "modality_sig": "it>t",
                   "k_train": [1, 0]},
           "a/y": {"budgets": {"1024": {"steps": labeled}}, "modality_sig": "i>t", "k_train": [8, 0]}}
    t = M.size_geometry("it2t", res, 1024, rows=64, n_shards=4)
    g = Geometry.from_json(t["geometry"])
    assert not t["problems"] and g.tokens >= max(plain["tokens"]["p99"], labeled["tokens"]["p99"])
    assert g.bucket_lengths == (1024, 4096) and g.n_bins % 4 == 0 and g.max_docs % 4 == 0
    assert t["validation"]["min_fill"] == 1.0 and t["memory"]["tokens_per_chip"] == g.tokens / 4


def test_tpu_memory_model_reproduces_the_benchmark_projection():
    """The TPU benchmark's estimated LLM peak HBM per chip, from the s7 fits (+-1 GiB)."""
    from openembed.tools import measure_lengths as M
    for tokens, L, attn, want in ((143_360, 4096, "flash", 75), (177_853, 4096, "flash", 92), (99_705, 4096, "xla", 73),
                                  (45_811, 4096, "xla", 36), (146_594, 1024, "xla", 78), (25_869, 1024, "xla", 17),
                                  (195_368, 4096, "flash", 101), (382_653, 4096, "flash", 192)):
        assert abs(M.hbm_gib(tokens, L, attn) - want) <= 1.0, (tokens, L, attn)
    big = Geometry("it2i_large", rows=512, cols=1088, n_bins=532, bin_len=4096, max_docs=1600,
                   vision_buckets=((4096, 1440),), image_max_tokens=1024, n_shards=4)
    m = M.memory_fit(big, it_to_i=True, image_negatives=True)
    assert m["attention"] == "flash" and not m["fits_one_step"]
    assert m["micro_batches"] == int(np.ceil(big.tokens / 4 / M.max_tokens_per_chip(4096, "flash")))
    assert m["s10_guidance_needs_gradcache"] == ["IT->I", "image hard negatives"]
    small = Geometry("it2t", rows=512, cols=3584, n_bins=108, bin_len=4096, max_docs=4096,
                     vision_buckets=((1024, 544), (4096, 544)), image_max_tokens=1024, n_shards=4)
    assert M.memory_fit(small, it_to_i=False, image_negatives=False)["micro_batches"] == 1


def test_geometry_config_budget_knobs_flow_into_the_fingerprint(monkeypatch):
    path = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
    if not os.path.exists(path):
        pytest.skip("geometry table not generated yet")
    from openembed.geometry import check_registry_geometries, load_geometry_table, table_fingerprint
    monkeypatch.delenv("OPENEMBED_VISUAL_BUDGET", raising=False)
    monkeypatch.delenv("OPENEMBED_DOC_BUDGET", raising=False)
    default = load_geometry_table(path)
    check_registry_geometries(MOD.REGISTRY, default)                     # every enabled dataset has a shape
    for gid, g in default.items():                                        # 2026-09-15
        if g.vision_buckets:
            assert g.image_max_tokens == (1280 if geometry_family(gid).endswith("_doc") else 1024), gid
            assert g.max_pixels == g.image_max_tokens * 32 * 32
            assert g.bucket_lengths[-1] == 4 * g.image_max_tokens
    prints = {("1024", "1280"): table_fingerprint(default)}
    for vb, db in (("1280", "1280"), ("1024", "1024")):
        monkeypatch.setenv("OPENEMBED_VISUAL_BUDGET", vb)
        monkeypatch.setenv("OPENEMBED_DOC_BUDGET", db)
        t = load_geometry_table(path)
        for gid, g in t.items():
            if g.vision_buckets:
                assert g.image_max_tokens == int(db if geometry_family(gid).endswith("_doc") else vb)
        prints[(vb, db)] = table_fingerprint(t)
    assert len(set(prints.values())) == 3
    doc_sets = {s.name for s in MOD.REGISTRY if s.enabled and geometry_family(s.geometry).endswith("_doc")}
    assert doc_sets == {"mmeb/DocVQA", "mmeb/InfographicsVQA", "ext/docmatix",
                        "doc/docvqa_q2page", "doc/docbank_spans", "doc/docbank_pages", "doc/colpali_train",
                        "mmeb/Wiki-SS-NQ"}                # page screenshots (q2page), enabled 2026-09-28
    for name in ("mmeb/ChartQA", "ext/cauldron_dvqa"):                   # documented exceptions: 1024 budget
        assert default[next(s for s in MOD.REGISTRY if s.name == name).geometry].image_max_tokens == 1024


# --------------------------------------------------------------------------- per-dataset rows per step (2026-09-29)
def test_row_caps_make_short_steps_of_the_same_shapes_and_lose_no_row(mini, tok):
    caps = {"sim/vqa": 2, "sim/cirr": 4}
    geos = mini_geometries()
    ref = make_loader(mini, tok, host=0, n_hosts=2)
    ref_batches = run_until_epoch0_drained(ref)
    ref.close()
    loader = make_loader(mini, tok, host=0, n_hosts=2, row_caps=caps)
    assert any("sim/vqa" in l and "rows per step 2 of 8" in l for l in loader.test_logs)
    assert not any("sim/text" in l and "rows per step" in l for l in loader.test_logs)
    batches = run_until_epoch0_drained(loader)
    shapes = {}
    for b in batches:
        m = b["meta"]
        g = geos[m["geometry_id"]]
        assert PK.check_batch(b, g) == []
        want = caps.get(m["dataset_id"], g.rows)
        assert m["counts"]["rows_valid"] <= want and int(b["row_valid"].sum()) == m["counts"]["rows_valid"]
        assert m["counts"].get("rows_cap") == caps.get(m["dataset_id"])
        dc = m["dataset_counters"]
        assert dc["pulled"] == dc["shipped"] + dc["carried"] + dc["dropped_oversized"]
        shapes.setdefault(m["geometry_id"], {k: v.shape for k, v in b.items() if k != "meta"})
    for b in ref_batches:                                               # the capped run has the uncapped run's shapes
        assert {k: v.shape for k, v in b.items() if k != "meta"} == shapes[b["meta"]["geometry_id"]]
    full = [b["meta"]["counts"]["rows_valid"] for b in batches if b["meta"]["dataset_id"] == "sim/vqa"
            and b["meta"]["dataset_counters"]["steps"] > 3]
    assert full and min(full) == 2                                      # steady state: the step is the cap
    # epoch 0 of every dataset: the same rows as without caps, each exactly once
    rows = epoch0([r for b in batches for r in row_ids(b)])
    ref_rows = epoch0([r for b in ref_batches for r in row_ids(b)])
    assert len(set(rows)) == len(rows) and set(rows) == set(ref_rows)
    loader.close()


def test_row_caps_are_in_the_fingerprint_only_when_set_and_resume_with_them(mini, tok):
    plain = make_loader(mini, tok, host=0, n_hosts=2)
    assert "row_caps" not in plain.fingerprint()["data_knobs"]
    capped = make_loader(mini, tok, host=0, n_hosts=2, row_caps={"sim/vqa": 2})
    assert capped.fingerprint()["data_knobs"]["row_caps"] == {"sim/vqa": 2}
    assert capped.shared_fingerprint_digest != plain.shared_fingerprint_digest
    k = 12
    batches = run_until_epoch0_drained(capped, min_steps=k + 1)
    snap = json.loads(json.dumps(batches[k - 1]["meta"]["resume"]))
    before = [r for b in batches[:k] for r in row_ids(b)]
    after = epoch0([r for b in batches[k:] for r in row_ids(b)])
    with pytest.raises(LD.LoaderError, match="fingerprint"):
        make_loader(mini, tok, host=0, n_hosts=2, state=snap)            # the same run without its caps
    with pytest.raises(LD.LoaderError, match="fingerprint"):
        make_loader(mini, tok, host=0, n_hosts=2, row_caps={"sim/vqa": 4}, state=snap)
    resumed = make_loader(mini, tok, host=0, n_hosts=2, row_caps={"sim/vqa": 2}, state=snap)
    res = run_until_epoch0_drained(resumed)
    got = [r for b in res for r in row_ids(b)]
    assert not (set(got) & set(before)) and set(epoch0(got)) == set(after)
    for ld in (plain, capped, resumed):
        ld.close()


@pytest.mark.parametrize("caps", [{"sim/nosuch": 2}, {"sim/vqa": 0}, {"sim/vqa": 2.0}, {"sim/vqa": True}])
def test_row_caps_refuse_unknown_datasets_and_bad_values(mini, tok, caps):
    with pytest.raises(LD.LoaderError, match="row_caps"):
        make_loader(mini, tok, host=0, n_hosts=2, row_caps=caps)
