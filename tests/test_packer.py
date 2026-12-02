"""StepPacker: batch contract v2 (vision buckets, shard-local indices), conservation, carry, label pools,
dedupe, image sharing, loss smoke, speed, generated geometry table."""
from __future__ import annotations

import dataclasses
import io
import json
import os
import sys
import time

import numpy as np
import pytest
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from models.qwen35_positions import hf_position_ids  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import packer as PK  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.geometry import Geometry, GeometryError  # noqa: E402
from openembed.processor import DocLimits, SampleProcessor  # noqa: E402
from openembed.registry import geometry_family, load_registry_module  # noqa: E402

FIX = os.path.join(REPO, "tests", "fixtures")
MOD = load_registry_module(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
INST = dict(MOD.INSTRUCTIONS)
REG = {s.name: s for s in getattr(MOD, "LEGACY_REGISTRY", MOD.REGISTRY)}   # legacy raw fixtures: pre-tree specs
VOC_LABELS = json.load(open(os.path.join(FIX, "adapters", "eval_label_sets.json")))["tasks"]["VOC2007"]["labels"]


@pytest.fixture(scope="module")
def tok():
    return pf.load_tokenizer()


def png(w, h, seed):
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def geo(gid="it2t", **kw):
    base = dict(geometry_id=gid, rows=16, cols=64, n_bins=8, bin_len=512, max_docs=96,
                vision_buckets=((256, 16), (1024, 16)), image_max_tokens=256, n_shards=2, max_text_tokens=256)
    base.update(kw)
    return Geometry(**base).validate()


def limits(g):
    return DocLimits.from_geometry(g)


def proc_for(tok, spec, g, **kw):
    return SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: limits(g)}, **kw)


def vqa_rows(tok, g, n, *, seed=0, answers=None, img_sizes=((64, 64),), decode=True, src_base=0,
             spec_name="mmeb/OK-VQA", neg=True):
    spec = REG[spec_name]
    proc = proc_for(tok, spec, g, decode_pixels=decode)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        w, h = img_sizes[i % len(img_sizes)]
        ans = answers[i % len(answers)] if answers else f"answer {seed}-{i}"
        rec = R.RecordV2(dataset_id=spec.name, modality_sig="it>t", query_image=png(w, h, seed * 100003 + i),
                         query_text=f"question {i} about item {int(rng.integers(1000))}?", target_text=ans,
                         neg_texts=[f"wrong {seed}-{i}"] if neg else [])
        R.assign_keys(rec)
        row = proc.process(spec, rec)
        row.src = (0, seed, src_base + i)
        rows.append(row)
    return rows


def join_keys(halves) -> list[int]:
    """[N, 2] int32 (hi, lo) -> signed int64 keys."""
    return [(int(h) << 32) | (int(l) & 0xFFFFFFFF) for h, l in np.asarray(halves)]


def rows_in_batch_order(res):
    by_uid = {r.uid: r for r in res.shipped}
    return [by_uid[u] for u in res.batch["meta"]["row_uids"]]


def decode_vision_row(g, r):
    """Shard-local merged row -> (bucket, local slot, token offset)."""
    offs = g.bucket_row_offsets
    k = max(i for i, o in enumerate(offs) if o <= r)
    per = g.vision_buckets[k][0] // 4
    return k, (r - offs[k]) // per, (r - offs[k]) % per


def assert_contract(batch, g):
    assert PK.check_batch(batch, g) == []
    B, L, S, bps = g.n_bins, g.bin_len, g.n_shards, g.bins_per_shard
    seg = batch["segment_ids"]
    for di in np.flatnonzero(batch["doc_valid"]):
        b, st, n = int(batch["doc_bin"][di]), int(batch["doc_start"][di]), int(batch["doc_len"][di])
        s = b // bps
        assert di // g.docs_per_shard == s                                     # doc slot region == bin shard
        assert np.all(seg[b, st:st + n] == di + 1)
        ids = batch["input_ids"][b, st:st + n]
        assert ids[-1] == pf.EMBEDDING_ID and ids[-2] == pf.IM_END_ID
        assert batch["doc_emb_pos"][di] == b * L + st + n - 1                 # host-flat (shard s: - s*bps*L)
        vti = batch["vision_token_index"][b, st:st + n]
        pads = np.flatnonzero(ids == pf.IMAGE_PAD_ID)
        grids = []
        k_run = 0
        while k_run < pads.size:
            # images of this doc, in order: each run of pads reads rows 0..n-1 of one slot of this shard
            assert s * g.vision_rows_per_shard <= vti[pads[k_run]] < (s + 1) * g.vision_rows_per_shard
            k, j_local, t = decode_vision_row(g, int(vti[pads[k_run]]) - s * g.vision_rows_per_shard)
            assert t == 0
            j = s * (g.vision_buckets[k][1] // S) + j_local
            grid = batch[PK.vision_keys(k)[1]][j]
            assert batch[PK.vision_keys(k)[2]][j]
            nt = int(np.prod(grid)) // 4
            assert np.array_equal(vti[pads[k_run:k_run + nt]], vti[pads[k_run]] + np.arange(nt))
            grids.append(grid.tolist())
            k_run += nt
        want = hf_position_ids(ids[None].astype(np.int64), None, grids or None)[:, 0, :]
        assert np.array_equal(batch["position_ids"][:, b, st:st + n], want)
    pad_tok = seg == 0
    assert np.all(batch["input_ids"][pad_tok] == pf.PAD_ID) and np.all(batch["position_ids"][:, pad_tok] == 0)
    # one image per slot: valid slots form a prefix of every shard's region; padding patches are zero
    for k, (plen, n) in enumerate(g.vision_buckets):
        kp, kg, kv = PK.vision_keys(k)
        per = n // S
        for s in range(S):
            valid = batch[kv][s * per:(s + 1) * per]
            assert not np.any(valid[int(valid.sum()):])
        for j in np.flatnonzero(batch[kv]):
            n_p = int(np.prod(batch[kg][j]))
            assert 0 < n_p <= plen and not batch[kp][j, n_p:].any()


# --------------------------------------------------------------------------- contract
def test_batch_contract_positions_embedding_tokens_and_vision_map(tok):
    g = geo()
    rows = vqa_rows(tok, g, 12, img_sizes=((64, 64), (200, 120), (32, 300)))
    res = PK.StepPacker(g).pack(step=3, dataset_id="mmeb/OK-VQA", rows=rows)
    b = res.batch
    assert len(res.shipped) == 12 and not res.carried and not res.dropped
    assert_contract(b, g)
    c = b["meta"]["counts"]
    assert c["rows_valid"] == int(b["row_valid"].sum()) == 12
    assert c["cols_valid"] == int(b["c_valid"].sum()) == 24 and c["cols_explicit"] == 12
    # patches are the processor's uint8 patches, each image in the smallest bucket that holds it
    for row in res.shipped:
        for im in row.images.values():
            k = g.bucket_for(im.n_patches)
            kp, kg, kv = PK.vision_keys(k)
            slot = next(j for j in np.flatnonzero(b[kv]) if b[kg][j].tolist() == list(im.grid) and
                        np.array_equal(b[kp][j, :im.n_patches], im.patches))
            assert b[kp][slot, im.n_patches:].sum() == 0
    assert c["images_spilled"] == 0 and sum(c["images_per_bucket"]) == c["images_used"] == 12
    # explicit negatives are owned by their row; positives are not
    for r in range(12):
        own = np.flatnonzero(b["c_owner"] == r)
        assert len(own) == 1 and b["c_is_explicit"][own[0]]
    assert not b["c_is_explicit"][b["pos_cid"][b["row_valid"]]].any()


def test_text_only_and_odd_rows_never_truncate_or_empty_a_batch(tok):
    """Zero-image rows in an image geometry, rows without negatives, long-text rows, tiny images,
    and one row that can never fit, all offered together."""
    g = geo(rows=24, cols=64, n_bins=8, bin_len=512, max_docs=96)
    text_spec = REG["text/msmarco_passage"]
    tproc = proc_for(tok, text_spec, g)
    text_rows = []
    for i in range(6):
        rec = R.assign_keys(R.RecordV2(dataset_id=text_spec.name, modality_sig="t>t", query_text=f"query {i}",
                                       target_text=("long passage " * (40 if i % 2 else 2)).strip() + f" {i}",
                                       neg_texts=[f"neg {i}"] if i % 3 else []))
        row = tproc.process(text_spec, rec)
        row.src = (0, 9, i)
        text_rows.append(row)
    res = PK.StepPacker(g).pack(step=0, dataset_id=text_spec.name, rows=text_rows)
    assert len(res.shipped) == 6 and res.batch["meta"]["counts"]["rows_valid"] == 6
    assert res.batch["meta"]["counts"]["images_used"] == 0
    assert_contract(res.batch, g)

    odd = vqa_rows(tok, g, 10, img_sizes=((16, 16), (256, 256), (64, 1024)), neg=False)
    odd += vqa_rows(tok, g, 6, seed=1, img_sizes=((48, 48),))
    # a row whose documents exceed the geometry's columns: cannot fit even an empty step
    big = dataclasses.replace(odd[0], negatives=[odd[0].positive] * 0 + [
        dataclasses.replace(odd[0].positive, c_key=10_000 + k, doc_key=20_000 + k) for k in range(70)],
        src=(0, 5, 999))
    offered = [odd[0], big] + odd[1:]
    res = PK.StepPacker(g).pack(step=1, dataset_id="mmeb/OK-VQA", rows=offered)
    assert [r.src for r, _ in res.dropped] == [(0, 5, 999)] or res.carried and big in res.carried
    assert len(res.shipped) == 16 and res.batch["meta"]["counts"]["rows_valid"] == 16
    assert len(res.shipped) + len(res.carried) + len(res.dropped) == len(offered)
    assert_contract(res.batch, g)
    # the impossible row alone, first in an empty step, is dropped and counted (never silently)
    res2 = PK.StepPacker(g).pack(step=2, dataset_id="mmeb/OK-VQA", rows=[big] + odd[1:4])
    assert [r.src for r, _ in res2.dropped] == [(0, 5, 999)] and len(res2.shipped) == 3


def test_conservation_and_carry_first(tok):
    g = geo(rows=8)
    rows = vqa_rows(tok, g, 20, decode=False)
    packer = PK.StepPacker(g)
    res1 = packer.pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    assert len(res1.shipped) == 8 and len(res1.carried) == 12 and not res1.dropped
    fresh = vqa_rows(tok, g, 5, seed=3, decode=False)
    res2 = packer.pack(step=1, dataset_id="mmeb/OK-VQA", rows=res1.carried + fresh, n_carry=len(res1.carried))
    assert res2.shipped == res1.carried[:8]                        # carried rows go first, in order
    shipped_all = res1.shipped + res2.shipped
    assert len({r.src for r in shipped_all}) == 16


def test_token_capacity_carries_rows_and_everything_ships_eventually(tok):
    g = geo(rows=64, cols=160, n_bins=2, bin_len=512, max_docs=160, vision_buckets=((1024, 16),),
            image_max_tokens=256, n_shards=2)
    rows = vqa_rows(tok, g, 40, img_sizes=((128, 128), (64, 64)), decode=False)
    packer = PK.StepPacker(g)
    pending, n_carry, shipped, steps = rows, 0, [], 0
    while pending:
        res = packer.pack(step=steps, dataset_id="mmeb/OK-VQA", rows=pending, n_carry=n_carry)
        assert not res.dropped and res.shipped                     # capacity carries, never drops
        assert res.batch["meta"]["counts"]["tokens_used"] <= g.tokens
        shipped += res.shipped
        pending, n_carry = res.carried, len(res.carried)
        steps += 1
    assert steps > 1 and sorted(r.src for r in shipped) == sorted(r.src for r in rows)


def test_positive_dedupe_shares_one_column(tok):
    g = geo()
    rows = vqa_rows(tok, g, 9, answers=["yes", "no", "Yes"], decode=False, neg=False)
    res = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    b = res.batch
    pc = b["pos_cid"][b["row_valid"]]
    assert len(set(pc.tolist())) == 2                               # "yes" == "Yes" by normalize_text
    assert b["meta"]["counts"]["cols_valid"] == 2
    ordered = rows_in_batch_order(res)
    assert join_keys(b["c_key"][pc]) == [r.positive.c_key for r in ordered]
    assert join_keys(b["q_key"][: len(ordered)]) == [r.q_key for r in ordered]


def test_key_halves_roundtrip(tok):
    g = geo()
    rows = vqa_rows(tok, g, 6, decode=False)
    res = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    b = res.batch
    ordered = rows_in_batch_order(res)
    assert join_keys(b["q_key"][:6]) == [r.q_key for r in ordered]
    assert join_keys(b["c_key"][b["pos_cid"][:6]]) == [r.positive.c_key for r in ordered]
    losses = pytest.importorskip("openembed.losses")
    assert np.array_equal(b["q_key"], losses.split_key64(np.asarray(join_keys(b["q_key"]), dtype=np.int64)))


def label_rows(tok, g, labels, *, seed=0, with_negs=True):
    spec = REG["mmeb/N24News"] if with_negs else REG["mmeb/VOC2007"]
    spec = dataclasses.replace(spec, name="mmeb/VOC2007", modality_sig="i>t", neg_primary="neg_text",
                               neg_fallback="label_pool", k_train_text=2)
    vocab = N.LabelVocab.from_json({"dataset_id": spec.name, "labels": VOC_LABELS})
    proc = SampleProcessor({spec.name: spec}, INST, tok, limits={spec.name: limits(g)}, decode_pixels=False,
                           label_vocabs={spec.name: vocab})
    rows = []
    for i, lab in enumerate(labels):
        negs = [VOC_LABELS[(VOC_LABELS.index(lab) + 1) % 20], f"not a voc label {seed}-{i}"] if with_negs else []
        rec = R.assign_keys(R.RecordV2(dataset_id=spec.name, modality_sig="i>t", query_image=png(40, 40, seed + i),
                                       target_text=lab, neg_texts=negs))
        row = proc.process(spec, rec)
        row.src = (0, seed, i)
        rows.append(row)
    docs = [proc.label_doc(spec, lab) for lab in VOC_LABELS]
    return rows, docs


def test_label_pool_full_vocab_shared_columns_and_explicit_negatives(tok):
    g = geo(rows=16, cols=64, max_docs=96)
    rows, docs = label_rows(tok, g, [VOC_LABELS[i % 5] for i in range(10)])
    b = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/VOC2007", rows=rows, label_docs=docs).batch
    c = b["meta"]["counts"]
    assert c["cols_label_pool"] == 20                                 # whole vocab (<= label_pool_max)
    assert c["cols_explicit"] == 10                                   # only the out-of-vocab negative per row
    pcs = b["pos_cid"][b["row_valid"]]
    assert np.all(b["c_is_label_pool"][pcs]) and len(set(pcs.tolist())) == 5
    lab_keys = {d.c_key for d in docs}
    joined = join_keys(b["c_key"])
    for k in np.flatnonzero(b["c_valid"]):
        assert (joined[k] in lab_keys) == bool(b["c_is_label_pool"][k])
    assert_contract(b, g)


def test_label_pool_global_partition_across_hosts(tok):
    g = geo(rows=16, cols=64, max_docs=96)
    n_hosts = 3
    union, per_host = set(), []
    for h in range(n_hosts):
        rows, docs = label_rows(tok, g, [VOC_LABELS[(h + i) % 3] for i in range(6)], seed=h, with_negs=False)
        idx = N.label_pool_assignment(20, 1024, seed=1, step=4, dataset_id="mmeb/VOC2007", host_index=h,
                                      n_hosts=n_hosts)
        b = PK.StepPacker(g).pack(step=4, dataset_id="mmeb/VOC2007", rows=rows, label_docs=docs,
                                  label_pool_indices=idx, host_index=h, n_hosts=n_hosts).batch
        labels_here = {int(d) for d in idx}
        pos_labels = {VOC_LABELS.index(VOC_LABELS[(h + i) % 3]) for i in range(6)}
        assert b["meta"]["counts"]["cols_label_pool"] == len(labels_here | pos_labels)
        union |= labels_here
        per_host.append(len(labels_here))
    assert union == set(range(20)) and sum(per_host) == 20            # each vocab label once globally


def test_composed_rows_share_source_image_patches(tok):
    g = geo("it2i", rows=8, cols=32, max_docs=48, n_bins=8, bin_len=512, vision_buckets=((1024, 32),))
    spec = REG["mmeb/CIRR"]
    proc = proc_for(tok, spec, g)
    rows = []
    for i in range(6):
        src, tgt = png(96, 64, 50 + i), png(64, 96, 80 + i)
        rec = R.RecordV2(dataset_id=spec.name, modality_sig="it>i", query_image=src, query_text=f"make it {i}",
                         target_image=tgt, neg_images=[src])
        R.assign_keys(rec, source_image=src)
        row = proc.process(spec, rec)
        row.src = (0, 1, i)
        rows.append(row)
    b = PK.StepPacker(g).pack(step=0, dataset_id=spec.name, rows=rows).batch
    assert_contract(b, g)
    # 3 documents per row but only 2 distinct images per row
    assert b["meta"]["counts"]["docs_valid"] == 18 and b["meta"]["counts"]["images_used"] == 12
    bps = g.bins_per_shard
    queries = np.flatnonzero(b["doc_role"] == 0)
    for di in np.flatnonzero(b["doc_role"] == 2):                   # each source negative reads its query's image
        bn, st, n = b["doc_bin"][di], b["doc_start"][di], b["doc_len"][di]
        feats = set(b["vision_token_index"][bn, st:st + n][b["vision_token_index"][bn, st:st + n] >= 0].tolist())
        assert any(b["doc_bin"][q] // bps == bn // bps and            # same shard: indices are shard-local
                   feats <= set(b["vision_token_index"][b["doc_bin"][q], b["doc_start"][q]:b["doc_start"][q] + b["doc_len"][q]].tolist())
                   for q in queries)


# --------------------------------------------------------------------------- loss smoke
def test_loss_smoke_on_real_packed_batches_two_hosts(tok):
    jax = pytest.importorskip("jax")
    from openembed import losses as L
    g = geo(rows=16, cols=64)
    host_rows = [vqa_rows(tok, g, 10, seed=s, answers=["yes", "no", f"unique {s}-a", f"unique {s}-b"])
                 for s in (0, 1)]
    batches = [PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows, host_index=h, n_hosts=2).batch
               for h, rows in enumerate(host_rows)]
    rng = np.random.default_rng(0)
    embs = []
    for b in batches:
        e = rng.normal(size=(g.max_docs, 32)).astype(np.float32)
        embs.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    single = PK.batch_to_loss_inputs(batches[0], embs[0])
    assert single["z_q"].shape == (g.rows, 32) and single["z_c"].shape == (g.cols, 32)
    inp = PK.concat_host_batches(batches, embs)
    cfg = L.LossConfig(n_min_negs=1)
    kw = {k: v for k, v in inp.items() if k not in ("z_q", "z_c")}
    loss, metrics = L.infonce_loss(inp["z_q"], inp["z_c"], 20.0, cfg=cfg, **kw)
    assert np.isfinite(float(loss)) and int(metrics["n_rows_included"]) == 20
    m = L.compute_masks(inp["z_q"], inp["z_c"], cfg=cfg, **kw)
    mask = np.asarray(m.mask)
    rv = inp["row_valid"]
    pos = inp["pos_cid"]
    assert not mask[np.flatnonzero(rv), pos[rv]].any()               # own positive never masked
    keys = join_keys(inp["c_key"])
    n_dup_checked = 0
    for i in np.flatnonzero(rv):
        for k in np.flatnonzero(inp["c_valid"]):
            if k == pos[i]:
                continue
            if keys[k] == keys[pos[i]]:                              # "yes" column of the other host
                assert mask[i, k]
                n_dup_checked += 1
            elif not inp["c_is_explicit"][k]:
                assert not mask[i, k] or keys[k] == keys[pos[i]]
    assert n_dup_checked >= 10


# --------------------------------------------------------------------------- speed
def test_packing_core_under_50ms_per_1024_rows(tok):
    g = Geometry(geometry_id="it2t", rows=1024, cols=4096, n_bins=64, bin_len=4096, max_docs=4096,
                 vision_buckets=((256, 1536), (1024, 512)), image_max_tokens=256, n_shards=4,
                 max_text_tokens=256).validate()
    base = vqa_rows(tok, g, 64, img_sizes=((64, 64), (128, 96), (256, 256), (40, 200)), decode=False)
    rows = []
    for i in range(1100):
        r = base[i % len(base)]
        salt = i * 7919
        rows.append(dataclasses.replace(
            r, q_key=r.q_key + salt, src=(0, 2, i),
            query=dataclasses.replace(r.query, doc_key=r.query.doc_key + salt),
            positive=dataclasses.replace(r.positive, doc_key=r.positive.doc_key + salt, c_key=r.positive.c_key + salt),
            negatives=[dataclasses.replace(n, doc_key=n.doc_key + salt, c_key=n.c_key + salt) for n in r.negatives]))
    packer = PK.StepPacker(g)
    best = 1e9
    for _ in range(3):
        res = packer.pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
        best = min(best, res.stats["t_pack_ms"])
    assert len(res.shipped) == 1024
    print(f"\npacking core {best:.1f} ms / 1024 rows; assemble {res.stats['t_assemble_ms']:.1f} ms")
    assert best < 50.0


def test_label_pool_never_starves_rows(tok):
    """A pool larger than the geometry's free columns is truncated (counted); every row still ships."""
    g = geo(rows=16, cols=40, max_docs=64)
    rows, docs = label_rows(tok, g, [VOC_LABELS[i % 7] for i in range(16)], with_negs=False)
    many = docs * 3                                                   # 60 "labels" (distinct keys below)
    many = [dataclasses.replace(d, c_key=d.c_key + k * 1_000_003, doc_key=d.doc_key + k * 7) for k, d in enumerate(many)]
    res = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/VOC2007", rows=rows, label_docs=docs + many[20:])
    c = res.batch["meta"]["counts"]
    assert c["rows_valid"] == 16 and not res.carried and not res.dropped
    assert c["cols_valid"] == 40 and c["label_pool_truncated"] > 0
    assert_contract(res.batch, g)


# --------------------------------------------------------------------------- vision buckets + shard-local index maps
def test_vision_buckets_smallest_fit_spill_upward_and_carry(tok):
    """Small images take the small bucket, spill into the large one when it is full (counted), and rows carry
    once every slot of every shard is used; nothing is dropped."""
    g = geo(rows=16, cols=64, n_bins=8, bin_len=512, max_docs=96, vision_buckets=((256, 4), (1024, 4)), n_shards=2)
    rows = vqa_rows(tok, g, 12, img_sizes=((64, 64),), decode=True)          # 64 tokens = 256 patches each
    assert all(im.n_patches <= 256 for r in rows for im in r.images.values())
    res = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    c = res.batch["meta"]["counts"]
    assert c["rows_valid"] == 8 and len(res.carried) == 4 and not res.dropped   # 8 slots in total
    assert c["images_per_bucket"] == [4, 4] and c["images_spilled"] == 4
    assert c["slots_per_bucket"] == [4, 4] and res.batch["meta"]["vision_buckets"] == [[256, 4], [1024, 4]]
    assert_contract(res.batch, g)
    # an image larger than every bucket never fits: the processor re-resizes it to the largest bucket
    lim = DocLimits.from_geometry(geo(vision_buckets=((256, 4),), image_max_tokens=64, bin_len=512))
    assert lim.max_image_patches == 256


def test_reference_scatter_and_readout_are_shard_local(tok):
    """Features computed per bucket slot and scattered shard by shard (split_by_shard's local indices) land on exactly
    the image's pad tokens, in order; the <embedding> readout per shard returns each document's last token."""
    g = geo(rows=16, cols=64, n_bins=8, bin_len=512, max_docs=96, vision_buckets=((256, 8), (1024, 8)), n_shards=4)
    rows = vqa_rows(tok, g, 10, img_sizes=((64, 64), (200, 120), (32, 300)), decode=False)
    res = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    b = res.batch
    assert_contract(b, g)
    assert len({int(x) // g.bins_per_shard for x in b["doc_bin"][b["doc_valid"]]}) >= 2   # really uses several shards
    # feature row = (bucket, host slot, token) encoded as a number
    feats = []
    for k, (plen, n) in enumerate(g.vision_buckets):
        f = np.zeros((n, plen // 4, 1), dtype=np.float64)
        for j in range(n):
            f[j, :, 0] = (k + 1) * 1e6 + j * 1e3 + np.arange(plen // 4)
        feats.append(f)
    scat = PK.reference_vision_scatter(b, g, feats)[..., 0]
    for di in np.flatnonzero(b["doc_valid"]):
        bn, st, n = int(b["doc_bin"][di]), int(b["doc_start"][di]), int(b["doc_len"][di])
        ids = b["input_ids"][bn, st:st + n]
        got = scat[bn, st:st + n][ids == pf.IMAGE_PAD_ID]
        assert np.all(scat[bn, st:st + n][ids != pf.IMAGE_PAD_ID] == 0)
        if got.size:
            k, j = int(got[0] // 1e6) - 1, int(got[0] % 1e6 // 1e3)
            assert j // (g.vision_buckets[k][1] // g.n_shards) == bn // g.bins_per_shard        # same shard
            assert np.array_equal(got % 1e3, np.arange(got.size)) and np.prod(b[PK.vision_keys(k)[1]][j]) == 4 * got.size
    hidden = np.arange(g.n_bins * g.bin_len, dtype=np.float64).reshape(g.n_bins, g.bin_len, 1)
    emb = PK.reference_doc_embeddings(b, g, hidden)[:, 0]
    for di in range(g.max_docs):
        if b["doc_valid"][di]:
            assert emb[di] == b["doc_bin"][di] * g.bin_len + b["doc_start"][di] + b["doc_len"][di] - 1
        else:
            assert emb[di] == 0
    sh = PK.split_by_shard(b, g)
    assert sh["input_ids"].shape == (4, 2, 512) and sh["position_ids"].shape == (4, 3, 2, 512)
    assert sh["vis1_patches_u8"].shape == (4, 2, 1024, 768) and sh["doc_emb_pos"].shape == (4, 24)
    for s_ in range(4):                                             # local indices fit the shard's own arrays
        loc = sh["doc_emb_pos"][s_][sh["doc_valid"][s_]]
        assert np.all((loc >= 0) & (loc < 2 * 512))
        v = sh["vision_token_index"][s_]
        assert np.all(v[v >= 0] < g.vision_rows_per_shard)


def test_geometry_v2_rules_and_v1_tables_refused():
    from openembed.geometry import default_bucket_lengths
    assert default_bucket_lengths(1024) == (1024, 2048, 4096)
    assert default_bucket_lengths(1280) == (1024, 2048, 4096, 5120)
    assert default_bucket_lengths(64) == (256,)
    g = geo(vision_buckets=((256, 16), (1024, 16)))
    assert g.bucket_row_offsets == (0, 8 * 64) and g.vision_rows_per_shard == 8 * 64 + 8 * 256
    assert g.max_images == 32 and g.patch_budget == 16 * 256 + 16 * 1024 and g.bucket_for(257) == 1
    assert Geometry.from_json(g.to_json()) == g
    for bad in (dict(vision_buckets=((1024, 16), (256, 16))),              # not increasing
                dict(vision_buckets=((256, 15),)),                          # not a multiple of n_shards
                dict(vision_buckets=((256, 16),)),                          # cannot hold a full-budget image
                dict(max_docs=95)):                                         # doc slots not divisible by shards
        with pytest.raises(GeometryError):
            geo(**bad)
    v1 = {k: v for k, v in g.to_json().items() if k != "vision_buckets"}
    v1.update(patch_budget=8192, max_images=32)
    with pytest.raises(GeometryError, match="v1 geometry"):
        Geometry.from_json(v1)


# --------------------------------------------------------------------------- generated geometry table at R = 512
@pytest.mark.parametrize("visual_budget,doc_budget", [("1024", "1280"), ("1280", "1280")])
def test_generated_geometries_hold_512_rows_of_measured_rows(monkeypatch, visual_budget, doc_budget):
    """configs/openembed/geometries_stage1.py must ship a full 512-row step, through the real placement code (dry run),
    for (a) bootstrap steps of every member dataset's MEASURED rows and (b) a homogeneous step of each member's
    median-size row (uniform sources: edit generators, document pages). Rows are rebuilt from the per-row layouts
    measure_lengths stored (*.compact_rows.json.gz). Defaults: 1024 everywhere, 1280 for *_doc."""
    import gzip
    from openembed.geometry import load_geometry_table
    from openembed.tools import measure_lengths as M
    cfg_path = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
    meas_path = os.path.join(REPO, "artifacts", "wemm_length_measurements.json")
    compact_path = os.path.join(REPO, "artifacts", "wemm_length_measurements.compact_rows.json.gz")
    if not all(os.path.exists(p) for p in (cfg_path, meas_path, compact_path)):
        pytest.skip("generated geometry table / measurements not present")
    monkeypatch.setenv("OPENEMBED_VISUAL_BUDGET", visual_budget)
    monkeypatch.setenv("OPENEMBED_DOC_BUDGET", doc_budget)
    table = load_geometry_table(cfg_path)
    meas = json.load(open(meas_path))["datasets"]
    with gzip.open(compact_path, "rt") as fh:
        compact = json.load(fh)
    rng = np.random.default_rng(123)
    checked = tiered = 0
    for spec in MOD.REGISTRY:
        if not spec.enabled:
            continue
        if geometry_family(spec.geometry) != spec.geometry:
            # A bin tier (2026-09-23) is sized from the REAL loader (tools/tier_check.py), not from these first-records
            # samples (stale for 14 datasets, edit/weave 3.2x); tests/test_bin_tiers.py holds it to that evidence.
            tiered += 1
            continue
        g = table[spec.geometry]
        want = int(doc_budget) if geometry_family(spec.geometry).endswith("_doc") else int(visual_budget)
        assert g.image_max_tokens == want and g.max_pixels == want * 32 * 32
        rows_c = compact.get(spec.name, {}).get(str(g.image_max_tokens))
        assert rows_c, (spec.name, g.geometry_id, g.image_max_tokens)          # every enabled dataset measured
        res = meas[spec.name]
        natural = M.natural_duplicate_keys(rows_c)
        totals = np.asarray([sum(t for t, _, _, _ in M._compact_docs(c)[1]) for c in rows_c])
        median = int(np.argsort(totals)[len(totals) // 2])
        for indices in (None, [median] * 540):
            rows, label_docs = M.synthetic_step(spec.name, rows_c, 540, rng, g.image_max_tokens,
                                                (res.get("label_doc_tokens") or {}).get("mean"),
                                                res.get("label_vocab", 0), 1024, 8, indices=indices, natural=natural)
            r = PK.StepPacker(g).pack(step=0, dataset_id=spec.name, rows=rows, label_docs=label_docs, dry_run=True)
            c = r.batch["meta"]["counts"]
            assert c["rows_valid"] == g.rows == 512, (spec.name, g.geometry_id, "median" if indices else "bootstrap", c)
            assert not r.dropped
        checked += 1
    # 80 + 3 edit corpora + lov_ai2d + 4 step-3 edit corpora - retired ultraedit (2026-09-16) = 87
    # + the 8 training sets of the held-out benchmark tasks (enabled 2026-09-28) = 95
    # + mmeb/VizWiz and mmeb/Visual7W-Pointing (enabled 2026-09-29) = 97, + ext/visualnews_t2i and ext/visualnews_i2t (enabled 2026-10-02) = 99, + the 4 recognition sets ext/geode_obj, ext/geode_country, ext/osv5m_country, ext/uco3d_obj (2026-10-03) = 103
    # + ext/uco3d_full in place of ext/uco3d_obj, + ext/country211_valid and ext/mapqa (2026-10-03 evening) = 105
    assert checked + tiered == sum(1 for s in MOD.REGISTRY if s.enabled) == 105


def test_vision_buffer_pool_recycles_zeroed_arrays_and_ignores_foreign_ones():
    from openembed.packer import VisionBufferPool
    pool = VisionBufferPool()
    a = pool.acquire((4, 8, 768))
    assert a.dtype == np.uint8 and a.shape == (4, 8, 768) and not a.any()
    a[1, :3] = 7
    view = a.reshape(2, 2, 8, 768)                       # what split_by_shard hands the trainer
    assert pool.release({"vis0_u8": view, "ids": np.zeros(3, np.int32), "meta": {}}) == 1
    b = pool.acquire((4, 8, 768))
    assert b is a and not b.any()                        # same memory, zeroed again
    assert pool.release({"x": np.ones((4, 8, 768), np.uint8)}) == 0     # not from the pool
    assert pool.acquire((2, 8, 768)) is not a            # different shape = different free list
    assert pool.stats["alloc"] == 2 and pool.stats["reuse"] == 1


def test_packer_with_pool_builds_the_same_batch_twice(tok):
    """A pooled (recycled, re-zeroed) buffer must give exactly the batch np.zeros would."""
    from openembed.packer import StepPacker, VisionBufferPool
    g = geo("it2t")
    rows = vqa_rows(tok, g, 6, seed=3)
    plain = StepPacker(g).pack(step=0, dataset_id="d", rows=rows, host_index=0, n_hosts=1).batch
    pool = VisionBufferPool()
    pk = StepPacker(g, pool=pool)
    first = pk.pack(step=0, dataset_id="d", rows=rows, host_index=0, n_hosts=1).batch

    def same(a, b):
        for k in a:
            if k != "meta":
                assert np.array_equal(np.asarray(a[k]), np.asarray(b[k])), k

    same(plain, first)
    assert pool.release(first) >= 1
    second = pk.pack(step=1, dataset_id="d", rows=rows, host_index=0, n_hosts=1).batch
    same(plain, second)
    assert pool.stats["reuse"] >= 1


def test_vision_balance_spreads_images_over_shards_and_ships_the_same_rows(tok):
    """With vision_balance the packer tries the least-loaded shard first (instead of shard 0): the same rows ship,
    the per-shard patch load is more even, and the batch contract still holds."""
    from openembed.packer import StepPacker
    g = geo("it2t")
    rows = vqa_rows(tok, g, 24, seed=5)
    plain = StepPacker(g).pack(step=0, dataset_id="d", rows=rows, host_index=0, n_hosts=1)
    bal = StepPacker(g, vision_balance=True).pack(step=0, dataset_id="d", rows=rows, host_index=0, n_hosts=1)
    assert sorted(r.q_key for r in plain.shipped) == sorted(r.q_key for r in bal.shipped)
    lp, lb = plain.batch["meta"]["counts"]["vision_patches_per_shard"], bal.batch["meta"]["counts"]["vision_patches_per_shard"]
    assert sum(lp) == sum(lb) > 0
    assert max(lb) - min(lb) <= max(lp) - min(lp)
    assert_contract(bal.batch, g)


def test_vision_pool_byte_cap_drops_the_longest_parked_arrays():
    """2026-09-26: 41.5 GiB parked after 120 steps of a host replay (up to 4 arrays per shape, 25 geometries)."""
    from openembed.packer import VisionBufferPool
    pool = VisionBufferPool(max_free=4, max_bytes=5 * 1000)
    a = [pool.acquire((1000,)) for _ in range(3)]            # shape A, 1000 bytes each
    b = [pool.acquire((2000,)) for _ in range(2)]            # shape B, 2000 bytes each
    addr = {id(x): n for n, x in (("a0", a[0]), ("a1", a[1]), ("a2", a[2]), ("b0", b[0]), ("b1", b[1]))}
    pool.release([a[0]]); pool.release([b[0]]); pool.release([a[1]])          # parked 4000, oldest first: a0 b0 a1
    assert pool.free_bytes() == 4000 and pool.stats["evicted"] == 0
    pool.release([b[1]])                                                       # 6000 > 5000: a0 goes
    assert pool.free_bytes() == 5000 and pool.stats["evicted"] == 1
    pool.release([a[2]])                                                       # 6000 > 5000: b0 goes (now oldest)
    assert pool.free_bytes() == 4000 and pool.stats["evicted"] == 2
    parked = pool.parked()
    assert sorted(len(v) for v in parked.values()) == [1, 2] and sum(map(sum, parked.values())) == 4000
    got = pool.acquire((1000,))                                                # the most recently parked of shape A
    assert addr[id(got)] == "a2" and not got.any() and pool.free_bytes() == 3000
    assert VisionBufferPool().max_bytes is None                                # no cap unless asked for



def test_vision_pool_mmap_mode_hands_out_zeroed_writable_arrays_and_parks_nothing():
    from openembed.packer import VisionBufferPool
    pool = VisionBufferPool(mode="mmap")
    a = pool.acquire((7, 5, 768))
    assert a.shape == (7, 5, 768) and a.dtype == np.uint8 and a.flags.writeable and not a.any()
    a[3, 2] = 9
    b = pool.acquire((7, 5, 768))
    assert not b.any() and a[3, 2, 0] == 9                   # a fresh mapping every time
    assert pool.release({"pixels": a, "view": a[:2]}) == 0 and pool.free_bytes() == 0 and pool.parked() == {}
    assert pool.acquire((0, 5, 768)).shape == (0, 5, 768)
    assert np.array_equal(np.ascontiguousarray(b), np.zeros((7, 5, 768), np.uint8))
    with pytest.raises(ValueError):
        VisionBufferPool(mode="other")


def test_packer_builds_the_same_batch_with_the_mmap_pool(tok):
    """A mapped buffer (fresh zero pages) must give exactly the batch np.zeros would, every time."""
    from openembed.packer import StepPacker, VisionBufferPool
    g = geo("it2t")
    rows = vqa_rows(tok, g, 6, seed=3)
    plain = StepPacker(g).pack(step=0, dataset_id="d", rows=rows, host_index=0, n_hosts=1).batch
    pool = VisionBufferPool(mode="mmap")
    pk = StepPacker(g, pool=pool)
    for step in range(3):
        got = pk.pack(step=step, dataset_id="d", rows=rows, host_index=0, n_hosts=1).batch
        for k in plain:
            if k != "meta":
                assert np.array_equal(np.asarray(plain[k]), np.asarray(got[k])), k
        assert pool.release(got) == 0
    assert pool.stats["mapped"] >= 3 and pool.free_bytes() == 0


def test_vision_pool_mmap_populate_still_hands_out_zeros(monkeypatch):
    from openembed.packer import VisionBufferPool
    monkeypatch.setenv("OPENEMBED_VISION_POPULATE", "1")
    monkeypatch.setenv("OPENEMBED_VISION_THP", "0")
    pool = VisionBufferPool(mode="mmap")
    assert pool.populate and not pool.huge_pages
    a = pool.acquire((5, 300, 768))
    assert a.flags.writeable and not a.any()
    a[:] = 3
    assert not pool.acquire((5, 300, 768)).any()


def test_max_rows_caps_a_step_and_keeps_the_static_shapes(tok):
    g = geo(rows=16)
    rows = vqa_rows(tok, g, 20, decode=False)
    full = PK.StepPacker(g).pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    assert len(full.shipped) == 16 and "rows_cap" not in full.batch["meta"]["counts"]
    packer = PK.StepPacker(g, max_rows=4)
    res = packer.pack(step=0, dataset_id="mmeb/OK-VQA", rows=rows)
    assert len(res.shipped) == 4 and len(res.carried) == 16 and not res.dropped
    assert_contract(res.batch, g)
    c = res.batch["meta"]["counts"]
    assert c["rows_valid"] == 4 == int(res.batch["row_valid"].sum()) and c["rows_cap"] == 4
    assert c["fill_rows"] == 4 / 16                                   # fill is measured against the static capacity
    assert {k: v.shape for k, v in res.batch.items() if k != "meta"} == \
        {k: v.shape for k, v in full.batch.items() if k != "meta"}      # the same program runs both
    # carried rows go first, in order, and everything ships: 20 rows = 5 steps of 4
    pending, n_carry, shipped, steps = res.carried, len(res.carried), list(res.shipped), 1
    while pending:
        r = packer.pack(step=steps, dataset_id="mmeb/OK-VQA", rows=pending, n_carry=n_carry)
        assert r.shipped == pending[:4] and not r.dropped
        shipped += r.shipped
        pending, n_carry, steps = r.carried, len(r.carried), steps + 1
    assert steps == 5 and [x.src for x in shipped] == [x.src for x in full.shipped + full.carried]
    # a cap above the geometry's rows is the geometry's rows; a bad cap is refused
    assert PK.StepPacker(g, max_rows=64).max_rows == 16 and PK.StepPacker(g).max_rows == 16
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError):
            PK.StepPacker(g, max_rows=bad)
