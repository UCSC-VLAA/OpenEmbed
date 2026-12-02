"""TPU gates for the Qwen3.5-2B training path (run on ONE TPU host; single-host isolation env).

Subcommands (each writes a JSON report; all compute under ``jax_default_matmul_precision="float32"``):
  gvis-build   real MMEB-train image documents (adapters -> SampleProcessor) -> npz (host CPU; no TPU)
  gvis         G-vis (informational: training uses the bf16 tower): bf16 vs float32 vision tower on those
               documents: per-token cos of the merged features and
               ``<embedding>`` cos of WeMM-Embedding-2B (float32 LLM fed either feature set; production bf16 LLM
               reported too); functional tower == legacy module (float32) on a subset
  g3a          TPU float32 forward vs HF reference ``<embedding>`` (stage-3 parity dumps), + bf16 production
  packing      packing invariance of the TRAIN forward (text, image, GDN chunk-boundary and mixed bins)
  lora-zero    LoRA B=0 train forward == base forward (exact)
Gate thresholds are in GATES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GATES = {"gvis_token_cos": 0.999, "gvis_emb_cos": 0.9999, "g3a_emb_cos": 0.9999, "packing_cos": 0.9999}


def _json_dump(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(tmp, path)


def set_precision_flag():
    import jax
    jax.config.update("jax_default_matmul_precision", "float32")
    assert jax.config.jax_default_matmul_precision == "float32"
    return jax


# ======================================================================================================================
# gvis-build (CPU)
# ======================================================================================================================
GVIS_DATASETS = (  # (dataset, n records, image budget tokens, which doc holds the image)
    ("mmeb/DocVQA", 14, 1280, "query"),
    ("mmeb/InfographicsVQA", 14, 1280, "query"),
    ("mmeb/ChartQA", 14, 1280, "query"),
    ("mmeb/MSCOCO_t2i", 8, 1024, "positive"),
    ("mmeb/VisualNews_t2i", 8, 1024, "positive"),
    ("mmeb/OK-VQA", 6, 1024, "query"),
)


def cmd_gvis_build(a):
    from openembed import adapters as A
    from openembed import prompt_format as pf
    from openembed.processor import DocLimits, RowRejected, SampleProcessor
    from openembed.registry import load_registry, parse_source
    from openembed.tools import tfrecord_peek as tp

    specs, instructions = load_registry(os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    by_name = {s.name: s for s in specs}
    tok = pf.load_tokenizer()
    docs = []
    report = {"datasets": {}}
    for name, n_want, budget, side in GVIS_DATASETS:
        if name not in by_name:
            report["datasets"][name] = "not in registry"
            continue
        spec = by_name[name]
        import dataclasses as _dc
        lim_fields = {f.name for f in _dc.fields(DocLimits)}
        extra = ({"max_image_patches": 4 * budget} if "max_image_patches" in lim_fields
                 else {"patches_per_shard": 4 * 16384})               # contract v2 / v1 of the processor
        lim = DocLimits(bin_len=8192, max_text_tokens=1024, image_max_tokens=budget, image_min_tokens=64, **extra)
        proc = SampleProcessor({name: spec}, instructions, tok, limits={name: lim})
        uri_glob, filters = parse_source(spec.sources[0])
        uri = tp.resolve_uri(uri_glob)
        got, rej = 0, {}
        seen = set()
        for rec in A.iter_adapted(spec, uri, instructions=instructions, source_filters=filters or None,
                                  limit=n_want * 6):
            try:
                row = proc.process(spec, rec)
            except RowRejected as e:
                rej[e.reason] = rej.get(e.reason, 0) + 1
                continue
            doc = row.query if side == "query" else row.positive
            if not doc.image_slots:
                continue
            key = doc.image_slots[0]
            if key in seen:
                continue
            seen.add(key)
            im = row.images[key]
            docs.append(dict(dataset=name, budget=budget, side=side, ids=doc.ids, positions=doc.positions,
                             grid=np.asarray(im.grid, np.int32), u8=im.patches, record_key=row.record_key))
            got += 1
            if got >= n_want:
                break
        report["datasets"][name] = {"docs": got, "rejected": rej, "uri": uri, "budget": budget}
        print(f"[gvis-build] {name}: {got} docs from {uri}", flush=True)
    out = {"n_docs": np.asarray(len(docs))}
    for i, d in enumerate(docs):
        for k in ("ids", "positions", "grid", "u8"):
            out[f"{i}/{k}"] = d[k]
    out["meta_json"] = json.dumps([{k: (int(v) if k == "record_key" else v) for k, v in d.items()
                                    if k in ("dataset", "budget", "side", "record_key")} for d in docs])
    np.savez(a.out, **out)
    report["n_docs"] = len(docs)
    report["tokens_per_image"] = [int(d["u8"].shape[0] // 4) for d in docs]
    _json_dump(report, a.out + ".json")
    print(json.dumps({k: v for k, v in report.items() if k != "tokens_per_image"}, indent=1))


# ======================================================================================================================
# shared TPU helpers
# ======================================================================================================================
def load_model(params_path, config_path):
    import jax
    from convert_qwen35_hf_to_flax import load_params
    from models.configuration_qwen3_5 import Qwen35Config

    cfg = Qwen35Config.from_json_file(config_path)
    params = load_params(params_path)
    return cfg, params


def to_device_tree(tree, dtype=None):
    import jax
    import jax.numpy as jnp

    def one(x):
        x = np.asarray(x)
        if dtype is not None and (x.dtype.kind == "f" or x.dtype.name == "bfloat16"):
            return jnp.asarray(x.astype(np.float32) if dtype == "float32" else x, dtype=dtype)
        return jnp.asarray(x)
    return jax.tree_util.tree_map(one, tree)


def cos_rows(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-300)


def _bucket(n, sizes):
    for s in sizes:
        if n <= s:
            return s
    raise ValueError(n)


# ======================================================================================================================
# gvis (TPU)
# ======================================================================================================================
def cmd_gvis(a):
    jax = set_precision_flag()
    import jax.numpy as jnp

    from models.modeling_qwen3_5 import FlaxQwen35ForEmbedding, FlaxQwen35ModelModule, build_vision_inputs
    from openembed import model_tpu as MT
    from openembed.pixels import normalize_patches_np

    t_all = time.time()
    cfg, params_np = load_model(a.params, a.config)
    vc = cfg.vision_config
    p32 = to_device_tree(params_np, jnp.float32)
    p16 = to_device_tree(params_np)                     # stored dtypes (WeMM: all bf16)
    data = np.load(a.inputs)
    meta = json.loads(str(data["meta_json"]))
    n_docs = int(data["n_docs"])
    sizes = (1024, 2048, 4096, 5120)
    len_buckets = (384, 768, 1152, 1408, 2048)
    cache = {}

    def slot(u8, grid, size):
        aux = MT._grid_aux(grid, vc, cache)
        n = u8.shape[0]
        bk = {"u8": np.zeros((1, size, 768), np.uint8), "npatch": np.asarray([n], np.int32),
              "pos_idx": np.zeros((1, size, 4), np.int32), "pos_w": np.zeros((1, size, 4), np.float32),
              "rc": np.zeros((1, size, 2), np.int32)}
        bk["u8"][0, :n] = u8
        bk["pos_idx"][0, :n] = aux["pos_idx"]
        bk["pos_w"][0, :n] = aux["pos_w"]
        bk["rc"][0, :n] = aux["rc"]
        return {k: jnp.asarray(v) for k, v in bk.items()}

    @jax.jit
    def vis_f32(vp, bk):
        return MT.vision_features_for_shard(vp, [bk], vision_config=vc, precision="f32", group=1, skip_empty=False)

    @jax.jit
    def vis_bf16(vp, bk):
        return MT.vision_features_for_shard(vp, [bk], vision_config=vc, precision="bf16", group=1, skip_empty=False)

    emb_mod32 = FlaxQwen35ForEmbedding(cfg, dtype=jnp.float32)
    emb_mod16 = FlaxQwen35ForEmbedding(cfg.replace(text=dict(attention_impl="xla_sdpa", gdn_chunk_size=32)),
                                       dtype=jnp.bfloat16)

    @jax.jit
    def llm32(prm, ids, am, pos, feats):
        return emb_mod32.apply({"params": prm}, ids, am, pos, image_embeds=feats)["embeddings"]

    @jax.jit
    def llm16(prm, ids, am, pos, feats):
        return emb_mod16.apply({"params": prm}, ids, am, pos, image_embeds=feats)["embeddings"]

    legacy_mod = FlaxQwen35ModelModule(cfg, dtype=jnp.float32)

    def legacy_vis(u8, grid):
        vi = {k: jnp.asarray(v) for k, v in build_vision_inputs([grid], vc, dtype=np.float32).items()}
        pix = jnp.asarray(normalize_patches_np(u8))
        return np.asarray(jax.jit(lambda prm, pv, v: legacy_mod.apply({"params": prm}, pv, v,
                                                                      method=FlaxQwen35ModelModule.encode_vision))(
            p32, pix, vi))

    rows = []
    worst = {"token_cos": 1.0, "emb_cos_vis16": 1.0, "emb_cos_prod": 1.0}
    n_legacy = 0
    dump = {}
    for i in range(n_docs):
        t0 = time.time()
        ids = data[f"{i}/ids"].astype(np.int32)
        pos = data[f"{i}/positions"].astype(np.int32)
        grid = tuple(int(x) for x in data[f"{i}/grid"])
        u8 = data[f"{i}/u8"]
        n_p = u8.shape[0]
        n_tok = n_p // 4
        size = _bucket(n_p, sizes)
        bk = slot(u8, grid, size)
        f32 = np.asarray(vis_f32(p32["visual"], bk))[:n_tok]
        f16 = np.asarray(vis_bf16(p16["visual"], bk))[:n_tok].astype(np.float32)
        tc = cos_rows(f16, f32)
        rel = float(np.max(np.abs(f16.astype(np.float64) - f32)) / np.max(np.abs(f32)))
        Lb = _bucket(ids.shape[0], len_buckets)
        ids_p = np.full((1, Lb), 248044, np.int32)
        am = np.zeros((1, Lb), np.int32)
        pos_p = np.zeros((3, 1, Lb), np.int32)
        ids_p[0, :ids.shape[0]] = ids
        am[0, :ids.shape[0]] = 1
        pos_p[:, 0, :ids.shape[0]] = pos
        e32 = np.asarray(llm32(p32, jnp.asarray(ids_p), jnp.asarray(am), jnp.asarray(pos_p), jnp.asarray(f32)))[0]
        e_v16 = np.asarray(llm32(p32, jnp.asarray(ids_p), jnp.asarray(am), jnp.asarray(pos_p), jnp.asarray(f16)))[0]
        e_prod = np.asarray(llm16(p16, jnp.asarray(ids_p), jnp.asarray(am), jnp.asarray(pos_p),
                                  jnp.asarray(f16, jnp.bfloat16)))[0]
        if a.dump:
            dump[f"{i}/f32/merger"] = f32.astype(np.float32)
            dump[f"{i}/bf16/merger"] = f16.astype(np.float32)
            dump[f"{i}/f32/emb"] = e32.astype(np.float32)             # f32 LLM fed f32 features
            dump[f"{i}/vis16_llm32/emb"] = e_v16.astype(np.float32)   # f32 LLM fed bf16 features
            dump[f"{i}/bf16/emb"] = e_prod.astype(np.float32)         # bf16 LLM fed bf16 features (production)
        rec = dict(i=i, **meta[i], n_tokens_image=n_tok, doc_len=int(ids.shape[0]), grid=list(grid), bucket=size,
                   token_cos_min=float(tc.min()), token_cos_mean=float(tc.mean()), feat_rel_max=rel,
                   emb_cos_vis16=float(cos_rows(e_v16[None], e32[None])[0]),
                   emb_cos_prod=float(cos_rows(e_prod[None], e32[None])[0]))
        if n_legacy < a.legacy_checks:
            fl = legacy_vis(u8, grid)
            rec["functional_vs_legacy_f32_rel"] = float(np.max(np.abs(fl - f32)) / np.max(np.abs(fl)))
            rec["functional_vs_legacy_f32_cos_min"] = float(cos_rows(fl, f32).min())
            n_legacy += 1
        rec["seconds"] = round(time.time() - t0, 1)
        rows.append(rec)
        worst["token_cos"] = min(worst["token_cos"], rec["token_cos_min"])
        worst["emb_cos_vis16"] = min(worst["emb_cos_vis16"], rec["emb_cos_vis16"])
        worst["emb_cos_prod"] = min(worst["emb_cos_prod"], rec["emb_cos_prod"])
        print(f"[gvis] {i} {rec['dataset']} tok={n_tok} tokcos_min={rec['token_cos_min']:.6f} "
              f"emb_vis16={rec['emb_cos_vis16']:.8f} emb_prod={rec['emb_cos_prod']:.8f} "
              f"{rec['seconds']}s", flush=True)
        _json_dump(dict(partial=True, rows=rows, worst=worst), a.out)
    by_ds = {}
    for r in rows:
        d = by_ds.setdefault(r["dataset"], dict(n=0, token_cos_min=1.0, emb_cos_vis16_min=1.0, emb_cos_prod_min=1.0))
        d["n"] += 1
        d["token_cos_min"] = min(d["token_cos_min"], r["token_cos_min"])
        d["emb_cos_vis16_min"] = min(d["emb_cos_vis16_min"], r["emb_cos_vis16"])
        d["emb_cos_prod_min"] = min(d["emb_cos_prod_min"], r["emb_cos_prod"])
    passed = bool(worst["token_cos"] >= GATES["gvis_token_cos"] and worst["emb_cos_vis16"] >= GATES["gvis_emb_cos"])
    rep = dict(gate="G-vis", thresholds={k: GATES[k] for k in ("gvis_token_cos", "gvis_emb_cos")}, passed=passed,
               n_docs=len(rows), worst=worst, by_dataset=by_ds, rows=rows, seconds=round(time.time() - t_all, 1),
               jax=jax.__version__, matmul_precision=jax.config.jax_default_matmul_precision,
               devices=[str(d) for d in jax.local_devices()])
    _json_dump(rep, a.out)
    if a.dump:
        dump["platform"] = np.asarray(str(jax.devices()[0]))
        np.savez(a.dump, **dump)
    print(json.dumps({k: v for k, v in rep.items() if k != "rows"}, indent=1))
    print("GVIS_PASS" if passed else "GVIS_FAIL", "(informational: training uses the bf16 vision tower)")


# ======================================================================================================================
# shared: documents -> batch contract (no rows) -> TRAIN forward
# ======================================================================================================================
class DocSpec:
    def __init__(self, ids, positions, image=None):
        self.ids = np.asarray(ids, np.int32)
        self.positions = np.asarray(positions, np.int32)
        self.image = image                       # (u8 [N, 768], grid) or None


def docs_batch(placements, *, n_bins, bin_len, n_shards, vision_buckets=(), max_docs=None):
    """placements: list of (DocSpec, bin, start). Returns (batch contract v2 dict with these documents and no rows,
    Geometry). Document slots / vision slots are taken in each shard's region in placement order; an image goes to the
    smallest bucket that holds it."""
    from openembed.geometry import Geometry

    B, L, S = n_bins, bin_len, n_shards
    bps = B // S
    D = max_docs or (len(placements) + (-len(placements) % S))
    D += -D % S
    Dps = D // S
    g = Geometry(geometry_id="it2t" if vision_buckets else "t2t", rows=S, cols=S, n_bins=B, bin_len=L, max_docs=D,
                 vision_buckets=tuple(vision_buckets), image_max_tokens=1280 if vision_buckets else 1024, n_shards=S)
    out = {"input_ids": np.full((B, L), 248044, np.int32), "segment_ids": np.zeros((B, L), np.int32),
           "position_ids": np.zeros((3, B, L), np.int32), "vision_token_index": np.full((B, L), -1, np.int32),
           "doc_emb_pos": np.full((D,), -1, np.int32), "doc_valid": np.zeros((D,), bool),
           "doc_bin": np.full((D,), -1, np.int32), "doc_start": np.full((D,), -1, np.int32),
           "doc_len": np.zeros((D,), np.int32), "doc_role": np.full((D,), -1, np.int8),
           "row_valid": np.zeros((S,), bool), "q_doc": np.zeros((S,), np.int32), "pos_cid": np.full((S,), -1, np.int32),
           "q_key": np.zeros((S, 2), np.int32), "c_doc": np.zeros((S,), np.int32), "c_valid": np.zeros((S,), bool),
           "c_key": np.zeros((S, 2), np.int32), "c_is_explicit": np.zeros((S,), bool),
           "c_owner": np.full((S,), -1, np.int32), "c_is_label_pool": np.zeros((S,), bool)}
    for k, (P_k, N_k) in enumerate(vision_buckets):
        out[f"vis{k}_patches_u8"] = np.zeros((N_k, P_k, 768), np.uint8)
        out[f"vis{k}_grid_thw"] = np.zeros((N_k, 3), np.int32)
        out[f"vis{k}_valid"] = np.zeros((N_k,), bool)
    d_used = [0] * S
    v_used = [[0] * S for _ in vision_buckets]
    F = g.vision_rows_per_shard if vision_buckets else 0
    row_off = g.bucket_row_offsets if vision_buckets else ()
    doc_slots = []
    for doc, b, start in placements:
        s = b // bps
        n = doc.ids.shape[0]
        assert start + n <= L and d_used[s] < Dps
        d = s * Dps + d_used[s]
        d_used[s] += 1
        doc_slots.append(d)
        out["input_ids"][b, start:start + n] = doc.ids
        out["segment_ids"][b, start:start + n] = d + 1
        out["position_ids"][:, b, start:start + n] = doc.positions
        out["doc_emb_pos"][d] = b * L + start + n - 1
        out["doc_valid"][d] = True
        out["doc_bin"][d], out["doc_start"][d], out["doc_len"][d], out["doc_role"][d] = b, start, n, 0
        if doc.image is not None:
            u8, grid = doc.image
            npat = u8.shape[0]
            k = next(i for i, (P_k, _) in enumerate(vision_buckets) if P_k >= npat)
            P_k, N_k = vision_buckets[k]
            jl = v_used[k][s]
            assert jl < N_k // S
            v_used[k][s] += 1
            j = s * (N_k // S) + jl
            out[f"vis{k}_patches_u8"][j, :npat] = u8
            out[f"vis{k}_grid_thw"][j] = grid
            out[f"vis{k}_valid"][j] = True
            pads = np.flatnonzero(doc.ids == 248056)
            assert pads.shape[0] == npat // 4
            out["vision_token_index"][b, start + pads] = s * F + row_off[k] + jl * (P_k // 4) + np.arange(npat // 4)
    return out, g, doc_slots


def make_factory(cfg, *, dtype, attention_impl="xla_sdpa", vision_precision="bf16", lora_rank=64):
    import jax.numpy as jnp
    from openembed import model_tpu as MT
    from openembed import state as ST
    from openembed import train_step as TS
    from openembed.losses import LossConfig
    mc = MT.TrainModelConfig(attention_impl=attention_impl, gdn_chunk_size=32, lora_rank=lora_rank,
                             lora_alpha=float(max(lora_rank, 1)), vision_precision=vision_precision, vision_group=4)
    qcfg = MT.training_qwen35_config(cfg, mc)
    ocfg = ST.OptimConfig(total_steps=10)
    return TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=LossConfig(), ocfg=ocfg, tx=ST.make_optimizer(ocfg),
                          mesh=TS.make_mesh(), compute_dtype=dtype), qcfg


def frozen_for(params_np, qcfg, mesh, dtype):
    import jax.numpy as jnp
    from openembed import model_tpu as MT
    from openembed import train_step as TS

    def cast(x):
        x = np.asarray(x)
        return x.astype(np.float32) if dtype == "float32" and (x.dtype.kind == "f" or x.dtype.name == "bfloat16") else x
    import jax
    p = jax.tree_util.tree_map(cast, params_np)
    llm = MT.stack_superblocks({k: v for k, v in p.items() if k != "visual"}, qcfg.text_config)
    return TS.replicate_tree({"llm": llm, "visual": p["visual"]}, mesh)


def train_forward_embeddings(factory, qcfg, frozen, batch, geo, lora=None):
    """TRAIN forward (sharded, per-chip vision + LLM + readout) -> {doc slot: float32 embedding}, all-<embedding> ok."""
    from openembed import model_tpu as MT
    from openembed import train_step as TS
    arrays, _ = MT.prepare_host_batch(batch, geo, vision_config=qcfg.vision_config)
    dev = TS.put_host_batch(arrays, factory.mesh)
    fn = factory.forward(TS.host_batch_signature(arrays), arrays.keys(), with_lora=lora is not None)
    emb, ok = fn(frozen, lora, dev)
    emb = np.asarray(emb)
    return {int(d): emb[int(d)] for d in np.flatnonzero(batch["doc_valid"])}, bool(np.asarray(ok))


def u8_from_pixel_values(pv):
    """HF pixel_values [N, 3*2*16*16] (float32, temporal copy) -> uint8 patches [N, 768]; verified exact."""
    from openembed.pixels import normalize_patches_np
    x = np.asarray(pv, np.float32).reshape(-1, 3, 2, 16, 16)[:, :, 0]
    u8 = np.clip(np.rint(x * 127.5 + 127.5), 0, 255).astype(np.uint8).reshape(-1, 768)
    if not np.array_equal(normalize_patches_np(u8), np.asarray(pv, np.float32)):
        raise ValueError("pixel_values are not an exact uint8 normalization")
    return u8


# ======================================================================================================================
# g3a (TPU)
# ======================================================================================================================
def cmd_g3a(a):
    jax = set_precision_flag()
    import jax.numpy as jnp
    from models.modeling_qwen3_5 import FlaxQwen35ForEmbedding, build_vision_inputs
    from models.qwen35_positions import hf_position_ids
    from openembed import model_tpu as MT

    t_all = time.time()
    cfg, params_np = load_model(a.params, a.config)
    inp = np.load(a.inputs)
    hf = np.load(a.hf)
    meta = json.loads(str(inp["meta_json"]))
    cases = meta["cases"]
    p32 = to_device_tree(params_np, jnp.float32)
    mod = FlaxQwen35ForEmbedding(cfg, dtype=jnp.float32)
    vc = cfg.vision_config
    ids_kw = dict(spatial_merge_size=vc.spatial_merge_size, image_token_id=cfg.image_token_id,
                  video_token_id=cfg.video_token_id, vision_start_token_id=cfg.vision_start_token_id)
    rows = []
    docs = []          # (DocSpec, hf embedding, case, row)
    for case in cases:
        ids = inp[f"{case}/input_ids"].astype(np.int32)
        am = inp[f"{case}/attention_mask"].astype(np.int32)
        has_img = f"{case}/pixel_values" in inp.files
        grid = inp[f"{case}/image_grid_thw"] if has_img else None
        pos = hf_position_ids(ids, am, grid, None, **ids_kw)
        kw = {}
        if has_img:
            vi = {k: jnp.asarray(v) for k, v in build_vision_inputs(grid, vc, dtype=np.float32).items()}
            kw = dict(pixel_values=jnp.asarray(inp[f"{case}/pixel_values"].astype(np.float32)), vision_inputs=vi)
        emb = np.asarray(mod.apply({"params": p32}, jnp.asarray(ids), jnp.asarray(am), jnp.asarray(pos), **kw)["embeddings"])
        ref = hf[f"{case}/wemm_embedding"]
        cos = cos_rows(emb, ref)
        for r in range(ids.shape[0]):
            rows.append(dict(case=case, row=r, image=bool(has_img), cos_f32_unpacked=float(cos[r])))
        # documents for the train-forward (packed) check
        pv = inp[f"{case}/pixel_values"] if has_img else None
        patch_off = 0
        img_i = 0
        for r in range(ids.shape[0]):
            n = int(am[r].sum())
            d_ids = ids[r, :n]
            d_pos = pos[:, r, :n] - pos[:, r, :n].min()           # per-document positions start at 0
            image = None
            if has_img and (d_ids == cfg.image_token_id).any():
                g = tuple(int(x) for x in grid[img_i])
                npat = g[0] * g[1] * g[2]
                image = (u8_from_pixel_values(pv[patch_off:patch_off + npat]), g)
                patch_off += npat
                img_i += 1
            docs.append((DocSpec(d_ids, d_pos, image), ref[r], case, r))
        print(f"[g3a] {case}: min cos f32 unpacked {cos.min():.10f}", flush=True)
    # train forward: all docs packed in bins (4 shards), bf16 production and float32
    L = 1024
    placements = []
    bins_used = [0] * 64
    for k, (doc, _, _, _) in enumerate(docs):
        n = doc.ids.shape[0]
        b = next(i for i in range(64) if bins_used[i] + n <= L)
        placements.append((doc, b, bins_used[b]))
        bins_used[b] += n
    n_bins = max(i for i in range(64) if bins_used[i]) + 1
    n_bins += -n_bins % 4
    batch, geo, slots = docs_batch(placements, n_bins=n_bins, bin_len=L, n_shards=4,
                                   vision_buckets=((1024, 32), (2048, 32), (4096, 16)), max_docs=len(placements) * 4)
    res = {}
    for label, dtype, vprec in (("f32_train_forward", jnp.float32, "f32"), ("bf16_production", jnp.bfloat16, "bf16"),
                                ("bf16_llm_f32_vision", jnp.bfloat16, "f32")):
        factory, qcfg = make_factory(cfg, dtype=dtype, vision_precision=vprec, lora_rank=0)
        frozen = frozen_for(params_np, qcfg, factory.mesh, "float32" if dtype == jnp.float32 else "keep")
        embs, ok = train_forward_embeddings(factory, qcfg, frozen, batch, geo)
        cs = [float(cos_rows(embs[slots[k]][None], docs[k][1][None])[0]) for k in range(len(docs))]
        res[label] = dict(min_cos=min(cs), mean_cos=float(np.mean(cs)), all_embedding_tokens=ok,
                          min_cos_text=min(c for c, d in zip(cs, docs) if d[0].image is None),
                          min_cos_image=min((c for c, d in zip(cs, docs) if d[0].image is not None), default=None),
                          per_doc=cs)
        print(f"[g3a] {label}: min cos {min(cs):.10f} (text {res[label]['min_cos_text']:.10f}, image "
              f"{res[label]['min_cos_image']})", flush=True)
    min_unpacked = min(r["cos_f32_unpacked"] for r in rows)
    passed = bool(min_unpacked >= GATES["g3a_emb_cos"] and res["f32_train_forward"]["min_cos"] >= GATES["g3a_emb_cos"])
    rep = dict(gate="G3a", threshold=GATES["g3a_emb_cos"], passed=passed, n_inputs=len(rows),
               min_cos_f32_unpacked=min_unpacked, train_forward=res, rows=rows, seconds=round(time.time() - t_all, 1),
               matmul_precision=jax.config.jax_default_matmul_precision)
    _json_dump(rep, a.out)
    print(json.dumps({k: v for k, v in rep.items() if k not in ("rows",)}, indent=1, default=str)[:3000])
    print("G3A_PASS" if passed else "G3A_FAIL")


# ======================================================================================================================
# packing invariance + LoRA zero-init (TPU)
# ======================================================================================================================
def _text_doc(rng, n):
    ids = np.concatenate([[248045, 846, 198], rng.integers(1000, 150000, n - 5), [248046, 248077]]).astype(np.int32)
    return DocSpec(ids, np.broadcast_to(np.arange(n, dtype=np.int32)[None], (3, n)).copy())


def _image_doc(rng, grid, n_text):
    from models.qwen35_positions import get_rope_index
    nt = grid[1] * grid[2] // 4
    ids = np.concatenate([[248045, 846, 248053], np.full(nt, 248056), [248054], rng.integers(1000, 150000, n_text),
                          [248046, 248077]]).astype(np.int32)
    pos, _ = get_rope_index(ids[None].astype(np.int64), image_grid_thw=np.asarray([grid], np.int64))
    u8 = rng.integers(0, 256, (4 * nt, 768), dtype=np.uint8)
    return DocSpec(ids, pos[:, 0, :].astype(np.int32), (u8, tuple(grid)))


def cmd_packing(a):
    jax = set_precision_flag()
    import jax.numpy as jnp
    from openembed import model_tpu as MT
    from openembed import lora as LO
    from openembed import train_step as TS

    t_all = time.time()
    cfg, params_np = load_model(a.params, a.config)
    rng = np.random.default_rng(7)
    L, S, NB = 2048, 4, 8
    # documents: GDN chunk (C=32) boundary lengths and offsets, long text, image docs
    lens = [31, 32, 33, 63, 64, 65, 100, 257, 700]
    docs = [_text_doc(rng, n) for n in lens]
    docs += [_image_doc(rng, (1, 16, 16), 20), _image_doc(rng, (1, 32, 24), 7), _image_doc(rng, (1, 8, 40), 33)]
    kinds = ["text"] * len(lens) + ["image"] * 3
    # packed layout: shard-local bins, documents back to back with offsets hitting 1 / 31 / 32 / 33 mod 32
    placements, fill = [], [0] * NB
    order = [0, 5, 9, 1, 2, 10, 3, 6, 4, 11, 7, 8]
    for k in order:
        n = docs[k].ids.shape[0]
        b = next(i for i in range(NB) if fill[i] + n <= L)
        placements.append((docs[k], b, fill[b]))
        fill[b] += n
    VB = ((1024, 16), (2048, 8))
    batch_packed, geo, slots = docs_batch(placements, n_bins=NB, bin_len=L, n_shards=S, vision_buckets=VB,
                                          max_docs=len(placements) * S)
    res = {}
    for label, dtype, vprec in (("f32", jnp.float32, "f32"), ("bf16_production", jnp.bfloat16, "bf16")):
        factory, qcfg = make_factory(cfg, dtype=dtype, vision_precision=vprec, lora_rank=64)
        frozen = frozen_for(params_np, qcfg, factory.mesh, "float32" if dtype == jnp.float32 else "keep")
        lora0 = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(0), scan_layers=True)
        lora_rep = TS.replicate_tree(jax.tree_util.tree_map(np.asarray, lora0), factory.mesh)
        packed, ok = train_forward_embeddings(factory, qcfg, frozen, batch_packed, geo, lora=lora_rep)
        cs, starts = [], []
        for j, (doc, b, start) in enumerate(placements):
            alone, geo_a, slot_a = docs_batch([(doc, 0, 0)], n_bins=NB, bin_len=L, n_shards=S, vision_buckets=VB,
                                              max_docs=len(placements) * S)
            e_alone, _ = train_forward_embeddings(factory, qcfg, frozen, alone, geo_a, lora=lora_rep)
            c = float(cos_rows(packed[slots[j]][None], e_alone[slot_a[0]][None])[0])
            cs.append(c)
            starts.append(dict(doc=order[j], kind=kinds[order[j]], len=int(doc.ids.shape[0]), bin=b, start=start,
                               start_mod32=start % 32, cos=c))
        # LoRA zero-init: B = 0 adapters vs the rank-0 model on the same packed batch
        factory0, qcfg0 = make_factory(cfg, dtype=dtype, vision_precision=vprec, lora_rank=0)
        base, _ = train_forward_embeddings(factory0, qcfg0, frozen, batch_packed, geo)
        zero_diff = max(float(np.max(np.abs(packed[j] - base[j]))) for j in packed)
        res[label] = dict(min_cos=min(cs), all_embedding_tokens=ok, docs=starts, lora_zero_init_max_abs_diff=zero_diff)
        print(f"[packing] {label}: min cos {min(cs):.10f}; LoRA B=0 vs base max |diff| {zero_diff:.3e}", flush=True)
    passed = bool(res["f32"]["min_cos"] >= GATES["packing_cos"])
    lora_zero_exact = bool(res["f32"]["lora_zero_init_max_abs_diff"] == 0.0 and
                           res["bf16_production"]["lora_zero_init_max_abs_diff"] == 0.0)
    rep = dict(gate="packing invariance + LoRA zero-init", threshold=GATES["packing_cos"], passed=passed,
               lora_zero_init_exact=lora_zero_exact, results=res, seconds=round(time.time() - t_all, 1))
    _json_dump(rep, a.out)
    print(json.dumps(rep, indent=1, default=str)[:4000])
    print("PACKING_PASS" if passed else "PACKING_FAIL", "LORA_ZERO_EXACT" if lora_zero_exact else "LORA_ZERO_NOT_EXACT")


def cmd_dtype_regress(a):
    jax = set_precision_flag()
    import jax.numpy as jnp
    import optax
    tx = optax.adam(1e-5)

    @jax.jit
    def one(w, g):
        u, _ = tx.update(g, tx.init(w), w)
        return optax.apply_updates(w, u)
    w32 = one(jnp.asarray(0.01, jnp.float32), jnp.asarray(1.0, jnp.float32))
    w16 = one(jnp.asarray(0.01, jnp.bfloat16), jnp.asarray(1.0, jnp.bfloat16))
    rep = dict(device=str(jax.devices()[0]), f32_before=0.01, f32_after=float(w32), f32_changed=bool(float(w32) != np.float32(0.01)),
               bf16_after=float(w16), bf16_changed=bool(float(w16) != float(jnp.asarray(0.01, jnp.bfloat16))))
    _json_dump(rep, a.out)
    print(json.dumps(rep))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("gvis-build")
    p.add_argument("--out", required=True)
    for name in ("gvis", "g3a", "packing", "dtype-regress"):
        p = sub.add_parser(name)
        p.add_argument("--params", default="")
        p.add_argument("--config", default="")
        p.add_argument("--inputs", default="")
        p.add_argument("--hf", default="")
        p.add_argument("--out", required=True)
        p.add_argument("--legacy_checks", type=int, default=4)
        p.add_argument("--dump", default="", help="gvis: npz with per-document features and <embedding> vectors")
    a = ap.parse_args()
    {"gvis-build": cmd_gvis_build, "gvis": cmd_gvis, "g3a": cmd_g3a, "packing": cmd_packing,
     "dtype-regress": cmd_dtype_regress}[a.cmd](a)


if __name__ == "__main__":
    main()
