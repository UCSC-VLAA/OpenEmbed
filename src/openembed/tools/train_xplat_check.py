"""Cross-platform check of the TRAIN forward program: TPU vs host CPU (4 virtual devices), float32, same batches.

The packing gate found `<embedding>` deviations on TPU for documents covering row position ~688 (CPU exact). This tool
runs the production train forward (``StepFactory.forward``: sharded vision + LLM + readout, LoRA B = 0) on fixed
batches on the current platform and saves every document's float32 embedding; ``compare`` lists documents whose TPU
embedding differs from the CPU one.

  dump     [--layouts gate,t2t_dense,it2t_dense] -> npz      (CPU: run with JAX_PLATFORMS=cpu; 4 devices are forced)
  compare  --a TPU.npz --b CPU.npz --out JSON
Layouts: gate = the packing gate's packed batch (12 documents in bin 0 of 8 x 2048); t2t_dense = 8 x 2048 bins filled
with text documents (random lengths 20-900); it2t_dense = 8 x 4096 bins, each with a 1024-token image document, a
256-token image document and text documents to the end of the bin; t2t_prod / it2t_prod = the PRODUCTION per-chip shapes
(348 x 2048 / 108 x 4096 with the table's vision buckets), densely filled - on CPU only the first and last bin of every
chip are computed (re-packed at the same in-bin positions), and compare uses those documents.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

if "--cpu_devices" in sys.argv or os.environ.get("JAX_PLATFORMS") == "cpu":
    os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4").strip()

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def layouts(names):
    import tpu_train_gates as G
    out = {}
    if "gate" in names:
        rng = np.random.default_rng(7)
        lens = [31, 32, 33, 63, 64, 65, 100, 257, 700]
        docs = [G._text_doc(rng, n) for n in lens]
        docs += [G._image_doc(rng, (1, 16, 16), 20), G._image_doc(rng, (1, 32, 24), 7), G._image_doc(rng, (1, 8, 40), 33)]
        order = [0, 5, 9, 1, 2, 10, 3, 6, 4, 11, 7, 8]
        pl, p = [], 0
        for k in order:
            pl.append((docs[k], 0, p))
            p += docs[k].ids.shape[0]
        out["gate"] = G.docs_batch(pl, n_bins=8, bin_len=2048, n_shards=4, vision_buckets=((1024, 16), (2048, 8)),
                                   max_docs=len(pl) * 4) + (pl,)
    if "t2t_dense" in names:
        rng = np.random.default_rng(11)
        pl = []
        for b in range(8):
            p = 0
            while p < 2048 - 8:
                n = int(min(rng.integers(20, 900), 2048 - p))
                pl.append((G._text_doc(rng, n), b, p))
                p += n
        out["t2t_dense"] = G.docs_batch(pl, n_bins=8, bin_len=2048, n_shards=4, max_docs=4 * len(pl)) + (pl,)
    if "it2t_dense" in names:
        rng = np.random.default_rng(13)
        pl = []
        for b in range(8):
            big = G._image_doc(rng, (1, 64, 64), 20)
            small = G._image_doc(rng, (1, 32, 32), 20)
            pl += [(big, b, 0), (small, b, big.ids.shape[0])]
            p = big.ids.shape[0] + small.ids.shape[0]
            while p < 4096 - 8:
                n = int(min(rng.integers(20, 900), 4096 - p))
                pl.append((G._text_doc(rng, n), b, p))
                p += n
        out["it2t_dense"] = G.docs_batch(pl, n_bins=8, bin_len=4096, n_shards=4,
                                         vision_buckets=((1024, 8), (4096, 8)), max_docs=4 * len(pl)) + (pl,)
    for name, n_bins, L, image in (("t2t_prod", 348, 2048, False), ("it2t_prod", 108, 4096, True)):
        if name not in names:
            continue
        rng = np.random.default_rng(17 if image else 19)
        pl = []
        for b in range(n_bins):
            p = 0
            if image:
                big = G._image_doc(rng, (1, 64, 64), 20)
                small = G._image_doc(rng, (1, 32, 32), 20)
                pl += [(big, b, 0), (small, b, big.ids.shape[0])]
                p = big.ids.shape[0] + small.ids.shape[0]
            while p < L - 8:
                n = int(min(rng.integers(20, 900), L - p))
                pl.append((G._text_doc(rng, n), b, p))
                p += n
        bps = n_bins // 4
        per_shard = np.bincount([b // bps for _, b, _ in pl], minlength=4)
        vb = ((1024, 544), (2048, 512), (4096, 592)) if image else ()
        out[name] = G.docs_batch(pl, n_bins=n_bins, bin_len=L, n_shards=4, vision_buckets=vb,
                                 max_docs=4 * int(per_shard.max())) + (pl,)
    return out


PROD_LAYOUTS = ("t2t_prod", "it2t_prod")


def prod_subset(name, pl, n_bins, L):
    """CPU reference for a production-shaped layout: the first and last bin of every chip, re-packed at the SAME in-bin
    positions into a small 8-bin batch (packing invariance is exact on CPU). Returns (batch, geo, slots, doc indices)."""
    import tpu_train_gates as G
    bps = n_bins // 4
    sel = [c * bps + j for c in range(4) for j in (0, bps - 1)]
    remap = {b: i for i, b in enumerate(sel)}
    keep = [(i, (d, remap[b], st)) for i, (d, b, st) in enumerate(pl) if b in remap]
    sub = [x for _, x in keep]
    image = any(d.image is not None for d, _, _ in sub)
    vb = ((1024, 8), (4096, 8)) if image else ()
    batch, geo, slots = G.docs_batch(sub, n_bins=8, bin_len=L, n_shards=4, vision_buckets=vb, max_docs=4 * len(sub))
    return batch, geo, slots, np.asarray([i for i, _ in keep], np.int32)


def cmd_dump(a):
    import tpu_train_gates as G
    jax = G.set_precision_flag()
    import jax.numpy as jnp
    from openembed import lora as LO
    from openembed import train_step as TS

    cfg, params_np = G.load_model(a.params, a.config)
    factory, qcfg = G.make_factory(cfg, dtype=jnp.float32, vision_precision="f32", lora_rank=64)
    frozen = G.frozen_for(params_np, qcfg, factory.mesh, "float32")
    lora0 = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(0), scan_layers=True)
    lora_rep = TS.replicate_tree(jax.tree_util.tree_map(np.asarray, lora0), factory.mesh)
    res = {"platform": np.asarray(str(jax.devices()[0])), "n_devices": np.asarray(len(jax.devices()))}
    cpu = "CPU" in str(jax.devices()[0])
    if a.grads:
        return dump_grads(a, G, jax, jnp, LO, TS, cfg, params_np, factory, qcfg, frozen, lora0, res)
    for name, (batch, geo, slots, pl) in layouts(a.layouts.split(",")).items():
        t0 = time.time()
        res[f"{name}/spans"] = np.asarray([[b, st, d.ids.shape[0], int(d.image is not None)] for d, b, st in pl], np.int32)
        if cpu and name in PROD_LAYOUTS:           # the full production shape is too slow on CPU: selected bins only
            batch, geo, slots, idx = prod_subset(name, pl, geo.n_bins, geo.bin_len)
            res[f"{name}/doc_idx"] = idx
        embs, ok = G.train_forward_embeddings(factory, qcfg, frozen, batch, geo, lora=lora_rep)
        res[f"{name}/emb"] = np.stack([embs[s] for s in slots]).astype(np.float32)
        res[f"{name}/ok"] = np.asarray(ok)
        print(f"[xplat] {name}: {len(slots)} docs, all <embedding> {ok}, {time.time() - t0:.1f}s", flush=True)
    np.savez(a.out, **res)
    print("XPLAT_DUMP_DONE", str(jax.devices()[0]), len(jax.devices()))


def dump_grads(a, G, jax, jnp, LO, TS, cfg, params_np, factory, qcfg, frozen, lora0, res):
    """TRAIN backward check: d/d(LoRA) of sum_d <emb_d, r_d> (fixed random unit r_d) through the production forward
    (remat + scan + shard_map), LoRA-B perturbed so every leaf gets a gradient. Saves every LoRA gradient leaf."""
    from openembed import model_tpu as MT
    rng = np.random.default_rng(23)

    def perturb(path, x):
        name = "/".join(str(getattr(k, "key", k)) for k in path)
        x = np.asarray(x)
        return (rng.standard_normal(x.shape) * 0.02).astype(np.float32) if name.endswith("lora_B") else x
    lora_np = jax.tree_util.tree_map_with_path(perturb, jax.tree_util.tree_map(np.asarray, lora0))
    lora_rep = TS.replicate_tree(lora_np, factory.mesh)
    for name, (batch, geo, slots, pl) in layouts(a.layouts.split(",")).items():
        t0 = time.time()
        arrays, _ = MT.prepare_host_batch(batch, geo, vision_config=qcfg.vision_config)
        dev = TS.put_host_batch(arrays, factory.mesh)
        n_buckets = TS._n_buckets(set(arrays.keys()))
        H = qcfg.text_config.hidden_size
        n_docs = arrays["doc_pos"].shape[0] * arrays["doc_pos"].shape[1]
        r = rng.standard_normal((n_docs, H)).astype(np.float32)
        r /= np.linalg.norm(r, axis=1, keepdims=True)
        r_rep = TS.replicate_tree(r, factory.mesh)

        @jax.jit
        def fn(fz, lo, b, rr):
            def f(lo_):
                emb, _, _ = factory._embed_all(fz, lo_, b, n_buckets, "f32")
                return jnp.sum(emb * rr)
            return jax.value_and_grad(f)(lo)
        val, g = fn(frozen, lora_rep, dev, r_rep)
        res[f"{name}/value"] = np.asarray(val)
        for path, leaf in LO.tree_paths(jax.tree_util.tree_map(np.asarray, g)):
            res[f"{name}/grad/" + "/".join(path)] = leaf.astype(np.float32)
        print(f"[xplat-grads] {name}: value {float(val):.6f} {time.time() - t0:.1f}s", flush=True)
    np.savez(a.out, **res)
    print("XPLAT_GRADS_DONE", str(jax.devices()[0]), len(jax.devices()))


def cmd_compare_grads(a):
    A, B = np.load(a.a), np.load(a.b)
    rep = {"a": str(A["platform"]), "b": str(B["platform"]), "layouts": {}}
    names = sorted({k.split("/")[0] for k in A.files if "/grad/" in k})
    for name in names:
        leaves = [k for k in A.files if k.startswith(name + "/grad/")]
        worst_cos, worst_rel, worst_leaf = 1.0, 0.0, ""
        for k in leaves:
            x, y = A[k].astype(np.float64).ravel(), B[k].astype(np.float64).ravel()
            cos = float(x @ y / max(np.linalg.norm(x) * np.linalg.norm(y), 1e-300))
            rel = float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-300))
            if cos < worst_cos:
                worst_cos, worst_leaf = cos, k
            worst_rel = max(worst_rel, rel)
        rep["layouts"][name] = dict(n_leaves=len(leaves), value_a=float(A[f"{name}/value"]), value_b=float(B[f"{name}/value"]),
                                    worst_leaf_cos=worst_cos, worst_leaf=worst_leaf, worst_leaf_rel_err=worst_rel)
        print(name, json.dumps(rep["layouts"][name]), flush=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)


def cmd_compare(a):
    A, B = np.load(a.a), np.load(a.b)
    rep = {"a": str(A["platform"]), "b": str(B["platform"]), "layouts": {}}
    for k in A.files:
        if not k.endswith("/emb"):
            continue
        name = k.split("/")[0]
        if f"{name}/emb" not in B.files:
            continue
        idx = B[f"{name}/doc_idx"] if f"{name}/doc_idx" in B.files else np.arange(A[k].shape[0])
        x, y = A[k][idx].astype(np.float64), B[k].astype(np.float64)
        cos = (x * y).sum(-1) / np.maximum(np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1), 1e-300)
        spans = A[f"{name}/spans"][idx]
        bad = [dict(doc=int(idx[i]), bin=int(spans[i, 0]), start=int(spans[i, 1]), len=int(spans[i, 2]),
                    end=int(spans[i, 1] + spans[i, 2]), image=bool(spans[i, 3]), cos=float(cos[i]))
               for i in np.flatnonzero(cos < 0.99999)]
        rep["layouts"][name] = dict(n_docs=int(cos.shape[0]), min_cos=float(cos.min()), n_below_0_99999=len(bad),
                                    n_below_0_9999=int((cos < 0.9999).sum()), bad_docs=bad[:60])
        print(name, json.dumps({kk: vv for kk, vv in rep["layouts"][name].items() if kk != "bad_docs"}), flush=True)
        for r in bad[:20]:
            print("   ", json.dumps(r), flush=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--params", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--layouts", default="gate,t2t_dense,it2t_dense")
    p.add_argument("--cpu_devices", action="store_true")
    p.add_argument("--grads", action="store_true", help="dump LoRA gradients of the train forward instead")
    for cname in ("compare", "compare-grads"):
        p = sub.add_parser(cname)
        p.add_argument("--a", required=True)
        p.add_argument("--b", required=True)
        p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"dump": cmd_dump, "compare": cmd_compare, "compare-grads": cmd_compare_grads}[a.cmd](a)


if __name__ == "__main__":
    main()
