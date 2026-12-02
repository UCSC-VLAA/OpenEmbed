"""TPU vs host-CPU cross-check of the whole Qwen3.5 text model on fixed rows (float32, precision flag float32).

  dump     run FlaxQwen35ModelModule (jit) on the rows below on the CURRENT platform; save hidden_states[1] (after
           decoder layer 0), hidden_states[4], last_hidden_state for every row -> npz
  compare  per-position relative error TPU vs CPU for every saved tensor; list positions > 1e-3
Rows (L = 2048): the packed row of packing_debug.py; document 8 alone; one 1,500-token document; the same document
shifted to start at 300 (spans 683-688 from a different start).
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
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def build_rows():
    rng = np.random.default_rng(7)

    def text_doc(n, r):
        return np.concatenate([[248045, 846, 198], r.integers(1000, 150000, n - 5), [248046, 248077]]).astype(np.int32)

    docs = [text_doc(n, rng) for n in [31, 32, 33, 63, 64, 65, 100, 257, 700]]
    rng2 = np.random.default_rng(99)
    docs += [text_doc(n, rng2) for n in (90, 205, 119)]
    L = 2048
    rows = {}

    def row(placements):
        ids = np.full((1, L), 248044, np.int32)
        seg = np.zeros((1, L), np.int32)
        pos = np.zeros((3, 1, L), np.int32)
        for j, (d, start) in enumerate(placements):
            n = d.shape[0]
            ids[0, start:start + n] = d
            seg[0, start:start + n] = j + 1
            pos[:, 0, start:start + n] = np.arange(n)
        return ids, seg, pos

    order = [0, 5, 9, 1, 2, 10, 3, 6, 4, 11, 7, 8]
    pl, p = [], 0
    for k in order:
        pl.append((docs[k], p))
        p += docs[k].shape[0]
    rows["packed"] = row(pl)
    rows["doc8_alone"] = row([(docs[8], 0)])
    long_doc = text_doc(1500, np.random.default_rng(3))
    rows["long_at_0"] = row([(long_doc, 0)])
    rows["long_at_300"] = row([(docs[0], 0), (long_doc[:1400], 300)])
    return rows


def cmd_dump(a):
    import jax
    jax.config.update("jax_default_matmul_precision", "float32")
    import jax.numpy as jnp
    from convert_qwen35_hf_to_flax import load_params
    from models.configuration_qwen3_5 import Qwen35Config
    from models.modeling_qwen3_5 import FlaxQwen35ModelModule

    cfg = Qwen35Config.from_json_file(a.config)
    P = load_params(a.params)
    P = {k: v for k, v in P.items() if k != "visual"}
    P = jax.tree_util.tree_map(lambda x: jnp.asarray(np.asarray(x).astype(np.float32)), P)
    c2 = cfg.replace(text=dict(attention_impl="xla", gdn_chunk_size=32), vision_config=None)
    mod = FlaxQwen35ModelModule(c2, dtype=jnp.float32)
    fwd = jax.jit(lambda prm, i, s, q: mod.apply({"params": prm}, i, None, q, segment_ids=s, output_hidden_states=True))
    out = {"platform": np.asarray(str(jax.devices()[0]))}
    for name, (ids, seg, pos) in build_rows().items():
        t0 = time.time()
        r = fwd(P, jnp.asarray(ids), jnp.asarray(seg), jnp.asarray(pos))
        out[f"{name}/h1"] = np.asarray(r["hidden_states"][1])[0]
        out[f"{name}/h4"] = np.asarray(r["hidden_states"][4])[0]
        out[f"{name}/last"] = np.asarray(r["last_hidden_state"])[0]
        out[f"{name}/seg"] = seg[0]
        print(name, round(time.time() - t0, 1), flush=True)
    np.savez(a.out, **out)
    print("DUMP_DONE", str(jax.devices()[0]))


def cmd_compare(a):
    A = np.load(a.a)
    B = np.load(a.b)
    rep = {"a": str(A["platform"]), "b": str(B["platform"]), "tensors": {}}
    for k in A.files:
        if k.endswith("/seg") or k == "platform":
            continue
        name = k.split("/")[0]
        live = A[f"{name}/seg"] > 0
        x = A[k].astype(np.float64)
        y = B[k].astype(np.float64)
        d = np.abs(x - y).max(-1)
        rel = d / np.maximum(np.abs(y).max(-1), 1e-30)
        rel = np.where(live, rel, 0)
        bad = np.flatnonzero(rel > 1e-3)
        rep["tensors"][k] = dict(max_rel=float(rel.max()), n_bad=int(bad.size), first_bad=[int(i) for i in bad[:20]],
                                 argmax=int(rel.argmax()))
        print(k, json.dumps(rep["tensors"][k]), flush=True)
    with open(a.out, "w") as fh:
        json.dump(rep, fh, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dump")
    p.add_argument("--params", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", required=True)
    a = ap.parse_args()
    {"dump": cmd_dump, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
