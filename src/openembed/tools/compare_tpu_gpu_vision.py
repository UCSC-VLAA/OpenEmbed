"""TPU (JAX train path) vs GPU (HF WeMM-Embedding-2B, sdpa) vision features and ``<embedding>`` agreement, bf16 and f32.

Inputs: the TPU dump of ``tpu_train_gates.py gvis --dump`` (keys ``{i}/{f32,bf16}/merger``, ``{i}/f32/emb`` = f32 LLM on
f32 features, ``{i}/bf16/emb`` = bf16 LLM on bf16 features, ``{i}/vis16_llm32/emb``) and the GPU dump of
``gpu_bf16_vision_check.py`` (``{i}/{f32,bf16}/merger``, ``{i}/{f32,bf16}/emb``: HF model entirely in that dtype), plus
``gvis_inputs.npz`` for dataset names. Writes a JSON with per-document and per-dataset numbers.
  python compare_tpu_gpu_vision.py --tpu T.npz --gpu G.npz --inputs gvis_inputs.npz --out OUT.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def cos(a, b):
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    return (a * b).sum(-1) / np.maximum(np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1), 1e-300)


PAIRS = {  # name: (side A, side B)  -- merger (token) comparisons and embedding comparisons
    "tpu_bf16_vs_gpu_bf16": (("tpu", "bf16"), ("gpu", "bf16")),
    "tpu_f32_vs_gpu_f32": (("tpu", "f32"), ("gpu", "f32")),
    "tpu_bf16_vs_tpu_f32": (("tpu", "bf16"), ("tpu", "f32")),
    "gpu_bf16_vs_gpu_f32": (("gpu", "bf16"), ("gpu", "f32")),
    "tpu_bf16_vs_gpu_f32": (("tpu", "bf16"), ("gpu", "f32")),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tpu", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    T, G = np.load(a.tpu), np.load(a.gpu)
    meta = json.loads(str(np.load(a.inputs)["meta_json"]))
    src = {"tpu": T, "gpu": G}
    docs = sorted({int(k.split("/")[0]) for k in T.files if k[0].isdigit()} &
                  {int(k.split("/")[0]) for k in G.files if k[0].isdigit()})
    rows = []
    for i in docs:
        r = {"doc": i, "dataset": meta[i]["dataset"], "budget": meta[i]["budget"]}
        for name, ((sa, da), (sb, db)) in PAIRS.items():
            fa, fb = src[sa][f"{i}/{da}/merger"], src[sb][f"{i}/{db}/merger"]
            if fa.shape != fb.shape:
                r[f"{name}/shape_mismatch"] = [list(fa.shape), list(fb.shape)]
                continue
            tc = cos(fa, fb)
            r[f"{name}/token_cos_min"] = float(tc.min())
            r[f"{name}/token_cos_mean"] = float(tc.mean())
            r[f"{name}/frac_tokens_below_0.999"] = float((tc < 0.999).mean())
            r[f"{name}/emb_cos"] = float(cos(src[sa][f"{i}/{da}/emb"][None], src[sb][f"{i}/{db}/emb"][None])[0])
        r["n_tokens"] = int(T[f"{i}/f32/merger"].shape[0])
        rows.append(r)
    summary = {}
    for name in PAIRS:
        for scope in ["all"] + sorted({r["dataset"] for r in rows}):
            sel = [r for r in rows if scope == "all" or r["dataset"] == scope]
            sel = [r for r in sel if f"{name}/emb_cos" in r]
            if not sel:
                continue
            summary.setdefault(name, {})[scope] = dict(
                n=len(sel), emb_cos_min=min(r[f"{name}/emb_cos"] for r in sel),
                emb_cos_mean=float(np.mean([r[f"{name}/emb_cos"] for r in sel])),
                n_emb_below_0_999=sum(r[f"{name}/emb_cos"] < 0.999 for r in sel),
                n_emb_below_0_9999=sum(r[f"{name}/emb_cos"] < 0.9999 for r in sel),
                token_cos_min=min(r[f"{name}/token_cos_min"] for r in sel),
                token_cos_mean=float(np.mean([r[f"{name}/token_cos_mean"] for r in sel])),
                frac_tokens_below_0_999=float(np.mean([r[f"{name}/frac_tokens_below_0.999"] for r in sel])))
    out = {"tpu": a.tpu, "gpu": a.gpu, "n_docs": len(rows), "summary": summary, "rows": rows}
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)
    for name, per in summary.items():
        s = per["all"]
        print(f"{name:24s} emb_cos min {s['emb_cos_min']:.6f} mean {s['emb_cos_mean']:.6f} (<0.999: {s['n_emb_below_0_999']}, "
              f"<0.9999: {s['n_emb_below_0_9999']} of {s['n']}) token_cos min {s['token_cos_min']:.4f} mean "
              f"{s['token_cos_mean']:.6f} frac<0.999 {s['frac_tokens_below_0_999']:.3f}")


if __name__ == "__main__":
    main()
