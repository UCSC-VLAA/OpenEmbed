#!/usr/bin/env python3
"""tau_dup calibration, step 2 of 3: embed a calibration pack with the OFFICIAL WeMM-Embedding-2B on a GPU.

Runs standalone (no repo imports) inside the eval-host ``wemm52`` env (torch 2.8, transformers 5.2, qwen_vl_utils).
The model is loaded exactly as the MMEB-v3 harness loads it (``AutoModel`` + ``trust_remote_code``, bf16, sdpa,
Qwen3.5 GDN torch fallback) and the inputs are built like ``Wemm_Embedding_process_fn`` (user-only conversation,
images first then one text item, ``apply_chat_template`` without generation prompt, ``process_vision_info``).
The ONE deliberate difference: images are resized to the dataset's TRAINING budget (``meta.image_max_pixels`` /
``image_min_pixels`` from the pack) instead of the harness's 8192-token evaluation budget, because tau_dup is a
training-time threshold and the training processor resizes to that budget.

Per pack ``<slug>.tar`` -> ``<out>/<slug>.npz`` (f32, L2-normalised): ``q`` [N,D], ``c`` [N,D], ``neg`` [M,D] with
``neg_row`` / ``neg_kind`` (0 text, 1 image) / ``neg_ckey``, ``labels`` [L,D] + ``label_ckey`` for label-pool
datasets, the exact keys of every row, and ``<out>/<slug>.rows.json`` (rows + meta without image bytes).
``--judge DIR`` additionally embeds the P0-a G4 judge pairs (positive answer, mined candidate) of every
``judge_mmeb__<ds>.json`` as WeMM text candidates -> ``<out>/judge__<ds>.npz`` (a labelled set of "equivalent" vs
"truly different" answer pairs for the target-side threshold).

    python tau_dup_embed.py --pack ~/tau_dup/pack --out ~/tau_dup/emb --gpu 1 --datasets mmeb__SUN397 ...
    python tau_dup_embed.py --judge ~/mining_audit --out ~/tau_dup/emb --gpu 2
    python tau_dup_embed.py --selftest --gpu 3
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import tarfile
import tempfile
import time

import numpy as np
import torch

DEFAULT_MODEL = os.path.expanduser("~/models/WeMM-Embedding-2B")
EMBEDDING_ID = 248077
IM_END_ID = 248046


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def disable_gdn_fast_path() -> None:
    """Verbatim from the harness (mmeb_v3_eval/src/model/model.py::_disable_qwen35_gdn_fast_path)."""
    if os.environ.get("OPENEMBED_QWEN35_GDN_FAST_PATH", "0") == "1":
        return
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5
    except Exception:  # noqa: BLE001
        return
    for attr in ("causal_conv1d_fn", "causal_conv1d_update", "chunk_gated_delta_rule",
                 "fused_recurrent_gated_delta_rule", "FusedRMSNormGated"):
        setattr(modeling_qwen3_5, attr, None)
    modeling_qwen3_5.is_fast_path_available = False


def load_model(path: str, device: str):
    from transformers import AutoModel, AutoProcessor
    disable_gdn_fast_path()
    model = AutoModel.from_pretrained(path, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
                                      trust_remote_code=True, attn_implementation="sdpa").to(device).eval()
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    return model, processor


class Item:
    __slots__ = ("text", "images", "min_pixels", "max_pixels", "idx")

    def __init__(self, text: str, images: list[str], min_pixels: int, max_pixels: int, idx: int):
        self.text, self.images, self.min_pixels, self.max_pixels, self.idx = text, images, min_pixels, max_pixels, idx


def conversation(it: Item) -> list[dict]:
    content = [{"type": "image", "image": p, "min_pixels": it.min_pixels, "max_pixels": it.max_pixels}
               for p in it.images]
    if it.text or not content:                      # Wemm_Embedding_process_fn: ``if clean_text or not content``
        content.append({"type": "text", "text": it.text})
    return [{"role": "user", "content": content}]


def embed_batch(model, processor, items: list[Item], device: str) -> tuple[np.ndarray, torch.Tensor]:
    convs = [conversation(it) for it in items]
    texts = [processor.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in convs]
    image_inputs = None
    if any(it.images for it in items):
        from qwen_vl_utils import process_vision_info
        try:
            image_inputs, _video, _kw = process_vision_info(convs, image_patch_size=16, return_video_kwargs=True,
                                                            return_video_metadata=True)
        except TypeError:
            image_inputs, _video, _kw = process_vision_info(convs, return_video_kwargs=True)
    inputs = processor(text=texts, images=image_inputs, padding=True, return_tensors="pt")
    ids = inputs["input_ids"]
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        emb = model.embedding(**inputs)
    # the model normalises in bf16 (norm error up to ~4e-3); the loss upcasts to f32 and renormalises -> do the same
    emb = emb.float()
    emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return emb.cpu().numpy(), ids


def check_tail(ids: torch.Tensor, attn: torch.Tensor | None = None) -> None:
    """Every sequence must end with <|im_end|> <embedding> (right padding)."""
    if attn is None:
        attn = (ids != 248044).to(torch.int64)
    last = attn.sum(1) - 1
    for i in range(ids.shape[0]):
        j = int(last[i])
        if int(ids[i, j]) != EMBEDDING_ID or int(ids[i, j - 1]) != IM_END_ID:
            raise RuntimeError(f"sequence {i} does not end with <|im_end|><embedding>: {ids[i, max(0, j - 4): j + 1].tolist()}")


def embed_items(model, processor, items: list[Item], device: str, *, batch_txt: int, batch_img: int,
                tag: str) -> np.ndarray:
    """Embeddings in the ORIGINAL item order (items are batched by kind and length internally)."""
    out = [None] * len(items)
    text_only = sorted([it for it in items if not it.images], key=lambda it: len(it.text))
    with_img = sorted([it for it in items if it.images], key=lambda it: (len(it.images), len(it.text)))
    t0, done, max_len = time.time(), 0, 0
    checked = False
    for group, bs in ((text_only, batch_txt), (with_img, batch_img)):
        for s in range(0, len(group), bs):
            chunk = group[s: s + bs]
            emb, ids = embed_batch(model, processor, chunk, device)
            if not checked:
                check_tail(ids)
                checked = True
            max_len = max(max_len, int(ids.shape[1]))
            for it, e in zip(chunk, emb):
                out[it.idx] = e
            done += len(chunk)
            if done % (bs * 16) == 0 or done == len(items):
                log(f"   {tag}: {done}/{len(items)} items, {time.time() - t0:.0f}s, longest {max_len} tokens")
    arr = np.stack(out).astype(np.float32)
    n = np.linalg.norm(arr, axis=1)
    if not np.allclose(n, 1.0, atol=1e-4):
        raise RuntimeError(f"{tag}: embeddings not unit-norm after f32 renormalisation (min {n.min():.5f} max {n.max():.5f})")
    return arr


def run_pack(tar_path: str, out_dir: str, model, processor, device: str, batch_txt: int, batch_img: int) -> None:
    slug = os.path.basename(tar_path)[:-4]
    dest = os.path.join(out_dir, f"{slug}.npz")
    if os.path.exists(dest):
        log(f"[skip] {slug}: {dest} exists")
        return
    tmp = tempfile.mkdtemp(prefix=f"tau_{slug}_")
    try:
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp)
        meta = json.load(open(os.path.join(tmp, "meta.json")))
        rows = [json.loads(ln) for ln in open(os.path.join(tmp, "rows.jsonl")) if ln.strip()]
        imgdir = os.path.join(tmp, "images")
        mn, mx = int(meta["image_min_pixels"]), int(meta["image_max_pixels"])
        items: list[Item] = []
        q_idx, c_idx, neg_idx, neg_row, neg_kind, neg_ckey = [], [], [], [], [], []

        def add(text: str, images: list[str]) -> int:
            items.append(Item(text, [os.path.join(imgdir, im) for im in images], mn, mx, len(items)))
            return len(items) - 1
        for r in rows:
            q_idx.append(add(r["query"]["text"], r["query"]["images"]))
            c_idx.append(add(r["positive"]["text"], r["positive"]["images"]))
            for n in r["negatives"]:
                neg_idx.append(add(n["text"], n["images"]))
                neg_row.append(r["row_id"]); neg_kind.append(0 if n["kind"] == "text" else 1); neg_ckey.append(n["c_key"])
        label_idx = []
        if meta.get("label_vocab"):
            for lab in meta["label_vocab"]["labels"]:
                label_idx.append(add(lab, []))
        log(f"[{slug}] {len(rows)} rows -> {len(items)} sequences ({len(neg_idx)} negatives, {len(label_idx)} labels), "
            f"budget {meta['image_max_tokens']} tokens, {len(os.listdir(imgdir)) if os.path.isdir(imgdir) else 0} images")
        emb = embed_items(model, processor, items, device, batch_txt=batch_txt, batch_img=batch_img, tag=slug)
        np.savez(dest, q=emb[q_idx], c=emb[c_idx], neg=emb[neg_idx] if neg_idx else np.zeros((0, emb.shape[1]), np.float32),
                 neg_row=np.array(neg_row, np.int32), neg_kind=np.array(neg_kind, np.int8),
                 neg_ckey=np.array(neg_ckey, np.int64),
                 labels=emb[label_idx] if label_idx else np.zeros((0, emb.shape[1]), np.float32),
                 label_ckey=np.array(meta.get("label_vocab", {}).get("c_keys", []), np.int64),
                 q_key=np.array([r["q_key"] for r in rows], np.int64), c_key=np.array([r["c_key"] for r in rows], np.int64),
                 group_key=np.array([r["group_key"] for r in rows], np.int64),
                 record_key=np.array([r["record_key"] for r in rows], np.int64),
                 q_image=np.array([(r["query"]["images"] or [""])[0] for r in rows]),
                 c_image=np.array([(r["positive"]["images"] or [""])[0] for r in rows]))
        for r in rows:                                   # rows without the pixels, next to the embeddings
            r["query"].pop("images", None); r["positive"].pop("images", None)
            for n in r["negatives"]:
                n.pop("images", None)
        json.dump({"meta": meta, "rows": rows}, open(os.path.join(out_dir, f"{slug}.rows.json"), "w"), ensure_ascii=False)
        log(f"[done] {slug} -> {dest}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_judge(judge_dir: str, out_dir: str, model, processor, device: str, batch_txt: int) -> None:
    files = sorted(f for f in glob.glob(os.path.join(judge_dir, "judge_mmeb__*.json"))
                   if ".v2prompt" not in f and ".v3prompt" not in f)
    for f in files:
        ds = os.path.basename(f)[len("judge_mmeb__"):-5]
        dest = os.path.join(out_dir, f"judge__{ds}.npz")
        if os.path.exists(dest):
            log(f"[skip] judge {ds}")
            continue
        d = json.load(open(f))
        rows = [r for r in d.get("results", []) if r.get("kind") == "real"]
        if not rows:
            log(f"[judge {ds}] no real pairs")
            continue
        items = []
        for i, r in enumerate(rows):                     # answers are WeMM text candidates: the raw text
            items.append(Item(str(r["positive"]), [], 0, 0, 2 * i))
            items.append(Item(str(r["cand"]), [], 0, 0, 2 * i + 1))
        emb = embed_items(model, processor, items, device, batch_txt=batch_txt, batch_img=1, tag=f"judge {ds}")
        pos, cand = emb[0::2], emb[1::2]
        np.savez(dest, pos=pos, cand=cand, cos=np.sum(pos * cand, axis=1),
                 answers=np.array([bool(r.get("answers")) for r in rows]),
                 related=np.array([bool(r.get("related")) for r in rows]),
                 neg_score=np.array([float(r.get("neg_score", np.nan)) for r in rows], np.float32),
                 pos_score=np.array([float(r.get("pos_score", np.nan)) for r in rows], np.float32),
                 same_image=np.array([bool(r.get("neg_same_image")) for r in rows]))
        json.dump({"dataset": ds, "summary": d.get("summary"), "pairs": rows},
                  open(os.path.join(out_dir, f"judge__{ds}.pairs.json"), "w"), ensure_ascii=False)
        log(f"[done] judge {ds}: {len(rows)} pairs, answers=True {int(sum(bool(r.get('answers')) for r in rows))}")


def selftest(model, processor, device: str) -> None:
    items = [Item("a photo of a dog", [], 0, 0, 0), Item("a photo of a dog", [], 0, 0, 1), Item("quarterly revenue table", [], 0, 0, 2)]
    emb, ids = embed_batch(model, processor, items, device)
    check_tail(ids)
    tok = processor.tokenizer
    log("decoded[0]: " + repr(tok.decode(ids[0][ids[0] != 248044].tolist())))
    log(f"cos(same,same)={float(emb[0] @ emb[1]):.6f} cos(dog,table)={float(emb[0] @ emb[2]):.4f} dim={emb.shape[1]}")
    if not (emb[0] @ emb[1] > 0.9999):
        raise RuntimeError("identical texts do not embed identically")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--pack", default="", help="directory of <slug>.tar packs")
    ap.add_argument("--datasets", nargs="*", default=None, help="slugs (default: every tar in --pack)")
    ap.add_argument("--judge", default="", help="directory of judge_mmeb__<ds>.json files")
    ap.add_argument("--out", default=os.path.expanduser("~/tau_dup/emb"))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--batch-txt", type=int, default=32)
    ap.add_argument("--batch-img", type=int, default=8)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    model, processor = load_model(args.model, device)
    log(f"model loaded on {device} in {time.time() - t0:.0f}s; padding_side={processor.tokenizer.padding_side}")
    if processor.tokenizer.padding_side != "right":
        raise RuntimeError("WeMMEmbedding.embedding() pools attention_mask.sum-1: padding must be right")
    if args.selftest:
        selftest(model, processor, device)
    if args.pack:
        tars = sorted(glob.glob(os.path.join(args.pack, "*.tar")))
        if args.datasets:
            tars = [t for t in tars if os.path.basename(t)[:-4] in set(args.datasets)]
        log(f"{len(tars)} packs")
        for t in tars:
            run_pack(t, args.out, model, processor, device, args.batch_txt, args.batch_img)
    if args.judge:
        run_judge(args.judge, args.out, model, processor, device, args.batch_txt)
    log("ALL_DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
