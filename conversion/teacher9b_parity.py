#!/usr/bin/env python3
"""WeMM-Embedding-9B teacher: CPU parity of the JAX session (src/openembed/mining/teacher_qwen35.py) vs the official HF
model, and the canary file the TPU job checks at start-up (``teacher_rows host --teacher wemm9b --canary``).

Three stages, each in its own env (all CPU; no GPU is touched: ``hf`` refuses to run unless CUDA_VISIBLE_DEVICES="").

  inputs  numpy + PIL + tokenizers (e.g. ~/envs/wemm52): the STUDENT'S documents of a few rows (registry instructions,
          ``teacher_qwen35.query_doc`` / ``positive_doc`` = ``SampleProcessor``) with small synthetic images ->
          DIR/inputs.npz (canary format without embeddings; the resized RGB image of every image document as PNG).
  hf      transformers 5.2 + torch CPU float32 (~/envs/wemm52), eager attention, torch GDN rule (fast paths off,
          conversion/parity_qwen35_check_hf.load_hf_model "wemm"): the checkpoint's own ``WeMMEmbedding.embedding``
          on OUR ids / pixel_values / grids, one input at a time (no padding) -> DIR/hf_ref.npz (= inputs + "emb").
          Also checks, per input, that the official processor (``apply_chat_template`` with the checkpoint's
          chat_template.jinja + ``Qwen3VLProcessor`` on the same resized image) gives the same ids and pixel_values,
          and that HF's ``get_rope_index`` gives our 3-D positions.
  flax    JAX CPU (~/envs/jaxcpu): ``Qwen35TeacherSession`` (float32 activations, bf16-stored weights, "xla" attention,
          "chunked" GDN, float32 vision) through the production packing path -> cosines vs hf_ref.npz.

  CUDA_VISIBLE_DEVICES= ~/envs/wemm52/bin/python conversion/teacher9b_parity.py inputs --out DIR
  CUDA_VISIBLE_DEVICES= ~/envs/wemm52/bin/python conversion/teacher9b_parity.py hf --model-dir M --dir DIR
  JAX_PLATFORMS=cpu ~/envs/jaxcpu/bin/python conversion/teacher9b_parity.py flax --params P --config M/config.json --dir DIR
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, ".."))
for _p in (os.path.join(REPO, "src"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# --------------------------------------------------------------------------------------------------------------- inputs
def synth_image(seed: int, size, fmt: str = "JPEG") -> bytes:
    """Deterministic natural-ish image (gradients, rectangles, ellipses) as encoded bytes."""
    from PIL import Image, ImageDraw
    w, h = size
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([(xx * 255 / max(w - 1, 1)), (yy * 255 / max(h - 1, 1)),
                     (128 + 100 * np.sin(xx / 17.0 + yy / 23.0))], -1)
    img = Image.fromarray(np.clip(base + r.normal(0, 12, base.shape), 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(img)
    for _ in range(6):
        x0, y0 = int(r.integers(0, w - 10)), int(r.integers(0, h - 10))
        x1, y1 = x0 + int(r.integers(8, w // 2)), y0 + int(r.integers(8, h // 2))
        col = tuple(int(c) for c in r.integers(0, 256, 3))
        (d.rectangle if r.random() < 0.5 else d.ellipse)([x0, y0, x1, y1], fill=col)
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=92) if fmt == "JPEG" else img.save(buf, format=fmt)
    return buf.getvalue()


# (id, dataset, role, text, image size or None)
CASES = (
    ("text_query_mscoco_t2i", "mmeb/MSCOCO_t2i", "query", "A man riding a wave on top of a surfboard.", None),
    ("text_passage_nq", "text/nq", "positive",
     "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the "
     "engineer Gustave Eiffel, whose company designed and built the tower from 1887 to 1889 as the centerpiece of "
     "the 1889 World's Fair.", None),
    ("image_query_okvqa", "mmeb/OK-VQA", "query", "What sport can you use this for?", (320, 240)),
    ("image_cand_mscoco_t2i", "mmeb/MSCOCO_t2i", "positive", "", (200, 300)),
)
_LONG = " ".join(f"Sentence {i} of a long passage about rivers, cities, trade routes and the history of {w}."
                 for i, w in enumerate(["Rome", "Paris", "Kyoto", "Lima", "Cairo", "Oslo", "Delhi", "Quito"] * 12))
# --set canary8: the 4 above + the large-image buckets (1024 and 1280 merged tokens), a text cut at 1024 content
# tokens (the student's limit) and a label document -- what the TPU start-up canary should cover
EXTRA_CASES = (
    ("image_query_docvqa_1280tok", "mmeb/DocVQA", "query", "What is the date mentioned in this letter?", (1700, 2200)),
    ("image_query_oven_1024tok", "mmeb/OVEN", "query", "What is the name of this building?", (1200, 900)),
    ("text_passage_long_cut", "text/msmarco_passage", "positive", _LONG, None),
    ("label_voc2007", "mmeb/VOC2007", "label", "aeroplane", None),
)


def stage_inputs(a):
    from openembed import image_processing as ip
    from openembed import prompt_format as pf
    from openembed.geometry import IMAGE_DOC_TEMPLATE_TOKENS, MIN_TEXT_RESERVE, TOKENS_PER_PIXEL_UNIT
    from openembed.mining import teacher_qwen35 as TQ
    proc, specs = TQ.make_processor(a.registry, a.geometry_table, a.tokenizer or None)
    os.makedirs(a.out, exist_ok=True)
    arrays, items = {}, []
    cases = CASES + (EXTRA_CASES if a.set == "canary8" else ())
    for i, (cid, ds, role, text, size) in enumerate(cases):
        spec = specs[ds]
        img = synth_image(100 + i, size) if size else b""
        item = {"dataset_id": ds, "role": role, "text": text, "image_bytes": img}
        smp = TQ.build_sample(proc, specs, item)
        k = f"c{i}"
        arrays[f"{k}/ids"] = smp["ids"]
        arrays[f"{k}/positions"] = smp["pos"]
        meta = {"key": k, "id": cid, "dataset_id": ds, "role": role, "n_tokens": int(smp["ids"].size), "grid": None,
                "text_tokens_cut": int(smp["text_tokens_cut"])}
        if smp["images"]:
            u8, grid = smp["images"][0]
            arrays[f"{k}/u8"] = u8
            arrays[f"{k}/grid"] = np.asarray(grid, np.int64)
            meta["grid"] = list(grid)
            lim = proc.limits_for(spec)
            cap = min(lim.image_max_tokens, lim.bin_len - IMAGE_DOC_TEMPLATE_TOKENS - MIN_TEXT_RESERVE)
            if lim.max_image_patches:
                cap = min(cap, lim.max_image_patches // 4)
            rgb = ip.fetch_image(ip.load_image(img), min_pixels=lim.image_min_tokens * TOKENS_PER_PIXEL_UNIT,
                                 max_pixels=cap * TOKENS_PER_PIXEL_UNIT)
            buf = io.BytesIO()
            rgb.save(buf, format="PNG")
            arrays[f"{k}/resized_png"] = np.frombuffer(buf.getvalue(), np.uint8)
            meta["resized_size"] = list(rgb.size)
        # the user text item exactly as rendered (for the official processor check)
        ids = smp["ids"].tolist()
        meta["text_item"] = _text_item(proc, spec, role, text)
        meta["n_images"] = len(smp["images"])
        items.append(meta)
        log(f"{cid}: {len(ids)} tokens, grid {meta['grid']}, text item {meta['text_item'][:80]!r}")
    meta_all = {"items": items, "tokenizer_sha256": TQ.tokenizer_sha256(a.tokenizer or None),
                "registry": a.registry, "geometry_table": a.geometry_table}
    np.savez(os.path.join(a.out, "inputs.npz"), meta_json=np.asarray(json.dumps(meta_all)), **arrays)
    log(f"wrote {os.path.join(a.out, 'inputs.npz')} ({len(items)} inputs)")


def _text_item(proc, spec, role, text):
    from openembed import prompt_format as pf
    from openembed.processor import candidate_parser_kind, query_parser_kind
    from openembed.registry import target_has_image
    sig = spec.modality_sig
    q_side, t_side = sig.split(">")
    if role == "query":
        return pf.build_query_text(query_parser_kind(spec), proc.instructions[spec.instruction_key],
                                   text if "t" in q_side else "")
    ckind = candidate_parser_kind(spec)
    tinst = proc.instructions[spec.target_instruction_key] if target_has_image(sig) else ""
    if t_side == "t":
        return pf.build_candidate_text(ckind, text)
    if t_side == "i":
        return pf.build_candidate_text(ckind, "", tinst, None, "")
    return pf.build_candidate_text(ckind, text, tinst, None, text)


# ------------------------------------------------------------------------------------------------------------------- hf
def stage_hf(a):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) != "":
        raise SystemExit("run with CUDA_VISIBLE_DEVICES= (empty): CPU only")
    import torch
    from PIL import Image
    from transformers import AutoProcessor
    from parity_qwen35_check_hf import load_hf_model
    from openembed.pixels import normalize_patches_np
    torch.set_num_threads(a.threads)
    assert not torch.cuda.is_available()
    inp = np.load(os.path.join(a.dir, "inputs.npz"), allow_pickle=False)
    meta = json.loads(str(inp["meta_json"]))
    processor = AutoProcessor.from_pretrained(a.model_dir, trust_remote_code=True)
    report = {"processor": {}, "positions_equal": {}}
    # ---- official processor check (no model needed)
    for m in meta["items"]:
        k = m["key"]
        content = [{"type": "image"} for _ in range(m["n_images"])]
        if m["text_item"] or not content:
            content.append({"type": "text", "text": m["text_item"]})
        rendered = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                 add_generation_prompt=False)
        images = None
        if m["grid"] is not None:
            images = [Image.open(io.BytesIO(inp[f"{k}/resized_png"].tobytes())).convert("RGB")]
        enc = processor(text=[rendered], images=images, return_tensors="pt")
        ids_hf = enc["input_ids"][0].numpy().astype(np.int64)
        ids_ok = bool(np.array_equal(ids_hf, inp[f"{k}/ids"].astype(np.int64)))
        r = {"ids_equal": ids_ok, "n_hf": int(ids_hf.size), "n_ours": int(inp[f"{k}/ids"].size)}
        if m.get("text_tokens_cut"):           # the student's text limit cut it; HF's processor does not truncate
            ours = inp[f"{k}/ids"].astype(np.int64)
            head = int(np.flatnonzero(ours == 248046)[-1])          # <|im_end|> of the cut document
            r["ids_equal_up_to_cut"] = bool(np.array_equal(ids_hf[:head], ours[:head])
                                            and np.array_equal(ids_hf[-2:], ours[-2:]))
        if images is not None:
            pv = enc["pixel_values"].numpy()
            ours = normalize_patches_np(inp[f"{k}/u8"])
            r["grid_equal"] = bool(np.array_equal(enc["image_grid_thw"][0].numpy(), inp[f"{k}/grid"]))
            r["pixel_values_equal"] = bool(pv.shape == ours.shape and np.array_equal(pv, ours))
            r["pixel_values_max_abs"] = float(np.max(np.abs(pv - ours))) if pv.shape == ours.shape else None
        report["processor"][m["id"]] = r
        log(f"processor {m['id']}: {r}")
    # ---- model
    model, _mod = load_hf_model(torch, "wemm", a.model_dir, "float32")
    out = {k: inp[k] for k in inp.files}
    for m in meta["items"]:
        k = m["key"]
        ids = torch.from_numpy(inp[f"{k}/ids"].astype(np.int64))[None]
        am = torch.ones_like(ids)
        kw = {}
        if m["grid"] is not None:
            kw = dict(pixel_values=torch.from_numpy(normalize_patches_np(inp[f"{k}/u8"])),
                      image_grid_thw=torch.from_numpy(inp[f"{k}/grid"].astype(np.int64))[None])
        t = time.time()
        with torch.inference_mode():
            pos_hf, _ = model.model.get_rope_index(ids, kw.get("image_grid_thw"), None, am)
            emb = model.embedding(input_ids=ids, attention_mask=am, **kw)[0].float().numpy()
        pos_ok = bool(np.array_equal(pos_hf[:, 0].numpy().astype(np.int64), inp[f"{k}/positions"].astype(np.int64)))
        report["positions_equal"][m["id"]] = pos_ok
        out[f"{k}/emb"] = emb.astype(np.float32)
        log(f"hf {m['id']}: {ids.shape[1]} tokens, |emb| {np.linalg.norm(emb):.6f}, positions equal {pos_ok}, "
            f"{time.time() - t:.1f}s")
    meta["hf"] = {"model_dir": a.model_dir, "dtype": "float32", "attn": "eager", "gdn": "torch chunk rule",
                  "torch": torch.__version__, "report": report}
    out["meta_json"] = np.asarray(json.dumps(meta))
    np.savez(os.path.join(a.dir, "hf_ref.npz"), **out)
    with open(os.path.join(a.dir, "hf_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    log(f"wrote {os.path.join(a.dir, 'hf_ref.npz')}")


# ----------------------------------------------------------------------------------------------------------------- flax
def stage_flax(a):
    import jax
    from openembed.mining import teacher_qwen35 as TQ
    ref_path = os.path.join(a.dir, "hf_ref.npz")
    items, samples, _ = TQ.load_ref_samples(ref_path)
    lanes = TQ.parse_lanes(a.lanes) if a.lanes else (TQ.Lane("T", 512, 2, 8),
                                                      TQ.Lane("I", 1024, 2, 8, ((256, 4), (1024, 4), (4096, 1))))
    t0 = time.time()
    s = TQ.Qwen35TeacherSession(a.params, a.config, devices=1, dtype=a.dtype, attention_impl="xla",
                                gdn_impl="chunked", gdn_chunk_size=a.gdn_chunk, vision_attention="dense",
                                vision_precision=a.vision_precision or None, lanes=lanes, log=lambda m: log(m))
    log(f"session in {time.time() - t0:.0f}s")
    res = TQ.canary(s, ref_path, threshold=a.threshold, log=lambda m: log(m))
    res["session_seconds"] = round(time.time() - t0, 1)
    tag = a.dtype + (f"_vision_{a.vision_precision}" if a.vision_precision else "")
    with open(os.path.join(a.dir, f"flax_{tag}_report.json"), "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    for k, v in res["per_item"].items():
        log(f"{k}: cos {v['cos']:.8f} (1024-d {v['cos_1024']:.8f}) max|d| {v['max_abs']:.2e} lane {v['lane']}")
    log(f"PASS={res['PASS']} min cos {res['min_cos']:.8f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inputs")
    p.add_argument("--out", required=True)
    p.add_argument("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    p.add_argument("--geometry-table", default=os.path.join(REPO, "configs", "openembed", "geometries_stage1.py"))
    p.add_argument("--tokenizer", default="")
    p.add_argument("--set", default="core4", choices=("core4", "canary8"))
    h = sub.add_parser("hf")
    h.add_argument("--model-dir", required=True)
    h.add_argument("--dir", required=True)
    h.add_argument("--threads", type=int, default=32)
    f = sub.add_parser("flax")
    f.add_argument("--params", required=True)
    f.add_argument("--config", required=True)
    f.add_argument("--dir", required=True)
    f.add_argument("--dtype", default="float32", choices=("float32", "bfloat16"))
    f.add_argument("--gdn-chunk", type=int, default=64)
    f.add_argument("--lanes", default="")
    f.add_argument("--threshold", type=float, default=0.999)
    f.add_argument("--vision-precision", default="", choices=("", "bf16", "f32"),
                   help="'' = follow --dtype; f32 with --dtype bfloat16 = bf16 LLM + float32 tower")
    a = ap.parse_args(argv)
    {"inputs": stage_inputs, "hf": stage_hf, "flax": stage_flax}[a.cmd](a)


if __name__ == "__main__":
    main()
