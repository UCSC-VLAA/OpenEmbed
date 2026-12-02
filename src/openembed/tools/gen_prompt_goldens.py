#!/usr/bin/env python3
"""Generate WeMM-Embedding prompt / token / pixel goldens from WeMM's REAL eval pipeline.

Runs on eval-host in the ``wemm52`` env (transformers 5.2.0, torch, qwen-vl-utils), CPU only::

    export TMPDIR=$HOME/tmp XDG_CACHE_HOME=$HOME/.cache HF_HOME=$HOME/hf_home \
           PIP_CONFIG_FILE=/dev/null HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
    ~/envs/wemm52/bin/python gen_prompt_goldens.py \
        --out-json wemm_prompt_goldens.json --out-npz wemm_prompt_goldens_pixels.npz

Nothing here re-implements WeMM logic. Every golden comes from calling WeMM's own code:

* MMEB image tasks: ``AutoEvalPairDataset.instantiate`` (the ``image_cls`` / ``image_qa`` /
  ``image_i2t`` / ``image_t2i`` / ``image_i2i_vg`` parsers) -> ``generate_cand_dataset`` ->
  ``MultimodalEvalDataCollator`` (image loading) -> ``Wemm_Embedding_process_fn`` ->
  ``processor.apply_chat_template`` + ``qwen_vl_utils.process_vision_info`` + ``processor(...)``,
  exactly as ``eval.py`` does for ``--model_backbone wemm_embedding``.
* Synthetic samples go through the same collator + process function with in-memory image
  bytes (stored in the npz so CPU tests can decode the very same bytes).

``processor.apply_chat_template`` and ``qwen_vl_utils.process_vision_info`` are wrapped only
to *record* their inputs/outputs (conversation, rendered string, resized image sizes).

Outputs
-------
* JSON: environment facts + one record per sample (conversation with image references
  ``<task>/<path>``, rendered string, run-length-encoded ``input_ids``, attention mask,
  ``image_grid_thw``, per-image pixel checksums).
* NPZ: synthetic image bytes (``img__<name>``) and, for a few small images, the exact
  ``pixel_values`` as uint8 codes (``pxcode__<sample>__<i>``; value = (code - 127.5) / 127.5 in
  float32, asserted bitwise against the processor output before saving).
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
import os
import platform
import random
import sys
import time

GOLDEN_FORMAT = "wemm_prompt_goldens_v1"
IMAGE_PAD = "<|image_pad|>"
TRAIN_MAX_PIXELS = 1280 * 32 * 32
PIXEL_CODE_MAX_IMAGES = 10


# --------------------------------------------------------------------------- helpers
def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def rle(ids):
    out = []
    for t in ids:
        t = int(t)
        if out and out[-1][0] == t:
            out[-1][1] += 1
        else:
            out.append([t, 1])
    return out


def px_stats(arr):
    import numpy as np
    arr = np.ascontiguousarray(arr)
    a64 = arr.astype(np.float64)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "sha256": sha256_bytes(arr.tobytes()),
        "sum": float(a64.sum()),
        "abs_sum": float(np.abs(a64).sum()),
        "sq_sum": float((a64 * a64).sum()),
        "min": float(arr.min()) if arr.size else None,
        "max": float(arr.max()) if arr.size else None,
    }


def pixel_codes(arr):
    """uint8 codes k with float32((k - 127.5) / 127.5) == arr bitwise, or None."""
    import numpy as np
    codes = np.rint(arr.astype(np.float64) * 127.5 + 127.5)
    if codes.min() < 0 or codes.max() > 255:
        return None
    codes = codes.astype(np.uint8)
    back = (codes.astype(np.float32) - np.float32(127.5)) / np.float32(127.5)
    if back.tobytes() != np.ascontiguousarray(arr, dtype=np.float32).tobytes():
        return None
    return codes


def long_text(tokenizer, min_tokens=9200, seed=1234):
    words = ("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike "
             "november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee "
             "zulu embedding retrieval image caption question answer document").split()
    rng = random.Random(seed)
    parts, i = [], 0
    while True:
        for _ in range(50):
            k = rng.randint(6, 14)
            sent = " ".join(rng.choice(words) for _ in range(k)).capitalize() + f" ({i})."
            sep = "\n\n" if i % 7 == 6 else " "
            parts.append(sent + sep)
            i += 1
        text = "".join(parts).strip()
        if len(tokenizer(text, add_special_tokens=False)["input_ids"]) >= min_tokens:
            return text


# --------------------------------------------------------------------------- synthetic images
def make_synthetic_images():
    """name -> (encoded bytes, description). Deterministic."""
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(20260914)

    def smooth_rgb(h, w, noise=6.0):
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
        r = 128 + 100 * np.sin(xx / max(w, 1) * 6.1 + yy / max(h, 1) * 1.7)
        g = 128 + 100 * np.cos(yy / max(h, 1) * 5.3 - xx / max(w, 1) * 2.2)
        b = 255 * ((xx + yy) / max(h + w - 2, 1))
        img = np.stack([r, g, b], -1) + rng.normal(0, noise, (h, w, 3))
        # a few hard edges so resampling filters matter
        img[h // 4: h // 2, w // 5: w // 2] = [250, 20, 30]
        img[(yy - h * 0.7) ** 2 + (xx - w * 0.7) ** 2 < (min(h, w) * 0.15) ** 2] = [10, 240, 60]
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)

    def enc(im, fmt, **kw):
        bio = io.BytesIO()
        im.save(bio, format=fmt, **kw)
        return bio.getvalue()

    out = {}
    out["tiny_png_20x15"] = (enc(Image.fromarray(smooth_rgb(15, 20, 20)), "PNG"), "RGB PNG 20x15 (min_pixels upscale)")
    out["rgb_jpeg_300x200"] = (enc(Image.fromarray(smooth_rgb(200, 300)), "JPEG", quality=90), "RGB JPEG q90 300x200")
    g = smooth_rgb(61, 97)[..., 1]
    out["gray_png_97x61"] = (enc(Image.fromarray(g, mode="L"), "PNG"), "L PNG 97x61")
    rgba = np.concatenate([smooth_rgb(80, 128), (np.linspace(0, 255, 128)[None, :].repeat(80, 0)).astype(np.uint8)[..., None]], -1)
    out["rgba_png_128x80"] = (enc(Image.fromarray(rgba, mode="RGBA"), "PNG"), "RGBA PNG 128x80 alpha ramp")
    pal = Image.fromarray(smooth_rgb(60, 90)).quantize(colors=16)
    out["palette_png_90x60"] = (enc(pal, "PNG", transparency=0), "P PNG 90x60, 16 colors, index 0 transparent")
    cmyk = Image.fromarray(smooth_rgb(64, 64)).convert("CMYK")
    out["cmyk_jpeg_64x64"] = (enc(cmyk, "JPEG", quality=92), "CMYK JPEG 64x64")
    ex = Image.fromarray(smooth_rgb(80, 120))
    exif = ex.getexif()
    exif[0x0112] = 6  # Orientation: rotate 90 CW on display; WeMM does NOT exif_transpose
    out["exif6_jpeg_120x80"] = (enc(ex, "JPEG", quality=90, exif=exif.tobytes()), "RGB JPEG 120x80 EXIF Orientation=6")
    bil = Image.fromarray((smooth_rgb(48, 64)[..., 0] > 128).astype(np.uint8) * 255).convert("1")
    out["bilevel_png_64x48"] = (enc(bil, "PNG"), "mode-1 PNG 64x48")
    out["wide_png_1000x20"] = (enc(Image.fromarray(smooth_rgb(20, 1000, 3)), "PNG"), "RGB PNG 1000x20 (aspect 50)")
    out["tall_png_20x1000"] = (enc(Image.fromarray(smooth_rgb(1000, 20, 3)), "PNG"), "RGB PNG 20x1000 (aspect 50)")
    out["rounding_jpeg_1000x700"] = (enc(Image.fromarray(smooth_rgb(700, 1000, 2)), "JPEG", quality=80), "RGB JPEG 1000x700 (round branch)")
    out["jpeg_1600x1200"] = (enc(Image.fromarray(smooth_rgb(1200, 1600, 1)), "JPEG", quality=75), "RGB JPEG 1600x1200")
    out["big_jpeg_3000x3000"] = (enc(Image.fromarray(smooth_rgb(3000, 3000, 0.5)), "JPEG", quality=70), "RGB JPEG 3000x3000 (max branch at eval)")
    return out


# --------------------------------------------------------------------------- verify
def verify_impl(args):
    """Pixel parity of our numpy/PIL module on the goldens' real MMEB images (eval-host only).

    Bitwise sha256 match is checked for every image; on a mismatch the real
    ``qwen_vl_utils.fetch_image`` + processor are re-run for that image to report max |diff|.
    """
    import numpy as np
    sys.path.insert(0, os.path.abspath(args.verify_impl))
    from openembed import image_processing as ours

    with open(args.goldens) as f:
        golden = json.load(f)
    image_root = os.path.join(args.data_basedir, golden["image_root_rel"])
    rows, n_bitwise, worst = [], 0, 0.0
    processor = None
    seen = set()
    for s in golden["samples"]:
        for im in s.get("images", []):
            if im["ref"].startswith("synthetic/"):
                continue
            key = (im["ref"], s.get("max_pixels", ours.OPENEMBED_MAX_PIXELS))
            if key in seen:
                continue
            seen.add(key)
            path = os.path.join(image_root, im["ref"])
            if sha256_bytes(open(path, "rb").read()) != im["file_sha256"]:
                raise RuntimeError(f"image file changed since golden generation: {path}")
            t0 = time.time()
            pv, grid = ours.preprocess_image(path, max_pixels=key[1])
            dt = time.time() - t0
            grid_ok = [int(x) for x in grid] == im["grid_thw"]
            sha_ok = sha256_bytes(np.ascontiguousarray(pv).tobytes()) == im["pixel"]["sha256"]
            maxabs = 0.0
            if not sha_ok:
                if processor is None:
                    from transformers import AutoProcessor
                    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
                import qwen_vl_utils
                from PIL import Image
                ele = {"image": Image.open(path).convert("RGB"), "min_pixels": ours.OPENEMBED_MIN_PIXELS, "max_pixels": key[1]}
                ref_img = qwen_vl_utils.fetch_image(ele, image_patch_size=16)
                ref = processor.image_processor(images=[ref_img], return_tensors="np")["pixel_values"].astype(np.float32)
                maxabs = float(np.abs(ref - pv).max()) if ref.shape == pv.shape else float("inf")
            n_bitwise += int(grid_ok and sha_ok)
            worst = max(worst, maxabs)
            rows.append({"ref": im["ref"], "max_pixels": key[1], "orig_wh": im.get("orig_wh"), "orig_mode": im.get("orig_mode"),
                         "grid_ok": grid_ok, "bitwise": sha_ok, "maxabs": maxabs, "seconds": round(dt, 3)})
            print(json.dumps(rows[-1]), flush=True)
    modes = sorted({str(r["orig_mode"]) for r in rows})
    print(f"[verify] {len(rows)} real images, bitwise-equal {n_bitwise}, grid mismatches "
          f"{sum(not r['grid_ok'] for r in rows)}, worst max|diff| {worst:g}, source modes {modes}", flush=True)
    return 0 if n_bitwise == len(rows) else 1


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", default=os.path.expanduser("~/WeMM-Embedding/mmeb_v3_eval"))
    ap.add_argument("--model", default=os.path.expanduser("~/models/WeMM-Embedding-2B"))
    ap.add_argument("--data-basedir", default=os.path.expanduser("~/mmeb_eval/data"))
    ap.add_argument("--yaml", default="experiments/public/eval/image_mmeb36.yaml")
    ap.add_argument("--out-json")
    ap.add_argument("--out-npz")
    ap.add_argument("--rows-per-task", type=int, default=200,
                    help="num_sample_per_subset passed to the WeMM loader (queries are picked from these)")
    ap.add_argument("--queries-per-task", type=int, default=3)
    ap.add_argument("--cands-per-task", type=int, default=2)
    ap.add_argument("--tasks", default="", help="comma-separated subset of tasks (debug)")
    ap.add_argument("--skip-synthetic", action="store_true")
    ap.add_argument("--verify-impl", metavar="REPO_SRC",
                    help="instead of generating: check <REPO_SRC>/openembed/image_processing.py against the "
                         "goldens' real MMEB images (which are not in the repo); needs --goldens")
    ap.add_argument("--goldens", help="golden JSON for --verify-impl")
    args = ap.parse_args()
    if args.verify_impl:
        if not args.goldens:
            ap.error("--verify-impl needs --goldens")
        return verify_impl(args)
    if not (args.out_json and args.out_npz):
        ap.error("--out-json and --out-npz are required when generating")

    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["MMEB_V3_DATA_DIR"] = args.data_basedir  # read at import by dataset_hflocal_path
    args.out_json = os.path.abspath(args.out_json)  # before chdir into the WeMM repo
    args.out_npz = os.path.abspath(args.out_npz)
    eval_root = os.path.abspath(args.eval_root)
    sys.path.insert(0, eval_root)
    os.chdir(eval_root)

    import numpy as np
    import torch
    import yaml
    from PIL import Image
    import PIL
    import transformers
    import tokenizers
    import qwen_vl_utils
    import torchvision
    import datasets as hf_datasets

    torch.set_num_threads(8)

    import src.model.processor as wemm_proc
    from src.arguments import ModelArguments, DataArguments
    from src.data.eval_dataset.base_eval_dataset import AutoEvalPairDataset, generate_cand_dataset
    import src.data.eval_dataset  # noqa: F401  (registers the parsers)
    from src.data.collator.eval_collator import MultimodalEvalDataCollator
    from src.constant.dataset_hflocal_path import EVAL_DATASET_HF_PATH as LOCAL_PATHS
    from src.utils.dataset_utils import load_hf_dataset

    model_args = ModelArguments(model_name=args.model, model_backbone="wemm_embedding",
                                pooling="last", normalize=True)
    data_args = DataArguments(data_basedir=args.data_basedir)  # every image knob at its eval default
    processor = wemm_proc.load_processor(model_args, data_args)
    tok = processor.tokenizer

    # ---- recorders (observe only) -------------------------------------------------------
    rec = {"chat": [], "vision": []}
    orig_apply = processor.apply_chat_template

    def rec_apply(conv, *a, **kw):
        out = orig_apply(conv, *a, **kw)
        rec["chat"].append((conv, out, dict(kw)))
        return out

    processor.apply_chat_template = rec_apply
    orig_pvi = qwen_vl_utils.process_vision_info

    def rec_pvi(conversations, *a, **kw):
        out = orig_pvi(conversations, *a, **kw)
        imgs = out[0]
        rec["vision"].append({"kwargs": {k: v for k, v in kw.items()},
                              "resized_wh": [list(im.size) for im in imgs] if imgs else [],
                              "modes": [im.mode for im in imgs] if imgs else []})
        return out

    qwen_vl_utils.process_vision_info = rec_pvi

    qry_collator = MultimodalEvalDataCollator(processor, model_args, data_args, "qry")
    cand_collator = MultimodalEvalDataCollator(processor, model_args, data_args, "cand")

    # ---- environment facts --------------------------------------------------------------
    bt = json.loads(tok.backend_tokenizer.to_str())
    tpl = processor.chat_template
    tpl_hashes = {k: sha256_bytes(v.encode()) for k, v in tpl.items()} if isinstance(tpl, dict) else {"<str>": sha256_bytes(tpl.encode())}
    file_hashes = {}
    for f in ("chat_template.jinja", "embedding_chat_template.jinja",
              "additional_chat_templates/sentence_transformers.jinja", "tokenizer.json",
              "tokenizer_config.json", "processor_config.json"):
        p = os.path.join(args.model, f)
        if os.path.exists(p):
            file_hashes[f] = sha256_bytes(open(p, "rb").read())
    ip = processor.image_processor
    env = {
        "python": sys.version.split()[0], "platform": platform.platform(),
        "transformers": transformers.__version__, "tokenizers": tokenizers.__version__,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "PIL": PIL.__version__,
        "numpy": np.__version__, "datasets": hf_datasets.__version__,
        "qwen_vl_utils_file": qwen_vl_utils.__file__,
        "processor_class": type(processor).__name__,
        "image_processor_class": type(ip).__name__,
        "tokenizer_class": type(tok).__name__,
        "padding_side": tok.padding_side, "truncation_side": tok.truncation_side,
        "pad_token": tok.pad_token, "pad_token_id": tok.pad_token_id,
        "normalizer": bt.get("normalizer"), "pre_tokenizer": bt.get("pre_tokenizer"),
        "post_processor": bt.get("post_processor"),
        "chat_template_keys_sha256": tpl_hashes, "model_file_sha256": file_hashes,
        "image_processor": {"size": dict(ip.size), "patch_size": ip.patch_size, "merge_size": ip.merge_size,
                            "temporal_patch_size": ip.temporal_patch_size, "resample": int(ip.resample),
                            "image_mean": list(ip.image_mean), "image_std": list(ip.image_std),
                            "rescale_factor": ip.rescale_factor},
        "wemm_image_kwargs": dict(wemm_proc.WEMM_IMAGE_KWARGS),
        "data_args": {k: getattr(data_args, k) for k in ("max_len", "image_resolution", "resize_use_processor",
                                                         "resize_min_pixels", "resize_max_pixels", "image_decay_factor")},
        "eval_root": eval_root, "model": args.model, "data_basedir": args.data_basedir,
    }
    default_tpl = tpl["default"] if isinstance(tpl, dict) else tpl
    env["default_template_matches"] = {f: file_hashes.get(f) == sha256_bytes(default_tpl.encode())
                                       for f in ("chat_template.jinja", "embedding_chat_template.jinja")}
    special = {t: tok.convert_tokens_to_ids(t) for t in (
        "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
        "<|video_pad|>", "<embedding>", "<|endoftext|>")}
    special["user"] = tok("user", add_special_tokens=False)["input_ids"]
    special["a\\nb"] = tok("a\nb", add_special_tokens=False)["input_ids"]
    env["special_ids"] = special

    # ---- smart_resize goldens from the real functions ----------------------------------
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize as hf_smart_resize
    rs_rng = random.Random(7)
    sizes = [(1, 1), (15, 20), (31, 33), (32, 32), (48, 48), (80, 80), (16, 16), (16, 3200), (3200, 16),
             (16, 3201), (1, 200), (1, 201), (100000, 100000), (3000, 3000), (1200, 1600), (700, 1000),
             (20, 1000), (1000, 20), (4, 700), (224, 224), (256, 256), (2896, 2896), (8192, 1), (40000, 250)]
    while len(sizes) < 400:
        h = int(math.exp(rs_rng.uniform(0, math.log(30000))))
        w = int(math.exp(rs_rng.uniform(0, math.log(30000))))
        if max(h, w) / max(1, min(h, w)) <= 200:
            sizes.append((max(1, h), max(1, w)))
    resize_cases = []
    for (mn, mx) in ((64 * 32 * 32, 8192 * 32 * 32), (64 * 32 * 32, TRAIN_MAX_PIXELS), (4 * 32 * 32, 16384 * 32 * 32)):
        for (h, w) in sizes:
            case = {"h": h, "w": w, "min_pixels": mn, "max_pixels": mx}
            for key, fn in (("qwen_vl_utils", qwen_vl_utils.smart_resize), ("transformers", hf_smart_resize)):
                try:
                    case[key] = list(fn(h, w, factor=32, min_pixels=mn, max_pixels=mx))
                except Exception as e:  # noqa: BLE001 - record the error type
                    case[key] = {"error": type(e).__name__}
            resize_cases.append(case)

    samples = []
    npz = {}
    n_code_images = [0]

    def run_one(collator, example, *, sid, image_refs, extra, want_codes=False):
        """Run the WeMM collator on a batch of one example and capture everything."""
        rec["chat"].clear()
        rec["vision"].clear()
        t0 = time.time()
        outputs, _infos = collator([example])
        dt = time.time() - t0
        assert len(rec["chat"]) == 1, (sid, len(rec["chat"]))
        conv, rendered, tpl_kw = rec["chat"][0]
        ids = outputs["input_ids"][0].tolist()
        mask = outputs["attention_mask"][0].tolist()
        assert all(m == 1 for m in mask), sid
        conv_json = []
        img_i = 0
        for msg in conv:
            content = []
            for item in msg["content"]:
                if item.get("type") == "image":
                    it = {k: v for k, v in item.items() if k != "image"}
                    it = {"type": "image", "image": image_refs[img_i], **{k: v for k, v in it.items() if k != "type"}}
                    img_i += 1
                    content.append(it)
                else:
                    content.append(dict(item))
            conv_json.append({"role": msg["role"], "content": content})
        grid = outputs.get("image_grid_thw")
        grids = grid.tolist() if grid is not None else []
        images = []
        if grids:
            pv = outputs["pixel_values"].to(torch.float32).numpy()
            vis = rec["vision"][0]
            off = 0
            for i, g in enumerate(grids):
                n = g[0] * g[1] * g[2]
                arr = pv[off: off + n]
                off += n
                info = {"ref": image_refs[i], "grid_thw": g,
                        "n_image_tokens": n // (processor.image_processor.merge_size ** 2),
                        "resized_wh": vis["resized_wh"][i], "pixel": px_stats(arr)}
                if want_codes and n_code_images[0] < PIXEL_CODE_MAX_IMAGES:
                    codes = pixel_codes(arr)
                    assert codes is not None, f"{sid}: pixel_values are not (k-127.5)/127.5 codes"
                    key = f"pxcode__{sid.replace('/', '__')}__{i}"
                    npz[key] = codes
                    info["npz_codes"] = key
                    n_code_images[0] += 1
                images.append(info)
            assert off == pv.shape[0], sid
        assert ids.count(special["<|image_pad|>"]) == sum(im["n_image_tokens"] for im in images), sid
        rec_ = {
            "id": sid, **extra, "conv": conv_json, "rendered": rendered,
            "chat_template_kwargs": {k: v for k, v in tpl_kw.items()},
            "input_ids_rle": rle(ids), "n_tokens": len(ids), "last_id": ids[-1],
            "image_grid_thw": grids, "images": images, "seconds": round(dt, 3),
        }
        samples.append(rec_)
        return rec_

    # ---- MMEB image tasks ---------------------------------------------------------------
    with open(args.yaml) as f:
        task_cfgs = yaml.safe_load(f)
    only = [t for t in args.tasks.split(",") if t]
    image_root_rel = None
    for task, cfg in task_cfgs.items():
        if only and task not in only:
            continue
        cfg = dict(cfg)
        image_root_rel = cfg["image_root"]
        cfg["image_root"] = os.path.join(args.data_basedir, cfg["image_root"])
        parser = cfg["dataset_parser"]
        local_path, subset, split = LOCAL_PATHS[task]
        raw = load_hf_dataset((local_path, subset, split, "local"))
        n_rows = min(args.rows_per_task, raw.num_rows)
        raw = raw.select(range(n_rows))
        qry_ds, corpus = AutoEvalPairDataset.instantiate(
            model_args=model_args, data_args=data_args, num_sample_per_subset=n_rows, **cfg)
        assert len(qry_ds) == n_rows, (task, len(qry_ds), n_rows)
        cand_ds = generate_cand_dataset(qry_ds, corpus)

        # query rows: first, middle, longest qry_text (distinct)
        lens = [len(raw[i]["qry_text"] or "") for i in range(n_rows)]
        picks = []
        for i in (0, n_rows // 2, int(np.argmax(lens)), n_rows - 1, 1, 2):
            if i not in picks:
                picks.append(i)
            if len(picks) == args.queries_per_task:
                break
        for qi in picks:
            r = raw[qi]
            ex = qry_ds[qi]
            refs = []
            qimg = ex["query_image"]
            if isinstance(qimg, list) and qimg and isinstance(qimg[0], dict):
                refs = [os.path.relpath(p, cfg["image_root"]) for p in qimg[0]["paths"]]
            extra = {"kind": "mmeb", "task": task, "parser": parser, "side": "qry", "row_index": qi,
                     "raw": {k: r.get(k) for k in ("qry_inst", "qry_text", "qry_img_path")},
                     "parser_text": ex["query_text"][0]}
            s = run_one(qry_collator, ex, sid=f"mmeb/{task}/qry/{qi}", image_refs=refs, extra=extra)
            for im in s["images"]:
                p = os.path.join(cfg["image_root"], im["ref"])
                with Image.open(p) as im0:
                    im["orig_wh"], im["orig_mode"], im["format"] = list(im0.size), im0.mode, im0.format
                im["file_sha256"] = sha256_bytes(open(p, "rb").read())

        # candidates: map cand_name -> first (row, j) exactly like generate_cand_dataset
        first = {}
        for ri in range(len(qry_ds)):
            row = qry_ds[ri]
            for j, name in enumerate(row["dataset_infos"]["cand_names"]):
                first.setdefault(name, (ri, j))
        names = [d["cand_name"] for d in cand_ds["dataset_infos"]]
        chosen = [0, len(names) - 1]
        if task == "TextVQA":  # make sure an unstripped candidate is covered
            for k, nm in enumerate(names):
                if nm != nm.strip():
                    chosen = [k, 0]
                    break
        chosen = list(dict.fromkeys(chosen))[: args.cands_per_task]
        for k in chosen:
            ex = cand_ds[k]
            ri, j = first[names[k]]
            r = raw[ri]
            refs = []
            cimg = ex["cand_image"]
            if isinstance(cimg, list) and cimg and isinstance(cimg[0], dict):
                refs = [os.path.relpath(p, cfg["image_root"]) for p in cimg[0]["paths"]]
            tgt_text = list(r["tgt_text"])
            tgt_img = list(r["tgt_img_path"]) if r.get("tgt_img_path") is not None else None
            extra = {"kind": "mmeb", "task": task, "parser": parser, "side": "cand", "cand_index": k,
                     "row_index": ri, "row_cand_index": j,
                     "raw": {"tgt_inst": r.get("tgt_inst"), "tgt_text": tgt_text[j],
                             "tgt_img_path": tgt_img[j] if tgt_img else None,
                             "row_first_tgt_text": tgt_text[0]},
                     "parser_text": ex["cand_text"][0]}
            s = run_one(cand_collator, ex, sid=f"mmeb/{task}/cand/{k}", image_refs=refs, extra=extra)
            for im in s["images"]:
                p = os.path.join(cfg["image_root"], im["ref"])
                with Image.open(p) as im0:
                    im["orig_wh"], im["orig_mode"], im["format"] = list(im0.size), im0.mode, im0.format
                im["file_sha256"] = sha256_bytes(open(p, "rb").read())
        print(f"[goldens] {task}: {len(picks)} qry + {len(chosen)} cand (rows={n_rows}, cands={len(names)})", flush=True)

    # ---- synthetic ----------------------------------------------------------------------
    syn_images = {} if args.skip_synthetic else make_synthetic_images()
    for name, (b, desc) in syn_images.items():
        npz[f"img__{name}"] = np.frombuffer(b, dtype=np.uint8)
    syn_meta = {name: {"desc": desc, "n_bytes": len(b), "sha256": sha256_bytes(b)} for name, (b, desc) in syn_images.items()}

    def qexample(text, image_names=(), resolutions=None):
        if image_names:
            img = {"bytes": [syn_images[n][0] for n in image_names], "paths": [None] * len(image_names),
                   "resolutions": resolutions or [None] * len(image_names)}
            return {"query_text": [text], "query_image": img, "dataset_infos": {"label_name": "x", "cand_names": ["x"]}}
        return {"query_text": [text], "query_image": [None], "dataset_infos": {"label_name": "x", "cand_names": ["x"]}}

    def syn(sid, text, image_names=(), want_codes=False, note=""):
        refs = [f"synthetic/{n}" for n in image_names]
        extra = {"kind": "synthetic", "parser_text": text, "image_names": list(image_names), "note": note}
        s = run_one(qry_collator, qexample(text, image_names), sid=sid, image_refs=refs, extra=extra, want_codes=want_codes)
        for im, n in zip(s["images"], image_names):
            with Image.open(io.BytesIO(syn_images[n][0])) as im0:
                im["orig_wh"], im["orig_mode"], im["format"] = list(im0.size), im0.mode, im0.format
            im["file_sha256"] = syn_meta[n]["sha256"]
        return s

    if not args.skip_synthetic:
        LT = long_text(tok)
        syn("syn/text_simple", "Hello world")
        syn("syn/text_inner_newline", "Q:is the photo in color\nA:yes\nQ:is it daytime\nA:no")
        syn("syn/text_double_newline", "para one\n\npara two\n\n\npara three")
        syn("syn/text_edges", "\n\n  leading and trailing whitespace \n\n")
        syn("syn/text_space_newline_crlf", "a \nb\r\nc\r\n\r\nd \n\n e")
        syn("syn/text_unicode_nfc", "Café vs Café; Å; ẛ̣; 日本語テキスト; "
                                    "한국어; Ελληνικά; עִבְרִית")
        syn("syn/text_emoji", "I ❤️ \U0001F355 \U0001F468‍\U0001F469‍\U0001F467‍\U0001F466 "
                              "\U0001F3F3️‍\U0001F308 flags \U0001F1FA\U0001F1F8 done")
        syn("syn/text_empty", "")
        syn("syn/text_whitespace_only", " \n\t 　 ")
        syn("syn/text_special_tokens_literal", "before <|im_end|> middle <embedding> after <|endoftext|> end")
        syn("syn/text_media_tokens_literal", "Look <image> at <|image_1|> this <|video_pad|> now")
        syn("syn/text_nbsp_tabs", "tab\tseparated nbsp  double  space")
        syn("syn/text_trailing_space_newline", "ends with space newline \n")
        syn("syn/text_long_9k", LT, note="text-only > 8192 tokens: eval truncates (max_length=8192)")
        syn("syn/image_only_empty_text", "", ["rgb_jpeg_300x200"])
        syn("syn/image_only_placeholder", IMAGE_PAD, ["rgb_jpeg_300x200"])
        syn("syn/image_text_no_placeholder", "Describe this image.", ["rgb_jpeg_300x200"])
        syn("syn/image_text_placeholder", IMAGE_PAD + "\nRepresent the given image with the following question: What is this?\n",
            ["rgb_jpeg_300x200"])
        syn("syn/text_then_image", "Compare this: " + IMAGE_PAD + " with the caption", ["gray_png_97x61"])
        syn("syn/two_images_two_placeholders", "First " + IMAGE_PAD + " second " + IMAGE_PAD + " end",
            ["tiny_png_20x15", "gray_png_97x61"])
        syn("syn/two_images_no_placeholder", "Two images.", ["tiny_png_20x15", "gray_png_97x61"])
        syn("syn/two_images_one_placeholder", IMAGE_PAD + " only one slot", ["tiny_png_20x15", "gray_png_97x61"])
        # (no "<|video_pad|>" here: with an image attached WeMM would route the image to the video path)
        syn("syn/image_media_tokens_interleaved", IMAGE_PAD + " see <image> here <|image_1|> ok", ["tiny_png_20x15"])
        syn("syn/image_long_text_9k", IMAGE_PAD + "\n" + LT + "\n", ["tiny_png_20x15"],
            note="image + >8192 text tokens: eval does not truncate multimodal inputs")
        q = IMAGE_PAD + "\nRepresent the given image.\n"
        for n in ("tiny_png_20x15", "rgb_jpeg_300x200", "gray_png_97x61", "rgba_png_128x80", "palette_png_90x60",
                  "cmyk_jpeg_64x64", "exif6_jpeg_120x80", "bilevel_png_64x48"):
            syn(f"syn/pixels/{n}", q, [n], want_codes=True)
        for n in ("wide_png_1000x20", "tall_png_20x1000", "rounding_jpeg_1000x700", "jpeg_1600x1200", "big_jpeg_3000x3000"):
            syn(f"syn/pixels/{n}", q, [n])
        # training resolution: same real function, WEMM_IMAGE_KWARGS max_pixels patched in place
        saved = dict(wemm_proc.WEMM_IMAGE_KWARGS)
        try:
            wemm_proc.WEMM_IMAGE_KWARGS["max_pixels"] = TRAIN_MAX_PIXELS
            for n in ("tall_png_20x1000", "rounding_jpeg_1000x700", "jpeg_1600x1200", "big_jpeg_3000x3000", "rgb_jpeg_300x200"):
                s = syn(f"syn/pixels_train1280/{n}", q, [n], note="WEMM_IMAGE_KWARGS['max_pixels']=1280*32*32")
                s["max_pixels"] = TRAIN_MAX_PIXELS
        finally:
            wemm_proc.WEMM_IMAGE_KWARGS.clear()
            wemm_proc.WEMM_IMAGE_KWARGS.update(saved)

        # padded batch: right padding, pixel_values concatenated in sample order
        rec["chat"].clear(); rec["vision"].clear()
        batch = [qexample(IMAGE_PAD + "\nWhat is shown?\n", ["tiny_png_20x15"]), qexample("short text"),
                 qexample("a somewhat longer text-only query for the padding check")]
        outs, _ = qry_collator(batch)
        samples.append({
            "id": "syn/batch_padding", "kind": "synthetic_batch",
            "parser_texts": [b["query_text"][0] for b in batch],
            "rendered": [c[1] for c in rec["chat"]],
            "input_ids_rle": [rle(r) for r in outs["input_ids"].tolist()],
            "attention_mask_rle": [rle(r) for r in outs["attention_mask"].tolist()],
            "image_grid_thw": outs["image_grid_thw"].tolist(),
            "pixel_values_sha256": sha256_bytes(outs["pixel_values"].to(torch.float32).numpy().tobytes()),
        })

    golden = {
        "format": GOLDEN_FORMAT,
        "generated_by": "src/openembed/tools/gen_prompt_goldens.py",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "env": env,
        "image_root_rel": image_root_rel,
        "synthetic_images": syn_meta,
        "smart_resize_cases": resize_cases,
        "samples": samples,
    }
    with open(args.out_json, "w") as f:
        json.dump(golden, f, ensure_ascii=False, indent=0, separators=(",", ":"))
    np.savez_compressed(args.out_npz, **npz)
    print(f"[goldens] wrote {len(samples)} samples -> {args.out_json} ({os.path.getsize(args.out_json)/1e6:.2f} MB), "
          f"{args.out_npz} ({os.path.getsize(args.out_npz)/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
