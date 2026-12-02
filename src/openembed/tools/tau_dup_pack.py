#!/usr/bin/env python3
"""tau_dup calibration, step 1 of 3: a pack of REAL training rows per dataset, for offline embedding.

Why. WeMM's duplicate-aware mask needs ``tau_src`` / ``tau_tgt`` (``openembed.losses.LossConfig``); the paper does not
give them (recipe §15.7). The supplement (§8) says: measure the similarity distributions of positives, known
negatives and duplicates on held-out training samples, then pick a conservative threshold. This tool produces the
samples; ``tau_dup_embed.py`` (official WeMM-Embedding-2B, GPU) embeds them; ``tau_dup_calibrate.py`` picks tau.

What a pack holds. For every dataset, ``--rows`` training rows read exactly like the loader reads them
(card -> current manifest -> contamination gate + dedup skip list -> adapter -> ``negatives.select_negatives``),
taken from the END of the manifest (the loader permutes shards per epoch, so the last shards are as
representative as any and are the ones smoke runs are least likely to have touched). Every query / positive /
explicit negative is rendered with the TRAINING prompt builders (``prompt_format.build_query_text`` /
``build_candidate_text``: the WeMM parser strings, cleaned) but NOT tokenized: the GPU side applies the
checkpoint's own chat template, so the embeddings are the official model's on the official contract. Images are
kept as their original bytes; ``meta.json`` carries the geometry's image budget (``image_max_pixels`` =
``image_max_tokens * 32 * 32``) so the GPU side resizes like the training processor does.

Rows also carry the exact keys the loss uses (``q_key`` = mask (c), ``c_key`` = mask (b), ``group_key``,
``record_key``) so the analysis can separate exact duplicates (already masked) from what tau has to catch.

Output: ``<out>/<slug>.tar`` = ``rows.jsonl`` + ``meta.json`` + ``images/<sha256[:16]>.img``; with ``--upload``
every tar is also copied to ``<upload>/<slug>.tar``.

    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 python3 src/openembed/tools/tau_dup_pack.py --out /tmp/tau_pack --rows 512 \\
        --upload gs://openembed-release/v1/v2data/tau_dup/pack [--datasets a/b ...]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import hashlib
import io
import json
import os
import sys
import tarfile
import time
import traceback
from typing import Any

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed import streams as S  # noqa: E402
from openembed.contamination import blocklist as BL  # noqa: E402
from openembed.datasets_tree import gcs as G  # noqa: E402
from openembed.datasets_tree import layout as L  # noqa: E402
from openembed.geometry import load_geometry_table  # noqa: E402
from openembed.loader import load_label_vocab  # noqa: E402
from openembed.processor import DocLimits, candidate_parser_kind, query_parser_kind  # noqa: E402
from openembed.registry import load_registry_module  # noqa: E402
from openembed.tools.sample_examples import Context, ShardHeads, _manifest_lines, make_gate, resolve_source  # noqa: E402

DEFAULT_REGISTRY = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
DEFAULT_GEOMETRIES = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
PIXELS_PER_TOKEN = 32 * 32                 # Qwen3.5 vision: patch 16, merge 2

# One representative per modality signature and negative kind, plus the datasets whose in-batch candidate
# space is known to be crowded (labels, short answers, captions of shared images).
DEFAULT_DATASETS = (
    "mmeb/ImageNet-1K", "mmeb/SUN397", "mmeb/N24News", "mmeb/HatefulMemes",                     # classification
    "mmeb/OK-VQA", "mmeb/DocVQA", "mmeb/ChartQA", "mmeb/GQA", "mmeb/Visual7W",                   # QA (short answers)
    "enrich/qa_attribute", "ext/cauldron_vqav2",                                                   # QA, multi-row records
    "mmeb/MSCOCO_t2i", "mmeb/VisualNews_t2i", "mmeb/VisDial", "enrich/ret", "doc/docvqa_q2page",  # t>i
    "mmeb/MSCOCO_i2t", "enrich/cap_dense",                                                         # i>t
    "mmeb/CIRR", "edit/scaleedit", "grd/refexp_crop",                                              # it>i
    "mmeb/NIGHTS", "mmeb/WebQA", "grd/refexp_matching",                                            # i>i, t>it, it>it
    "text/msmarco_passage", "text/quora_dup", "text/allnli",                                       # t>t
    "enrich/cap_web",                                                                              # weak t>i
)


class ClientLister:
    """streams.Lister over the Python GCS client (fast on the TPU hosts)."""

    def glob(self, pattern: str) -> list[tuple[str, int]]:
        return sorted(G.list_objects(pattern))

    def read_text(self, uri: str) -> str | None:
        return G.read_text(uri)


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def _sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


@dataclasses.dataclass
class Pack:
    rows: list[dict] = dataclasses.field(default_factory=list)
    images: dict[str, bytes] = dataclasses.field(default_factory=dict)

    def image(self, data: bytes) -> str:
        name = _sha16(data) + ".img"
        self.images.setdefault(name, data)
        return name


def build_row(spec, rec: R.RecordV2, *, inst: str, tinst: str, qkind: str, ckind: str, pack: Pack) -> dict:
    sig = spec.modality_sig
    q_side, t_side = sig.split(">")
    q_key = N.query_key_for(sig, rec.query_image, rec.query_text)          # raises RecordError if empty
    c_key = N.candidate_key_for(sig, rec.target_image, rec.target_text)

    def cand_item(text: str) -> str:                                         # == processor.process
        if t_side == "t":
            return pf.build_candidate_text(ckind, text)
        if t_side == "i":
            return pf.build_candidate_text(ckind, "", tinst, None, "")
        return pf.build_candidate_text(ckind, text, tinst, None, text)

    q_text = pf.build_query_text(qkind, inst, rec.query_text if "t" in q_side else "")
    t_img = [pack.image(rec.target_image)] if "i" in t_side else []
    sel = N.select_negatives(spec, rec)                                      # mined side-cars are not joined here
    negatives = []
    for text in sel.texts:
        shared = t_side == "it"                                              # it>it / t>it: text + the row's target image
        negatives.append({"text": cand_item(text), "images": t_img if shared else [], "kind": "text",
                          "c_key": int(N.candidate_key_for(sig, rec.target_image if shared else b"", text)),
                          "raw": text})
    for data in sel.images:
        negatives.append({"text": cand_item(""), "images": [pack.image(data)], "kind": "image",
                          "c_key": int(N.candidate_key_for(sig, data, "")), "raw": ""})
    return {"record_key": int(rec.record_key), "group_key": int(rec.group_key), "target_key": int(rec.target_key),
            "provenance": rec.provenance, "q_key": int(q_key), "c_key": int(c_key),
            "query": {"text": q_text, "images": [pack.image(rec.query_image)] if "i" in q_side else [],
                      "raw": rec.query_text},
            "positive": {"text": cand_item(rec.target_text), "images": t_img, "raw": rec.target_text},
            "negatives": negatives, "neg_stats": dict(sel.stats)}


def pack_dataset(spec, ctx: Context, geometries, *, rows_wanted: int, out_dir: str, upload: str | None) -> dict:
    t0 = time.time()
    slug = L.slug(spec.name)
    out: dict[str, Any] = {"dataset": spec.name, "status": "error"}
    try:
        src = resolve_source(spec, ctx)
        tree_spec = src.pop("tree_spec")
        card = src.pop("card")
        spec = src.pop("spec_used")
        manifest = src["manifest"]
        if manifest:
            uris = _manifest_lines(ctx.lister.read_text(manifest) or "")
        else:
            uris = [u for u, _ in ctx.lister.glob(src["registry_source"].split("#")[0])]
        bl, gate = make_gate(spec, tree_spec, ctx)
        g = geometries[spec.geometry]
        lim = DocLimits.from_geometry(g)
        sig = spec.modality_sig
        t_side = sig.split(">")[1]
        inst = ctx.instructions[spec.instruction_key]
        tinst = ctx.instructions[spec.target_instruction_key] if ("i" in t_side and spec.target_instruction_key) else ""
        qkind, ckind = query_parser_kind(spec), candidate_parser_kind(spec)
        pack = Pack()
        counters = {"shards_used": 0, "records_scanned": 0, "blocked": 0, "dedup_skipped_records": 0,
                    "dedup_skipped_rows": 0, "blocklist_unscanned": 0, "src_filtered": 0, "adapter_no_row": 0,
                    "rows_rejected": 0}
        shards_used: list[str] = []
        for uri in reversed(uris):                                           # from the END of the manifest
            counters["shards_used"] += 1
            shards_used.append(uri)
            seen = 0
            n_want = ctx.heads.chunk
            while len(pack.rows) < rows_wanted:
                frames = ctx.heads.frames(uri, n_want)
                if len(frames) <= seen:
                    break                                                    # end of shard
                for ordinal, _off, payload in frames[seen:]:
                    seen += 1
                    counters["records_scanned"] += 1
                    blocked, rows_skip = False, None
                    if bl is not None:
                        try:
                            blocked = bl.is_blocked(uri, ordinal, payload)
                        except BL.BlocklistError as e:
                            if "not scanned" in str(e):
                                counters["blocklist_unscanned"] += 1
                            else:
                                raise
                        dedup = getattr(bl, "dedup_skip", None)
                        if dedup is not None and not blocked:
                            rows_skip = dedup(uri, ordinal, payload)
                    if blocked:
                        counters["blocked"] += 1
                        continue
                    if rows_skip == "all":
                        counters["dedup_skipped_records"] += 1
                        continue
                    skip = set(rows_skip or ())
                    actx = A.AdapterContext().at(uri, ordinal, dict(src["filters"]))
                    recs = list(A.adapt(spec, payload, instructions=ctx.instructions, ctx=actx))
                    if actx.stats.get("skip:src_filter"):
                        counters["src_filtered"] += 1
                        continue
                    if not recs:
                        counters["adapter_no_row"] += 1
                        continue
                    for i, rec in enumerate(recs):
                        if i in skip:
                            counters["dedup_skipped_rows"] += 1
                            continue
                        try:
                            row = build_row(spec, rec, inst=inst, tinst=tinst, qkind=qkind, ckind=ckind, pack=pack)
                        except R.RecordError:
                            counters["rows_rejected"] += 1
                            continue
                        row.update(row_id=len(pack.rows), shard=uri, ordinal=int(ordinal), row_in_record=i,
                                   rows_in_record=len(recs))
                        pack.rows.append(row)
                        if len(pack.rows) >= rows_wanted:
                            break
                    if len(pack.rows) >= rows_wanted:
                        break
                n_want = seen + ctx.heads.chunk
            with ctx.heads._lock:                                            # free the shard's payload cache
                ctx.heads._frames.pop(uri, None)
                ctx.heads._eof.discard(uri)
            if len(pack.rows) >= rows_wanted:
                break
        if not pack.rows:
            raise RuntimeError(f"no training row found (counters={counters})")
        meta = {"dataset": spec.name, "slug": slug, "modality_sig": sig, "wemm_type": spec.wemm_type,
                "task_subtype": spec.task_subtype, "geometry": spec.geometry, "adapter": spec.adapter,
                "image_max_tokens": lim.image_max_tokens, "image_min_tokens": lim.image_min_tokens,
                "image_max_pixels": lim.image_max_tokens * PIXELS_PER_TOKEN,
                "image_min_pixels": lim.image_min_tokens * PIXELS_PER_TOKEN,
                "max_text_tokens": lim.max_text_tokens, "instruction_key": spec.instruction_key, "instruction": inst,
                "target_instruction_key": spec.target_instruction_key, "target_instruction": tinst or None,
                "query_parser_kind": qkind, "candidate_parser_kind": ckind,
                "neg": {"primary": spec.neg_primary, "fallback": spec.neg_fallback, "k_text": int(spec.k_train_text),
                        "k_image": int(spec.k_train_image), "mined_sidecars_joined": False},
                "rows": len(pack.rows), "images": len(pack.images), "shards_used": shards_used,
                "manifest": manifest, "build_id": src.get("build_id"), "card_status": src.get("card_status"),
                "gate": gate, "counters": counters, "registry_rows": int(spec.rows),
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        if N.label_pool_active(spec):
            vocab = load_label_vocab(spec.name)
            meta["label_vocab"] = {"labels": list(vocab.labels), "sha256": vocab.sha256,
                                   "c_keys": [int(N.candidate_key_for(sig, b"", lab)) for lab in vocab.labels]}
        os.makedirs(out_dir, exist_ok=True)
        tar_path = os.path.join(out_dir, f"{slug}.tar")
        with tarfile.open(tar_path, "w") as tf:
            def add(name: str, data: bytes) -> None:
                ti = tarfile.TarInfo(name)
                ti.size = len(data)
                ti.mtime = int(time.time())
                tf.addfile(ti, io.BytesIO(data))
            add("meta.json", json.dumps(meta, ensure_ascii=False, indent=1).encode())
            add("rows.jsonl", ("\n".join(json.dumps(r, ensure_ascii=False) for r in pack.rows) + "\n").encode())
            for name, data in pack.images.items():
                add(f"images/{name}", data)
        size = os.path.getsize(tar_path)
        out.update(status="ok", rows=len(pack.rows), images=len(pack.images), tar=tar_path, bytes=size,
                   shards_used=len(shards_used), counters=counters)
        if upload:
            dest = f"{upload.rstrip('/')}/{slug}.tar"
            G.put_file(tar_path, dest, overwrite=True)
            out["uploaded"] = dest
    except Exception as e:  # noqa: BLE001 - one dataset must not kill the run
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-1500:]
    out["elapsed_s"] = round(time.time() - t0, 1)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default=DEFAULT_REGISTRY)
    ap.add_argument("--geometries", default=DEFAULT_GEOMETRIES)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--out", required=True, help="local directory for the tars")
    ap.add_argument("--upload", default="", help="gs:// prefix that receives every tar")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args(argv)
    mod = load_registry_module(args.registry)
    specs = {s.name: s for s in mod.REGISTRY}
    names = list(args.datasets or DEFAULT_DATASETS)
    missing = [n for n in names if n not in specs]
    if missing:
        raise SystemExit(f"not in the registry: {missing}")
    disabled = [n for n in names if not specs[n].enabled]
    if disabled:
        raise SystemExit(f"disabled datasets: {disabled}")
    geometries = load_geometry_table(args.geometries)
    use_client = os.environ.get("OPENEMBED_GCS_CLIENT", "") == "1"
    lister = ClientLister() if use_client else S.LocalGcloudLister()
    heads = ShardHeads(source=G.Source() if use_client else S.LocalGcloudSource(), chunk=32)
    ctx = Context(instructions=dict(mod.INSTRUCTIONS), geometries=geometries, tok=None, lister=lister, heads=heads,
                  catalog={}, shares={})
    log(f"{len(names)} datasets, {args.rows} rows each, source={'client' if use_client else 'gcloud'} -> {args.out}"
        + (f" (+ upload {args.upload})" if args.upload else ""))
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.threads) as ex:
        futs = {ex.submit(pack_dataset, specs[n], ctx, geometries, rows_wanted=args.rows, out_dir=args.out,
                          upload=args.upload or None): n for n in names}
        for fut in cf.as_completed(futs):
            r = fut.result()
            results.append(r)
            if r["status"] == "ok":
                log(f"[ok] {r['dataset']}: {r['rows']} rows, {r['images']} images, {r['bytes'] / 1e6:.0f} MB, "
                    f"{r['shards_used']} shard(s), {r['elapsed_s']}s")
            else:
                log(f"[ERROR] {r['dataset']}: {r['error']}")
    summary = {"created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "rows_per_dataset": args.rows,
               "results": sorted(results, key=lambda r: r["dataset"])}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=1, ensure_ascii=False)
    if args.upload:
        G.put_file(os.path.join(args.out, "summary.json"), f"{args.upload.rstrip('/')}/summary.json", overwrite=True)
    bad = [r["dataset"] for r in results if r["status"] != "ok"]
    log(f"done: {len(results) - len(bad)} ok, {len(bad)} failed {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
