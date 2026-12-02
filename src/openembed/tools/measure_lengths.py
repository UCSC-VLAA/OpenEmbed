#!/usr/bin/env python3
"""Measure document / token / image distributions per dataset and size the static geometries.

For every enabled registry dataset a bounded sample (<= ``--max-records`` raw records from >= 3 spread
shards, <= ``--max-bytes`` bytes, read-only streaming, nothing cached on disk) goes through the REAL
adapters and ``SampleProcessor`` in sizes-only mode (image headers -> smart_resize grids; no pixel
decode) at both visual budgets (1024 and 1280 merged tokens per image;
budgets: 1024 = default for every image geometry except the document / chart ``*_doc`` geometries,
whose default is 1280; the other value is the alternative table). Per dataset it records query / positive / negative document
tokens, image tokens per image, per-row totals, and a bootstrap of R-row steps (default R = 512 per
host) with the step-level effects the packer applies (label pools partitioned over hosts, natural
duplicate positives merged, per-row image sharing). Per geometry it derives the capacities (bins x L,
max_docs, C, vision bucket slots) from the member datasets' p99 steps, grows them until the REAL packer
ships every measured step, and estimates per-chip HBM and the micro-batches a 4096-pair step needs with
a TPU memory model fitted to measured peaks.

Outputs: ``--json`` (all statistics), ``--markdown`` (tables for the report) and, with
``--write-geometries``, ``configs/openembed/geometries_stage1.py``.

    python3 src/openembed/tools/measure_lengths.py --workers 8
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import dataclasses
import json
import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import prompt_format as pf  # noqa: E402
from openembed import streams as S  # noqa: E402
from openembed.geometry import IMAGE_DOC_TEMPLATE_TOKENS, MIN_TEXT_RESERVE, PATCHES_PER_TOKEN, Geometry, \
    default_bucket_lengths  # noqa: E402
from openembed.processor import DocLimits, RowRejected, SampleProcessor  # noqa: E402
from openembed.registry import GEOMETRY_IDS, DatasetSpec, geometry_family, load_registry_module, registry_hash  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

MEASURED_BUDGETS = (1024, 1280)
VISUAL_BUDGETS = (1024, 1280)      # regular image geometries: 1024 default (2026-09-15), 1280 alternative
DOC_BUDGETS = (1280, 1024)         # *_doc geometries (document / chart datasets): 1280 default, 1024 alternative
BIN_LEN = {"t2t": 2048, "it2t": 4096, "t2i": 4096, "it2i": 4096, "it2i_large": 4096,
           "it2t_doc": 4096, "t2i_doc": 4096, "t2i_hn": 4096, "it2i_hn": 4096}
# Length tiers keep their parent's bin length: only the NUMBER of bins shrinks, so a row that fits the parent
# still fits the tier and the packer code path is identical (registry SMALL_TIER owns the membership).
BIN_LEN.update({f"{g}_s": L for g, L in list(BIN_LEN.items()) if not g.endswith(("_hn", "_doc"))})
SLOT_GROUP = 4                     # vision slots per shard come in lax.map groups of 4 (empty groups are skipped)


def budgets_for(gid: str) -> tuple[int, ...]:
    return DOC_BUDGETS if geometry_family(gid).endswith("_doc") else VISUAL_BUDGETS


# --------------------------------------------------------------------------- TPU memory model
# From TPU benchmarks (v5p chip, 95.7 GiB HBM). Linear fits (intercept GiB, slope MiB/token)
# through the s7 runtime HBM peaks of the full 24-layer LoRA stack (remat full, C=32, 4 chips); they reproduce
# every s9 "est. LLM peak HBM" within 1 GiB (e.g. IT->T 1024-token images 143,360 tok/chip flash -> 75 GiB,
# 1280 -> 92 GiB). s9 switches to flash above 90 GiB and counts 92 GiB as no fit, hence FIT_GIB.
HBM_GIB = 95.7
FIT_GIB = 90.0
MEM_FITS = {
    ("xla", 1024): (4.30, 0.5125),     # L=1024: 16 bins 12.5 GiB, 64 bins 37.1 GiB
    ("xla", 4096): (5.10, 0.6969),     # L=4096: 16 bins 49.7 GiB, 24 bins 72.0 GiB
    ("flash", 1024): (4.20, 0.5187),   # L=1024: 12.5 / 37.4 GiB
    ("flash", 4096): (5.80, 0.4969),   # L=4096: 37.6 / 53.5 GiB
}
RULE_OF_THUMB = {"params_gib": 3e9 / 2 ** 30, "xla": 0.68, "flash": 0.45}   # s10 item 7 (MiB/token)
VIT_PATCHES_PER_S = ((1024, 273_448), (2048, 211_671), (4096, 148_840), (5120, 128_320), (8192, 85_260))  # s8 bf16 XLA


def hbm_gib(tokens_per_chip: float, bin_len: int, attn: str) -> float:
    (a1, s1), (a4, s4) = MEM_FITS[(attn, 1024)], MEM_FITS[(attn, 4096)]
    w = min(max((bin_len - 1024) / 3072, 0.0), 1.0)
    return (a1 + w * (a4 - a1)) + (s1 + w * (s4 - s1)) * tokens_per_chip / 1024


def max_tokens_per_chip(bin_len: int, attn: str, fit_gib: float = FIT_GIB) -> float:
    (a1, s1), (a4, s4) = MEM_FITS[(attn, 1024)], MEM_FITS[(attn, 4096)]
    w = min(max((bin_len - 1024) / 3072, 0.0), 1.0)
    return (fit_gib - (a1 + w * (a4 - a1))) * 1024 / (s1 + w * (s4 - s1))


def vit_patches_per_s(patches: int) -> float:
    xs = [p for p, _ in VIT_PATCHES_PER_S]
    ys = [v for _, v in VIT_PATCHES_PER_S]
    return float(np.interp(math.log2(patches), [math.log2(x) for x in xs], ys))


def memory_fit(geo: Geometry, *, it_to_i: bool, image_negatives: bool) -> dict:
    """Per-chip LLM tokens, estimated HBM (s7 fits) and the micro-batches one step needs at FIT_GIB."""
    S = geo.n_shards
    tpc = geo.tokens / S
    L = geo.bin_len
    xla, flash = hbm_gib(tpc, L, "xla"), hbm_gib(tpc, L, "flash")
    if xla <= FIT_GIB:
        attn, mb = "xla", 1
    elif flash <= FIT_GIB:
        attn, mb = "flash", 1
    else:
        attn, mb = "flash", int(math.ceil(tpc / max_tokens_per_chip(L, "flash")))
    rows_one_step = geo.rows if mb == 1 else \
        int(geo.rows * max_tokens_per_chip(L, "flash") / tpc) // S * S
    vit = [{"patches": p, "slots_per_chip": n // S, "patches_per_chip": (n // S) * p,
            "fwd_s_per_chip_if_full": round((n // S) * p / vit_patches_per_s(p), 2)} for p, n in geo.vision_buckets]
    rule = RULE_OF_THUMB["params_gib"] + RULE_OF_THUMB[attn] * tpc / 1024
    tpu_guidance = []
    if it_to_i:
        tpu_guidance.append("IT->I")
    if image_negatives:
        tpu_guidance.append("image hard negatives")
    if geo.image_max_tokens > 1024 and geo.vision_buckets:
        tpu_guidance.append(f"{geo.image_max_tokens}-token images")
    return {"tokens_per_chip": tpc, "hbm_gib_xla": round(xla, 1), "hbm_gib_flash": round(flash, 1),
            "hbm_gib_rule_of_thumb": round(rule, 1), "attention": attn, "fits_one_step": mb == 1,
            "micro_batches": mb, "rows_per_host_one_step": rows_one_step, "vit": vit,
            "vit_fwd_s_per_chip_if_full": round(sum(v["fwd_s_per_chip_if_full"] for v in vit), 2),
            "s10_guidance_needs_gradcache": tpu_guidance}
TEXT_RESERVE = 128
COMPACT_ROWS = 600          # rows per dataset/budget kept for packing validation


def _log(msg: str) -> None:
    print(f"[measure {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================================== statistics
def pct(values: Sequence[float]) -> dict:
    if not len(values):
        return {"n": 0}
    a = np.asarray(values, dtype=np.float64)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "p50": float(np.percentile(a, 50)),
            "p95": float(np.percentile(a, 95)), "p99": float(np.percentile(a, 99)), "max": float(a.max())}


@dataclass
class RowStat:
    q_tokens: int
    pos_tokens: int
    pos_key: int
    neg_tokens: list[int]
    neg_keys: list[int]
    image_tokens: list[int]          # unique images of the row
    q_image_tokens: int
    t_image_tokens: int
    q_text_cut: int
    label_index: int = -1
    compact: list = field(default_factory=list)   # docs + images for packing validation (see compact_row)

    @property
    def tokens(self) -> int:
        return self.q_tokens + self.pos_tokens + sum(self.neg_tokens)


def compact_row(row, key_ids: dict) -> list[int]:
    """``[label_index, n_images, *image_tokens, n_docs, *(tokens, image_index, key_id, role) per doc]``.

    ``key_id`` numbers distinct candidate keys within the dataset sample (natural duplicates such as
    "yes" answers or label strings share an id); queries get -1. One image per document at most."""
    slots = list(row.images)
    out = [int(row.label_index), len(slots)] + [int(row.images[k].n_tokens) for k in slots]
    docs = row.docs()
    out.append(len(docs))
    for d in docs:
        img = slots.index(d.image_slots[0]) if d.image_slots else -1
        kid = -1 if d.role == 0 else key_ids.setdefault(d.c_key, len(key_ids))
        out.extend((int(d.n_tokens), img, kid, int(d.role)))
    return out


def measure_rows(spec: DatasetSpec, instructions: Mapping[str, str], tok, recs: Sequence, budget: int,
                 label_vocab: N.LabelVocab | None = None) -> tuple[list[RowStat], collections.Counter]:
    lim = DocLimits(bin_len=1 << 20, max_text_tokens=1 << 20, image_max_tokens=budget, image_min_tokens=64,
                    max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, instructions, tok, limits={spec.name: lim}, decode_pixels=False,
                           label_vocabs={spec.name: label_vocab} if label_vocab is not None else None)
    out, rej = [], collections.Counter()
    key_ids: dict[int, int] = {}
    for rec in recs:
        try:
            row = proc.process(spec, rec)
        except RowRejected as e:
            rej[e.reason] += 1
            continue
        q_img = sum(row.images[s].n_tokens for s in row.query.image_slots)
        t_img = sum(row.images[s].n_tokens for s in row.positive.image_slots)
        out.append(RowStat(row.query.n_tokens, row.positive.n_tokens, row.positive.c_key,
                           [d.n_tokens for d in row.negatives], [d.c_key for d in row.negatives],
                           [im.n_tokens for im in row.images.values()], q_img, t_img, row.query.text_tokens_cut,
                           row.label_index, compact_row(row, key_ids)))
    return out, rej


def label_doc_tokens(spec: DatasetSpec, instructions, tok, vocab: N.LabelVocab) -> list[int]:
    lim = DocLimits(bin_len=1 << 20, max_text_tokens=1 << 20, image_max_tokens=1280, image_min_tokens=64,
                    max_image_patches=0)
    proc = SampleProcessor({spec.name: spec}, instructions, tok, limits={spec.name: lim}, decode_pixels=False)
    return [proc.label_doc(spec, lab).n_tokens for lab in vocab.labels]


def bootstrap_steps(rows: Sequence[RowStat], R: int, *, n_steps: int = 400, seed: int = 0,
                    label_tokens: Sequence[int] | None = None, label_pool_max: int = 1024, n_hosts: int = 8) -> dict:
    """p50/p95/p99 of one host's step (R rows drawn with replacement) as the packer would build it."""
    if not rows:
        return {}
    rng = np.random.default_rng(seed)
    pos_count = collections.Counter(r.pos_key for r in rows)
    lab = np.asarray(label_tokens if label_tokens is not None else [], dtype=np.int64)
    part = int(math.ceil(min(len(lab), label_pool_max) / n_hosts)) if len(lab) else 0
    part_tokens = int(round(part * (lab.mean() if len(lab) else 0)))
    acc = collections.defaultdict(list)
    for t in range(n_steps):
        idx = rng.integers(len(rows), size=R)
        tokens = patches = images = explicit = 0
        cols_pos = set()
        n_labels_extra = 0
        for k, i in enumerate(idx):
            r = rows[i]
            tokens += r.q_tokens + sum(r.neg_tokens)
            explicit += len(r.neg_tokens)
            patches += 4 * sum(r.image_tokens)
            images += len(r.image_tokens)
            if label_tokens is not None and r.label_index >= 0:
                if r.label_index not in cols_pos:
                    cols_pos.add(r.label_index)
                    n_labels_extra += 1
                    tokens += r.pos_tokens
                continue
            key = r.pos_key if pos_count[r.pos_key] > 1 else (r.pos_key, k)   # natural duplicates only
            if key not in cols_pos:
                cols_pos.add(key)
                tokens += r.pos_tokens
        if label_tokens is not None:
            # labels of this host's partition that are not already positives of its rows
            extra = max(0, part - int(round(n_labels_extra * part / max(len(lab), 1))))
            tokens += int(round(extra * (lab.mean() if len(lab) else 0)))
            cols = len(cols_pos) + extra + explicit
        else:
            cols = len(cols_pos) + explicit
        acc["tokens"].append(tokens)
        acc["patches"].append(patches)
        acc["images"].append(images)
        acc["cols"].append(cols)
        acc["docs"].append(R + cols)
        acc["explicit"].append(explicit)
    out = {k: pct(v) for k, v in acc.items()}
    out["label_partition"] = part
    out["label_partition_tokens"] = part_tokens
    return out


def summarize_rows(rows: Sequence[RowStat]) -> dict:
    return {
        "rows": len(rows),
        "query_tokens": pct([r.q_tokens for r in rows]),
        "positive_tokens": pct([r.pos_tokens for r in rows]),
        "negative_tokens": pct([t for r in rows for t in r.neg_tokens]),
        "negatives_per_row": pct([len(r.neg_tokens) for r in rows]),
        "image_tokens_per_image": pct([t for r in rows for t in r.image_tokens]),
        "query_image_tokens": pct([r.q_image_tokens for r in rows if r.q_image_tokens]),
        "target_image_tokens": pct([r.t_image_tokens for r in rows if r.t_image_tokens]),
        "row_tokens": pct([r.tokens for r in rows]),
        "row_patches": pct([4 * sum(r.image_tokens) for r in rows]),
        "images_per_row": pct([len(r.image_tokens) for r in rows]),
    }


# =========================================================================== sampling
def _spread(n: int, k: int) -> list[int]:
    if k >= n:
        return list(range(n))
    return sorted({round(i * (n - 1) / max(k - 1, 1)) for i in range(k)})


def _src_match(payload: bytes, filters) -> bool:
    if not filters:
        return True
    ex = tp.parse_example(payload)
    for key, want in filters:
        _, vals = ex.get(key, (None, []))
        if not vals or bytes(vals[0]).decode("utf-8", "replace") != want:
            return False
    return True


def sample_raw(shards: Sequence[S.ShardRef], *, max_records: int, max_bytes: int, min_shards: int = 3,
               probe: int = 24) -> tuple[list[tuple[str, int, bytes, tuple]], dict]:
    """First records of spread shards (probing ``#src=`` shards for matches first)."""
    info = {"available_shards": len(shards)}
    candidates = [shards[i] for i in _spread(len(shards), max(min_shards, probe if shards[0].filters else min_shards))]
    if shards[0].filters:
        good = []
        for sh in candidates:
            src = tp.RecordSource(sh.uri)
            try:
                frames = list(tp.iter_tfrecord(src.__enter__(), verify="length", limit=20))
            finally:
                src.close()
            if any(_src_match(p, sh.filters) for p in frames):
                good.append(sh)
            if len(good) >= min_shards:
                break
        candidates = good
    if not candidates:
        return [], dict(info, error="no shard with matching records")
    chosen = candidates[:max(min_shards, 1)] if len(candidates) > min_shards else candidates
    per = int(math.ceil(max_records / len(chosen)))
    items, nbytes = [], 0
    for sh in chosen:
        src = tp.RecordSource(sh.uri)
        n_kept = n_read = 0
        try:
            stream = src.__enter__()
            for o, payload in enumerate(tp.iter_tfrecord(stream, verify="length", limit=per * (4 if sh.filters else 1))):
                n_read += 1
                if not _src_match(payload, sh.filters):
                    continue
                items.append((sh.uri, o, payload, sh.filters))
                nbytes += len(payload)
                n_kept += 1
                if n_kept >= per or nbytes >= max_bytes * (chosen.index(sh) + 1) / len(chosen):
                    break
        except tp.TFRecordError as e:
            info.setdefault("truncated", []).append(f"{sh.uri}: {e}")
        finally:
            src.close()
    info.update(shards_read=[sh.uri for sh in chosen], raw_records=len(items), raw_bytes=nbytes)
    return items, info


def adapt_items(spec: DatasetSpec, instructions, items) -> tuple[list, collections.Counter]:
    recs, stats = [], collections.Counter()
    for uri, o, payload, filters in items:
        ctx = A.AdapterContext().at(uri, o, dict(filters))
        try:
            recs.extend(A.adapt(spec, payload, instructions=instructions, ctx=ctx))
        except Exception as e:  # noqa: BLE001
            stats[f"adapter_exception:{type(e).__name__}"] += 1
        stats.update({k: v for k, v in ctx.stats.items() if k.startswith(("drop:", "invalid:", "skip:")) or k in ("raw", "emit")})
    return recs, stats


# =========================================================================== geometry sizing
def _round_up(x: float, m: int) -> int:
    return int(math.ceil(max(x, 1) / m) * m)


def _synthetic_doc(n_tokens: int, image, role: int, key: int):
    from openembed.processor import Doc
    if image is not None:
        head = [pf.IM_START_ID, pf.USER_ID, pf.VISION_START_ID] + [pf.IMAGE_PAD_ID] * image.n_tokens + [pf.VISION_END_ID]
    else:
        head = [pf.IM_START_ID, pf.USER_ID, pf.NEWLINE_ID]
    n_text = max(1, n_tokens - len(head) - 2)
    ids = np.asarray(head + [1000] * n_text + [pf.IM_END_ID, pf.EMBEDDING_ID], dtype=np.int32)
    return Doc(ids=ids, positions=np.zeros((3, ids.shape[0]), np.int32),
               image_slots=(image.slot_key,) if image is not None else (), role=role, c_key=key,
               doc_key=(key * 1_000_003 + role * 7 + ids.shape[0]) & ((1 << 62) - 1))


def _compact_docs(c: Sequence[int]):
    n_img = c[1]
    p = 2 + n_img
    return c[2:2 + n_img], [tuple(c[p + 1 + 4 * d: p + 5 + 4 * d]) for d in range(c[p])]


def natural_duplicate_keys(compact_rows: Sequence[list]) -> set[int]:
    """Candidate key ids that occur in >= 2 DIFFERENT measured rows (e.g. "yes" answers, label strings)."""
    seen = collections.Counter()
    for c in compact_rows:
        seen.update({kid for _, _, kid, role in _compact_docs(c)[1] if kid >= 0})
    return {k for k, n in seen.items() if n >= 2}


def synthetic_step(name: str, compact_rows: Sequence[list], n_rows: int, rng, budget: int,
                   label_docs_tokens: float | None, n_labels: int, label_pool_max: int, n_hosts: int, *,
                   indices: Sequence[int] | None = None, natural: set[int] | None = None):
    """ProcessedRows (+ label docs) rebuilt from compact rows. Images are unique per drawn row; candidate keys
    are shared only for natural duplicates, so drawing the same measured row twice does not fake dedupe."""
    from openembed.processor import ImageData, ProcessedRow
    salt = N.dataset_seed_int(name) & 0xFFFFFFFF
    natural = natural_duplicate_keys(compact_rows) if natural is None else natural
    idx = rng.integers(len(compact_rows), size=n_rows) if indices is None else indices
    rows = []
    for k, i in enumerate(idx):
        c = compact_rows[int(i)]
        label = c[0]
        img_tokens, docs_c = _compact_docs(c)
        imgs = [ImageData(key=(salt << 24) ^ (k * 64 + j + 1), grid=(1, 2, 2 * t), n_tokens=t, max_tokens=budget)
                for j, t in enumerate(img_tokens)]
        docs = []
        for d, (tok, img, kid, role) in enumerate(docs_c):
            if role == 1 and label >= 0:
                key = (salt << 30) ^ (label + 1)
            elif kid >= 0 and kid in natural:
                key = (salt << 40) ^ (kid + 1)
            else:
                key = (salt << 50) ^ (k * 64 + d + 1)
            docs.append(_synthetic_doc(tok, imgs[img] if img >= 0 else None, role, key))
        rows.append(ProcessedRow(dataset_id=name, record_key=k, provenance="", q_key=k, query=docs[0],
                                 positive=docs[1], negatives=docs[2:], images={im.slot_key: im for im in imgs},
                                 src=(0, 0, k)))
    label_docs = None
    if n_labels:
        part = int(math.ceil(min(n_labels, label_pool_max) / n_hosts))
        label_docs = [_synthetic_doc(int(round(label_docs_tokens or 8)), None, 3, (salt << 30) ^ (int(i) + 1))
                      for i in rng.choice(n_labels, size=part, replace=False)]
    return rows, label_docs


def bucket_need_p99(compact_rows: Sequence[list], R: int, lengths: Sequence[int], *, n_steps: int = 400,
                    seed: int = 0) -> list[float]:
    """p99 over bootstrap R-row steps of the images whose SMALLEST vision bucket is ``k`` (per host; unique
    images per row, no cross-row sharing: conservative)."""
    import bisect
    if not compact_rows:
        return [0.0] * len(lengths)
    K = len(lengths)
    per_row = np.zeros((len(compact_rows), K), dtype=np.int64)
    for i, c in enumerate(compact_rows):
        for t in _compact_docs(c)[0]:
            per_row[i, min(bisect.bisect_left(lengths, PATCHES_PER_TOKEN * int(t)), K - 1)] += 1
    rng = np.random.default_rng(seed)
    tot = np.zeros((n_steps, K), dtype=np.int64)
    for t in range(n_steps):
        tot[t] = per_row[rng.integers(len(compact_rows), size=R)].sum(axis=0)
    return [float(x) for x in np.percentile(tot, 99, axis=0)]


def validate_geometry(geo: Geometry, members: Mapping[str, dict], budget: int, *, n_steps: int = 6,
                      margin: int = 28, n_hosts: int = 8, seed: int = 0) -> dict:
    """Pack synthetic R-row steps of every member through the REAL packer (dry run): ``n_steps`` bootstrap
    steps plus one HOMOGENEOUS step of the member's median-size row (uniform sources such as edit
    generators or document pages really produce such steps; bins then hold floor(L / doc) documents)."""
    from openembed.packer import StepPacker
    worst = {"fill": 1.0, "spilled_bootstrap": 0, "spilled_median": 0}
    rng = np.random.default_rng(seed)
    packer = StepPacker(geo)
    for name, res in sorted(members.items()):
        b = res["budgets"].get(str(budget), {})
        compact = b.get("compact_rows")
        if not compact:
            continue
        lab = res.get("label_doc_tokens") or {}
        natural = natural_duplicate_keys(compact)
        totals = np.asarray([sum(t for t, _, _, _ in _compact_docs(c)[1]) for c in compact])
        median_row = int(np.argsort(totals)[len(totals) // 2])
        plans = [None] * n_steps + [[median_row] * (geo.rows + margin)]
        for t, indices in enumerate(plans):
            rows, label_docs = synthetic_step(name, compact, geo.rows + margin, rng, budget, lab.get("mean"),
                                              res.get("label_vocab", 0), 1024, n_hosts, indices=indices,
                                              natural=natural)
            r = packer.pack(step=t, dataset_id=name, rows=rows, label_docs=label_docs, dry_run=True)
            c = r.batch["meta"]["counts"]
            fill = c["rows_valid"] / geo.rows
            kind = "spilled_median" if indices is not None else "spilled_bootstrap"
            worst[kind] = max(worst[kind], c["images_spilled"])
            if fill < worst["fill"]:
                worst.update(fill=fill, dataset=name, counts=c, dropped=len(r.dropped),
                             kind="median" if indices is not None else "bootstrap")
    return worst


def size_geometry(gid: str, members: Mapping[str, dict], budget: int, *, rows: int, n_shards: int = 4,
                  token_slack: float = 0.03, n_hosts: int = 8, validate: bool = True, max_rounds: int = 80) -> dict:
    """Capacities from the member datasets' bootstrap p99 at ``budget`` (vision slots per bucket: the p99 count
    of images whose smallest bucket it is, max over members), then grown until synthetic steps rebuilt from the
    measured rows ship all R rows through the real packer (bin fragmentation, per-shard document slots and
    per-shard vision slots included). Adds the TPU memory estimate (``memory_fit``)."""
    best = collections.defaultdict(lambda: (0.0, ""))
    for name, res in members.items():
        st = res["budgets"].get(str(budget), {}).get("steps")
        if not st:
            continue
        for k in ("tokens", "patches", "images", "cols", "docs"):
            v = st[k]["p99"]
            if v > best[k][0]:
                best[k] = (v, name)
    if not best:
        return {}
    L = BIN_LEN[gid]
    if budget + IMAGE_DOC_TEMPLATE_TOKENS + MIN_TEXT_RESERVE > L:
        L = _round_up(budget + IMAGE_DOC_TEMPLATE_TOKENS + TEXT_RESERVE, 256)
    has_images = best["patches"][0] > 0
    lengths = default_bucket_lengths(budget)
    need = [0.0] * len(lengths)
    need_by = [""] * len(lengths)
    vit_p99 = (0.0, "")                                    # ViT fwd s/chip of a member's p99 images (empty groups skipped)
    if has_images:
        for name, res in members.items():
            compact = res["budgets"].get(str(budget), {}).get("compact_rows")
            mine = bucket_need_p99(compact or [], rows, lengths, seed=N.dataset_seed_int(name) % (2 ** 31))
            for k, v in enumerate(mine):
                if v > need[k]:
                    need[k], need_by[k] = v, name
            vs = sum(v * p / vit_patches_per_s(p) for v, p in zip(mine, lengths)) / n_shards
            if vs > vit_p99[0]:
                vit_p99 = (vs, name)
    unit = SLOT_GROUP * n_shards
    slots = [_round_up(v * 1.05, unit) if v > 0 else 0 for v in need]
    if has_images and slots[-1] == 0:
        slots[-1] = unit                                   # a full-budget image always has a slot
    n_bins = _round_up(best["tokens"][0] * (1 + token_slack) / L, n_shards)
    cols = _round_up(best["cols"][0] * 1.02, 64)
    max_docs = _round_up(rows + cols, 16 * n_shards)

    def make():
        vb = tuple((p, n) for p, n in zip(lengths, slots) if n > 0) if has_images else ()
        return Geometry(gid, rows=rows, cols=cols, n_bins=n_bins, bin_len=L, max_docs=max_docs, vision_buckets=vb,
                        image_max_tokens=budget, n_shards=n_shards, max_text_tokens=1024)

    geo = make()
    rounds, worst, grown = 0, {"fill": None}, collections.Counter()
    if validate and not geo.problems():
        while True:
            worst = validate_geometry(geo, members, budget, n_hosts=n_hosts)
            if worst["fill"] >= 1.0 or rounds >= max_rounds:
                break
            c = worst["counts"]
            rounds += 1
            grew = False
            if c["cols_valid"] >= cols - 16:
                cols = _round_up(cols * 1.05, 64)
                grown["cols"] += 1
                grew = True
            if c["docs_valid"] >= max_docs - max(16, max_docs // (8 * n_shards)):
                max_docs = _round_up(max_docs * 1.05, 16 * n_shards)
                grown["docs"] += 1
                grew = True
            max_docs = max(max_docs, _round_up(rows + cols, 16 * n_shards))
            for kk, (plen, cap) in enumerate(geo.vision_buckets):     # saturated buckets (any shard can bind)
                if c["images_per_bucket"][kk] >= cap - cap // (2 * n_shards):
                    k = lengths.index(plen)
                    slots[k] = _round_up(slots[k] * 1.06 + 1, unit)
                    grown[f"slots_{plen}"] += 1
                    grew = True
            if c["fill_tokens"] >= 0.9 or not grew:               # tokens bind per shard (fragmentation)
                n_bins = _round_up(n_bins * 1.04 + 1, n_shards)
                grown["bins"] += 1
            geo = make()
    sigs = {res.get("modality_sig", "") for res in members.values()}
    it_to_i = bool(sigs & {"it>i", "i>i", "it>it"})
    image_negs = any((res.get("k_train") or [0, 0])[1] > 0 for res in members.values())
    mem = memory_fit(geo, it_to_i=it_to_i, image_negatives=image_negs)
    mem["vit_fwd_s_per_chip_p99"] = round(vit_p99[0], 2)
    mem["vit_p99_dataset"] = vit_p99[1]
    return {"geometry": geo.to_json(), "problems": geo.problems(), "budget": budget,
            "default": budget == budgets_for(gid)[0], "tokens_host": geo.tokens,
            "binding": {k: {"p99": v[0], "dataset": v[1]} for k, v in best.items()},
            "bucket_need_p99": {str(p): {"images": need[k], "dataset": need_by[k]} for k, p in enumerate(lengths)},
            "members": sorted(members), "memory": mem,
            "validation": {"min_fill": worst["fill"], "growth_rounds": rounds, "grown": dict(grown),
                           "worst_dataset": worst.get("dataset"),
                           "max_images_spilled_bootstrap": worst.get("spilled_bootstrap"),
                           "max_images_spilled_uniform_median_step": worst.get("spilled_median")}}


# =========================================================================== driver
def measure_all(module, *, max_records: int, max_bytes: int, workers: int, rows: int, n_hosts: int,
                datasets: Sequence[str] | None = None, local_overrides: Mapping[str, str] | None = None) -> dict:
    specs = [s for s in module.REGISTRY if s.enabled and (datasets is None or s.name in datasets)]
    instructions = dict(module.INSTRUCTIONS)
    tok = pf.load_tokenizer()
    lister = S.LocalGcloudLister()
    vocab_dir = os.path.join(REPO, "configs", "openembed", "label_vocab")
    results: dict[str, dict] = {}
    raw_cache: dict[tuple, tuple] = {}
    key_locks: dict[tuple, threading.Lock] = collections.defaultdict(threading.Lock)
    lock = threading.Lock()

    def raw_for(spec: DatasetSpec):
        if local_overrides and spec.name in local_overrides:
            spec_src = dataclasses.replace(spec, sources=(local_overrides[spec.name],))
        else:
            spec_src = spec
        key = (spec_src.sources, spec.adapter == "enrich")
        with lock:
            klock = key_locks[key]
        with klock:                                  # enrich families share one raw sample (fetched once)
            if key in raw_cache:
                return raw_cache[key]
            shards = S.resolve_dataset_shards(spec_src, lister)
            cap_records = max_records * 6 if spec.adapter == "enrich" else max_records
            cap_bytes = max_bytes * 3 if spec.adapter == "enrich" else max_bytes
            items, info = sample_raw(shards, max_records=cap_records, max_bytes=cap_bytes)
            if spec.adapter == "enrich":             # only the shared enrich sample is kept (RAM on laptops)
                raw_cache[key] = (items, info)
            return items, info

    def one(spec: DatasetSpec) -> dict:
        t0 = time.time()
        items, info = raw_for(spec)
        n_items = len(items)
        recs, astats = adapt_items(spec, instructions, items)
        del items
        recs = recs[:max_records]
        vocab = None
        label_tokens = None
        if N.label_pool_active(spec):
            path = os.path.join(vocab_dir, spec.name.replace("/", "__") + ".json")
            vocab = N.LabelVocab.load(path)
            label_tokens = label_doc_tokens(spec, instructions, tok, vocab)
        budgets = MEASURED_BUDGETS
        img = "i" in spec.modality_sig
        res = {"geometry": geometry_family(spec.geometry), "modality_sig": spec.modality_sig, "sample": info,
               "adapter": dict(astats), "records": len(recs),
               "rows_per_raw": round(len(recs) / max(n_items, 1), 4), "budgets": {},
               "label_vocab": (len(vocab.labels) if vocab else 0),
               "label_doc_tokens": pct(label_tokens) if label_tokens else None,
               "k_train": [spec.k_train_text, spec.k_train_image]}
        for b in (budgets if img else budgets[:1]):
            rows_stats, rej = measure_rows(spec, instructions, tok, recs, b, vocab)
            res["budgets"][str(b)] = {"rows": summarize_rows(rows_stats), "rejected": dict(rej),
                                      "compact_rows": [r.compact for r in rows_stats[:COMPACT_ROWS]],
                                      "steps": bootstrap_steps(rows_stats, rows, label_tokens=label_tokens,
                                                               n_hosts=n_hosts, seed=N.dataset_seed_int(spec.name) % (2 ** 31))}
        if not img:                                  # text-only: identical at every budget
            for b in budgets[1:]:
                res["budgets"][str(b)] = res["budgets"][str(budgets[0])]
        res["seconds"] = round(time.time() - t0, 1)
        _log(f"{spec.name}: {n_items} raw -> {len(recs)} rows in {res['seconds']}s")
        return res

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futs = {pool.submit(one, s): s.name for s in specs}
        for fut in cf.as_completed(futs):
            name = futs[fut]
            try:
                results[name] = fut.result()
            except Exception as e:  # noqa: BLE001
                _log(f"{name}: FAILED {type(e).__name__}: {e}")
                results[name] = {"error": f"{type(e).__name__}: {e}"}
    return results


def geometry_tables(module, results: Mapping[str, dict], *, rows: int, n_shards: int, n_hosts: int = 8) -> dict:
    out = {}
    for gid in GEOMETRY_IDS:
        members = {n: r for n, r in results.items() if r.get("geometry") == gid and "error" not in r}
        if not members:
            continue
        out[gid] = {}
        for b in budgets_for(gid):
            out[gid][str(b)] = size_geometry(gid, members, b, rows=rows, n_shards=n_shards, n_hosts=n_hosts)
            t = out[gid][str(b)]
            v, m = t.get("validation", {}), t.get("memory", {})
            _log(f"geometry {gid}@{b}: min fill {v.get('min_fill')} after {v.get('growth_rounds')} rounds; "
                 f"{m.get('tokens_per_chip', 0):,.0f} tok/chip, {m.get('attention')}, micro-batches {m.get('micro_batches')}")
    return out


def _f3(d):
    return "-" if not d or not d.get("n") else f"{d['p50']:.0f}/{d['p95']:.0f}/{d['p99']:.0f}"


def render_markdown(results: Mapping[str, dict], tables: Mapping[str, dict], meta: dict) -> str:
    L = []
    L.append(f"Sample: <= {meta['max_records']} raw records / <= {meta['max_bytes'] // (1 << 20)} MB per dataset "
             f"from >= 3 spread shards (read-only GCS streaming, nothing cached); steps bootstrapped at R = "
             f"{meta['rows']} rows per host, {meta['n_hosts']} hosts; registry {meta['registry_hash'][:16]}. "
             "Default visual budget 1024 merged tokens per image; document/chart datasets (`*_doc` geometries) 1280. "
             "The other budget is shown for reference.")
    L.append("")
    L.append("### Per dataset (tokens are whole documents incl. template)")
    L.append("")
    L.append("| dataset | geometry (default budget) | rows | q tok p50/p95/p99 | pos tok p50/p95/p99 | neg tok p50/p99 x negs/row | "
             "img tok/img p50/p95/p99 @1024 | @1280 | row tok p50/p99 (default) | step tok p99 @1024 | @1280 | "
             "images/step p99 |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in sorted(results):
        r = results[name]
        if "error" in r:
            L.append(f"| `{name}` | - | ERROR {r['error'][:60]} ||||||||||")
            continue
        gid = r["geometry"]
        dflt = str(budgets_for(gid)[0])
        bd = r["budgets"].get(dflt) or next(iter(r["budgets"].values()))
        b10, b12 = r["budgets"].get("1024", {}), r["budgets"].get("1280", {})
        rows = bd["rows"]
        neg = rows["negative_tokens"]
        negs = rows["negatives_per_row"]
        neg_s = "-" if not neg.get("n") else f"{neg['p50']:.0f}/{neg['p99']:.0f} x {negs['mean']:.1f}"
        img_default = "i" in r.get("modality_sig", "")
        L.append(f"| `{name}` | {gid} ({dflt if img_default else '-'}) | {rows['rows']} | {_f3(rows['query_tokens'])} | "
                 f"{_f3(rows['positive_tokens'])} | {neg_s} | {_f3(b10.get('rows', {}).get('image_tokens_per_image'))} | "
                 f"{_f3(b12.get('rows', {}).get('image_tokens_per_image'))} | "
                 f"{rows['row_tokens'].get('p50', 0):.0f}/{rows['row_tokens'].get('p99', 0):.0f} | "
                 f"{b10.get('steps', {}).get('tokens', {}).get('p99', 0):,.0f} | "
                 f"{b12.get('steps', {}).get('tokens', {}).get('p99', 0):,.0f} | "
                 f"{bd.get('steps', {}).get('images', {}).get('p99', 0):,.0f} |")
    L.append("")
    L.append(f"### Geometries (R = {meta['rows']} rows/host, {meta['n_shards']} chips/host; HBM from the s7 fits of "
             f"artifacts/tpu_qwen35_kernel_bench.md, one step fits at <= {FIT_GIB:.0f} GiB/chip of {HBM_GIB} GiB)")
    L.append("")
    L.append("| geometry | budget | members | L x n_bins | tokens/chip | max_docs | C | vision slots/host (1K/2K/4K/5.12K patches) | "
             "HBM GiB XLA / flash (s10 rule) | attention | micro-batches | rows/host for one step | ViT fwd s/chip: p99 member / all slots | "
             "binding tokens | packing check | s10 GradCache flags |")
    L.append("|---|---:|---:|---|---:|---:|---:|---|---|---|---:|---:|---|---|---|---|")
    for gid, per_budget in tables.items():
        for b, t in per_budget.items():
            if not t:
                continue
            g, m, v = t["geometry"], t["memory"], t.get("validation", {})
            slots = {p: n for p, n in g["vision_buckets"]}
            slot_s = "/".join(str(slots.get(p, 0)) for p in (1024, 2048, 4096, 5120)) if slots else "-"
            L.append(f"| {gid} | {b}{' (default)' if t.get('default') else ''} | {len(t['members'])} | "
                     f"{g['bin_len']} x {g['n_bins']} | {m['tokens_per_chip']:,.0f} | {g['max_docs']} | {g['cols']} | "
                     f"{slot_s} | {m['hbm_gib_xla']} / {m['hbm_gib_flash']} ({m['hbm_gib_rule_of_thumb']}) | {m['attention']} | "
                     f"{m['micro_batches']} | {m['rows_per_host_one_step']} | "
                     f"{m.get('vit_fwd_s_per_chip_p99', 0)} (`{m.get('vit_p99_dataset') or '-'}`) / {m['vit_fwd_s_per_chip_if_full']} | "
                     f"`{t['binding']['tokens']['dataset']}` | fill {v.get('min_fill')} (+{v.get('growth_rounds', 0)} rounds, "
                     f"spilled p99-steps {v.get('max_images_spilled_bootstrap')}, uniform {v.get('max_images_spilled_uniform_median_step')}) | "
                     f"{', '.join(m['s10_guidance_needs_gradcache']) or '-'} |")
    return "\n".join(L) + "\n"


def write_geometry_config(path: str, tables: Mapping[str, dict], meta: dict) -> None:
    lines = [
        '"""Stage-1 geometry table, generated by src/openembed/tools/measure_lengths.py from measured lengths.',
        "",
        f"Registry {meta['registry_hash'][:16]}; R = {meta['rows']} rows/host; {meta['n_shards']} chips/host;",
        f"sample <= {meta['max_records']} records/dataset. VISUAL_BUDGET (merged tokens per image) selects the",
        "capacity table of the regular image geometries (default 1024, alternative 1280); DOC_BUDGET the one of the",
        "document / chart *_doc geometries (default 1280). Both flow into Geometry.image_max_tokens (max_pixels) and",
        "the vision buckets, and therefore into the loader fingerprint.",
        '"""',
        "import os",
        "import sys",
        "",
        "sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'src')))",
        "from openembed.geometry import Geometry  # noqa: E402",
        "",
        "VISUAL_BUDGET = int(os.environ.get('OPENEMBED_VISUAL_BUDGET', '1024'))   # 1024 (default) or 1280",
        "DOC_BUDGET = int(os.environ.get('OPENEMBED_DOC_BUDGET', '1280'))         # 1280 (default) or 1024",
        "",
        "TABLES = {",
    ]
    for gid, per_budget in tables.items():
        lines.append(f"    {gid!r}: {{")
        for b, t in per_budget.items():
            if t:
                lines.append(f"        {int(b)}: {json.dumps(t['geometry'], sort_keys=True)},")
        lines.append("    },")
    lines += [
        "}",
        "",
        "",
        "def _pick(gid, table):",
        "    budget = DOC_BUDGET if gid.endswith('_doc') else VISUAL_BUDGET",
        "    if budget not in table:",
        "        raise KeyError(f'{gid}: no measured capacity table for budget {budget} (have {sorted(table)})')",
        "    d = dict(table[budget])",
        "    d.pop('max_pixels', None)",
        "    return Geometry(**d).validate()",
        "",
        "",
        "GEOMETRIES = {gid: _pick(gid, table) for gid, table in TABLES.items()}",
    ]
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def _compact_path(json_path: str) -> str:
    return json_path[:-5] + ".compact_rows.json.gz" if json_path.endswith(".json") else json_path + ".compact_rows.gz"


def load_measurements(path: str) -> tuple[dict, dict]:
    """A measurement JSON plus its gzip side file of per-row layouts (``compact_rows`` re-attached per dataset and
    budget; sizing validation needs them for EVERY member, including datasets kept from a merge base)."""
    import gzip
    blob = json.load(open(path))
    results = blob["datasets"]
    cpath = _compact_path(path)
    if os.path.exists(cpath):
        with gzip.open(cpath, "rt") as fh:
            for name, per_budget in json.load(fh).items():
                for b, rows_c in per_budget.items():
                    if name in results and b in results[name].get("budgets", {}):
                        results[name]["budgets"][b].setdefault("compact_rows", rows_c)
    return results, blob.get("meta", {})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    ap.add_argument("--max-records", type=int, default=1000)
    ap.add_argument("--max-bytes", type=int, default=300 << 20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--rows", type=int, default=512)
    ap.add_argument("--n-hosts", type=int, default=8)
    ap.add_argument("--n-shards", type=int, default=4)
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--json", default=os.path.join(REPO, "artifacts", "wemm_length_measurements.json"))
    ap.add_argument("--markdown", default=os.path.join(REPO, "artifacts", "wemm_length_tables.md"))
    ap.add_argument("--from-json", help="re-derive tables from an existing measurement JSON (no GCS)")
    ap.add_argument("--merge-json", help="start from this measurement JSON and replace the datasets measured now")
    ap.add_argument("--write-geometries", default="")
    # 2026-10-16 (arm B of the tier-1 plan): size the *_doc geometries at another page budget, e.g.
    # --doc-budgets 2048 (14 of the 24 VisDoc evaluation tasks have pages above 1,280 tokens). The budget is added to the
    # measured set; the derived *_doc tables use the given budgets only. Defaults unchanged when the flag is absent.
    ap.add_argument("--doc-budgets", type=int, nargs="*", default=None,
                    help="page budgets (merged tokens per image) of the *_doc geometries; default (1280, 1024)")
    args = ap.parse_args(argv)
    if args.doc_budgets:
        global DOC_BUDGETS, MEASURED_BUDGETS
        DOC_BUDGETS = tuple(int(b) for b in args.doc_budgets)
        MEASURED_BUDGETS = tuple(sorted(set(MEASURED_BUDGETS) | set(DOC_BUDGETS)))
        _log(f"*_doc budgets {DOC_BUDGETS}; measured budgets {MEASURED_BUDGETS}")
    module = load_registry_module(args.registry)
    rh = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    meta = {"max_records": args.max_records, "max_bytes": args.max_bytes, "rows": args.rows, "n_hosts": args.n_hosts,
            "n_shards": args.n_shards, "registry_hash": rh, "fit_gib": FIT_GIB, "hbm_gib": HBM_GIB}
    if args.from_json:
        results, bmeta = load_measurements(args.from_json)
        meta.update({k: bmeta[k] for k in ("max_records", "max_bytes")})
    else:
        results = measure_all(module, max_records=args.max_records, max_bytes=args.max_bytes, workers=args.workers,
                              rows=args.rows, n_hosts=args.n_hosts, datasets=args.datasets)
        if args.merge_json:
            base, _ = load_measurements(args.merge_json)
            base.update(results)
            results = base
    for name, r in results.items():                          # geometry map from the CURRENT registry
        spec = next((s for s in module.REGISTRY if s.name == name), None)
        if spec is not None and "error" not in r:
            r["geometry"] = geometry_family(spec.geometry)   # a bin tier is sized with (and derived from) its family
            if r.get("k_train") not in (None, [spec.k_train_text, spec.k_train_image]):
                _log(f"WARNING {name}: measured with k_train {r['k_train']} but the registry now has "
                     f"{[spec.k_train_text, spec.k_train_image]}: re-measure it (--datasets {name} --merge-json ...)")
        for b in [b for b in r.get("budgets", {}) if int(b) not in MEASURED_BUDGETS]:
            del r["budgets"][b]                                  # no geometry uses other budgets
    tables = geometry_tables(module, results, rows=args.rows, n_shards=args.n_shards, n_hosts=args.n_hosts)
    os.makedirs(os.path.dirname(args.json), exist_ok=True)
    compact = {}                                                 # per-row layouts go to a gzip side file
    stats_only = {}
    for name, r in results.items():
        r = json.loads(json.dumps(r))
        for b, entry in r.get("budgets", {}).items():
            rows_c = entry.pop("compact_rows", None)
            if rows_c:
                compact.setdefault(name, {})[b] = rows_c
        stats_only[name] = r
    with open(args.json, "w") as fh:
        json.dump({"meta": meta, "datasets": stats_only, "geometries": tables}, fh, indent=1, sort_keys=True)
    import gzip
    with gzip.open(_compact_path(args.json), "wt") as fh:
        json.dump(compact, fh, separators=(",", ":"))
    with open(args.markdown, "w") as fh:
        fh.write(render_markdown(results, tables, meta))
    if args.write_geometries:
        write_geometry_config(args.write_geometries, tables, meta)
    _log(f"wrote {args.json} and {args.markdown}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
