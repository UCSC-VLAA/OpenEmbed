#!/usr/bin/env python3
"""Teacher embeddings of TRAINING ROWS for distillation (2026-10-01): plan on the Mac, encode on TPU hosts, finalize.

    # 1. Mac: the work list = every target dataset's shard list exactly as the training loader resolves it
    PYTHONPATH=src python3 -m openembed.mining.teacher_rows plan --out-root $OUT [--groups mmeb,supervised,text]
    # 2. each TPU host (one process per host, the host's 4 chips data-parallel; venv of the teacher gates)
    TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1 TPU_VISIBLE_DEVICES=0,1,2,3 \\
    python -m openembed.mining.teacher_rows host --host-index K --n-hosts N --out-root $OUT --local ~/teacher_work \\
        --hf-dir ~/models/Qwen3-VL-Embedding-8B --flax-dir ~/models/Qwen3-VL-Embedding-8B-flax \\
        --embedder-file ~/t8b/official/models/qwen3_vl_embedding.py --canary ~/models/Qwen3-VL-Embedding-8B-flax/gates/hf_ref.npz
    # 3. Mac: verify every part and write one _COMPLETE.json per dataset (+ MANIFEST.json)
    PYTHONPATH=src python3 -m openembed.mining.teacher_rows finalize --out-root $OUT

Records released by the middle contamination policy (2026-10-01). The first pass read every raw record of in-place and
relocated shards (blocklists are not applied here), so their released rows already have vectors; a REWRITTEN dataset's
tree shards never held its blocked records. ``plan-released`` lists those records (the scanned source shard of each and
its ordinals, from ``openembed.contamination.exact_items`` verdicts), ``host --adapt-registry <rebuild snapshot>`` encodes
only them (adapted by the registry the rebuilds use, so their record_keys are the rebuilt rows'), and ``merge`` writes
a new store root: the first pass's parts plus the released parts, with every _COMPLETE.json recomputed for the CURRENT
registry (run it after the rebuilds and the registry switch).

Rows. Every raw record of a shard is adapted exactly like the loader's producer does it (``adapters.adapt``, a fresh
``AdapterContext`` per record, the registry instructions), so ``record_key`` -- the join key -- is the loader's.
Each RecordV2 row gets two embeddings under the mining contract of the official Qwen3-VL-Embedding-8B:
  query     the registry query instruction in the system message, then the query's image and/or text per the
            row's modality signature (``openembed.mining.encode_host``: "== eval qry_inst for twins");
  positive  the default instruction ("Represent the user's input.") and the target's image and/or text.
Identical inputs inside one group of shards are encoded once. A row whose query or positive cannot be encoded
(decode error, more tokens than the largest bucket) is left out of its part and counted by reason.

Work split: item j of the flattened (dataset, shard) list in priority order belongs to host j % N, so every host
works on the highest-priority datasets first. Items are encoded in groups of ``--group`` shards (one bucket flush
per group).

Outputs under ``--out-root`` (writes guarded by ``gcsio.WRITE_PREFIXES``):
  work.json                         the plan (registry hash, datasets, shard lists, label vocabularies)
  <d>/part-<i:05d>.npz              record_key int64 [n]; q, p float16 [n, 1024] = the MRL prefix, re-normalised
  <d>/full-<i:05d>.npz              record_key int64 [n]; q, p float16 [n, 4096] (unit norm)
  <d>/part-<i:05d>.json             the part's marker, written last: counts, reasons, seconds, shard uri
  <d>/labels.npz                    label datasets: labels float16 [V, 1024], labels_full [V, 4096], vocab sha256
  canary/h<K>-of-<N>.json, logs/h<K>-of-<N>.log, hosts/h<K>-of-<N>_DONE.json
  <d>/_COMPLETE.json, MANIFEST.json (finalize)

Teacher WeMM-Embedding-9B (2026-10-03, ``--teacher wemm9b`` on ``plan`` and ``host``; the default stays the
Qwen3-VL-8B path above, unchanged). Same work list, rows, record keys, parts, markers and store format; what differs:
  inputs   the student's own documents (``openembed.mining.teacher_qwen35``: SampleProcessor rendering with the registry
           instructions and the geometry budgets; label documents = ``SampleProcessor.label_doc``);
  forward  ``teacher_qwen35.Qwen35TeacherSession`` = the student's TPU model code (``model_tpu``) with the 9B config,
           packed bins, ``--wemm-dtype`` bfloat16 (default) or float32 LLM activations, float32 vision tower
           (``--wemm-vision bf16`` for a bf16 one); teacher_id wemm_emb9b_flax_bf16 (default);
  flags    --hf-dir = the HF checkpoint dir (config.json, tokenizer.json), --flax-dir = the dir of params.msgpack
           (conversion/convert_qwen35_hf_to_flax.py), --canary = hf_ref.npz of conversion/teacher9b_parity.py;
           --embedder-file is not used. The out root must not be the 8B default, and its work.json must have been
           planned with ``--teacher wemm9b``.

    PYTHONPATH=src python3 -m openembed.mining.teacher_rows plan --teacher wemm9b --out-root $OUT9B
    python -m openembed.mining.teacher_rows host --teacher wemm9b --host-index K --n-hosts N --out-root $OUT9B \\
        --local ~/teacher_work --hf-dir ~/models/WeMM-Embedding-9B --flax-dir ~/models/WeMM-Embedding-9B-flax \\
        --canary ~/models/WeMM-Embedding-9B-flax/gates/hf_ref.npz --canary-threshold 0.999
"""
from __future__ import annotations
import os
OPENEMBED_ROOT = os.environ.get("OPENEMBED_ROOT", "gs://openembed-release/v1")   # logical data root: datasets/, v2data/; reads map to OPENEMBED_DATA (gcs_map), see README

import argparse
import collections
import concurrent.futures as cf
import datetime as _dt
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed.mining import TEACHER_ID  # noqa: E402
from openembed.mining import gcsio as G  # noqa: E402
from openembed.registry import load_registry_module, registry_hash  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402

TEACHER_ROWS_VERSION = "wemm_teacher_rows_v1"
STORE_DIM = 1024
FULL_DIM = 4096
OUT_ROOT_DEFAULT = f"{OPENEMBED_ROOT}/v2data/teacher/qwen3vl8b_rows_v1"
GROUP_NAMES = {"mmeb": "MMEB training sets", "supervised": "other supervised image data", "text": "text retrieval"}
TEACHERS = ("qwen3vl8b", "wemm9b")         # --teacher; qwen3vl8b = TEACHER_ID, the default and the only path until 10-03
LOG_PATH = None


def log(msg: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    if LOG_PATH:
        with open(LOG_PATH, "a") as fh:
            fh.write(line + "\n")


def group_of(name: str) -> str | None:
    """The recipe's group of a supervised dataset (``scale_recipe_2026-09-29/scripts/round2_plan.group_of``),
    None for the large generated pools, editing and classification pools (not encoded)."""
    head = name.split("/")[0]
    if head == "mmeb":
        return GROUP_NAMES["mmeb"]
    if head in ("doc", "grd", "ext", "kb", "visdoc"):       # visdoc: the question -> page sets (2026-10-13, the
        return GROUP_NAMES["supervised"]                      # document recipe's teacher pass had silently skipped them)
    if head == "text":
        return GROUP_NAMES["text"]
    return None


def has_label_pool(spec) -> bool:
    return "label_pool" in (spec.neg_primary, spec.neg_fallback)


# --------------------------------------------------------------------------- the teacher's inputs of one row
def query_item(rec, instruction: str) -> dict | None:
    """Teacher query input of a RecordV2 row (mining contract), None when the query side is empty."""
    side = rec.modality_sig.split(">")[0]
    text = rec.query_text if ("t" in side and rec.query_text and rec.query_text.strip()) else None
    image = rec.query_image if ("i" in side and rec.query_image) else None
    if text is None and image is None:
        return None
    return {"instruction": instruction, "text": text, "image_bytes": image}


def target_item(rec) -> dict | None:
    """Teacher input of a row's positive: default instruction, the target's image and/or text per the signature."""
    side = rec.modality_sig.split(">")[1]
    text = rec.target_text if ("t" in side and rec.target_text and rec.target_text.strip()) else None
    image = rec.target_image if ("i" in side and rec.target_image) else None
    if text is None and image is None:
        return None
    return {"instruction": None, "text": text, "image_bytes": image}


def item_digest(item: dict) -> bytes:
    h = hashlib.sha1()
    for part in (item.get("instruction"), item.get("text")):
        h.update(b"\x00" if part is None else b"\x01" + part.encode("utf-8"))
        h.update(b"\x1f")
    img = item.get("image_bytes")
    h.update(b"\x00" if not img else b"\x01" + hashlib.sha1(img).digest())
    return h.digest()


def mrl_prefix(x: np.ndarray, d: int = STORE_DIM) -> np.ndarray:
    """First ``d`` dimensions re-normalised in float32 (Matryoshka truncation of a unit embedding)."""
    y = np.asarray(x, np.float32)[:, :d]
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)


def read_rows(spec, uri: str, filters: dict, instructions, *, limit: int | None = None, verify: str = "length",
              ordinals=None):
    """RecordV2 rows of one shard adapted as the loader's producer adapts them -> (rows, adapter counters).
    ``ordinals``: adapt only these records (the released records of ``plan-released``)."""
    rows, stats = [], collections.Counter()
    src = tp.RecordSource(uri)
    try:
        stream = src.__enter__()
        for ordinal, payload in enumerate(tp.iter_tfrecord(stream, verify=verify, limit=limit)):
            if ordinals is not None and ordinal not in ordinals:
                continue
            ctx = A.AdapterContext().at(uri, ordinal, dict(filters))
            try:
                recs = list(A.adapt(spec, payload, instructions=instructions, ctx=ctx))
            except Exception as e:  # noqa: BLE001 - as in loader.process_raw_batch
                stats[f"adapter_exception:{type(e).__name__}"] += 1
                continue
            stats["raw_records"] += 1
            rows.extend(recs)
    finally:
        read_err = src.close()
    if read_err:   # 2026-10-16: a failed `gcloud storage cat` used to look like an empty shard (0/0 rows, item "complete")
        raise RuntimeError(f"{uri}: shard read failed: {read_err.strip()[-300:]}")
    stats["rows"] = len(rows)
    if ordinals is not None and stats["raw_records"] + sum(v for c, v in stats.items()
                                                          if c.startswith("adapter_exception")) != len(ordinals):
        raise RuntimeError(f"{uri}: {stats['raw_records']} of {len(ordinals)} listed records read")
    return rows, stats


def build_item_lists(rows, instruction: str):
    """-> (unique items, q_uid [n], p_uid [n]) with -1 for an empty side; identical inputs share one uid."""
    uniq: dict[bytes, int] = {}
    items: list[dict] = []
    q_uid = np.full(len(rows), -1, np.int64)
    p_uid = np.full(len(rows), -1, np.int64)

    def uid_of(item):
        if item is None:
            return -1
        k = item_digest(item)
        u = uniq.get(k)
        if u is None:
            u = uniq[k] = len(items)
            items.append(item)
        return u

    for j, rec in enumerate(rows):
        q_uid[j] = uid_of(query_item(rec, instruction))
        p_uid[j] = uid_of(target_item(rec))
    return items, q_uid, p_uid


def assemble_part(record_keys, q_uid, p_uid, emb: dict, reasons: dict):
    """Rows whose query AND positive were encoded -> (record_key [m], q [m, 4096] f32, p [m, 4096] f32, counts)."""
    counts = collections.Counter()
    keep = []
    for j in range(len(record_keys)):
        qu, pu = int(q_uid[j]), int(p_uid[j])
        if qu < 0:
            counts["empty_query"] += 1
            continue
        if pu < 0:
            counts["empty_positive"] += 1
            continue
        if qu not in emb:
            counts[f"query:{reasons.get(qu, 'overflow')}"] += 1
            continue
        if pu not in emb:
            counts[f"positive:{reasons.get(pu, 'overflow')}"] += 1
            continue
        keep.append(j)
    rk = np.asarray([record_keys[j] for j in keep], np.int64)
    q = np.stack([emb[int(q_uid[j])] for j in keep]).astype(np.float32) if keep else np.zeros((0, FULL_DIM), np.float32)
    p = np.stack([emb[int(p_uid[j])] for j in keep]).astype(np.float32) if keep else np.zeros((0, FULL_DIM), np.float32)
    counts["encoded"] = len(keep)
    return rk, q, p, counts


def npz_bytes(**arrays) -> bytes:
    import io
    buf = io.BytesIO()
    np.savez(buf, **arrays)
    return buf.getvalue()


# --------------------------------------------------------------------------- uris
def part_uri(out, ds, i, kind="part", ext="npz"):
    return f"{out}/{ds}/{kind}-{i:05d}.{ext}"


def marker_uri(out, ds, i):
    return part_uri(out, ds, i, "part", "json")


def labels_uri(out, ds):
    return f"{out}/{ds}/labels.npz"


def teacher_of(a) -> str:
    return getattr(a, "teacher", None) or "qwen3vl8b"


def selected_teacher_id(a) -> str:
    """teacher_id of the selected teacher: TEACHER_ID (default, Qwen3-VL-8B) or ``wemm_emb9b_flax_<bf16|f32>``
    (``--teacher wemm9b --wemm-dtype``). Recorded in work.json, every part marker and (finalize) _COMPLETE.json."""
    if teacher_of(a) == "qwen3vl8b":
        return TEACHER_ID
    from openembed.mining.teacher_qwen35 import teacher_id_for
    return teacher_id_for(getattr(a, "wemm_dtype", None) or "bfloat16", getattr(a, "wemm_vision", None) or None)


def plan_teacher_id(a) -> str:
    """work.json ``teacher_id`` (``selected_teacher_id``); another teacher than the default is refused on the 8B
    default out root, whose store it would mix with the 8B vectors."""
    tid = selected_teacher_id(a)
    if tid != TEACHER_ID and a.out_root.rstrip("/") == OUT_ROOT_DEFAULT:
        raise SystemExit(f"--teacher {teacher_of(a)} needs its own --out-root (not the 8B store {OUT_ROOT_DEFAULT})")
    return tid


# --------------------------------------------------------------------------- plan (Mac)
def cmd_plan(a) -> int:
    from openembed import streams as S
    from openembed.loader import load_label_vocab
    teacher_id = plan_teacher_id(a)
    module = load_registry_module(a.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    want = [GROUP_NAMES[g] for g in a.groups.split(",")]
    lister = S.LocalGcloudLister()
    datasets = []
    for gname in want:                                     # priority = group order, then registry order
        for spec in module.REGISTRY:
            if a.datasets and spec.name not in a.datasets:
                continue
            named_disabled = bool(a.include_disabled and a.datasets and spec.name in a.datasets)
            if (not spec.enabled or spec.target_share <= 0) and not named_disabled:
                continue
            if group_of(spec.name) != gname:
                continue
            shards = S.resolve_dataset_shards(spec, lister)
            entry = {"dataset_id": spec.name, "group": gname, "rows": int(spec.rows), "modality_sig": spec.modality_sig,
                     "instruction_key": spec.instruction_key, "instruction": module.INSTRUCTIONS[spec.instruction_key],
                     "shards": [{"index": i, "uri": s.uri, "filters": dict(s.filters)} for i, s in enumerate(shards)],
                     "shards_fingerprint": S.shards_fingerprint(shards), "label_vocab": None}
            if has_label_pool(spec):
                v = load_label_vocab(spec.name)
                entry["label_vocab"] = {"sha256": v.sha256, "n": len(v.labels)}
            datasets.append(entry)
            print(f"  {gname[:12]:12s} {spec.name:34s} {len(shards):5d} shards, {int(spec.rows):>10,d} rows"
                  f"{'  + labels %d' % entry['label_vocab']['n'] if entry['label_vocab'] else ''}", flush=True)
    work = {"version": TEACHER_ROWS_VERSION, "teacher_id": teacher_id, "registry_hash": rhash,
            "store_dim": STORE_DIM, "full_dim": FULL_DIM, "groups": want, "datasets": datasets,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    n_items = sum(len(d["shards"]) for d in datasets)
    print(f"{len(datasets)} datasets, {n_items} shards, {sum(d['rows'] for d in datasets):,d} rows; registry {rhash[:16]}")
    local = os.path.join(a.local or ".", "teacher_rows_work.json")
    with open(local, "w") as fh:
        json.dump(work, fh, indent=1)
    uri = f"{a.out_root}/work.json"
    if G.is_gs(uri):
        if G.exists(uri) and not a.force:
            print(f"{uri} exists; not overwritten (--force replaces it)")
            return 1
        G.guard_write(uri)
        G.cp(local, uri)
    print(f"work list -> {uri} (local copy {local})")
    return 0


# --------------------------------------------------------------------------- host (TPU)
def cmd_host(a) -> int:
    global LOG_PATH
    from openembed.loader import load_label_vocab
    wemm9b = teacher_of(a) == "wemm9b"
    if wemm9b:                     # WeMM-Embedding-9B: the student's documents through model_tpu (teacher_qwen35)
        from openembed.mining import teacher_qwen35 as TQ
        BucketQueue, preprocess_stream, canary = TQ.PackQueue, TQ.preprocess_stream, TQ.canary
    else:
        from openembed.mining.teacher import BucketQueue, TeacherSession, canary, make_prep_pool, preprocess_stream
    k, n, out = a.host_index, a.n_hosts, a.out_root
    os.makedirs(a.local, exist_ok=True)
    LOG_PATH = os.path.join(a.local, f"teacher_rows_h{k}-of-{n}.log")
    log_uri = f"{out}/logs/h{k}-of-{n}.log"
    work = G.read_json(f"{out}/work.json")
    tid = selected_teacher_id(a)
    if work.get("teacher_id", TEACHER_ID) != tid:           # one store = one teacher (and one precision)
        raise SystemExit(f"work.json was planned for teacher {work.get('teacher_id')!r}, this host runs {tid!r} "
                         "(plan with the same --teacher / --wemm-dtype)")
    module = load_registry_module(a.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    if rhash != work["registry_hash"] and not a.allow_registry_change:
        raise SystemExit(f"registry {rhash[:16]} differs from the plan's {work['registry_hash'][:16]}")
    specs = {s.name: s for s in module.REGISTRY}
    inst = dict(module.INSTRUCTIONS)
    # released records sit in the scanned SOURCE shards: adapted by the registry the rebuilds use (plan-released)
    adapt_specs, adapt_inst = specs, inst
    if a.adapt_registry:
        amod = load_registry_module(a.adapt_registry)
        ahash = registry_hash(tuple(amod.REGISTRY), dict(amod.INSTRUCTIONS))
        if work.get("adapt_registry_hash") and ahash != work["adapt_registry_hash"]:
            raise SystemExit(f"--adapt-registry {ahash[:16]} is not the snapshot the plan names "
                             f"({work['adapt_registry_hash'][:16]})")
        adapt_specs, adapt_inst = {s.name: s for s in amod.REGISTRY}, dict(amod.INSTRUCTIONS)
    elif work.get("adapt_registry_hash"):
        raise SystemExit("this work list needs --adapt-registry (the registry snapshot of the rebuilds)")
    by_name = {d["dataset_id"]: d for d in work["datasets"]}
    items = [(d["dataset_id"], s["index"]) for d in work["datasets"] for s in d["shards"]]
    if a.datasets:
        items = [it for it in items if it[0] in a.datasets]
    mine = items[k::n]
    if a.limit_items:
        mine = mine[: a.limit_items]
    log(f"teacher_rows h{k}/{n}: {len(mine)} of {len(items)} items; registry {rhash[:16]}; out {out}")

    if wemm9b:
        tokenizer = a.tokenizer or os.path.join(a.hf_dir, "tokenizer.json")
        problems = []
        if out.rstrip("/") == OUT_ROOT_DEFAULT:
            problems.append(f"--out-root is the 8B store {OUT_ROOT_DEFAULT}")
        tsha = TQ.tokenizer_sha256(tokenizer)
        if tsha != TQ.TOKENIZER_SHA256:
            problems.append(f"{tokenizer}: sha256 {tsha[:16]} is not the WeMM tokenizer {TQ.TOKENIZER_SHA256[:16]}")
        for ds in sorted({it[0] for it in mine}):          # the documents use the CURRENT registry's instructions
            want = by_name[ds].get("instruction")
            if want is not None and want != inst[specs[ds].instruction_key]:
                problems.append(f"{ds}: the plan's query instruction differs from the registry's")
        if problems:
            raise SystemExit("teacher wemm9b refused: " + "; ".join(problems))
        session = TQ.Qwen35TeacherSession(
            os.path.join(a.flax_dir, "params.msgpack"), os.path.join(a.hf_dir, "config.json"), devices=a.devices,
            dtype=a.wemm_dtype, vision_precision=a.wemm_vision or None, matmul_precision=a.matmul_precision,
            attention_impl=a.attention_impl,
            gdn_impl=a.gdn_impl, gdn_chunk_size=a.gdn_chunk, vision_attention=a.vision_attention,
            lanes=TQ.parse_lanes(a.lanes), params_sha256=a.params_sha256 or None, log=log)
        if session.teacher_id != tid:
            raise SystemExit(f"session teacher {session.teacher_id} != {tid}")
    else:
        session = TeacherSession(a.hf_dir, a.flax_dir, devices=a.devices, matmul_precision=a.matmul_precision, log=log)
    if not a.skip_canary:
        can = canary(session, a.canary, threshold=a.canary_threshold, log=log)
        G.put_json(f"{out}/canary/h{k}-of-{n}.json", can)
        if not can["PASS"]:
            log("CANARY FAILED: stopping")
            return 3
    if wemm9b:
        pool = TQ.make_prep_pool(a.registry, a.geometry_table, tokenizer, workers=a.prep_workers)
    else:
        pool = make_prep_pool(a.embedder_file, a.hf_dir, workers=a.prep_workers)

    def encode(flat_items, tag):
        """[(id, item)] -> (emb by id (float32 unit, 4096), reason by id for the failures)."""
        q = BucketQueue(session)
        emb, reasons = {}, {}
        t0 = time.time()
        sub = [dict(it, id=i) for i, it in flat_items]
        for iid, sample, err in preprocess_stream(sub, pool, window=a.window):
            if sample is None:
                reasons[iid] = "preprocess:" + (err or "?").split(":")[0]
                continue
            for meta, e, _name in q.add(iid, sample):
                emb[meta] = e
        for meta, e, _name in q.flush():
            emb[meta] = e
        for meta in q.overflow:
            reasons[meta] = "overflow"
        log(f"  {tag}: {len(emb)}/{len(sub)} encoded in {time.time() - t0:.0f}s ({len(reasons)} failed)")
        return emb, reasons

    # ---- label vocabularies (host 0, before its rows)
    if k == 0:
        for d in work["datasets"]:
            if not d.get("label_vocab") or (a.datasets and d["dataset_id"] not in a.datasets):
                continue
            uri = labels_uri(out, d["dataset_id"])
            if G.exists(uri):
                continue
            vocab = load_label_vocab(d["dataset_id"])
            if vocab.sha256 != d["label_vocab"]["sha256"]:
                raise SystemExit(f"{d['dataset_id']}: label vocab changed since the plan")
            if wemm9b:                                       # SampleProcessor.label_doc: the student's label documents
                lab_items = [(i, TQ.label_item(d["dataset_id"], lab)) for i, lab in enumerate(vocab.labels)]
            else:
                lab_items = [(i, {"instruction": None, "text": lab, "image_bytes": None})
                             for i, lab in enumerate(vocab.labels)]
            emb, reasons = encode(lab_items, f"{d['dataset_id']} labels ({len(vocab.labels)})")
            if reasons:
                raise SystemExit(f"{d['dataset_id']}: labels failed to encode: {list(reasons.items())[:3]}")
            full = np.stack([emb[i] for i in range(len(vocab.labels))]).astype(np.float32)
            G.put_bytes(uri, npz_bytes(labels=mrl_prefix(full).astype(np.float16), labels_full=full.astype(np.float16),
                                       vocab_sha256=np.asarray(vocab.sha256)))

    # ---- rows, in groups of shards
    t_all = time.time()
    done_items = 0
    have = set(G.ls(f"{out}/**/part-*.json"))                # one listing instead of one call per item
    todo = [it for it in mine if marker_uri(out, it[0], it[1]) not in have]
    log(f"{len(mine) - len(todo)} items already done; {len(todo)} to encode")
    for g0 in range(0, len(todo), a.group):
        group = todo[g0:g0 + a.group]
        t_g = time.time()
        loaded = []                     # (ds, idx, uri, record_keys, q_uid, p_uid, n_items, read stats, offset)
        flat = []
        for ds, idx in group:
            d = by_name[ds]
            sh = d["shards"][idx]
            t_r = time.time()
            rows, rstats = read_rows(adapt_specs[ds], sh["uri"], sh["filters"], adapt_inst, limit=a.limit_records or None,
                                     ordinals=set(sh["ordinals"]) if sh.get("ordinals") is not None else None)
            if wemm9b:
                uitems, q_uid, p_uid = TQ.build_item_lists(rows, ds, specs[ds])
            else:
                uitems, q_uid, p_uid = build_item_lists(rows, d.get("instruction") or inst[specs[ds].instruction_key])
            off = len(flat)
            flat.extend((off + u, it) for u, it in enumerate(uitems))
            loaded.append((ds, idx, sh["uri"], [int(r.record_key) for r in rows], q_uid, p_uid, len(uitems), rstats,
                           off, time.time() - t_r))
            del rows
        emb, reasons = encode(flat, f"group {g0 // a.group} ({len(group)} shards, {len(flat)} inputs)")
        for ds, idx, uri, rks, q_uid, p_uid, n_u, rstats, off, t_read in loaded:
            loc_emb = {u: emb[off + u] for u in range(n_u) if off + u in emb}
            loc_rsn = {u: reasons[off + u] for u in range(n_u) if off + u in reasons}
            rk, q, p, counts = assemble_part(rks, q_uid, p_uid, loc_emb, loc_rsn)
            # straight from memory to GCS: some hosts' root disks have a few GB left (2026-10-01: one had 5 GB)
            G.put_bytes(part_uri(out, ds, idx, "part"), npz_bytes(record_key=rk, q=mrl_prefix(q).astype(np.float16),
                                                                  p=mrl_prefix(p).astype(np.float16)))
            G.put_bytes(part_uri(out, ds, idx, "full"), npz_bytes(record_key=rk, q=q.astype(np.float16),
                                                                  p=p.astype(np.float16)))
            marker = {"dataset_id": ds, "shard_index": idx, "shard_uri": uri, "rows": len(rks), "unique_inputs": n_u,
                      "counts": dict(counts), "read": dict(rstats), "read_seconds": round(t_read, 1),
                      "host_index": k, "n_hosts": n, "teacher_id": tid,
                      "version": TEACHER_ROWS_VERSION,
                      "registry_hash": rhash, "store_dim": STORE_DIM, "full_dim": FULL_DIM,
                      "limit_records": a.limit_records or 0}
            G.put_json(marker_uri(out, ds, idx), marker)
            done_items += 1
            log(f"  {ds} shard {idx}: {counts['encoded']}/{len(rks)} rows encoded, {n_u} unique inputs; "
                f"{dict((c, v) for c, v in counts.items() if c != 'encoded')}")
        el = time.time() - t_all
        log(f"group {g0 // a.group}: {time.time() - t_g:.0f}s; {done_items}/{len(todo)} items in {el / 60:.1f} min "
            f"(eta {el / max(done_items, 1) * (len(todo) - done_items) / 60:.0f} min)")
        try:
            G.guard_write(log_uri)
            G.cp(LOG_PATH, log_uri)
        except Exception as e:  # noqa: BLE001 - a log upload must not stop the job
            log(f"log upload failed: {e}")
    total = {"host_index": k, "n_hosts": n, "items": len(mine), "encoded_items": done_items,
             "teacher": session.manifest(), "bucket_seconds": {b: round(v, 1) for b, v in session.bucket_seconds.items()},
             "bucket_rows": dict(session.bucket_rows), "compile_seconds": session.compile_seconds,
             "steps": session.stats["steps"], "rows": session.stats["rows"], "padded_rows": session.stats["padded_rows"],
             "wall_seconds": round(time.time() - t_all, 1)}
    G.put_json(f"{out}/hosts/h{k}-of-{n}_DONE.json", total)
    log(f"ALL DONE h{k}/{n}: {done_items} items, {session.stats['rows']} inputs in {time.time() - t_all:.0f}s")
    G.cp(LOG_PATH, log_uri)
    pool.close()
    pool.join()
    return 0


# --------------------------------------------------------------------------- finalize (Mac)
def cmd_finalize(a) -> int:
    from openembed.teacher_store import dataset_identity
    out = a.out_root
    work = G.read_json(f"{out}/work.json")
    module = load_registry_module(a.registry)
    specs = {s.name: s for s in module.REGISTRY}
    inst = dict(module.INSTRUCTIONS)
    listing = set(G.ls(f"{out}/**"))
    complete, missing_total = [], 0
    for d in work["datasets"]:
        ds = d["dataset_id"]
        need = [marker_uri(out, ds, s["index"]) for s in d["shards"]]
        missing = [u for u in need if u not in listing]
        if d.get("label_vocab") and labels_uri(out, ds) not in listing:
            missing.append(labels_uri(out, ds))
        if missing:
            missing_total += len(missing)
            print(f"  {ds}: {len(missing)} of {len(need)} parts missing (e.g. {missing[0]})")
            continue
        with cf.ThreadPoolExecutor(8) as ex:          # one CLI call per marker, in parallel (more threads make the CLI's credential store fail)
            markers = list(ex.map(G.read_json, need))
        if any(m.get("limit_records") for m in markers):
            print(f"  {ds}: smoke parts (limit_records) present; not complete")
            continue
        rows = sum(m["rows"] for m in markers)
        enc = sum(m["counts"].get("encoded", 0) for m in markers)
        reasons = collections.Counter()
        for m in markers:
            reasons.update({c: v for c, v in m["counts"].items() if c != "encoded"})
        comp = {"schema": "wemm_teacher_rows_complete_v1", "dataset_id": ds, "version": work["version"],
                "teacher_id": work["teacher_id"], "registry_hash": work["registry_hash"],
                "dataset_identity": dataset_identity(specs[ds], inst),
                "shards_fingerprint": d["shards_fingerprint"], "n_shards": len(need), "rows": rows, "encoded": enc,
                "coverage": enc / max(rows, 1), "failures": dict(reasons), "store_dim": work["store_dim"],
                "full_dim": work["full_dim"], "label_vocab": d.get("label_vocab"),
                "parts": [part_uri(out, ds, s["index"]) for s in d["shards"]],
                "labels": labels_uri(out, ds) if d.get("label_vocab") else None,
                "finalized_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        G.put_json(f"{out}/{ds}/_COMPLETE.json", comp)
        complete.append({"dataset_id": ds, "rows": rows, "encoded": enc, "coverage": round(comp["coverage"], 5)})
        print(f"  {ds}: complete, {enc:,d}/{rows:,d} rows ({comp['coverage']:.4%}); failures {dict(reasons)}")
    G.put_json(f"{out}/MANIFEST.json", {"version": work["version"], "teacher_id": work["teacher_id"],
                                         "registry_hash": work["registry_hash"], "complete": complete,
                                         "n_planned": len(work["datasets"]), "missing_parts": missing_total})
    print(f"{len(complete)}/{len(work['datasets'])} datasets complete; {missing_total} parts missing")
    return 0 if missing_total == 0 else 1


# --------------------------------------------------------------------------- released records (Mac)
def released_work(exact_plan: dict, verdicts_dir: str, specs: dict, inst: dict, *, datasets=None,
                  rewritten=None) -> list[dict]:
    """Work entries of the records the middle policy releases in rewritten datasets: per dataset the scanned source
    shards (``exact_plan`` URIs, blocklist names) and the released ordinals (``exact_items`` verdicts)."""
    if rewritten is None:
        from openembed.datasets_tree import layout as L
        rewritten = lambda d: L.mode_for(d) == "rewritten"            # noqa: E731
    out = []
    for ds in sorted(exact_plan["datasets"]):
        if not rewritten(ds) or (datasets and ds not in datasets):
            continue
        released = collections.defaultdict(list)
        with open(os.path.join(verdicts_dir, f"{ds.replace('/', '__')}.verdicts.jsonl")) as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("blocklist") is None:
                    raise SystemExit(f"{ds}: verdicts without blocklist names (exact_items v1)")
                if not r["exact"]:
                    released[r["blocklist"]].append(int(r["ordinal"]))
        if not released:
            continue
        shards = []
        for i, key in enumerate(sorted(released)):
            uri = exact_plan["datasets"][ds][key]["uri"]
            if not uri:
                raise SystemExit(f"{ds}/{key}: no shard uri in the exact_items plan")
            shards.append({"index": i, "uri": uri, "filters": {}, "blocklist": key,
                           "ordinals": sorted(released[key])})
        spec = specs[ds]
        out.append({"dataset_id": ds, "group": group_of(ds), "rows": sum(len(s["ordinals"]) for s in shards),
                    "modality_sig": spec.modality_sig, "instruction_key": spec.instruction_key,
                    "instruction": inst[spec.instruction_key], "shards": shards, "shards_fingerprint": None,
                    "label_vocab": None, "released": True})
    return out


def cmd_plan_released(a) -> int:
    from openembed.datasets_tree.build import load_snapshot, local_copy
    module = load_registry_module(a.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    specs = {s.name: s for s in module.REGISTRY}
    inst = dict(module.INSTRUCTIONS)
    _, _, ahash = load_snapshot(local_copy(a.adapt_registry, a.local or "."))
    datasets = released_work(json.load(open(a.exact_plan)), a.verdicts, specs, inst, datasets=a.datasets)
    for d in datasets:
        print(f"  {d['dataset_id']:30s} {len(d['shards']):4d} source shards, {d['rows']:6,d} released records")
    work = {"version": TEACHER_ROWS_VERSION, "teacher_id": plan_teacher_id(a), "registry_hash": rhash,
            "adapt_registry": a.adapt_registry, "adapt_registry_hash": ahash, "store_dim": STORE_DIM,
            "full_dim": FULL_DIM, "groups": ["released records (middle policy)"], "datasets": datasets,
            "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    print(f"{len(datasets)} datasets, {sum(len(d['shards']) for d in datasets)} shards, "
          f"{sum(d['rows'] for d in datasets):,d} released records; registry {rhash[:16]}, adapt {ahash[:16]}")
    local = os.path.join(a.local or ".", "teacher_rows_released_work.json")
    with open(local, "w") as fh:
        json.dump(work, fh, indent=1)
    uri = f"{a.out_root}/work.json"
    if G.is_gs(uri):
        if G.exists(uri) and not a.force:
            print(f"{uri} exists; not overwritten (--force replaces it)")
            return 1
        G.guard_write(uri)
        G.cp(local, uri)
    print(f"work list -> {uri} (local copy {local})")
    return 0


def cmd_merge(a) -> int:
    """New store root = the base pass's parts + the released records' parts. Every dataset's _COMPLETE.json is
    recomputed for the CURRENT registry: a dataset whose shard list or identity changed must have released parts (a
    rebuild that added them); any other change is refused. ``--replace-root`` (2026-10-11): a finalized root whose
    datasets REPLACE the base's entries (a dataset re-encoded from scratch after its instructions changed, e.g. the
    question -> page sets rendered in the VisDoc eval format); ``--extra-root`` only adds datasets the base lacks."""
    from openembed import streams as S
    from openembed.teacher_store import dataset_identity
    module = load_registry_module(a.registry)
    rhash = registry_hash(module.REGISTRY, module.INSTRUCTIONS)
    specs = {s.name: s for s in module.REGISTRY}
    inst = dict(module.INSTRUCTIONS)
    lister = S.LocalGcloudLister()
    base, out = a.base_root, a.out_root
    man = G.read_json(f"{base}/MANIFEST.json")
    dwork = G.read_json(f"{a.released_root}/work.json") if a.released_root else {"datasets": []}
    dby = {d["dataset_id"]: d for d in dwork["datasets"]}
    replaced = {}                                           # dataset -> the replace root that re-encoded it
    for root in a.replace_root or []:
        for entry in G.read_json(f"{root}/MANIFEST.json")["complete"]:
            replaced[entry["dataset_id"]] = root
    complete, problems = [], []
    for entry in man["complete"]:
        ds = entry["dataset_id"]
        if ds in replaced:
            print(f"  {ds:30s} base entry dropped: replaced by {replaced[ds]}")
            continue
        comp = G.read_json(f"{base}/{ds}/_COMPLETE.json")
        spec = specs.get(ds)
        if spec is None:
            problems.append(f"{ds}: not in the registry")
            continue
        fp = S.shards_fingerprint(S.resolve_dataset_shards(spec, lister))
        ident = dataset_identity(spec, inst)
        new = dict(comp, registry_hash=rhash, shards_fingerprint=fp, dataset_identity=ident,
                   merged_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        d = dby.get(ds)
        if d is not None:
            need = [marker_uri(a.released_root, ds, s["index"]) for s in d["shards"]]
            with cf.ThreadPoolExecutor(8) as ex:
                markers = list(ex.map(G.read_json, need))
            add_rows = sum(m["rows"] for m in markers)
            add_enc = sum(m["counts"].get("encoded", 0) for m in markers)
            new["parts"] = list(comp["parts"]) + [part_uri(a.released_root, ds, s["index"]) for s in d["shards"]]
            new["rows"], new["encoded"] = comp["rows"] + add_rows, comp["encoded"] + add_enc
            new["coverage"] = new["encoded"] / max(new["rows"], 1)
            new["released"] = {"root": a.released_root, "rows": add_rows, "encoded": add_enc}
        elif fp != comp["shards_fingerprint"] or ident != comp["dataset_identity"]:
            problems.append(f"{ds}: shard list or identity changed since {base} and no released parts")
            continue
        G.put_json(f"{out}/{ds}/_COMPLETE.json", new)
        complete.append({"dataset_id": ds, "rows": new["rows"], "encoded": new["encoded"],
                         "coverage": round(new["coverage"], 5)})
        print(f"  {ds:30s} {new['encoded']:>10,d}/{new['rows']:>10,d}"
              + (f"  + {new['released']['encoded']:,d} released" if d is not None else ""))
    for root in list(a.replace_root or []) + list(a.extra_root or []):   # datasets finalized in another pass
        xman = G.read_json(f"{root}/MANIFEST.json")
        for entry in xman["complete"]:
            ds = entry["dataset_id"]
            if ds in {c["dataset_id"] for c in complete}:
                problems.append(f"{ds}: in {root} and already merged")
                continue
            comp = G.read_json(f"{root}/{ds}/_COMPLETE.json")
            spec = specs.get(ds)
            if spec is None:
                problems.append(f"{ds}: not in the registry")
                continue
            fp = S.shards_fingerprint(S.resolve_dataset_shards(spec, lister))
            ident = dataset_identity(spec, inst)
            if fp != comp["shards_fingerprint"] or ident != comp["dataset_identity"]:
                problems.append(f"{ds}: shard list or identity of {root} differs from the registry")
                continue
            new = dict(comp, registry_hash=rhash, extra_root=root,
                       merged_utc=_dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
            G.put_json(f"{out}/{ds}/_COMPLETE.json", new)
            complete.append({"dataset_id": ds, "rows": new["rows"], "encoded": new["encoded"],
                             "coverage": round(new["coverage"], 5)})
            print(f"  {ds:30s} {new['encoded']:>10,d}/{new['rows']:>10,d}  from {root}")
    unused = sorted(set(dby) - {c["dataset_id"] for c in complete})
    if unused:
        problems.append(f"released parts of datasets the base does not hold: {unused}")
    G.put_json(f"{out}/MANIFEST.json", {"version": man["version"], "teacher_id": man["teacher_id"],
                                         "registry_hash": rhash, "complete": complete, "base_root": base,
                                         "released_root": a.released_root, "extra_roots": list(a.extra_root or []),
                                         "replace_roots": list(a.replace_root or []), "problems": problems})
    print(f"{len(complete)} datasets -> {out}; problems: {problems or 'none'}")
    return 0 if not problems else 1


def argv_teacher(argv) -> str:
    """The ``--teacher`` value of a command line before parsing (it decides which host flags are required)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    for i, x in enumerate(argv):
        if x == "--teacher" and i + 1 < len(argv):
            return argv[i + 1]
        if x.startswith("--teacher="):
            return x.split("=", 1)[1]
    return "qwen3vl8b"


def add_teacher_args(parser, host: bool = False) -> None:
    parser.add_argument("--teacher", choices=TEACHERS, default="qwen3vl8b",
                        help="qwen3vl8b (default: the Qwen3-VL-Embedding-8B path) | wemm9b (WeMM-Embedding-9B on the "
                             "student's documents, openembed.mining.teacher_qwen35)")
    parser.add_argument("--wemm-dtype", default="bfloat16", choices=("bfloat16", "float32"),
                        help="wemm9b: LLM activation dtype; part of the teacher_id (wemm_emb9b_flax_bf16 / _f32)")
    parser.add_argument("--wemm-vision", default="", choices=("", "bf16", "f32"),
                        help="wemm9b: vision tower precision ('' = f32, the default; bf16 is part of the teacher_id: "
                             "wemm_emb9b_flax_bf16_vbf16)")
    if not host:
        return
    parser.add_argument("--attention-impl", default="splash_bf16ctx", help="wemm9b: full-attention kernel")
    parser.add_argument("--gdn-impl", default="pallas", help="wemm9b: GatedDeltaNet kernel")
    parser.add_argument("--gdn-chunk", type=int, default=64, help="wemm9b: GatedDeltaNet chunk size")
    parser.add_argument("--vision-attention", default="dense", help="wemm9b: vision tower attention (head_dim 72: "
                                                                     "dense | splash; not vflash/vflash2)")
    parser.add_argument("--lanes", default="", help="wemm9b: step shapes (teacher_qwen35.parse_lanes; '' = defaults)")
    parser.add_argument("--geometry-table", default=os.path.join(REPO, "configs", "openembed", "geometries_stage1.py"),
                        help="wemm9b: the training geometry table (document limits per dataset)")
    parser.add_argument("--tokenizer", default="", help="wemm9b: tokenizer.json ('' = <hf-dir>/tokenizer.json)")
    parser.add_argument("--params-sha256", default="", help="wemm9b: recorded in the manifest")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    reg = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
    wemm9b = argv_teacher(argv) == "wemm9b"
    p = sub.add_parser("plan")
    p.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    p.add_argument("--groups", default="mmeb,supervised,text")
    p.add_argument("--datasets", nargs="*", default=None)
    p.add_argument("--registry", default=reg)
    p.add_argument("--local", default="")
    p.add_argument("--force", action="store_true")
    p.add_argument("--include-disabled", action="store_true",
                   help="plan the --datasets named even when disabled / share 0 (teacher vectors before enabling)")
    add_teacher_args(p)
    h = sub.add_parser("host")
    h.add_argument("--host-index", type=int, required=True)
    h.add_argument("--n-hosts", type=int, required=True)
    h.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    h.add_argument("--local", required=True)
    h.add_argument("--hf-dir", required=True)
    h.add_argument("--flax-dir", required=True)
    h.add_argument("--embedder-file", required=not wemm9b)       # the official Qwen3-VL embedder (8B path only)
    h.add_argument("--canary", required=True)
    h.add_argument("--canary-threshold", type=float, default=0.9999)
    h.add_argument("--devices", type=int, default=4)
    h.add_argument("--matmul-precision", default="high")
    h.add_argument("--prep-workers", type=int, default=48)
    h.add_argument("--window", type=int, default=512)
    h.add_argument("--group", type=int, default=4, help="shards per bucket flush")
    h.add_argument("--registry", default=reg)
    h.add_argument("--datasets", nargs="*", default=None)
    h.add_argument("--limit-items", type=int, default=0, help="smoke: first N items of this host")
    h.add_argument("--limit-records", type=int, default=0, help="smoke: first N raw records per shard")
    h.add_argument("--skip-canary", action="store_true")
    h.add_argument("--allow-registry-change", action="store_true")
    h.add_argument("--adapt-registry", default="",
                   help="registry module that adapts the shards (plan-released: the rebuilds' snapshot, local path)")
    add_teacher_args(h, host=True)
    f = sub.add_parser("finalize")
    f.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    f.add_argument("--registry", default=reg)
    r = sub.add_parser("plan-released")
    r.add_argument("--exact-plan", required=True, help="openembed.contamination.exact_items plan.json")
    r.add_argument("--verdicts", required=True, help="the exact_items run's --out directory (v2 verdicts)")
    r.add_argument("--adapt-registry", required=True, help="registry snapshot of the rebuilds (gs:// or local)")
    r.add_argument("--out-root", required=True)
    r.add_argument("--datasets", nargs="*", default=None)
    r.add_argument("--registry", default=reg)
    r.add_argument("--local", default="")
    r.add_argument("--force", action="store_true")
    add_teacher_args(r)
    m = sub.add_parser("merge")
    m.add_argument("--base-root", default=OUT_ROOT_DEFAULT)
    m.add_argument("--released-root", default="")
    m.add_argument("--extra-root", action="append", default=[],
                   help="a finalized root whose complete datasets are added as they are (repeatable)")
    m.add_argument("--replace-root", action="append", default=[],
                   help="a finalized root whose datasets replace the base's entries of the same name (repeatable)")
    m.add_argument("--out-root", required=True)
    m.add_argument("--registry", default=reg)
    a = ap.parse_args(argv)
    return {"plan": cmd_plan, "host": cmd_host, "finalize": cmd_finalize, "plan-released": cmd_plan_released,
            "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
