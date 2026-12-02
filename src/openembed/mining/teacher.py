"""Qwen3-VL-Embedding-8B teacher session on a TPU host (JAX) for mining.

Reuses ``conversion/teacher8b_gates.py`` (loaded by path; it is not a package): ``FlaxTeacher`` (HF-exact
flags asserted, fp32 params, jitted unpacked encode with host-side vision features, ``vision_segment_ids``,
3-D mRoPE positions from ``get_rope_index_hf``, causal, last-token pool, fp32 re-normalise) and its
official-processor preprocessing helpers. Production settings:

* fp32 params, ``jax_default_matmul_precision="high"`` (set before tracing, recorded in the manifest);
* one process per host, data-parallel over the host's chips (params replicated on a ``dp`` mesh, batch
  sharded), single-host TPU env ``TPU_PROCESS_BOUNDS=1,1,1 TPU_CHIPS_PER_PROCESS_BOUNDS=2,2,1
  TPU_VISIBLE_DEVICES=0,1,2,3`` (no ``jax.distributed``);
* static-shape buckets, routed to the smallest bucket that fits, never truncated;
* start-up canary: the 26 ``gates/hf_ref.npz`` inputs re-encoded, cos vs official HF fp32 >= threshold
  and positions equal to the ones HF consumed.

Only ``TeacherSession``/``BucketQueue``/``canary`` import JAX; the preprocessing workers import torch +
transformers (official ``Qwen3VLEmbedder`` without its model).
"""
from __future__ import annotations

import collections
import importlib.util
import io
import json
import os
import sys
import time
from typing import Callable, Iterable, Iterator

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
GATES_PATH = os.path.join(REPO, "conversion", "teacher8b_gates.py")

# (V image tokens, L text length, rows per CHIP); P = 4 V patches. Text buckets: (L, rows per chip).
# Per-chip rows follow the gates report section 7 (compute-saturated; larger B gives nothing).
IMAGE_BUCKETS: tuple[tuple[int, int, int], ...] = ((64, 160, 32), (256, 384, 32), (400, 512, 24), (576, 768, 16),
                                                   (1024, 1280, 8), (1800, 2048, 4))
TEXT_BUCKETS: tuple[tuple[int, int], ...] = ((64, 256), (256, 64), (1024, 16), (4096, 2))
SINGLE_HOST_TPU_ENV = {"TPU_PROCESS_BOUNDS": "1,1,1", "TPU_CHIPS_PER_PROCESS_BOUNDS": "2,2,1",
                       "TPU_VISIBLE_DEVICES": "0,1,2,3"}
EMB_DIM = 4096


def load_gates():
    """``conversion/teacher8b_gates.py`` as a module (once)."""
    mod = sys.modules.get("teacher8b_gates")
    if mod is not None:
        return mod
    for p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion")):
        if p not in sys.path:
            sys.path.insert(0, p)
    spec = importlib.util.spec_from_file_location("teacher8b_gates", GATES_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["teacher8b_gates"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- routing
def route_image(n_tok: int, L: int, buckets=IMAGE_BUCKETS) -> tuple[int, int, int] | None:
    for V, BL, B in buckets:
        if n_tok <= V and L <= BL:
            return (V, BL, B)
    return None


def route_text(L: int, buckets=TEXT_BUCKETS) -> tuple[int, int] | None:
    for BL, B in buckets:
        if L <= BL:
            return (BL, B)
    return None


def bucket_name(key: tuple) -> str:
    return f"I{key[0]}" if len(key) == 3 else f"T{key[0]}"


def sample_bucket(sample: dict, image_buckets=IMAGE_BUCKETS, text_buckets=TEXT_BUCKETS):
    """``("image", (V, L, B))`` / ``("text", (L, B))`` for a preprocessed sample, or None (overflow)."""
    L = int(sample["ids"].size)
    if "pix" in sample:
        n_tok = int(np.prod(sample["grid"])) // 4
        key = route_image(n_tok, L, image_buckets)
        return ("image", key) if key else None
    key = route_text(L, text_buckets)
    return ("text", key) if key else None


# --------------------------------------------------------------------------- preprocessing workers
_WORKER: dict = {}


def prep_worker_init(embedder_file: str, hf_dir: str) -> None:
    import torch
    torch.set_num_threads(1)
    tg = load_gates()
    official = tg.load_module_from_file("official_qwen3_vl_embedding", embedder_file)
    _WORKER["emb"] = tg.processor_only_embedder(official, hf_dir)
    _WORKER["tg"] = tg


def prep_item(item: dict) -> tuple:
    """``{"id", "instruction", "text", "image_bytes"}`` -> ``(id, sample | None, error | None)``.
    The sample is exactly what the official embedder feeds the model (ids [+ grid, pix])."""
    from PIL import Image
    tg = _WORKER["tg"]
    try:
        img = None
        if item.get("image_bytes"):
            img = Image.open(io.BytesIO(item["image_bytes"]))
            img.load()
        it = {"id": item["id"], "instruction": item.get("instruction"), "text": item.get("text"), "image": img}
        out = tg.official_preprocess(_WORKER["emb"], it)
        return item["id"], out, None
    except Exception as e:  # noqa: BLE001 - one bad image must not kill the host job
        return item["id"], None, f"{type(e).__name__}: {str(e)[:200]}"


def make_prep_pool(embedder_file: str, hf_dir: str, workers: int = 32):
    """Spawn process pool of official-processor workers (create once per job; ~10 s start-up each)."""
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    return ctx.Pool(workers, initializer=prep_worker_init, initargs=(embedder_file, hf_dir))


def preprocess_stream(items: list, pool, *, window: int = 256, chunksize: int = 2) -> Iterator[tuple]:
    """Ordered stream of ``prep_item`` results. Items are submitted in windows of ``window`` so that at
    most one window of preprocessed samples (up to ~44 MB each for 1,800-token pages) is in flight."""
    for s in range(0, len(items), window):
        for res in pool.imap(prep_item, items[s:s + window], chunksize=chunksize):
            yield res


# --------------------------------------------------------------------------- session
class TeacherSession:
    def __init__(self, hf_dir: str, flax_dir: str, *, devices: int = 4, matmul_precision: str = "high",
                 image_buckets=IMAGE_BUCKETS, text_buckets=TEXT_BUCKETS, feature_cache_max: int = 128,
                 log: Callable[[str], None] = print):
        self.log = log
        self.tg = load_gates()
        self.matmul_precision = self.tg.set_matmul_precision(matmul_precision)
        import jax
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as PS
        self.jax, self.PS, self.NamedSharding = jax, PS, NamedSharding
        t0 = time.time()
        self.T = self.tg.FlaxTeacher(hf_dir, flax_dir, "fp32")
        n = max(1, min(int(devices), jax.local_device_count()))
        self.n_dev = n
        self.mesh = None
        if n > 1:
            import gc
            mesh = Mesh(np.asarray(jax.local_devices()[:n]), ("dp",))
            host = jax.tree_util.tree_map(np.asarray, self.T.params)          # device 0 -> host
            self.T.params = None
            gc.collect()
            rep = NamedSharding(mesh, PS())
            self.T.params = jax.tree_util.tree_map(
                lambda x: jax.make_array_from_callback(x.shape, rep, lambda idx, x=x: x[idx]), host)
            del host
            gc.collect()
            self.mesh = mesh
        self.image_buckets = tuple(image_buckets)
        self.text_buckets = tuple(text_buckets)
        self.feature_cache_max = feature_cache_max
        self.flags = dict(self.T.flags)
        self.stats: collections.Counter = collections.Counter()
        self.bucket_seconds: collections.Counter = collections.Counter()
        self.bucket_rows: collections.Counter = collections.Counter()
        self.compile_seconds: dict[str, float] = {}
        self.log(f"[teacher] ready in {time.time() - t0:.0f}s: {n} device(s), matmul precision {self.matmul_precision}, "
                 f"flags {self.flags}, jax {jax.__version__}")

    def manifest(self) -> dict:
        return {"teacher_dtype": "fp32", "matmul_precision": self.matmul_precision, "devices": self.n_dev,
                "flags": self.flags, "image_buckets": [list(b) for b in self.image_buckets],
                "text_buckets": [list(b) for b in self.text_buckets], "jax": self.jax.__version__,
                "host": os.uname().nodename}

    def capacity(self, kind: str, key: tuple) -> int:
        return int(key[-1]) * self.n_dev

    def _place(self, name: str, v):
        if v is None:
            return None
        if self.mesh is None:
            return self.jax.device_put(v, self.T.device)
        spec = self.PS(None, "dp") if name == "pos" else self.PS("dp")
        return self.jax.make_array_from_callback(v.shape, self.NamedSharding(self.mesh, spec), lambda idx, v=v: v[idx])

    def encode(self, kind: str, rows: list[dict], key: tuple) -> np.ndarray:
        """Embeddings [len(rows), 4096] float32 (L2-normalised) of preprocessed rows in one bucket."""
        B = self.capacity(kind, key)
        if not 0 < len(rows) <= B:
            raise ValueError(f"{len(rows)} rows for a bucket of capacity {B}")
        if kind == "image":
            V, L, _ = key
            batch = self.T.image_batch(rows, B, L, 4 * V)
        else:
            L, _ = key
            batch = self.T.text_batch(rows, B, L)
        fn = self.T._fn(kind, False)
        b = {k: self._place(k, v) for k, v in batch.items()}
        name = bucket_name(key)
        t = time.time()
        out = np.asarray(fn(self.T.params, b)["emb"])
        dt = time.time() - t
        if name not in self.compile_seconds:
            self.compile_seconds[name] = dt
            self.log(f"[teacher] first call {name} (compile + step, B={B}): {dt:.1f}s")
        else:
            self.bucket_seconds[name] += dt
            self.bucket_rows[name] += len(rows)
        self.stats["steps"] += 1
        self.stats["rows"] += len(rows)
        self.stats["padded_rows"] += B - len(rows)
        if len(self.T._feat) > self.feature_cache_max:      # host-side pos-embed/rotary cache (33 MB per doc grid)
            self.T._feat.clear()
        if not np.all(np.isfinite(out)):
            raise RuntimeError(f"non-finite embeddings in bucket {name}")
        return out[: len(rows)].astype(np.float32)


class BucketQueue:
    """Accumulates preprocessed samples per bucket and encodes full batches; ``flush()`` drains the rest."""

    def __init__(self, session: TeacherSession):
        self.s = session
        self.pending: dict[tuple, list[tuple]] = collections.defaultdict(list)   # (kind, key) -> [(meta, sample)]
        self.overflow: list = []

    def add(self, meta, sample: dict) -> Iterator[tuple]:
        b = sample_bucket(sample, self.s.image_buckets, self.s.text_buckets)
        if b is None:
            self.overflow.append(meta)
            return
        kind, key = b
        q = self.pending[(kind, key)]
        q.append((meta, sample))
        if len(q) >= self.s.capacity(kind, key):
            yield from self._run(kind, key)

    def _run(self, kind: str, key: tuple) -> Iterator[tuple]:
        q = self.pending.pop((kind, key), [])
        if not q:
            return
        emb = self.s.encode(kind, [s for _, s in q], key)
        name = bucket_name(key)
        for (meta, _), e in zip(q, emb):
            yield meta, e, name

    def flush(self) -> Iterator[tuple]:
        for kind, key in sorted(self.pending, key=lambda kk: str(kk)):
            yield from self._run(kind, key)


# --------------------------------------------------------------------------- canary
def canary(session: TeacherSession, hf_ref_npz: str, *, threshold: float = 0.9999, log=print) -> dict:
    """Re-encode the gate inputs of ``hf_ref.npz`` (official HF fp32 references) through the production
    bucket path; per-input cos >= threshold and positions equal to those HF consumed."""
    from models.qwen3vl_hf_exact import get_rope_index_hf
    tg = session.tg
    ref = np.load(hf_ref_npz)
    items = json.loads(str(ref["meta_json"]))["items"]
    q = BucketQueue(session)
    got: dict[str, np.ndarray] = {}
    buckets: dict[str, str] = {}
    pos_ok: dict[str, bool] = {}
    for m in items:
        k = m["key"]
        s = {"ids": ref[f"{k}/ids"].astype(np.int32)}
        if m["grid"] is not None:
            s["pix"] = ref[f"{k}/pix"].astype(np.float32)
            s["grid"] = ref[f"{k}/grid"].astype(np.int64)
            pos = get_rope_index_hf(s["ids"][None], np.ones_like(s["ids"][None]), s["grid"][None],
                                    spatial_merge_size=2, image_token_id=tg.IMAGE_TOKEN_ID,
                                    video_token_id=tg.VIDEO_TOKEN_ID, vision_start_token_id=tg.VISION_START_ID)[:, 0]
        else:
            pos = np.broadcast_to(np.arange(s["ids"].size), (3, s["ids"].size))
        pos_ok[m["id"]] = bool(np.array_equal(pos, ref[f"{k}/positions"]))
        for meta, e, name in q.add(m["id"], s):
            got[meta], buckets[meta] = e, name
    for meta, e, name in q.flush():
        got[meta], buckets[meta] = e, name
    per = {}
    for m in items:
        e = got[m["id"]].astype(np.float64)
        r = ref[f"{m['key']}/emb"].astype(np.float64)
        per[m["id"]] = {"cos": float(np.dot(e, r) / (np.linalg.norm(e) * np.linalg.norm(r))),
                        "max_abs": float(np.max(np.abs(e - r))), "bucket": buckets[m["id"]], "L": m["n_tokens"],
                        "grid": m["grid"], "positions_equal_hf": pos_ok[m["id"]]}
    min_cos = min(v["cos"] for v in per.values())
    ok = min_cos >= threshold and all(pos_ok.values()) and not q.overflow
    res = {"n": len(per), "min_cos": min_cos, "median_cos": float(np.median([v["cos"] for v in per.values()])),
           "max_abs": max(v["max_abs"] for v in per.values()), "threshold": threshold,
           "positions_equal_hf": all(pos_ok.values()), "overflow": list(q.overflow), "PASS": bool(ok),
           "per_item": per, "teacher": session.manifest(), "hf_ref": hf_ref_npz}
    log(f"[canary] {len(per)} inputs: min cos {min_cos:.8f} (threshold {threshold}), max|d| {res['max_abs']:.2e}, "
        f"positions equal {res['positions_equal_hf']}, overflow {len(q.overflow)} -> {'PASS' if ok else 'FAIL'}")
    return res
