"""OpenEmbed Stage-1 LoRA training driver for Qwen3.5-2B on TPU (single-host smoke; multi-host = mesh/data config change).

One process = one run: precision flag (asserted) -> frozen base (checksum-verified msgpack, stored dtypes) -> LoRA
fresh-init (float32) -> optimizer state (float32) -> [resume from orbax] -> per-step host batches (synthetic rows or a
small real-data path, both through the batch contract) -> sharded jit step -> JSONL metrics (measured rows/cols,
tokens/s, pairs/s, step time, compile time per geometry, HBM from tpu-info) -> checkpoints + GCS sync.

Usage: see scripts/train_smoke_single_host.sh (all parameters live there).
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import os
import signal
import queue
import subprocess
import sys
import threading
import concurrent.futures as cf
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion"), os.path.join(REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from openembed import diskfull as DF  # noqa: E402
from openembed import gcs_map as M  # noqa: E402  OPENEMBED_GCS_MAP: gs:// I/O goes to the physical copy, records stay logical


def log(msg: str):
    print(f"[trainer {time.strftime('%H:%M:%S')}] {msg}", flush=True)


PR_SET_DUMPABLE, PR_GET_DUMPABLE = 4, 3


def no_crash_dump(enabled: bool | None = None) -> dict:
    """Make this process leave no core dump / crash report when a fatal signal kills it.

    Why (2026-09-28): worker 0's trainer was killed by the host's OOM killer (another user's job had taken 400 of
    440 GiB); the coordination service then aborted the seven other trainers with signal 6, and because the TPU hosts
    pipe core dumps to apport (``core_pattern``), each of them was written to ``/var/crash`` as a 7-10 GB crash file
    while it still held 138 GiB: on shared root disks that were about 90% full, one host went down to 1 GB free. A
    trainer's memory image is of no use to anyone; its log and the peers' logs say why it died.

    ``PR_SET_DUMPABLE = 0`` makes the kernel skip the dump for this process (the pipe handler is not even started),
    ``RLIMIT_CORE = 0`` covers a plain-file ``core_pattern``. Side effect: the process cannot be attached to with a
    debugger or py-spy by an unprivileged user; ``OPENEMBED_NO_CORE_DUMP=0`` turns the whole thing off. A spawned child
    (loader decode worker) starts dumpable again: it is small, and the hosts keep one crash file per executable.
    Linux only; elsewhere this does nothing. Returns what was done (logged by ``main``)."""
    if enabled is None:
        enabled = os.environ.get("OPENEMBED_NO_CORE_DUMP", "1").strip().lower() not in ("0", "false", "no")
    out = {"enabled": bool(enabled), "rlimit_core": None, "dumpable": None}
    if not enabled:
        return out
    try:
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        out["rlimit_core"] = 0
    except (ImportError, ValueError, OSError) as e:
        out["rlimit_core"] = f"unchanged ({type(e).__name__})"
    if sys.platform.startswith("linux"):
        try:
            import ctypes
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) == 0:
                out["dumpable"] = int(libc.prctl(PR_GET_DUMPABLE, 0, 0, 0, 0))
            else:
                out["dumpable"] = f"unchanged (errno {ctypes.get_errno()})"
        except (OSError, AttributeError) as e:
            out["dumpable"] = f"unchanged ({type(e).__name__})"
    return out


def job_devices(devices=None) -> list:
    """The devices of the job in the order of the 1-D data mesh.

    One slice: ``jax.devices()`` as it is (nothing changes for a single pod, the stored programs included). Several
    slices joined over the data-center network (multislice, 2026-09-28): slice by slice and, inside a slice, host by
    host. Every host's chips are then ONE contiguous block of the mesh, which
    ``multihost_utils.host_local_array_to_global_array`` requires, and neighbours on the mesh are neighbours on the
    chip interconnect except at the slice boundaries. Rows per host stay what the geometry says, so the pairs per step
    grow with the hosts: 512 x 16 hosts = 8192."""
    if devices is None:
        import jax
        devices = jax.devices()
    devs = list(devices)
    if len({getattr(d, "slice_index", 0) for d in devs}) > 1:
        devs.sort(key=lambda d: (d.slice_index, d.process_index, d.id))
    return devs


def _loader_state_uri(ckpt_dir: str, step: int, host: int) -> str:
    return f"{ckpt_dir.rstrip('/')}/loader_state/step_{step:08d}/h{host:03d}.json"


def save_host_loader_state(ckpt_dir: str, step: int, host: int, snapshot) -> None:
    """One file per HOST. The checkpoint's own JSON metadata is written by process 0 only, so on a pod every host
    would otherwise restore host 0's stream position -- 7 of 8 hosts would replay the wrong shards. Written next
    to the checkpoint with etils.epath (gs:// or local, same as orbax)."""
    if snapshot is None:
        return
    from etils import epath
    p = epath.Path(M.physical(_loader_state_uri(ckpt_dir, step, host)))
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(snapshot, default=str))


def load_host_loader_state(ckpt_dir: str, step: int, host: int):
    """This host's snapshot, or None when the checkpoint predates per-host state (then the caller falls back to
    the checkpoint metadata, which is correct for a single-host run)."""
    from etils import epath
    p = epath.Path(M.physical(_loader_state_uri(ckpt_dir, step, host)))
    try:
        return json.loads(p.read_text()) if p.exists() else None
    except Exception:                                                                   # noqa: BLE001
        return None


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def tree_digest(tree) -> str:
    import jax
    h = hashlib.sha256()
    for path, leaf in sorted(((jax.tree_util.keystr(p), l) for p, l in jax.tree_util.tree_flatten_with_path(tree)[0]),
                             key=lambda x: x[0]):
        a = np.asarray(leaf)
        h.update(path.encode())
        h.update(str(a.dtype).encode())
        h.update(np.ascontiguousarray(a).view(np.uint8).tobytes())
    return h.hexdigest()


# ======================================================================================================================
class HbmSampler:
    """tpu-info sampler subprocess; ``window_peak`` returns the max chip HBM (GiB) seen since the previous call."""

    def __init__(self, python: str, out_path: str, period: float = 0.5):
        self.path = out_path
        self.proc = None
        self.offset = 0
        if python and os.path.exists(python):
            # Its own session, so close() can killpg it -- which also means nothing else stops it: it gets our pid
            # and exits once that is no longer its parent (a SIGKILLed run used to leave it sampling for days).
            self.proc = subprocess.Popen([python, os.path.join(HERE, "tools", "hbm_sampler.py"), out_path, str(period),
                                          str(os.getpid())],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def window_peak(self):
        if self.proc is None or not os.path.exists(self.path):
            return None, None
        peak, duty = None, None
        with open(self.path) as f:
            f.seek(self.offset)
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "hbm_gib" in r and r["hbm_gib"]:
                    m = max(r["hbm_gib"])
                    peak = m if peak is None else max(peak, m)
                    d = sum(r["duty"]) / max(len(r["duty"]), 1)
                    duty = d if duty is None else max(duty, d)
            self.offset = f.tell()
        return peak, duty

    def close(self):
        if self.proc is not None:
            try:
                os.killpg(self.proc.pid, signal.SIGTERM)
            except Exception:  # noqa: BLE001
                pass


# ======================================================================================================================
class _DevicePrefetch:
    """Second stage after ``_PrepPrefetch``: moves the NEXT step's host batch to the devices while the current step runs.
    At most ONE batch beyond the one the loop holds is resident or in flight on the devices: the thread takes a slot
    before ``put_fn`` and ``next()`` gives it back, so batch N+2 is only transferred once the loop has taken N+1
    (+1 batch of HBM per chip, ~1.3-1.4 GiB for the image-heavy geometries). A plain depth-1 queue transferred N+2
    before blocking on the full queue: +2 batches (trace14devpf 2026-09-26: +2.6-2.8 GiB per chip).

    2026-09-25: ``put_host_batch`` is asynchronous (put_s ~0.02 s), so the real host->device transfer of every batch
    (GBs of pixels) ran AFTER the previous step had finished and BEFORE the next program could start: a 2.9 s
    (it2i_large__b400) / 3.7 s (t2i_doc__b176) / 0.1 s (it2t_s) gap at the start of every step that the trace tools and
    host_split counted as device time (trace12pf/trace13gc0: one gap between the last op of step N and the first op of
    step N+1, present with prefetch on and GC off).

    ``ahead`` (--dispatch_ahead): the loop holds TWO batches, the step running and the step dispatched behind it, so a
    slot comes back when a step has FINISHED (``done()``), not when the loop takes the next batch: still at most two
    batches resident or in flight. Given back at ``next()``, the thread would transfer N+2 while N runs (a third
    batch)."""

    def __init__(self, producer, put_fn, n_items, ahead: bool = False):
        self.producer, self.put_fn, self.n_items = producer, put_fn, int(n_items)
        self.ahead = bool(ahead)
        self.q: queue.Queue = queue.Queue(maxsize=1)
        # one transferred-but-not-yet-consumed batch at a time; ahead: two transferred batches whose step has not ended
        self.slot = threading.Semaphore(2 if self.ahead else 1)
        self.err: BaseException | None = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="device-prefetch", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            for _ in range(self.n_items):
                if self.stopping.is_set():
                    break
                item = self.producer.next()                    # item = (meta, geo, host_arrays, n_micro, pstats)
                while not self.slot.acquire(timeout=1.0):      # wait until the loop has taken the previous batch
                    if self.stopping.is_set():
                        return
                dev = self.put_fn(item[2])
                while not self.stopping.is_set():
                    try:
                        self.q.put(item + (dev,), timeout=1.0)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:                                                   # noqa: BLE001
            self.err = e
            try:
                self.q.put(None, timeout=10.0)
            except Exception:                                                        # noqa: BLE001
                pass

    def next(self):
        while True:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                if self.err is not None:
                    raise self.err
                continue
            if item is None:
                raise self.err if self.err is not None else RuntimeError("device prefetch ended early")
            if not self.ahead:
                self.slot.release()                            # the thread may now transfer the batch after this one
            return item

    def done(self):
        """``ahead`` only: the step of a batch ``next()`` handed out has finished, its device buffers are free."""
        self.slot.release()

    def close(self):
        self.stopping.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.producer.close()


class _PrepPrefetch:
    """`prepare_step` for step N+1 on a background thread while the TPU runs step N."""

    def __init__(self, fn, first_step, last_step, depth):
        self.q: queue.Queue = queue.Queue(maxsize=max(1, depth))
        self.fn, self.step, self.last = fn, first_step, last_step
        self.err: BaseException | None = None
        self.stopping = threading.Event()
        self.thread = threading.Thread(target=self._run, name="prep-prefetch", daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while self.step < self.last and not self.stopping.is_set():
                item = self.fn(self.step)
                self.step += 1
                while not self.stopping.is_set():
                    try:
                        self.q.put(item, timeout=1.0)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:                                                   # noqa: BLE001
            self.err = e
            try:
                self.q.put(None, timeout=10.0)
            except Exception:                                                        # noqa: BLE001
                pass

    def next(self):
        while True:
            try:
                item = self.q.get(timeout=1.0)
            except queue.Empty:
                if self.err is not None:
                    raise self.err
                continue
            if item is None:
                raise self.err if self.err is not None else RuntimeError("prep prefetch ended early")
            return item

    def close(self):
        self.stopping.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self.thread.join(timeout=30.0)


class _MetricsFetch:
    """--dispatch_ahead: ``submit(m)`` -> a Future of ``(fn(m), time.time() when it returned)``, run in order on ONE
    daemon thread for the whole run. Step N's metrics are copied to the host as soon as step N ends, while the main
    thread may still be building or dispatching step N+1: their arrival time (step N's end, the start of N+1's step_s)
    is the real one, not the time the loop came back to them. Daemon: a step that never ends cannot hold the process
    at exit."""

    def __init__(self, fn):
        self.fn = fn
        self.q: queue.Queue = queue.Queue()
        self.thread = threading.Thread(target=self._run, name="metrics-fetch", daemon=True)
        self.thread.start()

    def _run(self):
        while True:
            args, fut = self.q.get()
            try:
                out = self.fn(*args)
            except BaseException as e:                                               # noqa: BLE001
                fut.set_exception(e)
            else:
                fut.set_result((out, time.time()))

    def submit(self, *args) -> cf.Future:
        fut: cf.Future = cf.Future()
        self.q.put((args, fut))
        return fut


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    a = ap.add_argument
    a("--run_id", required=True)
    a("--out_dir", required=True, help="local results dir (metrics.jsonl, summary.json)")
    a("--gcs_out", default="", help="gs:// dir the results are synced to")
    a("--ckpt_dir", default="", help="checkpoint dir (local path or gs://); empty = no checkpoints")
    a("--ckpt_every", type=int, default=0)
    a("--ckpt_keep", type=int, default=3)
    a("--resume", action="store_true")
    a("--init_from", default="",
      help="CKPT_DIR[:STEP] of ANOTHER run (gs://.../checkpoints/<run>/train:2000; without :STEP its latest): this run\n"
           "           starts from that checkpoint's TRAINABLE weights (LoRA + logit scale) and nothing else -- step 0,\n"
           "           a fresh optimizer state, its own learning-rate schedule, shares and data order. The source is\n"
           "           opened read-only. Its LoRA config, base weights and tokenizer must be this run's. The source is\n"
           "           part of the fingerprint, so a resume of THIS run (which restores its own checkpoint, not the\n"
           "           source) refuses another --init_from.")
    a("--init_from_expand_lora", action="store_true",
      help="with --init_from: the source may have a SMALLER LoRA rank (same targets, same init scale, same scale\n"
           "           alpha/rank, e.g. r64/alpha 64 -> --lora_rank 256 --lora_alpha 256): every adapter is widened, A's\n"
           "           new columns fresh, B's new rows zero, so step 0 is the source model exactly")
    a("--weights", required=True, help="converted params.msgpack")
    a("--weights_sha256", default="", help="expected sha256 of the msgpack ('' = compute and record only)")
    a("--hf_config", required=True)
    a("--tokenizer", default=os.path.join(REPO, "local_qwen35_config", "tokenizer.json"))
    a("--registry", default=os.path.join(REPO, "configs", "openembed", "stage1_registry.py"))
    a("--registry_disable", default="",
      help="comma-separated dataset-name prefixes to DISABLE after loading the registry (2026-10-10: 'enrich/,gen/' for\n"
           "runs on the us-east5 copy, which holds no web-group shards), or exact names written =<name> (2026-11-12);\n"
           "empty (default) = the registry as it is")
    # model
    a("--attention_impl", default="xla_sdpa")
    a("--gdn_impl", default="chunked", choices=("chunked", "pallas", "pallas_bf16", "pallas_hi3"),
      help="GDN mixer core: 'chunked' (XLA) or 'pallas' (fused TPU kernels, float32-exact vs chunked)")
    a("--gdn_skip_dead", default="", choices=("", "chunk", "block"),
      help="pallas GDN kernels (TrainModelConfig.gdn_skip_dead, 2026-10-13): skip each row's trailing dead\n"
           "           chunks (bin tail padding, time padding). Bitwise the same loss and gradients, so not in the\n"
           "           fingerprint. '' (default) = off; 'chunk' = a branch per chunk; 'block' = branches only in\n"
           "           the time block holding a row's last live chunk. Timed on one v6e host only (README\n"
           "           C08); A/B: --bench_ab float32,gdn_skip_dead=chunk,gdn_skip_dead=block")
    a("--vision_attention", default="dense", choices=("dense", "splash", "flash", "vflash", "vflash2", "vflash2d", "vflash2dh"),
      help="frozen vision tower attention (TrainModelConfig.vision_attention); 'vflash' = models/vision_flash.py, "
           "'vflash2' = models/vision_flash2.py (two heads packed per 128 lanes, no layout transposes)")
    a("--vision_flash_opts", default="",
      help="options of the 'vflash2' kernels, ':'-separated (TrainModelConfig.vision_flash_opts, "
           "models/vision_flash2_lean.py): bq512 (lean was removed 2026-10-20); "
           "empty (default) = the kernels of models/vision_flash2.py, the same programs as before")
    a("--gdn_chunk_size", type=int, default=32)
    a("--no_scan", action="store_true")
    a("--lora_rank", type=int, default=64)
    a("--lora_alpha", type=float, default=64.0)
    a("--vision_precision", default="bf16")
    a("--vision_group", type=int, default=4)
    a("--vision_lora_rank", type=int, default=0,
      help="0 (default) = the vision tower is frozen, as in every run so far. r > 0 = LoRA of rank r in every block of\n"
           "           the tower (attn.qkv, attn.proj, mlp.linear_fc1, mlp.linear_fc2). The tower still runs once per\n"
           "           step without gradients; the cotangent of its features comes out of the LLM's backward and is\n"
           "           pulled back through the tower group by group. Other programs, a new fingerprint, more device\n"
           "           time per image step and more HBM: probe a geometry (tools/hbm_probe.py) before a run.")
    a("--vision_lora_alpha", type=float, default=0.0, help="0 = the rank (scale 1)")
    a("--vision_lora_freeze", type=int, default=0, choices=(0, 1),
      help="1 = the tower's adapters (from --init_from) take part in the forward but are not trained: no backward\n"
           "           through the tower, their update is zero (2026-10-08: the frozen-vision finishing counterpart)")
    a("--vision_lora_group", type=int, default=1, help="images per group of the tower's backward (memory cap)")
    a("--vision_lora_keep_mid", type=int, default=1, choices=(0, 1),
      help="with --vision_lora_blocks n > 0: 1 (default) = the forward keeps the activations that enter the first\n"
           "           adapted block and the tower's gradient starts from them (HBM: slots x patches x 1024 x 2\n"
           "           bytes per chip); 0 = the blocks before it are run again")
    a("--vision_lora_blocks", type=int, default=0,
      help="adapters in the LAST n blocks of the tower (0 = every block; Qwen3.5-2B's tower has 24). The tower's\n"
           "           backward ends at the first adapted block, so its cost falls with the number of adapted blocks")
    a("--vision_full", type=int, default=0, choices=(0, 1),
      help="1 = FULL fine-tuning of the vision tower (2026-10-21): every block's attn.qkv / attn.proj / mlp.linear_fc1 /\n"
           "           linear_fc2 kernel carries a float32 full-rank delta (the forward uses W + delta; the delta is zero at\n"
           "           start, so step 0 is the frozen tower). The deltas take the adapters' backward path (--vision_lora_group,\n"
           "           --vision_lora_blocks, --vision_lora_keep_mid apply); --vision_lora_rank must be 0. Qwen3.5-2B's tower:\n"
           "           302M parameters, about +1.2 GiB delta, +2.4 GiB Adam, +1.2 GiB gradient per chip; probe the HBM first")
    a("--llm_full", type=int, default=0, choices=(0, 1),
      help="1 = FULL fine-tuning of the LLM (2026-10-29): every LoRA-target Linear of every decoder layer carries a\n"
           "           float32 full-rank delta leaf (forward W + delta, rounded once to the compute dtype; zero at start,\n"
           "           so step 0 is the base model with its adapters). The deltas live in trainable.lora.blocks next to\n"
           "           the adapters (--lora_rank 0: alone), are a clipping group of their own, take --llm_lr_mult x the\n"
           "           LoRA LR and AdamW's weight decay; FSDP splits them like any blocks leaf. A model whose deltas\n"
           "           exceed 1 GiB needs --fsdp 1 (whole copies of the deltas and their moments would not fit)")
    a("--llm_lr_mult", type=float, default=1.0,
      help="with --llm_full: the deltas' learning rate = this x the LoRA learning rate (a runtime input)")
    a("--lora_freeze", type=int, default=0, choices=(0, 1),
      help="1 = the LLM's adapters (from --init_from) shape the forward but are not trained (2026-10-29): their\n"
           "           gradient is zeroed, their leaves kept bitwise (no weight decay). For --llm_full on top of a LoRA\n"
           "           checkpoint without merging it into the base first. Needs --lora_rank > 0 and --init_from")
    a("--vision_lr_mult", type=float, default=1.0,
      help="with --vision_full: the tower's learning rate = this x the LoRA learning rate (a runtime input)")
    a("--pool_latents", type=int, default=0,
      help="K > 0 = latent attention pooling head in the readout (2026-10-22): K learned queries attend over each\n"
           "           document's own tokens after the final norm and the mean of their outputs is ADDED to the <embedding>\n"
           "           token's state before the L2 (model_tpu.attention_pool). Head = trainable lora/pool, v_proj zero at\n"
           "           start (step 0 = the last-token embeddings, bitwise); --init_from a run without the head attaches a\n"
           "           fresh one. In the fingerprint (lora.pool, model.pool_*). 0 = no head (every run so far)")
    a("--pool_dim", type=int, default=256, help="with --pool_latents: the latents' / keys' width")
    a("--pool_lr_mult", type=float, default=1.0,
      help="with --pool_latents: the head's learning rate = this x the LoRA learning rate (a runtime input)")
    a("--micro_batches", type=int, default=1, help="GradCache micro-batches per step (geometries not in the map)")
    a("--micro_batches_by_geometry", default="", help="e.g. 'it2t_doc:2,t2i_doc:2,t2t:2,it2i_large:4'")
    # optim / loss
    a("--peak_lr", type=float, default=3e-5)
    a("--warmup_frac", type=float, default=0.10)
    a("--total_steps", type=int, default=300)
    a("--weight_decay", type=float, default=0.01)
    a("--grad_clip", type=float, default=1.0)
    a("--logit_scale_lr_mult", type=float, default=10.0)
    a("--logit_scale_max", type=float, default=50.0,
      help="upper bound of the learned logit scale (temperature floor 1/max); 50 = tau 0.02, every run up to 2026-10-02 "
           "(the scale sits at this bound since round 1)")
    a("--mrl_dims", default="64,128,256,512,1024,1536,2048")
    # duplicate-aware masking thresholds: calibrated 2026-09-18 on official WeMM-2B embeddings of 512 real rows x 28
    # datasets at the training image budget; "none" disables a side
    a("--tau_src", default="0.97", help="source-side near-duplicate threshold (cos of two queries); 'none' = off")
    a("--tau_tgt", default="0.96", help="target-side near-duplicate threshold (cos of two candidates); 'none' = off")
    a("--tau_tgt_explicit", type=int, default=0,
      help="1 = tau_tgt also masks explicit-negative columns (paper semantics; edit source images sit at cos ~0.99)")
    # distillation (2026-10-01): the teacher's in-batch distribution (openembed.losses.kd_loss); off unless --teacher_root
    a("--teacher_root", default="", help="teacher embeddings of training rows (openembed.mining.teacher_rows); empty = off")
    a("--teacher_datasets", default="", help="comma list; empty = every scheduled dataset the root's MANIFEST.json lists")
    a("--teacher_dim", type=int, default=1024, help="teacher embedding width used (MRL prefix of the stored vectors)")
    a("--teacher_allow_mismatch", type=int, default=0, choices=(0, 1),
      help="1 = warn instead of refusing a teacher pass made with another registry / shard list / label vocabulary")
    a("--kd_weight", type=float, default=0.5, help="total loss = InfoNCE + kd_weight * KD")
    a("--kd_tau", type=float, default=0.02, help="teacher temperature (teacher logits = cos / kd_tau)")
    a("--kd_mode", default="sym", choices=("fwd", "sym"), help="fwd = KL(p_t||p_s); sym = + KL(p_s||p_t)")
    a("--kd_min_cols", type=int, default=2, help="a row needs this many visible teacher-covered columns")
    # feature distillation (2026-10-05): a linear head maps the embedding to the teacher's space (losses.feat_distill_loss)
    a("--kd_feat_weight", type=float, default=0.0,
      help="total loss += kd_feat_weight * FD (needs --teacher_root); 0 = off: no head, programs and loss unchanged")
    a("--kd_feat_grad_scale", type=float, default=0.01,
      help="factor on the gradient that reaches the head (keeps it out of the global-norm clip; Adam normalises it away)")
    a("--kd_head_lr_mult", type=float, default=1.0, help="the head's learning rate = this x the adapters' (a runtime input)")
    a("--kd_feat_gate", type=int, default=1, choices=(0, 1),
      help="1 = the embeddings' gradient of the term is scaled by clip(mean cos(head output, teacher), 0, 1)^2")
    # decoupled KD (2026-10-09, losses._dkd_terms): each KL becomes dkd_alpha * TCKD + dkd_beta * NCKD
    a("--kd_dkd", type=int, default=0, choices=(0, 1),
      help="1 = decoupled KD (positive-vs-rest and negatives-only parts weighted apart); 0 = the classical KL")
    a("--kd_dkd_alpha", type=float, default=1.0, help="weight of the positive-vs-rest part (TCKD) with --kd_dkd 1")
    a("--kd_dkd_beta", type=float, default=1.0,
      help="weight of the negatives-only part (NCKD) with --kd_dkd 1; the classical KL weighs it 1 - p(positive)")
    # teacher-gated false negatives (2026-10-17, losses.teacher_fn_gate): needs --teacher_root; 0 = off, argv unchanged
    a("--kd_fn_gate", type=int, default=0, choices=(0, 1),
      help="1 = a column the teacher scores >= the row's positive (minus --kd_fn_margin) leaves that row's InfoNCE "
           "denominator (the KD term keeps it); only in-batch positive columns (labels and explicit negatives never: "
           "the packer gives explicit negatives no teacher vector)")
    a("--kd_fn_margin", type=float, default=0.0, help="gate when cos_t(q, k) >= cos_t(q, pos) - margin")
    a("--kd_fn_row_frac", type=float, default=0.2,
      help="row guard: no gate for a row where it would drop more than this fraction of the visible negatives")
    # cross-batch negative queue (2026-10-17, losses.QueueConfig, openembed.xqueue); 0 = off, programs and loss unchanged
    # per-task-group temperatures (2026-10-19): one learned logit scale per task group instead of one for all; 0 = off
    a("--logit_scale_groups", type=int, default=0, choices=(0, 4),
      help="4 = one logit scale per group: 0 a label pool in the batch (classification), 1 document pages (*_doc "
           "geometries), 2 text only (t2t*), 3 everything else; every group starts at the --init_from source's scale")
    a("--neg_queue_size", type=int, default=0,
      help="queue entries over the whole job: earlier positives of the step's dataset as extra negatives (each host "
           "keeps size / n_hosts of its own rows per dataset, nothing checkpointed); 0 = off")
    a("--contamination_overlay", default="",
      help="root of other contamination blocklists (exact_items write: the middle policy, 2026-10-01) read for the "
           "datasets its blocklists/_index.json names; empty = the default lists")
    a("--seed", type=int, default=0)
    # data (batch contract v2 through the real packer / loader)
    a("--data", choices=["synthetic", "real"], default="synthetic")
    a("--kinds", default="t2t", help="synthetic: comma list of geometry ids (t2t,it2t,it2t_doc,t2i), round robin")
    a("--real_datasets", default="",
      help="real: comma list of registry dataset names (each gets share 1.0 -- for smokes), or 'all' = every\n"
           "           ENABLED dataset with the registry's own target_share. 'all' is what trains the mixture;\n"
           "           a comma list would train a uniform mix and silently ignore the share table.")
    a("--epoch_cap_budget_pairs", type=float, default=0.0,
      help="real + 'all': 0 (default) = every enabled dataset at the registry's raw target_share, which is what\n"
           "           every run up to 2026-09-27 trained on (epochs_cap was never applied: the 8.1M-pair run showed\n"
           "           mmeb/ScienceQA 6.8 times). > 0 = registry.capped_shares at this many seen pairs: a share is\n"
           "           limited to epochs_cap * rows / budget and the excess goes to the same category. Pass the run's\n"
           "           own pairs (steps x 4096). Changes the schedule, so it is a new fingerprint.")
    a("--min_steps_per_pass", type=int, default=0,
      help="real: 0 (default) = every step holds rows x hosts pairs, as every run up to 2026-09-29. N > 0 = a dataset\n"
           "           whose pass would be fewer than N such steps gets a SMALLER step: rows / 2^k per host, the largest\n"
           "           that leaves N steps per pass, never below --min_pairs_per_step pairs. Same static shapes (a capped\n"
           "           step is a short step: nothing is compiled for it), and the dataset's share of the STEPS grows by\n"
           "           rows / cap so that its share of the pairs stays. Changes the schedule (new fingerprint).")
    a("--min_pairs_per_step", type=int, default=512, help="the smallest step --min_steps_per_pass may choose")
    a("--pairs_budget", type=float, default=0.0,
      help="real + 'all': the run's length in seen PAIRS. --steps and --total_steps are derived from it (pass 0 for\n"
           "           both): with --min_steps_per_pass the steps differ in size, so pairs / (rows x hosts) is no longer\n"
           "           the number of steps. `python -m openembed.run_plan` prints the same number without starting a run.")
    a("--share_multipliers", default="",
      help="real + 'all': comma list NAME:FACTOR applied to the registry's target_share before anything else, e.g.\n"
           "           'enrich/cap_web:2.5,enrich/cap_dense:0.3,edit/:0.7'. NAME is a dataset or, ending in '/', a family\n"
           "           prefix (the longest matching entry wins). The schedule normalises the shares, so every other\n"
           "           dataset keeps its relative weight. Mixture probes only; changes the schedule (new fingerprint).")
    a("--geometry_table", default="", help="python/json geometry table (default: configs/openembed/geometries_stage1.py)")
    a("--rows", type=int, default=0, help="per-host rows R: 0 = the production table as is, else scale it")
    a("--visual_budget", type=int, default=1024)
    a("--doc_budget", type=int, default=1280)
    a("--image_tokens_at_cap", action="store_true", help="synthetic: every image at the geometry budget")
    a("--synthetic_offer_factor", type=float, default=1.0, help="synthetic rows offered per step = R * factor")
    a("--steps", type=int, default=300)
    a("--loader_workers", type=int, default=48)
    a("--remat_policy", default="nothing_saveable",
      choices=("nothing_saveable", "dots_saveable", "dots_with_no_batch_dims_saveable", "save_mlp", "save_proj"),
      help="what the per-layer remat keeps (models.modeling_qwen3_5._remat_policy). 'nothing_saveable' recomputes "
           "the entire layer forward in the backward; 'save_mlp' keeps the MLP gate/up outputs, 'save_proj' also the "
           "attention / GDN input projections. Anything that saves trades HBM for recompute: measure the peak "
           "(tools/hbm_probe.py) before using it. Honoured since 2026-09-23 (before, the model hard-coded "
           "nothing_saveable and this flag did nothing).")
    a("--remat_policy_by_geometry", default="",
      help="per-geometry override of --remat_policy, e.g. 'it2t_s__b36:save_mlp,t2i_s:save_proj'")
    a("--remat_barrier", type=int, default=0, choices=(0, 1),
      help="1 = an optimization barrier on each layer's recompute in a superblock (prevent_cse=True): the 2B A/B of "
           "2026-10-18 lowered the runtime HBM peak 57.2 -> 41.1 GiB at the same step time. Other programs, and a new "
           "fingerprint when on: a checkpoint of a run without it does not resume with it. 0 = every run so far.")
    a("--device_prefetch", type=int, default=0,
      help="1 = a second prefetch stage moves the NEXT step's batch to the devices while the current step runs "
           "(one extra batch in HBM); 0 = transfer after the previous step ends (a 3-4 s launch gap on image steps)")
    a("--dispatch_ahead", type=int, default=0, choices=(0, 1),
      help="1 = dispatch step N+1 BEFORE reading step N's metrics: N+1's batch, transfer and dispatch run while the "
           "chips compute N, and N's record and log line while they compute N+1, so the chips go from N to N+1 "
           "without waiting for the host, and no host has to dispatch in the gap between two steps. Same programs, "
           "same inputs, same order: metrics and checkpoints are bit-identical (tests/test_dispatch_ahead.py). "
           "A step after which the state is read (checkpoint, regression check) or the loop stops, the edges of a "
           "trace window and the step before a program's first call are still finished before the next dispatch. "
           "HBM: with --device_prefetch the same two batches per chip as without this flag; without it, one more "
           "batch. Records gain dispatch_ahead and ahead_s (the part of data_s + put_s spent while the step before "
           "was still running); step_s starts when the step was dispatched or when the step before it ended, "
           "whichever came later. Not in the fingerprint. 0 (default) = read each step's metrics before the next "
           "dispatch")
    a("--program_cache_dir", default="",
      help="gs://... or a local dir of exported train programs (jax.export, openembed/program_store.py). Programs found "
           "there are installed at startup, so their first call skips trace+lower (22-38 s each; 2026-09-26 probe: "
           "bit-identical, Pallas kernels included); programs missing are exported on their first call instead of "
           "jitted (same one trace) and written by process 0. Empty = off.")
    a("--precompile", type=int, default=0,
      help="1 = at startup, compile every geometry's train program in background threads (abstract shapes from the "
           "geometry table, persistent cache hits or cold compiles) while the loader starts, and run the executables "
           "directly: the first call of a program no longer pays trace + lower + cache load (~15-25 s each, ~15 min "
           "per launch with 25 programs). 0 = compile lazily on first use (the old behaviour).")
    a("--precompile_threads", type=int, default=1)
    a("--gradcache_stash", type=int, default=0,
      help="GradCache pass-1 stash: how many micro-batches of a GradCache step keep every layer's input from pass 1, "
           "so their pass 2 skips its forward (0 = off, -1 = all). HBM per stashed micro-batch ~ 25 x bins x "
           "bin_len x hidden x 2 bytes; measure with tools/hbm_probe.py first. Single-pass programs ignore it.")
    a("--gradcache_stash_by_geometry", default="",
      help="per-geometry override of --gradcache_stash, e.g. 't2i_doc__b176:-1,it2i_large__b400:3'")
    a("--fsdp", type=int, default=0, choices=(0, 1),
      help="1 = FSDP (2026-10-17, openembed.fsdp): the decoder stack of the frozen base, of the LoRA tree and of the\n"
           "AdamW moments split over the chips of a slice, each layer gathering its weights inside its own\n"
           "checkpoint (openembed.fsdp.llm_forward_fsdp). Several slices make a 2-D slice x data mesh (the split stays\n"
           "inside a slice). Needs --gradcache_stash 0 and no --gradcache_stash_by_geometry; no benches.")
    a("--fsdp_min_elements", type=int, default=1 << 18,
      help="with --fsdp 1: leaves with fewer elements stay whole (openembed.fsdp.MIN_SHARD_ELEMENTS; tests use 1)")
    a("--loader_idle_close_steps", type=int, default=0,
      help="0 = the LoaderConfig default (64). A dataset whose stream has been idle this many steps is closed, "
           "and the next visit re-opens all interleave_cycle slots. With 87 datasets the median revisit interval "
           "is longer than 64 steps, and the per-step host cost measured on 2026-09-20 grew in lockstep with the "
           "number of datasets touched (30 -> 24.5 s, 81 -> 115.2 s). Raising this trades host RAM for re-opens; "
           "not part of data_knobs, so it does not change the fingerprint and a checkpoint resumes with it.")
    a("--schedule_block", type=int, default=0,
      help="0 = the LoaderConfig default (1000). The Pfair quota is exact PER BLOCK, so an experiment whose step"
           "count equals the block sees EXACTLY the per-dataset counts the schedule promises -- which is the only"
           "way to compare two run_lengths fairly on a short run, since they shuffle the same multiset differently"
           "and a 120-step slice of a 1000-step block would not match. IS in data_knobs (changes the fingerprint).")
    a("--schedule_run_length", type=int, default=1,
      help="how many CONSECUTIVE steps one dataset gets. 1 (default) = the fully shuffled order, which made "
           "96.5%% of the 2026-09-20 production steps switch dataset; next_batch then blocks until the new "
           "dataset has R*(1+margin) rows decoded, and that cold start is 95%% of the host cost. k>1 groups a "
           "dataset's per-block slots into runs of k and shuffles the RUNS: the Pfair per-block quota is "
           "bit-identical, so the mixture, the data seen and the contents of every batch are unchanged and "
           "only the ORDER of the batches differs (tests/test_schedule_run_length.py). IS in data_knobs -- it "
           "changes the data order, so it changes the fingerprint and a checkpoint from k=1 will NOT resume.")
    a("--compilation_cache_dir", default="",
      help="XLA persistent compilation cache (jax_compilation_cache_dir). EMPTY = off. The key is a hash of the HLO "
           "+ backend + jax version, so loader/perf flags do not change it and a changed model config cannot hit a "
           "stale entry (the LR schedule's total_steps IS in the HLO: another run length recompiles). MULTI-HOST: "
           "give every host the SAME directory (a gs:// path works: etils[epath] + gcsfs). JAX writes entries from "
           "distributed process 0 only (jax/_src/compiler.py _cache_write), assuming a shared directory; with a "
           "per-host local path only that host ever hits and the other 7 recompile every program on every start "
           "(measured 2026-09-23: w0 read it2t_s in 4.6 s, w1-w7 compiled it in 64-67 s, and the step waits for "
           "the slowest host). Before that the 2026-09-20 production run spent 44.2 min on first calls.")
    a("--loader_lookahead_steps", type=int, default=0,
      help="0 = the LoaderConfig default (8). How many FUTURE steps' datasets _pump warms. The schedule is a "
           "shuffled permutation per 1000-step block, so 632 of 656 steady steps of the 2026-09-20 production "
           "run switched dataset, and next_batch BLOCKS until that dataset has R*(1+margin) rows decoded: "
           "data_s (the main thread's wait) is 0 at p50 but 31 s at p90 and 136 s at p99, and 28%% of the steps "
           "carry 100%% of the 26.2%% of wall clock spent waiting. Every one of the twelve worst was a dataset "
           "switch. Raising this warms more datasets concurrently, at the cost of host RAM and open streams "
           "(idle_close_steps suspends the ones that go cold). Not part of data_knobs, so it does not change "
           "the fingerprint and a checkpoint resumes with it.")
    a("--loader_threaded_io", type=int, default=0,
      help="each open shard reader gets its own prefetch thread (LoaderConfig.threaded_io). The host half of "
           "a step is dominated by _pump(step+1) -> _dispatch -> stream.next(), i.e. reading the NEXT step's "
           "raw records on the calling thread. Not part of data_knobs, so it does not change the fingerprint "
           "and a checkpoint written without it resumes with it.")
    a("--loader_byte_source", default="auto", choices=("auto", "cli", "client"),
      help="how shard bytes are fetched (LoaderConfig.byte_source). 'cli' spawns `gcloud storage cat` per shard "
           "open; 'client' streams with the google-cloud-storage client; 'auto' = client when OPENEMBED_GCS_CLIENT=1 "
           "(the multi-host launcher sets it). 2026-09-22: the CLI takes 2.1 s per open on an idle host, the "
           "client 0.07-0.22 s, and a host opens ~710 new shards per 150 steps. Not a data knob.")
    a("--prep_prefetch", type=int, default=0,
      help="prepare_host_batch for step N+1 on a background thread while the TPU runs step N (queue depth; "
           "0 = off, the batch is prepared inline as before). 2026-09-20: this half of the step costs as much "
           "as the TPU half (23.6 s of a 47.9 s step) and the host was using 2 of its 208 cores.")
    a("--loader_transport", default="pickle", choices=("pickle", "shm"),
      help="how worker results come back. 'shm' has a race: the worker creates a block, unregisters it from its "
           "resource tracker and sends the name; if that worker is recycled before the parent attaches, the "
           "block is gone and _from_shm dies with FileNotFoundError on /we... . That killed three multi-host "
           "runs on 2026-09-20/21 -- the producer thread died, its host left the group, and the other seven sat "
           "in queue.get until the coordination service timed out 6 minutes later with no local traceback on "
           "any of them. 'pickle' costs one extra copy of the image patches, which the prep prefetch hides.")
    a("--allow_incomplete_blocklists", action="store_true")
    a("--io_retries", type=int, default=3, help="shard transfer retries before the shard is given up")
    a("--skip_unreadable_shards", type=int, default=0,
      help="1 = a shard that still fails after --io_retries is COUNTED (io_shards_skipped) and skipped\n           instead of killing the job. For long runs: one cut-short GCS read ended a production run on\n           2026-09-19. The count and the failure log go into the metrics, so lost data is visible.")
    a("--distributed", type=int, default=0,
      help="1 = call jax.distributed.initialize() first. Required for MULTI-HOST: the TPU backend forms the\n           slice on its own, but orbax refuses a multi-process checkpoint without the distributed system\n           ('Distributed system is not available'). Leave 0 for a single-host run under the isolation env.")
    a("--bench_ab", default="",
      help="comma list of arms. Instead of training: build ONE real batch at production shapes from this "
           "checkpoint, run the FULL train step under each arm (warmup then timed), and compare vision features, "
           "embeddings, loss and the LoRA gradient trees leaf by leaf. An arm is a jax_default_matmul_precision "
           "value (float32,bfloat16) or key=value TrainModelConfig overrides joined by '+' "
           "(patch_norm=lut,patch_norm=arith). Arm 0 is the reference.")
    a("--bench_numerics", type=int, default=1,
      help="1 = --bench_ab also compares the vision features and the embedding table of every arm against arm 0, "
           "bitwise and numerically (one extra forward compile per arm)")
    a("--bench_bins", default="",
      help="comma list of bin_len values. Repacks the SAME rows the loader just offered its packer\n           at each length and times the full train step. An arm whose shipped rows or used tokens\n           differ from the baseline is reported as invalid, never as a result: the packer drops a\n           row that does not fit rather than splitting it. Needs --loader_keep_offered.")
    a("--loader_keep_offered", type=int, default=0)
    a("--vision_balance", type=int, default=0,
      help="1 = the packer spreads a doc's images over the host's chips by patch load instead of filling chip 0 "
           "first (LoaderConfig.vision_balance; changes the batch layout, same rows). 2026-09-26.")
    a("--vision_pool_max_gb", type=float, default=0.0,
      help="> 0: cap (GiB) on the vision buffer pool's PARKED arrays; the longest-parked go first. 0 = only the "
           "per-shape limit of 4 (2026-09-26: 41.5 GiB parked after 120 steps of a host replay).")
    a("--vision_pool_mode", default="pool", choices=("pool", "mmap"),
      help="mmap = every vision array is a fresh anonymous mapping (zero pages from the kernel, resident only where "
           "patches are copied in, returned to the OS when the array dies); pool = recycle zeroed arrays. 2026-09-26.")
    a("--bench_warmup", type=int, default=3)
    a("--bench_iters", type=int, default=8)
    a("--bench_interleave", type=int, default=1,
      help="1 = compile + warm every arm first, then time them ROUND-ROBIN (iteration r times arm 0, 1, ... in turn). "
           "2026-09-24: timed one arm after another, a later arm read slower in some runs (speedab: the 3rd arm, "
           "pallas, 40.01 s; alone-first in stashab_b 34.30 s) and later arms were noisier; round-robin spreads any "
           "drift over all arms. 0 = the old sequential timing.")
    a("--patch_norm", default="arith", choices=("arith", "lut"),
      help="how the u8 vision patches become floats. 'lut' is the historical 256-entry table gather; 'arith' is "
           "(x - 127.5) * (1/127.5), bit-identical for all 256 codes after the bf16 round (proven by "
           "enumeration in tests/test_pixels_norm_arith.py). Measured on a real it2t_s step: the gather was "
           "790 ms of 5062 ms and the step fell to 4203 ms (-17.0%%) with the LLM scans unchanged to 1 ms.")
    a("--matmul_precision", default="float32", choices=("float32", "tensorfloat32", "bfloat16"),
      help="jax_default_matmul_precision. 'float32' (the setting every run so far used) lowers every dot with "
           "precision=HIGHEST. The 2026-09-22 HLO probe shows every large dot of the LLM is already "
           "bf16 @ bf16 -> bf16 (no float32 leak from the LoRA master weights), and on bf16 operands there "
           "are no extra mantissa bits for HIGHEST to recover -- but a synthetic single-chip LLM benchmark "
           "measured bfloat16 6.3%% faster, so it is not free. Change it only on a real-batch A/B with the "
           "per-leaf gradient deviation checked (--grad_dump_step).")
    a("--grad_dump_step", type=int, default=0,
      help="at this step, write the LoRA gradient tree + per-leaf norms to out_dir/grads_<step>.npz. Two runs "
           "that differ in one knob are then compared leaf by leaf; loss alone is far too coarse to sign off "
           "a numerical change.")
    a("--trace_steps", default="",
      help="'first:last' (inclusive, post-warmup): capture a jax.profiler trace over those steps into "
           "out_dir/trace/. Writes trace.json.gz, which src/openembed/tools/trace_breakdown.py reads without any "
           "tensorboard plugin (not installed on the pods).")
    # checks / logging
    a("--regress_at", type=int, default=10, help="after this many steps: frozen bitwise + LoRA-B changed checks")
    a("--hbm_python", default=os.path.expanduser("~/openembed_train/tpuinfo_venv/bin/python"))
    a("--stop_after_step", type=int, default=0, help="exit right after this step (resume drill)")
    a("--fail_at_step", type=int, default=0,
      help="restart drill: the process with index --fail_on_process raises at this step of a run that started at "
           "step 0. A RESUMED run never raises, whatever step it resumed from (2026-09-29: the rule was 'resumed "
           "at or after the step', so a run resumed from the checkpoint before it died again at the same step). "
           "0 = never. The launcher's automatic restart is exercised with it on a real pod: one trainer dies, the "
           "coordination service ends the others, all resume")
    a("--fail_on_process", type=int, default=0)
    a("--sync_every", type=int, default=10)
    return ap



BENCH_PRECISIONS = ("float32", "tensorfloat32", "bfloat16")


def parse_bench_arms(spec: str, default_precision: str, mcfg) -> list:
    """``--bench_ab`` arms -> ``[(label, matmul_precision, TrainModelConfig overrides)]``; arm 0 is the reference.

    A bare item is a ``jax_default_matmul_precision`` value (the original form, ``float32,bfloat16``). An item
    with ``=`` is ``key=value`` pairs joined by ``+``: ``matmul_precision`` sets the precision (default: the run's
    ``--matmul_precision``) and every other key must be a ``TrainModelConfig`` field, cast to the type of its
    current value -- e.g. ``patch_norm=lut,patch_norm=arith``. The overridden config is built here once, so an
    invalid value fails before any chip is touched.
    """
    fields = {f.name for f in dataclasses.fields(mcfg)}
    arms, seen = [], set()
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        prec, over = default_precision, {}
        if "=" not in item:
            prec = item
        else:
            for kv in item.split("+"):
                k, sep, v = kv.partition("=")
                k, v = k.strip(), v.strip()
                if not sep or not k:
                    raise ValueError(f"--bench_ab arm {item!r}: {kv!r} is not key=value")
                if k == "matmul_precision":
                    prec = v
                elif k in fields:
                    cur = getattr(mcfg, k)
                    if isinstance(cur, bool):                    # before int: isinstance(True, int) is True
                        if v not in ("0", "1", "false", "true"):
                            raise ValueError(f"--bench_ab arm {item!r}: {k} wants 0/1/false/true, got {v!r}")
                        over[k] = v in ("1", "true")
                    elif isinstance(cur, (int, float)):
                        over[k] = type(cur)(v)
                    elif isinstance(cur, str):
                        over[k] = v
                    else:
                        raise ValueError(f"--bench_ab arm {item!r}: {k} is a {type(cur).__name__} field; "
                                         f"only str/int/float/bool fields can be set from the command line")
                else:
                    raise ValueError(f"--bench_ab arm {item!r}: {k!r} is neither matmul_precision nor a "
                                     f"TrainModelConfig field")
        if prec not in BENCH_PRECISIONS:
            raise ValueError(f"--bench_ab arm {item!r}: matmul precision {prec!r} not in {BENCH_PRECISIONS}")
        if item in seen:
            raise ValueError(f"--bench_ab arm {item!r} given twice")
        seen.add(item)
        dataclasses.replace(mcfg, **over)                        # runs TrainModelConfig.__post_init__ validation
        arms.append((item, prec, over))
    if len(arms) < 2:
        raise ValueError(f"--bench_ab needs at least two arms, got {spec!r}")
    return arms


def diff_stats(a, b) -> dict:
    """Bitwise and numeric distance between two same-shape arrays, reduced ON DEVICE.

    Works on arrays sharded across hosts (only scalars come back). Rows are the last axis: ``min_row_cos`` is the
    smallest cosine between matching rows among rows that are non-zero in both. Counts are float32 sums, so zero
    is exact and large counts are approximate.
    """
    import jax
    import jax.numpy as jnp

    if tuple(a.shape) != tuple(b.shape) or a.dtype != b.dtype:
        return {"comparable": False, "shape": [list(a.shape), list(b.shape)], "dtype": [str(a.dtype), str(b.dtype)]}
    size = jnp.dtype(a.dtype).itemsize
    ut = {2: jnp.uint16, 4: jnp.uint32}.get(size)

    def f(x, y):
        if ut is not None:
            neq = jax.lax.bitcast_convert_type(x, ut) != jax.lax.bitcast_convert_type(y, ut)
        else:
            neq = x != y
        n_diff = jnp.sum(neq.astype(jnp.float32))
        xf, yf = x.astype(jnp.float32), y.astype(jnp.float32)
        d = xf - yf
        xr, yr = xf.reshape(-1, x.shape[-1]), yf.reshape(-1, y.shape[-1])
        nx, ny = jnp.linalg.norm(xr, axis=-1), jnp.linalg.norm(yr, axis=-1)
        live = (nx > 0) & (ny > 0)
        cos = jnp.sum(xr * yr, axis=-1) / jnp.where(live, nx * ny, 1.0)
        return (n_diff, jnp.max(jnp.abs(d)), jnp.sum(d * d), jnp.sum(xf * xf),
                jnp.min(jnp.where(live, cos, 1.0)), jnp.sum(live.astype(jnp.float32)))

    n_diff, max_abs, num, den, min_cos, n_live = (float(v) for v in jax.device_get(jax.jit(f)(a, b)))
    return {"comparable": True, "n": int(np.prod(a.shape)), "n_bits_differ": int(n_diff),
            "bitwise_equal": n_diff == 0.0, "max_abs": max_abs,
            "rel_l2": float(np.sqrt(num / den)) if den > 0 else (0.0 if num == 0 else float("inf")),
            "min_row_cos": min_cos, "rows_nonzero": int(n_live)}


def bench_arm_outputs(fac, frozen, lora, dev_batch, n_buckets: int, vision_precision: str):
    """One arm's forward outputs on the bench batch, left on device for ``diff_stats``: the frozen vision tower's
    features (sharded; None for a text-only batch) and the replicated embedding table ``[n_docs, H]``.

    The table is computed in ONE pass over all bins, also for a GradCache geometry (production runs pass 1 per
    micro-batch). Both arms use the same function, so the comparison is like for like.
    """
    import jax

    vis = (jax.jit(lambda f_, b_: fac._vision_all(f_, b_, n_buckets, vision_precision))(frozen, dev_batch)
           if n_buckets else None)
    emb = jax.jit(lambda f_, lo_, b_: fac._embed_all(f_, lo_, b_, n_buckets, vision_precision)[0])(
        frozen, lora, dev_batch)
    return vis, emb


def arm_model_config(qcfg, mc_arm):
    """The model config a ``--bench_ab`` arm must run: ``qcfg`` with the arm's training options re-applied
    (training_qwen35_config only overrides the training fields of text_config, so it is idempotent on qcfg)."""
    from openembed import model_tpu as MT_
    return MT_.training_qwen35_config(qcfg, mc_arm)


def _bench_barrier(name: str):
    """All processes line up before a timed bench step. block_until_ready(dev) only waits for THIS host's transfer;
    the SPMD step cannot start until every host has dispatched, so a slow host (its loader still decoding) used to
    be counted into worker 0's clock -- 2026-09-24 stashab_b: a stash arm read 34.0 s where the trace of the same
    program gave 29.7 s of device time. No-op on a single process."""
    import jax
    if jax.process_count() > 1:
        from jax.experimental import multihost_utils
        multihost_utils.sync_global_devices(name)


def _round_robin(labels, iters: int, time_one, window_peak):
    """``iters`` rounds; each round times every label once, in order (``time_one(label) -> seconds``). Returns
    (samples per label in timing order, peak of ``window_peak()`` over each label's own timed calls)."""
    raw = {label: [] for label in labels}
    peaks = {label: 0.0 for label in labels}
    for _ in range(iters):
        for label in labels:
            window_peak()
            raw[label].append(time_one(label))
            peak, _ = window_peak()
            peaks[label] = max(peaks[label], float(peak or 0.0))
    return raw, peaks


def _bench_result(ts, compile_s, prec, over, m, peak) -> dict:
    """One arm's timing record: p50 (a proper median), min, raw samples in timing order, compile time, config."""
    raw = list(ts)
    ts = sorted(ts)
    # median proper (with 2 iterations the old ts[len // 2] picked the LARGER sample)
    p50 = (0.5 * (ts[len(ts) // 2 - 1] + ts[len(ts) // 2]) if len(ts) % 2 == 0 else ts[len(ts) // 2]) if ts \
        else float("nan")
    return dict(p50=p50, min=ts[0] if ts else float("nan"), samples=[round(x, 4) for x in raw], compile_s=compile_s,
                matmul_precision=prec, overrides=over, loss=m["loss"], grad_norm=m["grad_norm"], hbm_peak_gib=peak)


def run_bench_ab(args, factory, state_host, frozen, prepare_step, start_step, mesh, qcfg, mcfg, loss_cfg,
                 ocfg, tx, hbm, log, gs_map=None):
    """One real batch, one checkpoint, production shapes: time the FULL train step under each setting and
    compare what each setting computes -- vision features, embeddings, loss and the LoRA gradients leaf by leaf.

    Why not a flag inside the training loop: a gradient comparison needs the gradient TREES of two runs, and
    the training step does not return them. Doing it here keeps the production step untouched, reuses the
    entire real setup (weights, loader, geometry table, mesh, optimizer) and costs one extra compile per arm
    instead of one in every production run.

    ``--bench_ab`` arms: see ``parse_bench_arms`` (matmul precision values, or ``key=value`` TrainModelConfig
    overrides such as ``patch_norm=lut,patch_norm=arith``). Arm 0 is the reference.

    Why the same-batch comparison is the numerics check and a training A/B is not: the loader's per-step
    CONTENT is not reproducible across runs. Decode results enter each dataset's ready queue in completion
    order (``loader._collect`` waits FIRST_COMPLETED), so which offered rows ship and which carry depends on
    timing. Two production runs see the same datasets per step and the same multiset of rows, but different
    batches from step 0 -- their losses cannot be compared step by step (measured 2026-09-22, pnab2).
    """
    import jax
    import jax.numpy as jnp                                                   # noqa: F401
    from openembed import lora as LR
    from openembed import state as ST
    from openembed import train_step as TS_

    arms = parse_bench_arms(args.bench_ab, args.matmul_precision, mcfg)
    meta, geo_b, host_arrays, n_micro, _ = prepare_step(start_step)
    sig = TS_.host_batch_signature(host_arrays)
    log(f"bench_ab: geometry={geo_b.geometry_id} dataset={meta['dataset_id']} n_micro={n_micro} "
        f"rows={meta['counts']['rows_valid']} tokens_used={meta['counts']['tokens_used']} "
        f"arms={[(a[0], a[1], a[2]) for a in arms]} numerics={bool(args.bench_numerics)}")
    if mcfg.gdn_skip_dead or any(a_[2].get("gdn_skip_dead") for a_ in arms):
        # 2026-10-13: what gdn_skip_dead can skip on each chip of this host; the step waits for the slowest chip, and
        # openembed.packer places text documents in the lowest shard with room
        from models import gdn_pallas as GP_
        seg_ = np.asarray(host_arrays["segment_ids"])                       # [chips, bins, L]
        log(f"bench_ab: per chip token fill {[round(float(np.mean(s > 0)), 3) for s in seg_]}, GDN chunks "
            f"skipped by gdn_skip_dead (chunk {args.gdn_chunk_size}) "
            f"{[round(float(GP_.skipped_chunks(s > 0, args.gdn_chunk_size).mean()), 3) for s in seg_]}")
    results, grads_by_arm, numerics = {}, {}, {}
    pending = {}                                  # --bench_interleave: compiled + warmed arms awaiting round-robin timing
    ref_outputs = None
    n_buckets = sum(1 for k in host_arrays if k.endswith("_u8"))
    for i_arm, (label, prec, over) in enumerate(arms):
        jax.config.update("jax_default_matmul_precision", prec)
        mc_arm = dataclasses.replace(mcfg, **over) if over else mcfg
        # The LLM reads attention_impl / gdn_impl / remat_policy from the MODEL config (qcfg.text_config), not from
        # mcfg: rebuild it per arm. Before 2026-09-23 only mcfg was replaced, so such arms ran the reference program
        # (a probe: three "different" arms, bitwise-identical gradients).
        qcfg_arm = arm_model_config(qcfg, mc_arm)
        t_ = qcfg_arm.text_config
        log(f"  arm {label}: attention_impl={t_.attention_impl} gdn_impl={t_.gdn_impl} "
            f"gdn_skip_dead={t_.gdn_skip_dead or 'off'} remat_policy={t_.remat_policy} "
            f"patch_norm={mc_arm.patch_norm} vision_attention={mc_arm.vision_attention}"
            + (f" vision_flash_opts={mc_arm.vision_flash_opts}" if mc_arm.vision_flash_opts else ""))
        fac = TS_.StepFactory(qcfg=qcfg_arm, mcfg=mc_arm, loss_cfg=loss_cfg, ocfg=ocfg, tx=tx, mesh=mesh)
        # the stash of this program exactly as training would pick it: an arm's own gradcache_stash, else the run's
        # per-geometry cap (--gradcache_stash_by_geometry), else the run default. Before 2026-09-24 the bench used
        # the run default only -- with the new defaults (-1) an it2i_large arm would have stashed all 5 micro-batches
        # (95 GiB, compile OOM) where training stashes 3.
        stash_arm = (over["gradcache_stash"] if "gradcache_stash" in over
                     else (gs_map or {}).get(geo_b.geometry_id, mc_arm.gradcache_stash))
        log(f"  arm {label}: gradcache_stash of this program = {fac.resolve_stash(n_micro, stash_arm)} "
            f"(n_micro {n_micro})")
        # The train step donates argument 0, so a replicated state survives exactly ONE call. Each arm gets a
        # fresh copy of the SAME restored host state, and the gradient is taken BEFORE any timed step advances
        # it -- otherwise arm 2 would be differentiating a different model than arm 1.
        state0 = TS_.replicate_tree(state_host, mesh)
        state0 = ST.OpenEmbedTrainState(step=state0.step, trainable=state0.trainable, opt_state=state0.opt_state,
                                   hparams=state0.hparams)
        # fac.grads = the train step's own dispatch (single pass / GradCache + the arm's gradcache_stash). Before
        # 2026-09-24 this called _grads_gradcache without the stash, so a stash arm's gradients were the unstashed ones.
        g_fn = jax.jit(lambda s_, f_, b_: fac.grads(s_, f_, b_, n_buckets, mc_arm.vision_precision, n_micro,
                                                     stash=stash_arm)[3])
        grads = jax.device_get(g_fn(state0, frozen, TS_.put_host_batch(host_arrays, mesh)))

        if args.bench_numerics:
            try:
                outs = bench_arm_outputs(fac, frozen, state0.trainable["lora"], TS_.put_host_batch(host_arrays, mesh),
                                         n_buckets, mc_arm.vision_precision)
            except Exception as e:                                            # noqa: BLE001
                # A compile OOM is deterministic, so every host takes this branch together.
                outs = None
                log(f"  {label}: forward outputs NOT compared ({type(e).__name__}: {str(e)[:200]})")
            if i_arm == 0:
                ref_outputs = outs
            elif outs is not None and ref_outputs is not None:
                numerics[label] = {
                    "vision": diff_stats(ref_outputs[0], outs[0]) if outs[0] is not None else None,
                    "embedding": diff_stats(ref_outputs[1], outs[1]),
                }
            del outs
        del state0

        st = TS_.replicate_tree(state_host, mesh)
        st = ST.OpenEmbedTrainState(step=st.step, trainable=st.trainable, opt_state=st.opt_state, hparams=st.hparams)
        fn = fac.train_step(sig, host_arrays.keys(), n_micro=n_micro, stash=stash_arm)
        t0 = time.time()
        st, m = fn(st, frozen, TS_.put_host_batch(host_arrays, mesh))
        m = TS_.metrics_to_host(m)
        compile_s = time.time() - t0
        for _ in range(max(0, args.bench_warmup)):
            st, m2 = fn(st, frozen, TS_.put_host_batch(host_arrays, mesh))
            TS_.metrics_to_host(m2)
        grads_by_arm[label] = grads
        if args.bench_interleave:
            pending[label] = dict(fn=fn, st=st, m=m, compile_s=compile_s, prec=prec, over=over)
            continue
        hbm.window_peak()
        ts = []
        for _ in range(args.bench_iters):
            dev = TS_.put_host_batch(host_arrays, mesh)
            # the transfer is asynchronous: wait for it BEFORE the clock starts, or host load (another process on
            # any of the hosts) leaks into the device time -- 2026-09-24 noiseab: the same arm read 23.0 vs 26.4 s
            jax.block_until_ready(dev)
            _bench_barrier(f"bench_seq_{label}")
            t = time.time()
            st, m2 = fn(st, frozen, dev)
            TS_.metrics_to_host(m2)
            ts.append(time.time() - t)
        peak, _ = hbm.window_peak()
        results[label] = _bench_result(ts, compile_s, prec, over, m, peak)
        log(f"  {label:24s} p50 {results[label]['p50']:7.3f}s  min {results[label]['min']:7.3f}s  "
            f"loss {m['loss']:.9g}  grad_norm {m['grad_norm']:.9g}  hbm {peak}  (compile {compile_s:.0f}s)")

    if pending:                                                               # --bench_interleave: round-robin
        def time_one(label):
            pd = pending[label]
            # the jit cache key includes the matmul precision flag: restore the arm's or it would re-trace
            jax.config.update("jax_default_matmul_precision", pd["prec"])
            dev = TS_.put_host_batch(host_arrays, mesh)
            jax.block_until_ready(dev)
            _bench_barrier(f"bench_rr_{label}")
            t = time.time()
            pd["st"], m2 = pd["fn"](pd["st"], frozen, dev)
            TS_.metrics_to_host(m2)
            return time.time() - t

        raw, peaks = _round_robin(list(pending), args.bench_iters, time_one, hbm.window_peak)
        for label, pd in pending.items():
            m = pd["m"]
            results[label] = _bench_result(raw[label], pd["compile_s"], pd["prec"], pd["over"], m, peaks[label])
            log(f"  {label:24s} p50 {results[label]['p50']:7.3f}s  min {results[label]['min']:7.3f}s  "
                f"loss {m['loss']:.9g}  grad_norm {m['grad_norm']:.9g}  hbm {peaks[label]}  "
                f"(compile {pd['compile_s']:.0f}s, round-robin)")
        pending.clear()

    ref = arms[0][0]
    out = {"geometry": geo_b.geometry_id, "dataset": meta["dataset_id"], "n_micro": n_micro,
           "rows_valid": meta["counts"]["rows_valid"], "tokens_used": meta["counts"]["tokens_used"],
           "iters": args.bench_iters, "arms": results, "reference": ref, "leaf_rel_err": {}, "numerics": {}}
    for label, _, _ in arms[1:]:
        per_leaf, num, den, n_same = {}, 0.0, 0.0, 0
        fa = dict(LR.tree_paths(grads_by_arm[ref]["lora"]))
        fb = dict(LR.tree_paths(grads_by_arm[label]["lora"]))
        for path, a_ in fa.items():
            b_ = fb[path]
            n_same += int(np.array_equal(np.asarray(a_), np.asarray(b_)))
            d = np.asarray(a_, np.float64) - np.asarray(b_, np.float64)
            na = float(np.sum(np.asarray(a_, np.float64) ** 2))
            per_leaf["/".join(path)] = float(np.sqrt(np.sum(d ** 2) / max(na, 1e-300)))
            num += float(np.sum(d ** 2))
            den += na
        vals = sorted(per_leaf.values())
        out["leaf_rel_err"][label] = {
            "global": float(np.sqrt(num / max(den, 1e-300))),
            "median": vals[len(vals) // 2], "max": vals[-1], "n_leaves": len(vals),
            "n_leaves_bitwise_equal": n_same,
            "worst": sorted(per_leaf.items(), key=lambda kv: -kv[1])[:8],
        }
        r = out["leaf_rel_err"][label]
        la, lb = float(results[ref]["loss"]), float(results[label]["loss"])
        nm = dict(numerics.get(label) or {})
        nm.update(loss_bitwise_equal=bool(np.float32(la).tobytes() == np.float32(lb).tobytes()),
                  loss_abs_diff=abs(la - lb), grad_scale_equal=bool(np.array_equal(
                      np.asarray(grads_by_arm[ref]["log_logit_scale"]),
                      np.asarray(grads_by_arm[label]["log_logit_scale"]))))
        out["numerics"][label] = nm
        log(f"  {label} vs {ref}: wall {results[label]['p50']/results[ref]['p50']:.4f}x | "
            f"gradient rel L2 global {r['global']:.3e} median {r['median']:.3e} max {r['max']:.3e} "
            f"(bitwise equal {n_same}/{r['n_leaves']} leaves) | loss {lb:.9g} vs {la:.9g} "
            f"bitwise_equal={nm['loss_bitwise_equal']}")
        for part in ("vision", "embedding"):
            s = nm.get(part)
            if s:
                log(f"      {part:9s} bitwise_equal={s.get('bitwise_equal')} differ {s.get('n_bits_differ')}/{s.get('n')} "
                    f"max abs diff {s.get('max_abs', float('nan')):.3e} rel L2 {s.get('rel_l2', float('nan')):.3e} "
                    f"min row cosine {s.get('min_row_cos', float('nan')):.9f}")
    with open(os.path.join(args.out_dir, f"bench_ab_{args.run_id}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    log(f"bench_ab -> {os.path.join(args.out_dir, f'bench_ab_{args.run_id}.json')}")



def run_bench_bins(args, factory, state_host, frozen, loader, table, mesh, qcfg, mcfg, loss_cfg,
                   ocfg, tx, hbm, log):
    """Same documents, same valid tokens, different bin_len: what does the SHAPE change cost?

    The packer never splits a document -- a row longer than ``bin_len`` is dropped whole
    (``dropped_oversized``) -- so a shorter bin is only a fair comparison when NOTHING is dropped. This
    repacks the IDENTICAL row objects the loader just handed its packer (``keep_last_offered``) and refuses
    to report an arm whose shipped rows or used tokens differ from the baseline's. Position ids and
    segment ids are rebuilt by the same packer from the same rows, so document isolation is unchanged.

    This measures ONE thing: the device cost of that shape change at fixed content. It is not an attention
    figure and it is not a bound on any kernel change.
    """
    import math

    import jax

    from openembed import model_tpu as MT
    from openembed import state as ST
    from openembed import train_step as TS_
    from openembed.packer import StepPacker

    rows = getattr(loader, "last_offered", None)
    geo0 = getattr(loader, "last_geometry", None)
    if not rows or geo0 is None:
        raise SystemExit("bench_bins needs loader.keep_last_offered; no rows were stashed")
    lens = [int(x) for x in args.bench_bins.split(",") if x.strip()]
    # ProcessedRow.docs() is a METHOD and n_tokens a property (processor.py:156) -- read it, do not guess.
    doc_lens = sorted(int(d.n_tokens) for r in rows for d in r.docs())
    log(f"bench_bins: geometry={geo0.geometry_id} rows_offered={len(rows)} docs={len(doc_lens)} "
        f"doc_len max={doc_lens[-1]} p99={doc_lens[int(0.99 * (len(doc_lens) - 1))]} "
        f"p50={doc_lens[len(doc_lens) // 2]} bin_lens={lens}")

    base = None
    out = {"geometry": geo0.geometry_id, "max_doc_len": doc_lens[-1] if doc_lens else None, "arms": {}}
    for L in lens:
        n_bins = int(math.ceil(geo0.n_bins * geo0.bin_len / L))
        n_bins += (-n_bins) % geo0.n_shards
        try:
            g2 = dataclasses.replace(geo0, bin_len=L, n_bins=n_bins).validate()
        except Exception as e:                                                # noqa: BLE001
            log(f"  bin_len={L}: invalid geometry ({e}) -- skipped")
            continue
        res = StepPacker(g2).pack(step=0, dataset_id=out["geometry"], rows=list(rows), n_carry=0,
                                  host_index=jax.process_index(), n_hosts=jax.process_count())
        c = res.batch["meta"]["counts"]
        key = dict(rows_valid=c["rows_valid"], tokens_used=c["tokens_used"], docs=c.get("docs_valid"),
                   dropped=len(res.dropped), carried=len(res.carried))
        if base is None:
            base = key
        same = (key["rows_valid"] == base["rows_valid"] and key["tokens_used"] == base["tokens_used"]
                and key["dropped"] == 0 == base["dropped"])
        if not same:
            log(f"  bin_len={L:5d} n_bins={n_bins:4d}  different content, discarded: {key} vs baseline {base}")
            out["arms"][L] = {"invalid": key}
            continue
        host_arrays, _ = MT.prepare_host_batch(res.batch, g2, vision_config=qcfg.vision_config,
                                               host_index=jax.process_index(), n_hosts=jax.process_count())
        n_micro = MB_FOR(args, out["geometry"])
        host_arrays = TS_.pad_bins_for_micro(host_arrays, n_micro, qcfg.text_config.pad_token_id)
        sig = TS_.host_batch_signature(host_arrays)
        fn = factory.train_step(sig, host_arrays.keys(), n_micro=n_micro)
        st = TS_.replicate_tree(state_host, mesh)
        st = ST.OpenEmbedTrainState(step=st.step, trainable=st.trainable, opt_state=st.opt_state, hparams=st.hparams)
        st, m = fn(st, frozen, TS_.put_host_batch(host_arrays, mesh))
        TS_.metrics_to_host(m)
        for _ in range(max(0, args.bench_warmup)):
            st, m2 = fn(st, frozen, TS_.put_host_batch(host_arrays, mesh))
            TS_.metrics_to_host(m2)
        hbm.window_peak()
        ts = []
        for _ in range(args.bench_iters):
            dev = TS_.put_host_batch(host_arrays, mesh)
            t = time.time()
            st, m2 = fn(st, frozen, dev)
            mm = TS_.metrics_to_host(m2)
            ts.append(time.time() - t)
        peak, _ = hbm.window_peak()
        ts.sort()
        out["arms"][L] = dict(n_bins=n_bins, p50=ts[len(ts) // 2], min=ts[0], hbm_peak_gib=peak,
                              loss=mm["loss"], **key)
        log(f"  bin_len={L:5d} n_bins={n_bins:4d}  p50 {ts[len(ts)//2]:7.3f}s  hbm {peak}  "
            f"rows={key['rows_valid']} tokens={key['tokens_used']} dropped={key['dropped']}  loss {mm['loss']:.6f}")
    with open(os.path.join(args.out_dir, f"bench_bins_{args.run_id}.json"), "w") as f:
        json.dump(out, f, indent=1, default=float)
    log("bench_bins: the differences are the device cost of the shape change at fixed content; not the attention share, nor a bound on any kernel change.")


def MB_FOR(args, gid):
    mb = {}
    for part in (args.micro_batches_by_geometry or "").split(","):
        if ":" in part:
            k, v = part.split(":", 1)
            mb[k.strip()] = int(v)
    return mb.get(gid, int(args.micro_batches))


from openembed.run_plan_inputs import disable_datasets, parse_share_multipliers, share_multiplier, training_shares  # noqa: E402,F401


def load_registry_specs(args):
    """(specs, instructions) of --registry, with the datasets that --registry_disable names disabled."""
    from openembed.registry import load_registry
    specs, instr = load_registry(args.registry)
    return disable_datasets(specs, getattr(args, "registry_disable", "")), instr


def should_checkpoint(step: int, last_step: int, every: int) -> bool:
    """After ``step`` updates: every ``every`` steps, and at the run's LAST step when that is not a multiple (a run
    whose length is derived from pairs ends anywhere: 100M pairs are 13,865 steps, and without this its final weights
    would be the ones of step 13,500). Not for a run shorter than ``every``: `--ckpt_every 1000000` is how the smokes
    and timing runs say "no checkpoint". The loader position saved with a last-step checkpoint is the one of the last
    periodic snapshot: a resume from it replays the steps in between, it never skips (loader docstring)."""
    if not every or every <= 0 or step <= 0:
        return False
    return step % every == 0 or (step == last_step and last_step > every)


def read_before_next(step: int, *, steps: int, ckpt_every: int = 0, regress_at: int = 0, fail_at: int = 0,
                     stop_after: int = 0, trace_lo: int = -1, trace_stop: bool = False) -> str:
    """--dispatch_ahead: why step ``step`` must be finished (its metrics read, everything after it in the loop done)
    BEFORE step + 1 is dispatched; '' when it need not. The train step donates the state, so whatever reads the state
    after an update must run before the next dispatch: the checkpoint, the regression check (``ckpt_every`` /
    ``regress_at`` as the loop tests them: 0 = none), and the steps after which the loop stops (the last one,
    --stop_after_step, this process's --fail_at_step drill); a trace window starts and stops with no step in flight.
    The loop also finishes the step in flight before a program's first call."""
    done = step + 1                                                           # updates applied once this step ends
    if done >= steps:
        return "last step"
    if regress_at and done == regress_at:
        return "regression check"
    if should_checkpoint(done, steps, ckpt_every):
        return "checkpoint"
    if fail_at and done == fail_at:
        return "restart drill"
    if stop_after and done >= stop_after:
        return "stop_after_step"
    if trace_lo >= 0 and done == trace_lo:
        return "trace start"
    if trace_stop:
        return "trace stop"
    return ""


def run_plan_for(args, n_hosts: int, specs=None, table=None):
    """Per-dataset pairs per step and the run's length in steps (openembed.run_plan), or None when the run asks for neither
    (--min_steps_per_pass 0 and --pairs_budget 0: every step at the full size, steps as given -- every run up to
    2026-09-29). Sets ``args.steps`` / ``args.total_steps`` from --pairs_budget.

    Returns {"shares": shares of PAIRS, "held": datasets at their epoch cap, "caps": dataset -> rows per host,
    "step_shares": what the schedule gets, "per_step": dataset -> pairs per step, "describe": the log record}."""
    if args.min_steps_per_pass <= 0 and args.pairs_budget <= 0:
        return None
    if args.data != "real":
        raise SystemExit("--min_steps_per_pass / --pairs_budget need --data real")
    from openembed import run_plan as RP
    if specs is None:
        specs, _ = load_registry_specs(args)
    full = args.real_datasets.strip().lower() == "all"
    if full:
        shares, held = training_shares(specs, args.epoch_cap_budget_pairs, parse_share_multipliers(args.share_multipliers))
    else:
        if args.pairs_budget > 0:
            raise SystemExit("--pairs_budget needs --real_datasets all (a named list has no share table)")
        shares, held = {d: 1.0 for d in args.real_datasets.split(",") if d}, []
    by = {s_.name: s_ for s_ in specs}
    if args.rows:
        grows = {n: int(args.rows) for n in shares}
    else:
        if table is None:
            # the table train_config_stage1.GEOMETRY_TABLE names (that module imports the model code, which
            # a plan does not need); only the ROWS of each geometry are read here
            os.environ["OPENEMBED_VISUAL_BUDGET"] = str(args.visual_budget)
            os.environ["OPENEMBED_DOC_BUDGET"] = str(args.doc_budget)
            from openembed.geometry import load_geometry_table
            table = load_geometry_table(args.geometry_table
                                        or os.path.join(REPO, "configs", "openembed", "geometries_stage1.py"))
        grows = {n: int(table[by[n].geometry].rows) for n in shares}
    rows = {n: int(by[n].rows or 0) for n in shares}
    caps = RP.row_caps(rows, grows, n_hosts, min_steps_per_pass=args.min_steps_per_pass,
                       min_pairs_per_step=args.min_pairs_per_step)
    per = RP.pairs_per_step(shares, grows, caps, n_hosts)
    if args.pairs_budget > 0:
        steps = RP.steps_for_pairs(args.pairs_budget, shares, per)
        for name in ("steps", "total_steps"):
            if getattr(args, name) not in (0, steps):
                raise SystemExit(f"--pairs_budget {args.pairs_budget:,.0f} is {steps} steps, but --{name} "
                                 f"{getattr(args, name)} was given: pass 0 (derive it) or {steps}")
            setattr(args, name, steps)
    return {"shares": shares, "held": held, "caps": caps, "per_step": per,
            "step_shares": RP.step_shares(shares, grows, caps),
            "describe": RP.describe(shares, rows, grows, caps, n_hosts, pairs=args.pairs_budget)}


_SCHEDULE_FIELDS = dict(peak_lr=0.0, warmup_frac=0.0, min_lr=0.0, total_steps=0, logit_scale_lr_mult=1.0)


def scale_group_of(geometry_id: str, host_arrays) -> int:
    """Task group of a step for --logit_scale_groups 4 (2026-10-19): 0 = the batch holds label-pool columns
    (classification), 1 = document pages (a *_doc geometry), 2 = text only (t2t*), 3 = everything else (image / text
    retrieval, VQA, grounding). Decided per host from its own batch; the step uses process 0's value."""
    if bool(np.asarray(host_arrays["c_is_label_pool"]).any()):
        return 0
    fam = str(geometry_id).split("__")[0]
    if fam.endswith("_doc"):
        return 1
    if fam.startswith("t2t"):
        return 2
    return 3


def kd_fingerprint(kd_cfg) -> dict:
    """KDConfig for the run fingerprint. The feature-distillation and decoupled-KD fields appear only when they are
    on, so the fingerprint of a run without them is what it was before the fields existed (its resume keeps working)."""
    d = dataclasses.asdict(kd_cfg)
    if not kd_cfg.feat_weight:
        for k in ("feat_weight", "feat_grad_scale", "feat_gate"):
            d.pop(k, None)
    if not kd_cfg.dkd:
        for k in ("dkd", "dkd_alpha", "dkd_beta"):
            d.pop(k, None)
    if not kd_cfg.fn_gate:
        for k in ("fn_gate", "fn_margin", "fn_row_frac"):
            d.pop(k, None)
    return d


def staging_device(on: bool):
    """A context under which new arrays go to the CPU device. A large trainable tree is staged in host RAM before the
    placement, not on the process's first chip: 2026-10-30, the first 9B full fine-tuning smoke (--llm_full, 6.9 B
    deltas = 25.8 GiB float32 plus two Adam moments) created them with jnp.zeros / tx.init on chip 0 of every host
    and kept them referenced after the FSDP placement: 86.8 GiB resident on chip 0, 4.6 GiB on the other chips, and no
    program could load there (14.6 GiB wanted, 8.6 free)."""
    import contextlib
    import jax
    # this process's own CPU device: jax.devices("cpu")[0] is process 0's, and on the other hosts of a pod it is not
    # local ("Device assignment ... does not have any local devices", the 03:24 smoke on a v5p-128 pod)
    return jax.default_device(jax.local_devices(backend="cpu")[0]) if on else contextlib.nullcontext()


def stray_single_device_arrays(min_bytes: int) -> tuple:
    """(count, bytes, largest shapes) of this process's live arrays that sit on ONE device and hold at least
    ``min_bytes``: what the placement left behind. The staged copies, once dropped, are no longer here; the placed
    state is sharded (NamedSharding), so it never counts. Logged after the placement."""
    import jax
    from jax.sharding import SingleDeviceSharding
    found, arrays = [], []
    live = list(jax.live_arrays())
    shards = set()                      # the per-device pieces of a placed (sharded or replicated) array are listed too
    for a in live:
        try:
            if not isinstance(a.sharding, SingleDeviceSharding):
                shards.update(id(piece) for piece in getattr(a, "_arrays", None) or ())
        except Exception:                                                      # noqa: BLE001
            pass
    for a in live:
        try:
            if id(a) in shards:
                continue
            if isinstance(a.sharding, SingleDeviceSharding) and int(a.nbytes) >= min_bytes:
                found.append((int(a.nbytes), tuple(a.shape), str(a.dtype), len(arrays)))
                arrays.append(a)
        except Exception:                                                      # noqa: BLE001  (a deleted array)
            pass
    found.sort(reverse=True)
    top = [f[1:3] for f in found[:4]]
    if found and os.environ.get("OPENEMBED_STRAY_DEBUG") == "1":   # who holds the largest one (dict keys / caller locals)
        import gc as _g
        a = arrays[found[0][3]]
        refs = []
        for r in _g.get_referrers(a):
            if isinstance(r, dict):
                refs.append(("dict", [k for k, v in r.items() if v is a][:3]))
            else:
                refs.append((type(r).__name__,))
        fl = sys._getframe(1).f_locals
        names = [k for k, v in fl.items() if v is a or (isinstance(v, (dict, list, tuple)) and
                 any(x is a for x in jax.tree_util.tree_leaves(v)))]
        top.append(("debug", refs[:8], names))
    return len(found), sum(f[0] for f in found), top


def device_checksum(tree) -> list:
    """Per-leaf checksums of a device tree, computed ON the devices (2026-10-17, FSDP: a split tree cannot be pulled
    to one host): each leaf's bit pattern summed as uint32 (wrapping). Equal trees give equal lists."""
    import jax
    import jax.numpy as jnp
    from jax import lax

    def one(x):
        width = x.dtype.itemsize
        bits = lax.bitcast_convert_type(x, {1: jnp.uint8, 2: jnp.uint16}.get(width, jnp.uint32))
        return jnp.sum(bits.astype(jnp.uint32), dtype=jnp.uint32)
    return [int(v) for v in jax.device_get(jax.jit(lambda ls: [one(x) for x in ls])(jax.tree_util.tree_leaves(tree)))]


def program_store_configs(mcfg, ocfg, loss_cfg, hf_config_sha256, mesh_axes, device_kind, kd_cfg=None, fsdp=None):
    """The configs that identify a stored program (openembed.program_store.program_key). The LR schedule -- peak_lr,
    warmup_frac, min_lr, total_steps, logit_scale_lr_mult -- is a RUNTIME input of the program (state.hparams, see
    openembed.state), so it is normalised away here: 2026-09-26 the first formal run found 0/25 stored programs because
    --total_steps 2000 differed from the 150-step A/Bs that had exported them. b1 / b2 / eps / weight decay / clip are
    compile-time constants of the optax chain and stay in the key."""
    out = {"model": mcfg, "optim": dataclasses.replace(ocfg, **_SCHEDULE_FIELDS), "loss": loss_cfg,
           "hf_config_sha256": hf_config_sha256, "mesh_axes": list(mesh_axes), "device_kind": str(device_kind)}
    if kd_cfg is not None:                     # distillation is compiled in (weight, temperature, mode)
        out["kd"] = kd_cfg
    if fsdp is not None:                       # 2026-10-17: only with --fsdp 1, so every stored program keeps its key
        out["fsdp"] = fsdp
    return out


def main(argv=None):
    args = build_parser().parse_args(argv)
    t_start = time.time()
    log(f"no_crash_dump: {no_crash_dump()}")            # before anything large is allocated
    log(f"disk_full_tolerant: {DF.install_stdio()}")    # from here on a full disk costs log lines, not the run
    import jax
    if args.distributed:                      # multi-host: before any device is touched (orbax needs it for ckpt)
        # OPENEMBED_HEARTBEAT_MISSES (2026-10-15): the coordination service declares a task dead after this many
        # missed 10-second heartbeats (JAX default 10 = 100 s) and then aborts every other task. On a shared pod another
        # user's CPU/memory burst stalled one host for a few minutes twice on 2026-10-15 (us-east5 a v5p-64 pod worker 6),
        # each time costing the whole run ~50 min (restart from the last checkpoint). 60 = 10 min: a stalled host is waited
        # for at its next collective instead; a host that is really gone still ends the run, 9 min later than before.
        # jax.distributed.initialize() does not expose the knobs; the State method does (jax 0.5.3, service and client
        # sides); a JAX without them keeps the default. Read from the environment so the launcher needs no change: the
        # launch env of the pod's launcher is inherited by the trainer, also across the launcher's own restarts.
        misses = int(os.environ.get("OPENEMBED_HEARTBEAT_MISSES", "10"))
        import inspect as _inspect
        from jax._src.distributed import global_state as _jds
        if misses != 10 and "service_max_missing_heartbeats" in _inspect.signature(_jds.initialize).parameters:
            _jds.initialize(service_max_missing_heartbeats=misses, client_max_missing_heartbeats=misses)
            log(f"jax.distributed: heartbeat tolerance {10 * misses} s (OPENEMBED_HEARTBEAT_MISSES={misses})")
        else:
            jax.distributed.initialize()
            log("jax.distributed: default heartbeat tolerance (100 s)"
                + ("" if misses == 10 else f"; OPENEMBED_HEARTBEAT_MISSES={misses} ignored: this JAX exposes no such option"))
    jax.config.update("jax_default_matmul_precision", args.matmul_precision)
    assert jax.config.jax_default_matmul_precision == args.matmul_precision, "precision flag not set"
    if args.compilation_cache_dir:
        if "://" not in args.compilation_cache_dir:            # gs:// is created by jax (epath); makedirs would make ./gs:
            os.makedirs(args.compilation_cache_dir, exist_ok=True)
        jax.config.update("jax_compilation_cache_dir", M.physical(args.compilation_cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 1.0)
    import jax.numpy as jnp
    import flax
    import optax
    import orbax.checkpoint as ocp

    from convert_qwen35_hf_to_flax import load_params
    from models.configuration_qwen3_5 import Qwen35Config
    import train_config_stage1 as C
    from openembed import lora as LO
    from openembed import model_tpu as MT
    from openembed import registry as RG
    from openembed import smoke_data as SD
    from jax.experimental import multihost_utils
    from openembed import fsdp as FS
    from openembed import state as ST
    from openembed import train_step as TS
    from openembed.checkpointing import CheckpointIO
    from openembed.losses import KDConfig, LossConfig

    os.makedirs(args.out_dir, exist_ok=True)
    metrics_path = os.path.join(args.out_dir, "metrics.jsonl")
    info = {"run_id": args.run_id, "argv": sys.argv, "host": os.uname().nodename, "pid": os.getpid(),
            "versions": {"jax": jax.__version__, "flax": flax.__version__, "optax": optax.__version__,
                         "orbax": getattr(ocp, "__version__", "?"), "numpy": np.__version__},
            "matmul_precision": jax.config.jax_default_matmul_precision,
            "compilation_cache_dir": jax.config.jax_compilation_cache_dir,
            "process_count": jax.process_count(), "process_index": jax.process_index(),
            "devices": [str(d) for d in jax.devices()], "local_devices": jax.local_device_count(),
            "slices": sorted({int(getattr(d, "slice_index", 0)) for d in jax.devices()}),
            "gcs_map": [list(p_) for p_ in M.pairs()], "registry_disable": args.registry_disable}
    log(f"start {json.dumps(info)}")
    plan = run_plan_for(args, jax.process_count())
    if plan is not None:
        d_ = dict(plan["describe"])
        d_.pop("by_dataset", None)
        log(f"run plan: {json.dumps(d_)} steps={args.steps} total_steps={args.total_steps}")
        log("run plan: rows per host of the capped datasets: "
            + ", ".join(f"{n} {c}" for n, c in sorted(plan["caps"].items(), key=lambda kv: (kv[1], kv[0]))))

    # ------------------------------------------------------------------ model config + frozen base
    base_cfg = Qwen35Config.from_json_file(args.hf_config)
    mcfg = MT.TrainModelConfig(attention_impl=args.attention_impl, gdn_chunk_size=args.gdn_chunk_size, remat=True,
                               gdn_impl=args.gdn_impl, gdn_skip_dead=args.gdn_skip_dead,
                               vision_attention=args.vision_attention,
                               vision_flash_opts=args.vision_flash_opts, patch_norm=args.patch_norm,
                               remat_policy=args.remat_policy, gradcache_stash=args.gradcache_stash,
                               remat_barrier=bool(args.remat_barrier),
                               scan_layers=not args.no_scan, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha,
                               vision_precision=args.vision_precision, vision_group=args.vision_group,
                               pool_latents=int(args.pool_latents), pool_dim=int(args.pool_dim),
                               llm_full=bool(args.llm_full), lora_freeze=bool(args.lora_freeze),
                               **({"vision_lora_rank": args.vision_lora_rank,
                                   "vision_lora_alpha": args.vision_lora_alpha,
                                   "vision_lora_group": args.vision_lora_group,
                                   "vision_lora_blocks": args.vision_lora_blocks,
                                   "vision_lora_keep_mid": bool(args.vision_lora_keep_mid),
                                   "vision_lora_freeze": bool(args.vision_lora_freeze)}
                                  if args.vision_lora_rank else
                                  {"vision_full": True, "vision_lora_group": args.vision_lora_group,
                                   "vision_lora_blocks": args.vision_lora_blocks,
                                   "vision_lora_keep_mid": bool(args.vision_lora_keep_mid)}
                                  if args.vision_full else {}))
    qcfg = MT.training_qwen35_config(base_cfg, mcfg)
    t0 = time.time()
    w_sha = sha256_file(args.weights)
    if args.weights_sha256 and w_sha != args.weights_sha256:
        raise SystemExit(f"weights sha256 {w_sha} != expected {args.weights_sha256}")
    tok_sha = sha256_file(args.tokenizer)
    params = load_params(args.weights)
    dstats = {}
    params = ST.frozen_dtype_policy(params, stats=dstats)
    frozen_llm = {k: v for k, v in params.items() if k != "visual"}
    if mcfg.scan_layers:
        frozen_llm = MT.stack_superblocks(frozen_llm, qcfg.text_config)
    frozen_host = {"llm": frozen_llm, "visual": params["visual"]}
    frozen_digest = tree_digest(frozen_host)
    log(f"weights loaded sha256={w_sha[:16]} dtype_policy={dstats} dtypes={ST.tree_dtype_counts(frozen_host)} "
        f"({time.time() - t0:.1f}s)")

    # FSDP (2026-10-17): the decoder stack is split over the chips of a slice (the layout StepFactory.specs gives);
    # several slices make the 2-D slice x data mesh. Without --fsdp: one data axis, whole copies, as always.
    n_slices = len({int(getattr(d, "slice_index", 0)) for d in jax.devices()})
    mesh = TS.make_mesh(job_devices(), n_slices=n_slices if args.fsdp else 1)
    layout = ((lambda t: FS.tree_specs(t, int(mesh.shape["data"]), min_elements=int(args.fsdp_min_elements)))
              if args.fsdp else None)
    if layout is None:
        frozen = TS.replicate_tree(frozen_host, mesh)
    else:
        frozen = FS.place(frozen_host, mesh, layout(frozen_host))
        rep_ = FS.plan_report(frozen_host, layout(frozen_host), int(mesh.shape["data"]),
                              min_elements=int(args.fsdp_min_elements))
        log(f"FSDP: mesh {dict(mesh.shape)}; frozen tree {rep_['total_bytes'] / 2 ** 30:.2f} GiB whole-copy, per "
            f"chip {rep_['per_chip_bytes'] / 2 ** 30:.2f} GiB ({rep_['split_leaves']} of {rep_['leaves']} leaves "
            f"split, {rep_['whole_bytes'] / 2 ** 30:.2f} GiB whole)")
        frozen_sum0 = device_checksum(frozen)                    # what the regress check compares under FSDP
    # The host copies -- the msgpack tree and the stacked super-block copy of the LLM -- are not read again (the
    # digest above is what the end-of-run check compares). 2026-09-27: a trainer had 19 GiB allocated at step 0
    # besides its data path.
    host_weight_gib = sum(np.asarray(x).nbytes for x in jax.tree_util.tree_leaves(frozen_host)) / 2 ** 30
    del params, frozen_llm, frozen_host
    import gc as _gc
    _gc.collect()
    log(f"frozen base {'replicated to' if layout is None else 'split over'} the devices; host copy of "
        f"{host_weight_gib:.1f} GiB dropped")

    # ------------------------------------------------------------------ LoRA + optimizer
    lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(args.seed), scan_layers=mcfg.scan_layers)
    llm_full_rec, llm_deltas_host = None, None
    if mcfg.llm_full:
        # 2026-10-29: full-rank float32 deltas of every LoRA-target Linear (zero at start: step 0 is the base model with
        # its adapters), next to the adapters in lora["blocks"]; recorded under lora.llm_full (read by the export)
        n_delta = LO.llm_delta_param_count(qcfg.text_config)
        if not args.fsdp and n_delta * 4 > (1 << 30):
            raise SystemExit(f"--llm_full 1: {n_delta:,} delta parameters ({n_delta * 4 / 2 ** 30:.1f} GiB float32, plus "
                             "two Adam moments) as whole copies on every chip: run it with --fsdp 1")
        with staging_device(True):        # 2026-10-30: zeros on the CPU device, never on chip 0 (see staging_device)
            deltas = LO.init_llm_delta_params(qcfg.text_config, scan_layers=mcfg.scan_layers)
        llm_deltas_host = jax.tree_util.tree_map(np.asarray, deltas)
        lora = LO.merge_trees(lora, deltas)
        del deltas
        llm_full_rec = {"targets": list(mcfg.lora_targets), "n_params": int(n_delta),
                        "with_adapters": bool(mcfg.lora_rank), "lora_freeze": bool(mcfg.lora_freeze),
                        "lr_mult": float(args.llm_lr_mult)}
    if mcfg.lora_freeze and not args.init_from and not args.resume:
        raise SystemExit("--lora_freeze 1 without --init_from would freeze FRESH adapters (B = 0): no-op adapters")
    lora_info = LO.check_lora_tree(lora, qcfg.text_config, scan_layers=mcfg.scan_layers, llm_full=mcfg.llm_full)
    rank_table = LO.lora_rank_table(qcfg.text_config)
    vision_lora = None
    if mcfg.vision_lora_rank:
        # adapters of the vision tower live next to the LLM's in the trainable tree (lora["visual"]); their key is
        # derived from the seed so that the LLM's adapters are what they are without them
        v_alpha = float(mcfg.vision_lora_alpha or mcfg.vision_lora_rank)
        v_tree = LO.init_vision_lora_params(qcfg.vision_config, jax.random.PRNGKey(args.seed + 7919),
                                            rank=mcfg.vision_lora_rank, alpha=v_alpha,
                                            init_scale=mcfg.lora_init_scale,
                                            last_blocks=mcfg.vision_lora_blocks)
        v_info = LO.check_vision_lora_tree(v_tree, qcfg.vision_config, rank=mcfg.vision_lora_rank, alpha=v_alpha,
                                           last_blocks=mcfg.vision_lora_blocks)
        v_blocks = [int(j) for j in LO.vision_lora_blocks(qcfg.vision_config, mcfg.vision_lora_blocks)]
        vision_lora = {"rank": int(mcfg.vision_lora_rank), "alpha": v_alpha, "group": int(mcfg.vision_lora_group),
                       "blocks": v_blocks, "depth": int(qcfg.vision_config.depth),
                       "keep_mid_block": mcfg.vision_mid_block(qcfg.vision_config.depth),
                       "targets": ["/".join(t) for t in LO.VISION_LORA_TARGETS],
                       "rank_table": LO.vision_lora_rank_table(qcfg.vision_config, mcfg.vision_lora_rank, v_alpha,
                                                               mcfg.vision_lora_blocks)}
        lora = dict(lora, visual=v_tree)
        log(f"vision lora {v_info} rank {mcfg.vision_lora_rank} alpha {v_alpha} group {mcfg.vision_lora_group} "
            f"blocks {v_blocks[0]}..{v_blocks[-1]} ({len(v_blocks)} of {int(qcfg.vision_config.depth)})"
            + (" FROZEN (forward only, not trained)" if mcfg.vision_lora_freeze else ""))
        if mcfg.vision_lora_freeze and not args.init_from and not args.resume:
            raise SystemExit("--vision_lora_freeze 1 without --init_from would freeze FRESH adapters (B = 0): no-op tower")
    elif mcfg.vision_full:
        # 2026-10-21: full-rank float32 deltas of the tower's Linears (zero at start: the tower IS the frozen tower at
        # step 0), trained through the adapters' backward path; recorded under lora.vision (read by the export)
        v_tree = LO.init_vision_delta_params(qcfg.vision_config, last_blocks=mcfg.vision_lora_blocks)
        v_info = LO.check_vision_delta_tree(v_tree, qcfg.vision_config, last_blocks=mcfg.vision_lora_blocks)
        v_blocks = [int(j) for j in LO.vision_lora_blocks(qcfg.vision_config, mcfg.vision_lora_blocks)]
        vision_lora = {"full": True, "group": int(mcfg.vision_lora_group), "blocks": v_blocks,
                       "depth": int(qcfg.vision_config.depth),
                       "keep_mid_block": mcfg.vision_mid_block(qcfg.vision_config.depth),
                       "targets": ["/".join(t) for t in LO.VISION_LORA_TARGETS], "n_params": int(v_info["n_params"])}
        lora = dict(lora, visual=v_tree)
        log(f"vision tower FULL fine-tuning: {v_info} blocks {v_blocks[0]}..{v_blocks[-1]} ({len(v_blocks)} of "
            f"{int(qcfg.vision_config.depth)}), group {mcfg.vision_lora_group}, LR x {args.vision_lr_mult:g}")
    pool_head = None
    if mcfg.pool_latents:
        # 2026-10-22: the latent attention pooling head (lora["pool"]); its key is derived from the seed so that the
        # adapters are what they are without it. v_proj is zero: step 0 reads out the <embedding> token as always.
        hidden = int(qcfg.text_config.hidden_size)
        p_tree = LO.init_pool_head_params(hidden, jax.random.PRNGKey(args.seed + 104729), latents=mcfg.pool_latents,
                                          dim=mcfg.pool_dim)
        p_info = LO.check_pool_head_tree(p_tree, hidden, latents=mcfg.pool_latents, dim=mcfg.pool_dim)
        pool_head = {"latents": int(mcfg.pool_latents), "dim": int(mcfg.pool_dim), "n_params": int(p_info["n_params"]),
                     "readout": "emb = h[<embedding>] + mean_k softmax_t(latent_k.(h_t k_proj)/sqrt(dim)) (h_t v_proj)"}
        lora = dict(lora, pool=p_tree)
        log(f"pooling head: {p_info} latents {mcfg.pool_latents} x {mcfg.pool_dim}, v_proj zero at start (step 0 = the "
            f"last-token embeddings), LR x {args.pool_lr_mult:g}")
    if not math.exp(ST.LOG_LOGIT_SCALE_INIT) <= args.logit_scale_max:
        raise SystemExit(f"--logit_scale_max {args.logit_scale_max} is below the initial scale "
                         f"{math.exp(ST.LOG_LOGIT_SCALE_INIT):g}")
    ocfg = ST.OptimConfig(peak_lr=args.peak_lr, warmup_frac=args.warmup_frac, total_steps=args.total_steps,
                          weight_decay=args.weight_decay, grad_clip=args.grad_clip,
                          logit_scale_lr_mult=args.logit_scale_lr_mult,
                          log_logit_scale_max=math.log(args.logit_scale_max))
    # feature distillation: the head is one more trainable (state.py); without it optimizer and state are the old ones
    if args.kd_feat_weight and not args.teacher_root:
        raise SystemExit("--kd_feat_weight needs --teacher_root")
    kd_head = ({"w": np.zeros((int(qcfg.text_config.hidden_size), int(args.teacher_dim)), np.float32)}
               if args.teacher_root and args.kd_feat_weight > 0 else None)
    tx = ST.make_optimizer(ocfg, kd_head=kd_head is not None, vision_full=mcfg.vision_full,
                           pool_head=bool(mcfg.pool_latents), llm_full=mcfg.llm_full)
    with staging_device(bool(mcfg.llm_full)):   # 2026-10-30: the deltas and their Adam moments stay off chip 0
        state_host = ST.init_train_state(lora, ocfg, tx, kd_head=kd_head, head_lr_mult=args.kd_head_lr_mult,
                                         vision_lr_mult=(float(args.vision_lr_mult) if mcfg.vision_full else None),
                                         pool_lr_mult=(float(args.pool_lr_mult) if mcfg.pool_latents else None),
                                         n_scale_groups=args.logit_scale_groups,
                                         llm_lr_mult=(float(args.llm_lr_mult) if mcfg.llm_full else None))
    if args.logit_scale_groups:
        log(f"per-task-group temperatures: {args.logit_scale_groups} logit scales (label pool | *_doc | t2t* | other)")
    lora_init_host = jax.tree_util.tree_map(np.asarray, LO.strip_leaves(state_host.trainable["lora"], LO.DELTA_LEAF))
    tau = lambda v: None if str(v).lower() in ("none", "off", "") else float(v)
    loss_cfg = LossConfig(tau_src=tau(args.tau_src), tau_tgt=tau(args.tau_tgt), tau_tgt_explicit=bool(args.tau_tgt_explicit),
                          mrl_dims=tuple(int(x) for x in args.mrl_dims.split(",") if x))
    if args.kd_fn_gate and not args.teacher_root:
        raise SystemExit("--kd_fn_gate needs --teacher_root (the gate reads the teacher vectors)")
    kd_cfg = KDConfig(weight=args.kd_weight, tau_teacher=args.kd_tau, mode=args.kd_mode,
                      min_cols=args.kd_min_cols, feat_weight=args.kd_feat_weight,
                      feat_grad_scale=args.kd_feat_grad_scale,
                      feat_gate=bool(args.kd_feat_gate), dkd=bool(args.kd_dkd), dkd_alpha=args.kd_dkd_alpha,
                      dkd_beta=args.kd_dkd_beta, fn_gate=bool(args.kd_fn_gate), fn_margin=args.kd_fn_margin,
                      fn_row_frac=args.kd_fn_row_frac) if args.teacher_root else None
    if kd_cfg is not None and kd_cfg.fn_gate:
        log(f"teacher-gated false negatives: margin {kd_cfg.fn_margin:g}, row guard {kd_cfg.fn_row_frac:g}")
    n_hosts_q = jax.process_count()
    n_local_q = jax.local_device_count()
    queue_host = 0
    if args.neg_queue_size:
        if args.neg_queue_size < 0 or args.neg_queue_size % (n_hosts_q * n_local_q):
            raise SystemExit(f"--neg_queue_size {args.neg_queue_size} must be a positive multiple of n_hosts x local "
                             f"devices = {n_hosts_q * n_local_q}")
        queue_host = args.neg_queue_size // n_hosts_q
        log(f"cross-batch negative queue: {args.neg_queue_size} entries per dataset ({queue_host} per host, bf16 query "
            f"+ positive vectors of width {int(qcfg.text_config.hidden_size)}, "
            f"{queue_host * int(qcfg.text_config.hidden_size) * 4 / 2 ** 20:.0f} MiB per dataset per host)")
    teacher_dim = int(args.teacher_dim) if args.teacher_root else 0
    if kd_cfg is not None:
        log(f"distillation: teacher {args.teacher_root} dim {teacher_dim} {kd_cfg}")
    if kd_head is not None:
        log(f"feature distillation: head {kd_head['w'].shape} zero-initialised, weight {kd_cfg.feat_weight:g}, head "
            f"gradient x{kd_cfg.feat_grad_scale:g}, head LR x{args.kd_head_lr_mult:g}, gate {int(kd_cfg.feat_gate)}")
    log(f"lora {lora_info} rank_table={[(r['module'], r['rank'], r['scale']) for r in rank_table]}")
    if llm_full_rec:
        log(f"LLM FULL fine-tuning: {llm_full_rec['n_params']:,} delta parameters on {len(llm_full_rec['targets'])} targets "
            f"({llm_full_rec['n_params'] * 4 / 2 ** 30:.2f} GiB float32 + 2 Adam moments), LR x {args.llm_lr_mult:g}; adapters "
            f"{'none (rank 0)' if not mcfg.lora_rank else 'FROZEN' if mcfg.lora_freeze else 'trained alongside'}")

    # ------------------------------------------------------------------ geometries + fingerprint
    os.environ["OPENEMBED_VISUAL_BUDGET"] = str(args.visual_budget)
    os.environ["OPENEMBED_DOC_BUDGET"] = str(args.doc_budget)
    from openembed.geometry import load_geometry_table, table_fingerprint, table_to_json
    table = load_geometry_table(args.geometry_table or C.GEOMETRY_TABLE)
    if args.rows:
        # bin tiers (<family>__b<n>) are real-data shapes named by their bin count; a scaled table has no use for
        # them (synthetic kinds use the families) and scaling would break their names -> leave them out
        table = {gid: SD.scale_geometry(g, args.rows) for gid, g in table.items() if RG.tier_bins(gid) is None}
    n_local = jax.local_device_count()
    for g in table.values():
        if g.n_shards != n_local:
            raise SystemExit(f"geometry {g.geometry_id} has {g.n_shards} shards but {n_local} local devices")
    kinds = [k for k in args.kinds.split(",") if k] if args.data == "synthetic" else []
    datasets = [d for d in args.real_datasets.split(",") if d] if args.data == "real" else []
    mb_map = {k: int(v) for k, v in (item.split(":") for item in args.micro_batches_by_geometry.split(",") if item)}
    for gid, n in mb_map.items():
        if gid not in table or n < 1:
            raise SystemExit(f"--micro_batches_by_geometry: bad entry {gid}:{n}")
    rp_map = {k.strip(): v.strip() for k, v in (item.split(":") for item in args.remat_policy_by_geometry.split(",")
                                                  if item)}
    for gid, pol in rp_map.items():
        if gid not in table:
            raise SystemExit(f"--remat_policy_by_geometry: unknown geometry {gid}")
        dataclasses.replace(mcfg, remat_policy=pol)                           # raises on an unknown policy
    gs_map = {k.strip(): int(v) for k, v in (item.split(":") for item in args.gradcache_stash_by_geometry.split(",")
                                             if item)}
    for gid, k_ in gs_map.items():
        if gid not in table:
            raise SystemExit(f"--gradcache_stash_by_geometry: unknown geometry {gid}")
        dataclasses.replace(mcfg, gradcache_stash=k_)                         # raises on a bad value
    if args.fsdp:
        if mcfg.gradcache_stash or any(int(v) for v in gs_map.values()):
            raise SystemExit("--fsdp 1: the GradCache pass-1 stash is not supported (--gradcache_stash 0, no "
                             "--gradcache_stash_by_geometry)")
        if args.bench_ab or args.bench_bins:
            raise SystemExit("--fsdp 1: the benches place whole copies (run them without FSDP)")
        if args.no_scan:
            raise SystemExit("--fsdp 1 needs the scanned superblocks (no --no_scan)")
    fingerprint = {
        "schema": "wemm_v1_train", "geometry_table_fingerprint": table_fingerprint(table),
        "micro_batches": {"default": int(args.micro_batches), "by_geometry": mb_map},
        **({"remat_by_geometry": rp_map} if rp_map else {}),
        **({"gradcache_stash_by_geometry": gs_map} if gs_map else {}),
        "geometries": table_to_json(table), "max_pixels": {gid: g.max_pixels for gid, g in table.items()},
        "lora": {"rank": mcfg.lora_rank, "alpha": mcfg.lora_alpha, "targets": list(mcfg.lora_targets),
                 "init_scale": mcfg.lora_init_scale, "rank_table": rank_table,
                 **({"vision": vision_lora} if vision_lora else {}),       # read by the export (lora.vision)
                 **({"pool": pool_head} if pool_head else {}),             # 2026-10-22: the pooling head (lora.pool)
                 **({"llm_full": llm_full_rec} if llm_full_rec else {})},  # 2026-10-29: the LLM's deltas (lora.llm_full)
        "model": mcfg.to_json(),
        "optim": {**ocfg.to_json(), **({"vision_lr_mult": float(args.vision_lr_mult)} if mcfg.vision_full else {}),
                  **({"pool_lr_mult": float(args.pool_lr_mult)} if mcfg.pool_latents else {}),
                  **({"llm_lr_mult": float(args.llm_lr_mult)} if mcfg.llm_full else {})},
        "loss": {"mrl_dims": list(loss_cfg.mrl_dims),
                                                                    "tau_src": loss_cfg.tau_src, "tau_tgt": loss_cfg.tau_tgt,
                                                                    "tau_tgt_explicit": loss_cfg.tau_tgt_explicit,
                                                                    **({"kd": kd_fingerprint(kd_cfg),
                                                                        "teacher_root": args.teacher_root,
                                                                        "teacher_dim": teacher_dim}
                                                                       if kd_cfg is not None else {}),
                                                                    **({"kd_head": {"in": int(kd_head["w"].shape[0]),
                                                                                    "out": int(kd_head["w"].shape[1]),
                                                                                    "lr_mult": float(args.kd_head_lr_mult)}}
                                                                       if kd_head is not None else {}),
                                                                    # 2026-10-17: present only when on, so older
                                                                    # runs keep their fingerprint (and resume)
                                                                    **({"neg_queue": {"size": int(args.neg_queue_size)}}
                                                                       if queue_host else {}),
                                                                    **({"logit_scale_groups": {
                                                                        "n": int(args.logit_scale_groups),
                                                                        "rule": "label pool | *_doc | t2t* | other"}}
                                                                       if args.logit_scale_groups else {})},
        "matmul_precision": jax.config.jax_default_matmul_precision,
        "tokenizer_sha256": tok_sha, "base_weights_sha256": w_sha, "process_count": jax.process_count(),
        "data": {"mode": args.data, "kinds": kinds, "datasets": datasets, "rows": args.rows, "seed": args.seed,
                 "image_tokens_at_cap": bool(args.image_tokens_at_cap),
                 "allow_incomplete_blocklists": bool(args.allow_incomplete_blocklists)},
    }

    # ------------------------------------------------------------------ resume
    ckpt = CheckpointIO(args.ckpt_dir, max_to_keep=args.ckpt_keep) if args.ckpt_dir else None
    pairs_seen = 0
    start_step = 0
    loader_state = None
    resume_meta = None
    if ckpt is not None and args.resume and ckpt.latest_step() is not None:
        restored, meta, _ = ckpt.restore(state_host)            # fingerprint compared once the loader part exists
        resume_meta = meta
        state_host = restored
        pairs_seen = int(meta["pairs_seen"])
        start_step = int(np.asarray(restored.step))
        if args.bench_ab or args.bench_bins:
            # WEIGHTS ONLY. The bench deliberately runs ONE dataset, not the production mixture, so restoring
            # that checkpoint's loader position would replay the wrong shards and its fingerprint cannot match.
            # It is not resuming training -- it needs a trained LoRA, because at lora_B = 0 the adapter's
            # gradient is degenerate and a precision comparison on it measures nothing.
            resume_meta = None
            start_step = 0
            log(f"RESUMED (bench: WEIGHTS ONLY) from checkpoint step {int(np.asarray(restored.step))} "
                f"ckpt={args.ckpt_dir}; loader state and fingerprint check deliberately skipped")
        else:
            own = load_host_loader_state(args.ckpt_dir, start_step, jax.process_index())
            loader_state = own if own is not None else meta.get("loader_state")
            log(f"RESUMED from step {start_step} pairs_seen={pairs_seen} ckpt={args.ckpt_dir} "
                f"loader_state={'per-host' if own is not None else 'checkpoint metadata (host 0)'}")
    if args.init_from:
        from openembed.checkpointing import INIT_FROM_MUST_MATCH, fingerprint_diff, parse_init_from, read_init_weights
        src_dir, src_step = parse_init_from(args.init_from)
        if args.ckpt_dir and src_dir == args.ckpt_dir.rstrip("/"):
            raise SystemExit("--init_from names this run's own checkpoint directory: that is --resume")
        t0 = time.time()
        expanded_from = None
        # feature distillation: the source's state has the head (and its optimizer leaves) only if it trained with one;
        # it is read with ITS structure, then the head is this run's fresh one / dropped as this run needs
        from openembed.checkpointing import read_meta as _read_meta
        src_fp0 = _read_meta(src_dir, step=src_step)[0].get("fingerprint") or {}
        src_head_fp = (src_fp0.get("loss") or {}).get("kd_head")
        src_has_head, own_head = bool(src_head_fp), kd_head is not None
        # 2026-10-22: the pooling head (lora["pool"]): a source without one is read into a template without it and
        # this run's fresh head (v_proj zero: the source model exactly) is attached; a source WITH one must match
        src_pool_fp = (src_fp0.get("lora") or {}).get("pool")
        src_has_pool, own_pool = bool(src_pool_fp), pool_head is not None
        if src_has_pool and not own_pool:
            raise SystemExit(f"--init_from {src_dir}:{src_step} trained a pooling head (lora.pool {src_pool_fp}) and "
                             "this run has none: pass --pool_latents / --pool_dim as the source had")
        if src_has_pool and own_pool and (int(src_pool_fp["latents"]), int(src_pool_fp["dim"])) != \
                (pool_head["latents"], pool_head["dim"]):
            raise SystemExit(f"--init_from: the source's pooling head is {src_pool_fp}, this run's is {pool_head}")
        fresh_pool = own_pool and not src_has_pool
        lora_like_src = {k: v for k, v in lora.items() if k != "pool"} if fresh_pool else lora
        # 2026-10-29: the LLM's full-rank deltas (lora.llm_full): a source without them is read into a template without
        # them and this run's fresh zeros are attached (the source model exactly); its adapters must be this run's
        # (same rank, trained or frozen, or widened); a source WITH them needs a run with them
        src_llm_full = (src_fp0.get("lora") or {}).get("llm_full")
        src_has_deltas = bool(src_llm_full)
        if src_has_deltas and not mcfg.llm_full:
            raise SystemExit(f"--init_from {src_dir}:{src_step} trained full-rank LLM deltas (lora.llm_full) and this run "
                             "has none: pass --llm_full 1")
        fresh_deltas = bool(mcfg.llm_full) and not src_has_deltas
        if fresh_deltas:
            src_rank = int((src_fp0.get("lora") or {}).get("rank", -1))
            if not args.init_from_expand_lora and src_rank != int(mcfg.lora_rank):
                raise SystemExit(f"--llm_full 1 on top of {src_dir}:{src_step} keeps its adapters (rank {src_rank}): pass "
                                 f"--lora_rank {src_rank} (and --lora_freeze 1 to keep them fixed), not {mcfg.lora_rank}")
            lora_like_src = LO.strip_leaves(lora_like_src, LO.DELTA_LEAF)
        elif src_has_deltas and args.init_from_expand_lora:
            raise SystemExit("--init_from_expand_lora with a source that trained full-rank deltas: not supported")
        if src_has_head and own_head and int(src_head_fp["out"]) != kd_head["w"].shape[1]:
            raise SystemExit("--init_from: the source's distillation head has another teacher width than this run")
        tx_src = (tx if src_has_head == own_head and src_has_pool == own_pool and not fresh_deltas
                  else ST.make_optimizer(ocfg, kd_head=src_has_head, vision_full=mcfg.vision_full,
                                         pool_head=src_has_pool, llm_full=src_has_deltas))
        head_src = ({"w": np.zeros((int(src_head_fp["in"]), int(src_head_fp["out"])), np.float32)}
                    if src_has_head else None)
        if args.init_from_expand_lora:
            # 2026-10-02: a larger LoRA rank on top of a smaller one (r64 -> r256): read the source with ITS adapter
            # geometry, then widen every adapter (B's new rows zero, so step 0 is the source model exactly)
            from openembed.checkpointing import read_init_weights_expanded, read_meta
            src_meta0, src_step = read_meta(src_dir, step=src_step)
            src_lora_fp = (src_meta0.get("fingerprint") or {}).get("lora") or {}
            problems = LO.lora_expansion_problems(src_lora_fp, fingerprint["lora"])
            if problems:
                raise SystemExit(f"--init_from_expand_lora: {src_dir}:{src_step} cannot be widened: {problems}")
            src_qcfg = MT.training_qwen35_config(base_cfg, dataclasses.replace(
                mcfg, lora_rank=int(src_lora_fp["rank"]), lora_alpha=float(src_lora_fp["alpha"])))
            src_lora_tree = LO.init_lora_params(src_qcfg.text_config, jax.random.PRNGKey(args.seed),
                                                scan_layers=mcfg.scan_layers)
            if src_lora_fp.get("vision"):               # 2026-10-08: the tower's adapters are read as they are (their
                src_lora_tree = dict(src_lora_tree, visual=lora["visual"])   # geometry equals this run's: checked above)
            if src_has_pool:                            # 2026-10-22: the head has no rank; copied as it is
                src_lora_tree = dict(src_lora_tree, pool=lora["pool"])
            src_template = ST.init_train_state(src_lora_tree, ocfg, tx_src, kd_head=head_src)
            src_trainable, src_meta, src_step, fresh_vision = read_init_weights_expanded(src_dir, src_template,
                                                                                         lora_like_src, step=src_step)
            expanded_from = {"rank": int(src_lora_fp["rank"]), "alpha": float(src_lora_fp["alpha"])}
            del src_template
        else:
            # a run with adapters in the vision tower may start from one without (round 1 of stage 1 had none): the
            # LLM's adapters and the logit scale are the source's, the tower's adapters are this run's fresh ones
            llm_only = (ST.init_train_state({k: v for k, v in lora_like_src.items() if k != "visual"}, ocfg, tx_src,
                                            kd_head=head_src) if vision_lora else None)
            src_tmpl = (state_host if src_has_head == own_head and not fresh_pool and not args.logit_scale_groups
                        and not fresh_deltas
                        else ST.init_train_state(lora_like_src, ocfg, tx_src, kd_head=head_src))   # the source's scalar scale
            src_trainable, src_meta, src_step, fresh_vision = read_init_weights(src_dir, src_tmpl, step=src_step,
                                                                               llm_only_template=llm_only)
        src_trainable = dict(src_trainable)
        if fresh_deltas:                                # this run's fresh (zero) deltas next to the source's adapters
            src_trainable["lora"] = LO.merge_trees(src_trainable["lora"], llm_deltas_host)
        if fresh_pool:                                  # this run's fresh pooling head (v_proj zero) on the source's weights
            src_trainable["lora"] = dict(src_trainable["lora"], pool=jax.tree_util.tree_map(np.asarray, lora["pool"]))
        if args.logit_scale_groups:                     # every task group starts at the source's (scalar) logit scale
            s0 = float(np.asarray(src_trainable["log_logit_scale"]).ravel()[0])
            src_trainable["log_logit_scale"] = np.full((args.logit_scale_groups,), s0, np.float32)
        if own_head and not src_has_head:               # this run's fresh (zero) head on top of the source's weights
            src_trainable["kd_head"] = {"w": np.zeros_like(kd_head["w"])}
        elif src_has_head and not own_head:             # the source's head is of no use to a run without the term
            src_trainable.pop("kd_head", None)
        src_fp = src_meta.get("fingerprint") or {}
        own_fp = {k: fingerprint.get(k) for k in INIT_FROM_MUST_MATCH}
        src_cmp = {k: src_fp.get(k) for k in INIT_FROM_MUST_MATCH}
        if fresh_vision:
            own_fp["lora"] = {k: v for k, v in own_fp["lora"].items() if k != "vision"}
        if fresh_pool:
            own_fp["lora"] = {k: v for k, v in own_fp["lora"].items() if k != "pool"}
        if fresh_deltas:
            own_fp["lora"] = {k: v for k, v in own_fp["lora"].items() if k != "llm_full"}
        elif src_has_deltas:                    # the deltas' geometry must match; their LR multiple and freeze need not
            keep = ("targets", "n_params", "with_adapters")
            own_fp["lora"] = dict(own_fp["lora"], llm_full={k: v for k, v in own_fp["lora"]["llm_full"].items() if k in keep})
            src_cmp["lora"] = dict(src_cmp["lora"], llm_full={k: v for k, v in (src_llm_full or {}).items() if k in keep})
        if expanded_from:                       # rank, alpha and the per-module ranks differ by construction
            drop = ("rank", "alpha", "rank_table")
            own_fp["lora"] = {k: v for k, v in (own_fp.get("lora") or {}).items() if k not in drop}
            src_cmp["lora"] = {k: v for k, v in (src_cmp.get("lora") or {}).items() if k not in drop}
        bad = fingerprint_diff(src_cmp, own_fp)
        if bad:
            raise SystemExit(f"--init_from {src_dir}:{src_step} was trained with another {bad} than this run")
        fingerprint["init_from"] = {
            "ckpt_dir": src_dir, "step": int(src_step), "run_id": src_meta.get("run_id"),
            "pairs_seen": src_meta.get("pairs_seen"), "trainable_digest": tree_digest(src_trainable),
            "fingerprint_digest": hashlib.sha256(json.dumps(src_fp, sort_keys=True, default=str).encode()).hexdigest(),
            **({"vision_adapters": "fresh (the source's tower was frozen)"} if fresh_vision else {}),
            **({"pool_head": "fresh (the source had none; v_proj zero = the source model)"} if fresh_pool else {}),
            **({"lora_expanded_from": expanded_from} if expanded_from else {}),
            **({"llm_deltas": "fresh (zero: the source model)"} if fresh_deltas else {})}
        if resume_meta is None:
            state_host = state_host.replace(trainable=src_trainable)
            lora_init_host = jax.tree_util.tree_map(np.asarray, LO.strip_leaves(src_trainable["lora"], LO.DELTA_LEAF))
            log(f"INIT FROM {src_dir} step {src_step} (run {src_meta.get('run_id')}, {src_meta.get('pairs_seen')} "
                f"pairs seen): trainable weights taken, digest {fingerprint['init_from']['trainable_digest'][:16]}, "
                f"logit scale {float(np.exp(np.asarray(src_trainable['log_logit_scale']).ravel()[0])):.3f}"
                f"{' (every task group)' if args.logit_scale_groups else ''}; optimizer state, "
                f"step and data order are this run's own ({time.time() - t0:.1f}s)"
                + ("; the vision tower's adapters are this run's fresh ones" if fresh_vision else "")
                + ("; the pooling head is this run's fresh one (v_proj zero)" if fresh_pool else "")
                + (f"; LoRA widened from rank {expanded_from['rank']} / alpha {expanded_from['alpha']:g} to "
                   f"{mcfg.lora_rank} / {mcfg.lora_alpha:g} (B's new rows zero)" if expanded_from else "")
                + ("; the LLM's full-rank deltas are this run's fresh zeros" if fresh_deltas else "")
                + ("; the distillation head is this run's fresh one (zeros)" if own_head and not src_has_head else "")
                + ("; the source's distillation head is dropped" if src_has_head and not own_head else ""))
        else:
            log(f"init_from {src_dir} step {src_step} is recorded; this run RESUMED its own checkpoint "
                f"(step {start_step}), so the source's weights are not read into the state")
    state = TS.replicate_tree(state_host, mesh) if layout is None else FS.place(state_host, mesh, layout(state_host))
    state = ST.OpenEmbedTrainState(step=state.step, trainable=state.trainable, opt_state=state.opt_state,
                              hparams=state.hparams)
    # 2026-10-30: the staged copies are not read again (the benches take state_host: kept for them only). With
    # --llm_full they are 77 GiB (deltas + two Adam moments): on chip 0 of every host before staging_device, in host
    # RAM since; the first 9B full fine-tuning smoke kept them resident for the whole run and no program could load.
    if not (args.bench_bins or args.bench_ab):
        state_host = None
    lora = llm_deltas_host = src_trainable = src_tmpl = src_template = llm_only = restored = None
    lora_like_src = src_lora_tree = v_tree = p_tree = head_src = None      # the init templates (not read again)
    _gc.collect()
    stray_min = int(os.environ.get("OPENEMBED_STRAY_MIN_BYTES", 64 << 20))
    n_stray, b_stray, top_stray = stray_single_device_arrays(stray_min)
    log(f"state placed ({'split over the devices' if layout is not None else 'whole copies'}); staged copies dropped; "
        f"single-device arrays >= {stray_min:,} B still alive: {n_stray} ({b_stray / 2 ** 30:.2f} GiB)"
        + (f"; largest {top_stray}" if n_stray else ""))

    from openembed.losses import QueueConfig
    from openembed.xqueue import QueueStore
    factory = TS.StepFactory(qcfg=qcfg, mcfg=mcfg, loss_cfg=loss_cfg, ocfg=ocfg, tx=tx, mesh=mesh, kd_cfg=kd_cfg,
                             queue_cfg=QueueConfig(size=int(args.neg_queue_size)) if queue_host else None,
                             fsdp=bool(args.fsdp), fsdp_min_elements=int(args.fsdp_min_elements))
    queue_store = QueueStore(queue_host, int(qcfg.text_config.hidden_size)) if queue_host else None
    abs_extra = dict(queue_host=queue_host, queue_dim=int(qcfg.text_config.hidden_size))

    # ------------------------------------------------------------------ precompile (submitted once the schedule is known)
    # One background thread lowers + compiles (or cache-loads) the programs in the order the schedule first needs them:
    # the loop only ever waits for the program in progress, and every later program gets its trace/lower/load done
    # while the TPU runs steps. (2026-09-25: 4 threads in table order were a net loss -- Python tracing serializes on
    # the GIL and step 0 waited 10 min for a program queued 16th.)
    from openembed import program_store as PS
    program_store = PS.ProgramStore(M.physical(args.program_cache_dir)) if args.program_cache_dir else None
    prog_configs = program_store_configs(mcfg, ocfg, loss_cfg, sha256_file(args.hf_config), mesh.axis_names,
                                         jax.devices()[0].device_kind, kd_cfg=kd_cfg,
                                         fsdp={"n_data": int(mesh.shape["data"]),
                                               "min_elements": int(args.fsdp_min_elements)} if args.fsdp else None)

    def program_store_key(factory_key):
        return PS.program_key(factory_key, configs=prog_configs, n_devices=jax.device_count(),
                              n_processes=jax.process_count())

    def program_inputs_abstract(gid):
        """(signature, n_micro, remat, stash, batch_abs) of the program geometry ``gid`` runs, from shapes alone."""
        from openembed.tools.hbm_probe import abstract_batch, local_signature
        g_ = table[gid]
        nm = mb_map.get(gid, int(args.micro_batches))
        pol = rp_map.get(gid, mcfg.remat_policy)
        k_ = gs_map.get(gid, mcfg.gradcache_stash) if nm > 1 else 0
        batch_abs = abstract_batch(g_, jax.process_count(), nm, mesh, teacher_dim=teacher_dim, **abs_extra)
        return local_signature(batch_abs, jax.process_count()), nm, pol, k_, batch_abs

    def warm_load_programs(order):
        """Install every program of ``order`` the store already holds (deserialize ~0.1 s each; NO compile here:
        the first call compiles against the persistent cache, and background compiles slow the steps 3x)."""
        t0_ = time.time()
        n_ok, missing = 0, []
        for gid in order:
            sig_, nm, pol, k_, _ = program_inputs_abstract(gid)
            pkey = program_store_key(factory.program_key(sig_, nm, pol, k_))
            got = program_store.get(pkey)
            if got is None:
                missing.append(gid)
                continue
            try:
                factory.install_exported(sig_, nm, pol, k_, *got)
                n_ok += 1
            except Exception as e:                                                     # noqa: BLE001
                log(f"program store: {gid} ({pkey}) failed to install, its first call will export: "
                    f"{type(e).__name__}: {str(e)[:200]}")
        log(f"program store: {n_ok}/{len(order)} programs installed from {args.program_cache_dir} "
            f"({time.time() - t0_:.1f}s); missing: {missing[:8]}{'...' if len(missing) > 8 else ''}")

    pre_futs = {}

    def submit_precompile(order):
        from jax.sharding import NamedSharding, PartitionSpec as P_
        from openembed.tools.hbm_probe import abstract_batch, local_signature
        rep_sh = NamedSharding(mesh, P_())
        to_abs = lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=rep_sh)
        if layout is not None:                                   # FSDP: the layout the arrays were placed with
            to_abs = lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=x.sharding)
        state_abs = jax.tree_util.tree_map(to_abs, state)
        frozen_abs = jax.tree_util.tree_map(to_abs, frozen)
        n_hosts_pc = jax.process_count()

        def _precompile(gid):
            g_ = table[gid]
            nm = mb_map.get(gid, int(args.micro_batches))
            pol = rp_map.get(gid, mcfg.remat_policy)
            k_ = gs_map.get(gid, mcfg.gradcache_stash) if nm > 1 else 0
            batch_abs = abstract_batch(g_, n_hosts_pc, nm, mesh, teacher_dim=teacher_dim, **abs_extra)
            t0_ = time.time()
            factory.precompile(local_signature(batch_abs, n_hosts_pc), batch_abs.keys(), nm, pol, k_,
                               state_abs, frozen_abs, batch_abs)
            log(f"precompiled {gid} n_micro={nm} remat={pol} stash={k_} in {time.time() - t0_:.0f}s")

        pool = cf.ThreadPoolExecutor(max_workers=max(1, int(args.precompile_threads)), thread_name_prefix="precompile")
        for gid in order:
            pre_futs[gid] = pool.submit(_precompile, gid)
        log(f"precompile: {len(pre_futs)} programs submitted on {args.precompile_threads} thread(s), first: {list(order)[:6]}")

    # ------------------------------------------------------------------ data sources (contract v2)
    from openembed.packer import PAD_ID, VISION_POOL, StepPacker, check_batch
    loader = None
    if args.data == "real":
        from openembed.loader import LoaderConfig, OpenEmbedLoader
        from openembed.registry import registry_hash
        specs, instr = load_registry_specs(args)
        if args.real_datasets.strip().lower() == "all":
            mult = parse_share_multipliers(args.share_multipliers)
            shares, held = training_shares(specs, args.epoch_cap_budget_pairs, mult)
            if plan is not None and plan["shares"] != shares:
                raise SystemExit("the run plan was made from other shares than the loader's (registry changed mid-start?)")
            log(f"shares: registry target_share over {len(shares)} enabled datasets (sum {sum(shares.values()):.1f})")
            if mult:
                tot_ = sum(shares.values())
                log(f"shares: multipliers {mult} -> " + ", ".join(
                    f"{n} {shares[n] / tot_ * 100:.2f}%" for n in sorted(shares) if share_multiplier(n, mult) != 1.0))
            if args.epoch_cap_budget_pairs > 0:
                rows_ = {s_.name: float(s_.rows) for s_ in specs}
                log(f"shares: epoch caps applied at {args.epoch_cap_budget_pairs:,.0f} pairs; {len(held)} datasets held "
                    f"at their cap: " + ", ".join(f"{n} x{shares[n] * args.epoch_cap_budget_pairs / rows_[n]:.1f}"
                                                  for n in held))
        else:
            shares = {d: 1.0 for d in datasets}
            log(f"shares: UNIFORM over {len(shares)} named datasets (the share table is NOT used)")
        if plan is not None and plan["caps"]:
            # shares of PAIRS -> shares of STEPS (a capped dataset needs rows / cap times the steps for its pairs)
            shares = plan["step_shares"]
            log(f"shares: {len(plan['caps'])} datasets run smaller steps; they hold "
                f"{100 * plan['describe']['share_of_pairs_capped']:.1f}% of the pairs and "
                f"{100 * plan['describe']['share_of_steps_capped']:.1f}% of the steps")
        lcfg = LoaderConfig(seed=args.seed, host_index=jax.process_index(), n_hosts=jax.process_count(),
                            run_id=f"{args.run_id}_{os.getpid()}", shares=shares,
                            **({"row_caps": plan["caps"]} if plan is not None and plan["caps"] else {}),
                            workers=args.loader_workers, transport=args.loader_transport,
                            schedule_run_length=args.schedule_run_length,
                            keep_last_offered=bool(args.loader_keep_offered or args.bench_bins),
                            **({"schedule_block": args.schedule_block} if args.schedule_block > 0 else {}),
                            allow_incomplete_blocklists=args.allow_incomplete_blocklists,
                            max_io_retries=args.io_retries, threaded_io=bool(args.loader_threaded_io),
                            byte_source=args.loader_byte_source,
                            **({"idle_close_steps": args.loader_idle_close_steps}
                               if args.loader_idle_close_steps > 0 else {}),
                            **({"lookahead_steps": args.loader_lookahead_steps}
                               if args.loader_lookahead_steps > 0 else {}),
                            skip_unreadable_shards=bool(args.skip_unreadable_shards),
                            vision_balance=bool(args.vision_balance),
                            # 2026-09-26: a resume snapshot costs ~0.45 s of the producer thread per step (every open
                            # stream's shuffle buffer is merged into it). Only the batch a checkpoint follows needs a
                            # fresh one: the loader snapshots at steps k-1, 2k-1, ... and ckpt.save at trainer step
                            # k, 2k, ... reads exactly that batch's meta["resume"] (still refreshed on step 0).
                            snapshot_every_steps=(int(args.ckpt_every) if args.ckpt_every and args.ckpt_every > 0
                                                  else 10 ** 9),
                            teacher_root=args.teacher_root,
                            teacher_datasets=(tuple(d for d in args.teacher_datasets.split(",") if d) or None),
                            teacher_dim=int(args.teacher_dim), teacher_allow_mismatch=bool(args.teacher_allow_mismatch),
                            contamination_overlay=args.contamination_overlay)
        loader = OpenEmbedLoader(specs, instr, table, lcfg, state=loader_state, tokenizer_path=args.tokenizer, log=log)
        fingerprint["registry_hash"] = registry_hash(specs, instr)
        fingerprint["data"]["share_mode"] = "registry_target_share" if args.real_datasets.strip().lower() == "all" \
            else "uniform_over_named"
        if plan is not None:                          # only such a run carries the keys: older fingerprints stay
            fingerprint["data"]["run_plan"] = {"min_steps_per_pass": int(args.min_steps_per_pass),
                                               "min_pairs_per_step": int(args.min_pairs_per_step),
                                               "pairs_budget": float(args.pairs_budget),
                                               "row_caps": dict(sorted(plan["caps"].items()))}
        # The SHARED digest: `loader.fingerprint_digest` embeds host_index, and this value is written into the
        # checkpoint by one process and compared by all of them (2026-09-20: that is what made every multi-host
        # resume die with "checkpoint fingerprint mismatch in ['loader_fingerprint_digest']").
        fingerprint["loader_fingerprint_digest"] = loader.shared_fingerprint_digest
        fingerprint["data"]["incomplete_blocklists"] = list(loader.incomplete_blocklists)
        # The EFFECTIVE values, not the flags: a launcher that predates a flag drops it silently, and on
        # 2026-09-20 that cost two wrong conclusions drawn from an experiment (LOADER_IDLE_CLOSE=512) that
        # never ran. argv is in the `start` line above; this is what the loader actually built.
        if args.precompile or program_store is not None:
            order, seen = [], set()
            for st_ in range(start_step, args.steps):
                gid_ = loader._ds[loader.schedule.dataset_for_step(st_)].geometry.geometry_id
                if gid_ not in seen:
                    seen.add(gid_)
                    order.append(gid_)
            if program_store is not None:
                warm_load_programs(order)
            if args.precompile:
                submit_precompile(order)
        log(f"loader ready: datasets={datasets} incomplete_blocklists={loader.incomplete_blocklists} "
            f"fingerprint={loader.fingerprint_digest[:16]} "
            f"effective={{'workers': {lcfg.workers}, 'lookahead_steps': {lcfg.lookahead_steps}, "
            f"'idle_close_steps': {lcfg.idle_close_steps}, 'threaded_io': {lcfg.threaded_io}, "
            f"'transport': {lcfg.transport!r}, 'prep_prefetch': {args.prep_prefetch}, "
            f"'byte_source': {type(loader.source).__name__!r}, "
            f"'schedule_run_length': {lcfg.schedule_run_length}, "
            f"'schedule_block': {lcfg.schedule_block}}}")
    if resume_meta is not None:
        from openembed.checkpointing import fingerprint_diff
        diff = fingerprint_diff(resume_meta.get("fingerprint", {}), fingerprint)
        if diff:
            raise SystemExit(f"checkpoint fingerprint mismatch in {diff}")
    if program_store is not None and args.data == "synthetic" and kinds:
        warm_load_programs(list(dict.fromkeys(kinds)))                # synthetic runs cycle through --kinds
    packers = {k: StepPacker(table[k], vision_balance=bool(args.vision_balance)) for k in kinds}
    carry = {k: [] for k in kinds}

    def next_host_batch(step):
        if loader is not None:
            b = loader.next_batch()
            return b, table[b["meta"]["geometry_id"]]
        gid = kinds[step % len(kinds)]
        g = table[gid]
        spec = SD.LADDER_SPECS[gid]
        if args.image_tokens_at_cap and spec.kind != "t2t":
            cap = g.image_max_tokens
            spec = dataclasses.replace(spec, image_tokens=((cap - 8, cap + 1, 1.0),), image_budget=cap)
        else:
            spec = dataclasses.replace(spec, image_budget=g.image_max_tokens)
        n_fresh = int(round(g.rows * args.synthetic_offer_factor))
        rows = carry[gid] + SD.synthetic_rows(spec, n_fresh, seed=args.seed, step=step, dataset_id=gid)
        res = packers[gid].pack(step=step, dataset_id=gid, rows=rows, n_carry=len(carry[gid]),
                                host_index=jax.process_index(), n_hosts=jax.process_count())
        carry[gid] = res.carried if args.synthetic_offer_factor > 1.0 else []
        return res.batch, g

    census_every = int(os.environ.get("OPENEMBED_MEM_CENSUS", "0") or 0)
    census_refs: dict = {}

    def prepare_step(step):
        """Pull one host batch and turn it into device-ready host arrays.

        Everything in here is host work: numpy, no JAX collective, no device traffic. That is what makes it safe
        to run one step ahead on a background thread -- and worth doing, because on 2026-09-20 it cost 23.6 s of
        a 47.9 s step while the 208-core host sat at load 0.9 and the TPU waited. Order is preserved: a single
        thread pulls from the loader in step order, so every host still builds the same batch for the same step
        and compiles the same program (when that differs, the pod's group leader halts with no useful message).
        """
        t0 = time.time()
        batch, geo_b = next_host_batch(step)
        t1 = time.time()
        host_arrays, pstats = MT.prepare_host_batch(batch, geo_b, vision_config=qcfg.vision_config,
                                                    host_index=jax.process_index(), n_hosts=jax.process_count())
        if args.logit_scale_groups:                     # this step's task group, one entry per local chip
            host_arrays[TS.SCALE_GROUP_KEY] = np.full((jax.local_device_count(),),
                                                      scale_group_of(geo_b.geometry_id, host_arrays), np.int32)
        n_micro = mb_map.get(geo_b.geometry_id, int(args.micro_batches))
        t2 = time.time()
        if n_micro > 1:
            host_arrays = TS.pad_bins_for_micro(host_arrays, n_micro, pad_id=PAD_ID)
        t3 = time.time()
        meta = batch["meta"]
        # Where the host half of a step goes. Recorded even with the prefetch on (it then runs off the critical
        # path, and data_s below drops to whatever the main thread still had to wait for).
        meta["host_build_s"] = {"loader": round(t1 - t0, 4), "prepare": round(t2 - t1, 4),
                                "pad_micro": round(t3 - t2, 4), "total": round(t3 - t0, 4)}
        if census_every > 0 and step % census_every == 0:      # OPENEMBED_MEM_CENSUS=N: what the host's RAM holds
            from openembed import memcensus as MC
            prod = census_refs.get("producer")
            meta["host_mem"] = MC.snapshot(loader=census_refs.get("loader"), pool=VISION_POOL,
                                           queues={"prep": prod.q} if prod is not None else None)
        return meta, geo_b, host_arrays, n_micro, pstats

    hbm = HbmSampler(args.hbm_python, os.path.join(args.out_dir, f"hbm_{args.run_id}_{os.getpid()}.jsonl"))
    compiled = set()
    sync_lock = threading.Lock()

    def sync():
        if not args.gcs_out:
            return
        with sync_lock:
            subprocess.run(["gcloud", "storage", "rsync", args.out_dir, M.physical(args.gcs_out)], stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)

    regress = {}
    summary = {"info": info, "fingerprint_digest": hashlib.sha256(json.dumps(fingerprint, sort_keys=True,
                                                                             default=str).encode()).hexdigest(),
               "start_step": start_step, "frozen_digest": frozen_digest}
    DF.write_json(os.path.join(args.out_dir, f"fingerprint_{args.run_id}.json"), fingerprint, log=log, indent=1,
                  default=str)
    last_snapshot = loader_state
    mf = DF.open_lines(metrics_path, log=log)           # held in memory while the disk is full (openembed/diskfull.py)
    hbm.window_peak()
    if args.bench_bins or args.bench_ab:
        # The benches return before the training loop's try/finally, so they close what it would have closed.
        # Without this every bench run leaked its HBM sampler (its own session -- it outlives the parent) and
        # its loader pool: 2026-09-22 found samplers from 14-59 h old runs on a v5p-64 pod.
        try:
            if args.bench_bins:
                next_host_batch(start_step)         # one real batch; keep_last_offered stashes its rows
                run_bench_bins(args, factory, state_host, frozen, loader, table, mesh, qcfg, mcfg, loss_cfg,
                               ocfg, tx, hbm, log)
            else:
                run_bench_ab(args, factory, state_host, frozen, prepare_step, start_step, mesh, qcfg, mcfg,
                             loss_cfg, ocfg, tx, hbm, log, gs_map=gs_map)
        finally:
            mf.close()
            hbm.close()
            if loader is not None:
                loader.close()
        return 0

    step = start_step
    trace_lo, trace_hi, tracing = -1, -1, False
    if args.trace_steps:
        a_, b_ = (args.trace_steps.split(":") + [args.trace_steps])[:2]
        trace_lo, trace_hi = int(a_), int(b_)
        log(f"trace window: steps {trace_lo}..{trace_hi} -> {os.path.join(args.out_dir, 'trace')}")
    VISION_POOL.mode = args.vision_pool_mode
    if args.vision_pool_mode != "pool":
        log(f"vision buffer pool: mode {args.vision_pool_mode}")
    if args.vision_pool_max_gb > 0:
        VISION_POOL.max_bytes = int(args.vision_pool_max_gb * 2 ** 30)
        log(f"vision buffer pool: parked arrays capped at {args.vision_pool_max_gb:g} GiB")
    census_refs["loader"] = loader
    producer = _PrepPrefetch(prepare_step, start_step, args.steps, args.prep_prefetch) \
        if args.prep_prefetch > 0 else None
    census_refs["producer"] = producer
    put_sync = os.environ.get("OPENEMBED_PUT_SYNC", "0") == "1"      # diagnostic: block after put so put_s shows the transfer
    ahead = bool(args.dispatch_ahead)
    if ahead and queue_store is not None:
        raise ValueError("--dispatch_ahead 1 with the cross-step negative queue (--queue_*): the queue feeds step N+1 "
                         "with step N's outputs, so step N must be read before N+1 is dispatched")
    dprod = None
    if args.device_prefetch and producer is not None:
        dprod = _DevicePrefetch(producer, lambda arrays: TS.put_host_batch(arrays, mesh), args.steps - start_step,
                                ahead=ahead)
        log("device prefetch ON: batch N+1 is transferred to the devices while the TPU runs N")
    if producer is not None:
        log(f"prep prefetch ON (depth {args.prep_prefetch}): host batch N+1 is built while the TPU runs N")
    fetch = None
    if ahead:
        fetch = _MetricsFetch(TS.metrics_to_host)
        log("dispatch ahead ON: step N+1 is dispatched before the metrics of step N are read")
    pending = None                    # --dispatch_ahead: the step dispatched last whose metrics have not been read
    last_end = None                   # when the metrics of the step before reached the host
    # what makes a step finish before the next one is dispatched (read_before_next), as the loop tests it
    drain_kw = dict(steps=args.steps, ckpt_every=args.ckpt_every if ckpt is not None else 0,
                    regress_at=start_step + args.regress_at if args.regress_at else 0,
                    fail_at=(args.fail_at_step if start_step == 0 and jax.process_index() == args.fail_on_process
                             else 0),
                    stop_after=args.stop_after_step, trace_lo=trace_lo)

    try:
        def dispatch(step):
            """The loop up to the call of step ``step`` (the trace window, the batch and its transfer, the program
            and its first-call work); returns what ``finish`` needs, the step's metrics still on the devices. The
            batch's device arrays are local here: once the call returns, only the running step holds them."""
            nonlocal state, tracing, pending
            if trace_lo >= 0 and step == trace_lo and not tracing:
                # Post-warmup on purpose: the first call of a program is compile + execute, which would
                # dominate the trace and attribute compile time to whatever op the profiler saw last.
                jax.profiler.start_trace(os.path.join(args.out_dir, "trace"))
                tracing = True
                log(f"trace STARTED at step {step}")
            t_data = time.time()
            if dprod is not None:
                bmeta, geo_b, host_arrays, n_micro, pstats, dev = dprod.next()
            else:
                bmeta, geo_b, host_arrays, n_micro, pstats = (producer.next() if producer is not None
                                                              else prepare_step(step))
            name = bmeta["dataset_id"]
            snap = bmeta.get("resume")
            t_prep = time.time()
            if dprod is None:
                dev = TS.put_host_batch(host_arrays, mesh)
                if put_sync:
                    jax.block_until_ready(dev)
            sig_arrays = host_arrays
            if queue_store is not None:
                # the queue of this step's dataset (this host's rows of its earlier steps), put next to the batch here and
                # not in the prefetch: it holds the previous step's rows, which exist only once that step has finished
                q_host = queue_store.arrays(name)
                dev = dict(dev, **TS.put_host_batch(q_host, mesh))
                sig_arrays = dict(host_arrays, **q_host)
            sig = (TS.host_batch_signature(sig_arrays), n_micro)
            remat_pol = rp_map.get(geo_b.geometry_id, mcfg.remat_policy)
            stash_k = gs_map.get(geo_b.geometry_id, mcfg.gradcache_stash) if n_micro > 1 else 0
            sig = sig + (remat_pol, stash_k)
            pre_f = pre_futs.get(geo_b.geometry_id)
            if pre_f is not None:
                pre_f.result()                                     # blocks only until THIS program is ready
            pre_hit = factory.has_executable(sig[0], n_micro, remat_pol, stash_k)
            if pending is not None and sig not in compiled:
                # --dispatch_ahead: a program's first call (trace, lower, compile or cache load, on this thread) starts
                # with no step in flight, as without the flag: compile_plus_step_s keeps its meaning, and compiling
                # while steps ran slowed them (PRECOMPILE in scripts/train_multihost.sh)
                done, pending = pending, None
                finish(**done)
                after_update(done["step"] + 1, done["snap"])  # never True: a step that stops the loop is finished first
            if program_store is not None and sig not in compiled and not pre_hit:
                # export = the same single trace + lower the jit would do now; this launch runs the exported program
                # and every later launch skips the trace (program store)
                t0_ = time.time()
                try:
                    to_abs = lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=x.sharding)
                    blob, trees = factory.export_program(sig[0], sig_arrays.keys(), n_micro, remat_pol, stash_k,
                                                         jax.tree_util.tree_map(to_abs, state),
                                                         jax.tree_util.tree_map(to_abs, frozen),
                                                         jax.tree_util.tree_map(to_abs, dev))
                    factory.install_exported(sig[0], n_micro, remat_pol, stash_k, blob, trees)
                    pkey_ = program_store_key(factory.program_key(sig[0], n_micro, remat_pol, stash_k))
                    log(f"program store: exported {geo_b.geometry_id} -> {pkey_} ({len(blob) / 1e6:.2f} MB) in "
                        f"{time.time() - t0_:.1f}s")
                    pre_hit = True
                except Exception as e:                                                 # noqa: BLE001
                    log(f"program store: export of {geo_b.geometry_id} FAILED, using the jit: "
                        f"{type(e).__name__}: {str(e)[:300]}")
                else:
                    # The write is process 0's job and must never change which program a host runs (2026-09-26:
                    # a bytearray/bytes TypeError here made process 0 fall back to the jit while the other seven
                    # hosts ran the exported call).
                    if jax.process_index() == 0:
                        try:
                            program_store.put(pkey_, blob, trees, meta={"geometry": geo_b.geometry_id, "n_micro": n_micro,
                                                                        "remat": remat_pol, "stash": stash_k,
                                                                        "run_id": args.run_id, "code": PS.code_digest()})
                        except Exception as e:                                         # noqa: BLE001
                            log(f"program store: WRITE of {geo_b.geometry_id} FAILED (program still used): "
                                f"{type(e).__name__}: {str(e)[:300]}")
            fn = factory.train_step(sig[0], sig_arrays.keys(), n_micro=n_micro, remat_policy=remat_pol,
                                    stash=stash_k)
            first = sig not in compiled
            if first:
                # Every host MUST compile the same program for the same global step. When they do not, the TPU
                # runtime halts the group leader with "an unexpected peer shows up in the launch group with a
                # different launch id" and gives no clue which host or which array differs (2026-09-19/20).
                # The digest is over shapes + dtypes only, so it is comparable across hosts.
                sig_digest = hashlib.sha256(repr(sig).encode()).hexdigest()[:12]
                log(f"PROGRAM step={step} geometry={geo_b.geometry_id} n_micro={n_micro} remat={remat_pol} "
                    f"stash={stash_k} sig={sig_digest} precompiled={int(pre_hit)} "
                    f"shapes={{{', '.join(f'{k}:{tuple(v.shape)}' for k, v in sorted(sig_arrays.items()))}}}")
            t_step0 = time.time()
            # --dispatch_ahead: the state donated to this step is let go only once the step has ended (finish).
            # Freeing an array donated to a step that is still running waits for that step (measured on XLA:CPU,
            # jaxlib 0.5.3: for the whole step), so dropping it here would hold the next dispatch until this step ends.
            donated = state if ahead else None
            state, m = fn(state, frozen, dev)
            if queue_store is not None:
                # the cross-step negative queue feeds the NEXT batch with this step's outputs: read them here,
                # before the next dispatch (--dispatch_ahead is refused with the queue at start-up)
                q_new = TS.pop_queue_outputs(m, mesh)
                m = TS.metrics_to_host(m)
                m["queue_pushed_host"] = queue_store.push(name, q_new)
                m["queue_filled_host"] = queue_store.filled(name)
            compiled.add(sig)
            return dict(step=step, name=name, bmeta=bmeta, geo_b=geo_b, host_arrays=host_arrays, n_micro=n_micro,
                        pstats=pstats, remat_pol=remat_pol, stash_k=stash_k, first=first, t_data=t_data, t_prep=t_prep,
                        t_step0=t_step0, snap=snap, m=m, donated=donated)

        def finish(step, name, bmeta, geo_b, host_arrays, n_micro, pstats, remat_pol, stash_k, first, t_data, t_prep,
                   t_step0, snap, m=None, fut=None, donated=None, timeout=None):
            """The loop once step ``step`` has run, up to ``step += 1``: its metrics to the host, its vision arrays
            given back, its record and log line. ``m``: the metrics on the devices, read here (without
            --dispatch_ahead: right after the call, as always); ``fut``: --dispatch_ahead, their copy made in the
            background. ``snap``: unused; ``donated``: unused, let go with the rest once the step has ended."""
            nonlocal pairs_seen, tracing, last_end
            from openembed import gcmon as GCM
            if fut is None:
                m = TS.metrics_to_host(m)
                t_step1 = time.time()
            else:
                m, t_step1 = fut.result(timeout)
            VISION_POOL.release(host_arrays)          # this batch's device transfer is done: recycle its vision arrays
            if fut is not None and dprod is not None:
                dprod.done()                      # its device batch is free: the prefetcher may transfer another one
            # GC monitor (openembed/gcmon.py). Host-side only. It was put below the traced call so that no line above the
            # call moved; under the launcher's JAX_INCLUDE_FULL_TRACEBACKS_IN_LOCATIONS=false an op's location is its
            # innermost frame outside jax (train_step.py, the model code), so the lines of this file reach neither the
            # programs nor their persistent-cache keys.
            gcm = GCM.monitor()
            gcm.step_began(t_data)
            gcm.step_ended(t_step1)
            peak, duty = hbm.window_peak()
            counts = bmeta["counts"]
            rows_valid = counts["rows_valid"]
            pairs_seen += rows_valid
            # --dispatch_ahead: a step dispatched while the step before it still ran starts when that one ends
            step_s = t_step1 - (t_step0 if fut is None or last_end is None else max(t_step0, last_end))
            rec = {"step": step, "run_id": args.run_id, "dataset": name, "geometry": geo_b.geometry_id,
                   "first_call_for_geometry": first, "step_s": round(step_s, 4), "remat_policy": remat_pol,
                   "gradcache_stash": stash_k,
                   "data_s": round(t_prep - t_data, 4), "put_s": round(t_step0 - t_prep, 4),
                   "tokens_per_s": round(m["tokens"] / step_s, 1), "pairs_per_s": round(rows_valid / step_s, 2),
                   "pairs_seen": pairs_seen, "hbm_peak_gib": peak, "duty_peak": duty,
                   "rows_valid_host": rows_valid, "cols_valid_host": counts["cols_valid"],
                   "docs_valid": counts["docs_valid"], "tokens_used": counts["tokens_used"],
                   "fill_tokens": counts.get("fill_tokens"), "fill_rows": counts.get("fill_rows"),
                   "images": counts.get("images_used", 0), "patches": counts.get("patches_used", 0),
                   "images_per_bucket": counts.get("images_per_bucket"), "images_spilled": counts.get("images_spilled"),
                   "data_wait_s": bmeta.get("data_wait_s"), "host_build_s": bmeta.get("host_build_s"),
                   "pack_timing": bmeta.get("timing"), "dataset_counters": bmeta.get("dataset_counters"),
                   "stream_counters": bmeta.get("stream_counters"), "producer": bmeta.get("producer"),
                   "host_mem": bmeta.get("host_mem"),
                   "prep_prefetch": int(args.prep_prefetch),
                   "rows_carried": counts.get("rows_carried"), "rows_dropped": counts.get("rows_dropped"),
                   **({"teacher_rows_host": counts.get("teacher_rows"), "teacher_cols_host": counts.get("teacher_cols")}
                      if "teacher_rows" in counts else {}),
                   "prep": pstats, "L_64": m["loss_per_dim"][0] if m.get("loss_per_dim") else None, **m}
            if fut is not None:
                # the part of data_s + put_s spent while the step before was still running: off the critical path
                # (tools/host_split.py and tools/compare_metrics.py take it out of the host time)
                rec.update(dispatch_ahead=1, ahead_s=round(0.0 if last_end is None else
                                                           min(max(0.0, last_end - t_data), t_step0 - t_data), 4))
            if first:
                rec["compile_plus_step_s"] = round(step_s, 2)
            rec.update(gcm.take())
            mf.write(json.dumps(rec, default=float) + "\n")
            last_end = t_step1
            if tracing and step >= trace_hi:
                jax.profiler.stop_trace()
                tracing = False
                log(f"trace STOPPED after step {step}; read it with "
                    f"src/openembed/tools/trace_breakdown.py {os.path.join(args.out_dir, 'trace')}")
            if not np.isfinite(m["loss"]) or not m["grads_finite"]:
                log(f"NON-FINITE at step {step}: loss={m['loss']} grads_finite={m['grads_finite']}")
            log(f"step {step} {name} loss={m['loss']:.4f} L64={rec['L_64']:.4f} acc1={m['acc_at_1']:.3f} "
                f"ls={m['logit_scale']:.3f} gn={m['grad_norm']:.3e} upd={m['lora_update_ratio']:.2e} "
                f"rows={m['rows_valid']} cols={m['cols_valid']} tok={m['tokens']} {step_s:.2f}s "
                f"{'(compile) ' if first else ''}hbm={peak}"
                + (f" vgn={m['grad_norm_vision_lora']:.3e} vupd={m['vision_lora_update_ratio']:.2e}"
                   if "grad_norm_vision_lora" in m else "")
                + (f" pool={m['pool_param_norm']:.3f} pupd={m['pool_update_ratio']:.2e}"
                   if "pool_param_norm" in m else "")
                + (f" nce={m['loss_infonce']:.4f} kd={m['kd']:.4f} kdrows={m['kd_rows']} agree={m['kd_agree']:.3f}"
                   f" tpos={m['kd_t_pos']:.3f} spos={m['kd_s_pos']:.3f}" if "kd" in m else "")
                + (f" fd={m['fd']:.4f} fcq={m['fd_cos_q']:.3f} fcc={m['fd_cos_c']:.3f} head={m['kd_head_norm']:.3f}"
                   f" ghead={m['grad_norm_kd_head']:.2e}" if "fd" in m else ""))
            if kd_cfg is not None and loader is not None and getattr(loader, "teacher", None) is not None \
                    and step % 250 == 0:
                cov = loader.teacher.coverage()
                if cov:
                    low = sorted(cov.items(), key=lambda kv: kv[1])[:3]
                    log(f"teacher coverage over {len(cov)} datasets seen: min {low[0][1]:.4f} "
                        f"({', '.join(f'{n} {v:.4f}' for n, v in low)})")
            gcm.maybe_freeze(step, first)                          # no-op unless OPENEMBED_GC_FREEZE=1

        def after_update(step, snap, in_flight=False):
            """The loop after ``step += 1`` (``step`` = updates applied); True = leave the loop. ``in_flight``: a later
            step has been dispatched and holds the state (donated), so the regression check and the checkpoint must not
            run (read_before_next makes the loop finish such a step before the next dispatch)."""
            nonlocal last_snapshot
            last_snapshot = snap
            regress_now = bool(args.regress_at and step == start_step + args.regress_at
                               and "frozen_bitwise_unchanged" not in regress)
            ckpt_now = ckpt is not None and should_checkpoint(step, args.steps, args.ckpt_every)
            if in_flight and (regress_now or ckpt_now):
                raise RuntimeError(f"dispatch ahead: the state after {step} updates was read with the next step in "
                                   f"flight")
            if regress_now:
                if layout is None:
                    fz_now = jax.tree_util.tree_map(np.asarray, frozen)
                    regress["frozen_bitwise_unchanged"] = tree_digest(fz_now) == frozen_digest
                else:            # FSDP: the split tree stays on the devices; checksums against those after placement
                    regress["frozen_bitwise_unchanged"] = device_checksum(frozen) == frozen_sum0
                lora_now = (jax.tree_util.tree_map(np.asarray, state.trainable["lora"]) if layout is None
                            else multihost_utils.process_allgather(state.trainable["lora"], tiled=True))
                lb_now = [np.asarray(v) for p, v in LO.tree_paths(lora_now) if p[-1] == "lora_B" and p[0] != "visual"]
                lb_init = [v for p, v in LO.tree_paths(lora_init_host) if p[-1] == "lora_B" and p[0] != "visual"]
                changed = sum(int(np.sum(a != b)) for a, b in zip(lb_now, lb_init))
                total = sum(int(a.size) for a in lb_now)
                regress["lora_B_changed_frac"] = changed / max(total, 1)
                la_now = [np.asarray(v) for p, v in LO.tree_paths(lora_now) if p[-1] == "lora_A" and p[0] != "visual"]
                la_init = [v for p, v in LO.tree_paths(lora_init_host) if p[-1] == "lora_A" and p[0] != "visual"]
                if mcfg.vision_lora_rank:                       # the tower's adapters move on image steps only
                    vb_now = [np.asarray(v) for p, v in LO.tree_paths(lora_now["visual"]) if p[-1] == "lora_B"]
                    regress["vision_lora_B_changed_frac"] = sum(int(np.sum(a != 0)) for a in vb_now) / max(
                        sum(int(a.size) for a in vb_now), 1)
                regress["lora_A_changed_frac"] = sum(int(np.sum(a != b)) for a, b in zip(la_now, la_init)) / max(
                    sum(int(a.size) for a in la_now), 1)
                regress["at_step"] = step
                regress["passed"] = bool(regress["frozen_bitwise_unchanged"] and regress["lora_B_changed_frac"] >= 0.99)
                log(f"REGRESSION CHECK {regress}")
            if ckpt_now:
                t0 = time.time()
                host_state = jax.tree_util.tree_map(np.asarray, state) if layout is None else state
                ckpt.save(host_state, pairs_seen=pairs_seen, loader_state=last_snapshot, fingerprint=fingerprint,
                          extra={"run_id": args.run_id})
                save_host_loader_state(args.ckpt_dir, step, jax.process_index(), last_snapshot)
                log(f"checkpoint step {step} ({time.time() - t0:.1f}s) -> {args.ckpt_dir}"
                    + ("" if step % args.ckpt_every == 0 else " (the run's last step)"))
            if step % args.sync_every == 0:
                threading.Thread(target=sync, daemon=True).start()
            if (args.fail_at_step and step == args.fail_at_step and start_step == 0
                    and jax.process_index() == args.fail_on_process):
                raise RuntimeError(f"restart drill: --fail_at_step {args.fail_at_step} on process {args.fail_on_process}")
            if args.stop_after_step and step >= args.stop_after_step:
                log(f"stop_after_step reached at {step}")
                return True
            return False

        while step < args.steps:
            cur = dispatch(step)
            from openembed import gcmon as GCM                          # (below the traced call; see the GC monitor note)
            if ahead:
                cur["fut"] = fetch.submit(cur.pop("m"))
                if pending is not None:     # the step before: dispatched first, so it ends before this one starts
                    done, pending = pending, None
                    finish(**done)
                    after_update(done["step"] + 1, done["snap"], in_flight=True)     # never True (read_before_next)
            GCM.monitor().during_step(step, cur["n_micro"], cur["first"])  # OPENEMBED_GC_SCHED=1: full GC while the TPU runs
            pending = cur
            step += 1
            if not ahead or read_before_next(cur["step"], trace_stop=tracing and cur["step"] >= trace_hi, **drain_kw):
                done, pending = pending, None
                finish(**done)
                if after_update(done["step"] + 1, done["snap"]):
                    break
    except Exception:
        # --dispatch_ahead: the step in flight when the loop failed (e.g. the next batch could not be built) still gets
        # its record and log line, as it did without the flag; an interrupt or an exit leaves at once, as always
        if pending is not None:
            done, pending = pending, None
            try:
                finish(**done, timeout=120.0)
            except Exception as e:                                                    # noqa: BLE001
                log(f"dispatch ahead: step {done['step']} left without a record ({type(e).__name__}: {str(e)[:200]})")
        raise
    finally:
        mf.close()
        hbm.close()
        if producer is not None:                     # stop the producer BEFORE the loader it pulls from
            (dprod or producer).close()
        if loader is not None:
            loader.close()
    summary.update(end_step=step, pairs_seen=pairs_seen, regress=regress, seconds=round(time.time() - t_start, 1),
                   compiled_programs=len(compiled))
    DF.write_json(os.path.join(args.out_dir, f"summary_{args.run_id}.json"), summary, log=log, indent=1, default=str)
    if ckpt is not None:
        ckpt.close()
    sync()
    log(f"DONE {json.dumps({k: v for k, v in summary.items() if k != 'info'}, default=str)}")
    if args.distributed:
        # Leave the coordination service cleanly. Without this the NEXT multi-host process on the same pod dies
        # with BarrierError='Shutdown::...' -- the previous job's shutdown barrier never completed (seen
        # 2026-09-19 when the resume drill's second stage followed the first).
        try:
            jax.distributed.shutdown()
            log("distributed shutdown ok")
        except Exception as e:                                                          # noqa: BLE001
            log(f"distributed shutdown failed (continuing): {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
