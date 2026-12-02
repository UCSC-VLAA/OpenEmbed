"""Host-memory census: where a trainer host's RAM goes, by component (2026-09-26).

Why: the first complete run held 322 of a host's 441 GiB -- the trainer 224 GiB and its
decode workers ~2.2 GiB each -- and one host stalled for 15 minutes when another user's job started on it and the
kernel had no page cache left to give. ``host_rss_gib`` says how much; this says what.

    snap = snapshot(loader=loader, queues={"prep": producer.q}, pool=VISION_POOL)

Call it on the PRODUCER thread (inside ``prepare_step``): the loader's containers are only mutated there, the
queues are read under their mutex, the pool under its lock. Everything is in GiB (2**30) unless the key says so.
Cost at 200 GiB RSS: ~0.1-0.5 s, mostly the kernel walking the page tables for smaps_rollup -- a diagnostic, run
it every 25-50 steps (``OPENEMBED_MEM_CENSUS=N`` in trainer, ``--census_every N`` in tools/host_bench).

Reading it: ``proc.rss`` ~ sum of the counted components + ``malloc.free_retained`` (freed by Python / numpy but
kept by the allocator -- on TPU VMs the preloaded tcmalloc) + what is not counted (interpreter, modules, JAX runtime and compiled programs in the trainer).
``children`` = the decode workers: ``pss`` adds up without double counting, ``private`` is what each one owns.
"""
from __future__ import annotations

import ctypes
import os
import re
import sys
import tempfile
from collections.abc import Mapping

import numpy as np

GIB = float(2 ** 30)
_ROLLUP_KEYS = {"Rss": "rss", "Pss": "pss", "Pss_Anon": "pss_anon", "Pss_File": "pss_file", "Pss_Shmem": "pss_shmem",
                "Private_Clean": "private_clean", "Private_Dirty": "private_dirty", "Anonymous": "anon", "Swap": "swap"}


def _g(nbytes: float) -> float:
    return round(float(nbytes) / GIB, 3)


def proc_rollup(pid: int | str = "self") -> dict | None:
    """/proc/<pid>/smaps_rollup in GiB (Linux); None where it cannot be read."""
    try:
        out = {}
        with open(f"/proc/{pid}/smaps_rollup") as fh:
            for line in fh:
                k, _, rest = line.partition(":")
                if k in _ROLLUP_KEYS:
                    out[_ROLLUP_KEYS[k]] = _g(int(rest.split()[0]) * 1024)
        return out or None
    except (OSError, ValueError, IndexError):
        return None


def child_pids(pid: int | None = None) -> list[int]:
    pid = os.getpid() if pid is None else int(pid)
    out = []
    try:
        for task in os.listdir(f"/proc/{pid}/task"):
            try:
                with open(f"/proc/{pid}/task/{task}/children") as fh:
                    out += [int(x) for x in fh.read().split()]
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return sorted(set(out))


def children_rollup(pid: int | None = None) -> dict:
    """Sum over the direct children (decode workers, samplers): count, PSS, private (anon + file) and the largest."""
    n, pss, private, anon, biggest = 0, 0.0, 0.0, 0.0, 0.0
    for c in child_pids(pid):
        r = proc_rollup(c)
        if not r:
            continue
        n += 1
        pss += r.get("pss", 0.0)
        p = r.get("private_clean", 0.0) + r.get("private_dirty", 0.0)
        private += p
        anon += r.get("anon", 0.0)
        biggest = max(biggest, r.get("rss", 0.0))
    return {"n": n, "pss": round(pss, 3), "private": round(private, 3), "anon": round(anon, 3),
            "max_rss": round(biggest, 3)}


_LIBC = None
_TCM = None                      # the preloaded gperftools tcmalloc, or False when the process does not use it
_TCM_PROPS = {"allocated": "generic.current_allocated_bytes", "heap": "generic.heap_size",
              "pageheap_free": "tcmalloc.pageheap_free_bytes", "pageheap_unmapped": "tcmalloc.pageheap_unmapped_bytes",
              "thread_caches": "tcmalloc.current_total_thread_cache_bytes",
              "central_cache_free": "tcmalloc.central_cache_free_bytes",
              "transfer_cache_free": "tcmalloc.transfer_cache_free_bytes"}


def _tcmalloc():
    """The process's tcmalloc (TPU VMs preload /usr/lib/x86_64-linux-gnu/libtcmalloc.so.4 for every process,
    /etc/environment), through the C wrappers of MallocExtension; None when malloc is something else."""
    global _TCM
    if _TCM is None:
        try:
            lib = ctypes.CDLL(None)
            fn = lib.MallocExtension_GetNumericProperty
            fn.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_size_t)]
            fn.restype = ctypes.c_int
            lib.MallocExtension_ReleaseFreeMemory.argtypes = []
            lib.MallocExtension_ReleaseFreeMemory.restype = None
            _TCM = lib
        except (OSError, AttributeError):
            _TCM = False
    return _TCM or None


def _glibc_state() -> dict | None:
    global _LIBC
    path = None
    try:
        if _LIBC is None:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.fopen.restype = ctypes.c_void_p
            libc.fopen.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
            libc.fclose.argtypes = [ctypes.c_void_p]
            libc.malloc_info.argtypes = [ctypes.c_int, ctypes.c_void_p]
            _LIBC = libc
        base = "/dev/shm" if os.access("/dev/shm", os.W_OK) else tempfile.gettempdir()
        path = os.path.join(base, f"wemm_malloc_info_{os.getpid()}.xml")
        fp = _LIBC.fopen(path.encode(), b"w")
        if not fp:
            return None
        try:
            _LIBC.malloc_info(0, fp)
        finally:
            _LIBC.fclose(fp)
        with open(path) as fh:
            xml = fh.read()
    except (OSError, AttributeError):
        return None
    finally:
        if path:
            try:
                os.unlink(path)
            except OSError:
                pass
    tail = xml[xml.rfind("</heap>") + len("</heap>"):] if "</heap>" in xml else xml

    def total(kind):
        m = re.search(rf'<total type="{kind}" count="(\d+)" size="(\d+)"', tail)
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)

    m = re.search(r'<system type="current" size="(\d+)"', tail)
    system = int(m.group(1)) if m else 0
    fast, rest, mm = total("fast"), total("rest"), total("mmap")
    return {"allocator": "glibc", "arenas": xml.count("<heap "), "heap": _g(system + mm[1]),
            "free_retained": _g(fast[1] + rest[1]), "mmap": _g(mm[1])}


def malloc_state() -> dict | None:
    """What the allocator holds, in GiB. ``allocated`` = live in the program; ``free_retained`` = freed by the
    program but still resident (tcmalloc: page heap + caches; glibc: free chunks inside the arenas);
    ``released`` = handed back to the OS. tcmalloc when it is the process's malloc, else glibc; None elsewhere."""
    if not sys.platform.startswith("linux"):
        return None
    tcm = _tcmalloc()
    if tcm is None:
        return _glibc_state()
    out = {"allocator": "tcmalloc"}
    v = ctypes.c_size_t(0)
    for key, prop in _TCM_PROPS.items():
        out[key] = _g(v.value) if tcm.MallocExtension_GetNumericProperty(prop.encode(), ctypes.byref(v)) else None
    free = sum(out.get(k) or 0.0 for k in ("pageheap_free", "thread_caches", "central_cache_free",
                                           "transfer_cache_free"))
    out["free_retained"] = round(free, 3)
    out["released"] = out.get("pageheap_unmapped")
    return out


def malloc_trim() -> tuple[int, float]:
    """Hand the allocator's free memory back to the OS (tcmalloc ``ReleaseFreeMemory``, glibc ``malloc_trim(0)``).
    -> (1 if something was asked of the allocator, seconds)."""
    import time
    if not sys.platform.startswith("linux"):
        return 0, 0.0
    t0 = time.perf_counter()
    tcm = _tcmalloc()
    try:
        if tcm is not None:
            tcm.MallocExtension_ReleaseFreeMemory()
            r = 1
        else:
            if _LIBC is None:
                _glibc_state()
            r = int(_LIBC.malloc_trim(0))
    except (OSError, AttributeError):
        r = 0
    return r, round(time.perf_counter() - t0, 4)


def doc_nbytes(doc) -> int:
    n = 0
    for name in ("ids", "positions"):
        a = getattr(doc, name, None)
        if isinstance(a, np.ndarray):
            n += a.nbytes
    return n


def row_nbytes(row) -> tuple[int, int]:
    """(pixel bytes, token bytes) of one ProcessedRow."""
    pix = sum(im.patches.nbytes for im in row.images.values() if getattr(im, "patches", None) is not None)
    tok = sum(doc_nbytes(d) for d in row.docs())
    return pix, tok


def arrays_nbytes(obj, _seen=None) -> int:
    """numpy bytes reachable through tuples / lists / dicts (views are counted once, by their base)."""
    seen = set() if _seen is None else _seen
    if isinstance(obj, np.ndarray):
        base = obj
        while isinstance(base.base, np.ndarray):
            base = base.base
        owner = base.base if base.base is not None else base          # e.g. the mmap behind a mapped array
        if id(owner) in seen:
            return 0
        seen.add(id(owner))
        return int(base.nbytes)
    if isinstance(obj, Mapping):
        return sum(arrays_nbytes(v, seen) for v in obj.values())
    if isinstance(obj, (tuple, list)):
        return sum(arrays_nbytes(v, seen) for v in obj)
    return 0


def loader_census(loader, top: int = 6) -> dict:
    """The loader's own holdings: shuffle buffers (raw records; kept while a stream is suspended), reader
    queues (frames read ahead per open shard), decoded rows waiting (ready + carry), in-flight tasks."""
    shuf_open = shuf_susp = q_bytes = 0
    n_shuf = n_q = n_streams = n_susp = n_slots = 0
    ready_pix = ready_tok = carry_pix = carry_tok = 0
    n_ready = n_carry = 0
    per_ds = []
    for name, ds in loader._ds.items():
        b = 0
        st = ds.stream
        if st is not None:
            n_streams += 1
            nb = int(st.buffer.nbytes)
            n_shuf += len(st.buffer)
            if ds.suspended:
                n_susp += 1
                shuf_susp += nb
            else:
                shuf_open += nb
            b += nb
            for slot in list(st._slots):
                q = slot._q
                if q is None:
                    continue
                n_slots += 1
                with q.mutex:
                    frames = [f for f in q.queue if len(f) == 3]
                n_q += len(frames)
                qb = sum(len(f[2]) for f in frames)
                q_bytes += qb
                b += qb
        rp = rt = 0
        for row in list(ds.ready):
            p, t = row_nbytes(row)
            rp += p
            rt += t
        cp = ct = 0
        for row in list(ds.carry):
            p, t = row_nbytes(row)
            cp += p
            ct += t
        n_ready += len(ds.ready)
        n_carry += len(ds.carry)
        ready_pix += rp
        ready_tok += rt
        carry_pix += cp
        carry_tok += ct
        b += rp + rt + cp + ct
        if b:
            per_ds.append((b, name))
    per_ds.sort(reverse=True)
    wm = list(getattr(loader, "worker_mem", {}).values())
    workers = None
    if wm:
        f = lambda k: round(sum(w.get(k) or 0.0 for w in wm), 3)
        workers = {"n": len(wm), "rss": f("rss"), "allocated": f("allocated"), "free_retained": f("free_retained"),
                   "released": f("released"), "max_rss": max(w.get("rss") or 0.0 for w in wm),
                   "tasks": sum(w.get("tasks") or 0 for w in wm), "release_s": f("release_s")}
    return {"workers_self": workers, "streams": n_streams, "suspended": n_susp, "open_slots": n_slots,
            "shuffle_open": _g(shuf_open), "shuffle_suspended": _g(shuf_susp), "shuffle_records": n_shuf,
            "reader_queues": _g(q_bytes), "reader_frames": n_q,
            "ready_rows": n_ready, "ready_pixels": _g(ready_pix), "ready_tokens": _g(ready_tok),
            "carry_rows": n_carry, "carry_pixels": _g(carry_pix), "carry_tokens": _g(carry_tok),
            "pending_tasks": len(loader._pending),
            "top_datasets": [[n, _g(b)] for b, n in per_ds[:top]]}


def queue_census(q) -> dict:
    with q.mutex:
        items = list(q.queue)
    return {"n": len(items), "arrays": _g(sum(arrays_nbytes(it) for it in items))}


def pool_census(pool, top: int = 5) -> dict:
    free = pool.parked()
    with pool._lock:
        live = [ref() for _, ref in pool._live.values()]
    live_b = sum(b.nbytes for b in live if b is not None)
    by_shape = sorted(((sum(v), len(v), k[0]) for k, v in free.items()), reverse=True)
    return {"parked": _g(sum(s for s, _, _ in by_shape)), "parked_arrays": sum(n for _, n, _ in by_shape),
            "parked_shapes": len(by_shape), "live": _g(live_b), "live_arrays": sum(b is not None for b in live),
            "top_parked": [[list(shape), n, _g(s)] for s, n, shape in by_shape[:top]],
            "stats": dict(pool.stats)}


def snapshot(loader=None, queues: Mapping | None = None, pool=None, children: bool = True,
             malloc: bool = True) -> dict:
    import threading
    import time
    t0 = time.perf_counter()
    out: dict = {"proc": proc_rollup(), "threads": threading.active_count(),
                 "py_blocks": sys.getallocatedblocks()}
    if malloc:
        out["malloc"] = malloc_state()
    if children:
        out["children"] = children_rollup()
    if loader is not None:
        out["loader"] = loader_census(loader)
    for name, q in (queues or {}).items():
        if q is not None:
            out[f"queue_{name}"] = queue_census(q)
    if pool is not None:
        out["pool"] = pool_census(pool)
    out["census_s"] = round(time.perf_counter() - t0, 3)
    return out
