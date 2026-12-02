"""Train<->train dedup analysis over the per-record hash lines (see ``dedup.py`` for the definitions).

    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 python3 -m openembed.datasets_tree.dedup_analysis analyze --procs 120 \\
        --out gs://.../datasets/_hashes/_audit/dedup_analysis.json
    PYTHONPATH=src python3 -m openembed.datasets_tree.dedup_analysis report --analysis <json> --out dedup_report.md

Sources of hash lines
---------------------
* rewritten (small) datasets: the build's source-aligned lines ``$BUILD/src_hashes/<slug>/`` minus the rows the
  build removes for contamination (``$BUILD/index/<slug>/`` contamination entries) -> what the tree will hold
  before within-dataset dedup;
* in_place / relocated datasets: ``$T/_hashes/<dataset_id>/`` minus rows flagged blocked (``b``);
* enrich: physical lines ``$T/_hashes/_shared/enrich_train_200Mu/`` (image level for the whole corpus; text and
  pair keys per family).

Everything is computed in numpy on one host; per-file parsing runs in a process pool.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import io
import json
import math
import multiprocessing as mp
import os
import sys
import time
from typing import Iterable, Mapping, Sequence

import numpy as np

from openembed.datasets_tree import build as BD
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import hashes as H
from openembed.datasets_tree import layout as L

MIN_STD = 4.0          # contamination index MatchParams.min_std: flat images match by sha256 only
DHASH_T = 8
PHASH_T = 12
BAND_CAP = 2000        # skip dHash band buckets larger than this (templates / flat images), counted as unresolved
NEAR_MAX_A = 2_000_000  # index side (A) cap: larger A sets are sampled by sha256 (deterministic); % of A stays unbiased
NEAR_CHUNK = 50_000     # B images per work unit (bounds the candidate arrays: <= chunk x bucket_cap per band)
NEAR_THREADS = 24

SUSPECTED_NEAR = [      # (A, B, side): side in {q, t}
    ("edit/hqedit", "edit/gptimageedit_hqedit", "q"), ("edit/hqedit", "edit/gptimageedit_hqedit", "t"),
    ("edit/ultraedit", "edit/gptimageedit_ultraedit", "q"), ("edit/ultraedit", "edit/gptimageedit_ultraedit", "t"),
    ("edit/nhredit", "edit/nhredit2", "q"), ("edit/nhredit", "edit/nhredit2", "t"),
    ("mmeb/ImageNet-1K", "cls/imagenet21k", "q"),
    ("doc/docbank_spans", "doc/docbank_pages", "t"),
    ("gen/vqa", "enrich/*", "q"), ("gen/cls_attr", "enrich/*", "q"), ("gen/ocr_count_spatial", "enrich/*", "q"),
    ("mmeb/CIRR", "edit/crispedit", "q"),
    ("mmeb/Visual7W", "ext/llavanext_vqa", "q"), ("mmeb/GQA", "ext/llavanext_vqa", "q"),
    ("mmeb/OK-VQA", "ext/cauldron_vqav2", "q"), ("mmeb/A-OKVQA", "ext/cauldron_vqav2", "q"),
    ("mmeb/DocVQA", "doc/colpali_train", "qt"), ("mmeb/TextVQA", "ext/llavanext_vqa", "q"),
]


def _u64(hexstr: str) -> int:
    return int(hexstr[:16], 16) if hexstr else 0


def _s64(u: int) -> int:
    return u - (1 << 64) if u >= (1 << 63) else u


# ============================================================================ file parsing (worker)
_COLS = ("rk", "pk", "uk", "qi", "ti", "qt", "tt")


_LOC = ("o", "r", "off", "len")


def parse_plain(uri: str, exclude: Sequence[int] = (), with_loc: bool = False) -> dict:
    """Hash lines of one non-enrich file -> column arrays (blocked / excluded rows dropped). ``with_loc`` adds the
    row location columns ``o, r, off, len`` (-1 when the lines carry no byte offsets, e.g. tree shards)."""
    ex = set(exclude)
    cols = collections.defaultdict(list)
    per = []
    n_blocked = 0
    first_uri = None
    for ln in H.decode_lines(G.read_bytes(uri)):
        if first_uri is None:
            first_uri = ln.get("uri")
        if ln.get("b") or ln["o"] in ex:
            n_blocked += 1
            continue
        cols["rk"].append(ln["rk"])
        cols["pk"].append(ln["pk"])
        cols["uk"].append(ln["uk"])
        cols["qi"].append(_s64(_u64(ln["qi"])))
        cols["ti"].append(_s64(_u64(ln["ti"])))
        cols["qt"].append(ln["qt"])
        cols["tt"].append(ln["tt"])
        if with_loc:
            for k in _LOC:
                cols[k].append(int(ln.get(k, -1)))
        for side in ("q", "t"):
            if f"{side}d" in ln:
                per.append((side, len(cols["rk"]) - 1, ln[f"{side}d"], ln[f"{side}p"], ln[f"{side}s"],
                            ln["qi" if side == "q" else "ti"]))
    out = {k: np.asarray(cols.get(k, []), dtype=np.int64) for k in _COLS + (_LOC if with_loc else ())}
    out["n_blocked"] = n_blocked
    out["uri"] = first_uri or uri
    if per:
        out["p_side"] = np.asarray([0 if s == "q" else 1 for s, *_ in per], dtype=np.int8)
        out["p_row"] = np.asarray([r for _, r, *_ in per], dtype=np.int64)
        out["p_d"] = np.frombuffer(b"".join(bytes.fromhex(d) for _, _, d, *_ in per), dtype=np.uint8).reshape(-1, 32)
        out["p_p"] = np.asarray([p for *_, p, _s, _sha in per], dtype=np.uint64)
        out["p_s"] = np.asarray([s for *_, s, _sha in per], dtype=np.float32)
        out["p_sha"] = np.asarray([_s64(_u64(sha)) for *_, sha in per], dtype=np.int64)
    return out


def parse_enrich(uri: str) -> dict:
    """Physical enrich lines -> image arrays + per-family text keys / record keys."""
    qi, blk, off, ln_ = [], [], [], []
    pd, pp, ps, prow = [], [], [], []
    fam = collections.defaultdict(lambda: collections.defaultdict(list))
    n = 0
    for ln in H.decode_lines(G.read_bytes(uri)):
        qi.append(_s64(_u64(ln["qi"])))
        blocked = set(ln.get("b") or ())
        off.append(ln["o"])
        if "qd" in ln:
            pd.append(bytes.fromhex(ln["qd"]))
            pp.append(ln["qp"])
            ps.append(ln["qs"])
            prow.append(n)
        for code, rows in (ln.get("f") or {}).items():
            if code in blocked:
                continue
            for i, rk, tk, qt, tt in rows:
                f = fam[code]
                f["rk"].append(rk)
                f["qt"].append(qt)
                f["tt"].append(tt)
                f["img"].append(n)
        blk.append(1 if blocked else 0)
        n += 1
    out = {"uri": uri, "qi": np.asarray(qi, dtype=np.int64), "o": np.asarray(off, dtype=np.int64),
           "blocked_any": np.asarray(blk, dtype=np.int8),
           "fam": {c: {k: np.asarray(v, dtype=np.int64) for k, v in d.items()} for c, d in fam.items()}}
    if pd:
        out["p_d"] = np.frombuffer(b"".join(pd), dtype=np.uint8).reshape(-1, 32)
        out["p_p"] = np.asarray(pp, dtype=np.uint64)
        out["p_s"] = np.asarray(ps, dtype=np.float32)
        out["p_row"] = np.asarray(prow, dtype=np.int64)
    return out


# ============================================================================ loading
def rewritten_sources(dataset_id: str, build_root: str, threads: int = 16) -> list[tuple[str, list[int]]]:
    slug = L.slug(dataset_id)
    files = sorted(u for u, _ in G.list_objects(f"{build_root}/src_hashes/{slug}/*.jsonl.gz"))

    def one(f):
        j = int(f.rsplit("/s", 1)[-1][:5])
        idx = BD._read_json_gz(f"{build_root}/index/{slug}/s{j:05d}.json.gz")
        return f, sorted({c["ordinal"] for c in idx["contamination"]})

    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(one, files))


def _concat(parts: Sequence[dict], keys: Sequence[str]) -> dict:
    out = {}
    for k in keys:
        arrs = [p[k] for p in parts if k in p and len(p[k])]
        out[k] = np.concatenate(arrs) if arrs else np.zeros(0, dtype=np.int64)
    return out


def load_dataset(dataset_id: str, mode: str, *, build_root: str, tree_root: str, pool, log=print,
                 build_id: str = L.BUILD_ID, with_loc: bool = False) -> dict:
    if mode == "rewritten":
        srcs = rewritten_sources(dataset_id, build_root)
        futs = [pool.submit(parse_plain, f, ords, with_loc) for f, ords in srcs]
    else:                       # tree hash lines (a rebuild's under <dataset_id>/<build_id>/), in_place, relocated
        files = sorted(u for u, _ in G.list_objects(f"{L.hashes_dir(dataset_id, tree_root, build_id)}/*.jsonl.gz"))
        futs = [pool.submit(parse_plain, f, (), with_loc) for f in files]
    parts = [f.result() for f in futs]
    cols = _concat(parts, _COLS + (_LOC if with_loc else ()))
    file_of_row = np.concatenate([np.full(len(p["rk"]), i, dtype=np.int32) for i, p in enumerate(parts)]) \
        if parts else np.zeros(0, dtype=np.int32)
    offsets = np.cumsum([0] + [len(p["rk"]) for p in parts])
    per = [(p, offsets[i]) for i, p in enumerate(parts) if "p_d" in p]
    ds = {"id": dataset_id, "mode": mode, "files": [p["uri"] for p in parts], "file_of_row": file_of_row,
          "hash_files": [f for f in (files if mode != "rewritten" else [x for x, _ in srcs])],
          "n_files": len(parts), "blocked_or_removed": int(sum(p["n_blocked"] for p in parts)), **cols}
    if per:
        ds["p_side"] = np.concatenate([p["p_side"] for p, _ in per])
        ds["p_row"] = np.concatenate([p["p_row"] + off for p, off in per])
        ds["p_d"] = np.concatenate([p["p_d"] for p, _ in per])
        ds["p_p"] = np.concatenate([p["p_p"] for p, _ in per])
        ds["p_s"] = np.concatenate([p["p_s"] for p, _ in per])
        ds["p_sha"] = np.concatenate([p["p_sha"] for p, _ in per])
    ds["build_id"] = build_id
    log(f"[load] {dataset_id}{'' if build_id == L.BUILD_ID else ' ' + build_id}: {len(ds['rk'])} rows from "
        f"{len(parts)} files (removed/blocked {ds['blocked_or_removed']}, perceptual {len(ds.get('p_d', ()))})")
    return ds


def load_enrich(tree_root: str, pool, log=print, chunksize: int = 4) -> dict:
    """Memory-lean enrich loader: files are parsed in order by the pool; per-family columns are accumulated, then
    reduced family by family to (rows, record_key duplicate stats, unique non-zero text keys); per-row family
    arrays are never kept (peak ~3 x 8 B x rows instead of 2 x 4 x 8 B x rows)."""
    files = sorted(u for u, _ in G.list_objects(f"{tree_root}/{L.HASHES_DIRNAME}/_shared/enrich_train_200Mu/*.jsonl.gz"))
    qi_parts, per = [], {"p_d": [], "p_p": [], "p_s": [], "p_row": []}
    fam = collections.defaultdict(lambda: {"rk": [], "qt": [], "tt": []})
    n_img, blocked = 0, 0
    for i, part in enumerate(pool.map(parse_enrich, files, chunksize=chunksize)):
        qi_parts.append(part["qi"])
        blocked += int(part["blocked_any"].sum())
        for code, cols in part["fam"].items():
            for k in ("rk", "qt", "tt"):
                fam[code][k].append(cols[k])
        if "p_d" in part:
            per["p_d"].append(part["p_d"])
            per["p_p"].append(part["p_p"])
            per["p_s"].append(part["p_s"])
            per["p_row"].append(part["p_row"] + n_img)
        n_img += len(part["qi"])
        if (i + 1) % 5000 == 0:
            log(f"[load] enrich/*: {i + 1}/{len(files)} files, {n_img} images")
    qi = np.concatenate(qi_parts) if qi_parts else np.zeros(0, dtype=np.int64)
    del qi_parts
    stats, texts = {}, {}
    for code in sorted(fam):
        cols = fam.pop(code)
        rk = np.concatenate(cols.pop("rk"))
        stats[code] = {"rows": int(len(rk)), "record_key_dups": dup_stats(rk)}
        del rk
        t = np.concatenate(cols.pop("qt") + cols.pop("tt"))
        texts[code] = np.unique(t[t != 0])
        del t
        log(f"[load] enrich family {code}: {stats[code]['rows']} rows, {len(texts[code])} distinct texts")
    out = {"id": "enrich/*", "files": len(files), "qi": qi, "fam_stats": stats, "fam_texts": texts,
           "blocked_any": blocked}
    if per["p_d"]:
        out["p_d"] = np.concatenate(per["p_d"])
        out["p_p"] = np.concatenate(per["p_p"])
        out["p_s"] = np.concatenate(per["p_s"])
        out["p_row"] = np.concatenate(per["p_row"])
        out["p_sha"] = qi[out["p_row"]]
    log(f"[load] enrich/*: {len(qi)} images from {len(files)} files; perceptual {len(out.get('p_d', ()))}")
    return out


# ============================================================================ metrics
def dup_stats(keys: np.ndarray) -> dict:
    n = int(len(keys))
    if n == 0:
        return {"rows": 0, "unique": 0, "duplicate_rows": 0, "rate": 0.0}
    u = int(len(np.unique(keys)))
    return {"rows": n, "unique": u, "duplicate_rows": n - u, "rate": round((n - u) / n, 6)}


def overlap_pairs(sets: Mapping[str, np.ndarray]) -> dict[tuple[str, str], int]:
    """{(A, B): |set(A) & set(B)|} for every pair with a non-empty intersection (sets are unique key arrays)."""
    idx_names = [n for n in sorted(sets) if len(sets[n])]          # only non-empty sets get an index
    keys = [sets[n] for n in idx_names]
    ids = [np.full(len(sets[n]), i, dtype=np.int16) for i, n in enumerate(idx_names)]
    if not keys:
        return {}
    k = np.concatenate(keys)
    d = np.concatenate(ids)
    order = np.argsort(k, kind="stable")
    k, d = k[order], d[order]
    if not np.any(k[1:] == k[:-1]):
        return {}
    counts = collections.Counter()
    # group boundaries: runs of equal keys
    change = np.concatenate(([True], k[1:] != k[:-1]))
    run_id = np.cumsum(change) - 1
    run_len = np.bincount(run_id)
    multi = np.flatnonzero(run_len >= 2)
    run_start = np.flatnonzero(change)
    two = multi[run_len[multi] == 2]
    if len(two):
        a = d[run_start[two]]
        b = d[run_start[two] + 1]
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        pair_ids, cnt = np.unique(lo.astype(np.int64) * 65536 + hi.astype(np.int64), return_counts=True)
        for pid, c in zip(pair_ids.tolist(), cnt.tolist()):
            counts[(int(pid // 65536), int(pid % 65536))] += c
    for r in multi[run_len[multi] > 2].tolist():
        s = run_start[r]
        members = sorted(set(d[s:s + run_len[r]].tolist()))
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                counts[(members[i], members[j])] += 1
    return {(idx_names[a], idx_names[b]): c for (a, b), c in counts.items() if a != b}


def image_set(ds: Mapping) -> np.ndarray:
    x = np.concatenate([ds["qi"], ds.get("ti", np.zeros(0, dtype=np.int64))])
    return np.unique(x[x != 0])


def text_set(ds: Mapping) -> np.ndarray:
    x = np.concatenate([ds["qt"], ds["tt"]])
    return np.unique(x[x != 0])


_MIX = np.uint64(0x9E3779B97F4A7C15)


def query_keys(ds: Mapping) -> np.ndarray:
    """Per row: a key of the query image sha256 + normalized query text (0 when the query lacks either): the same
    image asked the same question, whatever the target (answer phrasing) is."""
    qi, qt = ds["qi"].astype(np.uint64), ds["qt"].astype(np.uint64)
    with np.errstate(over="ignore"):
        k = ((qi * _MIX) ^ qt).astype(np.int64)
    return np.where((ds["qi"] != 0) & (ds["qt"] != 0), k, 0)


def query_set(ds: Mapping) -> np.ndarray:
    k = query_keys(ds)
    return np.unique(k[k != 0])


def dup_structure(ds: Mapping) -> dict:
    """How a dataset's exact duplicates (same record_key) are laid out: copies per key and whether the extra copies
    sit in the same source file as the first one."""
    rk = ds["rk"]
    if not len(rk):
        return {}
    order = np.argsort(rk, kind="stable")
    srt = rk[order]
    starts = np.flatnonzero(np.concatenate(([True], srt[1:] != srt[:-1])))
    counts = np.diff(np.concatenate((starts, [len(srt)])))
    hist = collections.Counter(int(c) for c in counts[counts > 1])
    multi = np.flatnonzero(counts > 1)
    fo = ds.get("file_of_row")
    same_file = extra = 0
    if fo is not None and len(fo) == len(rk) and len(multi):
        first_file = fo[order[starts]]
        grp = np.repeat(np.arange(len(starts)), counts)
        is_extra = np.ones(len(srt), dtype=bool)
        is_extra[starts] = False
        m = is_extra & (counts[grp] > 1)
        extra = int(m.sum())
        same_file = int((fo[order][m] == first_file[grp[m]]).sum())
    return {"keys_with_copies": int(len(multi)), "copies_per_key": {str(k): v for k, v in sorted(hist.items())},
            "extra_copies": extra, "extra_copies_in_the_same_file": same_file,
            "same_file_rate": round(same_file / max(1, extra), 6)}


# ============================================================================ near duplicates
def _words(packed: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(packed, dtype=np.uint8).view(">u8").astype(np.uint64)


def _pop(x: np.ndarray) -> np.ndarray:
    return np.bitwise_count(x).sum(axis=-1)


def perceptual_side(ds: Mapping, side: int | None) -> dict | None:
    if "p_d" not in ds:
        return None
    m = np.ones(len(ds["p_d"]), dtype=bool) if side is None else (ds["p_side"] == side)
    m &= ds["p_s"] >= MIN_STD
    sha = ds["p_sha"][m]
    _, first = np.unique(sha, return_index=True)          # one entry per distinct image
    sel = np.flatnonzero(m)[first]
    return {"sha": ds["p_sha"][sel], "d": ds["p_d"][sel], "p": ds["p_p"][sel], "row": ds["p_row"][sel],
            "n_all": int(m.sum()) if side is not None else int(len(ds["p_d"]))}


def band_values(packed: np.ndarray, *, check: int = 4096) -> np.ndarray:
    """uint8[N, 32] packed dHash16 -> uint64[N, 13] band values.

    Same values as ``contamination.hashing.dhash_band_values`` (asserted on the first ``check`` rows of every call)
    computed with shifts on the four big-endian 64-bit words: the reference unpacks an N x 256 uint64 bit matrix
    (~2 KB per image, 435 GB for the 204M enrich images)."""
    from openembed.contamination import hashing as HS
    packed = np.ascontiguousarray(np.atleast_2d(packed), dtype=np.uint8)
    w = _words(packed)
    bounds = HS.dhash_band_bounds(HS.DHASH_BANDS, packed.shape[1] * 8)
    out = np.empty((len(w), len(bounds)), dtype=np.uint64)
    for j, (lo, hi) in enumerate(bounds):
        k0, k1 = lo // 64, (hi - 1) // 64
        if k0 == k1:
            out[:, j] = (w[:, k0] >> np.uint64(64 * (k0 + 1) - hi)) & np.uint64((1 << (hi - lo)) - 1)
        else:                                            # the band straddles two words
            n1 = hi - 64 * k1
            head = w[:, k0] & np.uint64((1 << (64 * (k0 + 1) - lo)) - 1)
            out[:, j] = (head << np.uint64(n1)) | (w[:, k1] >> np.uint64(64 - n1))
    m = min(len(w), check)
    if m and not np.array_equal(out[:m], HS.dhash_band_values(packed[:m])):
        raise AssertionError("band_values disagrees with contamination.hashing.dhash_band_values")
    return out


def _sample_by_sha(p: Mapping, max_n: int) -> tuple[Mapping, float]:
    """Deterministic subset of a perceptual set (keyed by the image sha256 prefix, so reruns pick the same images)."""
    n = len(p["sha"])
    if n <= max_n:
        return p, 1.0
    rate = max_n / n
    mixed = p["sha"].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)       # wraps mod 2^64
    keep = np.flatnonzero((mixed >> np.uint64(11)).astype(np.float64) / float(1 << 53) < rate)
    return {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == n else v) for k, v in p.items()}, rate


def _near_unit(ctx: Mapping, c0: int, c1: int) -> tuple[list, int, int]:
    """Near-duplicate hits of B images [c0, c1) against the A band index (memory bounded by (c1-c0) x cap)."""
    bd = ctx["b_d"][c0:c1]
    bb = band_values(bd, check=64 if c0 else 4096)
    wb = _words(bd)
    hits, lookups, skipped = [], 0, 0
    for j in range(bb.shape[1]):
        sb = ctx["sorted_bands"][j]
        lo = np.searchsorted(sb, bb[:, j], "left")
        cnt = np.searchsorted(sb, bb[:, j], "right") - lo
        big = cnt > ctx["cap"]
        skipped += int(big.sum())
        cnt[big] = 0
        total = int(cnt.sum())
        if total == 0:
            continue
        lookups += total
        b_loc = np.repeat(np.arange(c1 - c0, dtype=np.int64), cnt)
        offs = np.arange(total, dtype=np.int64) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        a_idx = ctx["order"][j][np.repeat(lo, cnt) + offs]
        dd = _pop(ctx["wa"][a_idx] ^ wb[b_loc])
        ok = dd <= ctx["dhash_t"]
        if not ok.any():
            continue
        a_ok, b_ok, d_ok = a_idx[ok], b_loc[ok] + c0, dd[ok]
        ok2 = ((np.bitwise_count(ctx["a_p"][a_ok] ^ ctx["b_p"][b_ok]) <= ctx["phash_t"])
               & (ctx["a_sha"][a_ok] != ctx["b_sha"][b_ok]))
        if ok2.any():
            hits.append(np.stack([a_ok[ok2], b_ok[ok2], d_ok[ok2].astype(np.int64)], axis=1))
    return hits, lookups, skipped


def near_duplicates(a: Mapping, b: Mapping, *, dhash_t: int = DHASH_T, phash_t: int = PHASH_T,
                    bucket_cap: int = 200, chunk: int = NEAR_CHUNK, max_a: int = NEAR_MAX_A,
                    threads: int = 1, return_sha_pairs: bool = False) -> dict:
    """Hash-level near duplicates between two perceptual sets (exact sha matches excluded).

    Multi-index search over the 13 dHash16 bands (pigeonhole: Hamming <= 12 shares a band): A is indexed (sorted band
    values), every B image is joined with the A images of equal band value (searchsorted, vectorized) in work units of
    ``chunk`` B images run on ``threads`` threads (numpy releases the GIL); a candidate is kept when dHash <= dhash_t,
    pHash <= phash_t and the sha256 differ. Buckets with more than ``bucket_cap`` A images (templates, flat-ish
    images) are skipped and counted. An A set larger than ``max_a`` is sampled by sha256: ``a_frac`` (share of A
    images with a near duplicate anywhere in B) stays an unbiased estimate; ``b_with_near`` then counts only the
    sampled A images' partners."""
    if a is None or b is None or not len(a["sha"]) or not len(b["sha"]):
        return {"status": "no perceptual hashes"}
    a_all = int(len(a["sha"]))
    a, rate = _sample_by_sha(a, max_a)
    ba = band_values(a["d"])
    order = [np.argsort(ba[:, j], kind="stable") for j in range(ba.shape[1])]
    ctx = {"sorted_bands": [ba[order[j], j] for j in range(ba.shape[1])], "order": order, "wa": _words(a["d"]),
           "a_p": a["p"], "a_sha": a["sha"], "b_d": b["d"], "b_p": b["p"], "b_sha": b["sha"], "cap": bucket_cap,
           "dhash_t": dhash_t, "phash_t": phash_t}
    del ba
    nb = len(b["sha"])
    units = [(c0, min(nb, c0 + chunk)) for c0 in range(0, nb, chunk)]
    hits_all, lookups, skipped = [], 0, 0
    with cf.ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for h, n_look, n_skip in ex.map(lambda u: _near_unit(ctx, *u), units):
            hits_all.extend(h)
            lookups += n_look
            skipped += n_skip
    hits = np.concatenate(hits_all) if hits_all else np.zeros((0, 3), dtype=np.int64)
    if len(hits):                                        # one row per (A, B) pair (several bands may match)
        _, first = np.unique(hits[:, 0] * np.int64(nb) + hits[:, 1], return_index=True)
        hits = hits[np.sort(first)]
    na = len(a["sha"])
    extra = {"sha_pairs": np.stack([a["sha"][hits[:, 0]], b["sha"][hits[:, 1]]], axis=1)} if return_sha_pairs else {}
    return {**extra, "a_images": a_all, "a_indexed": int(na), "a_sample_rate": round(rate, 6), "b_images": int(nb),
            "candidate_lookups": int(lookups), "near_pairs": int(len(hits)),
            "a_with_near": int(len(np.unique(hits[:, 0]))), "b_with_near": int(len(np.unique(hits[:, 1]))),
            "a_frac": round(len(np.unique(hits[:, 0])) / max(1, na), 6),
            "b_frac": round(len(np.unique(hits[:, 1])) / max(1, nb), 6) if rate == 1.0 else None,
            "skipped_band_lookups": skipped, "examples": hits[:20, :2].tolist(),
            "dhash_hist": np.bincount(hits[:, 2].astype(np.int64), minlength=dhash_t + 1).tolist() if len(hits) else []}


def _queries_by_image(ds: Mapping) -> tuple[dict[int, set], dict[tuple[int, int], int]]:
    """{image sha: {question keys}} and {(image sha, question key): rows} over the rows whose query has both."""
    qi, qt = ds["qi"], ds["qt"]
    m = (qi != 0) & (qt != 0)
    if not m.any():
        return {}, {}
    pairs, counts = np.unique(np.stack([qi[m], qt[m]], axis=1), axis=0, return_counts=True)
    by_img = collections.defaultdict(set)
    rows = {}
    for (im, q), c in zip(pairs.tolist(), counts.tolist()):
        by_img[im].add(q)
        rows[(im, q)] = c
    return by_img, rows


def near_query_union(b: Mapping, keys: set) -> dict:
    """B rows / distinct B records whose (query image, question) is in ``keys`` (the union over several A datasets)."""
    if not keys:
        return {"rows": 0, "distinct_records": 0}
    arr = np.asarray(sorted(keys), dtype=np.int64).reshape(-1, 2)
    with np.errstate(over="ignore"):
        kset = np.unique(((arr[:, 0].astype(np.uint64) * _MIX) ^ arr[:, 1].astype(np.uint64)).astype(np.int64))
    k = query_keys(b)
    hit = (k != 0) & np.isin(k, kset)
    return {"rows": int(hit.sum()), "distinct_records": int(len(np.unique(b["rk"][hit]))),
            "rows_total": int(len(b["rk"])), "distinct_records_total": int(len(np.unique(b["rk"])))}


def near_query_matches(a: Mapping, b: Mapping, sha_pairs: np.ndarray, *, keys_out: set | None = None) -> dict:
    """Rows of B that ask the same question as A on a near-duplicate or identical image (the image pairs of
    ``sha_pairs`` plus every image present in both): the precise size of a "same example, re-encoded image" drop."""
    qa, rows_a = _queries_by_image(a)
    qb, rows_b = _queries_by_image(b)
    img_pairs = {(int(x), int(y)) for x, y in np.asarray(sha_pairs).reshape(-1, 2).tolist()}
    img_pairs |= {(x, x) for x in set(qa) & set(qb)}
    matched_b, matched_a = set(), set()
    for ia, ib in img_pairs:
        common = qa.get(ia, set()) & qb.get(ib, set())
        for q in common:
            matched_a.add((ia, q))
            matched_b.add((ib, q))
    if keys_out is not None:
        keys_out |= matched_b
    return {"image_pairs_checked": len(img_pairs), "a_queries_matched": len(matched_a),
            "a_rows_matched": int(sum(rows_a[k] for k in matched_a)), "a_rows": int(sum(rows_a.values())),
            "b_queries_matched": len(matched_b), "b_rows_matched": int(sum(rows_b[k] for k in matched_b)),
            "b_rows": int(sum(rows_b.values())), "a_queries": int(sum(len(v) for v in qa.values()))}


# ============================================================================ analyze
def analyze(args, log=print) -> dict:
    specs, _, _ = BD.load_snapshot(BD.local_copy(args.registry_snapshot, args.local_dir))
    names = [n for n in specs if L.mode_for(n) in ("rewritten", "relocated", "in_place") and not n.startswith("enrich/")]
    if args.datasets:
        names = [n for n in names if n in args.datasets]
    t0 = time.time()
    data = {}
    builds = {}
    if args.rewritten_source == "tree":         # every rewritten dataset is read at its CURRENT build (card)
        rew = [n for n in names if L.mode_for(n) == "rewritten"]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            for n, cur in zip(rew, ex.map(lambda n: BD.current_build(n, specs[n].category, args.tree_root), rew)):
                builds[n] = (cur or {}).get("build_id") or L.BUILD_ID
    with cf.ProcessPoolExecutor(max_workers=args.procs, mp_context=mp.get_context("fork")) as pool:
        for n in names:
            mode = L.mode_for(n)
            # in_place / relocated: the build the registry currently reads (an in_place rebuild hashes into
            # hashes_dir(n, root, build_id); the superseded build's lines stay in the flat v1 directory, unread)
            bid = builds.get(n) or (L.build_id_of_manifest(specs[n].sources[0])
                                    if mode != "rewritten" and specs[n].sources else L.BUILD_ID)
            if mode == "rewritten" and args.rewritten_source == "tree":
                mode = "tree"                      # the built tree shards' hash lines (after dedup; perceptual on)
            if mode == "rewritten" and not G.list_objects(f"{args.build_root}/src_hashes/{L.slug(n)}/*.jsonl.gz"):
                log(f"[load] {n}: no source hashes yet, skipped")
                continue
            if mode != "rewritten" and not G.list_objects(f"{L.hashes_dir(n, args.tree_root, bid)}/*.jsonl.gz"):
                log(f"[load] {n}: no hashes yet, skipped")
                continue
            data[n] = load_dataset(n, mode, build_root=args.build_root, tree_root=args.tree_root, pool=pool, log=log,
                                   build_id=bid)
            data[n]["mode"] = L.mode_for(n)
        enrich = load_enrich(args.tree_root, pool, log=log) if not args.skip_enrich else None
    log(f"[analyze] loaded {len(data)} datasets in {time.time() - t0:.0f}s")
    res = {"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datasets": {}, "overlap": {},
           "near": [], "enrich": {}}
    # ---- within-dataset
    for n, ds in data.items():
        res["datasets"][n] = {"mode": ds["mode"], "build_id": ds.get("build_id", L.BUILD_ID),
                              "rows": int(len(ds["rk"])), "files": ds["n_files"],
                              "blocked_or_contamination_removed": ds["blocked_or_removed"],
                              "record_key_dups": dup_stats(ds["rk"]), "pair_key_dups": dup_stats(ds["pk"]),
                              "images": int(len(image_set(ds))), "texts": int(len(text_set(ds))),
                              "perceptual_images": int(len(ds.get("p_d", ())))}
        if res["datasets"][n]["record_key_dups"]["rate"] >= 0.01:
            res["datasets"][n]["dup_structure"] = dup_structure(ds)
    if enrich is not None:
        res["enrich"] = {"images": int(len(enrich["qi"])), "distinct_images": int(len(np.unique(enrich["qi"]))),
                         "image_dups": dup_stats(enrich["qi"]), "files": enrich["files"],
                         "families": enrich["fam_stats"],
                         "perceptual_images": int(len(enrich.get("p_d", ())))}
    # ---- cross-dataset overlaps
    img_sets = {n: image_set(ds) for n, ds in data.items()}
    if enrich is not None:
        img_sets["enrich/*"] = np.unique(enrich["qi"])
    txt_sets = {n: text_set(ds) for n, ds in data.items()}
    if enrich is not None:
        for code, v in enrich["fam_texts"].items():
            txt_sets[f"enrich:{code}"] = v
    pk_sets = {n: np.unique(ds["pk"]) for n, ds in data.items()}
    uk_sets = {n: np.unique(ds["uk"]) for n, ds in data.items()}
    q_sets = {n: query_set(ds) for n, ds in data.items()}

    def table(pairs, sets):
        rows = []
        for (a, b), c in sorted(pairs.items(), key=lambda kv: -kv[1]):
            rows.append({"a": a, "b": b, "count": int(c), "frac_a": round(c / max(1, len(sets[a])), 6),
                         "frac_b": round(c / max(1, len(sets[b])), 6)})
        return rows

    t1 = time.time()
    res["overlap"]["image"] = table(overlap_pairs(img_sets), img_sets)
    res["overlap"]["pair"] = table(overlap_pairs(pk_sets), pk_sets)
    res["overlap"]["undirected_pair"] = table(overlap_pairs(uk_sets), uk_sets)
    res["overlap"]["text"] = table(overlap_pairs(txt_sets), txt_sets)
    res["overlap"]["query"] = table(overlap_pairs(q_sets), q_sets)
    res["set_sizes"] = {"image": {k: int(len(v)) for k, v in img_sets.items()},
                        "pair": {k: int(len(v)) for k, v in pk_sets.items()},
                        "query": {k: int(len(v)) for k, v in q_sets.items()},
                        "text": {k: int(len(v)) for k, v in txt_sets.items()}}
    log(f"[analyze] overlaps in {time.time() - t1:.0f}s: image {len(res['overlap']['image'])} pairs, "
        f"pair {len(res['overlap']['pair'])}, query {len(res['overlap']['query'])}, text {len(res['overlap']['text'])}")
    # enrich pair level: rows whose image appears in another dataset
    if enrich is not None:
        others = np.unique(np.concatenate([v for k, v in img_sets.items() if k != "enrich/*"] or [np.zeros(0, np.int64)]))
        hot = np.isin(enrich["qi"], others)
        res["enrich"]["images_shared_with_other_datasets"] = int(hot.sum())
    res["rewritten_source"] = args.rewritten_source
    partial = getattr(args, "out", "") and (args.out[:-5] if args.out.endswith(".json") else args.out) + ".partial.json"
    if partial:                                   # a failure in the near-duplicate phase keeps everything above
        G.write_json(partial, res, overwrite=True)
    # ---- near duplicates
    enrich_side = None
    union_keys: dict[str, set] = {}
    twin_keys: dict[str, set] = {}
    union_by: dict[str, dict] = {}
    near_list = SUSPECTED_NEAR
    if getattr(args, "near_pairs", None):
        near_list = [tuple(x.split(",")) for x in args.near_pairs]
    for a_name, b_name, side in near_list:
        sa, sb = (side[0], side[1]) if len(side) == 2 else (side, side)      # "qt": A query images vs B targets
        s, s_b = (0 if sa == "q" else 1), (0 if sb == "q" else 1)
        a = data.get(a_name)
        b = enrich if b_name == "enrich/*" else data.get(b_name)
        if a is None or b is None:
            res["near"].append({"a": a_name, "b": b_name, "side": side, "status": "hashes missing"})
            continue
        t2 = time.time()
        pa = perceptual_side(a, s)
        if b_name == "enrich/*":
            enrich_side = enrich_side or perceptual_side(b, None)
            pb = enrich_side
        else:
            pb = perceptual_side(b, s_b)
        want_q = bool(getattr(args, "near_query_match", False)) and b_name != "enrich/*" and sa == sb == "q"
        r = near_duplicates(pa, pb, threads=getattr(args, "near_threads", NEAR_THREADS),
                            max_a=getattr(args, "near_max_a", NEAR_MAX_A), return_sha_pairs=want_q)
        if want_q:
            mine: set = set()
            r["same_question"] = near_query_matches(a, b, r.pop("sha_pairs", np.zeros((0, 2), dtype=np.int64)),
                                                    keys_out=mine)
            union_keys.setdefault(b_name, set()).update(mine)
            if a_name in specs and specs[a_name].eval_twin is not None:
                twin_keys.setdefault(b_name, set()).update(mine)
            union_by.setdefault(b_name, {})[a_name] = r["same_question"]["b_rows_matched"]
        exact = int(len(np.intersect1d(pa["sha"], pb["sha"], assume_unique=True))) if pa and pb else None
        r.update({"a": a_name, "b": b_name, "side": side, "exact_sha_in_perceptual_sets": exact,
                  "seconds": round(time.time() - t2, 1)})
        res["near"].append(r)
        log(f"[near] {a_name} vs {b_name} ({side}): {r.get('near_pairs')} near pairs, {r.get('a_with_near')} A images "
            f"of {r.get('a_indexed')} indexed (rate {r.get('a_sample_rate')}), {r.get('seconds')}s")
        if partial:
            G.write_json(partial, res, overwrite=True)
    if union_keys:                               # B rows duplicating an example of ANY A (same question, near image)
        res["near_same_question_union"] = {}
        for b_name, keys in union_keys.items():
            u = near_query_union(data[b_name], keys)
            u["rows_by_a"] = union_by.get(b_name, {})
            u["eval_twins"] = near_query_union(data[b_name], twin_keys.get(b_name, set()))
            u["eval_twins"]["datasets"] = sorted(a for a in union_by.get(b_name, {})
                                                 if a in specs and specs[a].eval_twin is not None)
            res["near_same_question_union"][b_name] = u
            log(f"[near] {b_name}: {u['rows']} rows / {u['distinct_records']} distinct records ask an A question on a "
                f"near-identical image (of {u.get('rows_total')} rows / {u.get('distinct_records_total')} records)")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def docbank(args, log=print) -> dict:
    """Numbers for the DocBank treatment + the cross-drop decision (identical (span, page) pairs kept in
    doc/docbank_pages, which carries a same-paper negative page; dropped from doc/docbank_spans)."""
    with cf.ProcessPoolExecutor(max_workers=args.procs, mp_context=mp.get_context("fork")) as pool:
        sp = load_dataset("doc/docbank_spans", "rewritten", build_root=args.build_root, tree_root=args.tree_root,
                          pool=pool, log=log)
        pg = load_dataset("doc/docbank_pages", "rewritten", build_root=args.build_root, tree_root=args.tree_root,
                          pool=pool, log=log)
    out = {"spans_rows": int(len(sp["rk"])), "pages_rows": int(len(pg["rk"]))}
    for name, ds in (("spans", sp), ("pages", pg)):
        out[f"{name}_record_key_dups"] = dup_stats(ds["rk"])
        out[f"{name}_pair_dups"] = dup_stats(ds["pk"])
        out[f"{name}_pages_distinct"] = int(len(np.unique(ds["ti"])))
        out[f"{name}_queries_distinct"] = int(len(np.unique(ds["qt"])))
    psp, ppg = np.unique(sp["pk"]), np.unique(pg["pk"])
    inter = np.intersect1d(psp, ppg)
    out["pairs_identical"] = int(len(inter))
    out["pairs_identical_frac_of_pages"] = round(len(inter) / max(1, len(ppg)), 6)
    out["pairs_identical_frac_of_spans"] = round(len(inter) / max(1, len(psp)), 6)
    isp, ipg = np.unique(sp["ti"]), np.unique(pg["ti"])
    img = np.intersect1d(isp, ipg)
    out["page_images_shared"] = int(len(img))
    out["page_images_shared_frac_of_pages"] = round(len(img) / max(1, len(ipg)), 6)
    out["page_images_shared_frac_of_spans"] = round(len(img) / max(1, len(isp)), 6)
    in_shared_page = np.isin(sp["ti"], img)
    out["spans_rows_on_shared_pages"] = int(in_shared_page.sum())
    out["spans_rows_identical_pair"] = int(np.isin(sp["pk"], inter).sum())
    out["spans_rows_shared_page_other_span"] = int((in_shared_page & ~np.isin(sp["pk"], inter)).sum())
    qsp, qpg = np.unique(sp["qt"]), np.unique(pg["qt"])
    out["span_texts_shared"] = int(len(np.intersect1d(qsp, qpg)))
    near = near_duplicates(perceptual_side(pg, 1), perceptual_side(sp, 1))
    out["near_duplicate_pages"] = {k: v for k, v in near.items() if k != "examples"}
    out["decision"] = {"dataset_id": "doc/docbank_spans", "keep_dataset": "doc/docbank_pages",
                       "rule": "DocBank treatment: an identical (span, page) pair is kept once, in doc/docbank_pages "
                               "(it carries a same-paper negative page); doc/docbank_spans keeps every other pair",
                       "decided_by": "data-curation milestone (brief item 6), numbers in artifacts/dedup_report.md",
                       "pair_keys_count": int(len(inter))}
    if args.apply:
        uri = f"{args.build_root}/cross_drop/{L.slug('doc/docbank_spans')}.json"
        if G.exists(uri):
            log(f"[docbank] decision exists: {uri}")
        else:
            G.write_json(uri, {**{k: v for k, v in out["decision"].items() if k != "pair_keys_count"},
                               "pair_keys": [int(x) for x in inter.tolist()]})
            log(f"[docbank] wrote decision {uri} ({len(inter)} pair keys)")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("docbank")
    d.add_argument("--tree-root", default=L.TREE_ROOT)
    d.add_argument("--build-root", default=L.build_dir())
    d.add_argument("--procs", type=int, default=64)
    d.add_argument("--apply", action="store_true")
    d.add_argument("--out", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("--registry-snapshot", required=True)
    a.add_argument("--tree-root", default=L.TREE_ROOT)
    a.add_argument("--build-root", default=L.build_dir())
    a.add_argument("--local-dir", default=os.path.expanduser("~/dtree/cache"))
    a.add_argument("--procs", type=int, default=100)
    a.add_argument("--datasets", nargs="*", default=None)
    a.add_argument("--skip-enrich", action="store_true")
    a.add_argument("--rewritten-source", choices=("src", "tree"), default="src",
                   help="src: build's source-aligned lines minus contamination rows (before within-dataset dedup); "
                        "tree: hash lines of the built tree shards (after dedup, perceptual for every image dataset)")
    a.add_argument("--near-threads", type=int, default=NEAR_THREADS)
    a.add_argument("--near-pairs", nargs="*", default=None, metavar="A,B,SIDE",
                   help="near-duplicate pairs to search instead of SUSPECTED_NEAR (side q or t)")
    a.add_argument("--near-query-match", action="store_true",
                   help="also count B rows asking the same question on a near-duplicate/identical image")
    a.add_argument("--near-max-a", type=int, default=NEAR_MAX_A)
    a.add_argument("--out", required=True)
    r = sub.add_parser("report")
    r.add_argument("--analysis", required=True)
    r.add_argument("--registry", default="configs/openembed/stage1_registry.py")
    r.add_argument("--extra-json", default="")
    r.add_argument("--extra-analysis", nargs="*", default=[], help="analysis JSONs whose near-duplicate results replace/extend")
    r.add_argument("--tree-root", default=L.TREE_ROOT)
    r.add_argument("--actions-out", default="artifacts/dedup_action_table.json")
    r.add_argument("--applied", default="", help="dedup_apply results: item number -> how the decision was applied")
    r.add_argument("--out", default="artifacts/dedup_report.md")
    args = ap.parse_args(argv)

    def log(m):
        print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)

    if args.cmd == "docbank":
        res = docbank(args, log=log)
        G.write_json(args.out, res, overwrite=True)
        log(f"[docbank] {json.dumps({k: v for k, v in res.items() if k != 'decision'})}")
        return 0
    if args.cmd == "analyze":
        res = analyze(args, log=log)
        G.write_json(args.out, res, overwrite=True)
        log(f"[analyze] wrote {args.out}")
        return 0
    if args.cmd == "report":
        from openembed.registry import load_registry
        specs_t, _ = load_registry(args.registry)
        specs = {s.name: s for s in specs_t}
        res = load_analysis(args.analysis, args.extra_analysis)
        extra = json.load(open(args.extra_json)) if args.extra_json else {}
        if "build_removals" not in extra:
            extra["build_removals"] = build_removals(specs, tree_root=args.tree_root)
        actions = propose_actions(res, specs, docbank=extra.get("docbank"))
        for i, a in enumerate(actions, 1):
            a.setdefault("item", i)
        if args.applied:
            extra["applied"] = G.read_json(args.applied) if G.is_gs(args.applied) else json.load(open(args.applied))
            apply_statuses(actions, extra["applied"])
        with open(args.actions_out, "w") as fh:
            json.dump(actions, fh, indent=1)
        with open(args.out, "w") as fh:
            fh.write(render_report(res, specs, actions, extra=extra))
        log(f"[report] wrote {args.out} ({len(actions)} action rows)")
        return 0
    return 2



# ============================================================================ action table + report
def _read_any(uri: str):
    return G.read_json(uri) if G.is_gs(uri) else json.load(open(uri))


def load_analysis(uri: str, extra_uris: Sequence[str] = ()) -> dict:
    """The full analysis plus focused runs: their near-duplicate results (same-question counts) replace or extend
    the full run's entries for the same (A, B, side)."""
    res = _read_any(uri)
    for x_uri in extra_uris or []:
        more = _read_any(x_uri)
        got = {(x.get("a"), x.get("b"), x.get("side")) for x in more.get("near", [])}
        res["near"] = [x for x in res.get("near", []) if (x.get("a"), x.get("b"), x.get("side")) not in got]
        res["near"] += more.get("near", [])
        res.setdefault("near_same_question_union", {}).update(more.get("near_same_question_union") or {})
        res.setdefault("extra_analyses", []).append({"uri": x_uri, "generated": more.get("generated"),
                                                     "near_pairs": sorted(f"{a} vs {b} ({s_})" for a, b, s_ in got)})
    return res


def build_removals(specs: Mapping, *, tree_root: str = L.TREE_ROOT, threads: int = 8) -> dict[str, dict]:
    """{dataset: exact removal counts} from the cards of every built rewritten dataset."""
    names = sorted(n for n in specs if L.mode_for(n) == "rewritten")

    def one(n):
        card = G.read_json(L.card_uri(L.dataset_dir(n, specs[n].category, tree_root)))
        if not card or card.get("mode") != "rewritten" or "rows_out" not in (card.get("cleaning") or {}):
            return n, None
        cl = card["cleaning"]
        rm = cl.get("removed") or {}
        return n, {"adapter_rows": int((cl.get("rows_in") or {}).get("adapter_rows", 0)),
                   "contamination": int((rm.get("contamination") or {}).get("rows", 0)),
                   "duplicates_within": int((rm.get("duplicates_within") or {}).get("rows", 0)),
                   "cross_dataset": int((rm.get("duplicates_cross_dataset") or {}).get("rows", 0)),
                   "invalid": int((rm.get("invalid") or {}).get("raw_records", 0)),
                   "rows": int(cl["rows_out"]), "status": card.get("status", ""),
                   "build_id": (card.get("physical") or {}).get("build_id") or L.BUILD_ID}

    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        return {n: b for n, b in ex.map(one, names) if b is not None}


def _neg_richness(spec) -> int:
    return int(spec.k_train_text) + int(spec.k_train_image)


PENDING_USER = "pending USER decision"


def keep_drop(a: str, b: str, specs: Mapping, sizes: Mapping[str, int]) -> tuple[str | None, str | None, str]:
    """(keep, drop_from, rule) for records present in both datasets: keep the eval twin (both twins: keep both);
    else the dataset with richer explicit negatives (registry k_train_text + k_train_image); else the smaller one
    (the drop then costs the larger dataset a smaller fraction)."""
    sa, sb = specs.get(a), specs.get(b)
    ta, tb = sa.eval_twin is not None, sb.eval_twin is not None
    if ta and tb:
        return "both", None, "both are eval twins"
    if ta or tb:
        return (a, b, "keep the eval twin") if ta else (b, a, "keep the eval twin")
    if _neg_richness(sa) != _neg_richness(sb):
        keep, drop = (a, b) if _neg_richness(sa) > _neg_richness(sb) else (b, a)
        return keep, drop, "keep the richer explicit negatives"
    keep, drop = (a, b) if sizes.get(a, 0) <= sizes.get(b, 0) else (b, a)
    return keep, drop, "tie: keep the smaller dataset"


def _applicability(drop: str, what: str) -> str:
    mode = L.mode_for(drop)
    if mode == "rewritten":
        return f"at build: rebuild {drop} with a drop list of these {what} (new build id, v1 kept)"
    return (f"{mode}: read-time skip list under <dataset>/removed/dedup_skip/ (shard URI + ordinal + record "
            f"checksum), honoured by streams.DatasetStream")


def propose_actions(res: Mapping, specs: Mapping, *, docbank: Mapping | None = None) -> list[dict]:
    """Every duplicate finding with a proposed keep/drop. Decision items (``decision: true``): exact duplicate records
    across datasets (same direction), the same query (same image + same question) across datasets, and exact
    duplicate records within in-place datasets. Reversed pairs, image-only / text-only overlaps and near-duplicate
    images are reported without an action. Nothing is applied here."""
    rows = []
    sizes = res.get("set_sizes", {}).get("pair", {})
    docbank_pair = {"doc/docbank_spans", "doc/docbank_pages"}
    if docbank and docbank.get("applied") and not any({r["a"], r["b"]} == docbank_pair
                                                      for r in res["overlap"].get("pair", [])):
        rows.append({"a": "doc/docbank_pages", "b": "doc/docbank_spans", "level": "pair (same direction)",
                     "count": int(docbank.get("pairs", 0)), "frac_a": docbank.get("frac_pages"),
                     "frac_b": docbank.get("frac_spans"), "keep": "doc/docbank_pages", "drop_from": "doc/docbank_spans",
                     "rows_to_drop": int(docbank.get("rows_dropped", 0)),
                     "rule": "DocBank treatment (see the DocBank section)", "decision": False,
                     "applicability": "applied at build (tree overlap after the drop: 0)",
                     "status": "decided by the data-curation milestone (brief item 6); applied"})
    pk_pairs: dict[tuple[str, str], int] = {}
    for r in res["overlap"].get("pair", []):
        a, b, n = r["a"], r["b"], r["count"]
        if a not in specs or b not in specs:
            continue
        pk_pairs[(a, b)] = n
        item = {"a": a, "b": b, "level": "pair (same direction)", "count": n, "frac_a": r["frac_a"],
                "frac_b": r["frac_b"], "decision": True, "status": PENDING_USER}
        if {a, b} == docbank_pair and docbank:
            item.update(keep="doc/docbank_pages", drop_from="doc/docbank_spans", rows_to_drop=n, decision=False,
                        rule="DocBank treatment (implemented; see the DocBank section)",
                        applicability="at build", status="decided by the data-curation milestone (brief item 6)")
            rows.append(item)
            continue
        keep, drop, rule = keep_drop(a, b, specs, sizes)
        item.update(keep=keep, drop_from=drop, rows_to_drop=n if drop else 0, rule=rule)
        if drop:
            item["applicability"] = _applicability(drop, "records")
            item["drop_fraction_of_dropped_dataset"] = r["frac_a"] if drop == a else r["frac_b"]
        else:
            item.update(decision=False, status="no action")
        rows.append(item)
    qsizes = res.get("set_sizes", {}).get("query", {})
    for r in res["overlap"].get("query", []):
        a, b, n = r["a"], r["b"], r["count"]
        if a not in specs or b not in specs:
            continue
        if specs[a].modality_sig != specs[b].modality_sig:
            rows.append({"a": a, "b": b, "level": "query (same image + same question)", "count": n,
                         "frac_a": r["frac_a"], "frac_b": r["frac_b"], "keep": "both", "drop_from": None,
                         "rows_to_drop": 0, "decision": False, "status": "no action",
                         "rule": f"same query, different task ({specs[a].modality_sig} vs {specs[b].modality_sig})"})
            continue
        keep, drop, rule = keep_drop(a, b, specs, qsizes)
        exact = pk_pairs.get((a, b), 0)
        extra_q = max(0, n - exact)
        if exact and not extra_q:
            rows.append({"a": a, "b": b, "level": "query (same image + same question)", "count": n,
                         "frac_a": r["frac_a"], "frac_b": r["frac_b"], "keep": keep, "drop_from": None,
                         "rows_to_drop": 0, "decision": False, "status": "covered by the exact-record item",
                         "rule": f"every shared query is one of the {exact:,} exact duplicate records"})
            continue
        item = {"a": a, "b": b, "level": "query (same image + same question)", "count": n, "frac_a": r["frac_a"],
                "frac_b": r["frac_b"], "keep": keep, "drop_from": drop, "rows_to_drop": extra_q if drop else 0,
                "rule": rule + (f"; beyond the {exact:,} exact duplicate records" if exact else ""),
                "decision": bool(drop), "status": PENDING_USER if drop else "no action"}
        if drop:
            item["applicability"] = _applicability(drop, "queries (rows of the dropped dataset asking that query)")
            item["drop_fraction_of_dropped_dataset"] = r["frac_a"] if drop == a else r["frac_b"]
        rows.append(item)
    for r in res.get("near", []):
        sq = r.get("same_question") or {}
        a, b = r.get("a"), r.get("b")
        if not sq.get("b_rows_matched") or a not in specs or b not in specs:
            continue
        if specs[a].modality_sig != specs[b].modality_sig:
            continue
        keep, drop, rule = keep_drop(a, b, specs, {a: sq.get("a_rows", sq.get("a_queries", 0)), b: sq.get("b_rows", 0)})
        n = sq["b_rows_matched"] if drop == b else sq.get("a_rows_matched", sq["a_queries_matched"])
        item = {"a": a, "b": b, "level": "same question on a near-identical image", "count": sq["b_queries_matched"],
                "frac_a": round(sq["a_queries_matched"] / max(1, sq.get("a_queries", 0)), 6),
                "frac_b": round(sq["b_rows_matched"] / max(1, sq.get("b_rows", 0)), 6), "keep": keep,
                "drop_from": drop, "rows_to_drop": n if drop else 0, "decision": bool(drop),
                "status": PENDING_USER if drop else "no action",
                "rule": rule + " (image re-encoded or resized: hash-level near duplicate, not pixel-verified)"}
        if drop:
            item["applicability"] = _applicability(drop, "rows")
        rows.append(item)
    for r in res["overlap"].get("undirected_pair", []):
        if (r["a"], r["b"]) in pk_pairs:
            continue
        rows.append({"a": r["a"], "b": r["b"], "level": "pair (reversed direction)", "count": r["count"],
                     "frac_a": r["frac_a"], "frac_b": r["frac_b"], "keep": "both", "drop_from": None,
                     "rows_to_drop": 0, "rule": "different task direction (e.g. i>t and t>i of one pair)",
                     "decision": False, "status": "no action"})
    for d, st in sorted(res["datasets"].items()):
        dup = st["record_key_dups"]["duplicate_rows"]
        if dup:                # a rewritten dataset only has duplicate rows here when it was in place at audit time
            mode = L.mode_for(d)
            how = (f"{mode}: read-time skip list keyed by (shard URI, ordinal, record checksum), or a rewrite into "
                   "the tree" if mode != "rewritten" else
                   "at build: the rewrite into the tree keeps the first occurrence (this dataset was in place when "
                   "the audit ran)")
            rows.append({"a": d, "b": d, "level": "within dataset (record_key)", "count": dup,
                         "frac_a": st["record_key_dups"]["rate"], "frac_b": st["record_key_dups"]["rate"],
                         "keep": "first occurrence", "drop_from": d, "rows_to_drop": dup,
                         "rule": "exact duplicate records", "decision": True, "status": PENDING_USER,
                         "applicability": how, "dup_structure": st.get("dup_structure")})
    fams = {code: st for code, st in sorted((res.get("enrich") or {}).get("families", {}).items())
            if st["record_key_dups"]["duplicate_rows"]}
    if fams:                                   # one decision for the ten enrich families (same corpus, same fix)
        dup = sum(st["record_key_dups"]["duplicate_rows"] for st in fams.values())
        total = sum(st["rows"] for st in fams.values())
        worst = max(fams.items(), key=lambda kv: kv[1]["record_key_dups"]["rate"])
        rows.append({"a": "enrich/*", "b": "enrich/*", "level": f"within dataset (record_key), {len(fams)} enrich families",
                     "count": dup, "frac_a": round(dup / max(1, total), 6), "frac_b": round(dup / max(1, total), 6),
                     "keep": "first occurrence", "drop_from": "enrich/*", "rows_to_drop": dup,
                     "drop_fraction_of_dropped_dataset": round(dup / max(1, total), 6),
                     "rule": f"exact duplicate rows (same image bytes + same text; repeated images in the corpus); "
                             f"highest family rate {worst[0]} {_pct(worst[1]['record_key_dups']['rate'])}",
                     "decision": True, "status": PENDING_USER,
                     "applicability": "in_place: read-time skip list per family under <dataset>/removed/dedup_skip/",
                     "families": {c: st["record_key_dups"]["duplicate_rows"] for c, st in fams.items()}})
    return rows


def focus_rows(res: Mapping, name: str) -> list[dict]:
    """Per other dataset: every overlap level with ``name`` (exact records, reversed pairs, same query, shared
    images and texts, near-duplicate query images)."""
    per = collections.defaultdict(dict)
    for level in ("pair", "undirected_pair", "query", "image", "text"):
        for r in (res.get("overlap") or {}).get(level, []):
            if name not in (r["a"], r["b"]):
                continue
            mine, other = ("a", "b") if r["a"] == name else ("b", "a")
            per[r[other]][level] = {"count": r["count"], "frac_this": r[f"frac_{mine}"], "frac_other": r[f"frac_{other}"]}
    for r in res.get("near", []):
        if name in (r.get("a"), r.get("b")) and "a_images" in r:
            other = r["b"] if r["a"] == name else r["a"]
            per[other]["near"] = {"side": r["side"], "a": r["a"], "b": r["b"], "a_with_near": r["a_with_near"],
                                  "a_frac": r["a_frac"], "b_with_near": r["b_with_near"],
                                  "same_question": r.get("same_question")}
    out = [{"other": o, **v} for o, v in per.items()]
    out.sort(key=lambda x: (-(x.get("pair", {}).get("count", 0) + x.get("query", {}).get("count", 0)),
                            -x.get("image", {}).get("count", 0), -x.get("text", {}).get("count", 0)))
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.2f}%" if x >= 0.0001 else ("0" if x == 0 else "<0.01%")


FOCUS_DATASETS = ("ext/llavanext_vqa",)
MATERIAL_ROWS = 1000
MATERIAL_FRACTION = 0.01


def drop_fraction(a: Mapping) -> float:
    if a.get("drop_fraction_of_dropped_dataset") is not None:
        return float(a["drop_fraction_of_dropped_dataset"])
    if a.get("drop_from") == a.get("a"):
        return float(a.get("frac_a") or 0)
    return float(a.get("frac_b") or 0)


def apply_statuses(actions: Sequence[Mapping], applied: Mapping) -> None:
    """Stamp each action with how its decision was carried out (``dedup_apply`` results).

    ``applied["items"]`` maps the action-table item number (1-based index in this very table) to
    ``{"status", "how", "rows_dropped", "dataset", "final_rows"?}``. Items that are not listed keep the status
    ``propose_actions`` gave them, except decision items, which become "not applied"."""
    items = {int(k): v for k, v in (applied.get("items") or {}).items()}
    by_key = dict(applied.get("by_key") or {})      # (a, b, level) survives a renumbering of the action table
    for i, a in enumerate(actions, 1):
        got = by_key.get("|".join((a["a"], a["b"], a["level"]))) or items.get(int(a.get("item", i)))
        if got:
            a["status"] = got["status"]
            a["applied"] = {k: v for k, v in got.items() if k != "status"}
        elif a.get("decision") and a.get("status", "").startswith(PENDING_USER):
            a["status"] = applied.get("default_status", "not applied")


def split_material(decisions: Sequence[Mapping]) -> tuple[list, list]:
    """Decision items that move >= 1,000 rows or >= 1% of the dataset they drop from (by rows, descending), and the
    rest."""
    material = [a for a in decisions if a.get("rows_to_drop", 0) >= MATERIAL_ROWS or drop_fraction(a) >= MATERIAL_FRACTION]
    small = [a for a in decisions if a not in material]
    return sorted(material, key=lambda a: -a.get("rows_to_drop", 0)), small


def _n(x) -> str:
    return f"{x:,}" if isinstance(x, int) else "–"


def render_focus(res: Mapping, name: str, actions: Sequence[Mapping]) -> list[str]:
    st = (res.get("datasets") or {}).get(name)
    if st is None:
        return []
    out = [f"## Focus: `{name}`", ""]
    rk = st["record_key_dups"]
    ds = st.get("dup_structure") or {}
    hist = ", ".join(f"{k} copies: {v:,} keys" for k, v in (ds.get("copies_per_key") or {}).items())
    out.append(f"- **Within the dataset:** {rk['duplicate_rows']:,} of {st['rows']:,} rows ({_pct(rk['rate'])}) repeat a "
               f"record already in the dataset (same image bytes, same question, same answer). "
               f"{ds.get('keys_with_copies', 0):,} records have copies ({hist or 'n/a'}); "
               f"{ds.get('extra_copies_in_the_same_file', 0):,} of {ds.get('extra_copies', 0):,} extra copies "
               f"({_pct(ds.get('same_file_rate', 0.0))}) sit in the same source shard as the first copy.")
    within = [a for a in actions if a["level"].startswith("within") and a["a"] == name]
    if within:
        a = within[0]
        out.append(f"  **Proposed:** keep the first occurrence, drop {a['rows_to_drop']:,} rows ({a['applicability']}). "
                   f"Status: {a['status']}.")
    u = (res.get("near_same_question_union") or {}).get(name)
    if u:
        by = ", ".join(f"`{k}` {v:,}" for k, v in sorted(u.get("rows_by_a", {}).items(), key=lambda kv: -kv[1]) if v)
        out.append(f"- **Same examples as other datasets:** {u['rows']:,} of {u['rows_total']:,} rows "
                   f"({u['distinct_records']:,} of the {u['distinct_records_total']:,} distinct records) ask the same "
                   f"question as a row of another dataset on a near-identical (re-encoded or resized) image. Rows per "
                   f"dataset (overlapping): {by}. The images are hash-level near duplicates (dHash16 <= {DHASH_T}, "
                   f"pHash <= {PHASH_T}), not pixel-verified.")
        tw = u.get("eval_twins") or {}
        if tw:
            out.append(f"  Of these, {tw['rows']:,} rows ({tw['distinct_records']:,} distinct records) repeat an example of an "
                       f"eval-twin dataset ({', '.join(f'`{x}`' for x in tw.get('datasets', []))}): proposed drop from "
                       f"`{name}` (keep the twin).")
            others = [a for a in actions if a.get("level", "").startswith("same question") and a["b"] == name
                      and a.get("drop_from") and a["drop_from"] != name]
            for a in others:
                out.append(f"  For `{a['a']}` the rule ({a['rule'].split(' (')[0]}) keeps `{name}` and proposes dropping "
                           f"{a['rows_to_drop']:,} rows from `{a['a']}` instead; the alternative is to drop the "
                           f"{(u.get('rows_by_a') or {}).get(a['a'], 0):,} matching rows from `{name}`.")
        if within and tw:
            left = u["distinct_records_total"] - tw["distinct_records"]
            out.append(f"  With the within-dataset drop and the eval-twin drops applied, `{name}` would keep {left:,} of "
                       f"{u['rows_total']:,} rows"
                       + (f" ({u['distinct_records_total'] - u['distinct_records']:,} if the other datasets' matches were "
                          f"dropped from `{name}` too)." if u["distinct_records"] != tw["distinct_records"] else "."))
    rows = focus_rows(res, name)
    strong = [r for r in rows if any(k in r for k in ("pair", "undirected_pair", "query", "image", "near"))]
    text_only = [r for r in rows if r not in strong and not r["other"].startswith("enrich:")][:8]
    rows = strong + text_only
    by_pair = {}
    for a in actions:
        if a.get("drop_from") and name in (a["a"], a["b"]) and a["a"] != a["b"]:
            other = a["b"] if a["a"] == name else a["a"]
            by_pair.setdefault(other, []).append(a)
    out += ["", f"Overlap of `{name}` with every other dataset (distinct keys shared; % of this / % of the other):", "",
            "| other dataset | exact records (same direction) | reversed pairs | same image + question | shared images | "
            "shared texts | near-dup query images | proposed |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        def cell(level):
            v = r.get(level)
            return "–" if not v else f"{v['count']:,} ({_pct(v['frac_this'])} / {_pct(v['frac_other'])})"
        nr = r.get("near")
        near = "–" if not nr else f"{nr['a_with_near']:,} of A (`{nr['a']}`, {_pct(nr['a_frac'])})"
        if nr and nr.get("same_question"):
            near += f"; same question: {nr['same_question']['b_rows_matched']:,} rows of `{nr['b']}`"
        props = by_pair.get(r["other"]) or []
        if props:
            prop = "; ".join(f"{a['level'].split(' ')[0]}: keep `{a['keep']}`, drop {a['rows_to_drop']:,} from "
                             f"`{a['drop_from']}` ({a['rule'].split(';')[0]}) — {a['status']}" for a in props)
        elif r.get("pair") or r.get("query"):
            prop = "keep both (both are eval twins or no drop rule applies)"
        else:
            prop = "keep both: image- or text-only overlap (different supervision), reported only"
        out.append(f"| `{r['other']}` | {cell('pair')} | {cell('undirected_pair')} | {cell('query')} | {cell('image')} | "
                   f"{cell('text')} | {near} | {prop} |")
    out.append("")
    return out


def render_report(res: Mapping, specs: Mapping, actions: Sequence[Mapping], *, extra: Mapping | None = None) -> str:
    extra = extra or {}
    L_ = []
    A = L_.append
    tree_src = res.get("rewritten_source") == "tree"
    A("# Train↔train dedup audit (data-curation milestone M3)")
    A("")
    if tree_src:
        rebuilt = sorted(n for n, st in res["datasets"].items() if st.get("build_id", L.BUILD_ID) != L.BUILD_ID)
        A(f"Generated {res.get('generated')} by `src/openembed/datasets_tree/dedup_analysis.py` ({res.get('seconds')} s) "
          f"over what training reads: the hash lines of the built tree shards `$B/datasets/_hashes/<dataset_id>/` "
          f"(rewritten datasets at their current build after contamination removal, within-dataset dedup and the DocBank "
          f"drop; perceptual hashes for every image dataset{'; rebuilds read at ' + ', '.join(f'`{n}`' for n in rebuilt) + ' v2' if rebuilt else ''}), "
          f"the in_place / relocated hash lines (rows flagged by the contamination blocklist excluded) and the enrich "
          f"shared lines. Caption pools are out of scope.")
    else:
        A(f"Generated {res.get('generated')} by `src/openembed/datasets_tree/dedup_analysis.py` "
          f"({res.get('seconds')} s). Hash lines: `$B/datasets/_hashes/` (in_place, relocated, enrich shared) and the "
          f"build's source-aligned lines `$B/v2data/datasets_tree/v1/src_hashes/` (rewritten datasets, rows removed "
          f"for contamination excluded). Caption pools are out of scope.")
    A("")
    for k, v in (extra.get("preamble") or {}).items():
        A(f"- **{k}:** {v}")
    if extra.get("preamble"):
        A("")
    decisions = [a for a in actions if a.get("decision")]
    material, small = split_material(decisions)
    app = extra.get("applied") or {}
    done = [a for a in decisions if a.get("applied")]
    if app:
        rows_done = sum(int((a.get("applied") or {}).get("rows_dropped") or 0) for a in decisions)
        removed = int((app.get("totals") or {}).get("rows_dropped") or rows_done)
        A("## Decisions — APPLIED")
        A("")
        A(f"User decision {app.get('decided_on', '')}: apply the action table as recommended. "
          f"**{len(done)} of {len(decisions)} items applied**, {removed:,} rows removed from the mix "
          f"({rows_done:,} counted per item below: a row that matches two decisions is counted under the first one, "
          f"and a few rows were already absent from the previous build), "
          f"{len(decisions) - len(done)} items not applied. Rule for records present in two datasets: keep the eval-twin "
          "dataset; else the one with richer explicit negatives (registry k); else the smaller dataset. Within a "
          "dataset: keep the first occurrence. How each item is applied: **rewrite** = the dropped dataset was rebuilt "
          "inside the tree as a new build (`vN/`, the previous build untouched and superseded); **skip list** = a "
          "read-time skip list under `<dataset>/removed/dedup_skip/` (physical shard URI + ordinal + record checksum) "
          "that `streams.DatasetStream` honours, the original shards untouched. "
          + (app.get("note") or "No original object was modified or deleted."))
        A("")
        if app.get("verification"):
            v = app["verification"]
            A(f"Near-duplicate items were pixel-verified first ({v}).")
            A("")
    else:
        A("## Decisions needed (nothing below is applied)")
        A("")
        A("Proposed rule for records present in two datasets: keep the eval-twin dataset; else the one with richer explicit "
          "negatives (registry k); else the smaller dataset. Within a dataset: keep the first occurrence. "
          f"**{len(decisions)} items need the user's decision** ({len(material)} material, listed by rows; {len(small)} "
          f"small ones, {sum(a['rows_to_drop'] for a in small):,} rows in total, are in the full table at the end). "
          "No cross-dataset or read-time drop is applied until then (DocBank excepted, per the brief).")
        A("")
    head = "applied" if app else "how it would be applied"
    A(f"| # | level | A | B | count | % of A | % of B | keep | drop from | rows | % of the dropped dataset | rule | {head} |")
    A("|---:|---|---|---|---:|---:|---:|---|---|---:|---:|---|---|")
    for i, r in enumerate(material, 1):
        num = r.get("item", i) if app else i
        A(f"| {num} | {r['level']} | `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'] or 0)} | "
          f"{_pct(r['frac_b'] or 0)} | {r.get('keep') or '–'} | "
          f"{('`' + r['drop_from'] + '`') if r.get('drop_from') else '–'} | {r.get('rows_to_drop', 0):,} | "
          f"{_pct(drop_fraction(r))} | {r.get('rule', '')} | "
          f"{r.get('status', '') if app else r.get('applicability', '–')} |")
    if small:
        sdone = sum(1 for a in small if a.get("applied"))
        A(f"| – | {len(small)} small items | – | – | – | – | – | – | " + ", ".join(sorted({f"`{a['drop_from']}`" for a in small}))
          + f" | {sum(a['rows_to_drop'] for a in small):,} | < 1% each | same rules | "
          + (f"{sdone} applied, {len(small) - sdone} not; see the full action table |" if app
             else "see the full action table |"))
    if not decisions:
        A("| – | – | – | – | 0 | – | – | – | – | 0 | – | – | – |")
    A("")
    if app and app.get("per_dataset"):
        A("Final row counts of the datasets the decisions touch:")
        A("")
        A("| dataset | how | items | rows before | rows dropped | rows after |")
        A("|---|---|---|---:|---:|---:|")
        for d, v in sorted(app["per_dataset"].items(), key=lambda kv: -int(kv[1].get("rows_dropped") or 0)):
            A(f"| `{d}` | {v.get('how', '')} | {', '.join(str(x) for x in v.get('items', []))} | "
              f"{int(v.get('rows_before') or 0):,} | {int(v.get('rows_dropped') or 0):,} | "
              f"{int(v.get('rows_after') or 0):,} |")
        t = app.get("totals") or {}
        if t:
            A(f"| **total ({len(app['per_dataset'])})** | | | {int(t.get('rows_before') or 0):,} | "
              f"{int(t.get('rows_dropped') or 0):,} | {int(t.get('rows_after') or 0):,} |")
        A("")
    for name in FOCUS_DATASETS:
        L_.extend(render_focus(res, name, actions))
    A("## Definitions")
    A("")
    A("- **Exact duplicate record across datasets** = same modality direction + same query content + same target "
      "content (image sha256, `normalize_text` of texts); the dataset id is excluded (`record_key` includes it).")
    A("- **Same query** = same query image (sha256) + same normalized query text, whatever the target (answer phrasing).")
    A("- **Reversed pair** = the same two sides in the other direction (an i>t row and a t>i row of one pair).")
    A("- **Image / text overlap** = distinct images (sha256) / normalized texts present in both datasets.")
    A(f"- **Near duplicate (hash level)** = dHash16 Hamming ≤ {DHASH_T} and pHash Hamming ≤ {PHASH_T}, exact sha256 "
      f"excluded, both images non-flat (32×32 std ≥ {MIN_STD}); 13-band multi-index search; not pixel-verified.")
    A("")
    build = extra.get("build_removals") or {}
    if build:
        A("## Removed at build (rewritten datasets, current builds)")
        A("")
        A("Exact counts from each dataset's `card.json` (`cleaning.removed`); every removed row is logged under the "
          "build's `removed/`. Duplicates within = rows collapsed onto an identical `record_key` (their negatives merged "
          "into the kept row); invalid = raw records the adapter rejects.")
        A("")
        A("| dataset | build | adapter rows | contamination | duplicates within | rate | cross-dataset | invalid raw | tree rows |")
        A("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        tot = collections.Counter()
        for d, b in sorted(build.items()):
            A(f"| `{d}` | {b.get('build_id', 'v1')} | {b['adapter_rows']:,} | {b['contamination']:,} | "
              f"{b['duplicates_within']:,} | {_pct(b['duplicates_within'] / max(1, b['adapter_rows']))} | "
              f"{b['cross_dataset']:,} | {b['invalid']:,} | {b['rows']:,} |")
            tot.update({k: v for k, v in b.items() if isinstance(v, int)})
        A(f"| **total ({len(build)})** | | {tot['adapter_rows']:,} | {tot['contamination']:,} | "
          f"{tot['duplicates_within']:,} | {_pct(tot['duplicates_within'] / max(1, tot['adapter_rows']))} | "
          f"{tot['cross_dataset']:,} | {tot['invalid']:,} | {tot['rows']:,} |")
        A("")
    A("## Within-dataset exact duplicates" + (" (in the tree as read)" if tree_src else ""))
    A("")
    A("| dataset | mode | rows | record_key dups | rate | content-pair dups | rate | copies per key | extra copies in the same shard | action |")
    A("|---|---|---:|---:|---:|---:|---:|---|---:|---|")
    for d, st in sorted(res["datasets"].items()):
        rk, pk = st["record_key_dups"], st["pair_key_dups"]
        if not rk["duplicate_rows"] and not pk["duplicate_rows"]:
            continue
        mode = L.mode_for(d)
        if mode == "rewritten" and tree_src:
            act = ("UNEXPECTED: the build collapses record_key duplicates" if rk["duplicate_rows"] else
                   "kept: byte-distinct records equal after normalize_text")
        elif mode == "rewritten":
            act = "removed at build (merged negatives)"
        else:
            act = "proposed: read-time drop (pending USER decision)"
        ds = st.get("dup_structure") or {}
        hist = ", ".join(f"{k}x {v:,}" for k, v in (ds.get("copies_per_key") or {}).items()) or "–"
        same = f"{ds['extra_copies_in_the_same_file']:,} ({_pct(ds['same_file_rate'])})" if ds else "–"
        A(f"| `{d}` | {mode} | {st['rows']:,} | {rk['duplicate_rows']:,} | {_pct(rk['rate'])} | "
          f"{pk['duplicate_rows']:,} | {_pct(pk['rate'])} | {hist} | {same} | {act} |")
    for code, st in sorted((res.get("enrich") or {}).get("families", {}).items()):
        rk = st["record_key_dups"]
        if rk["duplicate_rows"]:
            A(f"| `enrich:{code}` | in_place | {st['rows']:,} | {rk['duplicate_rows']:,} | {_pct(rk['rate'])} | – | – | "
              f"– | – | proposed: read-time drop (pending USER decision) |")
    clean = [d for d, st in res["datasets"].items()
             if not st["record_key_dups"]["duplicate_rows"] and not st["pair_key_dups"]["duplicate_rows"]]
    A("")
    A(f"No exact duplicates in {len(clean)} datasets: " + ", ".join(f"`{d}`" for d in sorted(clean)) + ".")
    if res.get("enrich"):
        e = res["enrich"]
        A("")
        A(f"enrich corpus: {e['images']:,} physical records, {e['distinct_images']:,} distinct image sha256 "
          f"({e['image_dups']['duplicate_rows']:,} repeated images, {_pct(e['image_dups']['rate'])}); "
          f"{e.get('images_shared_with_other_datasets', 0):,} images also appear in another dataset.")
    A("")
    A("## Cross-dataset exact duplicate records (same direction)")
    A("")
    A("| A | B | records | % of A | % of B |")
    A("|---|---|---:|---:|---:|")
    for r in res["overlap"].get("pair", [])[:60]:
        A(f"| `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'])} | {_pct(r['frac_b'])} |")
    if not res["overlap"].get("pair"):
        A("| – | – | 0 | – | – |")
    A("")
    A("## Same query across datasets (same image + same question; top 40)")
    A("")
    A("| A | B | queries | % of A queries | % of B queries |")
    A("|---|---|---:|---:|---:|")
    for r in res["overlap"].get("query", [])[:40]:
        A(f"| `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'])} | {_pct(r['frac_b'])} |")
    if not res["overlap"].get("query"):
        A("| – | – | 0 | – | – |")
    A("")
    A("## Reversed-direction pairs")
    A("")
    A("| A | B | pairs | % of A | % of B |")
    A("|---|---|---:|---:|---:|")
    pk_pairs = {(x["a"], x["b"]) for x in res["overlap"].get("pair", [])}
    rev = [r for r in res["overlap"].get("undirected_pair", []) if (r["a"], r["b"]) not in pk_pairs]
    for r in rev[:40]:
        A(f"| `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'])} | {_pct(r['frac_b'])} |")
    A("")
    A("## Image overlap (distinct images in both datasets; top 60)")
    A("")
    A("| A | B | images | % of A images | % of B images |")
    A("|---|---|---:|---:|---:|")
    for r in res["overlap"].get("image", [])[:60]:
        A(f"| `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'])} | {_pct(r['frac_b'])} |")
    A("")
    A("## Text overlap (distinct normalized texts in both datasets; top 40)")
    A("")
    A("Generic VQA questions (\"what color is the car?\") make text overlap large between VQA sets without any "
      "shared image; it is reported, never acted on.")
    A("")
    A("| A | B | texts | % of A | % of B |")
    A("|---|---|---:|---:|---:|")
    for r in res["overlap"].get("text", [])[:40]:
        A(f"| `{r['a']}` | `{r['b']}` | {r['count']:,} | {_pct(r['frac_a'])} | {_pct(r['frac_b'])} |")
    A("")
    A("## Near duplicates for the suspected pairs")
    A("")
    A("Sides: q = query image, t = target image (enrich: every image). A sets above "
      f"{NEAR_MAX_A:,} distinct images are sampled by sha256 (A indexed); % of A is then the sampled estimate and "
      "B with a near dup counts partners of the sampled A images only. Reported only (not pixel-verified).")
    A("")
    A("| A | B | side | A images | A indexed | B images | exact sha in both | A with a near dup | % of A | "
      "B with a near dup | B rows asking the same question (of B rows) | skipped band lookups |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for r in res.get("near", []):
        if "a_images" not in r:
            A(f"| `{r['a']}` | `{r['b']}` | {r['side']} | – | – | – | – | {r.get('status', '')} | – | – | – | – |")
            continue
        sq = r.get("same_question")
        sq_s = "–" if not sq else f"{sq['b_rows_matched']:,} of {sq['b_rows']:,} ({sq['a_queries_matched']:,} A queries)"
        A(f"| `{r['a']}` | `{r['b']}` | {r['side']} | {r['a_images']:,} | {r.get('a_indexed', r['a_images']):,} | "
          f"{r['b_images']:,} | {r.get('exact_sha_in_perceptual_sets') or 0:,} | {r['a_with_near']:,} | "
          f"{_pct(r['a_frac'])} | {r['b_with_near']:,} | {sq_s} | {r['skipped_band_lookups']:,} |")
    for k, v in (extra.get("sections") or {}).items():
        A("")
        A(f"## {k}")
        A("")
        A(v)
    A("")
    A("## Full action table (decision items and report-only findings)")
    A("")
    A("| # | A | B | level | count | keep | drop from | rows | rule | applicability | status |")
    A("|---:|---|---|---|---:|---|---|---:|---|---|---|")
    for i, r in enumerate(actions, 1):
        A(f"| {i} | `{r['a']}` | `{r['b']}` | {r['level']} | {r['count']:,} | {r.get('keep') or '–'} | "
          f"{('`' + r['drop_from'] + '`') if r.get('drop_from') else '–'} | {r.get('rows_to_drop', 0):,} | "
          f"{r.get('rule', '')} | {r.get('applicability', '–')} | {r.get('status', '')} |")
    A("")
    return "\n".join(L_)


if __name__ == "__main__":
    sys.exit(main())
