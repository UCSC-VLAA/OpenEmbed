"""Apply the approved train<->train dedup action table (2026-09-15).

No original object is modified or deleted:

* **rewritten datasets** get a NEW tree build whose cross-dataset drop decision file names the rows to remove
  (``$B/v2data/datasets_tree/<build_id>/cross_drop/<slug>.json``, applied and logged by ``build.py``); ext/llavanext_vqa
  is rewritten into the tree (in_place -> rewritten), its exact second copies collapse at build;
* **in-place datasets** get a read-time skip list ``<dataset dir>/removed/dedup_skip/{_summary.json, skip.jsonl.gz}``:
  physical shard URI + ordinal + record checksum -> skipped adapter rows, applied by ``streams.DatasetStream`` through
  the card-aware gate (``gate.SkipAwareBlocklist``).

Commands (state under ``$B/v2data/datasets_tree/v1/dedup_apply/``)::

    extract     near-duplicate items (same question on a near-identical image): matched (image, question) keys and
                >= 300 sampled row pairs per item
    verify      pixel verification of the sampled pairs: contamination ``pixel_verify`` at 128 px (blurred diff +
                correlation, crop alignment) and normalized-question equality; an item passes at >= 95% confirmed
    decisions   cross_drop decision files of the rewritten datasets, from the VERIFIED near items only
    skiplists   read-time skip lists of the in-place datasets (exact items), every listed record read back:
                payload checksum + re-adaptation (row count and record_key of every skipped row)
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
from typing import Mapping, Sequence

import numpy as np

from openembed import adapters as A
from openembed import records as R
from openembed import streams as S
from openembed.datasets_tree import build as BD
from openembed.datasets_tree import cards as C
from openembed.datasets_tree import dedup_analysis as DA
from openembed.datasets_tree import gate as GT
from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import hashes as H
from openembed.datasets_tree import layout as L

APPLY_ROOT = f"{L.build_dir()}/dedup_apply"
VERIFY_MIN_RATE = 0.95
SAMPLES_PER_ITEM = 400
DECIDED_BY = ("user decision 2026-09-15 (relayed by the coordinator): apply the dedup action table as recommended; "
              "near-duplicate items only after pixel verification")
NEAR_LEVEL = "same question on a near-identical image"
REBUILD_ID = "v2"
ENRICH_CODES = {"enrich/cap_web": "cw", "enrich/cap_dense": "cd", "enrich/ret": "rt", "enrich/qa_attribute": "qa_attribute",
                "enrich/qa_spatial": "qa_spatial", "enrich/qa_object": "qa_object", "enrich/qa_ocr": "qa_ocr",
                "enrich/qa_count": "qa_count", "enrich/qa_state": "qa_state", "enrich/qa_misc": "qa_misc"}


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def load_actions(uri: str) -> list[dict]:
    data = G.read_bytes(uri) if G.is_gs(uri) else open(uri, "rb").read()
    acts = json.loads(data)
    for i, a in enumerate(acts, 1):
        a.setdefault("item", i)
    return acts


def near_items(actions: Sequence[Mapping]) -> list[dict]:
    return [dict(a) for a in actions if a.get("decision") and a["level"].startswith(NEAR_LEVEL)]


def _ctx(snapshot: str, local_dir: str):
    specs, inst, _ = BD.load_snapshot(BD.local_copy(snapshot, local_dir))
    return specs, inst


# ============================================================================ extract (near items)
def near_triples(a: Mapping, b: Mapping, sha_pairs: np.ndarray) -> set[tuple[int, int, int]]:
    """(image of A, image of B, question) for every near-duplicate (or identical) image pair asked the same question."""
    qa, _ = DA._queries_by_image(a)
    qb, _ = DA._queries_by_image(b)
    img_pairs = {(int(x), int(y)) for x, y in np.asarray(sha_pairs).reshape(-1, 2).tolist()}
    img_pairs |= {(x, x) for x in set(qa) & set(qb)}
    out = set()
    for ia, ib in img_pairs:
        for q in qa.get(ia, set()) & qb.get(ib, set()):
            out.add((ia, ib, int(q)))
    return out


def _first_rows(ds: Mapping, keys: set[tuple[int, int]]) -> dict[tuple[int, int], int]:
    qi, qt = ds["qi"], ds["qt"]
    out = {}
    for i in range(len(qi)):
        k = (int(qi[i]), int(qt[i]))
        if k in keys and k not in out:
            out[k] = i
    return out


def _location(ds: Mapping, i: int, name: str, tree_dir: str | None) -> dict:
    fi = int(ds["file_of_row"][i])
    loc = {"dataset": name, "rk": int(ds["rk"][i]), "o": int(ds["o"][i]), "r": int(ds["r"][i]),
           "off": int(ds["off"][i]), "len": int(ds["len"][i])}
    if loc["off"] >= 0:
        loc["shard_uri"] = ds["files"][fi]
    else:                                           # tree hash line: <hashes dir>/<shard>.jsonl.gz
        name_ = ds["hash_files"][fi].rsplit("/", 1)[-1][: -len(".jsonl.gz")]
        loc["shard_uri"] = f"{L.shards_dir(tree_dir)}/{name_}"
    return loc


def _mix(*xs: int) -> int:
    return R.content_key(b"sample", *(str(int(x)).encode() for x in xs))


def extract(args) -> dict:
    actions = load_actions(args.actions)
    items = near_items(actions)
    specs, _ = _ctx(args.registry_snapshot, args.local_dir)
    names = sorted({x for it in items for x in (it["a"], it["b"])})
    builds, tree_dirs = {}, {}
    for n in names:
        cur = BD.current_build(n, specs[n].category, args.tree_root)
        builds[n] = (cur or {}).get("build_id") or L.BUILD_ID
        tree_dirs[n] = L.build_tree_dir(L.dataset_dir(n, specs[n].category, args.tree_root), builds[n]) if cur else None
    t0 = time.time()
    with cf.ProcessPoolExecutor(max_workers=args.procs, mp_context=mp.get_context("fork")) as pool:
        data = {n: DA.load_dataset(n, "tree", build_root=args.build_root, tree_root=args.tree_root, pool=pool,
                                   log=_log, build_id=builds[n], with_loc=True) for n in names}
    _log(f"[extract] loaded {len(data)} datasets in {time.time() - t0:.0f}s")
    out = {"generated": C.now_iso(), "builds": builds, "items": []}
    for it in items:
        a, b = data[it["a"]], data[it["b"]]
        pa, pb = DA.perceptual_side(a, 0), DA.perceptual_side(b, 0)
        r = DA.near_duplicates(pa, pb, threads=args.threads, max_a=10 ** 12, return_sha_pairs=True)
        triples = near_triples(a, b, r.pop("sha_pairs"))
        near = sorted(t for t in triples if t[0] != t[1])
        exact = sorted(t for t in triples if t[0] == t[1])
        drop_b = it["drop_from"] == it["b"]
        drop_pairs = sorted({(t[1], t[2]) if drop_b else (t[0], t[2]) for t in triples})
        dd = b if drop_b else a
        dk = set(map(tuple, drop_pairs))
        drop_rows = int(sum(1 for i in range(len(dd["qi"])) if (int(dd["qi"][i]), int(dd["qt"][i])) in dk))
        pick = sorted(near, key=lambda t: _mix(*t))[:args.samples]
        amap = _first_rows(a, {(t[0], t[2]) for t in pick})
        bmap = _first_rows(b, {(t[1], t[2]) for t in pick})
        samples = [{"ia": t[0], "ib": t[1], "q": t[2],
                    "a": _location(a, amap[(t[0], t[2])], it["a"], tree_dirs[it["a"]]),
                    "b": _location(b, bmap[(t[1], t[2])], it["b"], tree_dirs[it["b"]])} for t in pick]
        rec = {k: it.get(k) for k in ("item", "a", "b", "keep", "drop_from", "rule", "level", "rows_to_drop")}
        rec.update(near_search={k: v for k, v in r.items() if k != "examples"}, triples=len(triples),
                   near_triples=len(near), exact_image_triples=len(exact), drop_pairs=[list(x) for x in drop_pairs],
                   drop_rows=drop_rows, samples=samples)
        out["items"].append(rec)
        _log(f"[extract] item {it['item']} {it['a']} vs {it['b']}: {len(triples)} matches ({len(near)} near, "
             f"{len(exact)} identical images), drop {drop_rows} rows of {it['drop_from']} "
             f"(action table {it.get('rows_to_drop')}), {len(samples)} samples")
    G.write_bytes(args.out, gzip.compress(json.dumps(out).encode(), mtime=0), overwrite=True)
    _log(f"[extract] wrote {args.out}")
    return out


# ============================================================================ verify
class _Fetcher:
    """RecordV2 of a sampled row: in-place rows by ranged read + adaptation; tree rows through the build index of
    the dataset's current build (the ORIGINAL raw record re-adapted, exactly what the gate compares with)."""

    def __init__(self, snapshot: str, local_dir: str, tree_root: str):
        self.specs, self.inst = _ctx(snapshot, local_dir)
        self.tree_root = tree_root
        self.local_dir = local_dir
        self._filters: dict[str, dict] = {}
        self._index: dict[str, tuple[dict, dict]] = {}

    def filters(self, name: str, uri: str) -> dict:
        got = self._filters.get(name)
        if got is None:
            got = {s.uri: dict(s.filters) for s in S.resolve_dataset_shards(self.specs[name], BD._Lister())}
            self._filters[name] = got
        return got.get(uri, {})

    def prepare_tree(self, name: str, rks: set[int]) -> None:
        cur = BD.current_build(name, self.specs[name].category, self.tree_root)
        root = os.path.dirname(os.path.dirname(cur["gate_report"]))
        plan = G.read_json(BD.build_paths(name, self.specs[name].category, tree_root=self.tree_root, build_root=root,
                                          build_id=cur["build_id"])["plan"])
        occ = {}

        def one(j):
            idx = BD._read_json_gz(f"{plan['paths']['index']}/s{j:05d}.json.gz")
            return [(rk, (j, o, r, off, ln, ph)) for o, r, off, ln, ph, rk in idx["rows"] if rk in rks]

        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            for part in ex.map(one, range(len(plan["sources"]))):
                for rk, o in part:
                    occ.setdefault(rk, o)
        self._index[name] = (plan, occ)

    def record(self, loc: Mapping) -> R.RecordV2:
        name = loc["dataset"]
        if loc["off"] >= 0:
            payload = G.read_range(loc["shard_uri"], loc["off"] + 12, loc["len"])
            ctx = A.AdapterContext().at(loc["shard_uri"], loc["o"], self.filters(name, loc["shard_uri"]))
            rows = list(A.adapt(self.specs[name], payload, instructions=self.inst, ctx=ctx))
            rec = rows[loc["r"]]
        else:
            plan, occ = self._index[name]
            rec = BD.reference_record(plan, self.specs[name], self.inst, [occ[loc["rk"]]])
        if int(rec.record_key) != int(loc["rk"]):
            raise RuntimeError(f"{name}: fetched record_key {rec.record_key} != {loc['rk']} at {loc}")
        return rec


def _verify_pair(fetcher: _Fetcher, sample: Mapping) -> dict:
    from openembed.contamination import hashing as HS
    out = {"ia": sample["ia"], "ib": sample["ib"]}
    try:
        ra, rb = fetcher.record(sample["a"]), fetcher.record(sample["b"])
        ga, gb = HS.decode_gray_hr(ra.query_image), HS.decode_gray_hr(rb.query_image)
        ok, frac, corr, how = HS.pixel_verify(ga, gb)
        same_q = R.normalize_text(ra.query_text) == R.normalize_text(rb.query_text)
        out.update(pixel_ok=bool(ok), frac=round(float(frac), 5), corr=round(float(corr), 5), how=how,
                   question_ok=bool(same_q), confirmed=bool(ok and same_q))
        if not out["confirmed"]:
            out.update(question_a=ra.query_text[:160], question_b=rb.query_text[:160],
                       a=sample["a"], b=sample["b"])
    except Exception as e:  # noqa: BLE001 - counted as not confirmed, reported
        out.update(pixel_ok=False, question_ok=False, confirmed=False, error=f"{type(e).__name__}: {e}"[:300],
                   a=sample["a"], b=sample["b"])
    return out


def verify(args) -> dict:
    near = json.loads(gzip.decompress(G.read_bytes(args.near)))
    fetcher = _Fetcher(args.registry_snapshot, args.local_dir, args.tree_root)
    tree_rks = collections.defaultdict(set)
    for it in near["items"]:
        for smp in it["samples"]:
            for side in ("a", "b"):
                if smp[side]["off"] < 0:
                    tree_rks[smp[side]["dataset"]].add(int(smp[side]["rk"]))
    for name, rks in sorted(tree_rks.items()):
        fetcher.prepare_tree(name, rks)
        _log(f"[verify] {name}: index entries for {len(fetcher._index[name][1])} of {len(rks)} sampled rows")
    res = {"generated": C.now_iso(), "min_rate": VERIFY_MIN_RATE, "near": args.near, "items": []}
    for it in near["items"]:
        with cf.ThreadPoolExecutor(max_workers=args.threads) as ex:
            pairs = list(ex.map(lambda smp: _verify_pair(fetcher, smp), it["samples"]))
        n = len(pairs)
        conf = sum(p["confirmed"] for p in pairs)
        rate = conf / n if n else 0.0
        entry = {k: it[k] for k in ("item", "a", "b", "keep", "drop_from", "drop_rows", "triples", "near_triples",
                                    "exact_image_triples")}
        entry.update(sampled=n, pixel_ok=sum(p["pixel_ok"] for p in pairs),
                     question_ok=sum(p["question_ok"] for p in pairs), confirmed=conf, rate=round(rate, 4),
                     passed=bool(n and rate >= VERIFY_MIN_RATE),
                     corr_p5=round(float(np.percentile([p.get("corr", 0.0) for p in pairs], 5)), 4) if n else None,
                     frac_p95=round(float(np.percentile([p.get("frac", 1.0) for p in pairs], 95)), 4) if n else None,
                     how=dict(collections.Counter(p.get("how", "error") for p in pairs)),
                     not_confirmed=[p for p in pairs if not p["confirmed"]][:12])
        res["items"].append(entry)
        _log(f"[verify] item {it['item']} {it['a']} vs {it['b']}: {conf}/{n} confirmed ({100 * rate:.1f}%; pixel "
             f"{entry['pixel_ok']}, question {entry['question_ok']}) -> {'PASS' if entry['passed'] else 'FAIL'}")
    G.write_json(args.out, res, overwrite=True)
    _log(f"[verify] wrote {args.out}")
    return res


# ============================================================================ decisions (rewritten datasets)
def decisions(args) -> dict:
    near = json.loads(gzip.decompress(G.read_bytes(args.near)))
    ver = {it["item"]: it for it in G.read_json(args.verify)["items"]}
    specs, _ = _ctx(args.registry_snapshot, args.local_dir)
    by_drop: dict[str, list] = collections.defaultdict(list)
    report = {"applied": [], "rejected": []}
    for it in near["items"]:
        v = ver.get(it["item"])
        if not v or not v["passed"]:
            report["rejected"].append({"item": it["item"], "a": it["a"], "b": it["b"], "verification": v})
            continue
        by_drop[it["drop_from"]].append({
            "item": it["item"], "keep_dataset": it["keep"], "rule": it["rule"], "level": it["level"],
            "decided_by": DECIDED_BY, "rows_matched": it["drop_rows"],
            "verification": {k: v[k] for k in ("sampled", "confirmed", "rate", "pixel_ok", "question_ok")},
            "query_pairs": it["drop_pairs"]})
    for name, decs in sorted(by_drop.items()):
        if L.mode_for(name) != "rewritten":
            raise SystemExit(f"{name}: near-duplicate drops are only applied to rewritten datasets")
        slug = L.slug(name)
        uri = f"{L.build_dir(REBUILD_ID)}/cross_drop/{slug}.json"
        body = json.dumps({"dataset_id": name, "decisions": sorted(decs, key=lambda d: d["item"])}, sort_keys=True)
        old = G.read_text(uri)
        if old is None:
            G.write_text(uri, body)
        elif old != body:
            raise SystemExit(f"{uri} exists with different content")
        report["applied"].append({"dataset": name, "decision_file": uri, "items": [d["item"] for d in decs],
                                  "rows_matched": sum(d["rows_matched"] for d in decs)})
        _log(f"[decisions] {name}: items {[d['item'] for d in decs]} -> {uri}")
    G.write_json(f"{APPLY_ROOT}/decisions.json", report, overwrite=True)
    return report


# ============================================================================ skip lists (in-place datasets)
def skip_plan(actions: Sequence[Mapping]) -> dict[str, dict]:
    """{in-place dataset: {"within": item | None, "cross": [{item, keep, match}]}} from the decision items."""
    plan: dict[str, dict] = collections.defaultdict(lambda: {"within": None, "cross": []})
    for a in actions:
        if not a.get("decision"):
            continue
        d = a["drop_from"]
        if d == "enrich/*":
            for fam in ENRICH_CODES:
                plan[fam]["within"] = a["item"]
            continue
        if L.mode_for(d) != "in_place":
            continue
        if a["level"].startswith("within"):
            plan[d]["within"] = a["item"]
        elif a["level"].startswith("pair"):
            plan[d]["cross"].append({"item": a["item"], "keep": a["keep"], "match": "pair_key"})
        elif a["level"].startswith("query"):
            plan[d]["cross"].append({"item": a["item"], "keep": a["keep"], "match": "query"})
        else:
            raise SystemExit(f"item {a['item']}: level {a['level']!r} cannot be applied to in-place {d}")
    return dict(plan)


def _flag_rows(rk: np.ndarray, cross_masks: Sequence[tuple[dict, np.ndarray]], within_item) -> tuple[np.ndarray, list]:
    """Per row: reason code (0 keep, 1 within, 2+k cross decision k) and the keeper row of within duplicates."""
    n = len(rk)
    reason = np.zeros(n, dtype=np.int16)
    keeper = np.full(n, -1, dtype=np.int64)
    if within_item is not None and n:
        order = np.argsort(rk, kind="stable")
        srt = rk[order]
        first = np.concatenate(([True], srt[1:] != srt[:-1]))
        grp = np.cumsum(first) - 1
        first_idx = order[first]
        dup = order[~first]
        reason[dup] = 1
        keeper[dup] = first_idx[grp[~first]]
    for k, (_, mask) in enumerate(cross_masks):
        hit = mask & (reason == 0)
        reason[hit] = 2 + k
    return reason, keeper


def _check_entry(task: tuple) -> dict:
    """Read one listed record back: checksum + adaptation for every dataset listing it (row count, record_key of
    every skipped row). ``task = (uri, ordinal, offset, length, ((dataset, filters, record_rows, [(row, rk)]), ...))``."""
    from openembed.contamination import blocklist as BL
    uri, o, off, ln, per = task
    specs, inst = _WCTX["specs"], _WCTX["inst"]
    payload = G.read_range(uri, off + 12, ln)
    for name, filters, record_rows, rows in per:
        ctx = A.AdapterContext().at(uri, o, dict(filters))
        recs = list(A.adapt(specs[name], payload, instructions=inst, ctx=ctx))
        if len(recs) != record_rows:
            raise RuntimeError(f"{name} {uri}#{o}: adapter emits {len(recs)} rows, the hash lines say {record_rows}")
        for r, rk in rows:
            if int(recs[r].record_key) != int(rk):
                raise RuntimeError(f"{name} {uri}#{o} row {r}: record_key {recs[r].record_key} != hash line {rk}")
    return {"uri": uri, "o": o, "hash": BL.record_content_hash(payload)}


_WCTX: dict = {}


def _winit(snapshot: str, local_dir: str) -> None:
    specs, inst = _ctx(snapshot, local_dir)
    _WCTX.update(specs=specs, inst=inst)


def write_skip_list(ds_dir: str, dataset_id: str, entries: Sequence[Mapping], *, decisions: Sequence[Mapping],
                    stats: Mapping, hash_source: str = "") -> dict:
    """Write ``<ds_dir>/removed/dedup_skip/{skip.jsonl.gz, _summary.json}`` (write-once; an identical re-run is a
    no-op). ``entries``: ``{shard, ordinal, record_content_hash, rows: [..] | "all", record_rows, skipped: [...]}``."""
    d = f"{ds_dir}/removed/dedup_skip"
    lines = sorted(entries, key=lambda e: (e["shard"], int(e["ordinal"])))
    body = "".join(json.dumps(e, sort_keys=True, separators=(",", ":")) + "\n" for e in lines).encode()
    data = gzip.compress(body, mtime=0)
    sha = hashlib.sha256(data).hexdigest()
    rows_skipped = sum(int(e["record_rows"]) if e["rows"] == "all" else len(e["rows"]) for e in lines)
    by_reason = collections.Counter()
    for e in lines:
        for s in e["skipped"]:
            by_reason[s["reason"]] += 1
    summary = {"version": GT.SKIP_VERSION, "dataset_id": dataset_id, "file": "skip.jsonl.gz", "file_sha256": sha,
               "entries": len(lines), "rows_skipped": rows_skipped,
               "records_fully_skipped": sum(1 for e in lines if e["rows"] == "all"),
               "shards_with_skips": len({e["shard"] for e in lines}), "rows_by_reason": dict(by_reason),
               "decisions": list(decisions), "stats": dict(stats), "hash_source": hash_source,
               "keys": "physical shard URI + ordinal + record_content_hash (contamination blocklist checksum)",
               "applied_by": "streams.DatasetStream via datasets_tree.gate.SkipAwareBlocklist (card cleaning.dedup_skip)",
               "created_at": C.now_iso()}
    f_uri, s_uri = f"{d}/skip.jsonl.gz", f"{d}/_summary.json"
    if G.exists(f_uri):
        if G.describe(f_uri)["crc32c"] != G.crc32c_b64_bytes(data):
            raise RuntimeError(f"{f_uri} exists with different content")
    else:
        G.write_bytes(f_uri, data)
    old = G.read_json(s_uri)
    if old is None:
        G.write_json(s_uri, summary)
    elif old.get("file_sha256") != sha:
        raise RuntimeError(f"{s_uri} exists for another skip list")
    else:
        summary = old
    return {**summary, "summary_uri": s_uri}


def _plain_skip_list(name: str, cfg: Mapping, args, pool, specs, keep_cache: dict | None = None) -> dict:
    ds = DA.load_dataset(name, "tree", build_root=args.build_root, tree_root=args.tree_root, pool=pool, log=_log,
                         with_loc=True)
    n = len(ds["rk"])
    qk = DA.query_keys(ds)
    cross_masks = []
    keep_cache = {} if keep_cache is None else keep_cache
    for c in cfg["cross"]:
        keep = keep_cache.get(c["keep"])
        if keep is None:
            keep = keep_cache[c["keep"]] = DA.load_dataset(c["keep"], "tree", build_root=args.build_root,
                                                           tree_root=args.tree_root, pool=pool, log=_log)
        mask = np.isin(ds["pk"], np.unique(keep["pk"]))
        if c["match"] == "query":
            mask |= (qk != 0) & np.isin(qk, DA.query_set(keep))
        cross_masks.append((c, mask))
    reason, keeper = _flag_rows(ds["rk"], cross_masks, cfg["within"])
    flagged = np.flatnonzero(reason)
    rec_key = ds["file_of_row"].astype(np.int64) * (1 << 32) + ds["o"]
    uk, cnt = np.unique(rec_key, return_counts=True)
    rows_per_rec = dict(zip(uk[np.searchsorted(uk, rec_key[flagged])].tolist(),
                            cnt[np.searchsorted(uk, rec_key[flagged])].tolist()))
    shard_filters = {s.uri: tuple(s.filters) for s in S.resolve_dataset_shards(specs[name], BD._Lister())}
    entries: dict[int, dict] = {}
    for i in flagged.tolist():
        fi = int(ds["file_of_row"][i])
        key = int(rec_key[i])
        uri = ds["files"][fi]
        e = entries.get(key)
        if e is None:
            e = entries[key] = {"shard": uri, "ordinal": int(ds["o"][i]), "off": int(ds["off"][i]),
                                "len": int(ds["len"][i]), "record_rows": rows_per_rec[key], "rows": [], "skipped": []}
        code = int(reason[i])
        s = {"row": int(ds["r"][i]), "record_key": int(ds["rk"][i])}
        if code == 1:
            k = int(keeper[i])
            s.update(reason="within_dataset", item=cfg["within"],
                     keep={"shard": ds["files"][int(ds["file_of_row"][k])], "ordinal": int(ds["o"][k]),
                           "row": int(ds["r"][k])})
        else:
            c = cross_masks[code - 2][0]
            s.update(reason="cross_dataset", item=c["item"], keep={"dataset": c["keep"]}, match=c["match"])
        e["rows"].append(s["row"])
        e["skipped"].append(s)
    tasks = [(e["shard"], e["ordinal"], e["off"], e["len"],
              (name, tuple(shard_filters.get(e["shard"], ())), e["record_rows"],
               tuple((s["row"], s["record_key"]) for s in e["skipped"]))) for e in entries.values()]
    return {"entries": entries, "tasks": tasks, "rows": n, "flagged": int(len(flagged)),
            "by_code": dict(collections.Counter(reason[flagged].tolist()))}


def _finish_entries(entries: Mapping[int, dict], hashes: Mapping[tuple[str, int], int]) -> list[dict]:
    out = []
    for e in entries.values():
        rows = sorted(set(e["rows"]))
        out.append({"shard": e["shard"], "ordinal": e["ordinal"],
                    "record_content_hash": int(hashes[(e["shard"], e["ordinal"])]),
                    "rows": "all" if len(rows) == e["record_rows"] else rows, "record_rows": e["record_rows"],
                    "skipped": sorted(e["skipped"], key=lambda s: s["row"])})
    return out


def _parse_enrich_rows(uri: str, codes: Sequence[str]) -> dict:
    """Enrich physical hash lines -> per record (o, off, len) and per family rows (record idx, row, record_key)."""
    o_, off_, len_ = [], [], []
    fam = {c: ([], [], []) for c in codes}
    n = 0
    for ln in H.decode_lines(G.read_bytes(uri)):
        blocked = set(ln.get("b") or ())
        o_.append(ln["o"])
        off_.append(ln["off"])
        len_.append(ln["len"])
        for code, rows in (ln.get("f") or {}).items():
            if code in blocked or code not in fam:
                continue
            ri, rr, rkk = fam[code]
            for i, rk, _tk, _qt, _tt in rows:
                ri.append(n)
                rr.append(i)
                rkk.append(rk)
        n += 1
    return {"uri": uri, "o": np.asarray(o_, dtype=np.int64), "off": np.asarray(off_, dtype=np.int64),
            "len": np.asarray(len_, dtype=np.int64),
            "fam": {c: (np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int16), np.asarray(k, dtype=np.int64))
                    for c, (a, b, k) in fam.items()}}


def _enrich_skip_lists(names: Sequence[str], cfgs: Mapping[str, dict], args, pool, specs) -> dict[str, dict]:
    codes = [ENRICH_CODES[n] for n in names]
    files = sorted(u for u, _ in G.list_objects(f"{args.tree_root}/{L.HASHES_DIRNAME}/_shared/enrich_train_200Mu/*.jsonl.gz"))
    shard_by_base = {s.uri.rsplit("/", 1)[-1]: s.uri
                     for s in S.resolve_dataset_shards(specs[names[0]], BD._Lister())}
    rec_o, rec_off, rec_len, rec_file = [], [], [], []
    fam_parts = {c: ([], [], []) for c in codes}
    base = 0
    for fi, part in enumerate(pool.map(_parse_enrich_rows, files, [codes] * len(files), chunksize=4)):
        m = len(part["o"])
        rec_o.append(part["o"])
        rec_off.append(part["off"])
        rec_len.append(part["len"])
        rec_file.append(np.full(m, fi, dtype=np.int32))
        for c in codes:
            ri, rr, rk = part["fam"][c]
            fam_parts[c][0].append(ri + base)
            fam_parts[c][1].append(rr)
            fam_parts[c][2].append(rk)
        base += m
        if (fi + 1) % 5000 == 0:
            _log(f"[skiplists] enrich: {fi + 1}/{len(files)} hash files, {base} records")
    rec_o, rec_off, rec_len, rec_file = (np.concatenate(x) for x in (rec_o, rec_off, rec_len, rec_file))
    uris = [shard_by_base[f.rsplit("/", 1)[-1][: -len(".jsonl.gz")]] for f in files]
    out = {}
    for name, code in zip(names, codes):
        ri = np.concatenate(fam_parts[code][0])
        rr = np.concatenate(fam_parts[code][1])
        rk = np.concatenate(fam_parts[code][2])
        del fam_parts[code]
        reason, keeper = _flag_rows(rk, [], cfgs[name]["within"])
        flagged = np.flatnonzero(reason)
        rows_per_rec = np.bincount(ri, minlength=len(rec_o)) if len(flagged) else None
        entries: dict[int, dict] = {}
        for i in flagged.tolist():
            rec = int(ri[i])
            e = entries.get(rec)
            if e is None:
                e = entries[rec] = {"shard": uris[int(rec_file[rec])], "ordinal": int(rec_o[rec]),
                                    "off": int(rec_off[rec]), "len": int(rec_len[rec]),
                                    "record_rows": int(rows_per_rec[rec]), "rows": [], "skipped": []}
            k = int(keeper[i])
            kr = int(ri[k])
            e["rows"].append(int(rr[i]))
            e["skipped"].append({"row": int(rr[i]), "record_key": int(rk[i]), "reason": "within_dataset",
                                 "item": cfgs[name]["within"],
                                 "keep": {"shard": uris[int(rec_file[kr])], "ordinal": int(rec_o[kr]), "row": int(rr[k])}})
        n_rows = int(len(rk))
        out[name] = {"entries": entries, "rows": n_rows, "flagged": int(len(flagged)),
                     "tasks": [(e["shard"], e["ordinal"], e["off"], e["len"],
                                (name, (), e["record_rows"], tuple((s["row"], s["record_key"]) for s in e["skipped"])))
                               for e in entries.values()]}
        del ri, rr, rk, reason, keeper, rows_per_rec
        _log(f"[skiplists] {name}: {n_rows} rows, {len(flagged)} duplicate rows in {len(entries)} records")
    return out


def skiplists(args) -> dict:
    actions = load_actions(args.actions)
    plan = skip_plan(actions)
    names = sorted(n for n in plan if args.datasets is None or n in args.datasets)
    specs, _ = _ctx(args.registry_snapshot, args.local_dir)
    results = {}
    with cf.ProcessPoolExecutor(max_workers=args.procs, mp_context=mp.get_context("fork"),
                                initializer=_winit, initargs=(args.registry_snapshot, args.local_dir)) as pool:
        work = {}
        enrich = [n for n in names if n.startswith("enrich/")]
        if enrich:
            work.update(_enrich_skip_lists(enrich, plan, args, pool, specs))
        keep_cache: dict[str, dict] = {}
        for n in names:
            if not n.startswith("enrich/"):
                work[n] = _plain_skip_list(n, plan[n], args, pool, specs, keep_cache)
                _log(f"[skiplists] {n}: {work[n]['rows']} rows, {work[n]['flagged']} rows to skip in "
                     f"{len(work[n]['entries'])} records {work[n].get('by_code')}")
        # read every listed record back once (records shared by several enrich families are read once)
        by_rec: dict[tuple[str, int], list] = {}
        for n, w in work.items():
            for uri, o, off, ln, per in w["tasks"]:
                got = by_rec.get((uri, o))
                if got is None:
                    by_rec[(uri, o)] = [uri, o, off, ln, [per]]
                else:
                    if (got[2], got[3]) != (off, ln):
                        raise RuntimeError(f"{uri}#{o}: hash lines disagree on the record's byte range")
                    got[4].append(per)
            w["tasks"] = None
        merged = [(u, o, off, ln, tuple(per)) for u, o, off, ln, per in by_rec.values()]
        del by_rec
        _log(f"[skiplists] reading back {len(merged)} records")
        hashes = {}
        t0 = time.time()
        for k, got in enumerate(pool.map(_check_entry, merged, chunksize=64)):
            hashes[(got["uri"], got["o"])] = got["hash"]
            if (k + 1) % 100000 == 0:
                _log(f"[skiplists] verified {k + 1}/{len(merged)} records ({time.time() - t0:.0f}s)")
    for n in names:
        w = work[n]
        entries = _finish_entries(w["entries"], hashes)
        # a skip list belongs to ONE build: it is keyed by that build's shard URIs, so a rebuild writes its own under
        # <ds_dir>/<build_id>/ and reads hash lines from that build's hash directory
        build_id = L.build_id_of_manifest(specs[n].sources[0]) if specs[n].sources else L.BUILD_ID
        ds_dir = L.build_tree_dir(L.dataset_dir(n, specs[n].category, args.tree_root), build_id)
        decs = ([{"item": plan[n]["within"], "kind": "within_dataset", "rule": "exact duplicate records: keep the first "
                  "occurrence (hash-line order: shard URI, ordinal, row)", "decided_by": DECIDED_BY}]
                if plan[n]["within"] is not None else [])
        decs += [{"item": c["item"], "kind": "cross_dataset", "keep_dataset": c["keep"], "match": c["match"],
                  "rule": next((a["rule"] for a in actions if a["item"] == c["item"]), ""), "decided_by": DECIDED_BY}
                 for c in plan[n]["cross"]]
        summ = write_skip_list(ds_dir, n, entries, decisions=decs,
                               stats={"hash_line_rows": w["rows"], "rows_flagged": w["flagged"]},
                               hash_source=(f"{args.tree_root}/_hashes/_shared/enrich_train_200Mu/" if n.startswith("enrich/")
                                            else L.hashes_dir(n, args.tree_root, build_id)))
        results[n] = {k: summ[k] for k in ("summary_uri", "file_sha256", "entries", "rows_skipped",
                                             "records_fully_skipped", "shards_with_skips", "rows_by_reason")}
        _log(f"[skiplists] {n}: wrote {summ['summary_uri']} ({summ['rows_skipped']} rows, {summ['entries']} records, "
             f"{summ['records_fully_skipped']} fully skipped)")
    G.write_json(f"{APPLY_ROOT}/skiplists_{args.tag}.json", results, overwrite=True)
    return results


# ============================================================================ CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("extract", "verify", "decisions", "skiplists"):
        s = sub.add_parser(name)
        s.add_argument("--registry-snapshot", required=True)
        s.add_argument("--actions", default=f"{APPLY_ROOT}/action_table.json")
        s.add_argument("--tree-root", default=L.TREE_ROOT)
        s.add_argument("--build-root", default=L.build_dir())
        s.add_argument("--local-dir", default=os.path.expanduser("~/dtree/cache"))
        s.add_argument("--procs", type=int, default=64)
        s.add_argument("--threads", type=int, default=16)
        s.add_argument("--near", default=f"{APPLY_ROOT}/near_items.json.gz")
        s.add_argument("--verify", default=f"{APPLY_ROOT}/verify.json")
        s.add_argument("--samples", type=int, default=SAMPLES_PER_ITEM)
        s.add_argument("--datasets", nargs="*", default=None)
        s.add_argument("--tag", default="all")
        s.add_argument("--out", default="")
    args = ap.parse_args(argv)
    if args.cmd == "extract":
        args.out = args.out or args.near
        extract(args)
    elif args.cmd == "verify":
        args.out = args.out or args.verify
        res = verify(args)
        return 0 if all(it["passed"] for it in res["items"]) else 3
    elif args.cmd == "decisions":
        decisions(args)
    elif args.cmd == "skiplists":
        skiplists(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
