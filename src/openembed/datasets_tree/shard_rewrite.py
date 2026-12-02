#!/usr/bin/env python3
"""Rewrite TFRecord shards WITHOUT a set of rows (by ordinal), frame for frame, into NEW objects.

Built for the physical clean of the edit corpora (2026-09-17; it rewrites and deletes original GCS
objects). Every kept record is its original payload bytes re-framed with fresh masked CRCs, so a kept frame is
byte-identical to the source frame (the source CRCs are verified on read, ``verify="full"``); nothing is
re-serialized. A shard with nothing to drop is server-side copied instead of streamed (byte-identical by
construction; size and crc32c compared).

Input: a drop set (per shard the sorted ordinals to drop) and a
suffix. ``<dir>/<stem>.tfrecord`` becomes ``<dir>/<stem>.<suffix>.tfrecord`` in the SAME directory -- a new
object under a write guard scoped to that directory; the source object is never touched here. Distributed like
the converter (shard ``i`` of ``n`` by ``--worker-index`` / ``--workers``) and resumable: a shard whose stats
file exists is skipped, a shard whose output exists WITHOUT stats is refused (inspect it, never trust it).

Per shard a write-once stats JSON goes to ``--stats-dir``: rows in / dropped / out, output uri, size, crc32c,
sha256, and three probe rows (first / middle / last kept) with OLD and NEW frame offsets + payload sha256, so
``verify_clean.py`` can range-read both objects through GCS and compare bytes end to end.

    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 python3 -m openembed.datasets_tree.shard_rewrite \\
        --drop-set gs://.../edit_clean/edit__scaleedit/drop_set.json.gz --suffix v3 \\
        --guard-prefix gs://.../edit_cand/scaleedit/ --stats-dir gs://.../edit_clean/edit__scaleedit/stats \\
        --workers 60 --worker-index 7
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time

from openembed import streams as S
from openembed.datasets_tree import gcs as G
from openembed.tools.tfrecord_peek import frame_record, iter_tfrecord

FRAME_HEADER = 12          # 8-byte length + 4-byte masked CRC of the length; a 4-byte payload CRC follows the payload


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def out_uri_for(uri: str, suffix: str) -> str:
    d, base = uri.rsplit("/", 1)
    if not base.endswith(".tfrecord"):
        raise ValueError(f"not a .tfrecord shard: {uri}")
    return f"{d}/{base[:-len('.tfrecord')]}.{suffix}.tfrecord"


def load_drop_set(uri: str) -> dict:
    raw = G.read_bytes(uri)
    if uri.endswith(".gz"):
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _describe_retry(uri: str, tries: int = 6, pause: float = 2.0) -> dict:
    """describe() with a few retries: a metadata read right after a server-side copy has returned NotFound once."""
    last = None
    for i in range(tries):
        try:
            return G.describe(uri)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(pause * (i + 1))
    raise RuntimeError(f"describe {uri} failed {tries} times: {last!r}")


def probe_ordinals(in_rows: int, drop: set[int]) -> list[int]:
    """The first, middle and last KEPT ordinals (from the expected row count and the drop set)."""
    kept = [o for o in range(in_rows) if o not in drop]
    if not kept:
        return []
    return sorted({kept[0], kept[len(kept) // 2], kept[-1]})


def rewrite_shard(shard: dict, *, suffix: str, guard: G.WriteGuard, stats_dir: str, local_dir: str) -> tuple[str, dict]:
    uri, drop = shard["uri"], set(int(x) for x in shard["drop"])
    base = uri.rsplit("/", 1)[-1]
    out_uri = out_uri_for(uri, suffix)
    guard.check(out_uri)
    stats_uri = f"{stats_dir.rstrip('/')}/{base}.json"
    have_stats, have_out = G.exists(stats_uri), G.exists(out_uri)
    if have_stats and have_out:
        return "skipped", {}
    if have_stats and not have_out:
        raise RuntimeError(f"{stats_uri} exists without its output object {out_uri}")
    t0 = time.time()
    expected_in = int(shard["in_rows_expected"])

    if not drop:                                            # nothing to drop: byte-identical server-side copy
        if have_out:
            # a previous attempt died between the copy and its stats (seen once: a transient NotFound from the
            # describe right after the copy). A copy is verifiable after the fact -- same size and crc32c as the
            # source proves the bytes -- so it is accepted and its stats written; anything else is refused.
            a, b = G.describe(uri), _describe_retry(out_uri)
            if a["size"] != b["size"] or a["crc32c"] != b["crc32c"]:
                raise RuntimeError(f"{out_uri} exists without stats and differs from its source: inspect it")
            log(f"   accepted an earlier copy of {base} (size + crc32c match the source)")
        else:
            G.copy_object(uri, out_uri, guard=guard)
            a, b = G.describe(uri), _describe_retry(out_uri)
        if a["size"] != b["size"] or a["crc32c"] != b["crc32c"]:
            raise RuntimeError(f"{out_uri}: copy differs from source (size {a['size']} vs {b['size']}, "
                               f"crc {a['crc32c']} vs {b['crc32c']})")
        stats = {"uri": uri, "out_uri": out_uri, "method": "server_side_copy", "in_rows": expected_in,
                 "rows_counted": False, "dropped": 0, "out_rows": expected_in, "out_size": int(b["size"]),
                 "out_crc32c": b["crc32c"], "src_size": int(a["size"]), "src_crc32c": a["crc32c"],
                 "probes": [], "seconds": round(time.time() - t0, 1)}
        G.write_json(stats_uri, stats)
        return "copied", stats

    if have_out:                                            # a rewrite cannot be verified after the fact: refuse
        raise RuntimeError(f"{out_uri} exists without a stats file: a previous attempt died after the upload; "
                           f"inspect (or remove) it before resuming")
    probes_at = set(probe_ordinals(expected_in, drop))
    local = os.path.join(local_dir, f"{base}.{suffix}.part")
    os.makedirs(local_dir, exist_ok=True)
    source = G.Source()
    handle = source.open(uri)
    stream = handle[0]
    sha_all = hashlib.sha256()
    n_in = n_drop = n_out = 0
    pos_out = 0
    seen_drop: set[int] = set()
    probes = []
    try:
        with open(local, "wb") as fh:
            for o, off, payload in S.iter_frames(stream, verify="full"):
                n_in += 1
                if o in drop:
                    n_drop += 1
                    seen_drop.add(o)
                    continue
                fr = frame_record(payload)
                fh.write(fr)
                sha_all.update(fr)
                if o in probes_at:
                    probes.append({"old_ordinal": o, "new_ordinal": n_out, "old_frame_off": int(off),
                                   "new_frame_off": pos_out, "payload_len": len(payload),
                                   "payload_sha256": hashlib.sha256(payload).hexdigest()})
                pos_out += len(fr)
                n_out += 1
    finally:
        source.close(handle)
    missing = drop - seen_drop
    if missing:
        raise RuntimeError(f"{uri}: {len(missing)} drop ordinals never seen (rows in {n_in}): {sorted(missing)[:5]}")
    # the hash lines count ADAPTER rows; a shard may hold a few more frames the adapter rejects at read time
    # (anyedit: 816 of 2.1 M). Those are not duplicates and not in the drop set, so they are kept as they are.
    if n_in < expected_in:
        raise RuntimeError(f"{uri}: only {n_in} frames read, the hash lines + blocklist say {expected_in}")
    if n_drop != len(drop) or n_out != n_in - n_drop:
        raise RuntimeError(f"{uri}: dropped {n_drop} of {len(drop)}, out {n_out}, in {n_in}")
    n_check = 0                                                  # the finished local file must re-read cleanly
    with open(local, "rb") as fh:
        for _ in iter_tfrecord(fh, verify="full"):
            n_check += 1
    if n_check != n_out:
        raise RuntimeError(f"{local}: re-read {n_check} frames, wrote {n_out}")
    if os.path.getsize(local) != pos_out:
        raise RuntimeError(f"{local}: {os.path.getsize(local)} bytes on disk, {pos_out} written")
    rec = G.put_file(local, out_uri, guard=guard)
    os.remove(local)
    if int(rec["size"]) != pos_out:
        raise RuntimeError(f"{out_uri}: uploaded {rec['size']} bytes, local file was {pos_out}")
    stats = {"uri": uri, "out_uri": out_uri, "method": "stream_rewrite", "in_rows": n_in, "rows_counted": True,
             "unhashed_rows": n_in - expected_in,
             "dropped": n_drop, "out_rows": n_out, "out_size": int(rec["size"]), "out_crc32c": rec["crc32c"],
             "out_sha256": sha_all.hexdigest(), "probes": probes, "seconds": round(time.time() - t0, 1)}
    G.write_json(stats_uri, stats)
    return "rewritten", stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--drop-set", required=True)
    ap.add_argument("--suffix", required=True, help="e.g. v3 -> <stem>.v3.tfrecord")
    ap.add_argument("--guard-prefix", required=True, help="the ONLY gs:// prefix this run may write shards under")
    ap.add_argument("--stats-dir", required=True)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--worker-index", type=int, default=0)
    ap.add_argument("--local", default=os.path.expanduser("~/rewrite_tmp"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    ds = load_drop_set(args.drop_set)
    summary, shards = ds["summary"], sorted(ds["shards"], key=lambda s: s["pos"])
    guard = G.WriteGuard((args.guard_prefix.rstrip("/") + "/",))
    for s in shards:
        guard.check(out_uri_for(s["uri"], args.suffix))            # refuse the whole run if any output escapes
    mine = shards[args.worker_index::args.workers]
    log(f"w{args.worker_index}/{args.workers}: {summary['dataset']} -> suffix .{args.suffix}; {len(mine)} of "
        f"{len(shards)} shards, {sum(len(s['drop']) for s in mine):,} rows to drop in my slice "
        f"({sum(1 for s in mine if s['drop'])} shards need a rewrite, the rest are copies)")
    if args.dry_run:
        for s in mine[:5]:
            log(f"   {s['uri'].rsplit('/', 1)[-1]} -> {out_uri_for(s['uri'], args.suffix).rsplit('/', 1)[-1]}: drop {len(s['drop'])}")
        return 0
    counts = {"rewritten": 0, "copied": 0, "skipped": 0}
    dropped = 0
    t0 = time.time()
    for i, s in enumerate(mine, 1):
        how, st = rewrite_shard(s, suffix=args.suffix, guard=guard, stats_dir=args.stats_dir,
                                local_dir=f"{args.local}_{args.worker_index}")
        counts[how] += 1
        dropped += st.get("dropped", 0)
        if i % 10 == 0 or how == "rewritten":
            log(f"w{args.worker_index}: {i}/{len(mine)} {how} {s['uri'].rsplit('/', 1)[-1]} "
                f"(-{st.get('dropped', 0)} rows, {st.get('seconds', 0)}s); totals {counts}, {time.time() - t0:.0f}s")
    log(f"REWRITE_DONE w{args.worker_index}: {counts} dropped={dropped:,} {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
