"""DatasetStream: sources, host split exactly-once, truncated/corrupt shards, blocklists, exact resume.

Local synthetic shards (tiny Examples); no network, no TensorFlow.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import streams as S  # noqa: E402
from openembed.contamination import blocklist as BL  # noqa: E402
from openembed.registry import DatasetSpec  # noqa: E402
from openembed.tools import tfrecord_peek as tp  # noqa: E402


def payload(shard: int, ordinal: int, pad: int = 0) -> bytes:
    return tp.encode_example({"i": ("int64", [shard, ordinal]), "pad": ("bytes", [b"x" * pad])})


def write_shards(root, n_shards, sizes, prefix="part", pad=0):
    os.makedirs(root, exist_ok=True)
    uris = []
    for j in range(n_shards):
        n = sizes[j] if isinstance(sizes, (list, tuple)) else sizes
        path = os.path.join(root, f"{prefix}-{j:05d}.tfrecord")
        with open(path, "wb") as fh:
            for o in range(n):
                fh.write(tp.frame_record(payload(j, o, pad)))
        uris.append(path)
    return uris


def ids(rec):
    return tuple(tp.parse_example(rec.payload)["i"][1])


def mkstream(uris, **kw):
    kw.setdefault("seed", 7)
    return S.DatasetStream("test/ds", [S.ShardRef(u) for u in uris], **kw)


def spec_with_sources(sources):
    return DatasetSpec(name="test/ds", category="t2t", wemm_type="retrieval", task_subtype="x",
                       modality_sig="t>t", adapter="v2native", layout=None, sources=tuple(sources),
                       enrich_family=None, instruction_key="N-MARCO")


# --------------------------------------------------------------------------- sources
def test_resolve_glob_manifest_dir_filters_and_duplicates(tmp_path):
    a = write_shards(str(tmp_path / "a"), 3, 2)
    b = write_shards(str(tmp_path / "b"), 2, 2, prefix="other")
    man = tmp_path / "manifest.txt"
    man.write_text(f"{b[1]}\n\n# comment\n{b[0]}\n")
    lister = S.LocalGcloudLister()
    spec = spec_with_sources([str(tmp_path / "a" / "*.tfrecord") + "#src=x/y", str(man)])
    shards = S.resolve_dataset_shards(spec, lister)
    assert [s.uri for s in shards] == a + [b[1], b[0]]          # glob sorted, manifest order kept
    assert shards[0].filters == (("src", "x/y"),) and shards[3].filters == ()
    spec_dir = spec_with_sources([str(tmp_path / "a")])
    assert [s.uri for s in S.resolve_dataset_shards(spec_dir, lister)] == a
    with pytest.raises(S.StreamError, match="twice"):
        S.resolve_dataset_shards(spec_with_sources([str(tmp_path / "a" / "*.tfrecord"), str(tmp_path / "a")]), lister)
    with pytest.raises(S.StreamError, match="does not exist"):
        S.resolve_dataset_shards(spec_with_sources([str(tmp_path / "nope.txt")]), lister)
    assert S.shards_fingerprint(shards) != S.shards_fingerprint(shards[:-1])


# --------------------------------------------------------------------------- host split
@pytest.mark.parametrize("n_shards,sizes,n_hosts", [(24, [5 + (j % 4) for j in range(24)], 8),   # shard mode
                                                    (5, [40, 33, 1, 0, 27], 8)])                # record mode
def test_each_record_consumed_by_exactly_one_host_per_epoch(tmp_path, n_shards, sizes, n_hosts):
    uris = write_shards(str(tmp_path), n_shards, sizes)
    total = sum(sizes)
    mode = S.split_mode_for(n_shards, n_hosts)
    assert mode == ("shard" if n_shards >= 2 * n_hosts else "record")
    for epoch in (0, 1):
        seen = collections.Counter()
        for h in range(n_hosts):
            st = mkstream(uris, host_index=h, n_hosts=n_hosts, cycle=3, block=2, shuffle_buffer=1)
            while True:
                rec = st.read_raw()
                if rec.epoch > epoch:
                    break
                if rec.epoch == epoch:
                    seen[ids(rec)] += 1
        assert sum(seen.values()) == total and set(seen.values()) == {1}, (epoch, mode)
    # epochs reshuffle (the shard order or the record split differs between epochs)
    st0 = [S.epoch_shard_order(n_shards, seed=7, dataset_id="test/ds", epoch=e, host_index=0, n_hosts=n_hosts,
                               mode=mode).tolist() for e in (0, 1)]
    assert st0[0] != st0[1] or mode == "record"


def test_record_split_hash_is_deterministic_and_balanced():
    hosts = [S.record_host(1, "a/b", 0, 3, o, 8) for o in range(8000)]
    assert hosts == [S.record_host(1, "a/b", 0, 3, o, 8) for o in range(8000)]
    counts = collections.Counter(hosts)
    assert len(counts) == 8 and max(counts.values()) - min(counts.values()) < 200


# --------------------------------------------------------------------------- damaged shards
def test_truncated_shard_yields_readable_prefix_and_continues(tmp_path):
    uris = write_shards(str(tmp_path), 3, 10)
    data = open(uris[1], "rb").read()
    frame = len(tp.frame_record(payload(1, 0)))
    open(uris[1], "wb").write(data[: 6 * frame + 7])             # 6 complete records + a torn header
    st = mkstream(uris, cycle=1, block=100, shuffle_buffer=1)
    got = [ids(st.read_raw()) for _ in range(26)]
    assert got.count((1, 5)) == 1 and not any(x == (1, 6) for x in got)
    assert sum(1 for x in got if x[0] == 1) == 6
    assert st.counters["truncated_shards"] == 1 and st.truncation_log[0][1] == 6
    # a corrupt payload CRC also ends the shard at that record
    bad = bytearray(open(uris[0], "rb").read())
    bad[3 * frame + 20] ^= 0xFF
    open(uris[0], "wb").write(bytes(bad))
    st = mkstream(uris, cycle=1, block=100, shuffle_buffer=1, verify="full")
    got = [ids(st.read_raw()) for _ in range(19)]
    assert sum(1 for x in got if x[0] == 0) == 3 and st.counters["truncated_shards"] >= 1


# --------------------------------------------------------------------------- blocklists
def make_blocklist(root, dataset_id, uris, blocked: dict[str, list[int]], coverage="full", complete=True,
                   corrupt_hash_for=None, record_check=None):
    d = BL.dataset_dir(dataset_id, root=str(root))
    os.makedirs(d, exist_ok=True)
    shards = {}
    for uri in uris:
        name = BL.shard_file_name(uri)
        ords = blocked.get(uri, [])
        entries = []
        with open(uri, "rb") as fh:
            for o, p in enumerate(tp.iter_tfrecord(fh)):
                if o in ords:
                    h = BL.record_content_hash(p)
                    if corrupt_hash_for == (uri, o):
                        h ^= 1
                    entries.append(BL.make_entry(o, h, "Task", "sha256", 0))
        with open(os.path.join(d, name), "w") as fh:
            fh.write(BL.encode_lines(entries))
        shards[uri] = {"file": name, "records": 0, "blocked": len(entries)}
    summary = {"version": BL.BLOCKLIST_VERSION, "dataset_id": dataset_id, "coverage": coverage,
               "complete": complete, "shards": shards}
    if record_check is not None:
        summary["record_check"] = record_check
    with open(os.path.join(d, "_summary.json"), "w") as fh:
        json.dump(summary, fh)
    return BL.DatasetBlocklist(dataset_id, root=str(root))


def test_blocked_ordinals_are_skipped_with_checksum(tmp_path):
    uris = write_shards(str(tmp_path / "data"), 2, 8)
    bl = make_blocklist(tmp_path / "bl", "test/ds", uris, {uris[0]: [1, 5], uris[1]: [0]})
    bl.require_complete()
    st = mkstream(uris, blocklist=bl, cycle=2, block=3, shuffle_buffer=1)
    got = {ids(st.read_raw()) for _ in range(13)}
    assert (0, 1) not in got and (0, 5) not in got and (1, 0) not in got and len(got) == 13
    assert st.counters["blocked"] == 3
    # a shard rewritten since the scan fails loudly (checksum mismatch)
    bl2 = make_blocklist(tmp_path / "bl2", "test/ds", uris, {uris[0]: [2]}, corrupt_hash_for=(uris[0], 2))
    st2 = mkstream(uris, blocklist=bl2, cycle=1, block=100, shuffle_buffer=1)
    with pytest.raises(BL.BlocklistError, match="checksum"):
        for _ in range(16):
            st2.read_raw()
    # sampled / incomplete lists refuse require_complete; unscanned shards pass only with the smoke flag
    bl3 = make_blocklist(tmp_path / "bl3", "test/ds", uris[:1], {}, coverage="sample_head_1pct", complete=False)
    with pytest.raises(BL.BlocklistError):
        bl3.require_complete()
    st3 = mkstream(uris, blocklist=bl3, cycle=2, block=1, shuffle_buffer=1)
    with pytest.raises(BL.BlocklistError, match="not scanned"):
        for _ in range(16):
            st3.read_raw()
    st4 = mkstream(uris, blocklist=bl3, allow_unscanned_shards=True, cycle=2, block=1, shuffle_buffer=1)
    assert len({ids(st4.read_raw()) for _ in range(16)}) == 16 and st4.counters["blocklist_unscanned"] == 8


def test_ordinal_record_check_skips_blocked_records_whose_bytes_changed(tmp_path):
    """2026-11-12: summary "record_check": "ordinal" (released metadata of shards rebuilt with re-encoded images)
    matches by (shard, ordinal) only, so a checksum that no longer matches still blocks the record."""
    uris = write_shards(str(tmp_path / "data"), 2, 8)
    bl = make_blocklist(tmp_path / "bl", "test/ds", uris, {uris[0]: [2], uris[1]: [7]},
                        corrupt_hash_for=(uris[0], 2), record_check="ordinal")
    assert bl.record_check == BL.RECORD_CHECK_ORDINAL
    st = mkstream(uris, blocklist=bl, cycle=1, block=100, shuffle_buffer=1)
    got = {ids(st.read_raw()) for _ in range(14)}
    assert (0, 2) not in got and (1, 7) not in got and len(got) == 14 and st.counters["blocked"] == 2
    # "content" is the default and the same as no key; any other value is refused
    assert make_blocklist(tmp_path / "bl_c", "test/ds", uris, {}, record_check="content").record_check == "content"
    assert make_blocklist(tmp_path / "bl_n", "test/ds", uris, {}).record_check == "content"
    with pytest.raises(BL.BlocklistError, match="record_check"):
        make_blocklist(tmp_path / "bl_x", "test/ds", uris, {}, record_check="sha256")


# --------------------------------------------------------------------------- determinism / shuffle
def test_interleave_and_shuffle_are_deterministic_and_threading_invariant(tmp_path):
    uris = write_shards(str(tmp_path), 6, [7, 3, 9, 1, 12, 5])
    runs = []
    for threaded in (False, True, False):
        st = mkstream(uris, cycle=3, block=2, shuffle_buffer=16, threaded=threaded)
        runs.append([ids(st.next()) for _ in range(80)])
        st.close()
    assert runs[0] == runs[1] == runs[2]
    other = mkstream(uris, cycle=3, block=2, shuffle_buffer=16, seed=8)
    assert [ids(other.next()) for _ in range(80)] != runs[0]


def test_shuffle_buffer_max_age_bounds_residence():
    rng = np.random.default_rng(0)
    buf = S.ShuffleBuffer(capacity=32, max_bytes=1 << 30, max_age=64, rng=rng)
    pushed, oldest_age = 0, 0
    for i in range(5000):
        buf.push(i, 1)
        pushed += 1
        if buf.full():
            item = buf.pop()
            oldest_age = max(oldest_age, pushed - 1 - item)
    assert oldest_age <= 64 + 1
    b2 = S.ShuffleBuffer(capacity=10 ** 6, max_bytes=100, max_age=10 ** 6, rng=rng)
    for i in range(10):
        b2.push(i, 30)
    assert b2.full() and len(b2) == 10          # byte cap binds


def test_suspend_and_reopen_is_invisible(tmp_path):
    uris = write_shards(str(tmp_path), 4, 25, pad=100)
    ref = mkstream(uris, cycle=2, block=5, shuffle_buffer=8)
    want = [ids(ref.next()) for _ in range(90)]
    st = mkstream(uris, cycle=2, block=5, shuffle_buffer=8)
    got = []
    for i in range(90):
        got.append(ids(st.next()))
        if i % 17 == 0:
            st.suspend()
    assert got == want


def _reader_threads():
    import threading
    return [t for t in threading.enumerate() if t.name.startswith("wemm-read-test/ds")]


def test_suspend_does_not_wait_for_readers_parked_at_the_end_of_their_shard(tmp_path):
    """2026-09-26, formal run step 1543: all 8 hosts waited 300-360 s = 10-12 slots x the 30 s join timeout. A
    reader that had read its shard to the end while its queue was full sat in a blocking put of the end marker."""
    import time
    uris = write_shards(str(tmp_path), 2, 40, pad=10)
    ref = mkstream(uris, cycle=2, block=1, shuffle_buffer=1)
    want = [ids(ref.read_raw()) for _ in range(80)]
    st = mkstream(uris, cycle=2, block=1, shuffle_buffer=1, threaded=True, prefetch_frames=8)
    got = [ids(st.read_raw()) for _ in range(2 * (40 - 8))]        # exactly one queue-full left in each shard
    deadline = time.time() + 5
    while time.time() < deadline and any(s._q is not None and not s._q.full() for s in st._slots):
        time.sleep(0.05)                                           # both readers have read their shard to the end
    time.sleep(0.3)
    t0 = time.time()
    st.suspend()
    assert time.time() - t0 < 1.0
    assert not _reader_threads() and st.counters["readers_abandoned"] == 0
    got += [ids(st.read_raw()) for _ in range(16)]                 # the re-open is invisible
    assert got == want
    st.close()


class StuckSource:
    """Local byte source whose FIRST open stops inside read() once ``block_after`` bytes were read (a stalled
    network read), until ``gate`` is set."""

    def __init__(self, gate, block_after):
        self.gate, self.block_after, self.opens = gate, block_after, 0

    def open(self, uri, offset=0):
        import io
        data = open(uri, "rb").read()[offset:]
        self.opens += 1
        if self.opens > 1:
            return io.BytesIO(data), None, None
        gate, block_after = self.gate, self.block_after

        class Gated(io.BytesIO):
            def read(self, n=-1):
                if self.tell() >= block_after:
                    gate.wait(timeout=20)
                return super().read(n)

        return Gated(data), None, None

    def finish(self, handle):
        return None

    def close(self, handle):
        handle[0].close()


def test_a_reader_stuck_inside_a_read_is_abandoned_and_cannot_corrupt_the_reopened_stream(tmp_path, monkeypatch):
    import threading
    import time
    monkeypatch.setattr(S, "READER_JOIN_S", 0.4)
    uris = write_shards(str(tmp_path), 1, 60, pad=30)
    ref = mkstream(uris, cycle=1, block=4, shuffle_buffer=1)
    want = [ids(ref.read_raw()) for _ in range(60)]
    gate = threading.Event()
    size = os.path.getsize(uris[0])
    # the stall starts at record 12: the consumer can take 10, the reader (4 frames ahead) runs into it
    st = mkstream(uris, source=StuckSource(gate, block_after=12 * (size // 60)), cycle=1, block=4, shuffle_buffer=1,
                  threaded=True, prefetch_frames=4)
    got = [ids(st.read_raw()) for _ in range(10)]
    time.sleep(0.5)                                                # the reader is now inside the stalled read
    assert len(_reader_threads()) == 1
    t0 = time.time()
    st.suspend()
    assert time.time() - t0 < 1.5 and st.counters["readers_abandoned"] == 1
    got += [ids(st.read_raw()) for _ in range(20)]                 # re-opened with a new reader, queue and flag
    gate.set()                                                     # the abandoned reader wakes up on a closed handle
    got += [ids(st.read_raw()) for _ in range(30)]
    assert got == want
    st.close()
    deadline = time.time() + 5
    while time.time() < deadline and _reader_threads():
        time.sleep(0.05)
    assert not _reader_threads()


# --------------------------------------------------------------------------- exact resume
def run_consumer(st, n_pop, ship_prob, rng, inflight=None, shipped=None):
    """Pop records; each is shipped (resolved) with prob ship_prob, else stays in flight.
    ``shipped`` holds (epoch, shard, ordinal) keys."""
    inflight = {} if inflight is None else inflight
    shipped = [] if shipped is None else shipped
    for _ in range(n_pop):
        rec = st.next()
        assert rec.key == (rec.epoch,) + ids(rec)
        if rng.random() < ship_prob:
            shipped.append(rec.key)
        else:
            inflight[rec.key] = (rec.offset, ())
    return inflight, shipped


def drain_epoch(st, epoch=0, limit=100000):
    """(epoch, shard, ordinal) keys of every epoch-``epoch`` record the stream still emits."""
    out = []
    for _ in range(limit):
        rec = st.next()
        if rec.epoch > epoch:
            if all(r.epoch > epoch for r in st.buffered()):
                break
            continue
        out.append(rec.key)
    return out


def of_epoch(keys, epoch=0):
    return collections.Counter(k for k in keys if k[0] == epoch)


@pytest.mark.parametrize("n_hosts,host", [(1, 0), (4, 2)])
def test_resume_is_exact_record_granular_and_really_used(tmp_path, n_hosts, host):
    uris = write_shards(str(tmp_path), 12, [30 + 3 * j for j in range(12)])
    kw = dict(cycle=3, block=4, shuffle_buffer=20, host_index=host, n_hosts=n_hosts)
    rng = np.random.default_rng(1)
    st = mkstream(uris, **kw)
    inflight, shipped = run_consumer(st, 150, 0.7, rng)
    snap = json.loads(json.dumps(st.snapshot(inflight)))           # JSON round trip (what checkpoints store)
    assert snap["plans"] and all("keep" in p and "start" in p for p in snap["plans"])

    # uninterrupted reference: everything of epoch 0 this host would ever emit
    ref = mkstream(uris, **kw)
    all_epoch0 = collections.Counter(drain_epoch(ref))
    remaining_expected = all_epoch0 - of_epoch(shipped)

    resumed = mkstream(uris, state=snap, **kw)
    rest = collections.Counter(drain_epoch(resumed))
    assert rest == remaining_expected                              # no skip, no replay (exact)
    # the resumed stream did NOT start at the stream head: its first reads are the saved plan starts
    starts = {(p["epoch"], p["shard"], p["start"][0]) for p in snap["plans"]}
    fresh = mkstream(uris, **kw)
    fresh.read_raw()
    assert resumed.first_read[0] != fresh.first_read[0] or resumed.first_read[0] in starts
    first_keys = set(resumed.first_read[: len(snap["plans"])])
    assert first_keys and all(k[:2] in {(p["epoch"], p["shard"]) for p in snap["plans"]} for k in first_keys)
    assert resumed.resumed_from == snap
    # negative control: ignoring the saved state replays shipped records (the test would catch it)
    ignored = collections.Counter(drain_epoch(mkstream(uris, **kw)))
    assert ignored != remaining_expected


def test_resume_twice_and_multi_row_skip_rows(tmp_path):
    uris = write_shards(str(tmp_path), 5, 40)
    kw = dict(cycle=2, block=3, shuffle_buffer=12)
    rng = np.random.default_rng(5)
    st = mkstream(uris, **kw)
    inflight, shipped = run_consumer(st, 60, 0.6, rng)
    # one in-flight record is "multi-row" with row 0 already shipped
    k0 = sorted(inflight)[0]
    inflight[k0] = (inflight[k0][0], (0,))
    snap1 = st.snapshot(inflight)
    st2 = mkstream(uris, state=snap1, **kw)
    seen_skip = None
    inflight2, shipped2 = {}, []
    for _ in range(40):
        rec = st2.next()
        if rec.key == k0:
            seen_skip = rec.skip_rows
            inflight2[rec.key] = (rec.offset, rec.skip_rows)       # still in flight, row 0 still shipped
        elif rng.random() < 0.5:
            shipped2.append(rec.key)
        else:
            inflight2[rec.key] = (rec.offset, ())
    snap2 = st2.snapshot(inflight2)
    st3 = mkstream(uris, state=snap2, **kw)
    ref = collections.Counter(drain_epoch(mkstream(uris, **kw)))
    got = collections.Counter(drain_epoch(st3))
    assert got == ref - of_epoch(shipped) - of_epoch(shipped2)
    if seen_skip is not None:
        assert seen_skip == (0,)
    else:                                                          # k0 not re-read yet: carried in the plan
        plan = next(p for p in snap2["plans"] if (p["epoch"], p["shard"]) == k0[:2])
        assert plan["skip_rows"].get(str(k0[2])) == [0]
    with pytest.raises(S.StreamError, match="n_hosts"):
        mkstream(uris, state=snap2, cycle=2, block=3, shuffle_buffer=12, n_hosts=2)


def test_resume_order_does_not_depend_on_io_accident_counters(tmp_path):
    """The resumed shuffle is seeded from a digest of the saved state. readers_abandoned (a reader thread still inside
    a network read when its slot was suspended) and io_retries (a transfer re-opened at the consumed offset) record
    I/O accidents of the run that saved it, not where the stream is: checkpoints that differ only in them resume into
    the same records, and a state without them keeps the digest it always had."""
    uris = write_shards(str(tmp_path), 6, 25)
    kw = dict(cycle=2, block=3, shuffle_buffer=16)
    st = mkstream(uris, **kw)
    inflight, _ = run_consumer(st, 50, 0.6, np.random.default_rng(3))
    snap = json.loads(json.dumps(st.snapshot(inflight)))
    assert "readers_abandoned" not in snap["counters"] and "io_retries" not in snap["counters"]
    noisy = json.loads(json.dumps(snap))
    noisy["counters"].update(readers_abandoned=3, io_retries=2)
    a, b = mkstream(uris, state=snap, **kw), mkstream(uris, state=noisy, **kw)
    assert [a.next().key for _ in range(60)] == [b.next().key for _ in range(60)]
    assert a.start_digest == hashlib.sha256(json.dumps(snap, sort_keys=True).encode()).hexdigest()
    assert (b.counters["readers_abandoned"], b.counters["io_retries"]) == (3, 2)    # still the run's record


def test_resume_across_an_epoch_boundary(tmp_path):
    uris = write_shards(str(tmp_path), 3, 11)
    kw = dict(cycle=2, block=2, shuffle_buffer=6)
    rng = np.random.default_rng(9)
    st = mkstream(uris, **kw)
    inflight, shipped = {}, []
    popped = []
    while True:                                  # pop until epoch 1 records appear
        rec = st.next()
        popped.append(rec)
        if rec.epoch == 1 and len([r for r in popped if r.epoch == 1]) >= 4:
            break
    for rec in popped:
        if rng.random() < 0.5:
            shipped.append(rec.key)
        else:
            inflight[rec.key] = (rec.offset, ())
    snap = st.snapshot(inflight)
    assert {p["epoch"] for p in snap["plans"]} <= {0, 1}
    resumed = mkstream(uris, state=snap, **kw)
    out = []
    for _ in range(200):
        r = resumed.next()
        if r.epoch <= 1:
            out.append(r.key)
    ref = mkstream(uris, **kw)
    full = []
    for _ in range(400):
        r = ref.next()
        if r.epoch <= 1:
            full.append(r.key)
    assert collections.Counter(out) == collections.Counter(full) - collections.Counter(shipped)


class FlakySource:
    """Local byte source whose first transfer of each shard dies mid-record (a failed network stream)."""

    def __init__(self, fail_times=1, cut=300):
        self.fail_times, self.cut = fail_times, cut
        self.failures = collections.Counter()
        self.opens = []

    def open(self, uri, offset=0):
        import io
        data = open(uri, "rb").read()[offset:]
        self.opens.append((uri, offset))
        if self.failures[uri] < self.fail_times:
            self.failures[uri] += 1
            return io.BytesIO(data[: self.cut]), "failed", None
        return io.BytesIO(data), "ok", None

    def finish(self, handle):
        return "simulated transfer failure" if handle[1] == "failed" else None

    def close(self, handle):
        handle[0].close()


def test_failed_transfers_are_retried_at_the_consumed_offset_not_treated_as_eof(tmp_path, monkeypatch):
    monkeypatch.setattr(S.time, "sleep", lambda s: None)
    uris = write_shards(str(tmp_path), 3, 20, pad=40)
    src = FlakySource(fail_times=1)
    st = mkstream(uris, source=src, cycle=2, block=3, shuffle_buffer=1)
    got = [ids(st.read_raw()) for _ in range(60)]
    assert collections.Counter(got) == collections.Counter((j, o) for j in range(3) for o in range(20))
    assert st.counters["io_retries"] == 3 and st.counters["truncated_shards"] == 0
    assert any(off > 0 for _, off in src.opens)                     # re-opened at the consumed byte offset
    # a shard that keeps failing raises instead of silently ending the shard
    st2 = mkstream(uris, source=FlakySource(fail_times=10), cycle=1, block=100, shuffle_buffer=1, max_io_retries=2)
    with pytest.raises(S.StreamError, match="failed 3 times"):
        for _ in range(60):
            st2.read_raw()


def test_unreadable_shard_is_skipped_and_recorded_when_asked(tmp_path):
    """A transfer that keeps failing kills the job by default (right for a smoke) but can be recorded and skipped
    (right for a multi-day run): one cut-short GCS read ended a production run on 2026-09-19."""
    paths = write_shards(str(tmp_path / "s"), 2, 4)
    bad = paths[0]

    class FlakySource(S.LocalGcloudSource):
        """Every transfer of the FIRST shard reports a failure at finish(); the second reads normally."""

        def finish(self, handle):
            return "simulated: Download not completed" if getattr(handle[0], "name", "") == bad \
                else super().finish(handle)

    def drain(stream, limit=40):
        out = []
        for _ in range(limit):
            try:
                out.append(stream.next())
            except StopIteration:
                break
        return out

    st = mkstream(paths, source=FlakySource(), max_io_retries=1, shuffle_buffer=0)
    with pytest.raises(S.StreamError, match="failed"):
        drain(st)

    st2 = mkstream(paths, source=FlakySource(), max_io_retries=1, shuffle_buffer=0, skip_unreadable_shards=True)
    got = drain(st2)
    assert st2.counters["io_shards_skipped"] >= 1
    assert st2.io_failure_log and "Download not completed" in st2.io_failure_log[0][2]
    assert got, "the readable shard must still produce records after the bad one is skipped"
