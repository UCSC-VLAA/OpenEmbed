"""GcsClientSource: the google-cloud-storage byte source must keep every guarantee of the `gcloud storage cat` path.

The client replaces a CLI start-up per shard open (2.1 s on an idle v5p host, measured 2026-09-22, against
0.07-0.22 s). What must not change is WHAT the stream yields. A client read error must not reach the reader
thread as an exception (``read_one`` would re-raise it and end the run): it ends the stream and ``finish`` reports
it, exactly like a failed CLI transfer, so the shard is re-opened at the consumed offset. A stream that stops
short of the object size without an error is caught by the size check instead of passing for the end of a shard.

No network: a fake reader over local synthetic shards stands in for the BlobReader (``_reader`` is the only
client-specific call). Pinned:
  * a clean read yields the identical record sequence as the CLI/local path
  * a read error, and a silent short read, are retried at the consumed offset: every record exactly once
  * a shard that keeps failing raises after max_io_retries (it is not skipped silently)
  * the same holds in the threaded reader
  * the listing's shard size reaches the source (no metadata request); an unknown size is looked up
  * local paths fall back to the CLI source; make_byte_source picks by name / OPENEMBED_GCS_CLIENT; not a data knob
"""
from __future__ import annotations

import collections
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from openembed import streams as S  # noqa: E402
from openembed.loader import LoaderConfig  # noqa: E402
from test_streams import ids, write_shards  # noqa: E402


class LocalReader:
    """Stands in for a BlobReader over a local file. After ``fail_after`` bytes of ONE transfer it either raises
    (a reset connection) or returns b"" (a stream that ends early without an error)."""

    def __init__(self, path, fail_after=None, mode="raise"):
        self.fh = open(path, "rb")
        self.fail_after, self.mode, self.served = fail_after, mode, 0

    def seek(self, off):
        self.fh.seek(off)

    def read(self, n=-1):
        if self.fail_after is not None:
            if self.served >= self.fail_after:
                if self.mode == "raise":
                    raise ConnectionResetError("simulated connection reset")
                return b""
            n = self.fail_after - self.served if n < 0 else min(n, self.fail_after - self.served)
        data = self.fh.read(n)
        self.served += len(data)
        return data

    def close(self):
        self.fh.close()


class FakeClient(S.GcsClientSource):
    """``gs://<local path>`` served by LocalReader; the first ``fail_times`` transfers of each shard fail."""

    def __init__(self, fail_times=0, fail_after=300, mode="raise"):
        super().__init__()
        self.fail_times, self.fail_after, self.mode = fail_times, fail_after, mode
        self.failures = collections.Counter()
        self.opens, self.sizes_given, self.lookups = [], [], 0

    def _reader(self, uri, size):
        path = uri[len("gs://"):]
        self.sizes_given.append(size)
        if size < 0:
            self.lookups += 1
            size = os.path.getsize(path)
        fail = None
        if self.failures[uri] < self.fail_times:
            self.failures[uri] += 1
            fail = self.fail_after
        return LocalReader(path, fail, self.mode), size

    def open(self, uri, offset=0, size=-1):
        self.opens.append((uri, offset))
        return super().open(uri, offset, size)


def gs(paths):
    return ["gs://" + p for p in paths]


def stream(uris, source, sizes=None, **kw):
    kw.setdefault("seed", 7)
    refs = [S.ShardRef(u, size=(sizes[i] if sizes else -1)) for i, u in enumerate(uris)]
    return S.DatasetStream("test/ds", refs, source=source, **kw)


ALL = collections.Counter((j, o) for j in range(3) for o in range(20))


@pytest.fixture
def shards(tmp_path):
    return write_shards(str(tmp_path), 3, 20, pad=40)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(S.time, "sleep", lambda s: None)


def test_a_clean_client_read_yields_the_same_sequence_as_the_cli_path(shards):
    cli = stream(shards, S.LocalGcloudSource(), cycle=2, block=3, shuffle_buffer=4)
    cl = stream(gs(shards), FakeClient(), cycle=2, block=3, shuffle_buffer=4)
    a = [ids(cli.read_raw()) for _ in range(60)]
    b = [ids(cl.read_raw()) for _ in range(60)]
    assert a == b and collections.Counter(b) == ALL
    assert cl.counters["io_retries"] == 0 and cl.counters["truncated_shards"] == 0


@pytest.mark.parametrize("mode", ["raise", "short"])
@pytest.mark.parametrize("threaded", [False, True])
def test_a_failed_transfer_is_retried_at_the_consumed_offset(shards, mode, threaded):
    src = FakeClient(fail_times=1, mode=mode)
    st = stream(gs(shards), src, cycle=2, block=3, shuffle_buffer=1, threaded=threaded)
    got = [ids(st.read_raw()) for _ in range(60)]
    assert collections.Counter(got) == ALL, "a record was lost or repeated"
    assert st.counters["io_retries"] == 3 and st.counters["truncated_shards"] == 0
    assert any(off > 0 for _, off in src.opens), "must re-open at the consumed byte offset, not at 0"


@pytest.mark.parametrize("mode", ["raise", "short"])
def test_a_shard_that_keeps_failing_raises_instead_of_ending_early(shards, mode):
    st = stream(gs(shards), FakeClient(fail_times=10, mode=mode), cycle=1, block=100, shuffle_buffer=1,
                max_io_retries=2)
    with pytest.raises(S.StreamError, match="failed 3 times"):
        for _ in range(60):
            st.read_raw()


def test_finish_reports_errors_and_short_streams_and_accepts_a_full_one(shards):
    src = FakeClient()
    size = os.path.getsize(shards[0])
    h = src.open("gs://" + shards[0], 0, size)
    assert h[0].read(size) and src.finish(h) is None
    src.close(h)
    h = src.open("gs://" + shards[0], 0, size)
    h[0].read(10)
    assert "ended at byte 10 of" in src.finish(h)
    src.close(h)
    bad = FakeClient(fail_times=1, fail_after=5)
    h = bad.open("gs://" + shards[0], 0, size)
    assert len(h[0].read(100)) == 5                    # served up to the injected failure
    assert h[0].read(100) == b""                       # the error ends the stream instead of raising
    assert "ConnectionResetError" in bad.finish(h) and "at byte 5" in bad.finish(h)


def test_the_listing_size_reaches_the_source_and_an_unknown_size_is_looked_up(shards):
    sizes = [os.path.getsize(p) for p in shards]
    src = FakeClient()
    st = stream(gs(shards), src, sizes=sizes, cycle=3, block=5, shuffle_buffer=1)
    for _ in range(60):
        st.read_raw()
    assert src.lookups == 0 and set(src.sizes_given) <= set(sizes)
    src2 = FakeClient()
    st2 = stream(gs(shards), src2, cycle=3, block=5, shuffle_buffer=1)
    for _ in range(60):
        st2.read_raw()
    assert src2.lookups == len(src2.sizes_given) > 0


def test_resume_at_an_offset_reads_the_same_tail(shards):
    size = os.path.getsize(shards[1])
    off = next(o for _, o, _ in S.iter_frames(open(shards[1], "rb")) if o > 0)
    want = [(i, o) for i, o, _ in S.iter_frames(open(shards[1], "rb"))][1:]
    src = FakeClient()
    h = src.open("gs://" + shards[1], off, size)
    got = [(i, o) for i, o, _ in S.iter_frames(h[0], offset=off, ordinal=1)]
    assert got == want and src.finish(h) is None


def test_local_paths_fall_back_to_the_cli_source(shards):
    src = S.GcsClientSource()
    h = src.open(shards[0], 0)
    assert h[1] is None and h[0].read(4) and src.finish(h) is None
    src.close(h)


def test_make_byte_source_by_name_and_environment(monkeypatch):
    assert type(S.make_byte_source("cli")) is S.LocalGcloudSource
    assert type(S.make_byte_source("client")) is S.GcsClientSource
    monkeypatch.setenv("OPENEMBED_GCS_CLIENT", "1")
    assert type(S.make_byte_source("auto")) is S.GcsClientSource
    monkeypatch.delenv("OPENEMBED_GCS_CLIENT")
    assert type(S.make_byte_source("auto")) is S.LocalGcloudSource
    with pytest.raises(ValueError):
        S.make_byte_source("gfile")


def test_the_byte_source_is_not_a_data_knob():
    """Every source yields the same bytes, so switching it must not change the fingerprint (resume keeps working)."""
    assert "byte_source" not in LoaderConfig().data_knobs()
    assert LoaderConfig(byte_source="client").data_knobs() == LoaderConfig(byte_source="cli").data_knobs()
