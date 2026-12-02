"""GcsClientLister: local globs / files behave like LocalGcloudLister; gs:// listing and text reads go through the
google-cloud-storage helpers with retries on transient errors and None on not-found; the loader picks it when the
byte source is the client; DatasetBlocklist's default reader uses the client under OPENEMBED_GCS_CLIENT=1."""
from __future__ import annotations

import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(os.path.dirname(_HERE), "src"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from openembed import streams as S  # noqa: E402
from openembed.datasets_tree import gcs as G  # noqa: E402


def test_local_paths_match_the_cli_lister(tmp_path):
    for i in range(3):
        (tmp_path / f"shard-{i}.tfrecord").write_bytes(b"x" * (i + 1))
    (tmp_path / "manifest.txt").write_text("a\nb\n")
    cl, cli = S.GcsClientLister(), S.LocalGcloudLister()
    assert cl.glob(str(tmp_path / "shard-*.tfrecord")) == cli.glob(str(tmp_path / "shard-*.tfrecord"))
    assert cl.read_text(str(tmp_path / "manifest.txt")) == "a\nb\n"
    assert cl.read_text(str(tmp_path / "missing.txt")) is None


def test_gcs_listing_and_reads_use_the_client_with_retries(monkeypatch):
    calls = {"list": 0, "read": 0}

    def fake_list(pattern):
        calls["list"] += 1
        if calls["list"] == 1:
            raise ConnectionError("transient")
        return [("gs://b/d/shard-1", 10, "crc"), ("gs://b/d/shard-0", 5, "crc")]

    class _Blob:
        def __init__(self, uri):
            self.uri = uri

        def download_as_bytes(self):
            calls["read"] += 1
            if self.uri.endswith("missing.json"):
                from google.api_core.exceptions import NotFound
                raise NotFound("nope")
            if calls["read"] == 1:
                raise ConnectionError("transient")
            return b"hello"

    monkeypatch.setattr(G, "_client_list", fake_list)
    monkeypatch.setattr(G, "_blob", lambda uri: _Blob(uri))
    monkeypatch.setattr(S.GcsClientLister, "_BACKOFF", 0.0)
    cl = S.GcsClientLister()
    assert cl.glob("gs://b/d/shard-*") == [("gs://b/d/shard-1", 10), ("gs://b/d/shard-0", 5)] and calls["list"] == 2
    assert cl.read_text("gs://b/d/card.json") == "hello" and calls["read"] == 2
    assert cl.read_text("gs://b/d/missing.json") is None

    def always_fail(pattern):
        raise ConnectionError("down")

    monkeypatch.setattr(G, "_client_list", always_fail)
    with pytest.raises(S.StreamError):
        cl.glob("gs://b/d/x-*")


def test_default_lister_follows_the_byte_source():
    assert isinstance(S.default_lister(S.GcsClientSource()), S.GcsClientLister)
    assert isinstance(S.default_lister(S.LocalGcloudSource()), S.LocalGcloudLister)


def test_blocklist_default_reader_uses_the_client_when_the_launcher_says_so(monkeypatch, tmp_path):
    from openembed.contamination import blocklist as BL
    monkeypatch.setattr(G, "USE_CLIENT", True)
    monkeypatch.setattr(G, "read_text", lambda uri: "from-client" if uri.startswith("gs://") else None)
    assert BL._default_read_text("gs://b/x/_summary.json") == "from-client"
    (tmp_path / "s.json").write_text("{}")
    assert BL._default_read_text(str(tmp_path / "s.json")) == "{}"
    assert BL._default_read_text(str(tmp_path / "nope.json")) is None
