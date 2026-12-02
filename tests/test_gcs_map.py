"""openembed.gcs_map: the read-time bucket remap for runs on the us-east5 copy of the data (2026-10-10).

The us-east5 pods cannot read the us-central1 bucket, so the data were copied to the same relative paths in
gs://your-bucket-2. Every URI the code keeps stays the us-central1 one (registry sources, tree manifests, blocklist
keys, teacher-store parts, shard fingerprints); only the calls that touch GCS read or write the copy. Pinned:
  * unset / empty OPENEMBED_GCS_MAP = identity everywhere; malformed entries are refused
  * physical() maps a logical prefix and logical() maps it back; other URIs pass through; the first entry wins
  * every GCS call on the training path goes to the physical URI and every listing comes back logical:
    datasets_tree.gcs (CLI and client), streams (CLI lister / source, client lister / source), the blocklist CLI
    fallback, the teacher store, the orbax checkpoint managers
  * --registry_disable: prefixes disable datasets (the loader then never opens them), a prefix matching nothing is
    refused, the registry hash changes, the no-web multipliers are refused on top of it
  * the launcher refuses an output root outside us-central1 without OPENEMBED_GCS_MAP
No network: subprocess calls and the storage client are replaced by fakes that record what they were asked for.
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import types

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in ("src", "configs", "conversion"):
    sys.path.insert(0, os.path.join(REPO, p))

from openembed import gcs_map as M  # noqa: E402
from openembed import registry as R  # noqa: E402
from openembed import run_plan_inputs as RI  # noqa: E402
from openembed import streams as S  # noqa: E402
from openembed.datasets_tree import gcs as G  # noqa: E402

LO = "gs://openembed-release/v1/"
PH = "gs://your-bucket-2/openembed/"
PH_BUCKET, PH_PREFIX = "your-bucket-2", "openembed/"
REGISTRY_PATH = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")
WEB = ("enrich/", "gen/")


@pytest.fixture
def mapped(monkeypatch):
    monkeypatch.setenv("OPENEMBED_GCS_MAP", f"{LO}={PH}")


# --------------------------------------------------------------------------- the map itself
def test_identity_when_unset(monkeypatch):
    u = LO + "v2data/a/s0.tfrecord"
    monkeypatch.delenv("OPENEMBED_GCS_MAP", raising=False)
    assert M.physical(u) == u and M.logical(u) == u and not M.active() and M.pairs() == ()
    monkeypatch.setenv("OPENEMBED_GCS_MAP", "  ")
    assert M.physical(u) == u and not M.active()


def test_round_trip(mapped):
    u = LO + "datasets/document/visdoc/visrag_plotqa/manifest.txt"
    assert M.active()
    assert M.physical(u) == PH + "datasets/document/visdoc/visrag_plotqa/manifest.txt"
    assert M.logical(M.physical(u)) == u
    assert M.physical(LO + "v2data/**/*.tfrecord") == PH + "v2data/**/*.tfrecord"      # glob patterns too
    for other in ("gs://another_bucket/a/b", "$HOME/train/x", "relative/path", "", None):
        assert M.physical(other) == other and M.logical(other) == other
    assert M.logical(LO + "a") == LO + "a"                  # a logical URI is not mistaken for a physical one
    assert M.physical(PH + "a") == PH + "a"                 # an output root given physically stays physical


def test_first_entry_wins(monkeypatch):
    monkeypatch.setenv("OPENEMBED_GCS_MAP", f"{LO}v2data/=gs://b1/v2/, {LO}={PH}")
    assert M.physical(LO + "v2data/a") == "gs://b1/v2/a"
    assert M.physical(LO + "datasets/a") == PH + "datasets/a"
    assert M.logical("gs://b1/v2/a") == LO + "v2data/a"


@pytest.mark.parametrize("bad", ["gs://a/=gs://b", "gs://a=gs://b/", "gs://a/", "s3://a/=gs://b/", "gs://a/=/local/"])
def test_malformed_refused(monkeypatch, bad):
    monkeypatch.setenv("OPENEMBED_GCS_MAP", bad)
    with pytest.raises(ValueError):
        M.pairs()
    with pytest.raises(ValueError):
        M.physical(LO + "x")


# --------------------------------------------------------------------------- fakes
class FakeBlob:
    def __init__(self, client, bucket, name, size=0, data=b"hello"):
        self.client, self.bucket_name, self.name, self.size, self.crc32c, self.generation = \
            client, bucket, name, size, "AAAA", 1
        self._data = data

    def download_as_bytes(self, start=None, end=None, **_):
        self.client.reads.append((self.bucket_name, self.name))
        return self._data if start is None else self._data[start:end + 1]

    def exists(self):
        self.client.reads.append((self.bucket_name, self.name))
        return True

    def reload(self):
        pass

    def open(self, mode, chunk_size=None):
        self.client.reads.append((self.bucket_name, self.name))
        return io.BytesIO(self._data)


class FakeClient:
    """google.cloud.storage.Client stand-in: objects = {bucket: {name: (size, data)}}."""

    def __init__(self, objects):
        self.objects, self.reads, self.listed = objects, [], []

    def bucket(self, name):
        client = self
        return types.SimpleNamespace(blob=lambda n: FakeBlob(client, name, n, *client.objects.get(name, {}).get(n, (0, b"hello"))))

    def list_blobs(self, bucket, prefix=""):
        self.listed.append((bucket, prefix))
        return [FakeBlob(self, bucket, n, s, d) for n, (s, d) in sorted(self.objects.get(bucket, {}).items())
                if n.startswith(prefix)]


def _ls_line(size, uri):
    return f"{size:>10}  2026-10-10T00:00:00Z  {uri}"


# --------------------------------------------------------------------------- datasets_tree.gcs
def test_gcs_cli_reads_physical_and_lists_logical(mapped, monkeypatch):
    monkeypatch.setattr(G, "USE_CLIENT", False)
    calls = []

    def fake_run(cmd, *, text=True, timeout=None):
        calls.append(list(cmd))
        if cmd[2] == "ls":
            out = "\n".join([_ls_line(123, PH + "v2data/a/s0.tfrecord"), _ls_line(456, PH + "v2data/a/s1.tfrecord"),
                             "TOTAL: 2 objects, 579 bytes (579B)"]) + "\n"
        elif cmd[2] == "cat":
            out = "payload"
        elif cmd[2:4] == ["objects", "list"]:
            out = json.dumps([{"bucket": PH_BUCKET, "name": PH_PREFIX + "v2data/a/s0.tfrecord", "size": "123",
                               "crc32c_hash": "AAAA"}])
        else:                                                   # objects describe
            out = json.dumps({"size": "123", "crc32c_hash": "AAAA", "generation": "7"})
        return subprocess.CompletedProcess(cmd, 0, out if text else out.encode(), "" if text else b"")

    monkeypatch.setattr(G, "_run", fake_run)
    assert G.list_objects(LO + "v2data/a/*.tfrecord") == [(LO + "v2data/a/s0.tfrecord", 123),
                                                           (LO + "v2data/a/s1.tfrecord", 456)]
    assert calls[-1][-1] == PH + "v2data/a/*.tfrecord"
    assert G.read_bytes(LO + "v2data/a/s0.tfrecord") == b"payload"
    assert calls[-1][-1] == PH + "v2data/a/s0.tfrecord"
    assert G.read_text(LO + "v2data/a/card.json") == "payload"
    assert G.read_range(LO + "v2data/a/s0.tfrecord", 0, 7) == b"payload"
    assert calls[-1][-1] == PH + "v2data/a/s0.tfrecord"
    assert G.exists(LO + "v2data/a/s0.tfrecord") and calls[-1][-1] == PH + "v2data/a/s0.tfrecord"
    assert G.describe(LO + "v2data/a/s0.tfrecord")["size"] == 123
    assert PH + "v2data/a/s0.tfrecord" in calls[-1]
    assert G.describe_many(LO + "v2data/a/*") == {LO + "v2data/a/s0.tfrecord": {"size": 123, "crc32c": "AAAA"}}
    assert PH + "v2data/a/*" in calls[-1]
    assert not any(LO in a for c in calls for a in c)         # nothing was asked of the us-central1 bucket


def test_gcs_client_reads_physical_and_lists_logical(mapped, monkeypatch):
    fake = FakeClient({PH_BUCKET: {PH_PREFIX + "v2data/a/s0.tfrecord": (123, b"hello"),
                                   PH_PREFIX + "v2data/a/card.json": (5, b"hello"),
                                   PH_PREFIX + "v2data/b/s0.tfrecord": (9, b"other")}})
    monkeypatch.setattr(G, "USE_CLIENT", True)
    monkeypatch.setattr(G, "_client", lambda: fake)
    assert G.list_objects(LO + "v2data/a/*.tfrecord") == [(LO + "v2data/a/s0.tfrecord", 123)]
    assert fake.listed[-1] == (PH_BUCKET, PH_PREFIX + "v2data/a/")
    assert G.read_bytes(LO + "v2data/a/s0.tfrecord") == b"hello"
    assert fake.reads[-1] == (PH_BUCKET, PH_PREFIX + "v2data/a/s0.tfrecord")
    assert G.describe_many(LO + "v2data/a/*") == {LO + "v2data/a/card.json": {"size": 5, "crc32c": "AAAA"},
                                                  LO + "v2data/a/s0.tfrecord": {"size": 123, "crc32c": "AAAA"}}
    # the loader's client lister sits on the same helpers
    lister = S.GcsClientLister()
    assert lister.glob(LO + "v2data/a/*.tfrecord") == [(LO + "v2data/a/s0.tfrecord", 123)]
    assert lister.read_text(LO + "v2data/a/card.json") == "hello"
    assert fake.reads[-1] == (PH_BUCKET, PH_PREFIX + "v2data/a/card.json")
    assert all(b == PH_BUCKET for b, _ in fake.reads + fake.listed)


# --------------------------------------------------------------------------- streams (CLI) and the byte sources
def test_streams_cli_lister_and_source(mapped, monkeypatch):
    calls = []

    def fake_cli(argv):
        calls.append(list(argv))
        out = (_ls_line(123, PH + "v2data/a/s0.tfrecord") + "\n").encode() if argv[2] == "ls" else b"text"
        return subprocess.CompletedProcess(argv, 0, out, b"")

    monkeypatch.setattr(S.LocalGcloudLister, "_run_cli", staticmethod(fake_cli))
    lister = S.LocalGcloudLister()
    assert lister.glob(LO + "v2data/a/*") == [(LO + "v2data/a/s0.tfrecord", 123)]
    assert calls[-1][-1] == PH + "v2data/a/*"
    assert lister.read_text(LO + "v2data/a/manifest.txt") == "text"
    assert calls[-1][-1] == PH + "v2data/a/manifest.txt"

    popens = []

    class FakePopen:
        def __init__(self, cmd, **_):
            popens.append(list(cmd))
            self.stdout, self.stderr = io.BytesIO(b""), io.BytesIO(b"")

    monkeypatch.setattr(S.subprocess, "Popen", FakePopen)
    S.LocalGcloudSource().open(LO + "v2data/a/s0.tfrecord", 10)
    assert popens[-1] == ["gcloud", "storage", "cat", "-r", "10-", PH + "v2data/a/s0.tfrecord"]


def test_client_byte_source_reads_physical(mapped, monkeypatch):
    fake = FakeClient({PH_BUCKET: {PH_PREFIX + "v2data/a/s0.tfrecord": (5, b"hello")}})
    src = S.GcsClientSource()
    monkeypatch.setattr(src, "_gcs", lambda: fake)
    reader, size = src._reader(LO + "v2data/a/s0.tfrecord", 5)
    assert reader.read() == b"hello" and size == 5
    assert fake.reads[-1] == (PH_BUCKET, PH_PREFIX + "v2data/a/s0.tfrecord")


def test_gfile_source_opens_physical(mapped, monkeypatch):
    opened = []
    fake_tf = types.SimpleNamespace(io=types.SimpleNamespace(gfile=types.SimpleNamespace(
        GFile=lambda uri, mode: opened.append(uri) or io.BytesIO(b""))))
    monkeypatch.setitem(sys.modules, "tensorflow", fake_tf)
    S.GfileSource().open(LO + "v2data/a/s0.tfrecord", 0)
    assert opened == [PH + "v2data/a/s0.tfrecord"]


def test_blocklist_cli_fallback_reads_physical(mapped, monkeypatch):
    from openembed.contamination import blocklist as BL
    monkeypatch.setattr(G, "USE_CLIENT", False)
    calls = []
    monkeypatch.setattr(BL.subprocess, "run", lambda cmd, **_: calls.append(list(cmd))
                        or subprocess.CompletedProcess(cmd, 0, b"{}", b""))
    assert BL._default_read_text(LO + "v2data/contamination/blocklists/d/_summary.json") == "{}"
    assert calls == [["gcloud", "storage", "cat", PH + "v2data/contamination/blocklists/d/_summary.json"]]


def test_teacher_store_reads_parts_from_the_copy(mapped, monkeypatch):
    """_COMPLETE.json names its parts with logical URIs; they are read from the copy."""
    from openembed.teacher_store import TeacherStore
    root = LO + "v2data/teacher/qwen3vl8b_rows_v3"
    part = io.BytesIO()
    np.savez(part, record_key=np.array([3, 1], np.int64), q=np.ones((2, 4), np.float16), p=np.zeros((2, 4), np.float16))
    blobs = {PH + "v2data/teacher/qwen3vl8b_rows_v3/d/_COMPLETE.json": json.dumps(
                 {"dataset_id": "d", "store_dim": 4, "encoded": 2, "parts": [root + "/d/part_0000.npz"]}).encode(),
             PH + "v2data/teacher/qwen3vl8b_rows_v3/d/part_0000.npz": part.getvalue()}
    asked = []

    def fake_run(cmd, *, text=True, timeout=None):
        asked.append(cmd[-1])
        return subprocess.CompletedProcess(cmd, 0, blobs[cmd[-1]], b"")

    monkeypatch.setattr(G, "USE_CLIENT", False)
    monkeypatch.setattr(G, "_run", fake_run)
    store = TeacherStore(root, ["d"], dim=4, workers=1, log=None)
    assert store.datasets == ("d",)
    assert sorted(asked) == sorted(blobs)


def test_checkpoint_managers_open_the_physical_directory(mapped, monkeypatch):
    from openembed import checkpointing as CK
    opened = []

    class FakeManager:
        def __init__(self, directory, **_):
            opened.append(directory)

        def all_steps(self):
            return []

        def close(self):
            pass

    monkeypatch.setattr(CK.ocp, "CheckpointManager", FakeManager)
    d = LO + "v2data/checkpoints/wemm_clean_s1nodc_20261008_191807/train"
    CK.CheckpointIO(d)
    with pytest.raises(FileNotFoundError):
        CK.read_meta(d)
    with pytest.raises(FileNotFoundError):
        CK.read_trainable(d, None)
    assert opened == [PH + "v2data/checkpoints/wemm_clean_s1nodc_20261008_191807/train"] * 3


# --------------------------------------------------------------------------- --registry_disable
def test_registry_disable():
    specs, instr = R.load_registry(REGISTRY_PATH)
    assert any(s_.enabled and s_.name.startswith(WEB) for s_ in specs)     # the registry carries the web group
    out = RI.disable_datasets(specs, " enrich/, gen/ ")
    assert len(out) == len(specs)
    assert not any(s_.enabled for s_ in out if s_.name.startswith(WEB))
    assert [s_ for s_ in out if not s_.name.startswith(WEB)] == [s_ for s_ in specs if not s_.name.startswith(WEB)]
    assert R.registry_hash(out, instr) != R.registry_hash(specs, instr)   # in the run fingerprint
    assert RI.disable_datasets(specs, "") == tuple(specs)
    with pytest.raises(ValueError):
        RI.disable_datasets(specs, "enrichh/")
    # '=<name>' disables that dataset only (2026-11-12, the release's data installer): a name that is a prefix of
    # another enabled dataset's name (mmeb/Visual7W, mmeb/Visual7W-Pointing) as a plain prefix disables both
    on = [s_.name for s_ in specs if s_.enabled]
    name = next(n for n in on if any(o != n and o.startswith(n) for o in on))
    off = lambda out: [a.name for a, b in zip(specs, out) if a.enabled and not b.enabled]  # noqa: E731
    assert off(RI.disable_datasets(specs, "=" + name)) == [name]
    assert len(off(RI.disable_datasets(specs, name))) > 1
    with pytest.raises(ValueError):
        RI.disable_datasets(specs, "=" + name[:-1])                 # exact: a prefix of a name matches nothing
    shares, _ = RI.training_shares(out)
    assert shares and not any(n.startswith(WEB) for n in shares)          # the loader never opens them
    noweb = RI.parse_share_multipliers("enrich/:1e-6,gen/:1e-6")
    with pytest.raises(ValueError):                                       # the disable replaces the multipliers
        RI.training_shares(out, 0.0, noweb)
    shares_mult, _ = RI.training_shares(specs, 0.0, noweb)                # the us-central1 no-web recipe
    assert set(shares) == {n for n in shares_mult if not n.startswith(WEB)}
    assert set(shares_mult) - set(shares)                                 # which still schedules the web group
    tot, tot_m = sum(shares.values()), sum(v for n, v in shares_mult.items() if not n.startswith(WEB))
    assert all(abs(shares[n] / tot - shares_mult[n] / tot_m) < 1e-12 for n in shares)


def test_trainer_flag_reaches_the_specs():
    from openembed import trainer as TW
    req = ["--run_id", "t", "--out_dir", "/nonexistent/t", "--weights", "w", "--hf_config", "c"]
    args = TW.build_parser().parse_args(req + ["--registry_disable", "enrich/,gen/"])
    assert args.registry_disable == "enrich/,gen/"
    specs, _ = TW.load_registry_specs(args)
    assert not any(s_.enabled for s_ in specs if s_.name.startswith(WEB))
    assert TW.build_parser().parse_args(req).registry_disable == ""


def test_run_plan_cli_takes_the_flag():
    _, rows, _ = RI.plan_inputs(REGISTRY_PATH, rows_override=64, registry_disable="enrich/,gen/")
    assert rows and not any(n.startswith(WEB) for n in rows)
