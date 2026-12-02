"""A job of several TPU slices (multislice): host index, host count and the order of the devices on the mesh.

Two slices of 8 hosts are 16 processes; every slice numbers its workers 0..7, so everything that is "per host"
(GCS output directory, stage barrier, shard split, the device block of the mesh) must use the index INSIDE THE JOB."""
from __future__ import annotations

import dataclasses
import os
import re
import stat
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import trainer as TW  # noqa: E402

SCRIPT = os.path.join(REPO, "scripts", "host_index.sh")
LAUNCHER = os.path.join(REPO, "scripts", "train_multihost.sh")
ONE_SLICE_ENV = "ACCELERATOR_TYPE: 'v5p-64'\nHOST_BOUNDS: '1,2,4'\nNODE_ID: 'a v5p-64 pod'\n"
ENDPOINTS_8 = ",".join(f"unknown:unknown:10.128.0.{i}" for i in range(2, 10))


def host_index(tmp_path, hostname: str, tpu_env: str | None, endpoints: str | None, **env) -> dict:
    """Run the script with a fake `hostname` and a fake metadata server (`curl`)."""
    bin_dir = tmp_path / "bin"
    md = tmp_path / "md"
    bin_dir.mkdir(exist_ok=True)
    md.mkdir(exist_ok=True)
    for name, text in (("tpu-env", tpu_env), ("worker-network-endpoints", endpoints)):
        if text is not None:
            (md / name).write_text(text)
        elif (md / name).exists():
            (md / name).unlink()
    (bin_dir / "hostname").write_text(f"#!/bin/bash\necho {hostname}\n")
    (bin_dir / "curl").write_text(
        "#!/bin/bash\n# the last argument is the URL; its last path element names the attribute\n"
        f'f="{md}/${{@: -1}}"; f="{md}/$(basename "${{@: -1}}")"\n'
        '[ -f "$f" ] || exit 22\ncat "$f"\n')
    for f in ("hostname", "curl"):
        os.chmod(bin_dir / f, os.stat(bin_dir / f).st_mode | stat.S_IEXEC)
    keep = {k: v for k, v in os.environ.items()
            if not k.startswith(("OPENEMBED_", "MEGASCALE_")) and k != "N_HOSTS"}
    e = dict(keep, PATH=f"{bin_dir}:{os.environ['PATH']}", **{k: str(v) for k, v in env.items()})
    r = subprocess.run(["bash", SCRIPT], capture_output=True, text=True, env=e, timeout=60)
    assert r.returncode == 0, r.stderr
    return dict(kv.split("=", 1) for kv in r.stdout.split())


def test_one_slice_is_what_it_was(tmp_path):
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-3", ONE_SLICE_ENV, ENDPOINTS_8)
    assert got == {"HOSTIDX": "3", "N_HOSTS": "8", "SLICE_ID": "0", "N_SLICES": "1", "HOSTS_PER_SLICE": "8", "WORKER": "3"}


def test_two_slices_number_their_hosts_inside_the_job(tmp_path):
    seen = set()
    for slice_id in (0, 1):
        env = ONE_SLICE_ENV + (f"MEGASCALE_COORDINATOR_ADDRESS: '<ip>'\nMEGASCALE_NUM_SLICES: '2'\n"
                               f"MEGASCALE_PORT: '8080'\nMEGASCALE_SLICE_ID: '{slice_id}'\n")
        for worker in range(8):
            got = host_index(tmp_path, f"t1v-n-{'ab' if slice_id else 'cd'}12-w-{worker}", env, ENDPOINTS_8)
            assert got["N_HOSTS"] == "16" and got["N_SLICES"] == "2" and got["SLICE_ID"] == str(slice_id)
            # jax/_src/clusters/cloud_tpu_cluster.py: process id = id inside the slice + slice id * processes per slice
            assert int(got["HOSTIDX"]) == worker + slice_id * 8
            seen.add(got["HOSTIDX"])
    assert seen == {str(i) for i in range(16)}


def test_without_metadata_it_is_the_single_slice_it_was_written_on(tmp_path):
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-5", None, None)
    assert (got["HOSTIDX"], got["N_HOSTS"], got["HOSTS_PER_SLICE"]) == ("5", "8", "8")
    assert host_index(tmp_path, "my-laptop", None, None)["HOSTIDX"] == "x"


def test_the_environment_overrides_the_metadata(tmp_path):
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-3", ONE_SLICE_ENV, ENDPOINTS_8, OPENEMBED_SLICE_ID=1, OPENEMBED_N_SLICES=2,
                     OPENEMBED_HOSTS_PER_SLICE=16)
    assert (got["HOSTIDX"], got["N_HOSTS"]) == ("19", "32")
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-3", ONE_SLICE_ENV, ENDPOINTS_8, N_HOSTS=4)
    assert (got["HOSTIDX"], got["N_HOSTS"]) == ("3", "4")


def test_slices_joined_by_hand_are_named_by_the_environment(tmp_path):
    """Two slices created one by one carry no MEGASCALE_* in their metadata; the launcher passes them in the
    environment, where JAX and the TPU runtime read them first."""
    for slice_id, host in ((0, "t1v-n-f1d2973e-w-6"), (1, "t1v-n-92522642-w-6")):
        got = host_index(tmp_path, host, ONE_SLICE_ENV, ENDPOINTS_8, MEGASCALE_NUM_SLICES=2,
                         MEGASCALE_SLICE_ID=slice_id, MEGASCALE_COORDINATOR_ADDRESS="<ip>")
        assert (got["HOSTIDX"], got["N_HOSTS"], got["SLICE_ID"]) == (str(6 + 8 * slice_id), "16", str(slice_id))
    # the environment wins over the metadata, and WEMM_* over both
    env = ONE_SLICE_ENV + "MEGASCALE_NUM_SLICES: '4'\nMEGASCALE_SLICE_ID: '3'\n"
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-1", env, ENDPOINTS_8, MEGASCALE_NUM_SLICES=2, MEGASCALE_SLICE_ID=1)
    assert (got["HOSTIDX"], got["N_HOSTS"]) == ("9", "16")
    got = host_index(tmp_path, "t1v-n-f1d2973e-w-1", env, ENDPOINTS_8, MEGASCALE_NUM_SLICES=2, MEGASCALE_SLICE_ID=1,
                     OPENEMBED_SLICE_ID=0, OPENEMBED_N_SLICES=1)
    assert (got["HOSTIDX"], got["N_HOSTS"]) == ("1", "8")


def test_the_launcher_takes_both_from_the_script():
    text = open(LAUNCHER).read()
    assert '. "$REPO/scripts/host_index.sh"' in text
    assert not re.search(r"^N_HOSTS=8\b", text, re.M) and not re.search(r"^HOSTIDX=\$\(hostname", text, re.M)
    assert "TRAIN_STEPS * N_HOSTS *" in text and "TRAIN_STEPS * 8 *" not in text
    assert text.index("host_index.sh") < text.index('GCS="$GCSROOT/_train_mh/$RUN_ID/h$HOSTIDX"')


# --------------------------------------------------------------------------- the mesh
@dataclasses.dataclass(frozen=True)
class Dev:
    id: int
    process_index: int
    slice_index: int = 0


@dataclasses.dataclass(frozen=True)
class PlainDev:                                  # a device without slice_index (CPU)
    id: int
    process_index: int


def blocks(devs):
    """process index of every mesh position, runs collapsed: contiguous hosts give one entry per host"""
    out = []
    for d in devs:
        if not out or out[-1] != d.process_index:
            out.append(d.process_index)
    return out


def test_one_slice_keeps_the_order_jax_gives():
    devs = [Dev(i, p) for p in (3, 0, 2, 1) for i in (p * 4 + 1, p * 4, p * 4 + 3, p * 4 + 2)]
    assert TW.job_devices(devs) == devs
    plain = [PlainDev(1, 0), PlainDev(0, 0)]
    assert TW.job_devices(plain) == plain


def test_two_slices_are_laid_out_slice_by_slice_and_host_by_host():
    # what the runtime may hand out: the two slices interleaved
    devs = [Dev(id=s * 100 + p * 4 + c, process_index=s * 8 + p, slice_index=s)
            for c in range(4) for p in range(8) for s in (1, 0)]
    got = TW.job_devices(devs)
    assert sorted(got, key=lambda d: d.id) == sorted(devs, key=lambda d: d.id) and len(got) == 64
    assert [d.slice_index for d in got] == [0] * 32 + [1] * 32
    assert blocks(got) == list(range(16))                      # every host is one contiguous block, in process order
    assert [d.id for d in got[:4]] == [0, 1, 2, 3] and [d.id for d in got[32:36]] == [100, 101, 102, 103]
    assert TW.job_devices(got) == got
    assert devs[0].slice_index == 1                            # the input was not sorted in place
