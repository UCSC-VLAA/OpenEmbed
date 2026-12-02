"""openembed.diskfull: a full disk costs log lines, never the run.

The fakes below fail ONE stream / ONE file descriptor with ENOSPC; the Linux tests write to /dev/full, the kernel's
own "disk is full" device, through the same code the trainer runs (``trainer.log`` after ``install_stdio``)."""
from __future__ import annotations

import errno
import io
import json
import os
import re
import subprocess
import sys
import textwrap

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import diskfull as DF  # noqa: E402
from openembed.tools import hbm_sampler as HS  # noqa: E402

DEV_FULL = "/dev/full"
needs_dev_full = pytest.mark.skipif(not os.path.exists(DEV_FULL), reason="/dev/full exists on Linux only")


class Flaky(io.StringIO):
    """A text stream whose write and flush fail with ``err`` while ``full`` is set."""

    def __init__(self, err: int = errno.ENOSPC):
        super().__init__()
        self.full, self.err = False, err

    def write(self, text):
        if self.full:
            raise OSError(self.err, os.strerror(self.err))
        return super().write(text)

    def flush(self):
        if self.full:
            raise OSError(self.err, os.strerror(self.err))


class Disk:
    """``os.write`` for ONE file: ``room`` more bytes fit (None = no limit), then ENOSPC. Other descriptors are
    passed through, so pytest's own writes are not touched."""

    def __init__(self, writer, err: int = errno.ENOSPC):
        self.writer, self.err, self.room, self.real = writer, err, None, os.write

    def __call__(self, fd, data):
        if fd != self.writer.fd or self.room is None:
            return self.real(fd, data)
        if self.room <= 0:
            raise OSError(self.err, os.strerror(self.err))
        n = min(self.room, len(data))
        self.room -= n
        return self.real(fd, data[:n])


def read(path) -> str:
    with open(path) as f:
        return f.read()


# --------------------------------------------------------------------------- the switch
def test_switch(monkeypatch):
    monkeypatch.delenv("OPENEMBED_DISK_FULL_TOLERANT", raising=False)
    assert DF.enabled()
    for off in ("0", "false", "No"):
        monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", off)
        assert not DF.enabled()
    monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", "1")
    assert DF.enabled()
    assert DF.is_disk_full(OSError(errno.ENOSPC, "x")) and DF.is_disk_full(OSError(errno.EDQUOT, "x"))
    assert not DF.is_disk_full(OSError(errno.EIO, "x")) and not DF.is_disk_full(ValueError("x"))


# --------------------------------------------------------------------------- stdout / stderr
def test_stream_drops_what_a_full_disk_refuses_and_says_so_afterwards():
    raw = Flaky()
    s = DF.TolerantStream(raw, "stdout")
    assert s.write("a\n") == 2
    raw.full = True
    assert s.write("b\n") == 2 and s.write("c\n") == 2          # the caller sees a normal write
    s.flush()
    s.writelines(["d\n"])
    assert (s.dropped, s.dropped_total) == (3, 3) and raw.getvalue() == "a\n"
    raw.full = False
    s.write("e\n")
    s.flush()
    lines = raw.getvalue().split("\n")
    assert lines[0] == "a" and lines[1] == "" and lines[3] == "e"   # the notice starts on a line of its own
    assert re.fullmatch(r"\[disk full\] 3 write\(s\) to stdout dropped between \d\d:\d\d:\d\d and \d\d:\d\d:\d\d", lines[2])
    assert (s.dropped, s.dropped_total, s.since) == (0, 3, None)
    s.write("f\n")
    assert raw.getvalue().count("[disk full]") == 1


def test_stream_raises_every_other_error():
    raw = Flaky(err=errno.EIO)
    s = DF.TolerantStream(raw, "stdout")
    raw.full = True
    with pytest.raises(OSError) as e:
        s.write("a\n")
    assert e.value.errno == errno.EIO
    with pytest.raises(OSError):
        s.flush()
    assert s.dropped == 0


def test_stream_is_the_wrapped_stream_otherwise():
    raw = Flaky()
    s = DF.TolerantStream(raw, "stderr")
    print("x", 1, file=s, flush=True)
    assert s.getvalue() == "x 1\n" and s.closed is False and s.writable()


def run(code: str, stdout=None, **env):
    e = {k: v for k, v in os.environ.items() if k != "OPENEMBED_DISK_FULL_TOLERANT"}
    e.update(PYTHONPATH=os.path.join(REPO, "src"), PYTHONUNBUFFERED="1", **env)     # unbuffered, as the launcher runs it
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], stdout=stdout or subprocess.PIPE,
                          stderr=subprocess.PIPE, text=True, env=e, timeout=120)


def test_install_wraps_both_streams_once():
    r = run("""
        import sys
        from openembed import diskfull as DF
        a = DF.install_stdio()
        b = DF.install_stdio()
        print(a, b, type(sys.stdout).__name__, type(sys.stderr).__name__, sys.stdout.fileno())
    """)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip() == ("{'enabled': True, 'wrapped': ['stdout', 'stderr']} {'enabled': True, 'wrapped': []} "
                                "TolerantStream TolerantStream 1")
    r = run("""
        import sys
        from openembed import diskfull as DF
        print(DF.install_stdio(), type(sys.stdout).__name__)
    """, OPENEMBED_DISK_FULL_TOLERANT="0")
    assert r.returncode == 0 and r.stdout.strip() == "{'enabled': False, 'wrapped': []} TextIOWrapper"


LOG_ON_A_FULL_DISK = """
    import sys
    from openembed import diskfull as DF, trainer as TW
    print(DF.install_stdio(), file=sys.__stderr__)
    for i in range(3):
        TW.log(f"step {i}")
    print("dropped", getattr(sys.stdout, "dropped_total", None) , file=sys.__stderr__)
"""


@needs_dev_full
def test_the_trainer_log_survives_a_full_disk():
    with open(DEV_FULL, "w") as full:
        r = run(LOG_ON_A_FULL_DISK, stdout=full)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "'wrapped': ['stdout', 'stderr']" in r.stderr and "Traceback" not in r.stderr
    assert int(r.stderr.strip().rsplit("dropped ", 1)[1]) >= 3


@needs_dev_full
def test_without_the_switch_the_same_log_line_ends_the_process():
    """What the switch is for: this is the failure a run died of before (and the proof that the test above tests)."""
    with open(DEV_FULL, "w") as full:
        r = run(LOG_ON_A_FULL_DISK, stdout=full, OPENEMBED_DISK_FULL_TOLERANT="0")
    assert r.returncode != 0 and "No space left on device" in r.stderr


# --------------------------------------------------------------------------- metrics.jsonl
def test_lines_wait_in_memory_and_go_out_in_order(tmp_path, monkeypatch):
    said = []
    path = str(tmp_path / "metrics.jsonl")
    w = DF.TolerantLines(path, log=said.append)
    disk = Disk(w)
    monkeypatch.setattr(DF.os, "write", disk)
    assert w.write('{"step": 0}') is True                       # the newline is added
    disk.room = 5
    assert w.write('{"step": 1}\n') is False                    # 5 of 12 bytes fit: the rest waits
    assert w.write('{"step": 2}\n') is False
    assert read(path) == '{"step": 0}\n{"ste' and w.head_is_rest and len(w.pending) == 2 and not said
    disk.room = 0
    assert w.write('{"step": 3}\n') is False
    disk.room = None                                            # somebody made room
    assert w.write('{"step": 4}\n') is True
    assert [json.loads(line)["step"] for line in read(path).splitlines()] == [0, 1, 2, 3, 4]
    assert (w.pending_bytes, len(w.pending), w.lost, w.head_is_rest) == (0, 0, 0, False)
    assert len(said) == 1 and re.fullmatch(r"metrics\.jsonl: the disk was full from \d\d:\d\d:\d\d to \d\d:\d\d:\d\d; "
                                           r"3 line\(s\) were held in memory and are written now \(0 lost\)", said[0])
    w.write('{"step": 5}\n')
    w.close()
    assert len(said) == 1 and read(path).endswith('{"step": 5}\n') and w.fd is None


def test_lines_memory_is_bounded_and_the_oldest_whole_lines_go(tmp_path, monkeypatch):
    said = []
    path = str(tmp_path / "metrics.jsonl")
    w = DF.TolerantLines(path, max_pending_bytes=40, log=said.append)
    disk = Disk(w)
    monkeypatch.setattr(DF.os, "write", disk)
    disk.room = 4
    for i in range(10):
        w.write(f"line-{i:04d}")                                # 10 bytes each with the newline
    assert w.head_is_rest and w.pending[0] == b"-0000\n"        # the line that is half on disk is never given up
    assert w.pending_bytes <= 40 and w.lost == 6
    assert [p.decode().strip() for p in list(w.pending)[1:]] == ["line-0007", "line-0008", "line-0009"]
    disk.room = None
    w.write("line-0010")
    assert read(path).splitlines() == ["line-0000", "line-0007", "line-0008", "line-0009", "line-0010"]
    assert "(6 lost)" in said[0]


def test_lines_still_full_at_the_end_is_reported_not_raised(tmp_path, monkeypatch):
    said = []
    path = str(tmp_path / "metrics.jsonl")
    w = DF.TolerantLines(path, log=said.append)
    disk = Disk(w)
    monkeypatch.setattr(DF.os, "write", disk)
    w.write("a")
    disk.room = 0
    w.write("b")
    w.write("c")
    w.close()
    assert read(path) == "a\n" and w.lost == 2 and w.fd is None
    assert said == ["metrics.jsonl: the disk is still full, 2 line(s) NOT written (2 lost in this run)"]


def test_lines_raise_every_other_error(tmp_path, monkeypatch):
    w = DF.TolerantLines(str(tmp_path / "metrics.jsonl"))
    disk = Disk(w, err=errno.EIO)
    monkeypatch.setattr(DF.os, "write", disk)
    disk.room = 0
    with pytest.raises(OSError) as e:
        w.write("a")
    assert e.value.errno == errno.EIO


def test_lines_a_file_that_cannot_be_created_yet_is_created_later(tmp_path, monkeypatch):
    path = str(tmp_path / "metrics.jsonl")
    real_open, state = os.open, {"full": True}

    def fake_open(p, flags, mode=0o777, **kw):
        if p == path and state["full"]:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_open(p, flags, mode, **kw)

    monkeypatch.setattr(DF.os, "open", fake_open)
    w = DF.TolerantLines(path)
    assert w.fd is None and w.write("a") is False and not os.path.exists(path)
    state["full"] = False
    assert w.write("b") is True and read(path) == "a\nb\n"
    w.close()


@needs_dev_full
def test_lines_on_the_kernels_full_device():
    said = []
    w = DF.TolerantLines(DEV_FULL, log=said.append)
    assert w.write("a") is False and w.write("b") is False and len(w.pending) == 2
    w.close()
    assert w.lost == 2 and "NOT written" in said[0]


def test_open_lines_is_a_plain_file_when_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", "0")
    f = DF.open_lines(str(tmp_path / "m.jsonl"))
    assert isinstance(f, io.TextIOWrapper)
    f.write("a\n")
    f.close()
    monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", "1")
    w = DF.open_lines(str(tmp_path / "m.jsonl"))
    assert isinstance(w, DF.TolerantLines)
    w.write("b\n")
    w.close()
    assert read(str(tmp_path / "m.jsonl")) == "a\nb\n"


def test_an_unfinished_last_line_is_removed_before_the_next_segment_appends(tmp_path, monkeypatch):
    path = str(tmp_path / "metrics.jsonl")
    assert DF.heal_lines(path) == 0                                  # no file
    open(path, "w").write("")
    assert DF.heal_lines(path) == 0                                  # empty
    open(path, "w").write('{"step": 0}\n{"step": 1}\n')
    assert DF.heal_lines(path) == 0 and read(path).count("\n") == 2   # whole
    open(path, "a").write('{"step": 2, "loss": 0.')                 # the process died inside this write
    said = []
    w = DF.TolerantLines(path, log=said.append)
    w.write('{"step": 1750}')
    w.close()
    assert [json.loads(line)["step"] for line in read(path).splitlines()] == [0, 1, 1750]
    assert said == ["metrics.jsonl: removed an unfinished last line of 22 bytes (left by an earlier segment of this run)"]
    # the plain file of the switched-off mode starts on a clean line too
    open(path, "a").write('{"half')
    monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", "0")
    f = DF.open_lines(path, log=said.append)
    f.write('{"step": 1751}\n')
    f.close()
    assert [json.loads(line)["step"] for line in read(path).splitlines()] == [0, 1, 1750, 1751]
    # a file without any newline is not a file of lines: untouched
    blob = str(tmp_path / "blob.bin")
    open(blob, "wb").write(b"x" * 100)
    assert DF.heal_lines(blob, window=10) == 0 and os.path.getsize(blob) == 100
    one = str(tmp_path / "one.jsonl")
    open(one, "w").write('{"only": "a fragment')
    assert DF.heal_lines(one) == 20 and os.path.getsize(one) == 0


# --------------------------------------------------------------------------- one-shot files
def test_write_json(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENEMBED_DISK_FULL_TOLERANT", raising=False)
    said = []
    path = str(tmp_path / "summary.json")
    assert DF.write_json(path, {"a": 1}, log=said.append, indent=1) is True
    assert json.load(open(path)) == {"a": 1} and os.listdir(tmp_path) == ["summary.json"] and not said

    def full(obj, f, **kw):
        f.write('{"half": ')
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(DF.json, "dump", full)
    assert DF.write_json(path, {"a": 2}, log=said.append) is False
    assert os.listdir(tmp_path) == ["summary.json"] and read(path).strip().startswith("{")
    monkeypatch.undo()
    assert json.load(open(path)) == {"a": 1}                    # the older file is whole and untouched
    assert said == [f"NOT WRITTEN, the disk is full: {path}"]


def test_write_json_raises_other_errors_and_everything_when_switched_off(tmp_path, monkeypatch):
    def broken(err):
        def dump(obj, f, **kw):
            raise OSError(err, os.strerror(err))
        return dump

    monkeypatch.delenv("OPENEMBED_DISK_FULL_TOLERANT", raising=False)
    monkeypatch.setattr(DF.json, "dump", broken(errno.EIO))
    with pytest.raises(OSError):
        DF.write_json(str(tmp_path / "a.json"), {})
    monkeypatch.setattr(DF.json, "dump", broken(errno.ENOSPC))
    monkeypatch.setenv("OPENEMBED_DISK_FULL_TOLERANT", "0")
    with pytest.raises(OSError):
        DF.write_json(str(tmp_path / "b.json"), {})


# --------------------------------------------------------------------------- the HBM sampler (its own interpreter)
def test_sampler_lines(tmp_path):
    path = str(tmp_path / "hbm.jsonl")
    out = HS.Lines(path)
    assert out.write('{"t": 1}\n') and out.write('{"t": 2}\n')
    assert read(path) == '{"t": 1}\n{"t": 2}\n' and out.dropped == 0


@needs_dev_full
def test_sampler_lines_on_a_full_disk():
    out = HS.Lines(DEV_FULL)
    assert out.write('{"t": 1}\n') is False and out.write('{"t": 2}\n') is False and out.dropped == 2


def test_the_trainer_uses_them():
    src = read(os.path.join(REPO, "src", "openembed", "trainer.py"))
    assert "DF.install_stdio()" in src and "DF.open_lines(metrics_path" in src
    assert src.count("DF.write_json(") == 2
    assert 'open(metrics_path, "a"' not in src
