"""Local writes that survive a full disk (2026-09-28).

Why: the hosts of a shared TPU pod have ONE 97 GB root disk, and other users' containers fill and empty it by
gigabytes (worker 3 of a v5p-64 pod swung between 1.7 and 5.5 GB free within an hour). A trainer writes about
10 MB of its own there (log.txt, metrics.jsonl), but a single write on a full disk raises ``OSError(ENOSPC)`` in the
main thread: the run ends on that host and the coordination service aborts the seven others. What is lost by not
writing is a few log lines; what is lost by raising is the run. ``/dev/shm`` is no way out: systemd-logind
(``RemoveIPC=yes``) deletes a user's files there when that user's last ssh session ends.

* ``TolerantStream``  sys.stdout / sys.stderr. A write or flush that fails because the disk is full is dropped and
                      counted; the first write that goes through again says how many were dropped, and when.
* ``TolerantLines``   metrics.jsonl. Whole lines, one ``os.write`` each. A line that cannot be written stays in memory
                      (bounded) and goes out, in order, before the next one: nothing is lost unless the disk is still
                      full when the run ends.
* ``write_json``      one-shot files (fingerprint, summary): written as ``<path>.part`` and renamed, so a full disk
                      leaves no half file; the caller is told and goes on.
* ``heal_lines``      a process that died inside a write leaves the last line of metrics.jsonl cut short; the next
                      segment of the run appends to the same file, so the fragment is removed first (2026-09-28: 137
                      bytes on one host after the full-disk crash, cut by hand then).

Only ENOSPC and EDQUOT are tolerated. Any other error (EIO, EBADF, a closed file) is a fault and raises as before.
``OPENEMBED_DISK_FULL_TOLERANT=0`` switches all of it off.
"""
from __future__ import annotations

import collections
import errno
import json
import os
import sys
import threading
import time
from typing import Callable, Optional

DISK_FULL_ERRNOS = frozenset({errno.ENOSPC, errno.EDQUOT})


def enabled() -> bool:
    return os.environ.get("OPENEMBED_DISK_FULL_TOLERANT", "1").strip().lower() not in ("0", "false", "no")


def is_disk_full(e: BaseException) -> bool:
    return isinstance(e, OSError) and e.errno in DISK_FULL_ERRNOS


def _clock(t: Optional[float] = None) -> str:
    return time.strftime("%H:%M:%S", time.localtime(t))


class TolerantStream:
    """A text stream whose writes never raise for a full disk. Everything else is the wrapped stream's."""

    def __init__(self, stream, name: str = "stream"):
        self._stream = stream
        self._name = name
        self._lock = threading.Lock()
        self.dropped = 0                     # writes dropped since the last one that went through
        self.dropped_total = 0
        self.since: Optional[float] = None   # when the current run of dropped writes began

    def write(self, text):
        with self._lock:
            try:
                if self.dropped and text:
                    self._stream.write(f"\n[disk full] {self.dropped} write(s) to {self._name} dropped between "
                                       f"{_clock(self.since)} and {_clock()}\n")
                    self.dropped, self.since = 0, None
                return self._stream.write(text)
            except OSError as e:
                if not is_disk_full(e):
                    raise
                if not self.dropped:
                    self.since = time.time()
                self.dropped += 1
                self.dropped_total += 1
                return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        try:
            self._stream.flush()
        except OSError as e:                 # what a buffered stream still holds goes out with a later flush
            if not is_disk_full(e):
                raise

    def __getattr__(self, name):
        return getattr(self._stream, name)


def install_stdio() -> dict:
    """Wrap ``sys.stdout`` and ``sys.stderr`` (idempotent). Returns what was done, for the log."""
    out = {"enabled": enabled(), "wrapped": []}
    if not out["enabled"]:
        return out
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name)
        if stream is None or isinstance(stream, TolerantStream):
            continue
        setattr(sys, name, TolerantStream(stream, name))
        out["wrapped"].append(name)
    return out


def heal_lines(path: str, *, window: int = 1 << 20) -> int:
    """Cut an unfinished last line (no newline at the end) off ``path``; returns the bytes removed. The fragment is
    part of a record that was never completed, and whatever is appended after it would be glued to it. A file that
    does not exist, is empty or ends with a newline is left alone; so is one whose last ``window`` bytes hold no
    newline at all (not a file of lines)."""
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0
    if size == 0:
        return 0
    with open(path, "rb+") as f:
        f.seek(max(0, size - window))
        tail = f.read()
        if tail.endswith(b"\n"):
            return 0
        keep = tail.rfind(b"\n") + 1
        if keep == 0 and size > window:
            return 0
        cut = len(tail) - keep
        f.truncate(size - cut)
    return cut


class TolerantLines:
    """Append-only lines of one file, held in memory while the disk is full.

    ``write`` returns True when everything handed over so far is on disk. After a short write the REST of that line is
    the first thing written next time, so the file never keeps a broken line once space is back. ``max_pending_bytes``
    bounds the memory: beyond it the OLDEST whole lines are given up (counted in ``lost``)."""

    def __init__(self, path: str, *, max_pending_bytes: int = 256 << 20, log: Optional[Callable[[str], None]] = None):
        self.path = path
        self.max_pending_bytes = int(max_pending_bytes)
        self.log = log
        self.fd: Optional[int] = None
        self.pending: collections.deque = collections.deque()
        self.pending_bytes = 0
        self.head_is_rest = False            # pending[0] is the rest of a line whose beginning is on disk
        self.held = 0                        # lines that had to wait since the disk became full
        self.lost = 0
        self.full_since: Optional[float] = None
        self._open()

    def _open(self) -> None:
        try:
            cut = heal_lines(self.path)
            if cut:
                self._say(f"{os.path.basename(self.path)}: removed an unfinished last line of {cut} bytes "
                          f"(left by an earlier segment of this run)")
            self.fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        except OSError as e:
            if not is_disk_full(e):
                raise
            self._full()

    def _full(self) -> None:
        if self.full_since is None:
            self.full_since = time.time()

    def _say(self, msg: str) -> None:
        if self.log is not None:
            self.log(msg)

    def _bound(self) -> None:
        first = 1 if self.head_is_rest else 0
        while self.pending_bytes > self.max_pending_bytes and len(self.pending) > first + 1:
            data = self.pending[first]
            del self.pending[first]
            self.pending_bytes -= len(data)
            self.lost += 1

    def _drain(self) -> bool:
        if self.fd is None:
            self._open()
        while self.fd is not None and self.pending:
            data = self.pending[0]
            try:
                n = os.write(self.fd, data)
            except OSError as e:
                if not is_disk_full(e):
                    raise
                n = -1
            if n == len(data):
                self.pending.popleft()
                self.pending_bytes -= n
                self.head_is_rest = False
                continue
            if n > 0:                        # short write: the disk filled up inside this line
                self.pending[0] = data[n:]
                self.pending_bytes -= n
                self.head_is_rest = True
            self._full()
            break
        if self.pending:
            self._bound()
            return False
        if self.full_since is not None:
            self._say(f"{os.path.basename(self.path)}: the disk was full from {_clock(self.full_since)} to {_clock()}; "
                      f"{self.held} line(s) were held in memory and are written now ({self.lost} lost)")
            self.full_since, self.held = None, 0
        return True

    def write(self, line: str) -> bool:
        data = (line if line.endswith("\n") else line + "\n").encode("utf-8")
        self.pending.append(data)
        self.pending_bytes += len(data)
        ok = self._drain()
        if not ok:
            self.held += 1
        return ok

    def close(self) -> None:
        if not self._drain():
            n = len(self.pending)
            self.lost += n
            self._say(f"{os.path.basename(self.path)}: the disk is still full, {n} line(s) NOT written "
                      f"({self.lost} lost in this run{', the last line on disk is cut short' if self.head_is_rest else ''})")
            self.pending.clear()
            self.pending_bytes = 0
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError as e:
                if not is_disk_full(e):
                    raise
            self.fd = None


def open_lines(path: str, *, log: Optional[Callable[[str], None]] = None):
    """The metrics file: ``TolerantLines``, or the plain line-buffered file it replaces when the switch is off. Both
    append, and both start on a clean line (``heal_lines``)."""
    if enabled():
        return TolerantLines(path, log=log)
    cut = heal_lines(path)
    if cut and log is not None:
        log(f"{os.path.basename(path)}: removed an unfinished last line of {cut} bytes")
    return open(path, "a", buffering=1)


def write_json(path: str, obj, *, log: Optional[Callable[[str], None]] = None, **dump_kw) -> bool:
    """``json.dump`` to ``path``. On a full disk: no file (not even half of one), one log line, False."""
    if not enabled():
        with open(path, "w") as f:
            json.dump(obj, f, **dump_kw)
        return True
    part = path + ".part"
    try:
        with open(part, "w") as f:
            json.dump(obj, f, **dump_kw)
        os.replace(part, path)
        return True
    except OSError as e:
        if not is_disk_full(e):
            raise
        try:
            os.unlink(part)
        except OSError:
            pass
        if log is not None:
            log(f"NOT WRITTEN, the disk is full: {path}")
        return False
