"""openembed.memcensus: byte accounting of rows / queues / pool, and that the /proc readers degrade to None off Linux."""
from __future__ import annotations

import os
import queue
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import memcensus as MC  # noqa: E402
from openembed import packer as PK  # noqa: E402
from openembed.processor import Doc, ImageData, ProcessedRow  # noqa: E402


def _doc(n):
    return Doc(ids=np.zeros(n, np.int32), positions=np.zeros((3, n), np.int32), image_slots=(), role=0)


def test_row_and_array_bytes():
    im = ImageData(key=1, grid=(1, 4, 4), n_tokens=4, max_tokens=4, patches=np.zeros((16, 768), np.uint8))
    row = ProcessedRow("d", 1, "p", 1, _doc(10), _doc(20), [_doc(5)], {im.slot_key: im})
    pix, tok = MC.row_nbytes(row)
    assert pix == 16 * 768 and tok == (10 + 20 + 5) * 4 * 4
    a = np.zeros((8, 4), np.float32)
    assert MC.arrays_nbytes({"x": a, "view": a[:2], "t": (a, [a[1:]])}) == a.nbytes        # one base, counted once
    assert MC.arrays_nbytes(("meta", 3, None)) == 0


def test_queue_and_pool_census():
    q = queue.Queue()
    q.put(({"step": 0}, "geo", {"pix": np.zeros((4, 768), np.uint8), "ids": np.zeros(8, np.int32)}))
    c = MC.queue_census(q)
    assert c["n"] == 1 and abs(c["arrays"] * MC.GIB - (4 * 768 + 32)) < MC.GIB * 1e-3
    pool = PK.VisionBufferPool(max_free=2)
    bufs = [pool.acquire((1024, 768)) for _ in range(3)]
    pool.release(bufs[:2])
    c = pool_census = MC.pool_census(pool)
    assert c["parked_arrays"] == 2 and c["live_arrays"] == 1 and c["parked_shapes"] == 1
    assert abs(c["parked"] * MC.GIB - 2 * 1024 * 768) < MC.GIB * 1e-3
    del pool_census


def test_snapshot_runs_everywhere():
    s = MC.snapshot(children=True)
    assert "census_s" in s and "threads" in s
    if sys.platform.startswith("linux"):
        assert s["proc"]["rss"] > 0 and s["malloc"]["allocator"] in ("glibc", "tcmalloc")
        assert s["malloc"]["free_retained"] >= 0 and MC.malloc_trim()[0] in (0, 1)
    else:
        assert s["proc"] is None and s["malloc"] is None
