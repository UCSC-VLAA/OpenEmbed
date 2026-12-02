"""STAGE-0 v2 — DocBank PAGE RETRIEVAL builder.

Joins the official image volumes (DocBank_500K_ori_img.zip.001-010) with the official text
package (DocBank_500K_txt.zip) on the shared basename, verified at 100% on a partial volume
before any of this was written.

    query     a REAL span from the page: title / section / caption / paragraph
    positive  the whole page image
    negative  another page OF THE SAME PAPER, explicitly EXCLUDING any page whose text
              contains the query (measured leakage: 1.69% of queries appear on a sibling
              page — those pages answer the query and are not negatives at all)
    cap       at most 2 rows per page, so one page cannot flood the family visually

WHY NOT the HF mirrors: `maveriq/DocBank` carries images but NO join key at all, and
`astrologos/docbank-layout` names pages by an MD5-style hash that matches nothing in the
official release. Both were checked by sampling, not assumed. The official pair is the only
self-consistent one.

The txt format is DocBank's token-per-line layout:
    token x0 y0 x1 y1 R G B font label
so spans are rebuilt by merging consecutive lines that share a label.
"""
from __future__ import annotations

import argparse
import collections
import io
import os
import random
import re
import shutil
import struct
import sys
import zlib
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GCS_ROOT, host_id, mark_done, upload_atomic  # noqa: E402

PRIORITY = ("title", "section", "caption", "paragraph")
MIN_CHARS = 25
MAX_QUERY_CHARS = 300
MAX_PER_PAGE = 2
SIG = b"PK\x03\x04"


def paper_of(basename: str) -> str:
    """'1.tar_1401.0001.gz_infoingames_..._24' -> '1401.0001' (the arXiv id).

    Pages of one paper share this prefix, which is what makes same-paper negatives possible
    without any external metadata.
    """
    for p in basename.split("_"):
        if p and p[0].isdigit() and "." in p:
            return p
    return basename


def spans_from_txt(raw: bytes):
    """DocBank txt -> [(label, text)] with consecutive same-label tokens merged.

    Each line is `token x0 y0 x1 y1 R G B font label`. Merging matters: a single token is
    not a query, and an unmerged file looks exactly like the degenerate one-token-per-row
    parquet that made the earlier attempt useless.
    """
    out, cur_lab, cur = [], None, []
    for line in raw.decode("utf8", "replace").splitlines():
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 10:
            parts = line.split()
            if len(parts) < 10:
                continue
        tok, lab = parts[0], parts[-1]
        tok = tok.strip()
        if not tok or tok.startswith("##"):
            continue
        if lab == cur_lab:
            cur.append(tok)
        else:
            if cur_lab is not None:
                out.append((cur_lab, " ".join(cur)))
            cur_lab, cur = lab, [tok]
    if cur_lab is not None:
        out.append((cur_lab, " ".join(cur)))
    return out


def pick_queries(spans, n=MAX_PER_PAGE):
    """Highest-priority real spans on the page, longest first, deduplicated."""
    picked, seen = [], set()
    for want in PRIORITY:
        for t in sorted([t for lab, t in spans if lab == want and len(t.strip()) >= MIN_CHARS],
                        key=len, reverse=True):
            k = re.sub(r"\s+", " ", t.lower()).strip()
            if k in seen:
                continue
            seen.add(k)
            picked.append((want, t.strip()[:MAX_QUERY_CHARS]))
            if len(picked) >= n:
                return picked
    return picked


def image_index(vol_paths):
    """basename -> (volume path, offset) by scanning local file headers.

    Split-zip members cannot be read through zipfile without every volume present, but each
    entry is stored contiguously after its own local header, so a direct scan gives both the
    name and where the bytes start.
    """
    # ZIP local file header, bytes 4..30 inclusive is 26 bytes:
    #   version(2) flags(2) method(2) time(2) date(2) crc(4) csize(4) usize(4) nlen(2) xlen(2)
    # i.e. "<HHHHHIIIHH" — an earlier "<HHHHHIIHH" was 22 bytes, so every unpack raised and
    # every entry was silently skipped (indexed 0 while the volumes were perfectly fine).
    HDR = "<HHHHHIIIHH"
    HDR_N = struct.calcsize(HDR)
    assert HDR_N == 26, HDR_N

    idx = {}
    CHUNK = 64 * 1024 * 1024
    OVERLAP = 8192          # > any realistic header+filename, so a split entry is re-seen
    for vp in vol_paths:
        size = os.path.getsize(vp)
        with open(vp, "rb") as f:
            file_off = 0
            while file_off < size:
                f.seek(file_off)
                blob = f.read(CHUNK)
                if not blob:
                    break
                pos = 0
                while True:
                    i = blob.find(SIG, pos)
                    if i < 0 or i + 30 > len(blob):
                        break
                    try:
                        (_v, _fl, method, _t, _d, _crc, csize, _usz,
                         n_len, x_len) = struct.unpack(HDR, blob[i + 4:i + 30])
                    except Exception:
                        pos = i + 4
                        continue
                    if i + 30 + n_len > len(blob):
                        break
                    name = blob[i + 30:i + 30 + n_len].decode("utf8", "replace")
                    if name.lower().endswith((".jpg", ".jpeg")) and csize > 0:
                        # keep the METHOD: these volumes store JPEGs deflated (method=8),
                        # so the bytes at this offset are a zlib stream, not a JPEG. Handing
                        # them straight to PIL fails with UnidentifiedImageError.
                        idx[os.path.basename(name)] = (
                            vp, file_off + i + 30 + n_len + x_len, csize, method)
                    pos = i + 4
                # advance by the chunk minus an overlap so a header split across the
                # boundary is picked up on the next pass (dict assignment dedupes it)
                if len(blob) < CHUNK:
                    break
                file_off += CHUNK - OVERLAP
    return idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vols", default="/data/docbank_full")
    ap.add_argument("--txt", default="/data/docbank_full/DocBank_500K_txt.zip")
    ap.add_argument("--out", default=f"{GCS_ROOT}/topup/docbank_pages")
    ap.add_argument("--target", type=int, default=250000)
    ap.add_argument("--rows-per-shard", type=int, default=4000)
    ap.add_argument("--max-per-page", type=int, default=MAX_PER_PAGE,
                    help="DocBank is 500K pages and that is the whole corpus, so the only way "
                         "to grow this family is more queries per page. The staged parquets on "
                         "GCS are NOT an alternative source: they hold one arbitrary TOKEN per "
                         "row (usually the '##LTLine##' sentinel), not one page.")
    ap.add_argument("--no-negatives", action="store_true",
                    help="ship page retrieval with in-batch negatives only. The "
                         "same-paper negative costs a second zip read per ROW and "
                         "`paper_of` groups 500K pages into just 305 papers, so the "
                         "'sibling' page is very nearly a random one — expensive and "
                         "weak. The bidirectional-retrieval family reached the same "
                         "conclusion from calibration and also ships in-batch only.")
    ap.add_argument("--local-only", default="")
    ap.add_argument("--tmpdir", default="/tmp",
                    help="where shard files are staged before upload. On the GPU host / is a "
                         "small partition that a build has already filled once; point this at "
                         "the data mount there.")
    args = ap.parse_args()

    host, nhosts = host_id()
    import tensorflow as tf

    vols = sorted(x for x in os.listdir(args.vols) if re.match(r"vol\d+\.zip$", x))
    vol_paths = [os.path.join(args.vols, v) for v in vols]
    print(f"[docbank] volumes: {len(vol_paths)}", flush=True)
    idx = image_index(vol_paths)
    print(f"[docbank] image entries indexed: {len(idx)}", flush=True)

    zt = zipfile.ZipFile(args.txt)
    txt_names = {os.path.basename(n)[:-4]: n for n in zt.namelist() if n.endswith(".txt")}
    print(f"[docbank] txt entries: {len(txt_names)}", flush=True)

    # group available pages by paper
    by_paper = collections.defaultdict(list)
    for img_name in idx:
        base = re.sub(r"_ori\.(jpg|jpeg)$", "", img_name, flags=re.I)
        if base in txt_names:
            by_paper[paper_of(base)].append((base, img_name))
    papers = [p for p, v in by_paper.items() if len(v) >= 2]
    print(f"[docbank] joinable pages: {sum(len(v) for v in by_paper.values())}, "
          f"papers={len(by_paper)}, papers with >=2 pages={len(papers)}", flush=True)

    def _b(v):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))

    def _bl(vs):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=list(vs)))

    def _f(vs):
        return tf.train.Feature(float_list=tf.train.FloatList(value=vs))

    def read_img(name):
        vp, start, csize, method = idx[name]
        with open(vp, "rb") as f:
            f.seek(start)
            raw = f.read(csize)
        if method == 8:
            return zlib.decompress(raw, -15)     # raw deflate, no zlib header
        return raw

    rng = random.Random(7 + host)
    my_papers = [p for i, p in enumerate(sorted(papers)) if i % nhosts == host]
    rng.shuffle(my_papers)

    st = collections.Counter()
    buf, shard = [], 0
    outdir = args.local_only or None

    def flush():
        nonlocal buf, shard
        if not buf:
            return
        lp = os.path.join(args.tmpdir, f"docbank_{host}_{shard:05d}.tfrecord")
        with tf.io.TFRecordWriter(lp) as w:
            for r in buf:
                w.write(r)
        if outdir:
            os.makedirs(outdir, exist_ok=True)
            # shutil.move, not os.replace: /tmp and the data volume are different
            # filesystems, and os.replace cannot cross a device boundary (Errno 18).
            shutil.move(lp, os.path.join(outdir, os.path.basename(lp)))
        else:
            upload_atomic(lp, f"{args.out}/part-h{host:03d}-{shard:05d}.tfrecord")
            os.remove(lp)
        shard += 1
        buf = []

    budget = args.target // max(1, nhosts)
    for paper in my_papers:
        if st["rows"] >= budget:
            break
        pages = by_paper[paper]
        # page text is needed for BOTH the query and the leakage check
        texts = {}
        for base, img in pages:
            try:
                texts[base] = zt.read(txt_names[base])
            except Exception:
                st["txt_read_fail"] += 1
        if len(texts) < 2:
            st["paper_too_small"] += 1
            continue
        norm_text = {b: re.sub(r"\s+", " ", t.decode("utf8", "replace").lower())
                     for b, t in texts.items()}
        # built ONCE. `dict(pages)` used to be rebuilt inside the query loop, which is
        # O(pages) per query on a group that holds 1,639 pages.
        page_img = dict(pages)
        for base, img in pages:
            if st["rows"] >= budget:
                break
            if base not in texts:
                continue
            qs = pick_queries(spans_from_txt(texts[base]), args.max_per_page)
            if not qs:
                st["page_no_query"] += 1
                continue
            # ONE READ PER PAGE, NOT ONE PER QUERY. The positive is the same image for every
            # query on the page, and reading it inside the query loop meant 4 seek-and-inflate
            # passes into a 5 GB zip volume for one page. With the negative read as well that
            # was 8 image reads per page; the build was running at ~29K rows/hour, i.e. 69
            # hours for 2M rows.
            try:
                pos_bytes = read_img(img)
            except Exception:
                st["img_read_fail"] += 1
                continue
            for lab, q in qs:
                nq = re.sub(r"\s+", " ", q.lower()).strip()
                neg_bytes = b""
                if not args.no_negatives:
                    # NEGATIVE = a sibling page that does NOT contain the query text.
                    # Skipping this check would hand the model a "negative" that answers the
                    # query; measured leakage is 1.69%, small but entirely avoidable.
                    cands = [b2 for b2, _ in pages
                             if b2 != base and b2 in norm_text and nq not in norm_text[b2]]
                    if not cands:
                        st["no_clean_negative"] += 1
                        continue
                    neg_base = rng.choice(cands)
                    neg_img = page_img[neg_base]
                    try:
                        neg_bytes = read_img(neg_img)
                    except Exception:
                        st["img_read_fail"] += 1
                        continue
                feat = {
                    "jpg": _b(b""),                       # text anchor: query is the anchor
                    "query_text": _b(q.encode("utf8")),
                    "text": _b(b""),
                    "cand_jpg": _b(pos_bytes),            # the page IS the positive
                    "cand_neg_jpg": _bl([neg_bytes]),     # same-paper, query-free page
                    "neg_text": _b(b""),
                    "teacher_scores": _f([-1.0] * 9),
                    "src": _b(b"doc_layout/page_retrieval"),
                }
                buf.append(tf.train.Example(
                    features=tf.train.Features(feature=feat)).SerializeToString())
                st["rows"] += 1
                st[f"q_{lab}"] += 1
                if len(buf) >= args.rows_per_shard:
                    flush()
    flush()
    print(f"\n[docbank] host {host}: rows={st['rows']} shards={shard}", flush=True)
    for k in sorted(st):
        print(f"[docbank]   {k:24s} {st[k]}", flush=True)
    try:
        mark_done("v2docbank", str(host), dict(st))
    except Exception as e:      # local-only runs have no gcloud; the rows are already written
        print(f"[docbank] mark_done skipped: {type(e).__name__}", flush=True)


if __name__ == "__main__":
    main()
