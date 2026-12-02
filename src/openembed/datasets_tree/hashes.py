"""Per-record hash lines for the train<->train dedup audit (``$B/datasets/_hashes``).

One JSON object per adapter output row, shard-aligned with the dataset's manifest shards:

==========  =================================================================================
key         meaning
==========  =================================================================================
``o``       physical ordinal of the record in the shard (counts every record)
``r``       row index within the physical record (adapters may emit several rows per record)
``rk``      ``records.record_key`` (dataset_id included -> never equal across datasets)
``tk``      ``records.target_key``
``gk``      ``group_key``
``qi``      sha256 hex of the query image ("" when none)
``ti``      sha256 hex of the target image ("" when none)
``ni``      sha256 hex of every image negative (list)
``qt``      text key of the query text: content_key(normalize_text(text)), 0 when blank
``tt``      text key of the target text, 0 when blank
``pk``      pair key = content_key(modality_sig, qi, qt, ti, tt): same direction + same content, dataset excluded
``uk``      undirected pair key = content_key(sorted(side(q), side(t))): matches i>t vs t>i of one pair
``qd/td``   dHash16 hex (256 bits) of the query/target image (only when perceptual hashing is on)
``qp/tp``   pHash uint64 of the query/target image (idem)
==========  =================================================================================

Perceptual hashes reuse ``openembed.contamination.hashing.image_signature`` (imported, not modified), so the
values agree bit for bit with the contamination index.

Enrich (one physical record feeds 10 logical datasets) uses a physical layout under
``_hashes/_shared/enrich_train_200Mu/``: ``{"o", "qi", "qd"?, "fam": {family: [[rk, tk, qt, tt], ...]}}``.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
from typing import Iterable, Iterator, Mapping

from openembed import records as R

HASH_VERSION = "wemm_tree_hashes_v1"


def sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest() if b else ""


def text_key(s: str) -> int:
    n = R.normalize_text(s or "")
    return R.content_key(n.encode("utf-8")) if n else 0


def sha_int64(hexstr: str) -> int:
    """First 64 bits of a sha256 hex digest as a signed int64 (0 for ""): the image id of the dedup analysis."""
    if not hexstr:
        return 0
    u = int(hexstr[:16], 16)
    return u - (1 << 64) if u >= (1 << 63) else u


def query_pair(line: Mapping) -> tuple[int, int]:
    """(query image id, query text key) of a hash line: "the same image asked the same question"."""
    return sha_int64(line.get("qi", "")), int(line.get("qt", 0))


def side_key(img_sha: str, tkey: int) -> int:
    return R.content_key(b"side", img_sha.encode("ascii"), str(int(tkey)).encode("ascii"))


def pair_key(sig: str, qi: str, qt: int, ti: str, tt: int) -> int:
    return R.content_key(b"pair", sig.encode("ascii"), qi.encode("ascii"), str(qt).encode("ascii"),
                         ti.encode("ascii"), str(tt).encode("ascii"))


def undirected_key(qi: str, qt: int, ti: str, tt: int) -> int:
    a, b = sorted((side_key(qi, qt), side_key(ti, tt)))
    return R.content_key(b"undirected", str(a).encode("ascii"), str(b).encode("ascii"))


def perceptual(data: bytes) -> tuple[str, int, float] | None:
    """(dHash16 hex, pHash uint64, 32x32 gray std) through the contamination signature, or None when
    undecodable. A low std marks a flat image whose perceptual hashes carry no information."""
    if not data:
        return None
    from openembed.contamination import hashing as H
    sig = H.image_signature(bytes(data))
    if not sig.ok:
        return None
    return bytes(sig.dhash).hex(), int(sig.phash), round(float(sig.std), 2)


def row_line(rec: R.RecordV2, ordinal: int, row: int = 0, *, with_perceptual: bool = False,
             sha_cache: dict | None = None) -> dict:
    cache = sha_cache if sha_cache is not None else {}

    def sha(b: bytes) -> str:
        if not b:
            return ""
        k = id(b)
        v = cache.get(k)
        if v is None or v[0] is not b:
            v = (b, sha256_hex(b))
            cache[k] = v
        return v[1]

    qi, ti = sha(rec.query_image), sha(rec.target_image)
    qt, tt = text_key(rec.query_text), text_key(rec.target_text)
    line = {"o": int(ordinal), "r": int(row), "rk": int(rec.record_key), "tk": int(rec.target_key),
            "gk": int(rec.group_key), "qi": qi, "ti": ti, "ni": [sha(b) for b in rec.neg_images],
            "qt": qt, "tt": tt, "pk": pair_key(rec.modality_sig, qi, qt, ti, tt),
            "uk": undirected_key(qi, qt, ti, tt)}
    if with_perceptual:
        for side, b in (("q", rec.query_image), ("t", rec.target_image)):
            if b:
                ph = perceptual(b)
                if ph is not None:
                    line[f"{side}d"], line[f"{side}p"], line[f"{side}s"] = ph
    return line


def encode_lines(lines: Iterable[Mapping]) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=6, mtime=0) as gz:
        for ln in lines:
            gz.write((json.dumps(ln, separators=(",", ":"), sort_keys=True) + "\n").encode("utf-8"))
    return buf.getvalue()


def decode_lines(data: bytes) -> Iterator[dict]:
    with gzip.GzipFile(fileobj=io.BytesIO(data), mode="rb") as gz:
        for raw in gz:
            if raw.strip():
                yield json.loads(raw)
