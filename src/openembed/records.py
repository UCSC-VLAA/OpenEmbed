"""RecordV2: the unified OpenEmbed Stage-1 training record and its pure-Python TFRecord codec.

Adapters build RecordV2 from legacy shards, and builders (M1-M6) write it to disk. Both use
this one schema, so a row looks the same in memory, in a written shard, and to the loader.
Imports only the standard library, numpy (through ``tfrecord_peek``) and nothing else: no
TensorFlow.

Schema (one ``tf.train.Example`` per record)
--------------------------------------------
Scalar features are always written with exactly one value, so a TF reader can use
``FixedLenFeature([], dtype, default)``. List features can hold any number of values,
including zero (``VarLenFeature``).

==================  ======  ===========  =====================================================
field               kind    cardinality  meaning
==================  ======  ===========  =====================================================
record_key          int64   scalar       content key of the row (see Keys)
dataset_id          bytes   scalar       registry name, e.g. ``grd/refexp_crop`` (utf-8)
wemm_type           bytes   scalar       registry ``OPENEMBED_TYPES`` value
task_subtype        bytes   scalar       free-form subtype, e.g. ``grounding_refexp``
modality_sig        bytes   scalar       one of ``MODALITY_SIGS`` (query>target)
query_image         bytes   scalar       encoded image; ``b""`` when the query has none
query_text          bytes   scalar       utf-8
instruction         bytes   scalar       normally ``""``; the registry supplies it at train time
target_image        bytes   scalar       encoded image; ``b""`` when the target has none
target_text         bytes   scalar       utf-8
neg_texts           bytes   list         explicit text negatives (utf-8)
neg_images          bytes   list         explicit image negatives (encoded images)
neg_scores          float   list         packed float32; empty, or one score per negative in
                                         the order ``neg_texts`` then ``neg_images``
pos_score           float   scalar       float32; -1 when there is none
pos_rank            int64   scalar       -1 when there is none
graded_score        float   scalar       float32; -1 when there is none
target_key          int64   scalar       content key of the target (see Keys)
group_key           int64   scalar       content key of the source image (see Keys)
license             bytes   scalar       utf-8
provenance          bytes   scalar       utf-8, builder-defined (e.g. ``<uri>#<ordinal>|img_sha256=<hex>``)
==================  ======  ===========  =====================================================

Map entries are written in sorted feature-name order with packed numeric lists (the
``tfrecord_peek.encode_example`` defaults), which matches protobuf's deterministic
serialization byte for byte. Floats are float32 on disk, so a decoded float equals
``float(numpy.float32(original))``.

Keys
----
All keys are signed int64. On TPU they travel as ``[N, 2]`` int32 halves
(``openembed.losses.split_key64``).

* ``content_key(*parts)`` = ``blake2b(b"\\x1e".join(parts), digest_size=8)``, with the 8
  digest bytes read as a **little-endian signed** int64, i.e.
  ``int.from_bytes(digest, "little", signed=True)``. Parts must be bytes-like; str is refused,
  so the encoding is always explicit. At least one part is required.
  The join is not injective when a part contains 0x1e. Keys are therefore only compared
  between records built from the same fields in the same order. A collision would need one
  field's bytes to overlap its neighbour's, which is far less likely than the 64-bit
  birthday bound (about 50% at 5e9 distinct keys).
* ``record_key`` = ``content_key`` over the utf-8 or raw bytes of ``RECORD_KEY_FIELDS``, in
  this order: dataset_id, modality_sig, query_image, query_text, target_image, target_text.
  Text is NOT normalized. Negatives, scores, instruction, license, provenance and the other
  keys are left out. Attaching mined negatives or changing the registry instruction therefore
  never changes a record's key, which is what side-cars keyed by record_key rely on.
* ``target_key`` depends on the target half of ``modality_sig``:
  ``t`` -> ``content_key(normalize_text(target_text))``; ``i`` -> ``content_key(target_image)``
  (any ``target_text`` is ignored); ``it`` -> ``content_key(target_image,
  normalize_text(target_text))``. ``normalize_text`` = NFKC, casefold, whitespace collapsed
  to single spaces and stripped.
  ``target_key_for(..., answer_norm=True)`` replaces ``normalize_text`` with
  :func:`answer_norm_text` for the text part. It is used ONLY for the loss-time candidate key of
  short-answer datasets (``DatasetSpec.answer_norm``); the ``target_key`` STORED in a record is
  always the plain form, so shards, hash files and dedup artifacts never move.
* ``group_key`` = ``content_key(source_image_bytes)``. The source image is the image the row
  was derived from, e.g. the full image of a grounding crop. Rows without a source image
  must choose another group identity; never a constant, because equal group keys are treated
  as duplicates.
"""
from __future__ import annotations

import hashlib
import math
import os
import re
import struct
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Mapping

from openembed.tools import tfrecord_peek as tp

__all__ = [
    "SCHEMA_VERSION",
    "MODALITY_SIGS",
    "FIELDS",
    "RECORD_KEY_FIELDS",
    "RecordV2",
    "RecordError",
    "content_key",
    "answer_norm_text",
    "NUMBER_WORDS",
    "normalize_text",
    "record_key_for",
    "target_key_for",
    "group_key_for",
    "assign_keys",
    "encode_example",
    "decode_example",
    "record_problems",
    "validate_record",
    "frame_record",
    "fast_crc32c_backend",
    "set_fast_crc32c",
    "TFRecordShardWriter",
    "iter_records",
]

SCHEMA_VERSION = "wemm_record_v2"

# Same tuple as openembed.registry.MODALITY_SIGS; tests assert they stay equal.
MODALITY_SIGS = ("t>t", "i>t", "it>t", "t>i", "it>i", "i>i", "t>it", "it>it")

_KEY_SEP = b"\x1e"
_INT64_MIN, _INT64_MAX = -(1 << 63), (1 << 63) - 1
_FLOAT32_MAX = 3.4028234663852886e38

# (name, value kind, cardinality). Value kinds: "int", "float", "str", "bytes".
FIELDS: tuple[tuple[str, str, str], ...] = (
    ("record_key", "int", "scalar"),
    ("dataset_id", "str", "scalar"),
    ("wemm_type", "str", "scalar"),
    ("task_subtype", "str", "scalar"),
    ("modality_sig", "str", "scalar"),
    ("query_image", "bytes", "scalar"),
    ("query_text", "str", "scalar"),
    ("instruction", "str", "scalar"),
    ("target_image", "bytes", "scalar"),
    ("target_text", "str", "scalar"),
    ("neg_texts", "str", "list"),
    ("neg_images", "bytes", "list"),
    ("neg_scores", "float", "list"),
    ("pos_score", "float", "scalar"),
    ("pos_rank", "int", "scalar"),
    ("graded_score", "float", "scalar"),
    ("target_key", "int", "scalar"),
    ("group_key", "int", "scalar"),
    ("license", "str", "scalar"),
    ("provenance", "str", "scalar"),
)
_FIELD_INFO = {name: (kind, card) for name, kind, card in FIELDS}
_WIRE_KIND = {"int": tp.KIND_INT64, "float": tp.KIND_FLOAT, "str": tp.KIND_BYTES,
              "bytes": tp.KIND_BYTES}

RECORD_KEY_FIELDS = ("dataset_id", "modality_sig", "query_image", "query_text",
                     "target_image", "target_text")


class RecordError(ValueError):
    """A record that cannot be encoded or decoded, or that fails validation."""


@dataclass
class RecordV2:
    """One training row. Defaults are the "empty / none" value of every field."""

    record_key: int = 0
    dataset_id: str = ""
    wemm_type: str = ""
    task_subtype: str = ""
    modality_sig: str = ""
    query_image: bytes = b""
    query_text: str = ""
    instruction: str = ""
    target_image: bytes = b""
    target_text: str = ""
    neg_texts: list[str] = field(default_factory=list)
    neg_images: list[bytes] = field(default_factory=list)
    neg_scores: list[float] = field(default_factory=list)
    pos_score: float = -1.0
    pos_rank: int = -1
    graded_score: float = -1.0
    target_key: int = 0
    group_key: int = 0
    license: str = ""
    provenance: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name, _, _ in FIELDS}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RecordV2":
        unknown = set(d) - set(_FIELD_INFO)
        if unknown:
            raise RecordError(f"unknown RecordV2 field(s): {sorted(unknown)}")
        return cls(**dict(d))


def _as_record(rec: RecordV2 | Mapping[str, Any]) -> RecordV2:
    if isinstance(rec, RecordV2):
        return rec
    if isinstance(rec, Mapping):
        return RecordV2.from_dict(rec)
    raise TypeError(f"expected RecordV2 or mapping, got {type(rec).__name__}")


# --------------------------------------------------------------------------- keys
def content_key(*parts: bytes) -> int:
    """Signed int64 from blake2b(b"\\x1e".join(parts), digest_size=8), little endian."""
    if not parts:
        raise ValueError("content_key needs at least one part")
    h = hashlib.blake2b(digest_size=8)
    for i, p in enumerate(parts):
        if not isinstance(p, (bytes, bytearray, memoryview)):
            raise TypeError(f"content_key part {i} must be bytes-like, got {type(p).__name__}")
        if i:
            h.update(_KEY_SEP)
        h.update(p)
    return int.from_bytes(h.digest(), "little", signed=True)


def normalize_text(s: str) -> str:
    """NFKC, casefold, collapse all whitespace to single spaces, strip."""
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


# --- short-answer canonicalization (loss-time candidate key of DatasetSpec.answer_norm datasets) ---
# The tau_dup calibration showed that equivalent short answers
# ('10' / 'ten', 'orange' / 'oranges', '2.' / 'Two.') sit at cosine 0.6-0.8 in embedding space, BELOW
# genuine hard negatives ('46958' / '46158' at 0.94), so no similarity threshold can separate them:
# they have to collapse at the KEY level or they stay in-batch false negatives. This function is that
# collapse. It is deliberately more conservative than the mining rules in ``openembed.mining.refilter``
# (which may drop a candidate pairwise): here a wrong merge REMOVES a legitimate negative, so only
# transitive, order-independent rewrites are allowed - no token-subset, no list containment, no
# tolerance, and no dropping of unit or stop words ('50 percent' does not become '50').
NUMBER_WORDS: dict[str, str] = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "thirteen": "13",
    "fourteen": "14", "fifteen": "15", "sixteen": "16", "seventeen": "17", "eighteen": "18",
    "nineteen": "19", "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "sixty": "60",
    "seventy": "70", "eighty": "80", "ninety": "90",
}
_ARTICLES = frozenset({"a", "an", "the"})
_ES_STEM = ("s", "x", "z", "ch", "sh")
# % $ + . / - stay: they distinguish '1%' from '$1' from '1', and '40+' from '40'
_ANSWER_PUNCT = re.compile(r"[^\w%$+./\- ]+")
_ANSWER_THOUSANDS = re.compile(r"(?<=\d),(?=\d\d\d(\D|$))")
_ANSWER_NUM = re.compile(r"^[\-+]?\d*\.?\d+$")
_ANSWER_SUFFIX = re.compile(r"^([\-+]?\d*\.?\d+)(k|m|bn|b)$")


def _answer_tokens(s: str) -> str:
    t = _ANSWER_THOUSANDS.sub("", unicodedata.normalize("NFKC", s or "").casefold())
    out = []
    for tok in _ANSWER_PUNCT.sub(" ", t).split():
        tok = tok.rstrip(".") or tok          # sentence-final dot; '.01' keeps its leading point
        tok = NUMBER_WORDS.get(tok, tok)
        if tok in _ARTICLES:
            continue
        if len(tok) > 3 and tok.endswith("es") and tok[:-2].endswith(_ES_STEM):
            tok = tok[:-2]                    # boxes -> box, dishes -> dish
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]                    # oranges -> orange, scientists -> scientist
        if tok:
            out.append(tok)
    return " ".join(out)


def answer_norm_text(s: str) -> str:
    """Canonical form of a SHORT ANSWER: :func:`normalize_text` plus number words, articles, plural
    's' and numeric formatting. A number keeps its unit marker, so '1', '1.0', '001' and 'one' share a
    key while '1%', '$1.00' and '40+' each keep their own.

    Returns a plain string (the key is ``content_key`` of its utf-8 bytes, as for ``normalize_text``);
    equality of this string is an equivalence relation, which the mask requires."""
    lex = _answer_tokens(s)
    t, unit = lex, ""
    if t.endswith("%"):
        unit, t = "pct", t[:-1].strip()
    elif t.startswith("$"):
        unit, t = "usd", t[1:].strip()
    mult = 1.0
    m = _ANSWER_SUFFIX.match(t)
    if m:
        t, mult = m.group(1), {"k": 1e3, "m": 1e6, "bn": 1e9, "b": 1e9}[m.group(2)]
    if _ANSWER_NUM.match(t):
        try:
            return f"#{unit}:{float(t) * mult!r}"
        except ValueError:
            pass
    return lex


def _sig_halves(sig: str) -> tuple[str, str]:
    if sig not in MODALITY_SIGS:
        raise RecordError(f"modality_sig {sig!r} not in {MODALITY_SIGS}")
    q, t = sig.split(">")
    return q, t


def record_key_for(rec: RecordV2 | Mapping[str, Any]) -> int:
    r = _as_record(rec)
    parts = []
    for name in RECORD_KEY_FIELDS:
        v = getattr(r, name)
        parts.append(v.encode("utf-8") if isinstance(v, str) else bytes(v))
    return content_key(*parts)


def target_key_for(modality_sig: str, target_image: bytes = b"", target_text: str = "", *,
                   answer_norm: bool = False) -> int:
    """Target key per the module docstring; raises RecordError when the target is missing.

    ``answer_norm`` switches the text part to :func:`answer_norm_text` (loss-time key of short-answer
    datasets). Never pass it when writing a record's stored ``target_key``."""
    _, t = _sig_halves(modality_sig)
    norm = (answer_norm_text(target_text) if answer_norm else normalize_text(target_text)).encode("utf-8")
    if "i" in t and not target_image:
        raise RecordError(f"{modality_sig}: target_image is empty")
    if "t" in t and not norm:
        raise RecordError(f"{modality_sig}: target_text is empty after normalization")
    if t == "t":
        return content_key(norm)
    if t == "i":
        return content_key(target_image)
    return content_key(target_image, norm)


def group_key_for(source_image: bytes) -> int:
    if not isinstance(source_image, (bytes, bytearray, memoryview)) or len(source_image) == 0:
        raise RecordError("group_key_for needs non-empty source image bytes")
    return content_key(source_image)


def assign_keys(rec: RecordV2, *, source_image: bytes | None = None) -> RecordV2:
    """Fill record_key and target_key (and group_key when ``source_image`` is given), in place."""
    rec.record_key = record_key_for(rec)
    rec.target_key = target_key_for(rec.modality_sig, rec.target_image, rec.target_text)
    if source_image is not None:
        rec.group_key = group_key_for(source_image)
    return rec


# --------------------------------------------------------------------------- codec
def _check_int64(name: str, v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise RecordError(f"{name}: expected int, got {type(v).__name__}")
    if not _INT64_MIN <= v <= _INT64_MAX:
        raise RecordError(f"{name}: {v} outside int64 range")
    return v


def _check_float32(name: str, v: Any) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise RecordError(f"{name}: expected float, got {type(v).__name__}")
    v = float(v)
    if not math.isfinite(v) or abs(v) > _FLOAT32_MAX:
        raise RecordError(f"{name}: {v!r} is not a finite float32")
    return v


def _check_str(name: str, v: Any) -> bytes:
    if not isinstance(v, str):
        raise RecordError(f"{name}: expected str, got {type(v).__name__}")
    try:
        return v.encode("utf-8")
    except UnicodeEncodeError as e:
        raise RecordError(f"{name}: not encodable as utf-8 ({e})") from None


def _check_bytes(name: str, v: Any) -> bytes:
    if not isinstance(v, (bytes, bytearray, memoryview)):
        raise RecordError(f"{name}: expected bytes, got {type(v).__name__}")
    return bytes(v)


_CHECK = {"int": _check_int64, "float": _check_float32, "str": _check_str, "bytes": _check_bytes}


def _features(rec: RecordV2) -> dict[str, tuple[str, list]]:
    feats: dict[str, tuple[str, list]] = {}
    for name, kind, card in FIELDS:
        v = getattr(rec, name)
        check = _CHECK[kind]
        if card == "scalar":
            values = [check(name, v)]
        else:
            if not isinstance(v, (list, tuple)):
                raise RecordError(f"{name}: expected a list, got {type(v).__name__}")
            values = [check(f"{name}[{i}]", x) for i, x in enumerate(v)]
        feats[name] = (_WIRE_KIND[kind], values)
    return feats


def encode_example(rec: RecordV2 | Mapping[str, Any]) -> bytes:
    """RecordV2 (or a field mapping) -> serialized tf.train.Example. No validation of meaning;
    see :func:`validate_record`."""
    return tp.encode_example(_features(_as_record(rec)), packed=True, sort_keys=True)


_DEFAULTS = RecordV2()


def _default(name: str):
    return getattr(_DEFAULTS, name) if _FIELD_INFO[name][1] == "scalar" else []


def decode_example(payload: bytes | memoryview, *, strict: bool = False) -> RecordV2:
    """Serialized tf.train.Example -> RecordV2.

    Missing features and features with no values get the field default. A scalar with more
    than one value, a kind that contradicts the schema, or invalid utf-8 raises RecordError.
    With ``strict`` unknown feature names also raise; otherwise they are ignored."""
    try:
        ex = tp.parse_example(payload)
    except tp.ProtoError as e:
        raise RecordError(f"malformed Example: {e}") from None
    if strict:
        unknown = set(ex) - set(_FIELD_INFO)
        if unknown:
            raise RecordError(f"unknown feature(s): {sorted(unknown)}")
    out: dict[str, Any] = {}
    for name, kind, card in FIELDS:
        wire, values = ex.get(name, (None, []))
        if wire is None or not values:
            out[name] = _default(name)
            continue
        if wire != _WIRE_KIND[kind]:
            raise RecordError(f"{name}: stored as {wire}, schema says {_WIRE_KIND[kind]}")
        if kind == "str":
            try:
                values = [bytes(v).decode("utf-8") for v in values]
            except UnicodeDecodeError as e:
                raise RecordError(f"{name}: invalid utf-8 ({e})") from None
        elif kind == "bytes":
            values = [bytes(v) for v in values]
        elif kind == "float":
            values = [float(v) for v in values]
        else:
            values = [int(v) for v in values]
        if card == "scalar":
            if len(values) != 1:
                raise RecordError(f"{name}: scalar feature has {len(values)} values")
            out[name] = values[0]
        else:
            out[name] = values
    return RecordV2(**out)


# --------------------------------------------------------------------------- validation
def record_problems(rec: RecordV2 | Mapping[str, Any], *, check_keys: bool = True) -> list[str]:
    """Every problem found with ``rec`` (empty list = valid).

    Modality rule, for query side Q and target side T of ``modality_sig``:
      * Q is exact: ``i`` in Q requires a non-empty query_image, otherwise it must be empty;
        ``t`` in Q requires a non-blank query_text, otherwise it must be empty.
      * T: ``i`` in T requires a non-empty target_image, otherwise it must be empty; ``t`` in
        T requires a non-blank target_text. When T is ``i`` the target_text is optional (and
        ignored by target_key), e.g. ``it>i`` needs query_image, query_text, target_image.
    Negatives: no empty entries, no negative equal to the positive, and neg_scores empty or
    one score per negative. A text negative equals the positive when its normalized text
    equals the normalized target_text; an image negative when its bytes equal target_image.
    So ``it>it`` rows whose negatives share the target image (RefCOCO-Matching style: same
    image, another object's expression) store them as ``neg_texts`` only, and a query_image
    identical to target_image is valid. With ``check_keys`` record_key and target_key must
    equal their recomputed values (group_key needs the source image and is not checked)."""
    try:
        r = _as_record(rec)
    except (RecordError, TypeError) as e:
        return [str(e)]
    problems: list[str] = []
    err = problems.append
    try:
        _features(r)
    except RecordError as e:
        return [str(e)]

    if not r.dataset_id.strip():
        err("dataset_id is empty")
    if r.modality_sig not in MODALITY_SIGS:
        err(f"modality_sig {r.modality_sig!r} not in {MODALITY_SIGS}")
    else:
        q, t = r.modality_sig.split(">")
        sig = r.modality_sig
        if "i" in q and not r.query_image:
            err(f"{sig}: query_image must be present")
        elif "i" not in q and r.query_image:
            err(f"{sig}: query_image must be empty")
        if "t" in q and not r.query_text.strip():
            err(f"{sig}: query_text must be non-blank")
        elif "t" not in q and r.query_text:
            err(f"{sig}: query_text must be empty")
        if "i" in t and not r.target_image:
            err(f"{sig}: target_image must be present")
        elif "i" not in t and r.target_image:
            err(f"{sig}: target_image must be empty")
        if "t" in t and not r.target_text.strip():
            err(f"{sig}: target_text must be non-blank")

    for i, s in enumerate(r.neg_texts):
        if not s.strip():
            err(f"neg_texts[{i}] is blank")
        elif r.target_text.strip() and normalize_text(s) == normalize_text(r.target_text):
            err(f"neg_texts[{i}] equals the target text")
    for i, b in enumerate(r.neg_images):
        if len(b) == 0:
            err(f"neg_images[{i}] is empty")
        elif r.target_image and bytes(b) == bytes(r.target_image):
            err(f"neg_images[{i}] equals the target image")
    n_neg = len(r.neg_texts) + len(r.neg_images)
    if r.neg_scores and len(r.neg_scores) != n_neg:
        err(f"neg_scores has {len(r.neg_scores)} values for {n_neg} negatives")
    if r.pos_rank < -1:
        err(f"pos_rank {r.pos_rank} < -1")

    if check_keys and r.modality_sig in MODALITY_SIGS:
        if r.record_key != record_key_for(r):
            err(f"record_key {r.record_key} != recomputed {record_key_for(r)}")
        try:
            tk = target_key_for(r.modality_sig, r.target_image, r.target_text)
        except RecordError:
            tk = None                       # already reported by the modality rule
        if tk is not None and r.target_key != tk:
            err(f"target_key {r.target_key} != recomputed {tk}")
    return problems


def validate_record(rec: RecordV2 | Mapping[str, Any], *, check_keys: bool = True) -> None:
    """Raise RecordError listing every problem; return None when the record is valid."""
    problems = record_problems(rec, check_keys=check_keys)
    if problems:
        raise RecordError(f"{len(problems)} record problem(s): " + "; ".join(problems))


# --------------------------------------------------------------------------- fast CRC-32C
# Output framing needs CRC-32C over every payload. ``tfrecord_peek.crc32c`` is pure Python
# plus numpy (~15-35 MB/s), which made it most of a builder's CPU time. When a C
# implementation is importable it is used instead; the frame bytes are identical either way
# (tests compare them). ``OPENEMBED_FAST_CRC32C=0`` in the environment disables the fast path.
def _masked(crc: int) -> int:
    return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF


def _load_crc_backend(name: str) -> Callable[[bytes], int]:
    if name == "google_crc32c":
        import google_crc32c
        if getattr(google_crc32c, "implementation", None) != "c":
            raise ImportError("google_crc32c has no C extension (its pure-Python fallback is slow)")
        return lambda data: google_crc32c.value(bytes(data))
    if name == "crc32c":
        import crc32c
        return crc32c.crc32c
    raise ValueError(f"unknown CRC-32C backend {name!r}")


_CRC_BACKENDS = ("google_crc32c", "crc32c")
_fast_crc: tuple[str, Callable[[bytes], int]] | None = None


def set_fast_crc32c(backend: bool | str | None = True) -> str | None:
    """Choose the framing CRC. ``True``: best importable C backend; ``False``/``None``: the
    ``tfrecord_peek`` fallback; a backend name forces it (ImportError when unavailable).
    Returns the active backend name, or None for the fallback."""
    global _fast_crc
    if backend is True:
        _fast_crc = None
        for name in _CRC_BACKENDS:
            try:
                _fast_crc = (name, _load_crc_backend(name))
                break
            except ImportError:
                continue
    elif backend is False or backend is None:
        _fast_crc = None
    else:
        _fast_crc = (backend, _load_crc_backend(backend))
    return fast_crc32c_backend()


def fast_crc32c_backend() -> str | None:
    return _fast_crc[0] if _fast_crc else None


set_fast_crc32c(os.environ.get("OPENEMBED_FAST_CRC32C", "1").strip().lower() not in ("0", "false", "no"))


def frame_record(payload: bytes | bytearray | memoryview) -> bytes:
    """One TFRecord frame around ``payload``: byte-identical to ``tfrecord_peek.frame_record``,
    computed with the fast CRC-32C backend when one is active."""
    if _fast_crc is None:
        return tp.frame_record(bytes(payload))
    crc = _fast_crc[1]
    payload = bytes(payload)
    ln = struct.pack("<Q", len(payload))
    return b"".join((ln, struct.pack("<I", _masked(crc(ln))), payload,
                     struct.pack("<I", _masked(crc(payload)))))


# --------------------------------------------------------------------------- IO
class TFRecordShardWriter:
    """Write RecordV2 rows to a local TFRecord file (framing via :func:`frame_record`).

    Rows go to ``<path>.tmp-<pid>``, which is renamed to ``path`` when the context exits
    cleanly and deleted when it exits with an exception, so a finished path is always a
    complete shard. Existing files are refused unless ``overwrite=True``."""

    def __init__(self, path: str, *, validate: bool = True, check_keys: bool = True,
                 overwrite: bool = False):
        self.path = os.fspath(path)
        self.validate, self.check_keys, self.overwrite = validate, check_keys, overwrite
        self.tmp_path = f"{self.path}.tmp-{os.getpid()}"
        self._fh = None
        self.records = 0
        self.bytes_written = 0

    def __enter__(self) -> "TFRecordShardWriter":
        if os.path.exists(self.path) and not self.overwrite:
            raise FileExistsError(self.path)
        self._fh = open(self.tmp_path, "wb")
        return self

    def write(self, rec: RecordV2 | Mapping[str, Any]) -> int:
        """Encode (and by default validate) one row; returns the framed size in bytes."""
        if self._fh is None:
            raise RuntimeError("writer is not open (use it as a context manager)")
        if self.validate:
            validate_record(rec, check_keys=self.check_keys)
        frame = frame_record(encode_example(rec))
        self._fh.write(frame)
        self.records += 1
        self.bytes_written += len(frame)
        return len(frame)

    def __exit__(self, exc_type, exc, tb) -> None:
        fh, self._fh = self._fh, None
        if fh is None:
            return
        try:
            if exc_type is None:
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            fh.close()
        if exc_type is None:
            os.replace(self.tmp_path, self.path)
        else:
            try:
                os.remove(self.tmp_path)
            except FileNotFoundError:
                pass


def iter_records(uri: str, *, verify: str = "full", limit: int | None = None,
                 strict: bool = False) -> Iterator[RecordV2]:
    """Decode RecordV2 rows from a local path or gs:// object (CRCs checked by default)."""
    src = tp.RecordSource(uri)
    try:
        stream = src.__enter__()
        for payload in tp.iter_tfrecord(stream, verify=verify, limit=limit):
            yield decode_example(payload, strict=strict)
    finally:
        src.close()
