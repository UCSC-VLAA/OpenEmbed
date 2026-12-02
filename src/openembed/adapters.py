"""Read-time adapters: existing TFRecord rows -> RecordV2 (plan section C'1).

TB-scale corpora are not rewritten. Every training host parses a raw ``tf.train.Example``
and turns it into zero or more :class:`openembed.records.RecordV2` rows in memory, with every
transform the registry declares applied here, as pure functions:

    adapt(spec, raw_example, *, instructions, ctx) -> Iterator[RecordV2]

``spec.adapter`` selects the adapter from :data:`ADAPTERS`. Standard library + numpy (via
``records``); PIL is imported lazily by ``caption_pool`` only; a ``tokenizers.Tokenizer``
is optional (``ctx.tokenizer``). No TensorFlow.

Input forms
-----------
``raw_example`` may be the serialized Example bytes, the ``tfrecord_peek.parse_example``
dict ``{name: (kind, values)}``, or a plain ``{name: values}`` / ``{name: scalar}`` dict
(e.g. numpy values from ``tf.io.parse_single_example``). ``v2native`` needs the kinds and
re-encodes plain dicts, so prefer bytes or the peek form for it.

What every adapter does (``_finish``)
-------------------------------------
* ``dataset_id`` / ``wemm_type`` / ``task_subtype`` / ``modality_sig`` come from the spec.
* ``instruction`` stays ``""``: the loader resolves it from the registry at train time.
  Residue needles = every registry instruction, the spec's stored prefix (both also without
  their final ``.``/``:``) and :data:`CANDIDATE_MARKERS`. A negative containing one is dropped
  (``neg_drop:instruction_residue``); a ``query_text`` or ``target_text`` containing one
  REJECTS the row (``invalid:instruction_residue``).
* ``provenance`` = ``"<uri>#<ordinal>"`` of the raw record (``ctx.uri`` / ``ctx.ordinal``);
  rows emitted from one raw record by a list (enrich QA) append ``|qa=<i>``; ``v2native``
  appends the stored provenance as ``|<stored>``.
* ``record_key`` / ``target_key`` per ``records.py``. ``group_key`` = content key of the
  source image (the image the row was derived from): the query image when there is one,
  otherwise the target image; text-only rows use ``content_key(b"text", normalize_text(query))``.
  ``spec.group_key_field`` overrides: ``sha1:<field>`` = ``content_key`` of that raw bytes
  field (the ``sha1:`` spelling is the registry's; the hash is records.py's blake2b-64),
  ``sha256`` = ``content_key(b"sha256", <hex>)``, any other name = ``content_key(b"<name>",
  value)``; an empty field falls back to the default. enrich always uses the image content
  key (see ``_adapt_enrich``).
* ``records.record_problems(check_keys=False)`` runs on every row (keys were just computed
  from the same fields). A row with problems is counted ``invalid:<problem>`` and dropped,
  unless ``ctx.keep_invalid`` (verification mode).
* Negatives: blank entries dropped, a negative equal to the positive (``normalize_text`` for
  text, bytes for images) dropped, duplicates dropped (first kept); each drop is counted
  ``neg_drop:<reason>``.

Negative sources materialized here: ``neg_text`` (``\\x1f``-split), ``cand_neg_jpg``,
``source_image`` (the query image of composed/edit rows, ``neg_primary == "source_image"``,
same bytes object, never equal to the target), enrich sibling QA answers, distill
candidates, MCQ distractors (``mcq_letter_to_option``). Not materialized (loader side):
``label_pool`` (needs the dataset label set) and ``mined`` (side-cars).

Counters (``ctx.stats``): ``raw``, ``emit``, ``skip:src_filter``, ``drop:<reason>`` (gates),
``invalid:<reason>`` (validation), ``fix:<transform>`` (applied transforms),
``warn:<condition>``, ``neg_drop:<reason>``.

Adapters
--------
``legacy6`` (fields ``jpg/text/query_text/neg_text/cand_jpg/src``), by ``spec.layout``:
  * ``img_anchor``: query = ``jpg`` (+ cleaned ``query_text``), target = ``text``. With
    ``modality_sig == "t>i"`` and a ``*_flip`` subtype (DocVQA/InfoVQA/docmatix question ->
    page) query = cleaned question, target = ``jpg``; the answer and ``neg_text`` are unused.
  * ``t2i_in_jpg`` (reversed rows): query = cleaned ``text``, target = ``jpg``;
    ``query_text`` is expected empty (``warn:t2i_query_text_nonempty``).
  * ``text_anchor``: query = cleaned ``query_text``; target = ``text`` (``>t``) or
    ``cand_jpg`` (``>i``).
  * ``img2img``: query = ``jpg`` (+ cleaned ``query_text``), target = ``cand_jpg``; a row whose
    target is byte-identical to its source image is dropped (``drop:source_equals_target``;
    1.3% of sampled CIRR rows).
  Query cleaning = media placeholders removed, ``legacy_prefix`` removed from the front
  (``warn:prefix_missing`` when absent), ``suffix_strip_regex`` removed from the end, strip.
``distill`` (family H, ``cand_texts``/``teacher_scores``): layout of ``img_anchor``;
  ``cand_texts[0]`` must equal ``text`` (else ``drop:distill_slot0_mismatch``); negatives are
  ``cand_texts[1:]`` whose score is ``< rel * pos`` and ``< abs`` (defaults 0.5 / 0.3);
  ``pos_score``, ``neg_scores`` (kept negatives), ``pos_rank`` (# candidates scoring above
  the positive) are recorded.
``v3`` (``stage0/v3`` + topup: ``jpg/query_text/text/cand_jpg/cand_neg_jpg/neg_text/license``):
  direction from ``modality_sig`` (``t>t``, ``i>t``/``it>t`` with ``jpg``, ``t>i`` with
  ``cand_jpg``); the stored random template / fixed prefix is removed with the spec's
  prefix/regex; ``license`` copied; a ``uid`` field, when present, is the group identity.
``enrich`` (``enrich_train_v1``, one raw record per image) feeds several logical datasets by
  ``spec.enrich_family``; gate ``ann_status == 0`` for every family:
  ``cap_web`` (``html.unescape(web_caption)``), ``cap_dense`` (``detailed_caption``),
  ``ret`` (``ret_conf >= min`` and non-empty ``ret_query``), ``qa_<subtype>`` / ``qa_misc``
  (one row per QA example of that subtype with ``qa_conf >= min``; negatives = the other
  gated answers on the same image whose normalized text differs).
``caption_pool`` (Recap-DataComp-1B ``cp_from_jax``, DataComp-DFN, Penguin-Recap): one row per
  image, caption field by dataset (:data:`CAPTION_POOL_FIELDS`); raw alt-text (``txt``/
  ``caption``) is HTML-unescaped like enrich web captions; filters ``status == "success"``
  (when the field exists), min image side, caption token length (``ctx.tokenizer`` without
  special tokens, else ``ceil(chars / chars_per_token)``), blank or placeholder images
  (:class:`CaptionPoolConfig`). ``group_key`` from ``sha256`` (Penguin has none: image key).
``v2native``: identity through ``records.decode_example``; ``dataset_id`` and
  ``modality_sig`` must match the spec (else ``invalid:*``); ``wemm_type``/``task_subtype``
  are overwritten from the spec (``fix:*_from_spec``, not key fields); ``instruction``
  cleared.

Label maps (``spec.label_map``) apply to the target text and every text negative:
``places365_eval`` (v3 ``bus station indoor`` -> eval ``bus_station-indoor``, table
:data:`PLACES365_EVAL_LABELS` copied from MMEB ``Place365`` ``tgt_text``),
``strip_trailing_period`` (one final ``.`` off answers of <= 5 words without an inner
``". "``), ``mcq_letter_to_option`` (option letter -> option text, ``Choices:`` block and
the answer-format line removed from the query, the other options become negatives).
:data:`LEMMA_POLICY` applies the IN-21K first-lemma rule to targets and negatives.
"""
from __future__ import annotations

import html
import io
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from openembed import records as R
from openembed.records import RecordV2
from openembed.registry import ENRICH_QA_GROUPS, ENRICH_QA_SUBTYPES, FLIP_SUFFIX, DatasetSpec
from openembed.tools import tfrecord_peek as tp

__all__ = [
    "ADAPTER_VERSION", "ADAPTERS", "AdapterError", "AdapterContext", "CaptionPoolConfig",
    "CAPTION_POOL_FIELDS", "LEMMA_POLICY", "MEDIA_PLACEHOLDERS", "PLACES365_EVAL_LABELS",
    "adapt", "adapt_payload", "iter_adapted", "normalize_example", "clean_query",
    "map_places365", "strip_trailing_period", "mcq_letter_to_option", "first_lemma",
    "distill_keep", "residue_needles", "group_key_for_spec",
]

ADAPTER_VERSION = "wemm_adapters_v1"

# Placeholders WeMM's processor strips from text (prompt_format.MEDIA_PLACEHOLDERS) + <video>.
MEDIA_PLACEHOLDERS = ("<|image_1|>", "<image>", "<|image_pad|>", "<|IMAGE|>", "<|video_pad|>",
                      "<|VIDEO|>", "<video>")

SHORT_ANSWER_MAX_WORDS = 5
_RESIDUE_MIN_CHARS = 16

# Candidate-side prompt text and answer-format lines that must never be content. Together with
# every registry instruction and the spec's stored prefix they form the residue needles:
# a hit in query_text/target_text rejects the row, a hit in a negative drops that negative
# (e.g. mmeb_distill_tfrecords/VisualNews_i2t candidates "<|image_1|>\nRepresent the given image.").
CANDIDATE_MARKERS = (
    "Represent the given image",
    "Represent the given cropped image of the object",
    "Represent the given Wikipedia image with related text information",
    "Represent the given image with related text information",
    "Represent the user's input",
    "Answer the question using a single word or phrase",
    "Answer with the option's letter from the given choices directly",
)

# caption_pool: dataset name -> candidate raw fields (first present and non-blank wins).
CAPTION_POOL_FIELDS: dict[str, tuple[str, ...]] = {
    "recap/dc1b_raw": ("txt", "caption"),
    "recap/dc1b_dense": ("llava_llama3_condition_True_dense_weighted_topk",),
    "recap/dc1b_short": ("llava_caption",),
    "dfn/raw": ("txt", "caption"),
    "dfn/dense": ("llava_llama3_condition_True_dense_weighted_topk",),
    "penguin/dense": ("response",),
}
_CAPTION_POOL_SUBTYPE_FIELDS: dict[str, tuple[str, ...]] = {
    "web_caption": ("txt", "caption"),
    "dense_recap": ("llava_llama3_condition_True_dense_weighted_topk", "response"),
    "short_recap": ("llava_caption",),
}

# Dataset name -> label policy applied to target and text negatives (not in the registry's
# LABEL_MAPS vocabulary; the plan fixes IN-21K to the first WordNet lemma on both sides).
LEMMA_POLICY: dict[str, str] = {"cls/imagenet21k": "first_lemma"}

# MMEB-v2 Place365 test `tgt_text` label vocabulary (ziyjiang/MMEB_Test_Instruct, 1,000 rows,
# 365 distinct labels; copied from eval-host ~/mmeb_eval/data/image-query/Place365/test-*.parquet,
# sha256 of "\n".join(labels) = f201d7f89d999396a7cca2e1ff54b9b4b70396542653fe7e3d6530116f27c48f).
# Replacing "_" and "-" with spaces is injective over this set.
PLACES365_EVAL_LABELS: tuple[str, ...] = (
    'airfield', 'airplane_cabin', 'airport_terminal', 'alcove', 'alley', 'amphitheater',
    'amusement_arcade', 'amusement_park', 'apartment_building-outdoor', 'aquarium', 'aqueduct',
    'arcade', 'arch', 'archaelogical_excavation', 'archive', 'arena-hockey', 'arena-performance',
    'arena-rodeo', 'army_base', 'art_gallery', 'art_school', 'art_studio', 'artists_loft',
    'assembly_line', 'athletic_field-outdoor', 'atrium-public', 'attic', 'auditorium',
    'auto_factory', 'auto_showroom', 'badlands', 'bakery-shop', 'balcony-exterior',
    'balcony-interior', 'ball_pit', 'ballroom', 'bamboo_forest', 'bank_vault', 'banquet_hall',
    'bar', 'barn', 'barndoor', 'baseball_field', 'basement', 'basketball_court-indoor',
    'bathroom', 'bazaar-indoor', 'bazaar-outdoor', 'beach', 'beach_house', 'beauty_salon',
    'bedchamber', 'bedroom', 'beer_garden', 'beer_hall', 'berth', 'biology_laboratory',
    'boardwalk', 'boat_deck', 'boathouse', 'bookstore', 'booth-indoor', 'botanical_garden',
    'bow_window-indoor', 'bowling_alley', 'boxing_ring', 'bridge', 'building_facade',
    'bullring', 'burial_chamber', 'bus_interior', 'bus_station-indoor', 'butchers_shop',
    'butte', 'cabin-outdoor', 'cafeteria', 'campsite', 'campus', 'canal-natural', 'canal-urban',
    'candy_store', 'canyon', 'car_interior', 'carrousel', 'castle', 'catacomb', 'cemetery',
    'chalet', 'chemistry_lab', 'childs_room', 'church-indoor', 'church-outdoor', 'classroom',
    'clean_room', 'cliff', 'closet', 'clothing_store', 'coast', 'cockpit', 'coffee_shop',
    'computer_room', 'conference_center', 'conference_room', 'construction_site',
    'corn_field', 'corral', 'corridor', 'cottage', 'courthouse', 'courtyard', 'creek',
    'crevasse', 'crosswalk', 'dam', 'delicatessen', 'department_store', 'desert-sand',
    'desert-vegetation', 'desert_road', 'diner-outdoor', 'dining_hall', 'dining_room',
    'discotheque', 'doorway-outdoor', 'dorm_room', 'downtown', 'dressing_room', 'driveway',
    'drugstore', 'elevator-door', 'elevator_lobby', 'elevator_shaft', 'embassy',
    'engine_room', 'entrance_hall', 'escalator-indoor', 'excavation', 'fabric_store', 'farm',
    'fastfood_restaurant', 'field-cultivated', 'field-wild', 'field_road', 'fire_escape',
    'fire_station', 'fishpond', 'flea_market-indoor', 'florist_shop-indoor', 'food_court',
    'football_field', 'forest-broadleaf', 'forest_path', 'forest_road', 'formal_garden',
    'fountain', 'galley', 'garage-indoor', 'garage-outdoor', 'gas_station', 'gazebo-exterior',
    'general_store-indoor', 'general_store-outdoor', 'gift_shop', 'glacier', 'golf_course',
    'greenhouse-indoor', 'greenhouse-outdoor', 'grotto', 'gymnasium-indoor', 'hangar-indoor',
    'hangar-outdoor', 'harbor', 'hardware_store', 'hayfield', 'heliport', 'highway',
    'home_office', 'home_theater', 'hospital', 'hospital_room', 'hot_spring', 'hotel-outdoor',
    'hotel_room', 'house', 'hunting_lodge-outdoor', 'ice_cream_parlor', 'ice_floe',
    'ice_shelf', 'ice_skating_rink-indoor', 'ice_skating_rink-outdoor', 'iceberg', 'igloo',
    'industrial_area', 'inn-outdoor', 'islet', 'jacuzzi-indoor', 'jail_cell',
    'japanese_garden', 'jewelry_shop', 'junkyard', 'kasbah', 'kennel-outdoor',
    'kindergarden_classroom', 'kitchen', 'lagoon', 'lake-natural', 'landfill',
    'landing_deck', 'laundromat', 'lawn', 'lecture_room', 'legislative_chamber',
    'library-indoor', 'library-outdoor', 'lighthouse', 'living_room', 'loading_dock', 'lobby',
    'lock_chamber', 'locker_room', 'mansion', 'manufactured_home', 'market-indoor',
    'market-outdoor', 'marsh', 'martial_arts_gym', 'mausoleum', 'medina', 'mezzanine',
    'moat-water', 'mosque-outdoor', 'motel', 'mountain', 'mountain_path', 'mountain_snowy',
    'movie_theater-indoor', 'museum-indoor', 'museum-outdoor', 'music_studio', 'natural_history_museum',
    'nursery', 'nursing_home', 'oast_house', 'ocean', 'office', 'office_building',
    'office_cubicles', 'oilrig', 'operating_room', 'orchard', 'orchestra_pit', 'pagoda',
    'palace', 'pantry', 'park', 'parking_garage-indoor', 'parking_garage-outdoor',
    'parking_lot', 'pasture', 'patio', 'pavilion', 'pet_shop', 'pharmacy', 'phone_booth',
    'physics_laboratory', 'picnic_area', 'pier', 'pizzeria', 'playground', 'playroom',
    'plaza', 'pond', 'porch', 'promenade', 'pub-indoor', 'racecourse', 'raceway', 'raft',
    'railroad_track', 'rainforest', 'reception', 'recreation_room', 'repair_shop',
    'residential_neighborhood', 'restaurant', 'restaurant_kitchen', 'restaurant_patio',
    'rice_paddy', 'river', 'rock_arch', 'roof_garden', 'rope_bridge', 'ruin', 'runway',
    'sandbox', 'sauna', 'schoolhouse', 'science_museum', 'server_room', 'shed', 'shoe_shop',
    'shopfront', 'shopping_mall-indoor', 'shower', 'ski_resort', 'ski_slope', 'sky',
    'skyscraper', 'slum', 'snowfield', 'soccer_field', 'stable', 'stadium-baseball',
    'stadium-football', 'stadium-soccer', 'stage-indoor', 'stage-outdoor', 'staircase',
    'storage_room', 'street', 'subway_station-platform', 'supermarket', 'sushi_bar', 'swamp',
    'swimming_hole', 'swimming_pool-indoor', 'swimming_pool-outdoor', 'synagogue-outdoor',
    'television_room', 'television_studio', 'temple-asia', 'throne_room', 'ticket_booth',
    'topiary_garden', 'tower', 'toyshop', 'train_interior', 'train_station-platform',
    'tree_farm', 'tree_house', 'trench', 'tundra', 'underwater-ocean_deep', 'utility_room',
    'valley', 'vegetable_garden', 'veterinarians_office', 'viaduct', 'village', 'vineyard',
    'volcano', 'volleyball_court-outdoor', 'waiting_room', 'water_park', 'water_tower',
    'waterfall', 'watering_hole', 'wave', 'wet_bar', 'wheat_field', 'wind_farm', 'windmill',
    'yard', 'youth_hostel', 'zen_garden',
)


class AdapterError(ValueError):
    """Configuration error (unknown adapter, layout, family or caption field)."""


# --------------------------------------------------------------------------- context
@dataclass(frozen=True)
class CaptionPoolConfig:
    """Filters for the raw caption pools (plan section C'')."""

    min_side: int = 64                 # decoded image min(width, height)
    min_tokens: int = 5                # caption tokens (tokenizer, no special tokens)
    max_tokens: int = 512
    chars_per_token: float = 4.0       # proxy when ctx.tokenizer is None: ceil(chars / cpt). Measured
                                       # with local_qwen35_config/tokenizer.json on the C'2 sample: raw
                                       # alt-text 3.5-3.7 chars/token (recap 3.54, dfn 3.71), recaps
                                       # 4.6-5.0 (short 4.59, dense 4.84/4.87, penguin 5.04). At 4.0 the
                                       # proxy under-counts raw alt-text by ~10% and over-counts recaps by
                                       # ~20%; prefer the tokenizer where the filter edges matter.
    min_image_bytes: int = 64          # below this nothing decodable is left; NOT a placeholder test
                                       # (a 94-byte 220x147 WebP French flag in Penguin is real content)
    blank_thumb: int = 256             # blank test runs on a <= this many px grayscale thumbnail
    blank_max_std: float = 2.0         # near-constant: grayscale std at or below -> blank
    blank_max_edge_p99: float = 1.25   # structure-free: p99 of |gray - 3x3 box blur| at or below -> blank
    check_blank: bool = True


@dataclass
class AdapterContext:
    """Per-stream state: position of the current raw record, filters, knobs and counters."""

    uri: str = ""
    ordinal: int = 0
    source_filters: Mapping[str, str] = field(default_factory=dict)
    stats: Counter = field(default_factory=Counter)
    validate: bool = True
    keep_invalid: bool = False
    tokenizer: Any = None
    enrich_min_conf: float = 0.8
    distill_rel: float = 0.5
    distill_abs: float = 0.3
    materialize_source_image_neg: bool = True
    caption_pool: CaptionPoolConfig = field(default_factory=CaptionPoolConfig)
    collect_examples: int = 0          # keep up to N (detail, provenance) per counter key
    examples: dict = field(default_factory=dict)
    stripped: Counter = field(default_factory=Counter)   # collect_examples > 0: stripped text

    def at(self, uri: str, ordinal: int, source_filters: Mapping[str, str] | None = None
           ) -> "AdapterContext":
        self.uri, self.ordinal = uri, int(ordinal)
        if source_filters is not None:
            self.source_filters = dict(source_filters)
        return self

    @property
    def provenance(self) -> str:
        return f"{self.uri}#{self.ordinal}"

    def count(self, key: str, n: int = 1, detail: Any = None) -> None:
        self.stats[key] += n
        if self.collect_examples and detail is not None:
            lst = self.examples.setdefault(key, [])
            if len(lst) < self.collect_examples:
                lst.append((self.provenance, detail))


# --------------------------------------------------------------------------- raw access
def normalize_example(raw: Any) -> dict[str, list]:
    """Any accepted raw form -> ``{name: [values]}``."""
    if isinstance(raw, (bytes, bytearray, memoryview)):
        raw = tp.parse_example(raw)
    if not isinstance(raw, Mapping):
        raise TypeError(f"raw example must be bytes or a mapping, got {type(raw).__name__}")
    out: dict[str, list] = {}
    for name, v in raw.items():
        if (isinstance(v, tuple) and len(v) == 2 and (v[0] is None or isinstance(v[0], str))
                and isinstance(v[1], list)):
            v = v[1]
        elif isinstance(v, (bytes, bytearray, memoryview, str, int, float)):
            v = [v]
        elif hasattr(v, "tolist"):
            v = v.tolist()
            if not isinstance(v, list):
                v = [v]
        out[name] = list(v)
    return out


def _bytes(ex: Mapping[str, list], name: str) -> bytes:
    v = ex.get(name) or []
    if not v:
        return b""
    x = v[0]
    if isinstance(x, str):
        return x.encode("utf-8")
    return bytes(x)


def _bytes_list(ex: Mapping[str, list], name: str) -> list[bytes]:
    return [x.encode("utf-8") if isinstance(x, str) else bytes(x) for x in (ex.get(name) or [])]


def _decode(x: Any, ctx: AdapterContext) -> str:
    if isinstance(x, str):
        return x
    b = bytes(x)
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        ctx.count("fix:utf8_replaced")
        return b.decode("utf-8", "replace")


def _text(ex: Mapping[str, list], name: str, ctx: AdapterContext) -> str:
    v = ex.get(name) or []
    return _decode(v[0], ctx) if v else ""


def _texts(ex: Mapping[str, list], name: str, ctx: AdapterContext) -> list[str]:
    return [_decode(x, ctx) for x in (ex.get(name) or [])]


def _floats(ex: Mapping[str, list], name: str) -> list[float]:
    return [float(x) for x in (ex.get(name) or [])]


def _ints(ex: Mapping[str, list], name: str) -> list[int]:
    return [int(x) for x in (ex.get(name) or [])]


# --------------------------------------------------------------------------- text surgery
def _strip_placeholders(s: str, ctx: AdapterContext | None = None) -> str:
    if "<" not in s:
        return s
    out = s
    for tok in MEDIA_PLACEHOLDERS:
        if tok in out:
            out = out.replace(tok, "")
    if out != s and ctx is not None:
        ctx.count("fix:media_placeholder_stripped", detail=s[:80])
    return out


@lru_cache(maxsize=256)
def _compiled(regex: str) -> re.Pattern:
    return re.compile(regex)


def _strip_suffix_regex(s: str, regex: str) -> tuple[str, str]:
    """Remove the end-anchored ``regex`` match from ``s`` -> (kept, removed)."""
    pat = _compiled(regex)
    best = None
    for m in pat.finditer(s):
        if m.end() == len(s) or s[m.end():] == "\n":
            best = m
            break
    if best is None:
        return s, ""
    return s[:best.start()], s[best.start():]


def clean_query(spec: DatasetSpec, text: str, ctx: AdapterContext | None = None) -> str:
    """Media placeholders out, ``legacy_prefix`` off the front, ``suffix_strip_regex`` off the end."""
    ctx = ctx if ctx is not None else AdapterContext()
    s = _strip_placeholders(text, ctx).strip()
    prefix = spec.legacy_prefix
    if prefix:
        if s.startswith(prefix):
            s = s[len(prefix):]
            ctx.count("fix:prefix_stripped")
        elif s.startswith(prefix.rstrip()):
            s = s[len(prefix.rstrip()):]
            ctx.count("fix:prefix_stripped")
        else:
            ctx.count("warn:prefix_missing", detail=s[:120])
        s = s.strip()
    if spec.suffix_strip_regex:
        kept, removed = _strip_suffix_regex(s, spec.suffix_strip_regex)
        if removed:
            ctx.count("fix:suffix_stripped")
            if ctx.collect_examples:
                ctx.stripped[removed.strip()[:80]] += 1
            s = kept.strip()
        else:
            ctx.count("warn:suffix_regex_nomatch", detail=s[-120:])
    return s


def _clean_text(s: str, ctx: AdapterContext) -> str:
    return _strip_placeholders(s, ctx).strip()


def _split_negs(s: str, ctx: AdapterContext) -> list[str]:
    if not s:
        return []
    return [t for t in (_clean_text(p, ctx) for p in s.split("\x1f")) if t]


def _norm_label(s: str) -> str:
    return " ".join(s.replace("_", " ").replace("-", " ").split()).casefold()


_PLACES_MAP = {_norm_label(x): x for x in PLACES365_EVAL_LABELS}
assert len(_PLACES_MAP) == len(PLACES365_EVAL_LABELS) == 365, "Places365 map must be injective"


def map_places365(label: str) -> str | None:
    """v3 ``'bus station indoor'`` (or any ``_``/``-``/space spelling) -> eval label, else None."""
    return _PLACES_MAP.get(_norm_label(label))


def strip_trailing_period(s: str) -> str:
    """``'Yes.'`` -> ``'Yes'``: one final ``.`` off a short (<= 5 words) single-sentence answer."""
    t = s.rstrip()
    if (len(t) > 1 and t.endswith(".") and not t.endswith("..")
            and len(t.split()) <= SHORT_ANSWER_MAX_WORDS and ". " not in t):
        return t[:-1].rstrip()
    return s


def first_lemma(s: str) -> str:
    """``'display window, shop window'`` -> ``'display window'``."""
    return s.split(",", 1)[0].strip()


_MCQ_LINE = re.compile(r"^\(?([A-Z])[\).:]\s*(.*)$")
_MCQ_ANSWER = re.compile(r"^\(?([A-Z])\)?\.?$")
_MCQ_INSTRUCTION = re.compile(r"^Answer with the option'?s letter", re.IGNORECASE)


def mcq_letter_to_option(query: str, answer: str) -> tuple[str, str, list[str]] | None:
    """``(query with a Choices: block, letter)`` -> ``(question, option text, other options)``.

    Returns None when the block or the letter cannot be resolved."""
    head, sep, tail = query.partition("Choices:")
    if not sep:
        return None
    options: list[tuple[str, str]] = []
    rest_lines: list[str] = []
    in_block = True
    for line in tail.split("\n"):
        line_s = line.strip()
        if not line_s:
            continue
        m = _MCQ_LINE.match(line_s) if in_block else None
        if m and m.group(2).strip():
            options.append((m.group(1), m.group(2).strip()))
            continue
        in_block = False
        if not _MCQ_INSTRUCTION.match(line_s):
            rest_lines.append(line_s)
    if len(options) < 2:
        return None
    a = answer.strip()
    m = _MCQ_ANSWER.match(a)
    letters = dict(options)
    if m and m.group(1) in letters:
        pos = letters[m.group(1)]
    else:
        match = [t for _, t in options if R.normalize_text(t) == R.normalize_text(a)]
        if not match:
            return None
        pos = match[0]
    question = "\n".join([head.strip()] + rest_lines).strip()
    others = [t for _, t in options if R.normalize_text(t) != R.normalize_text(pos)]
    return question, pos, others


def distill_keep(score: float, pos_score: float, rel: float = 0.5, abs_max: float = 0.3) -> bool:
    """False-negative filter: keep a candidate iff ``score < rel*pos`` and ``score < abs_max``."""
    return score < rel * pos_score and score < abs_max


# --------------------------------------------------------------------------- keys & finish
def _text_group(query_text: str) -> int:
    return R.content_key(b"text", R.normalize_text(query_text).encode("utf-8"))


def group_key_for_spec(spec: DatasetSpec, ex: Mapping[str, list], rec: RecordV2,
                       ctx: AdapterContext, source_image: bytes | None = None) -> int:
    """Group identity per the module docstring (registry field first, then the default)."""
    f = spec.group_key_field
    if f:
        if f.startswith("sha1:"):
            raw = _bytes(ex, f[5:])
            if raw:
                return R.content_key(raw)
        elif f == "sha256":
            h = _text(ex, "sha256", ctx).strip().lower()
            if len(h) == 64 and all(c in "0123456789abcdef" for c in h):
                return R.content_key(b"sha256", h.encode("ascii"))
            if "sha256" not in ex:                # e.g. Penguin rows carry no sha256: image key
                ctx.count("fix:group_key_from_image")
                f = ""
        else:
            val = _bytes(ex, f)
            if val.strip():
                return R.content_key(f.encode("utf-8"), val.strip())
        if f:
            ctx.count("warn:group_key_field_empty")
    img = source_image if source_image is not None else (rec.query_image or rec.target_image)
    if img:
        return R.content_key(img)
    return _text_group(rec.query_text or rec.target_text)


@lru_cache(maxsize=512)
def _needles(values: tuple[str, ...], prefix: str) -> tuple[str, ...]:
    out: list[str] = []
    for s in (*values, prefix, *CANDIDATE_MARKERS):
        s = s.strip()
        if not s:
            continue
        for v in (s, s.rstrip(".:").rstrip()):
            if len(v) >= _RESIDUE_MIN_CHARS and v not in out:
                out.append(v)
    return tuple(out)


def residue_needles(spec: DatasetSpec, instructions: Mapping[str, str]) -> tuple[str, ...]:
    """Strings that must never survive inside content: every registry instruction (with and
    without its final ``.``/``:``), the spec's stored prefix and :data:`CANDIDATE_MARKERS`."""
    return _needles(tuple(instructions.values()), spec.legacy_prefix)


def _has_needle(text: str, needles: Sequence[str]) -> bool:
    return any(n in text for n in needles)


def _residue(rec: RecordV2, needles: Sequence[str]) -> str | None:
    if _has_needle(rec.query_text, needles):
        return "query_text"
    if _has_needle(rec.target_text, needles):
        return "target_text"
    if any(_has_needle(t, needles) for t in rec.neg_texts):
        return "neg_texts"
    return None


def _clean_negatives(rec: RecordV2, ctx: AdapterContext, scores: list[float] | None = None,
                     needles: Sequence[str] = ()) -> list[float] | None:
    pos = R.normalize_text(rec.target_text) if rec.target_text.strip() else None
    kept, kept_s, seen = [], [], set()
    for i, t in enumerate(rec.neg_texts):
        n = R.normalize_text(t)
        if not n:
            ctx.count("neg_drop:blank")
            continue
        if needles and _has_needle(t, needles):
            ctx.count("neg_drop:instruction_residue", detail=t[:80])
            continue
        if pos is not None and n == pos:
            ctx.count("neg_drop:equals_positive", detail=t[:80])
            continue
        if n in seen:
            ctx.count("neg_drop:duplicate")
            continue
        seen.add(n)
        kept.append(t)
        if scores is not None:
            kept_s.append(scores[i])
    rec.neg_texts = kept
    imgs, seen_b = [], set()
    for b in rec.neg_images:
        if not b:
            ctx.count("neg_drop:blank_image")
            continue
        if rec.target_image and b == rec.target_image:
            ctx.count("neg_drop:image_equals_positive")
            continue
        key = R.content_key(b) if len(b) > 64 else bytes(b)
        if key in seen_b:
            ctx.count("neg_drop:duplicate_image")
            continue
        seen_b.add(key)
        imgs.append(b)
    rec.neg_images = imgs
    return kept_s if scores is not None else None


def _problem_tag(problem: str) -> str:
    """'it>t: query_image must be present' -> 'query_image_must_be_present'."""
    p = problem.split(": ", 1)[-1] if ": " in problem[:8] else problem
    p = re.sub(r"\[\d+\]", "[]", p)
    p = re.sub(r"-?\d{6,}", "N", p)
    return re.sub(r"[^a-z0-9\[\]_]+", "_", p.lower()).strip("_")[:60]


def _finish(spec: DatasetSpec, rec: RecordV2, ex: Mapping[str, list], instructions: Mapping[str, str],
            ctx: AdapterContext, *, source_image: bytes | None = None, prov_suffix: str = "",
            group_key: int | None = None, neg_scores: list[float] | None = None) -> RecordV2 | None:
    rec.dataset_id = spec.name
    rec.wemm_type = spec.wemm_type
    rec.task_subtype = spec.task_subtype
    rec.modality_sig = spec.modality_sig
    rec.instruction = ""
    rec.provenance = ctx.provenance + prov_suffix
    needles = residue_needles(spec, instructions)
    kept_scores = _clean_negatives(rec, ctx, neg_scores, needles)
    if kept_scores is not None:
        rec.neg_scores = kept_scores
    rec.record_key = R.record_key_for(rec)
    try:
        rec.target_key = R.target_key_for(rec.modality_sig, rec.target_image, rec.target_text)
    except R.RecordError:
        rec.target_key = 0                       # reported by record_problems below
    rec.group_key = (group_key if group_key is not None
                     else group_key_for_spec(spec, ex, rec, ctx, source_image))
    problems: list[str] = []
    where = _residue(rec, needles)
    if where is not None:
        problems.append(f"instruction_residue in {where}")
    if ctx.validate:
        problems.extend(R.record_problems(rec, check_keys=False))
    if problems:
        for p in problems:
            tag = "instruction_residue" if p.startswith("instruction_residue") else _problem_tag(p)
            ctx.count(f"invalid:{tag}", detail=p[:160])
        ctx.count("emit_invalid")
        return rec if ctx.keep_invalid else None
    ctx.count("emit")
    return rec


def _apply_label_policy(spec: DatasetSpec, target: str, negs: list[str], ctx: AdapterContext
                        ) -> tuple[str | None, list[str]]:
    """label_map + LEMMA_POLICY on target and text negatives; None target = drop the row."""
    lm = spec.label_map
    if lm == "places365_eval":
        mapped = map_places365(target)
        if mapped is None:
            ctx.count("drop:label_map_miss", detail=target[:60])
            return None, negs
        if mapped != target:
            ctx.count("fix:places365_label")
        out = []
        for n in negs:
            m = map_places365(n)
            if m is None:
                ctx.count("neg_drop:label_map_miss", detail=n[:60])
            else:
                out.append(m)
        target, negs = mapped, out
    elif lm == "strip_trailing_period":
        t2 = strip_trailing_period(target)
        if t2 != target:
            ctx.count("fix:trailing_period")
        target = t2
        negs = [strip_trailing_period(n) for n in negs]
    elif lm is not None and lm != "mcq_letter_to_option":
        raise AdapterError(f"{spec.name}: label_map {lm!r} is not implemented")
    if LEMMA_POLICY.get(spec.name) == "first_lemma":
        t2 = first_lemma(target)
        if t2 != target:
            ctx.count("fix:first_lemma")
        target = t2
        negs = [first_lemma(n) for n in negs]
    return target, negs


# --------------------------------------------------------------------------- legacy6
def _text_target_side(spec: DatasetSpec, ex, query_image: bytes, query_text: str, ctx: AdapterContext
                      ) -> tuple[RecordV2 | None, list[str]]:
    target = _clean_text(_text(ex, "text", ctx), ctx)
    negs = _split_negs(_text(ex, "neg_text", ctx), ctx)
    if spec.label_map == "mcq_letter_to_option":
        if "Choices:" not in query_text:
            if _MCQ_ANSWER.match(target):       # a bare letter with nothing to resolve it against
                ctx.count("drop:mcq_letter_without_choices", detail=(query_text[-120:], target[:20]))
                return None, []
            ctx.count("fix:mcq_open_question_kept")
        else:
            res = mcq_letter_to_option(query_text, target)
            if res is None:
                ctx.count("drop:mcq_unresolved", detail=(query_text[-120:], target[:20]))
                return None, []
            query_text, target, others = res
            ctx.count("fix:mcq_letter_to_option")
            negs = others + negs
    target, negs = _apply_label_policy(spec, target, negs, ctx)
    if target is None:
        return None, []
    return RecordV2(query_image=query_image, query_text=query_text, target_text=target,
                    neg_texts=negs), negs


def _adapt_legacy6(spec: DatasetSpec, ex, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    layout, sig = spec.layout, spec.modality_sig
    t_side = sig.split(">")[1]
    jpg = _bytes(ex, "jpg")
    if layout == "img_anchor":
        query = clean_query(spec, _text(ex, "query_text", ctx), ctx)
        if sig == "t>i" and spec.task_subtype.endswith(FLIP_SUFFIX):
            rec = RecordV2(query_text=query, target_image=jpg)
            out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg)
        else:
            rec, _ = _text_target_side(spec, ex, jpg, query, ctx)
            out = None if rec is None else _finish(spec, rec, ex, instructions, ctx, source_image=jpg)
    elif layout == "t2i_in_jpg":
        if _text(ex, "query_text", ctx).strip():
            ctx.count("warn:t2i_query_text_nonempty")
        if _text(ex, "neg_text", ctx).strip():
            ctx.count("warn:t2i_neg_text_ignored")
        query = clean_query(spec, _text(ex, "text", ctx), ctx)
        rec = RecordV2(query_text=query, target_image=jpg)
        out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg)
    elif layout == "text_anchor":
        query = clean_query(spec, _text(ex, "query_text", ctx), ctx)
        if jpg:
            ctx.count("warn:text_anchor_jpg_ignored")
        if t_side == "t":
            rec, _ = _text_target_side(spec, ex, b"", query, ctx)
            out = None if rec is None else _finish(spec, rec, ex, instructions, ctx)
        else:
            rec = RecordV2(query_text=query, target_image=_bytes(ex, "cand_jpg"))
            out = _finish(spec, rec, ex, instructions, ctx)
    elif layout == "img2img":
        query = clean_query(spec, _text(ex, "query_text", ctx), ctx)
        cand = _bytes(ex, "cand_jpg")
        if _text(ex, "neg_text", ctx).strip():
            ctx.count("warn:img2img_neg_text_ignored")
        if jpg and jpg == cand:                 # target byte-identical to the source: nothing to learn
            ctx.count("drop:source_equals_target")
            return
        negs_img: list[bytes] = []
        if spec.neg_primary == "source_image" and ctx.materialize_source_image_neg and jpg:
            negs_img = [jpg]
        rec = RecordV2(query_image=jpg, query_text=query, target_image=cand, neg_images=negs_img)
        out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg)
    else:
        raise AdapterError(f"{spec.name}: legacy6 layout {layout!r} is not supported")
    if out is not None:
        yield out


# --------------------------------------------------------------------------- distill
def _adapt_distill(spec: DatasetSpec, ex, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    if spec.modality_sig not in ("i>t", "it>t"):
        raise AdapterError(f"{spec.name}: distill emits i>t/it>t, not {spec.modality_sig}")
    jpg = _bytes(ex, "jpg")
    query = clean_query(spec, _text(ex, "query_text", ctx), ctx)
    positive = _clean_text(_text(ex, "text", ctx), ctx)
    cands = [_clean_text(p, ctx) for p in "\x1f".join(_texts(ex, "cand_texts", ctx)).split("\x1f")]
    scores = _floats(ex, "teacher_scores")
    if not cands or not cands[0]:
        ctx.count("drop:distill_no_candidates")
        return
    if R.normalize_text(cands[0]) != R.normalize_text(positive):
        ctx.count("drop:distill_slot0_mismatch", detail=(cands[0][:60], positive[:60]))
        return
    pos_score, pos_rank, negs, neg_scores = -1.0, -1, [], []
    if len(scores) != len(cands):
        ctx.count("warn:distill_score_count_mismatch", detail=(len(scores), len(cands)))
    else:
        pos_score = scores[0]
        pos_rank = sum(1 for s in scores[1:] if s > pos_score)
        for c, s in zip(cands[1:], scores[1:]):
            if not c:
                ctx.count("neg_drop:blank")
            elif distill_keep(s, pos_score, ctx.distill_rel, ctx.distill_abs):
                negs.append(c)
                neg_scores.append(s)
            else:
                ctx.count("neg_drop:distill_false_negative", detail=(c[:60], round(s, 4), round(pos_score, 4)))
    target, mapped = _apply_label_policy(spec, positive, negs, ctx)
    if target is None:
        return
    aligned = len(scores) == len(cands) and len(mapped) == len(negs)
    if len(scores) == len(cands) and not aligned:
        ctx.count("warn:distill_scores_cleared_by_label_map")
    rec = RecordV2(query_image=jpg, query_text=query, target_text=target, neg_texts=mapped,
                   pos_score=float(pos_score), pos_rank=int(pos_rank))
    out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg,
                  neg_scores=neg_scores if aligned else None)
    if out is not None:
        yield out


# --------------------------------------------------------------------------- v3
def _adapt_v3(spec: DatasetSpec, ex, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    sig = spec.modality_sig
    query = clean_query(spec, _text(ex, "query_text", ctx), ctx)
    jpg = _bytes(ex, "jpg")
    license_ = _text(ex, "license", ctx)
    uid = _bytes(ex, "uid").strip()
    gk = R.content_key(b"uid", uid) if uid else None
    if sig == "t>t":
        if jpg:
            ctx.count("warn:t2t_jpg_ignored")
        rec, _ = _text_target_side(spec, ex, b"", query, ctx)
        src = None
    elif sig in ("i>t", "it>t"):
        rec, _ = _text_target_side(spec, ex, jpg, query, ctx)
        src = jpg
    elif sig == "t>i":
        target = _bytes(ex, "cand_jpg") or jpg
        negs = [b for b in _bytes_list(ex, "cand_neg_jpg") if b]
        rec = RecordV2(query_text=query, target_image=target, neg_images=negs)
        src = target
    else:
        raise AdapterError(f"{spec.name}: v3 cannot emit {sig}")
    if rec is None:
        return
    rec.license = license_
    out = _finish(spec, rec, ex, instructions, ctx, source_image=src, group_key=gk)
    if out is not None:
        yield out


# --------------------------------------------------------------------------- enrich
def _unescape(s: str) -> str:
    for _ in range(3):
        u = html.unescape(s)
        if u == s:
            break
        s = u
    return s


def _enrich_family_ids(family: str) -> frozenset[int]:
    name = family[3:]
    subs = ENRICH_QA_GROUPS.get(name, (name,))
    try:
        return frozenset(ENRICH_QA_SUBTYPES.index(s) for s in subs)
    except ValueError:
        raise AdapterError(f"unknown enrich QA family {family!r}") from None


def _adapt_enrich(spec: DatasetSpec, ex, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    """group_key is the image content key (task rule), not the registry's ``uid``."""
    fam, sig = spec.enrich_family or "", spec.modality_sig
    status = _ints(ex, "ann_status")
    if not status:
        ctx.count("warn:ann_status_missing")
    if (status[0] if status else 0) != 0:
        ctx.count("drop:ann_status")
        return
    jpg = _bytes(ex, "jpg")
    if not jpg:
        ctx.count("drop:no_image")
        return
    gk = R.content_key(jpg)

    def caption_row(text: str) -> RecordV2 | None:
        if not text:
            return None
        if sig == "t>i":
            return RecordV2(query_text=text, target_image=jpg)
        if sig == "i>t":
            return RecordV2(query_image=jpg, target_text=text)
        raise AdapterError(f"{spec.name}: enrich family {fam} cannot emit {sig}")

    if fam in ("cap_web", "cap_dense", "ret"):
        if fam == "cap_web":
            raw = _text(ex, "web_caption", ctx)
            text = _unescape(raw)
            if text != raw:
                ctx.count("fix:html_unescape")
        elif fam == "cap_dense":
            text = _text(ex, "detailed_caption", ctx)
        else:
            text = _text(ex, "ret_query", ctx)
            conf = (_floats(ex, "ret_conf") or [0.0])[0]
            if not text.strip():
                ctx.count("drop:ret_empty")
                return
            if conf < ctx.enrich_min_conf:
                ctx.count("drop:ret_conf")
                return
        rec = caption_row(_clean_text(text, ctx))
        if rec is None:
            ctx.count(f"drop:{fam}_empty")
            return
        out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg, group_key=gk)
        if out is not None:
            yield out
        return

    if not fam.startswith("qa_"):
        raise AdapterError(f"{spec.name}: unknown enrich_family {fam!r}")
    if sig != "it>t":
        raise AdapterError(f"{spec.name}: enrich QA emits it>t, not {sig}")
    ids = _enrich_family_ids(fam)
    qs, ans = _texts(ex, "qa_question", ctx), _texts(ex, "qa_answer", ctx)
    sub, conf = _ints(ex, "qa_subtype"), _floats(ex, "qa_conf")
    n = len(qs)
    if not (len(ans) == len(sub) == len(conf) == n):
        ctx.count("drop:qa_array_length_mismatch")
        return
    gated = [i for i in range(n) if conf[i] >= ctx.enrich_min_conf and qs[i].strip() and ans[i].strip()]
    if len(gated) < n:
        ctx.count("warn:qa_examples_gated", n - len(gated))
    answers = {i: _clean_text(ans[i], ctx) for i in gated}
    mine = [i for i in gated if sub[i] in ids]
    if not mine:
        ctx.count("skip:no_qa_of_family")
        return
    for i in mine:
        pos_n = R.normalize_text(answers[i])
        negs, seen = [], {pos_n}
        for j in gated:
            if j == i:
                continue
            nj = R.normalize_text(answers[j])
            if nj and nj not in seen:
                seen.add(nj)
                negs.append(answers[j])
        rec = RecordV2(query_image=jpg, query_text=_clean_text(qs[i], ctx), target_text=answers[i],
                       neg_texts=negs)
        out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg, group_key=gk,
                      prov_suffix=f"|qa={i}")
        if out is not None:
            yield out


# --------------------------------------------------------------------------- caption_pool
def _caption_fields(spec: DatasetSpec) -> tuple[str, ...]:
    fields = CAPTION_POOL_FIELDS.get(spec.name) or _CAPTION_POOL_SUBTYPE_FIELDS.get(spec.task_subtype)
    if not fields:
        raise AdapterError(f"{spec.name}: no caption field for caption_pool subtype {spec.task_subtype!r}")
    return fields


def _token_count(text: str, ctx: AdapterContext) -> int:
    """Caption tokens without special tokens: the tokenizer when given, else ceil(chars / cpt)."""
    if ctx.tokenizer is not None:
        return len(ctx.tokenizer.encode(text, add_special_tokens=False).ids)
    cpt = ctx.caption_pool.chars_per_token
    if cpt <= 0:
        raise AdapterError(f"chars_per_token must be > 0, got {cpt}")
    return math.ceil(len(text) / cpt)


def blank_stats(im, thumb: int = 256) -> tuple[float, float]:
    """(grayscale std, p99 of |gray - 3x3 box blur|) of a <= ``thumb`` px thumbnail of a PIL image.

    Calibrated on 750 caption-pool images (Penguin + cp_from_jax): solid colours and smooth
    gradient placeholders have edge p99 <= 1.11; the least-structured real images >= 1.33."""
    import numpy as np
    g = im.convert("L")
    g.thumbnail((thumb, thumb))
    a = np.asarray(g, dtype=np.float32)
    if a.shape[0] < 3 or a.shape[1] < 3:
        return float(a.std()), 0.0
    blur = sum(a[i:a.shape[0] - 2 + i, j:a.shape[1] - 2 + j] for i in range(3) for j in range(3)) / 9.0
    return float(a.std()), float(np.percentile(np.abs(a[1:-1, 1:-1] - blur), 99))


def _image_gate(jpg: bytes, cfg: CaptionPoolConfig) -> str | None:
    """None when the image passes, else the drop reason.

    Blank = :func:`blank_stats` std <= ``blank_max_std`` or edge p99 <= ``blank_max_edge_p99``,
    tested on the RGB conversion the trainer sees (``convert("RGB")`` drops alpha) and, for
    images with transparency, also on the alpha composite over white."""
    if len(jpg) < cfg.min_image_bytes:
        return "blank_image_bytes"
    import warnings
    from PIL import Image                   # lazy: only caption_pool needs PIL here

    def blank(img) -> bool:
        std, edge = blank_stats(img, cfg.blank_thumb)
        return std <= cfg.blank_max_std or edge <= cfg.blank_max_edge_p99

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with Image.open(io.BytesIO(jpg)) as im:
                w, h = im.size
                if min(w, h) < cfg.min_side:
                    return "small_image"
                if not cfg.check_blank:
                    return None
                alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
                if im.format == "JPEG":
                    im.draft("RGB", (cfg.blank_thumb, cfg.blank_thumb))
                if blank(im.convert("RGB")):
                    return "blank_image"
                if alpha:
                    rgba = im.convert("RGBA")
                    white = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
                    if blank(Image.alpha_composite(white, rgba)):
                        return "blank_image_transparent"
    except Exception:                        # noqa: BLE001 - any decode failure drops the row
        return "image_unreadable"
    return None


def _adapt_caption_pool(spec: DatasetSpec, ex, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    sig = spec.modality_sig
    if sig not in ("t>i", "i>t"):
        raise AdapterError(f"{spec.name}: caption_pool emits t>i/i>t, not {sig}")
    cfg = ctx.caption_pool
    if "status" in ex:
        st = _text(ex, "status", ctx).strip()
        if st != "success":
            ctx.count("drop:status", detail=st[:40])
            return
    jpg = _bytes(ex, "jpg")
    if not jpg:
        ctx.count("drop:no_image")
        return
    caption, used = "", ""
    for f in _caption_fields(spec):
        caption = _clean_text(_text(ex, f, ctx), ctx)
        if caption:
            used = f
            break
    if used in ("txt", "caption") and "&" in caption:      # raw alt-text, same fix as enrich cap_web
        unescaped = _unescape(caption).strip()
        if unescaped != caption:
            ctx.count("fix:html_unescape")
            caption = unescaped
    if not caption:
        ctx.count("drop:caption_empty")
        return
    ntok = _token_count(caption, ctx)
    if ntok < cfg.min_tokens:
        ctx.count("drop:caption_too_short", detail=caption[:60])
        return
    if ntok > cfg.max_tokens:
        ctx.count("drop:caption_too_long")
        return
    reason = _image_gate(jpg, cfg)
    if reason is not None:
        ctx.count(f"drop:{reason}", detail=len(jpg))
        return
    rec = (RecordV2(query_text=caption, target_image=jpg) if sig == "t>i"
           else RecordV2(query_image=jpg, target_text=caption))
    out = _finish(spec, rec, ex, instructions, ctx, source_image=jpg)
    if out is not None:
        yield out


# --------------------------------------------------------------------------- v2native
def _infer_kind(values: list) -> str:
    if not values:
        return tp.KIND_BYTES
    x = values[0]
    if isinstance(x, float):
        return tp.KIND_FLOAT
    if isinstance(x, int) and not isinstance(x, bool):
        return tp.KIND_INT64
    return tp.KIND_BYTES


def _adapt_v2native(spec: DatasetSpec, raw, instructions, ctx: AdapterContext) -> Iterator[RecordV2]:
    if isinstance(raw, (bytes, bytearray, memoryview)):
        payload = bytes(raw)
    else:
        feats = {}
        for name, v in raw.items():
            if (isinstance(v, tuple) and len(v) == 2 and (v[0] is None or isinstance(v[0], str))
                    and isinstance(v[1], list)):
                kind, vals = v[0] or _infer_kind(v[1]), v[1]
            else:
                vals = normalize_example({name: v})[name]
                kind = _infer_kind(vals)
            feats[name] = (kind, vals)
        payload = tp.encode_example(feats)
    try:
        rec = R.decode_example(payload)
    except R.RecordError as e:
        ctx.count("invalid:decode", detail=str(e)[:160])
        return
    if rec.dataset_id != spec.name:
        ctx.count("invalid:dataset_id_mismatch", detail=rec.dataset_id)
        return
    if rec.modality_sig != spec.modality_sig:
        ctx.count("invalid:modality_sig_mismatch", detail=rec.modality_sig)
        return
    for name in ("wemm_type", "task_subtype"):
        if getattr(rec, name) != getattr(spec, name):
            ctx.count(f"fix:{name}_from_spec", detail=getattr(rec, name))
            setattr(rec, name, getattr(spec, name))
    if rec.instruction:
        ctx.count("fix:instruction_cleared")
        rec.instruction = ""
    stored_prov = rec.provenance
    n_before = (len(rec.neg_texts), len(rec.neg_images))
    scores = list(rec.neg_scores) if rec.neg_scores else None
    if scores is not None and len(scores) != sum(n_before):
        scores = None          # record_problems below reports the length mismatch
    text_scores = scores[:n_before[0]] if scores is not None else None
    img_scores = scores[n_before[0]:] if scores is not None else None
    needles = residue_needles(spec, instructions)
    kept_text_scores = _clean_negatives(rec, ctx, text_scores, needles)
    if scores is not None:
        if len(rec.neg_images) != n_before[1]:
            ctx.count("warn:v2native_image_negs_dropped_scores_cleared")
            rec.neg_scores = []
        else:
            rec.neg_scores = list(kept_text_scores or []) + list(img_scores or [])
    rec.provenance = ctx.provenance + (f"|{stored_prov}" if stored_prov and stored_prov != ctx.provenance else "")
    if rec.group_key == 0:
        rec.group_key = group_key_for_spec(spec, {}, rec, ctx)
        ctx.count("fix:group_key_default")
    problems = R.record_problems(rec, check_keys=True)       # stored keys must be the spec's keys
    where = _residue(rec, needles)
    if where is not None:
        problems.append(f"instruction_residue in {where}")
    if problems:
        for p in problems:
            tag = "instruction_residue" if p.startswith("instruction_residue") else _problem_tag(p)
            ctx.count(f"invalid:{tag}", detail=p[:160])
        ctx.count("emit_invalid")
        if not ctx.keep_invalid:
            return
    else:
        ctx.count("emit")
    yield rec


# --------------------------------------------------------------------------- dispatch
AdapterFn = Callable[[DatasetSpec, Any, Mapping[str, str], AdapterContext], Iterator[RecordV2]]

ADAPTERS: dict[str, AdapterFn] = {
    "legacy6": _adapt_legacy6,
    "distill": _adapt_distill,
    "v3": _adapt_v3,
    "enrich": _adapt_enrich,
    "caption_pool": _adapt_caption_pool,
    "v2native": _adapt_v2native,
}


def _passes_filters(ex: Mapping[str, list], ctx: AdapterContext) -> bool:
    for key, want in ctx.source_filters.items():
        v = ex.get(key) or []
        got = v[0] if v else b""
        got = got.decode("utf-8", "replace") if isinstance(got, (bytes, bytearray, memoryview)) else str(got)
        if got != want:
            return False
    return True


def adapt(spec: DatasetSpec, raw_example: Any, *, instructions: Mapping[str, str],
          ctx: AdapterContext | None = None) -> Iterator[RecordV2]:
    """Raw record -> RecordV2 rows (0..n) for ``spec``; see the module docstring."""
    fn = ADAPTERS.get(spec.adapter)
    if fn is None:
        raise AdapterError(f"{spec.name}: no adapter named {spec.adapter!r} (have {sorted(ADAPTERS)})")
    ctx = ctx if ctx is not None else AdapterContext()
    if spec.adapter == "v2native":
        if ctx.source_filters:
            ex = normalize_example(raw_example)
            if not _passes_filters(ex, ctx):
                ctx.count("skip:src_filter")
                return
        ctx.count("raw")
        yield from fn(spec, raw_example, instructions, ctx)
        return
    ex = normalize_example(raw_example)
    if ctx.source_filters and not _passes_filters(ex, ctx):
        ctx.count("skip:src_filter")
        return
    ctx.count("raw")
    yield from fn(spec, ex, instructions, ctx)


def adapt_payload(spec: DatasetSpec, payload: bytes, *, instructions: Mapping[str, str],
                  ctx: AdapterContext | None = None) -> list[RecordV2]:
    """Serialized Example -> list of RecordV2 (eager form of :func:`adapt`)."""
    return list(adapt(spec, payload, instructions=instructions, ctx=ctx))


def iter_adapted(spec: DatasetSpec, uri: str, *, instructions: Mapping[str, str],
                 ctx: AdapterContext | None = None, source_filters: Mapping[str, str] | None = None,
                 limit: int | None = None, verify: str = "length") -> Iterator[RecordV2]:
    """Adapt the first ``limit`` raw records of one local or gs:// shard."""
    ctx = ctx if ctx is not None else AdapterContext()
    src = tp.RecordSource(uri)
    try:
        stream = src.__enter__()
        for i, payload in enumerate(tp.iter_tfrecord(stream, verify=verify, limit=limit)):
            ctx.at(uri, i, source_filters)
            yield from adapt(spec, payload, instructions=instructions, ctx=ctx)
    finally:
        src.close()


def adapters_for(registry: Iterable[DatasetSpec]) -> dict[str, list[str]]:
    """adapter name -> dataset names (sanity helper for tools)."""
    out: dict[str, list[str]] = {}
    for s in registry:
        out.setdefault(s.adapter, []).append(s.name)
    return out
