"""WeMM-Embedding-9B (Qwen3.5) teacher on a TPU host (JAX): embeddings of the STUDENT'S documents (2026-10-03).

Used by ``openembed.mining.teacher_rows host --teacher wemm9b`` (the store format of every part / label table is the one
of the Qwen3-VL-8B pass: float32 unit vectors here, MRL-1024 prefix re-normalised and float16 in ``teacher_rows``).

Inputs. WeMM-Embedding-9B shares the student's tokenizer and prompt layout (``tokenizer.json``,
``chat_template.jinja`` and ``embedding_chat_template.jinja`` of the checkpoint are byte-identical to
``local_qwen35_config``; sha256 pinned in ``TOKENIZER_SHA256``), so the teacher encodes EXACTLY the documents the
student trains on: :func:`query_doc` / :func:`positive_doc` repeat the query / positive part of
``openembed.processor.SampleProcessor.process`` (registry instructions through the eval parsers of
``openembed.prompt_format``, images at the geometry's budget as uint8 patches, text cut like training, per-document 3-D
M-RoPE positions); ``SampleProcessor.label_doc`` gives the label documents. ``tests/test_teacher_qwen35.py`` pins the
equality with ``SampleProcessor.process`` for every modality signature.

Forward. The student's TPU code with the 9B config (``config.json`` of the checkpoint): ``model_tpu.OpenEmbedQwen35LLM``
(32 layers as 8 scanned [lin, lin, lin, full] superblocks, no remat, no LoRA) on packed bins (``segment_ids``,
per-document positions, ``doc_pos`` readout of the ``<embedding>`` token = last token of each document, float32 L2)
and the frozen tower of ``model_tpu`` (:func:`vision_features`: ``vision_features_for_shard`` / ``vision_tower_bins``,
one image per slot, static patch buckets, empty groups skipped). One process per host, data parallel over the local
chips (``shard_map`` on a ``dp`` mesh, params replicated). Two static programs ("lanes"): text documents and
documents with images. :class:`PackQueue` packs pending documents first-fit-decreasing into a step of a lane and
returns each document's vector.

Precision. ``dtype="bfloat16"``: bf16 LLM activations (production; the checkpoint itself is bf16, so the weights are
exact either way). ``dtype="float32"``: float32 activations, weights still stored bf16 and cast at use (exactly the
HF float32 model's weights) -- the CPU parity setting; on TPU pair it with ``matmul_precision="high"``. The vision
tower runs in float32 by default for both (a bf16 tower with bf16 softmax cost 0.002 cosine on an image input; see
``default_vision_precision``).

Only :class:`Qwen35TeacherSession` / :class:`PackQueue` / :func:`canary` import JAX; the preprocessing workers import
numpy + PIL + tokenizers (``openembed.processor``).
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import io
import json
import os
import sys
import time
import types
from typing import Callable, Iterator, Mapping, Sequence

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

TEACHER_ID = "wemm_emb9b_flax"            # prefix; the store's teacher_id adds the compute dtype (teacher_id_for)
TOKENIZER_SHA256 = "40e444c744512f423da4c8443c47c21e22ff76056ba4e9796a81c04c13a9daf0"   # WeMM-Embedding-9B/2B
PAD_ID = 248044                            # <|endoftext|> (prompt_format.PAD_ID)
ROLES = ("query", "positive", "label")
DEFAULT_GEOMETRY_TABLE = os.path.join(REPO, "configs", "openembed", "geometries_stage1.py")
DEFAULT_REGISTRY = os.path.join(REPO, "configs", "openembed", "stage1_registry.py")


# ======================================================================================================================
# lanes: static step shapes (per device)
# ======================================================================================================================
@dataclasses.dataclass(frozen=True)
class Lane:
    """One compiled program. Per device and step: ``bins`` packed sequences of ``bin_len`` tokens, at most ``docs``
    documents, and per vision bucket ``(patches per slot, slots)`` (one image per slot; () = text lane)."""
    name: str
    bin_len: int
    bins: int
    docs: int
    vision_buckets: tuple = ()

    def __post_init__(self):
        vb = tuple((int(p), int(n)) for p, n in self.vision_buckets)
        object.__setattr__(self, "vision_buckets", vb)
        if any(p % 4 or n < 1 for p, n in vb) or list(vb) != sorted(vb):
            raise ValueError(f"lane {self.name}: vision buckets must be increasing (patches % 4 == 0, slots >= 1)")
        if self.bin_len < 8 or self.bins < 1 or self.docs < 1:
            raise ValueError(f"lane {self.name}: bad shape {self}")

    @property
    def has_vision(self) -> bool:
        return bool(self.vision_buckets)

    @property
    def max_patches(self) -> int:
        return self.vision_buckets[-1][0] if self.vision_buckets else 0

    @property
    def feature_rows(self) -> int:
        return sum(n * (p // 4) for p, n in self.vision_buckets)

    def to_json(self) -> dict:
        return {"name": self.name, "bin_len": self.bin_len, "bins": self.bins, "docs": self.docs,
                "vision_buckets": [list(b) for b in self.vision_buckets]}


# Defaults for a v5p chip (95 GB HBM; 16.8 GB of bf16 weights; NOT measured on TPU yet -- tune with --lanes after the
# one-host smoke): 64K LLM tokens per chip and step in both lanes. Student documents are <= 4096 tokens (geometry
# bin_len) and images <= 1280 merged tokens (5120 patches). The tower computes every patch of a filled slot, so small
# images need small slots: the slot counts exceed what 64K tokens can carry (tokens bind, not slots); groups of empty
# slots are skipped on device. Bucket sizes are multiples of 1024 or <= 1024 (the splash vision kernel's blocks).
DEFAULT_LANES = (Lane("T", 4096, 16, 2048),
                 Lane("I", 4096, 16, 1024, ((256, 384), (1024, 256), (2048, 64), (4096, 24), (5120, 12))))


def default_vision_precision(dtype: str) -> str:
    """float32 tower for both activation dtypes. Measured 2026-10-03 (conversion/teacher9b_parity.py, JAX CPU vs the
    official HF float32 model, 2 text + 2 image inputs): bf16 LLM + bf16 tower min cos 0.99804 (an image input),
    bf16 LLM + float32 tower 0.999925, float32 everywhere 1 - 1.7e-9. On the 8-input canary set (adds 1002 / 1264
    token image documents, a 1029-token text, a label) bf16 LLM + float32 tower: images >= 0.99984, the long text
    0.99947 (bf16 error grows with length). The tower is ~14% of the FLOPs of the planned pass."""
    return "f32"


def teacher_id_for(dtype: str, vision_precision: str | None = None) -> str:
    """teacher_id of a WeMM-Embedding-9B pass (work.json, markers, _COMPLETE.json; ``teacher_rows host`` refuses a work
    list of another id): ``wemm_emb9b_flax_bf16`` / ``wemm_emb9b_flax_f32`` for the LLM activation dtype (float32
    vision tower, the default), ``_vbf16`` appended for a bfloat16 tower (e.g. ``wemm_emb9b_flax_bf16_vbf16``)."""
    if dtype not in ("bfloat16", "float32"):
        raise ValueError(f"dtype must be bfloat16 or float32, got {dtype!r}")
    vp = vision_precision or default_vision_precision(dtype)
    if vp not in ("bf16", "f32"):
        raise ValueError(f"vision precision must be bf16 or f32, got {vp!r}")
    tid = f"{TEACHER_ID}_{'bf16' if dtype == 'bfloat16' else 'f32'}"
    return tid if vp == default_vision_precision(dtype) else f"{tid}_v{vp}"


def parse_lanes(spec: str | None) -> tuple[Lane, ...]:
    """``"T:4096x16d2048;I:4096x16d512v256x128,1024x96"`` -> lanes (empty / None = ``DEFAULT_LANES``)."""
    if not spec:
        return DEFAULT_LANES
    out = []
    for part in spec.split(";"):
        name, rest = part.split(":")
        geo, _, vis = rest.partition("v")
        lb, _, d = geo.partition("d")
        L, B = lb.split("x")
        vb = tuple(tuple(int(x) for x in b.split("x")) for b in vis.split(",")) if vis else ()
        out.append(Lane(name, int(L), int(B), int(d), vb))
    return tuple(out)


# ======================================================================================================================
# documents (CPU; the student's processor)
# ======================================================================================================================
def query_doc(proc, spec, rec):
    """(Doc, [ImageData]) of a row's query == ``SampleProcessor.process(spec, rec).query`` (same calls, same order)."""
    from openembed import prompt_format as pf
    from openembed.processor import ROLE_QUERY, query_parser_kind
    q_side = spec.modality_sig.split(">")[0]
    lim = proc.limits_for(spec)
    inst = proc.instructions[spec.instruction_key]
    q_item = pf.build_query_text(query_parser_kind(spec), inst, rec.query_text if "t" in q_side else "")
    q_imgs = [proc.image(rec.query_image, lim.image_max_tokens, lim)] if "i" in q_side else []
    return proc.make_doc(q_item, q_imgs, ROLE_QUERY, 0, lim), q_imgs


def positive_doc(proc, spec, rec):
    """(Doc, [ImageData]) of a row's positive == ``SampleProcessor.process(spec, rec).positive`` (ids, positions,
    images; the candidate key is left 0: it is not part of the rendered input)."""
    from openembed import prompt_format as pf
    from openembed.processor import ROLE_POSITIVE, candidate_parser_kind
    from openembed.registry import target_has_image
    sig = spec.modality_sig
    t_side = sig.split(">")[1]
    lim = proc.limits_for(spec)
    ckind = candidate_parser_kind(spec)
    tinst = proc.instructions[spec.target_instruction_key] if target_has_image(sig) else ""
    text = rec.target_text
    if t_side == "t":
        item = pf.build_candidate_text(ckind, text)
    elif t_side == "i":
        item = pf.build_candidate_text(ckind, "", tinst, None, "")
    else:
        item = pf.build_candidate_text(ckind, text, tinst, None, text)
    t_imgs = [proc.image(rec.target_image, lim.image_max_tokens, lim)] if "i" in t_side else []
    return proc.make_doc(item, t_imgs, ROLE_POSITIVE, 0, lim), t_imgs


def doc_sample(doc, images) -> dict:
    """What the session consumes: ids int32 [n], pos int32 [3, n], images [(uint8 patches [P, 768], grid)]."""
    return {"ids": np.asarray(doc.ids, np.int32), "pos": np.asarray(doc.positions, np.int32),
            "images": [(im.patches, tuple(int(x) for x in im.grid)) for im in images],
            "text_tokens_cut": int(doc.text_tokens_cut)}


def query_item(rec, dataset_id: str, spec) -> dict | None:
    """Teacher input of a row's query (by the SPEC's signature, as the processor renders it); None when empty
    (no text and no image on the query side), like ``teacher_rows.query_item``."""
    side = spec.modality_sig.split(">")[0]
    has_t = "t" in side and bool(rec.query_text and rec.query_text.strip())
    has_i = "i" in side and bool(rec.query_image)
    if not has_t and not has_i:
        return None
    return {"dataset_id": dataset_id, "role": "query", "text": rec.query_text if "t" in side else "",
            "image_bytes": rec.query_image if "i" in side else b""}


def target_item(rec, dataset_id: str, spec) -> dict | None:
    side = spec.modality_sig.split(">")[1]
    has_t = "t" in side and bool(rec.target_text and rec.target_text.strip())
    has_i = "i" in side and bool(rec.target_image)
    if not has_t and not has_i:
        return None
    return {"dataset_id": dataset_id, "role": "positive", "text": rec.target_text if "t" in side else "",
            "image_bytes": rec.target_image if "i" in side else b""}


def label_item(dataset_id: str, label: str) -> dict:
    return {"dataset_id": dataset_id, "role": "label", "text": label, "image_bytes": b""}


def item_digest(item: dict) -> bytes:
    h = hashlib.sha1()
    for part in (item["dataset_id"], item["role"], item.get("text") or ""):
        h.update(part.encode("utf-8") + b"\x1f")
    img = item.get("image_bytes")
    h.update(b"\x00" if not img else b"\x01" + hashlib.sha1(img).digest())
    return h.digest()


def build_item_lists(rows, dataset_id: str, spec):
    """-> (unique items, q_uid [n], p_uid [n]) with -1 for an empty side (``teacher_rows.build_item_lists``)."""
    uniq: dict[bytes, int] = {}
    items: list[dict] = []
    q_uid = np.full(len(rows), -1, np.int64)
    p_uid = np.full(len(rows), -1, np.int64)

    def uid_of(item):
        if item is None:
            return -1
        k = item_digest(item)
        u = uniq.get(k)
        if u is None:
            u = uniq[k] = len(items)
            items.append(item)
        return u

    for j, rec in enumerate(rows):
        q_uid[j] = uid_of(query_item(rec, dataset_id, spec))
        p_uid[j] = uid_of(target_item(rec, dataset_id, spec))
    return items, q_uid, p_uid


def build_sample(proc, specs: Mapping, item: dict) -> dict:
    """One item -> session sample (raises ``RowRejected`` / ValueError for an unusable input)."""
    spec = specs[item["dataset_id"]]
    role = item["role"]
    if role == "label":
        return doc_sample(proc.label_doc(spec, item["text"]), [])
    if role == "query":
        rec = types.SimpleNamespace(query_text=item.get("text") or "", query_image=item.get("image_bytes") or b"")
        return doc_sample(*query_doc(proc, spec, rec))
    if role == "positive":
        rec = types.SimpleNamespace(target_text=item.get("text") or "", target_image=item.get("image_bytes") or b"")
        return doc_sample(*positive_doc(proc, spec, rec))
    raise ValueError(f"unknown role {role!r}")


def make_processor(registry: str = DEFAULT_REGISTRY, geometry_table: str = DEFAULT_GEOMETRY_TABLE,
                   tokenizer_path: str | None = None, decode_mode: str = "exact"):
    """(SampleProcessor with the loader's DocLimits per dataset, specs): the student's document builder."""
    from openembed import prompt_format as pf
    from openembed.geometry import load_geometry_table
    from openembed.processor import DocLimits, SampleProcessor
    from openembed.registry import load_registry_module
    module = load_registry_module(registry)
    table = load_geometry_table(geometry_table)
    specs = {s.name: s for s in module.REGISTRY}
    limits = {n: DocLimits.from_geometry(table[s.geometry]) for n, s in specs.items()
              if s.geometry is not None and s.geometry in table}
    tok = pf.load_tokenizer(tokenizer_path)
    proc = SampleProcessor(specs, dict(module.INSTRUCTIONS), tok, limits=limits, decode_pixels=True,
                           decode_mode=decode_mode)
    return proc, specs


def tokenizer_sha256(path: str | None = None) -> str:
    from openembed import prompt_format as pf
    with open(path or pf.DEFAULT_TOKENIZER_PATH, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# --------------------------------------------------------------------------- preprocessing workers
_WORKER: dict = {}


def prep_worker_init(registry: str, geometry_table: str, tokenizer_path: str | None, decode_mode: str = "exact"):
    proc, specs = make_processor(registry, geometry_table, tokenizer_path, decode_mode)
    _WORKER.update(proc=proc, specs=specs)


def prep_item(item: dict) -> tuple:
    """``{"id", "dataset_id", "role", "text", "image_bytes"}`` -> ``(id, sample | None, error | None)``."""
    try:
        return item["id"], build_sample(_WORKER["proc"], _WORKER["specs"], item), None
    except Exception as e:  # noqa: BLE001 - one bad image must not kill the host job
        reason = getattr(e, "reason", None) or type(e).__name__
        return item["id"], None, f"{reason}: {str(e)[:200]}"


class _InlinePool:
    """``workers=0``: the pool interface in this process (tests, debugging)."""

    def imap(self, fn, items, chunksize=1):
        return map(fn, items)

    def close(self):
        pass

    def join(self):
        pass


def make_prep_pool(registry: str = DEFAULT_REGISTRY, geometry_table: str = DEFAULT_GEOMETRY_TABLE,
                   tokenizer_path: str | None = None, workers: int = 48, decode_mode: str = "exact"):
    if workers <= 0:
        prep_worker_init(registry, geometry_table, tokenizer_path, decode_mode)
        return _InlinePool()
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    return ctx.Pool(workers, initializer=prep_worker_init, initargs=(registry, geometry_table, tokenizer_path,
                                                                     decode_mode))


def preprocess_stream(items: list, pool, *, window: int = 512, chunksize: int = 4) -> Iterator[tuple]:
    """Ordered ``prep_item`` results, submitted in windows (at most one window of samples in flight)."""
    for s in range(0, len(items), window):
        for res in pool.imap(prep_item, items[s:s + window], chunksize=chunksize):
            yield res


# ======================================================================================================================
# packing (host)
# ======================================================================================================================
@dataclasses.dataclass
class Placement:
    meta: object
    sample: dict
    device: int
    bin: int
    start: int
    slot: int                       # document slot on its device
    image_slots: tuple              # ((bucket, slot in bucket), ...) per image, in document order


def sample_tokens(sample: dict) -> int:
    return int(sample["ids"].shape[0])


def fits_lane(sample: dict, lane: Lane) -> bool:
    if sample_tokens(sample) > lane.bin_len:
        return False
    imgs = sample["images"]
    if not imgs:
        return True
    if not lane.has_vision or len(imgs) > sum(n for _, n in lane.vision_buckets):
        return False
    return all(int(u8.shape[0]) <= lane.max_patches for u8, _ in imgs)


def pack_lane(items: Sequence[tuple], lane: Lane, n_devices: int):
    """First-fit decreasing of ``(meta, sample)`` items into one step of ``lane`` on ``n_devices`` devices.
    -> (placements, leftover items). Devices are tried least-loaded first (tokens), bins first-fit, images take the
    smallest bucket with a free slot that holds them."""
    S, B, L, D = n_devices, lane.bins, lane.bin_len, lane.docs
    free = [[L] * B for _ in range(S)]
    load = [0] * S
    ndocs = [0] * S
    slots_free = [[n for _, n in lane.vision_buckets] for _ in range(S)]
    order = sorted(range(len(items)), key=lambda i: -sample_tokens(items[i][1]))
    placed, left = [], []
    for i in order:
        meta, sample = items[i]
        n = sample_tokens(sample)
        imgs = sample["images"]
        done = False
        for s in sorted(range(S), key=lambda s_: (load[s_], s_)):
            if ndocs[s] >= D:
                continue
            b = next((b_ for b_ in range(B) if free[s][b_] >= n), None)
            if b is None:
                continue
            chosen, taken = [], collections.Counter()
            for u8, _grid in imgs:
                k = next((k_ for k_, (p, _) in enumerate(lane.vision_buckets)
                          if p >= u8.shape[0] and slots_free[s][k_] - taken[k_] > 0), None)
                if k is None:
                    break
                taken[k] += 1
                chosen.append(k)
            if len(chosen) != len(imgs):
                continue
            image_slots = []
            for k in chosen:
                j = lane.vision_buckets[k][1] - slots_free[s][k]
                slots_free[s][k] -= 1
                image_slots.append((k, j))
            placed.append(Placement(meta, sample, s, b, L - free[s][b], ndocs[s], tuple(image_slots)))
            free[s][b] -= n
            load[s] += n
            ndocs[s] += 1
            done = True
            break
        if not done:
            left.append(items[i])
    return placed, left


def build_step_arrays(placements: Sequence[Placement], lane: Lane, n_devices: int, *, vision_config=None,
                      image_token_id: int = 248056, pad_id: int = PAD_ID, grid_cache: dict | None = None) -> dict:
    """Packed placements -> per-device arrays with a leading device axis (the shard_map inputs): input_ids /
    segment_ids / vision_token_index [S, B, L], position_ids [S, 3, B, L], doc_pos [S, D] (``bin * L + pos`` of the
    document's last token, -1 = empty) and per vision bucket k: ``vis{k}_{u8,npatch,pos_idx,pos_w,rc}``
    (``model_tpu.vision_features_for_shard`` slot format). ``vision_token_index`` indexes the device's merged feature
    table (bucket order, slot order, token order) exactly like ``openembed.packer``."""
    from openembed import model_tpu as MT
    S, B, L, D = n_devices, lane.bins, lane.bin_len, lane.docs
    ids = np.full((S, B, L), pad_id, np.int32)
    seg = np.zeros((S, B, L), np.int32)
    pos = np.zeros((S, 3, B, L), np.int32)
    vti = np.full((S, B, L), -1, np.int32)
    dpos = np.full((S, D), -1, np.int32)
    vis = []
    offsets = []
    off = 0
    for p, nslot in lane.vision_buckets:
        vis.append({"u8": np.zeros((S, nslot, p, 768), np.uint8), "npatch": np.zeros((S, nslot), np.int32),
                    "pos_idx": np.zeros((S, nslot, p, 4), np.int32), "pos_w": np.zeros((S, nslot, p, 4), np.float32),
                    "rc": np.zeros((S, nslot, p, 2), np.int32)})
        offsets.append(off)
        off += nslot * (p // 4)
    cache = grid_cache if grid_cache is not None else {}
    for pl in placements:
        smp = pl.sample
        s, b, t = pl.device, pl.bin, pl.start
        d_ids = smp["ids"]
        n = int(d_ids.shape[0])
        ids[s, b, t:t + n] = d_ids
        seg[s, b, t:t + n] = pl.slot + 1
        pos[s, :, b, t:t + n] = smp["pos"]
        dpos[s, pl.slot] = b * L + t + n - 1
        pads = np.flatnonzero(d_ids == image_token_id)
        cursor = 0
        for (k, j), (u8, grid) in zip(pl.image_slots, smp["images"]):
            npch = int(u8.shape[0])
            nt = npch // 4
            v = vis[k]
            v["u8"][s, j, :npch] = u8
            v["npatch"][s, j] = npch
            aux = MT._grid_aux(grid, vision_config, cache)
            v["pos_idx"][s, j, :npch] = aux["pos_idx"]
            v["pos_w"][s, j, :npch] = aux["pos_w"]
            v["rc"][s, j, :npch] = aux["rc"]
            run = pads[cursor:cursor + nt]
            if run.shape[0] != nt:
                raise ValueError(f"document has {pads.shape[0]} image tokens, its images need more")
            vti[s, b, t + run] = offsets[k] + j * (lane.vision_buckets[k][0] // 4) + np.arange(nt, dtype=np.int32)
            cursor += nt
        if cursor != pads.shape[0]:
            raise ValueError(f"document has {pads.shape[0]} image tokens but its images give {cursor}")
    out = {"input_ids": ids, "segment_ids": seg, "position_ids": pos, "doc_pos": dpos}
    if lane.has_vision:
        out["vision_token_index"] = vti
        for k, v in enumerate(vis):
            for f in MT.VISION_SLOT_FIELDS:
                out[MT.vision_slot_key(k, f)] = v[f]
    elif np.any(np.isin(ids, [image_token_id])):
        raise ValueError(f"lane {lane.name} has no vision buckets but a document has image tokens")
    return out


# ======================================================================================================================
# vision features (JAX)
# ======================================================================================================================
def normalize_u8_f32(u8):
    """uint8 patches [..., 768] -> HF ``pixel_values`` [..., 1536] float32 by arithmetic: ``(k - 127.5) / 127.5`` is an
    exact numerator over an exact divisor, so an IEEE division gives ``pixels.NORM_LUT[k]`` bit for bit (tested on CPU);
    the frame is repeated along the temporal axis after the channel axis like ``pixels.normalize_patches_jax``. The
    table gather it replaces runs at ~0.4 GB/s on TPU (2026-09-22 trace: 790 ms of a 5 s training step)."""
    import jax.numpy as jnp
    x = (jnp.asarray(u8).astype(jnp.float32) - jnp.float32(127.5)) / jnp.float32(127.5)
    lead = x.shape[:-1]
    x = x.reshape(*lead, 3, 1, 16, 16)
    return jnp.broadcast_to(x, (*lead, 3, 2, 16, 16)).reshape(*lead, 1536)


def vision_features(vparams, buckets, *, vision_config, precision: str, group: int = 4, attention: str = "dense"):
    """Merged features [sum_b nb_b * Nb_b / 4, out_hidden] of one device's vision slots (``model_tpu`` slot format,
    bucket order, slot order), groups without an image skipped. bf16: ``model_tpu.vision_features_for_shard`` itself
    (arithmetic normalisation, exact at bf16). f32: the same loop over ``model_tpu.vision_tower_bins`` with
    :func:`normalize_u8_f32` instead of the table gather ``vision_features_for_shard`` uses at float32."""
    import jax.numpy as jnp
    from jax import lax
    from openembed import model_tpu as MT
    if precision == "bf16":
        return MT.vision_features_for_shard(vparams, buckets, vision_config=vision_config, precision="bf16",
                                            patch_norm="arith", group=group, skip_empty=True, attention=attention)
    if precision != "f32":
        raise ValueError(f"vision precision {precision!r}")
    vc = vision_config
    outs = []
    for bk in buckets:
        arrs, nb, Nb, g, n_groups = MT._vision_group_inputs(bk, group)
        T = Nb // MT.PATCHES_PER_TOKEN

        def run_group(xs, Nb=Nb):
            u8_, n_, pidx_, pw_, rc_ = xs
            valid = jnp.arange(Nb, dtype=jnp.int32)[None, :] < n_[:, None]
            return MT.vision_tower_bins(vparams, normalize_u8_f32(u8_), jnp.transpose(pidx_, (0, 2, 1)),
                                        jnp.transpose(pw_, (0, 2, 1)), rc_, valid, vision_config=vc, precision="f32",
                                        attention=attention)

        def body(xs, g=g, T=T):
            return lax.cond(jnp.any(xs[1] > 0), run_group,
                            lambda _: jnp.zeros((g, T, vc.out_hidden_size), jnp.float32), xs)

        res = lax.map(body, tuple(arrs))                                   # [n_groups, g, T, H]
        outs.append(res.reshape(n_groups * g, T, -1)[:nb].reshape(nb * T, -1))
    return jnp.concatenate(outs, axis=0)


# ======================================================================================================================
# session (JAX)
# ======================================================================================================================
def load_msgpack_params(path: str):
    """``conversion/convert_qwen35_hf_to_flax.py`` output (flax msgpack of the param dict, stored dtypes)."""
    from flax import serialization
    with open(path, "rb") as fh:
        return serialization.msgpack_restore(fh.read())


def sha256_file(path: str, chunk: int = 64 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


class Qwen35TeacherSession:
    """WeMM-Embedding-9B (any Qwen3.5 embedding checkpoint converted by ``convert_qwen35_hf_to_flax.py``) on the
    local devices. :meth:`run_step` encodes one packed step of a lane; :class:`PackQueue` is the streaming front end.

    ``params``: a param tree (tests) instead of ``params_path``. ``hf_config``: the checkpoint's config.json (or a
    ``Qwen35Config``)."""

    def __init__(self, params_path: str | None, hf_config, *, params=None, devices: int = 4,
                 dtype: str = "bfloat16", matmul_precision: str | None = None, attention_impl: str = "splash_bf16ctx",
                 gdn_impl: str = "pallas", gdn_chunk_size: int = 64, vision_attention: str = "dense",
                 vision_precision: str | None = None, vision_group: int = 4, lanes: Sequence[Lane] = DEFAULT_LANES,
                 pad_id: int = PAD_ID, params_sha256: str | None = None, log: Callable[[str], None] = print):
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        from models.configuration_qwen3_5 import Qwen35Config
        from openembed import model_tpu as MT

        self.log = log
        self.jax, self.P, self.NamedSharding = jax, P, NamedSharding
        if matmul_precision:
            jax.config.update("jax_default_matmul_precision", matmul_precision)
        self.matmul_precision = jax.config.jax_default_matmul_precision
        if dtype not in ("bfloat16", "float32"):
            raise ValueError(f"dtype must be bfloat16 or float32, got {dtype!r}")
        self.dtype = dtype
        self.compute_dtype = jnp.bfloat16 if dtype == "bfloat16" else jnp.float32
        self.vision_precision = vision_precision or default_vision_precision(dtype)
        t0 = time.time()
        base = hf_config if isinstance(hf_config, Qwen35Config) else Qwen35Config.from_json_file(hf_config)
        self.mcfg = MT.TrainModelConfig(attention_impl=attention_impl, gdn_impl=gdn_impl, gdn_chunk_size=gdn_chunk_size,
                                        remat=False, scan_layers=True, lora_rank=0, lora_alpha=1.0,
                                        vision_precision=self.vision_precision, vision_attention=vision_attention,
                                        patch_norm="arith" if self.vision_precision == "bf16" else "lut",
                                        vision_group=vision_group)
        self.qcfg = MT.training_qwen35_config(base, self.mcfg)
        self.vc = self.qcfg.vision_config
        self.emb_dim = int(self.qcfg.text_config.hidden_size)
        self.image_token_id = int(self.qcfg.image_token_id)
        self.embedding_token_id = int(self.qcfg.embedding_token_id)
        self.pad_id = int(pad_id)
        self.lanes = {ln.name: ln for ln in lanes}
        if self.vc is not None and self.vc.out_hidden_size != self.emb_dim:
            raise ValueError(f"vision out_hidden_size {self.vc.out_hidden_size} != hidden {self.emb_dim}")
        self.llm = MT.OpenEmbedQwen35LLM(self.qcfg, scan_layers=True, dtype=self.compute_dtype)

        if params is None:
            if not params_path:
                raise ValueError("params_path or params is required")
            params = load_msgpack_params(params_path)
        self.params_path = params_path
        self.params_sha256 = params_sha256
        self.param_dtypes = dict(collections.Counter(str(np.asarray(x).dtype)
                                                     for x in jax.tree_util.tree_leaves(params)))
        host_vis = params.get("visual")
        llm_tree = jax.tree_util.tree_map(np.asarray, {k: v for k, v in params.items() if k != "visual"})
        del params                                   # the caller's tree is not copied again below
        host_llm = MT.stack_superblocks(llm_tree, self.qcfg.text_config)
        del llm_tree
        n = max(1, min(int(devices), jax.local_device_count()))
        self.n_dev = n
        self.mesh = Mesh(np.asarray(jax.local_devices()[:n]), ("dp",))
        rep = NamedSharding(self.mesh, P())

        def put(x):
            x = np.asarray(x)
            return jax.make_array_from_callback(x.shape, rep, lambda idx, x=x: x[idx])

        self.llm_params = jax.tree_util.tree_map(put, host_llm)
        del host_llm
        self.vis_params = jax.tree_util.tree_map(put, host_vis) if host_vis is not None else None
        del host_vis
        self._fns: dict[str, Callable] = {}
        self._grid_cache: dict = {}
        self.stats: collections.Counter = collections.Counter()
        self.bucket_seconds: collections.Counter = collections.Counter()
        self.bucket_rows: collections.Counter = collections.Counter()
        self.compile_seconds: dict[str, float] = {}
        self.teacher_id = teacher_id_for(dtype, self.vision_precision)
        self.log(f"[teacher9b] ready in {time.time() - t0:.0f}s: {n} device(s), compute {dtype}, vision "
                 f"{self.vision_precision}/{vision_attention}, attention {attention_impl}, gdn {gdn_impl}/"
                 f"{gdn_chunk_size}, matmul precision {self.matmul_precision}, params {self.param_dtypes}, "
                 f"lanes {[ln.to_json() for ln in lanes]}, jax {jax.__version__}")

    # ------------------------------------------------------------------ bookkeeping
    def manifest(self) -> dict:
        return {"teacher_id": self.teacher_id, "teacher_dtype": self.dtype, "vision_precision": self.vision_precision,
                "matmul_precision": self.matmul_precision, "devices": self.n_dev,
                "attention_impl": self.mcfg.attention_impl, "gdn_impl": self.mcfg.gdn_impl,
                "gdn_chunk_size": self.mcfg.gdn_chunk_size, "vision_attention": self.mcfg.vision_attention,
                "vision_group": self.mcfg.vision_group, "lanes": [ln.to_json() for ln in self.lanes.values()],
                "params_path": self.params_path, "params_sha256": self.params_sha256, "param_dtypes": self.param_dtypes,
                "emb_dim": self.emb_dim, "jax": self.jax.__version__, "host": os.uname().nodename}

    def lane_for(self, sample: dict) -> Lane | None:
        """The lane of a sample: the first text lane for text documents, the first vision lane for documents with
        images; None when it fits no lane (overflow)."""
        want_vision = bool(sample["images"])
        for ln in self.lanes.values():
            if ln.has_vision == want_vision and fits_lane(sample, ln):
                return ln
        return None

    def capacity_tokens(self, lane: Lane) -> int:
        return self.n_dev * lane.bins * lane.bin_len

    # ------------------------------------------------------------------ device program
    def _fn(self, lane: Lane):
        fn = self._fns.get(lane.name)
        if fn is not None:
            return fn
        from jax.experimental.shard_map import shard_map
        from openembed import model_tpu as MT
        P = self.P
        nb = len(lane.vision_buckets)
        nf = len(MT.VISION_SLOT_FIELDS)
        llm, vc, mc, vprec = self.llm, self.vc, self.mcfg, self.vision_precision

        def body(llm_params, vparams, ids, seg, pos, dpos, *rest):
            feats, vti = None, None
            if nb:
                vti = rest[0][0]
                arrs = rest[1:]
                buckets = [{f: arrs[k * nf + i][0] for i, f in enumerate(MT.VISION_SLOT_FIELDS)} for k in range(nb)]
                feats = vision_features(vparams, buckets, vision_config=vc, precision=vprec, group=mc.vision_group,
                                        attention=mc.vision_attention)
            emb, _valid, tok_ok, _ntok = llm.apply({"params": llm_params}, ids[0], seg[0], pos[0], dpos[0], feats, vti)
            return emb[None], tok_ok[None]

        n_data = 4 + ((1 + nb * nf) if nb else 0)
        sm = shard_map(body, mesh=self.mesh, in_specs=(P(), P()) + (P("dp"),) * n_data,
                       out_specs=(P("dp"), P("dp")), check_rep=False)
        fn = self.jax.jit(sm)
        self._fns[lane.name] = fn
        return fn

    def _place(self, x: np.ndarray):
        sh = self.NamedSharding(self.mesh, self.P("dp"))
        return self.jax.make_array_from_callback(x.shape, sh, lambda idx, x=x: x[idx])

    def step_inputs(self, lane: Lane, arrays: Mapping[str, np.ndarray]) -> list:
        from openembed import model_tpu as MT
        keys = ["input_ids", "segment_ids", "position_ids", "doc_pos"]
        if lane.has_vision:
            keys.append("vision_token_index")
            keys += [MT.vision_slot_key(k, f) for k in range(len(lane.vision_buckets)) for f in MT.VISION_SLOT_FIELDS]
        return [self._place(np.ascontiguousarray(arrays[k])) for k in keys]

    def run_step(self, lane: Lane, placements: Sequence[Placement]) -> np.ndarray:
        """Embeddings [len(placements), H] float32 (unit norm) of one packed step, in placement order."""
        if not placements:
            return np.zeros((0, self.emb_dim), np.float32)
        arrays = build_step_arrays(placements, lane, self.n_dev, vision_config=self.vc,
                                   image_token_id=self.image_token_id, pad_id=self.pad_id, grid_cache=self._grid_cache)
        fn = self._fn(lane)
        t = time.time()
        emb, tok_ok = fn(self.llm_params, self.vis_params, *self.step_inputs(lane, arrays))
        emb = np.asarray(emb)
        tok_ok = np.asarray(tok_ok)
        dt = time.time() - t
        if lane.name not in self.compile_seconds:
            self.compile_seconds[lane.name] = dt
            self.log(f"[teacher9b] first call {lane.name} (compile + step, {self.n_dev} x {lane.bins} x "
                     f"{lane.bin_len}): {dt:.1f}s")
        else:
            self.bucket_seconds[lane.name] += dt
            self.bucket_rows[lane.name] += len(placements)
        if len(self._grid_cache) > 4096:
            self._grid_cache.clear()
        out = np.stack([emb[pl.device, pl.slot] for pl in placements]).astype(np.float32)
        ok = np.asarray([bool(tok_ok[pl.device, pl.slot]) for pl in placements])
        if not ok.all():
            raise RuntimeError(f"lane {lane.name}: {int((~ok).sum())} documents read a token other than <embedding>")
        if not np.all(np.isfinite(out)):
            raise RuntimeError(f"non-finite embeddings in lane {lane.name}")
        tokens = sum(sample_tokens(pl.sample) for pl in placements)
        self.stats["steps"] += 1
        self.stats["rows"] += len(placements)
        self.stats["padded_rows"] += self.n_dev * lane.docs - len(placements)
        self.stats["tokens"] += tokens
        self.stats["capacity_tokens"] += self.capacity_tokens(lane)
        self.stats[f"steps_{lane.name}"] += 1
        return out

    def encode_samples(self, samples: Sequence[dict]) -> np.ndarray:
        """Convenience (tests, canary): embeddings [n, H] of samples in order, through :class:`PackQueue`."""
        q = PackQueue(self)
        got = {}
        for i, smp in enumerate(samples):
            for meta, e, _ in q.add(i, smp):
                got[meta] = e
        for meta, e, _ in q.flush():
            got[meta] = e
        if q.overflow:
            raise ValueError(f"{len(q.overflow)} samples fit no lane: {q.overflow[:5]}")
        return np.stack([got[i] for i in range(len(samples))]) if samples else np.zeros((0, self.emb_dim), np.float32)


class PackQueue:
    """Streaming front end: ``add(meta, sample)`` yields ``(meta, embedding, lane name)`` whenever a lane holds enough
    pending documents for a well-filled step (``trigger`` x its token / document / image-slot capacity); ``flush()``
    drains everything. Documents that fit no lane go to ``overflow`` (metas). Same contract as
    ``openembed.mining.teacher.BucketQueue``."""

    def __init__(self, session: Qwen35TeacherSession, trigger: float = 1.25):
        self.s = session
        self.trigger = float(trigger)
        self.pending: dict[str, list] = collections.defaultdict(list)
        self.pending_tokens: collections.Counter = collections.Counter()
        self.pending_images: collections.Counter = collections.Counter()
        self.overflow: list = []

    def _ready(self, lane: Lane) -> bool:
        s = self.s
        if self.pending_tokens[lane.name] >= self.trigger * s.capacity_tokens(lane):
            return True
        if len(self.pending[lane.name]) >= self.trigger * s.n_dev * lane.docs:
            return True
        slots = s.n_dev * sum(n for _, n in lane.vision_buckets)
        return bool(slots) and self.pending_images[lane.name] >= self.trigger * slots

    def add(self, meta, sample: dict) -> Iterator[tuple]:
        lane = self.s.lane_for(sample)
        if lane is None:
            self.overflow.append(meta)
            return
        self.pending[lane.name].append((meta, sample))
        self.pending_tokens[lane.name] += sample_tokens(sample)
        self.pending_images[lane.name] += len(sample["images"])
        while self.pending[lane.name] and self._ready(lane):
            yield from self._run(lane)

    def _run(self, lane: Lane) -> Iterator[tuple]:
        items = self.pending.pop(lane.name, [])
        placed, left = pack_lane(items, lane, self.s.n_dev)
        if not placed:
            raise RuntimeError(f"lane {lane.name}: nothing fits an empty step ({len(items)} pending)")
        self.pending[lane.name] = left
        self.pending_tokens[lane.name] = sum(sample_tokens(smp) for _, smp in left)
        self.pending_images[lane.name] = sum(len(smp["images"]) for _, smp in left)
        emb = self.s.run_step(lane, placed)
        for pl, e in zip(placed, emb):
            yield pl.meta, e, lane.name

    def flush(self) -> Iterator[tuple]:
        for name in sorted(self.pending):
            lane = self.s.lanes[name]
            while self.pending.get(name):
                yield from self._run(lane)


# ======================================================================================================================
# canary (HF float32 references, written by conversion/teacher9b_parity.py)
# ======================================================================================================================
def load_ref_samples(path: str):
    """``hf_ref.npz`` -> (items meta, samples, HF embeddings [n, H] float32)."""
    ref = np.load(path, allow_pickle=False)
    items = json.loads(str(ref["meta_json"]))["items"]
    samples, embs = [], []
    for m in items:
        k = m["key"]
        smp = {"ids": ref[f"{k}/ids"].astype(np.int32), "pos": ref[f"{k}/positions"].astype(np.int32), "images": []}
        if m.get("grid") is not None:
            smp["images"] = [(ref[f"{k}/u8"].astype(np.uint8), tuple(int(x) for x in ref[f"{k}/grid"]))]
        samples.append(smp)
        embs.append(ref[f"{k}/emb"].astype(np.float32))
    return items, samples, np.stack(embs)


def canary(session: Qwen35TeacherSession, hf_ref_npz: str, *, threshold: float = 0.999, log=print) -> dict:
    """Re-encode the reference inputs through the production packing path; PASS iff every cosine vs the official
    HF float32 embedding is >= ``threshold`` and nothing overflowed."""
    items, samples, ref = load_ref_samples(hf_ref_npz)
    q = PackQueue(session)
    got, lanes = {}, {}
    for i, smp in enumerate(samples):
        for meta, e, name in q.add(i, smp):
            got[meta], lanes[meta] = e, name
    for meta, e, name in q.flush():
        got[meta], lanes[meta] = e, name
    per = {}
    for i, m in enumerate(items):
        if i not in got:
            continue
        e, r = got[i].astype(np.float64), ref[i].astype(np.float64)
        per[m["id"]] = {"cos": float(e @ r / (np.linalg.norm(e) * np.linalg.norm(r))),
                        "max_abs": float(np.max(np.abs(e - r))), "lane": lanes[i], "n_tokens": int(samples[i]["ids"].size),
                        "grid": m.get("grid"),
                        "cos_1024": float(_mrl(e) @ _mrl(r))}
    cos = [v["cos"] for v in per.values()]
    min_cos = min(cos) if cos else float("nan")
    ok = bool(cos) and min_cos >= threshold and not q.overflow and len(per) == len(items)
    res = {"n": len(per), "min_cos": min_cos, "median_cos": float(np.median(cos)) if cos else float("nan"),
           "min_cos_1024": min(v["cos_1024"] for v in per.values()) if per else float("nan"),
           "max_abs": max(v["max_abs"] for v in per.values()) if per else float("nan"), "threshold": threshold,
           "overflow": list(q.overflow), "PASS": ok, "per_item": per, "teacher": session.manifest(),
           "hf_ref": hf_ref_npz}
    log(f"[canary9b] {len(per)} inputs: min cos {min_cos:.6f} (1024-d {res['min_cos_1024']:.6f}; threshold "
        f"{threshold}), max|d| {res['max_abs']:.2e}, overflow {len(q.overflow)} -> {'PASS' if ok else 'FAIL'}")
    return res


def _mrl(x: np.ndarray, d: int = 1024) -> np.ndarray:
    y = np.asarray(x, np.float64)[:d]
    return y / max(float(np.linalg.norm(y)), 1e-12)
