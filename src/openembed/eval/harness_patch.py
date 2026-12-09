"""Make the official Qwen3-VL-Embedding MMEB-v2 harness encode with OpenEmbed Stage-1's TRAINED prompt.

Only the prompt construction is replaced. The harness keeps its own data loading, candidate-pool
construction, ranking and metrics, and keeps loading OUR exported HF checkpoint through its own
``Qwen3VLEmbedder`` -- unlike the old stack's ``omni_adapter.py``, which had to swap the whole model
object. Three mismatches are fixed here; measured 2026-09-21, each one alone is enough to put the 22
MMEB image tasks at chance (hit@1 0.0-0.06) while the model itself is fine (paraphrase cos 0.93):

1. **Turn layout.** ``format_model_input`` puts the instruction in a ``system`` turn and appends a
   period to it; the user turn then holds only the image. Training put the instruction in the ``user``
   turn AFTER the image, with no trailing period and no system turn at all.

2. **``add_generation_prompt=True``** in ``_preprocess_inputs``. ``chat_template.jinja`` then appends
   ``<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`` -- 9 tokens of an empty assistant think block
   between the content and the ``<embedding>`` token that gets pooled. Training rendered the same
   template with ``add_generation_prompt=False``. (The ``<embedding>`` token itself comes from
   ``tokenizer.json``'s post-processor, so "the last token is <embedding>" holds either way and does
   NOT prove the render is right.)

3. **Image budget.** The harness's ``min_pixels`` / ``max_pixels`` defaults are 4,096 / 1,843,200;
   training used 65,536 / 8,388,608 (``harness_prompt.MIN_PIXELS`` / ``MAX_PIXELS``), so
   ``smart_resize`` picked a different grid than the model ever saw. Fixed per image item, which is
   what ``process_vision_info`` reads (``_preprocess_inputs`` passes ``do_resize=False``).

4. **Stale ``rope_deltas``.** ``Qwen3_5Model.compute_3d_position_ids`` caches ``self.rope_deltas``
   from whichever batch last carried images, and a later batch WITHOUT images takes the ``elif``
   branch and reuses it -- so a text-only candidate batch of 16 is offset by the previous image
   batch's 13 deltas and the forward dies with "size of tensor a (16) must match tensor b (13)".
   It is a transformers 5.2 bug, not a wiring one, and it was invisible until now only because the
   earlier run's images all failed to load (no batch ever cached a delta). Eval does one independent
   forward per batch with no KV cache, so the cache is never valid across batches: we clear it.

Activated by ``OPENEMBED_PROMPT=1``. Without it every patch is a pass-through to the original behaviour,
so the same tree still runs the stock model.

WIRING (4 hunks in the harness, all guarded by the env var):
  * ``eval_embedding.py``   -- ``install()`` once after the model is built, then ``set_task()`` per
    task (from the YAML's own ``dataset_parser`` / ``dataset_name``) and ``set_side()`` before each
    of the two ``encode_embeddings`` calls.
  * ``image_t2i_eval.py`` / ``image_i2i_vg_dataset.py`` -- put the candidate's RAW ``tgt_inst`` back
    into the candidate dict. Those two parsers deliberately commented it out (the stock model would
    have turned it into a system turn), but training's t2i / i2i_vg candidate text is built FROM it
    ("Represent the given image"), so without it the candidate side is off-distribution.

Why the query side needs no such change: the harness hands us ``qry_inst.replace("<|image_1|>","")
.strip()``, while training used the raw field. Verified over all 72 query goldens, the two produce a
byte-identical text item for every parser kind, because ``clean_text_from_parser`` strips each
segment anyway. On the candidate side that invariance fails (RefCOCO-Matching's ``tgt_inst`` ends in
``": "`` and its caption starts with a space, so training emitted TWO spaces there), which is the
other reason those two files pass the raw field.

VIDEO (2026-12-06, MMEB-V2 video tasks for the leaderboard; the model never trained on video):
``OPENEMBED_PROMPT_VIDEO=1`` (on top of ``OPENEMBED_PROMPT=1``) gives video inputs the same training layout -- no
system turn, the media first, then the instruction and the text in one user turn, no period added. The
harness still builds the media items itself (frame sampling, ``file://`` paths, ``total_pixels``), so
only the layout changes; image items inside a video task get the image tasks' budget. On the candidate
side an instruction-less video gets MMEB-V2's own candidate instruction, "Understand the content of the
provided video." ("... video clip." for MomentSeeker), which Qwen3-VL-Embedding's loaders comment out
(their stock model falls back to the system default "Represent the user's input."): the same move as
putting the image candidates' raw ``tgt_inst`` back. Without ``OPENEMBED_PROMPT_VIDEO`` video inputs go to
the harness untouched, as before, so the image and visual-document runs are unchanged.
"""
from __future__ import annotations

import inspect
import os
from typing import Any

from openembed import prompt_format as PF
from openembed.eval import harness_prompt as HP

__all__ = ["enabled", "install", "set_task", "set_side", "current"]

_ENV = "OPENEMBED_PROMPT"
# DIAGNOSTIC ONLY (2026-09-27): OPENEMBED_INST_OVERRIDE=<json file> replaces the instruction of a task's side,
# {"FashionIQ": {"qry": "...", "cand": "..."}}. Used to measure how much of a task's gap is the instruction
# string the model never saw in training; a score obtained with it is NOT a benchmark score.
_ENV_OVERRIDE = "OPENEMBED_INST_OVERRIDE"
_OVERRIDE: dict | None = None


def _override(task: str | None, side: str, instruction):
    global _OVERRIDE
    path = os.environ.get(_ENV_OVERRIDE)
    if not path:
        return instruction
    if _OVERRIDE is None:
        import json
        with open(path, encoding="utf-8") as fh:
            _OVERRIDE = json.load(fh)
    return (_OVERRIDE.get(task or "") or {}).get(side, instruction)

# Per-task context. The harness encodes one task at a time, and within a rank one side at a time,
# so a module global is enough -- and it is set from the task's own YAML entry rather than a table
# we would have to keep in sync (``dataset_parser`` in image.yaml IS ``prompt_format.PARSER_KINDS``).
_TASK: str | None = None
_KIND: str | None = None
_SIDE: str = "qry"


def enabled() -> bool:
    return os.environ.get(_ENV) == "1"


_ENV_VIDEO = "OPENEMBED_PROMPT_VIDEO"
# MMEB-V2's candidate instruction for a video (VLM2Vec's loaders, the TASK_INST_TGT lines commented out in
# Qwen3-VL-Embedding's copies of msrvtt / msvd / didemo / youcook2 / vatex / moment_retrieval / momentseeker).
VIDEO_CAND_INSTRUCTION = "Understand the content of the provided video."
VIDEO_CAND_INSTRUCTION_BY_TASK = {"MomentSeeker": "Understand the content of the provided video clip."}


def video_enabled() -> bool:
    return enabled() and os.environ.get(_ENV_VIDEO) == "1"


def set_task(dataset_name: str | None, parser_kind: str | None) -> None:
    """Called per task from the eval loop with the YAML's ``dataset_name`` / ``dataset_parser``."""
    global _TASK, _KIND
    _TASK = dataset_name
    _KIND = parser_kind if parser_kind in PF.PARSER_KINDS else None


def set_side(side: str) -> None:
    global _SIDE
    if side not in ("qry", "cand"):
        raise ValueError(f"side must be 'qry' or 'cand', got {side!r}")
    _SIDE = side


def current() -> dict:
    return {"task": _TASK, "parser_kind": _KIND, "side": _SIDE, "enabled": enabled()}


def _as_image_list(image: Any) -> list:
    if image is None:
        return []
    if isinstance(image, (list, tuple)):
        return [x for x in image if x is not None and x != ""]
    return [image] if image != "" else []


_ENV_POOL = "OPENEMBED_POOL"                 # 1 = add the export's pooling head to the last-token readout (pool_head.py)
_ENV_POOL_DIR = "OPENEMBED_POOL_DIR"         # the export dir holding wemm_pool_head.safetensors (default: the model's own)


def pool_enabled() -> bool:
    return os.environ.get(_ENV_POOL) == "1"


def install(model: Any) -> bool:
    """Patch the embedder class + processor instance behind ``model``. Idempotent; returns whether
    the WeMM layout is actually active (i.e. the env var is set). ``OPENEMBED_POOL=1`` (2026-10-22) also installs the
    export's latent attention pooling head on the pooling (independently of the prompt layout)."""
    embedder = getattr(model, "encoder", None) or model      # MMEBEmbeddingModel wraps the embedder
    if pool_enabled():
        _patch_pooling(model, embedder)
    if not enabled():
        return False
    _patch_format_model_input(type(embedder))
    _patch_processor(getattr(embedder, "processor", None))
    _patch_forward(type(embedder))
    return True


def _model_dir(embedder: Any) -> str:
    explicit = os.environ.get(_ENV_POOL_DIR)
    if explicit:
        return explicit
    for cand in (getattr(embedder, "model_name_or_path", None),
                 getattr(getattr(getattr(embedder, "model", None), "config", None), "_name_or_path", None)):
        if cand and os.path.isdir(str(cand)):
            return str(cand)
    raise RuntimeError(f"{_ENV_POOL}=1: cannot find the export dir of the model (set {_ENV_POOL_DIR})")


def _patch_pooling(model: Any, embedder: Any) -> None:
    """Replace ``_pooling_last`` (the embedder's staticmethod and, when present, the wrapper's method) by the
    last-token state PLUS the export's pooling head (``openembed.eval.pool_head.pooled_readout``). Loud when the export
    has no head: a silent fall-back would score the wrong model."""
    from openembed.eval import pool_head as PH

    model_dir = _model_dir(embedder)
    head = PH.load_head(model_dir)
    for target in {type(embedder), type(model)}:
        if getattr(target, "_wemm_pool_patched", False):
            continue
        # getattr on the class unwraps a staticmethod to its plain function: the raw attribute says which kind it is
        raw = inspect.getattr_static(target, "_pooling_last", None)
        if raw is None:
            continue
        is_static = isinstance(raw, staticmethod)
        orig_fn = raw.__func__ if isinstance(raw, (staticmethod, classmethod)) else raw

        def pooling_last(*args, _orig=orig_fn, **kwargs):
            # the embedder's is a staticmethod (hidden_state, attention_mask); the wrapper's an instance method
            # (self, hidden_state, attention_mask): the two arrays are the last two positional arguments either way
            hidden_state, attention_mask = args[-2], args[-1]
            last = _orig(*args, **kwargs)
            return PH.pooled_readout(last, hidden_state, attention_mask, head)

        setattr(target, "_pooling_last", staticmethod(pooling_last) if is_static else pooling_last)
        target._wemm_pool_patched = True
    print(f"[openembed.eval.harness_patch] pooling head from {model_dir}: latents {tuple(head['latents'].shape)}, "
          f"added to the last-token readout", flush=True)


def _video_conversation(embedder: Any, original, text, image, video, instruction, fps, max_frames) -> list[dict]:
    """The training layout for an input that carries a video (``OPENEMBED_PROMPT_VIDEO=1``, module docstring).

    The harness's own ``format_model_input`` builds the media items (it samples the frames to ``max_frames``,
    prefixes ``file://`` and sets ``total_pixels``); we keep those items as they are, drop its system turn,
    and put our text item after the media.
    """
    if _SIDE == "cand" and not instruction:
        instruction = VIDEO_CAND_INSTRUCTION_BY_TASK.get(_TASK or "", VIDEO_CAND_INSTRUCTION)
    stock = original(embedder, text=None, image=image, video=video, instruction=None, fps=fps, max_frames=max_frames)
    media = [dict(item) for msg in stock if msg.get("role") == "user" for item in msg["content"]
             if item.get("type") in ("video", "image")]
    if not any(item["type"] == "video" for item in media):     # loud: a silently dropped video is a wrong number
        raise RuntimeError(f"no video item came back from the harness for task {_TASK!r} ({_SIDE})")
    n_images = 0
    for item in media:
        if item["type"] == "image":
            item["min_pixels"] = HP.MIN_PIXELS
            item["max_pixels"] = HP._max_pixels(_TASK)
            n_images += 1
    if isinstance(text, (list, tuple)):
        text = " ".join(str(t) for t in text if t)
    prompt = _override(_TASK, _SIDE, instruction) or ""
    if text:
        prompt = prompt + " " + text if prompt else str(text)
    text_item = PF.clean_text_from_parser(prompt, n_images)
    content = media + ([{"type": "text", "text": text_item}] if text_item else [])
    return [{"role": "user", "content": content}]


def _patch_format_model_input(cls: type) -> None:
    if getattr(cls, "_wemm_prompt_patched", False):
        return
    original = cls.format_model_input

    def format_model_input(self, text=None, image=None, video=None, instruction=None,
                           fps=None, max_frames=None):
        # Video tasks never trained on this layout -> left to the harness untouched unless OPENEMBED_PROMPT_VIDEO=1.
        if not enabled() or (video is not None and not video_enabled()):
            return original(self, text=text, image=image, video=video, instruction=instruction,
                            fps=fps, max_frames=max_frames)
        if video is not None:
            return _video_conversation(self, original, text, image, video, instruction, fps, max_frames)
        return HP.conversation_from_harness_args(
            _override(_TASK, _SIDE, instruction), text, _as_image_list(image),
            parser_kind=_KIND, task=_TASK, side=_SIDE,
        )

    format_model_input.__doc__ = (original.__doc__ or "") + "\n\nPatched by openembed.eval.harness_patch."
    cls.format_model_input = format_model_input
    cls._wemm_prompt_patched = True


def _patch_processor(processor: Any) -> None:
    """Force ``add_generation_prompt=False`` -- the flag lives inside ``_preprocess_inputs``, so the
    processor instance is the seam that needs no edit to the vendored embedder file."""
    if processor is None or getattr(processor, "_wemm_prompt_patched", False):
        return
    original = processor.apply_chat_template

    def apply_chat_template(*args, **kwargs):
        if enabled():
            kwargs["add_generation_prompt"] = False
        return original(*args, **kwargs)

    processor.apply_chat_template = apply_chat_template
    processor._wemm_prompt_patched = True


def _patch_forward(cls: type) -> None:
    """Drop the cached ``rope_deltas`` before every forward (mismatch 4 in the module docstring)."""
    if getattr(cls, "_wemm_rope_patched", False):
        return
    original = getattr(cls, "forward", None)
    if original is None:                    # loud, not silent: skipping this is a wrong-number bug
        raise RuntimeError(f"{cls.__name__} has no forward(); cannot clear the rope_deltas cache")

    def forward(self, inputs):
        if enabled():
            for holder in (getattr(self, "model", None), getattr(getattr(self, "model", None), "model", None)):
                if holder is not None and hasattr(holder, "rope_deltas"):
                    holder.rope_deltas = None
        return original(self, inputs)

    cls.forward = forward
    cls._wemm_rope_patched = True
