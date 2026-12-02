"""Build an MMEB query / candidate exactly the way OpenEmbed Stage-1 TRAINED it.

The stock Qwen3-VL-Embedding harness puts the instruction in a SYSTEM turn and leaves the user turn holding
only the image; training puts the instruction in the USER turn AFTER the image and never appends a period:

    training : <|im_start|>user\\n<|vision_start|><|image_pad|><|vision_end|>Identify the object ...<|im_end|>\\n
    harness  : <|im_start|>system\\nIdentify the object ....<|im_end|>\\n<|im_start|>user\\n<|vision_start|>...<|im_end|>\\n

Measured 2026-09-21: with the harness's form, every one of 22 MMEB image tasks scored at chance
(hit@1 0.0-0.06) even though the model separates paraphrases from unrelated text at cos 0.93 / ~0.0 and
different images give different vectors. Text-only similarity is insensitive to the turn layout; image tasks
are not. This module is the new stack's equivalent of the old stack's OMNI_ADAPTER "our training templates".

Everything here delegates to ``openembed.prompt_format``, which is what the training loader itself uses and what
``tests/fixtures/wemm_prompt_goldens.json`` pins, so the goldens can verify it token for token.
"""
from __future__ import annotations

import os
from typing import Any, Mapping, Sequence

from openembed import prompt_format as PF

__all__ = ["query_conversation", "candidate_conversation", "conversation_from_harness_args",
           "rendered", "MIN_PIXELS", "MAX_PIXELS"]

# The budgets the goldens carry, i.e. what smart_resize saw during training. The harness's own defaults
# (min 4096 / max 1,843,200) crop images to a different grid than the model ever trained on.
MIN_PIXELS = 65536
MAX_PIXELS = 8388608

# 2026-10-05: EMB_TRAIN_PIXELS=1 caps every image at the budget it had in TRAINING instead of the bounds
# above -- the loader's geometry max_pixels: 1,024 visual tokens, 1,280 for the three document tasks (the only MMEB tasks
# whose training sets used the document geometry; ChartQA trained at 1,024). Default off; the published scores use the
# bounds above. The task must be known (the eval loop sets it), otherwise the switch refuses instead of guessing.
TRAIN_MAX_PIXELS = 1024 * 32 * 32
TRAIN_MAX_PIXELS_DOC = 1280 * 32 * 32
TRAIN_DOC_TASKS = frozenset({"DocVQA", "InfographicsVQA", "Wiki-SS-NQ"})


def _max_pixels(task: str | None) -> int:
    # 2026-10-10 (VisDoc resolution diagnostic): EMB_MAX_PIXELS_ALL=<pixels> caps every image at that budget, e.g.
    # 1310720 = the 1,280-token document budget of training. Default off.
    if os.environ.get("EMB_MAX_PIXELS_ALL"):
        return int(os.environ["EMB_MAX_PIXELS_ALL"])
    if os.environ.get("EMB_TRAIN_PIXELS") != "1":
        return MAX_PIXELS
    if not task:
        raise RuntimeError("EMB_TRAIN_PIXELS=1 needs the task name to pick its training image budget")
    return TRAIN_MAX_PIXELS_DOC if task in TRAIN_DOC_TASKS else TRAIN_MAX_PIXELS


def _with_media(messages: list[dict], images: Sequence[str], task: str | None = None) -> list[dict]:
    """Fill the placeholder image items produced by ``prompt_format.user_messages`` with real paths."""
    it = iter(images)
    max_pixels = _max_pixels(task) if images else MAX_PIXELS
    for msg in messages:
        for item in msg["content"]:
            if item.get("type") == "image":
                item["image"] = next(it)
                item["min_pixels"] = MIN_PIXELS
                item["max_pixels"] = max_pixels
    return messages


def query_conversation(kind: str, qry_inst: str, qry_text: str, images: Sequence[str],
                       dataset_name: str | None = None) -> list[dict]:
    """The conversation for a query, in the training layout (images first, then the text item)."""
    text_item = PF.build_query_text(kind, qry_inst, qry_text, dataset_name)
    msgs = PF.user_messages(text_item, n_images=len(images))
    return _with_media(msgs, images, dataset_name)


def candidate_conversation(kind: str, tgt_text: str, tgt_inst: str = "", images: Sequence[str] = (),
                           dataset_name: str | None = None,
                           row_first_tgt_text: str | None = None) -> list[dict]:
    """The conversation for a candidate, in the training layout."""
    text_item = PF.build_candidate_text(kind, tgt_text, tgt_inst, dataset_name, row_first_tgt_text)
    msgs = PF.user_messages(text_item, n_images=len(images))
    return _with_media(msgs, images, dataset_name)


def rendered(messages: Sequence[Mapping[str, Any]]) -> str:
    """The exact string training fed the tokenizer (``<embedding>`` is appended by the post-processor)."""
    return PF.render(messages)


def conversation_from_harness_args(instruction: str | None, text: str | None,
                                   images: Sequence[str] = (), *, parser_kind: str | None = None,
                                   task: str | None = None, side: str = "qry") -> list[dict]:
    """The training layout from what the harness actually hands the embedder.

    ``format_model_input`` only knows (instruction, text, media) -- not the MMEB parser kind -- so this
    With ``parser_kind`` (and the task name) it runs the REAL parser and is byte-exact on all 144 goldens.
    Without it, it reproduces the composition the parsers perform for most tasks: the instruction, then the text separated by
    a single space, with the ``<|image_1|>``-style placeholders stripped (``prompt_format._process_input_text``
    + ``clean_text_from_parser``). NO trailing period is added: the harness adds one, training never did.
    """
    # Byte-for-byte `_process_input_text`: no strip, no normalisation. RefCOCO-Matching's instruction already
    # ends in ": " and its text starts with a space, so training produced TWO spaces there -- stripping to one
    # broke 2 of the 72 goldens. Reproduce, do not tidy.
    if parser_kind:                                   # the task is known: run the real parser
        if side == "qry":
            text_item = PF.build_query_text(parser_kind, instruction or "", text or "", task)
        else:
            text_item = PF.build_candidate_text(parser_kind, text or "", instruction or "", task)
        return _with_media(PF.user_messages(text_item, n_images=len(images)), images, task)
    prompt = instruction or ""
    if text:
        prompt = prompt + " " + text if prompt else str(text)
    text_item = PF.clean_text_from_parser(prompt, len(images))
    return _with_media(PF.user_messages(text_item, n_images=len(images)), images, task)
