"""WeMM prompt text / token ids must be byte-identical to WeMM's official eval pipeline.

Goldens: ``tests/fixtures/wemm_prompt_goldens.json``, produced on eval-host by
``src/openembed/tools/gen_prompt_goldens.py`` from WeMM's real parsers, collator,
``Wemm_Embedding_process_fn`` and the transformers-5.2.0 processor. CPU only, no network.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))

from openembed import prompt_format as pf  # noqa: E402

GOLDEN_PATH = os.path.join(REPO, "tests", "fixtures", "wemm_prompt_goldens.json")
CONFIG_DIR = os.path.join(REPO, "local_qwen35_config")

with open(GOLDEN_PATH) as _f:
    GOLDEN = json.load(_f)
SAMPLES = [s for s in GOLDEN["samples"] if s["kind"] != "synthetic_batch"]
BY_ID = {s["id"]: s for s in GOLDEN["samples"]}
MMEB = [s for s in SAMPLES if s["kind"] == "mmeb"]
EVAL_TRUNCATED = {"syn/text_long_9k"}  # text-only > 8192 tokens: WeMM truncates with max_length=8192


@pytest.fixture(scope="module")
def tok():
    return pf.load_tokenizer()


def unrle(pairs):
    out = []
    for t, n in pairs:
        out.extend([t] * n)
    return out


def image_token_counts(sample):
    return [im["n_image_tokens"] for im in sample["images"]]


def n_input_images(sample):
    """Images handed to WeMM (synthetic samples may lose some; ``images`` lists the processed ones)."""
    return len(sample["image_names"]) if sample["kind"] == "synthetic" else len(sample["images"])


def text_of(sample):
    return "".join(it["text"] for it in sample["conv"][0]["content"] if it["type"] == "text")


# --------------------------------------------------------------------------- environment
def test_golden_coverage():
    tasks = {s["task"] for s in MMEB}
    assert len(tasks) == 36
    assert len(GOLDEN["samples"]) >= 150
    assert {s["parser"] for s in MMEB} == set(pf.PARSER_KINDS)
    assert any(s["side"] == "cand" and s["images"] for s in MMEB)       # image candidates
    assert any(s["side"] == "cand" and not s["images"] for s in MMEB)   # text candidates


def test_local_config_files_are_the_golden_checkpoint_files():
    env = GOLDEN["env"]
    for name in ("tokenizer.json", "tokenizer_config.json", "processor_config.json", "chat_template.jinja",
                 "embedding_chat_template.jinja"):
        with open(os.path.join(CONFIG_DIR, name), "rb") as f:
            assert hashlib.sha256(f.read()).hexdigest() == env["model_file_sha256"][name], name


def test_processor_facts():
    env = GOLDEN["env"]
    # apply_chat_template uses chat_template.jinja; embedding_chat_template.jinja is not loaded
    assert env["default_template_matches"] == {"chat_template.jinja": True, "embedding_chat_template.jinja": False}
    assert env["image_processor_class"] == "Qwen2VLImageProcessorFast"
    assert env["padding_side"] == "right"
    assert env["pad_token_id"] == pf.PAD_ID
    ids = env["special_ids"]
    assert ids["<|im_start|>"] == pf.IM_START_ID and ids["<|im_end|>"] == pf.IM_END_ID
    assert ids["<|vision_start|>"] == pf.VISION_START_ID and ids["<|vision_end|>"] == pf.VISION_END_ID
    assert ids["<|image_pad|>"] == pf.IMAGE_PAD_ID and ids["<embedding>"] == pf.EMBEDDING_ID
    assert ids["user"] == [pf.USER_ID]


def test_local_tokenizer_pipeline_matches_golden_env(tok):
    env = GOLDEN["env"]
    local = json.loads(tok.to_str())
    for key in ("normalizer", "pre_tokenizer", "post_processor"):
        assert local[key] == env[key], key


def test_newline_normalizer_semantics(tok):
    """Oniguruma ``\\n$`` = newline before a newline or at segment end: runs collapse."""
    one = tok.encode("a\nb").ids
    assert tok.encode("a\n\nb").ids == one
    assert tok.encode("a\n\n\nb\n\n").ids == one
    assert tok.encode("<|im_start|>user\n<|vision_start|>").ids == [pf.IM_START_ID, pf.USER_ID,
                                                                      pf.VISION_START_ID, pf.EMBEDDING_ID]


# --------------------------------------------------------------------------- goldens: text + ids
@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s["id"])
def test_render_matches_processor(sample):
    assert pf.render(sample["conv"]) == sample["rendered"]


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s["id"])
def test_content_items_match_process_fn(sample):
    got = pf.wemm_content(sample["parser_text"], n_input_images(sample))
    want = [{k: v for k, v in it.items() if k in ("type", "text")} for it in sample["conv"][0]["content"]]
    assert got == want


@pytest.mark.parametrize("sample", SAMPLES, ids=lambda s: s["id"])
def test_input_ids_match_processor(sample, tok):
    golden = unrle(sample["input_ids_rle"])
    assert len(golden) == sample["n_tokens"] and golden[-1] == pf.EMBEDDING_ID
    ids = pf.encode_messages(tok, sample["conv"], image_token_counts(sample))
    if sample["id"] in EVAL_TRUNCATED:
        assert len(golden) == 8192 and len(ids) > 8192
        assert ids[:8191] == golden[:8191]  # WeMM keeps the first 8191 tokens + <embedding>
    else:
        assert ids == golden


@pytest.mark.parametrize("sample", MMEB, ids=lambda s: s["id"])
def test_mmeb_builders_reproduce_eval(sample, tok):
    raw, kind, task = sample["raw"], sample["parser"], sample["task"]
    if sample["side"] == "qry":
        parser_text = pf.parser_query_text(kind, raw["qry_inst"], raw["qry_text"], task)
        clean = pf.build_query_text(kind, raw["qry_inst"], raw["qry_text"], task)
        has_image = pf.query_has_image(kind)
    else:
        args = (kind, raw["tgt_text"], raw["tgt_inst"], task, raw["row_first_tgt_text"])
        parser_text = pf.parser_candidate_text(*args)
        clean = pf.build_candidate_text(*args)
        has_image = pf.candidate_has_image(kind)
    assert parser_text == sample["parser_text"]
    assert clean == text_of(sample)
    assert has_image == bool(sample["images"])
    ids = pf.encode(tok, clean, image_token_counts(sample))
    assert ids == unrle(sample["input_ids_rle"])
    assert ids[-2:] == [pf.IM_END_ID, pf.EMBEDDING_ID]


def _images_first(sample):
    try:
        pf.clean_text_from_parser(sample["parser_text"], n_input_images(sample))
        return True
    except ValueError:
        return False


INTERLEAVED = {s["id"] for s in SAMPLES if not _images_first(s)}


def test_interleaved_goldens_are_rejected_by_images_first_builder():
    # text before an image / an image dropped for lack of a placeholder: encode_messages only
    assert INTERLEAVED == {"syn/text_then_image", "syn/two_images_two_placeholders", "syn/two_images_one_placeholder"}


@pytest.mark.parametrize("sample", [s for s in SAMPLES if s["kind"] == "synthetic" and s["id"] not in EVAL_TRUNCATED
                                    and s["id"] not in INTERLEAVED], ids=lambda s: s["id"])
def test_encode_matches_images_first_goldens(sample, tok):
    """encode() for every synthetic sample whose WeMM layout is images-first + one text."""
    clean = pf.clean_text_from_parser(sample["parser_text"], n_input_images(sample))
    assert clean == text_of(sample)
    assert pf.encode(tok, clean, image_token_counts(sample)) == unrle(sample["input_ids_rle"])


def test_batch_is_right_padded(tok):
    b = BY_ID["syn/batch_padding"]
    rows = [unrle(r) for r in b["input_ids_rle"]]
    masks = [unrle(r) for r in b["attention_mask_rle"]]
    counts = [[pf.n_image_tokens(g) for g in b["image_grid_thw"]], [], []]
    for text, rendered, row, mask, n_tok in zip(b["parser_texts"], b["rendered"], rows, masks, counts):
        n = sum(mask)
        assert mask == [1] * n + [0] * (len(mask) - n)
        assert row[n:] == [pf.PAD_ID] * (len(row) - n)
        clean = pf.clean_text_from_parser(text, len(n_tok))
        assert pf.render(pf.user_messages(clean, len(n_tok))) == rendered
        assert pf.encode(tok, clean, n_tok) == row[:n]  # pooling position n-1 is <embedding>
        assert row[n - 1] == pf.EMBEDDING_ID


# --------------------------------------------------------------------------- truncation
def test_eval_truncation_vs_training_truncation(tok):
    s = BY_ID["syn/text_long_9k"]
    golden = unrle(s["input_ids_rle"])
    # WeMM (text-only, max_length=8192): head of the sequence + <embedding>, <|im_end|> is cut
    assert len(golden) == 8192 and golden[-1] == pf.EMBEDDING_ID and golden[-2] != pf.IM_END_ID
    clean = text_of(s)
    ids = pf.encode(tok, clean, [], max_text_tokens=8192 - 5)  # head(3) + text + tail(2)
    assert len(ids) == 8192
    assert ids[:8190] == golden[:8190]
    assert ids[-2:] == [pf.IM_END_ID, pf.EMBEDDING_ID]


def test_truncation_with_image_keeps_head_and_tail(tok):
    s = BY_ID["syn/image_long_text_9k"]
    golden = unrle(s["input_ids_rle"])
    counts = image_token_counts(s)
    clean = text_of(s)
    assert pf.encode(tok, clean, counts) == golden                         # eval: never truncated
    assert pf.encode(tok, clean, counts, max_text_tokens=10 ** 6) == golden
    head = 3 + counts[0] + 1                                               # im_start user vs, pad*n, ve
    k = 100
    ids = pf.encode(tok, clean, counts, max_text_tokens=k)
    assert len(ids) == head + k + 2
    assert ids[:head + k] == golden[:head + k]
    assert ids[-2:] == [pf.IM_END_ID, pf.EMBEDDING_ID]
    assert pf.encode(tok, clean, counts, max_text_tokens=0) == golden[:head] + [pf.IM_END_ID, pf.EMBEDDING_ID]


def test_truncation_multibyte_text(tok):
    text = "日本語のテキスト 🍕👨‍👩‍👧‍👦 Café́\n\nnext paragraph " * 40
    text = text.strip()
    full = pf.encode(tok, text, [])
    n_text = len(full) - 5
    for k in (1, 7, 50, n_text - 1, n_text):
        ids = pf.encode(tok, text, [], max_text_tokens=k)
        assert ids == full[:3 + k] + [pf.IM_END_ID, pf.EMBEDDING_ID]
    assert pf.encode(tok, text, [], max_text_tokens=n_text + 1) == full



def _encode_truncated_reference(tok, text_item, counts, max_text_tokens):
    """The pre-2026-09-22 truncation, verbatim: ``enc.offsets`` read inside the loops (O(n^2)). Kept to pin that
    hoisting it changed nothing but the cost."""
    rendered = pf.render(pf.user_messages(text_item, len(counts)))
    enc = tok.encode(rendered)
    ids = list(enc.ids)
    text_start = len("<|im_start|>user\n") + len(counts) * len(pf.VISION_BLOCK)
    text_end = text_start + len(text_item)
    body = range(len(ids) - 2)
    text_idx = [i for i in body if enc.offsets[i][0] >= text_start and enc.offsets[i][1] <= text_end
                and enc.offsets[i][1] > enc.offsets[i][0]]
    if text_idx:
        first, last = text_idx[0], text_idx[-1]
        assert text_idx == list(range(first, last + 1))
        assert not any(enc.offsets[i][1] > text_start for i in range(first))
        if len(text_idx) > max_text_tokens:
            ids = ids[:first] + ids[first:first + max_text_tokens] + ids[last + 1:]
    return pf.expand_image_pads(ids, counts)


@pytest.mark.parametrize("counts", [[], [64], [16, 9]])
def test_truncation_is_unchanged_by_reading_offsets_once(tok, counts):
    """Same ids as the per-access implementation, for plain, multibyte and whitespace-free text, with images."""
    texts = ["word " * 700, "日本語のテキスト 🍕 Café́ " * 120, "x" * 3000 + " tail", ("a-b/c." * 400).strip()]
    for text in texts:
        text = text.strip()
        n_text = len(pf.encode(tok, text, counts)) - (3 + (sum(counts) + 2 * len(counts)) + 2)
        for k in (0, 1, 13, max(0, n_text // 2), max(0, n_text - 1)):
            assert pf.encode(tok, text, counts, max_text_tokens=k) == \
                _encode_truncated_reference(tok, text, counts, k), (text[:20], counts, k)


def test_truncating_a_very_long_text_is_linear(tok):
    """A 60,000-character negative (~14k tokens) truncated to 1,000 tokens: ~0.02 s now, ~25 s on a laptop core with
    the offsets property read per token (measured: 0.34 / 1.48 / 6.36 s at 7.5k / 15k / 30k characters -- quadratic;
    the 236,127-character msmarco record took ~30 min on a TPU host)."""
    import time
    text = " ".join(f"sentence {i} of a very long passage that keeps going" for i in range(1200))[:60000].strip()
    t0 = time.perf_counter()
    ids = pf.encode(tok, text, [], max_text_tokens=1000)
    assert time.perf_counter() - t0 < 3.0, "truncation is super-linear again (Encoding.offsets read in a loop?)"
    assert len(ids) == 3 + 1000 + 2 and ids[-2:] == [pf.IM_END_ID, pf.EMBEDDING_ID]


# --------------------------------------------------------------------------- contracts
def test_encode_rejects_inputs_eval_never_produces(tok):
    with pytest.raises(ValueError):
        pf.encode(tok, " leading space", [])
    with pytest.raises(ValueError):
        pf.encode(tok, "trailing newline\n", [])
    with pytest.raises(ValueError):
        pf.encode(tok, "has <|image_pad|> inside", [64])
    with pytest.raises(ValueError):
        pf.encode(tok, "x", [64] * 17)
    with pytest.raises(ValueError):
        pf.clean_text_from_parser("caption " + pf.IMAGE_PAD, 1)  # text before the image
    with pytest.raises(NotImplementedError):
        pf.wemm_content(pf.IMAGE_PAD + " clip <|video_pad|>", 1)  # WeMM's video path


def test_empty_and_image_only_layouts(tok):
    assert pf.render(pf.user_messages("", 0)) == "<|im_start|>user\n<|im_end|>\n"
    assert pf.encode(tok, "", []) == [pf.IM_START_ID, pf.USER_ID, pf.IM_END_ID, pf.EMBEDDING_ID]
    assert pf.encode(tok, "", [4]) == [pf.IM_START_ID, pf.USER_ID, pf.VISION_START_ID] + [pf.IMAGE_PAD_ID] * 4 + \
        [pf.VISION_END_ID, pf.IM_END_ID, pf.EMBEDDING_ID]


def _imported_top_modules(path):
    with open(path) as f:
        tree = ast.parse(f.read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    return mods


@pytest.mark.parametrize("name", ["prompt_format.py", "image_processing.py"])
def test_import_rule(name):
    allowed = set(sys.stdlib_module_names) | {"numpy", "PIL", "tokenizers"}
    mods = _imported_top_modules(os.path.join(REPO, "src", "openembed", name))
    assert mods <= allowed, mods - allowed
