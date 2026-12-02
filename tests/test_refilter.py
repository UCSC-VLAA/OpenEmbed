"""Unit tests for the mined-negative re-filter rules (openembed.mining.refilter)."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from openembed.mining.refilter import (RefilterConfig, equivalent, normalize, refilter_dataset, select)


@pytest.mark.parametrize("cand,pos", [
    ("equus", "horse"),                      # not lexical: must NOT be equivalent
])
def test_unrelated_not_equivalent(cand, pos):
    assert equivalent(cand, pos, RefilterConfig()) is None


@pytest.mark.parametrize("cand,pos,rule", [
    ("trousers", "The man is wearing trousers.", "R1"),   # token subset
    ("Style", "Fashion & Style", "R1"),
    ("China (People's Republic of)", "China", "R1"),      # parenthesised qualifier
    ("ten", "10", "R1"),                                  # number word
    ("scientists", "scientist", "R1"),                    # plural
    ("58.2", "58", "R2"),                                 # 0.34% apart
    ("12.93", "12.9", "R2"),
    ("18", "18%", "R2"),
    ("0.0", "0", "R2"),
    ("$ 2,000.00", "2,000", "R2"),
    ("66.6%", "66%", "R2"),                               # 0.9% apart
    ("[Yes, No]", "Yes", "R3"),
    ("[China , Germany]", "China", "R3"),
    ("[Yes, No]", "No", "R3"),
])
def test_equivalences_fire(cand, pos, rule):
    assert equivalent(cand, pos, RefilterConfig()) == rule


@pytest.mark.parametrize("cand,pos", [
    ("296", "295"),        # genuinely different count
    ("690000", "669000"),  # 3% apart
    ("9.8", "9.0"),
    ("hornbill", "toucan"),
    ("barn", "barndoor"),  # different labels, not a token subset after normalize
])
def test_genuine_negatives_survive(cand, pos):
    assert equivalent(cand, pos, RefilterConfig()) is None


def test_numeric_pair_never_falls_through_to_lexical():
    """Two numbers that differ materially must not be caught by a token-subset rule."""
    assert equivalent("1", "1000", RefilterConfig()) is None


def test_normalize_is_stable():
    assert normalize("The  Man's  Shoes!") == normalize("man shoe")


def test_select_applies_threshold_and_rules():
    texts = ["horse", "equus", "pony", "58", "58.2", "zebra"]
    out = select(np.array([1, 2, 4, 5]), np.array([0.99, 0.80, 0.75, 0.70]), pos_idx=3, pos_score=1.0,
                 pool_texts=texts, positive="58", cfg=RefilterConfig(ratio=0.90))
    assert out["thr"] == pytest.approx(0.90)
    assert out["ids"] == [2, 5]                     # equus dropped by R5 (0.99), "58.2" by R2
    assert out["drops"]["R5"] == 1 and out["drops"]["R2"] == 1


def test_select_excludes_same_image_and_excluded_ids():
    texts = ["a", "b", "c", "d"]
    out = select(np.array([1, 2, 3]), np.array([0.5, 0.5, 0.5]), pos_idx=0, pos_score=1.0,
                 pool_texts=texts, positive="a", excluded_ids=[1], same_image_ids=[2],
                 cfg=RefilterConfig(ratio=0.90))
    assert out["ids"] == [3]
    assert out["drops"]["excluded"] == 1 and out["drops"]["R4"] == 1


def test_select_keeps_hardest_first_and_caps():
    texts = [f"t{i}" for i in range(30)]
    ids = np.arange(1, 30)
    scores = np.linspace(0.89, 0.1, 29)
    out = select(ids, scores, pos_idx=0, pos_score=1.0, pool_texts=texts, positive="t0",
                 cfg=RefilterConfig(ratio=0.90, keep=5))
    assert out["ids"] == [1, 2, 3, 4, 5]
    assert out["scores"] == sorted(out["scores"], reverse=True)


def test_refilter_dataset_round_trip(tmp_path):
    texts = ["cat", "dog", "kitten", "3", "3.01", "wolf"]
    pool = {"texts": texts, "kind": "answers", "n": len(texts)}
    pj = tmp_path / "pool.json"; pj.write_text(json.dumps(pool))
    np.savez(tmp_path / "topk.npz", record_key=np.array([11, 22], np.int64), pos_idx=np.array([0, 3], np.int64),
             pos_score=np.array([1.0, 1.0], np.float32), pos_rank=np.array([0, 0], np.int64),
             top_ids=np.array([[1, 2, 5], [4, 1, 5]], np.int64),
             top_scores=np.array([[0.8, 0.8, 0.8], [0.8, 0.8, 0.8]], np.float32),
             pool_sha256=np.array("", dtype="<U64"))
    sc = tmp_path / "side.jsonl"
    sc.write_text("\n".join(json.dumps({"record_key": k, "excluded_ids": [], "same_image_ids": []})
                            for k in (11, 22)) + "\n")
    out = tmp_path / "new.jsonl"
    st = refilter_dataset(str(tmp_path / "topk.npz"), str(pj), str(sc), str(out),
                          RefilterConfig(ratio=0.90), dataset_id="t/ds")
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert st["rows"]["entries"] == 2 and st["rows"]["missing_in_old_sidecar"] == 0
    assert rows[0]["neg_texts"] == ["dog", "kitten", "wolf"]   # none is equivalent to "cat"
    assert rows[1]["neg_texts"] == ["dog", "wolf"]             # "3.01" dropped by R2 against "3"
    assert st["drops"]["R2"] == 1
    assert len(rows[0]["top_ids"]) == 3                 # raw top list preserved for future re-filters


def test_repack_reuses_images_and_swaps_negatives(tmp_path):
    """repack keeps the image/question of a pack row and ships a negative from the NEW side-car."""
    from openembed.mining.repack import rebuild
    pool = {"texts": ["cat", "dog", "wolf"], "kind": "answers"}
    pj = tmp_path / "pool.json"; pj.write_text(json.dumps(pool))
    pack = tmp_path / "pack-h0.jsonl"
    pack.write_text("\n".join(json.dumps(r) for r in [
        {"dataset_id": "t/ds", "record_key": 1, "question": "q1", "positive": "cat", "neg_text": "OLD",
         "neg_rank": 0, "neg_score": 0.5, "pos_score": 1.0, "image_b64": "IMG1", "unrelated": "u"},
        {"dataset_id": "t/ds", "record_key": 2, "question": "q2", "positive": "cat", "neg_text": "OLD",
         "neg_rank": 0, "neg_score": 0.5, "pos_score": 1.0, "image_b64": "IMG2", "unrelated": "u"},
        {"dataset_id": "other/ds", "record_key": 3, "question": "q3", "positive": "x", "neg_text": "OLD",
         "neg_rank": 0, "neg_score": 0.5, "pos_score": 1.0, "image_b64": "IMG3", "unrelated": "u"},
    ]) + "\n")
    side = tmp_path / "side.jsonl"
    side.write_text("\n".join(json.dumps(r) for r in [
        {"record_key": 1, "neg_texts": ["dog"], "neg_text_scores": [0.4], "same_image_ids": [1]},
        {"record_key": 2, "neg_texts": [], "neg_text_scores": []},          # cleared by the re-filter
    ]) + "\n")
    out = tmp_path / "new.jsonl"
    st = rebuild([str(pack)], str(side), str(pj), "t/ds", str(out))
    rows = [json.loads(l) for l in out.read_text().splitlines() if l.strip()]
    assert st == {"pack_rows": 2, "no_entry": 0, "no_negatives": 1, "written": 1, "same_neg_as_before": 0}
    assert len(rows) == 1 and rows[0]["record_key"] == 1
    assert rows[0]["image_b64"] == "IMG1" and rows[0]["question"] == "q1"   # image reused
    assert rows[0]["neg_text"] == "dog" and rows[0]["neg_score"] == 0.4     # negative swapped
    assert rows[0]["neg_same_image"] is True                               # flag recomputed from the pool index
    assert rows[0]["unrelated"] == "u"                                     # control candidate preserved
