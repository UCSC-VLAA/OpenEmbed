"""Middle-policy verdicts (openembed.contamination.exact_items.row_verdict) on hand-built eval rows."""
import collections
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from openembed.contamination import exact_items as X  # noqa: E402
from openembed.contamination import hashing as H  # noqa: E402
from openembed import records as R  # noqa: E402


class FakeEval:
    def __init__(self, rows):
        self.rows, self.by_qimg, self.by_pimg = [], collections.defaultdict(list), collections.defaultdict(list)
        self.by_qtext, self.by_ptext = collections.defaultdict(list), collections.defaultdict(list)
        for task, parser, qi, qt, pi, pt in rows:
            e = {"id": len(self.rows), "task": task, "parser": parser, "qi": qi, "pi": pi,
                 "qt": H.normalize_match_text(qt), "pt": H.normalize_match_text(pt),
                 "pt_ans": R.answer_norm_text(pt) if pt else "", "qt_raw": qt, "pt_raw": pt}
            self.rows.append(e)
            for k, m in ((qi, self.by_qimg), (pi, self.by_pimg), (e["qt"], self.by_qtext), (e["pt"], self.by_ptext)):
                if k:
                    m[k].append(e["id"])


def rec(sig, qt="", tt="", qi=b"", ti=b""):
    return SimpleNamespace(modality_sig=sig, query_text=qt, target_text=tt, query_image=qi, target_image=ti)


EV = FakeEval([
    ("GQA", "image_qa", "gqa/1.jpg", "What color is the bus?", "", "red"),
    ("VisualNews_i2t", "image_i2t", "vn/7.jpg", "", "", "james stewart in the 1939 film mr smith goes to washington"),
    ("WebQA", "image_t2i", "", "What is etched on the entrance of Lane Hall?", "webqa/3.jpg", "lane hall of bates college"),
    ("Wiki-SS-NQ", "image_t2i", "", "who wrote the song hotel california and what does it mean", "wiki/9.png", ""),
    ("MSCOCO_t2i", "image_t2i", "", "A man riding a wave on top of a surfboard in the ocean near the shore at sunset",
     "coco/5.jpg", ""),
])


def test_same_image_question_answer_is_exact():
    v = X.row_verdict(rec("it>t", "what color is the bus", "Red", qi=b"x"), EV, {"q": {"gqa/1.jpg"}, "t": set()})
    assert v[:2] == (True, "same_query_and_answer")


def test_same_image_other_question_is_released():
    v = X.row_verdict(rec("it>t", "how many wheels are there", "4", qi=b"x"), EV, {"q": {"gqa/1.jpg"}, "t": set()})
    assert v[0] is False


def test_same_question_other_answer_is_released():
    v = X.row_verdict(rec("it>t", "what color is the bus", "blue", qi=b"x"), EV, {"q": {"gqa/1.jpg"}, "t": set()})
    assert v[0] is False


def test_answer_image_with_other_question_is_released():
    v = X.row_verdict(rec("t>it", "how many columns does lane hall have", "lane hall of bates college", ti=b"x"),
                      EV, {"q": set(), "t": {"webqa/3.jpg"}})
    assert v[0] is False


def test_text_query_with_page_answer_counts_as_same_answer():
    v = X.row_verdict(rec("t>t", "who wrote the song hotel california and what does it mean", "Hotel California is"),
                      EV, {"q": set(), "t": set()})
    assert v[:2] == (True, "same_query_and_answer")


def test_near_exact_query_counts_through_alts():
    near = "who wrote the song hotel california and what does it means"
    alt = EV.rows[3]["qt"]
    assert X.row_verdict(rec("t>t", near, "passage"), EV, {"q": set(), "t": set()})[0] is False
    v = X.row_verdict(rec("t>t", near, "passage"), EV, {"q": set(), "t": set()}, q_alts={alt})
    assert v[:2] == (True, "same_query_and_answer")


def test_caption_pair_same_image_reworded_caption_is_exact():
    r = rec("i>t", tt="james stewart is shown in a scene from the 1939 film mr smith goes to washington", qi=b"x")
    v = X.row_verdict(r, EV, {"q": {"vn/7.jpg"}, "t": set()})
    assert v[:2] == (True, "caption_pair_same_image")


def test_caption_pair_rule_needs_a_caption_record():
    r = rec("it>t", "what film is this", "mr smith goes to washington", qi=b"x")       # VQA on a news photo
    assert X.row_verdict(r, EV, {"q": {"vn/7.jpg"}, "t": set()})[0] is False


def test_caption_pair_long_caption_without_image_match_is_exact():
    cap = "A man riding a wave on top of a surfboard in the ocean near the shore at sunset"
    v = X.row_verdict(rec("t>i", cap, ti=b"x"), EV, {"q": set(), "t": set()})          # recropped photo
    assert v[:2] == (True, "caption_pair_same_caption")


def test_no_shared_query_or_answer():
    v = X.row_verdict(rec("t>t", "an unrelated question about cooking pasta", "boil water"), EV, {"q": set(), "t": set()})
    assert v == (False, "no_eval_row_shares_query_or_answer", -1)
