#!/usr/bin/env python3
"""G4 audit judge for text-candidate mining (GPU host): the ``stage0/v3_judge_negs.py`` protocol on
(image + question, candidate answer/label) pairs.

    python -m openembed.mining.judge --packs audit/<ds>/pack-h*.jsonl --dataset mmeb/OK-VQA --out audit/<ds>/judge.json \\
        --model /path/to/Qwen2.5-VL-7B-Instruct [--n 500 --controls 60 --batch 8]

Two binary questions per pair, never one numeric scale (the v3 lesson: a judge that collapses to one
value passes every downstream metric while being wrong):

    answers : would a person accept the candidate as a CORRECT answer to the question about the image?
    related : is the candidate the right KIND of answer for this question/image (a plausible hard
              negative) even though it is wrong?

    answers=yes             -> FALSE NEGATIVE (would have to be dropped)
    answers=no, related=yes -> effective hard negative          <- the gate's number
    answers=no, related=no  -> weak negative

Known-answer controls are injected and the channel rates are reported only if the judge gets them right
(>= 80% each): KNOWN-POSITIVE = the record's own positive (must say answers=yes); KNOWN-UNRELATED = a
random pool candidate outside the raw top-100 (must say related=no). Gate (plan): false negatives <= 8%
AND effective-hard >= 45% of the judged mined negatives.
"""
from __future__ import annotations

import argparse
import base64
import collections
import glob
import io
import json
import random
import re
import sys
import time

# Per-dataset framing of the query for the judge (the teacher saw the registry instruction; the judge
# needs a natural-language question). VQA twins carry their own question in the record.
CLS_QUESTION = {
    "mmeb/ImageNet-1K": "What is the main object shown in this image? (candidate = an ImageNet class name)",
    "mmeb/SUN397": "What kind of scene or place is shown in this image? (candidate = a scene category)",
    "mmeb/VOC2007": "Which object category is present in this image? (candidate = an object category)",
    "mmeb/N24News": "Which news section does this image with its caption belong to? (candidate = a news section)",
    "mmeb/HatefulMemes": "Is this meme hateful? (candidate = Yes or No)",
    "cls/places365": "What kind of scene or place is shown in this image? (candidate = a scene category)",
}

# v2 (no reference shown): "answers" judged on the candidate's own merits -> the stricter false-negative estimate
# (no anchoring on the dataset's answer: multi-label images / multi-answer questions are caught). "related" was
# judged "no" for nearly every wrong label with this wording (VOC2007: 0% hard), so v3 shows the reference.
PROMPT_V2 = """You are auditing candidate answers for a visual question.

QUESTION about the image: "{question}"
CANDIDATE answer: "{cand}"

Answer two separate questions.

1. "answers": would a careful person accept the CANDIDATE as a CORRECT answer to the QUESTION for this image? \
Answer "yes" only if it is genuinely correct (an equivalent wording of the right answer counts as correct).
2. "related": even if the CANDIDATE is wrong, is it related to the correct answer or to the image, i.e. the \
kind of mistake a model could make? Related means: the same type of answer AND similar in meaning, category \
or appearance (a similar object, a nearby number, a similar color, a scene or topic of the same family, \
something that is visible or plausible in this image). Answer "no" only if the CANDIDATE is clearly \
unrelated to both the correct answer and the image.

Reply with only this JSON, nothing else:
{{"answers": "yes" or "no", "related": "yes" or "no"}}"""

# v3 (reference shown with a caveat): reliable "related" (near-miss vs the reference) and equivalence-aware "answers";
# anchoring on the reference under-detects false negatives that are correct for another reason (multi-label images).
PROMPT = """You are auditing candidate answers for a visual question.

QUESTION about the image: "{question}"
REFERENCE answer from the dataset: "{positive}" (correct; other wordings or other correct answers may exist)
CANDIDATE answer: "{cand}"

Answer two separate questions.

1. "answers": is the CANDIDATE also a CORRECT answer to the QUESTION for this image, either because it means \
the same as the REFERENCE (another wording, spelling or format) or because it is correct on its own when you \
look at the image? Answer "yes" only if it is genuinely correct.
2. "related": ignoring whether it is correct, is the CANDIDATE the same kind of answer as the REFERENCE, so that \
the two could be confused: the same category at a fine level (two bird species, two US states, two materials, \
two dog breeds, two numbers or dates, two colors, two scene types, two news topics, two sentences making \
different claims about the same thing)? Answer "yes" for such near misses. Answer "no" only if the CANDIDATE \
is a different kind of thing (a bird vs a state, a color vs a number, an animal vs a vehicle, a person vs a \
plant) or does not fit the question at all.

Reply with only this JSON, nothing else:
{{"answers": "yes" or "no", "related": "yes" or "no"}}"""


# "related" is judged in a SEPARATE text-only call: inside the two-question image prompt the model answered
# "no" for nearly every wrong candidate whatever the wording (v2/v3/v4 calibration on ScienceQA/VOC/OK-VQA:
# 'Oklahoma' vs 'Texas', 'car' vs 'motorbike', 'attract' vs 'repel' all "unrelated"), i.e. the channel collapsed.
# Naming both types first, without the correctness question in the same prompt, keeps it discriminative.
PROMPT_RELATED = """Two short answers to the same question are compared.

QUESTION: "{question}"
ANSWER A (the correct one): "{positive}"
ANSWER B (a wrong one): "{cand}"

Would a student who knows the topic consider ANSWER B a plausible near miss of ANSWER A, i.e. the same kind of \
thing at a fine level (two bird species, two US states, two materials, two dog breeds, two numbers or dates, two \
colors, two scene or place types, two news topics, two opposite or alternative claims about the same subject, two \
ways of doing the same activity)? Or is ANSWER B a different kind of thing (a bird vs a state, a color vs a number, \
an animal vs a vehicle, a person vs a plant) or nonsense for this question?

Reply with only this JSON, nothing else:
{{"type_of_A": "<a few words>", "type_of_B": "<a few words>", "related": "yes" or "no"}}"""


def parse_related(text):
    t = (text or "").strip()
    m = re.search(r"\{[^{}]*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            r = str(d.get("related", "")).strip().lower()
            if r in ("yes", "no"):
                return r == "yes", str(d.get("type_of_A", ""))[:60], str(d.get("type_of_B", ""))[:60]
        except Exception:  # noqa: BLE001
            pass
    r = re.search(r"related\W+(yes|no)", t, re.I)
    if r:
        return r.group(1).lower() == "yes", "", ""
    return None


def judge_related_text_only(proc, model, jobs, batch: int = 16):
    """Text-only pass over ``jobs`` -> list of (related, type_a, type_b) | None, aligned with ``jobs``."""
    import torch
    out = [None] * len(jobs)
    for s in range(0, len(jobs), batch):
        chunk = jobs[s:s + batch]
        texts = []
        for j in chunk:
            msg = [{"role": "user", "content": [{"type": "text", "text": PROMPT_RELATED.format(
                question=question_for(j["row"])[:600], positive=str(j["row"]["positive"])[:300], cand=str(j["cand"])[:300])}]}]
            texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
        inputs = proc(text=texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        dec = proc.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, raw in enumerate(dec):
            out[s + i] = parse_related(raw)
    return out


def parse_verdict(text):
    t = (text or "").strip()
    m = re.search(r"\{[^{}]*\}", t, re.S)
    if m:
        try:
            d = json.loads(m.group(0))
            a = str(d.get("answers", "")).strip().lower()
            r = str(d.get("related", "")).strip().lower()
            if a in ("yes", "no") and r in ("yes", "no"):
                return a == "yes", r == "yes"
        except Exception:  # noqa: BLE001
            pass
    a = re.search(r"answers\W+(yes|no)", t, re.I)
    r = re.search(r"related\W+(yes|no)", t, re.I)
    if a and r:
        return a.group(1).lower() == "yes", r.group(1).lower() == "yes"
    return None


def question_for(row: dict) -> str:
    ds = row["dataset_id"]
    if ds in CLS_QUESTION:
        q = CLS_QUESTION[ds]
        if ds == "mmeb/N24News" and row.get("question"):
            q += f' Caption: "{row["question"][:300]}"'
        return q
    return row.get("question") or "What is shown in the image?"


def build_jobs(rows: list[dict], n: int, controls: int, rng: random.Random, foreign: list[str] | None = None) -> list[dict]:
    """``foreign``: positives of OTHER datasets used as the known-unrelated control candidates (a random in-pool
    candidate is not "unrelated" when the pool is one type, e.g. numbers in ChartQA)."""
    rows = [r for r in rows if r.get("neg_text")]
    rng.shuffle(rows)
    real = rows[:n]
    jobs = [{"kind": "real", "cand": r["neg_text"], "row": r} for r in real]
    ctrl = rows[:controls * 2] if len(rows) >= controls * 2 else rows
    for r in ctrl[:controls]:
        jobs.append({"kind": "ctrl_positive", "cand": r["positive"], "row": r})
    for r in ctrl[controls:controls * 2]:
        if foreign:
            jobs.append({"kind": "ctrl_unrelated", "cand": rng.choice(foreign), "row": r})
        elif r.get("unrelated"):
            jobs.append({"kind": "ctrl_unrelated", "cand": r["unrelated"], "row": r})
    rng.shuffle(jobs)
    return jobs


def summarize(results: list[dict]) -> dict:
    cp = [r for r in results if r["kind"] == "ctrl_positive"]
    cu = [r for r in results if r["kind"] == "ctrl_unrelated"]
    cp_ok = sum(1 for r in cp if r["answers"]) / max(1, len(cp))
    cu_ok = sum(1 for r in cu if not r["related"]) / max(1, len(cu))
    real = [r for r in results if r["kind"] == "real"]
    fn = sum(1 for r in real if r["answers"])
    hard = sum(1 for r in real if not r["answers"] and r["related"])
    weak = sum(1 for r in real if not r["answers"] and not r["related"])
    n = max(1, len(real))
    combos = collections.Counter((r["answers"], r["related"]) for r in results)
    trust = cp_ok >= 0.80 and cu_ok >= 0.80 and len(combos) >= 3
    same_img = [r for r in real if r.get("neg_same_image")]
    out = {"n_real": len(real), "false_negative_rate": fn / n, "effective_hard_rate": hard / n, "weak_rate": weak / n,
           "controls": {"known_positive_n": len(cp), "known_positive_ok": cp_ok, "known_unrelated_n": len(cu),
                        "known_unrelated_ok": cu_ok, "distinct_combos": len(combos), "combos": {str(k): v for k, v in combos.items()},
                        "judge_usable": trust},
           "by_neg_rank": {}, "same_image_negatives": {"n": len(same_img),
                                                        "false_negative_rate": (sum(1 for r in same_img if r["answers"]) / len(same_img)) if same_img else None},
           "gate": {"fn_le_8pct": fn / n <= 0.08, "hard_ge_45pct": hard / n >= 0.45}}
    out["gate"]["PASS"] = bool(trust and out["gate"]["fn_le_8pct"] and out["gate"]["hard_ge_45pct"])
    for rk in sorted({r["neg_rank"] for r in real}):
        rs = [r for r in real if r["neg_rank"] == rk]
        out["by_neg_rank"][str(rk)] = {"n": len(rs), "fn": sum(1 for r in rs if r["answers"]) / len(rs),
                                       "hard": sum(1 for r in rs if not r["answers"] and r["related"]) / len(rs)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", nargs="+", required=True, help="pack jsonl files or globs")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--controls", type=int, default=60)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--max-pixels", type=int, default=1024 * 28 * 28)
    ap.add_argument("--prompt", choices=["v2", "v3"], default="v3", help="v3 shows the reference answer; v2 does not")
    ap.add_argument("--foreign-packs", nargs="*", default=[],
                    help="pack globs of OTHER datasets: their positives become the known-unrelated control candidates")
    ap.add_argument("--dry-run", action="store_true", help="build the jobs, no model")
    args = ap.parse_args(argv)
    prompt = PROMPT if args.prompt == "v3" else PROMPT_V2

    def read_packs(globs, dataset=None, field=None):
        out = []
        for f in sorted(f for p in globs for f in glob.glob(p)):
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    if dataset is not None and r["dataset_id"] != dataset:
                        continue
                    if dataset is None and r["dataset_id"] == args.dataset:
                        continue
                    out.append(r[field] if field else r)
        return out

    rows = read_packs(args.packs, dataset=args.dataset)
    foreign = sorted({str(p) for p in read_packs(args.foreign_packs, field="positive") if str(p).strip()}) if args.foreign_packs else None
    rng = random.Random(args.seed)
    jobs = build_jobs(rows, args.n, args.controls, rng, foreign=foreign)
    if foreign:
        print(f"[judge] known-unrelated controls drawn from {len(foreign)} foreign positives", flush=True)
    files = sorted(f for g in args.packs for f in glob.glob(g))
    print(f"[judge] {args.dataset}: {len(rows)} pack rows from {len(files)} files -> {len(jobs)} jobs "
          f"({sum(1 for j in jobs if j['kind'] == 'real')} real)", flush=True)
    if args.dry_run:
        return 0

    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(args.model, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    st = collections.Counter()
    results = []
    t0 = time.time()
    rel = judge_related_text_only(proc, model, jobs, batch=max(8, 2 * args.batch))
    st["related_parse_fail"] = sum(1 for r in rel if r is None)
    print(f"[judge] text-only related pass: {len(jobs)} pairs in {time.time() - t0:.0f}s, "
          f"yes-rate {sum(1 for r in rel if r and r[0]) / max(1, len(rel)):.3f}, parse fails {st['related_parse_fail']}", flush=True)
    for j, r in zip(jobs, rel):
        j["related_text"] = r
    for s in range(0, len(jobs), args.batch):
        chunk = jobs[s:s + args.batch]
        texts, images, keep = [], [], []
        for j in chunk:
            try:
                im = Image.open(io.BytesIO(base64.b64decode(j["row"]["image_b64"]))).convert("RGB")
            except Exception:  # noqa: BLE001
                st["image_open_fail"] += 1
                continue
            msg = [{"role": "user", "content": [{"type": "image"},
                                                {"type": "text", "text": prompt.format(question=question_for(j["row"])[:600],
                                                                                       positive=str(j["row"]["positive"])[:300],
                                                                                       cand=str(j["cand"])[:300])}]}]
            texts.append(proc.apply_chat_template(msg, tokenize=False, add_generation_prompt=True))
            images.append(im)
            keep.append(j)
        if not keep:
            continue
        inputs = proc(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=40, do_sample=False)
        dec = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, raw in zip(keep, dec):
            v = parse_verdict(raw)
            if v is None:
                st["parse_fail"] += 1
                if st["parse_fail"] <= 3:
                    print(f"[judge] unparsed: {raw[:160]!r}", flush=True)
                continue
            answers, related_img = v
            rt = j.get("related_text")
            if rt is None:
                st["related_missing"] += 1
                continue
            related = rt[0]
            r = j["row"]
            results.append({"kind": j["kind"], "record_key": r["record_key"], "cand": j["cand"], "answers": answers,
                            "related": related, "related_img_prompt": related_img, "type_a": rt[1], "type_b": rt[2],
                            "neg_rank": r.get("neg_rank", -1), "neg_score": r.get("neg_score"),
                            "pos_score": r.get("pos_score"), "neg_same_image": r.get("neg_same_image", False),
                            "question": question_for(r)[:200], "positive": r["positive"]})
            st["judged"] += 1
        if (s // args.batch) % 10 == 0:
            print(f"[judge] {st['judged']}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    summary = summarize(results)
    summary.update({"dataset_id": args.dataset, "model": args.model, "stats": dict(st), "seconds": round(time.time() - t0, 1),
                    "seed": args.seed, "prompt": args.prompt})
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "results": results}, fh, indent=1)
    c = summary["controls"]
    print(f"\n[judge] {args.dataset}: controls known-positive {100 * c['known_positive_ok']:.1f}% (n={c['known_positive_n']}) "
          f"known-unrelated {100 * c['known_unrelated_ok']:.1f}% (n={c['known_unrelated_n']}) combos {c['distinct_combos']}/4 "
          f"-> {'usable' if c['judge_usable'] else 'JUDGE FAILED CONTROLS'}")
    print(f"[judge] real n={summary['n_real']}: false-neg {100 * summary['false_negative_rate']:.1f}% "
          f"hard {100 * summary['effective_hard_rate']:.1f}% weak {100 * summary['weak_rate']:.1f}% -> gate "
          f"{'PASS' if summary['gate']['PASS'] else 'FAIL'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
