#!/usr/bin/env python3
"""G4 audit for IMAGE candidates (P0-b): a VLM judge decides whether a mined negative image also satisfies the query.

    python -m openembed.mining.judge_images --pack pack-images.jsonl --dataset mmeb/MSCOCO_t2i --out judge.json [--n 500]

Input: ``audit_pack.image_pack`` lines (query text, optional query image for composed retrieval, the positive image,
ONE mined negative image sampled among the first k_train, a known-unrelated control image outside the raw top-100).
Jobs per dataset: ``n`` real pairs (query, mined negative), ``controls`` known-positive pairs (query, its positive ->
the judge must say MATCH) and ``controls`` known-unrelated pairs (query, random image outside the top-100 -> must say
NO MATCH). Two questions per pair, answered in one generation:
  * ``match``    does the candidate image satisfy the query (a false negative if yes)?
  * ``related``  is it about the same subject / scene (an effective hard negative if related but no match)?
Composed retrieval (``it>i``, CIRR) judges the CANDIDATE ALONE against the modification text; the reference is
deliberately NOT in the context. Measured on 40 known-positive + 40 known-unrelated CIRR controls (2026-09-19,
Qwen2.5-VL-7B, real shards):

    reference image + candidate, "is it the reference changed as requested"   25.0% / 0.0%
    reference image + candidate, forced to describe both images first          0.0% / 0.0%
    reference as a CAPTION (two-stage) + candidate                             0.0% / 0.0%
    candidate alone, request read as a description                            70.0% / 2.5%   <- shipped

With the reference in context in ANY form the judge scores "does the candidate match the reference" instead of "does
it satisfy the request": it answered no to a true target while its own REASON said the request was met ("shows two
black and white dogs on dry grass, but they are not sled dogs" for "replace sled dogs with two black and white
dogs"). It also misread the candidate itself with two images in context ("multiple pelicans" for an image it
described alone as "a single pelican"). A judge that says no to everything reports 0% false negatives, so that
setting would have passed any mined negative; the candidate-only prompt is the only informative one.

Gate: controls usable (known-unrelated >= 80%, sensitivity = known-positive >= 50%, >= 3 distinct verdict combos),
false-negative rate <= 8% AFTER dividing by the measured sensitivity, effective-hard rate >= 45%. P0-a's
">= 80% on both controls, raw FN <= 8%" is the special case of this rule when sensitivity is ~1 (its text datasets
measured 0.93-1.00); dividing by it makes the gate stricter, never looser, and is a first-order correction only
(it assumes a mined negative that satisfies the query is as easy to spot as a true positive).
Model: ``Qwen/Qwen2.5-VL-7B-Instruct`` (bf16, one GPU), greedy, max_new_tokens 40; images capped at --max-pixels.
"""
from __future__ import annotations

import argparse
import base64
import collections
import io
import json
import random
import re
import time

PROMPT_T2I = """You are auditing an image retrieval training set.
Query (a description or dialogue that should retrieve an image): "{query}"
Look at the image and answer two questions.
1. MATCH: is this image a correct result for the query, i.e. does it show what the query describes (a different photo of
   the same described content also counts)? Answer yes or no.
2. RELATED: is the image about the same subject or scene type as the query (e.g. same kind of objects or setting), even if
   details differ? Answer yes or no.
Reply exactly in the form: MATCH: yes|no; RELATED: yes|no; REASON: <one short sentence>"""

PROMPT_COMPOSED = """You are auditing an image retrieval training set.
A user searched an image database for: "{query}"
The request was typed while the user was looking at a DIFFERENT photograph that you cannot see, so part of it may be
phrased as a change ("smaller", "more of them", "instead of", "now indoors"); ignore any comparison you cannot check
and judge only what the request asks the returned photograph itself to show.
Answer yes to MATCH when the photograph shows the main thing the request asks for, even if a minor detail differs or
you cannot verify every word; answer no when the main thing is missing or contradicted.
1. MATCH: does this photograph show what the request asks for? Answer yes or no.
2. RELATED: is the photograph about the same subject or scene type as the request, even if it does not show it?
Reply exactly in the form: MATCH: yes|no; RELATED: yes|no; REASON: <one short sentence>"""

SENSITIVITY_FLOOR = 0.50      # below this the known-positive controls are too blunt to correct with

_RE = re.compile(r"MATCH:\s*(yes|no)\W+RELATED:\s*(yes|no)", re.I)


def parse_verdict(text: str):
    m = _RE.search(text or "")
    if not m:
        return None
    return m.group(1).lower() == "yes", m.group(2).lower() == "yes"


def build_jobs(rows: list[dict], n: int, controls: int, rng: random.Random) -> list[dict]:
    rows = [r for r in rows if r.get("neg_image_b64") and r.get("positive_b64")]
    rng.shuffle(rows)
    jobs = [{"kind": "real", "cand_b64": r["neg_image_b64"], "row": r} for r in rows[:n]]
    ctrl = rows[:controls * 2] if len(rows) >= controls * 2 else rows
    for r in ctrl[:controls]:
        jobs.append({"kind": "ctrl_positive", "cand_b64": r["positive_b64"], "row": r})
    for r in ctrl[controls:controls * 2]:
        if r.get("unrelated_b64"):
            jobs.append({"kind": "ctrl_unrelated", "cand_b64": r["unrelated_b64"], "row": r})
    rng.shuffle(jobs)
    return jobs


def summarize(results: list[dict]) -> dict:
    cp = [r for r in results if r["kind"] == "ctrl_positive"]
    cu = [r for r in results if r["kind"] == "ctrl_unrelated"]
    cp_ok = sum(1 for r in cp if r["match"]) / max(1, len(cp))
    cu_ok = sum(1 for r in cu if not r["match"]) / max(1, len(cu))
    real = [r for r in results if r["kind"] == "real"]
    fn = sum(1 for r in real if r["match"])
    hard = sum(1 for r in real if not r["match"] and r["related"])
    weak = sum(1 for r in real if not r["match"] and not r["related"])
    n = max(1, len(real))
    combos = collections.Counter((r["match"], r["related"]) for r in results)
    trust = cu_ok >= 0.80 and cp_ok >= SENSITIVITY_FLOOR and len(combos) >= 3
    fn_corrected = (fn / n) / cp_ok if cp_ok > 0 else 1.0     # the judge misses (1 - cp_ok) of the positives it sees
    out = {"n_real": len(real), "false_negative_rate": fn / n, "false_negative_rate_corrected": fn_corrected,
           "sensitivity": cp_ok, "effective_hard_rate": hard / n, "weak_rate": weak / n,
           "controls": {"known_positive_n": len(cp), "known_positive_ok": cp_ok, "known_unrelated_n": len(cu),
                        "known_unrelated_ok": cu_ok, "distinct_combos": len(combos),
                        "combos": {str(k): v for k, v in combos.items()}, "judge_usable": trust},
           "by_neg_rank": {}, "gate": {"fn_le_8pct": fn_corrected <= 0.08, "hard_ge_45pct": hard / n >= 0.45,
                                       "fn_raw": fn / n, "sensitivity_floor": SENSITIVITY_FLOOR}}
    out["gate"]["PASS"] = bool(trust and out["gate"]["fn_le_8pct"] and out["gate"]["hard_ge_45pct"])
    for rk in sorted({r["neg_rank"] for r in real}):
        rs = [r for r in real if r["neg_rank"] == rk]
        out["by_neg_rank"][str(rk)] = {"n": len(rs), "fn": sum(1 for r in rs if r["match"]) / len(rs),
                                       "hard": sum(1 for r in rs if not r["match"] and r["related"]) / len(rs)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", required=True, help="pack-images.jsonl of one dataset")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--controls", type=int, default=60)
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--max-pixels", type=int, default=768 * 28 * 28)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    rows = [json.loads(ln) for ln in open(args.pack, encoding="utf-8") if ln.strip()]
    rows = [r for r in rows if r["dataset_id"] == args.dataset]
    rng = random.Random(args.seed)
    jobs = build_jobs(rows, args.n, args.controls, rng)
    composed = bool(rows and rows[0].get("query_image_b64"))
    print(f"[judge-img] {args.dataset}: {len(rows)} pack rows -> {len(jobs)} jobs "
          f"({sum(1 for j in jobs if j['kind'] == 'real')} real), composed={composed}", flush=True)
    if args.dry_run:
        return 0
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    proc = AutoProcessor.from_pretrained(args.model, min_pixels=64 * 28 * 28, max_pixels=args.max_pixels)
    proc.tokenizer.padding_side = "left"
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda").eval()
    dec_img = lambda b: Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")  # noqa: E731
    st = collections.Counter()
    results = []
    t0 = time.time()
    for s in range(0, len(jobs), args.batch):
        chunk = jobs[s:s + args.batch]
        texts, images, keep = [], [], []
        for j in chunk:
            r = j["row"]
            try:
                imgs = [dec_img(j["cand_b64"])]        # candidate only, composed or not (see the docstring)
            except Exception:  # noqa: BLE001
                st["image_open_fail"] += 1
                continue
            prompt = (PROMPT_COMPOSED if composed else PROMPT_T2I).format(query=str(r.get("question") or "")[:800])
            content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
            texts.append(proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                                  add_generation_prompt=True))
            images.extend(imgs)
            keep.append(j)
        if not keep:
            continue
        inputs = proc(text=texts, images=images, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=48, do_sample=False)
        dec = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, raw in zip(keep, dec):
            v = parse_verdict(raw)
            if v is None:
                st["parse_fail"] += 1
                if st["parse_fail"] <= 3:
                    print(f"[judge-img] unparsed: {raw[:160]!r}", flush=True)
                continue
            r = j["row"]
            results.append({"kind": j["kind"], "record_key": r["record_key"], "match": v[0], "related": v[1],
                            "neg_rank": r.get("neg_rank", -1), "neg_id": r.get("neg_id"), "neg_score": r.get("neg_score"),
                            "pos_score": r.get("pos_score"), "neg_same_image": r.get("neg_same_image", False),
                            "question": str(r.get("question") or "")[:200], "raw": raw[:200]})
            st["judged"] += 1
        if (s // args.batch) % 10 == 0:
            print(f"[judge-img] {st['judged']}/{len(jobs)} ({time.time() - t0:.0f}s)", flush=True)
    summary = summarize(results)
    summary.update({"dataset_id": args.dataset, "model": args.model, "stats": dict(st), "seconds": round(time.time() - t0, 1),
                    "seed": args.seed, "composed": composed, "candidate_kind": "image"})
    with open(args.out, "w") as fh:
        json.dump({"summary": summary, "results": results}, fh, indent=1)
    c = summary["controls"]
    print(f"\n[judge-img] {args.dataset}: controls known-positive {100 * c['known_positive_ok']:.1f}% (n={c['known_positive_n']}) "
          f"known-unrelated {100 * c['known_unrelated_ok']:.1f}% (n={c['known_unrelated_n']}) combos {c['distinct_combos']}/4 "
          f"-> {'usable' if c['judge_usable'] else 'JUDGE FAILED CONTROLS'}")
    print(f"[judge-img] real n={summary['n_real']}: false-neg {100 * summary['false_negative_rate']:.1f}% raw, "
          f"{100 * summary['false_negative_rate_corrected']:.1f}% corrected for sensitivity {summary['sensitivity']:.2f}; "
          f"hard {100 * summary['effective_hard_rate']:.1f}% weak {100 * summary['weak_rate']:.1f}% -> gate "
          f"{'PASS' if summary['gate']['PASS'] else 'FAIL'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
