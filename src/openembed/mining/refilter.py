#!/usr/bin/env python3
"""Re-filter mined negatives from the stored raw top-100 (CPU only, no teacher re-encode).

The first P0-a pass kept ``s < min(0.95 s_pos, s_pos - 0.01)``. The G4 audit showed that a score
threshold alone cannot remove candidates that are *the same answer written differently*
('horse'/'equus', '10'/'ten', '66%'/'66.6%', 'China'/"China (People's Republic of)"), which is what
the judge counts as a false negative. This module adds exact equivalence rules and a stricter
threshold, and reuses ``topk/<ds>/topk.npz`` + ``pools/<ds>/pool.json``, so no TPU is needed.

Rules (a candidate is DROPPED when any fires):
  R1 lexical equivalence  normalize (case, punctuation, articles, plural, number words, parenthesised
                          qualifiers, unit words) then equal or token-subset either way
  R2 numeric equivalence  both parse as a number (after stripping %, $, commas, "k"/"m" suffixes) and
                          differ by less than ``num_rel_tol`` relative (0 handled exactly)
  R3 list containment     candidate is a bracketed/comma list whose members contain the positive (or
                          the positive's list contains the candidate)
  R4 same-image target    candidate is a target of another question on the same source image
  R5 score threshold      keep only ``s < min(ratio * s_pos, s_pos - margin)``
Kept negatives stay ordered hardest first, capped at ``keep``.

``calibrate`` replays the rules over an already-judged audit sample and reports the false-negative and
effective-hard rates the rules would have produced, so a configuration is chosen without GPU time.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, asdict

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

NUM_WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
             "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
             "thirteen": "13", "fourteen": "14", "fifteen": "15", "twenty": "20", "thirty": "30",
             "forty": "40", "fifty": "50", "hundred": "100", "thousand": "1000", "million": "1000000"}
STOP = {"a", "an", "the", "is", "are", "was", "were", "be", "of", "in", "on", "at", "to", "it", "its",
         "this", "that", "there", "some", "and", "or", "s"}
_ES_STEM = ("s", "x", "z", "ch", "sh")          # boxes -> box, dishes -> dish; shoes -> shoe
UNITS = {"percent", "percentage", "pct", "dollar", "dollars", "usd", "euro", "euros", "year", "years",
          "people", "person", "million", "billion", "thousand"}
_PUNCT = re.compile(r"[^\w%$./\- ]+")
_WS = re.compile(r"\s+")
_NUM = re.compile(r"^[\-+]?[\d,]*\.?\d+$")


def normalize(text: str) -> str:
    """Case/punctuation/article/plural normalization used by R1."""
    t = (text or "").lower().strip()
    t = re.sub(r"\((?:[^()]*)\)", " ", t)          # drop parenthesised qualifiers
    t = _PUNCT.sub(" ", t)
    toks = []
    for tok in _WS.sub(" ", t).split():
        tok = tok.strip(".")                        # sentence-final dot; 12.9 keeps its inner dot
        tok = NUM_WORDS.get(tok, tok)
        if not tok or tok in STOP or tok in UNITS:
            continue
        if len(tok) > 3 and tok.endswith("es") and tok[:-2].endswith(_ES_STEM):
            tok = tok[:-2]                          # boxes -> box, dishes -> dish
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            tok = tok[:-1]                          # shoes -> shoe, scientists -> scientist
        if tok:
            toks.append(tok)
    return " ".join(toks)


def _as_number(text: str):
    """Parse a short answer as a number, handling %, $, thousands separators and k/m/bn suffixes."""
    t = (text or "").strip().lower().replace(",", "").replace("$", "").replace("%", "").strip()
    mult = 1.0
    m = re.match(r"^([\-+]?[\d.]+)\s*(k|m|bn|b|thousand|million|billion)$", t)
    if m:
        t, suf = m.group(1), m.group(2)
        mult = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "bn": 1e9, "b": 1e9, "billion": 1e9}[suf]
    if not _NUM.match(t):
        return None
    try:
        return float(t) * mult
    except ValueError:
        return None


def _list_members(text: str) -> list[str] | None:
    """Members of a bracketed or comma-separated list answer, or None when it is not a list."""
    t = (text or "").strip()
    if t.startswith("[") and t.endswith("]"):
        t = t[1:-1]
    elif "," not in t:
        return None
    parts = [p.strip() for p in t.split(",") if p.strip()]
    return parts if len(parts) > 1 else None


@dataclass(frozen=True)
class RefilterConfig:
    ratio: float = 0.90              # R5: keep s < ratio * s_pos
    margin: float = 0.01             # R5: and s < s_pos - margin
    lexical: bool = True             # R1
    numeric: bool = True             # R2
    num_rel_tol: float = 0.01        # R2 relative tolerance
    lists: bool = True               # R3
    drop_same_image: bool = True     # R4
    keep: int = 20
    k_train: int = 7

    def as_dict(self) -> dict:
        return asdict(self)


def equivalent(cand: str, positive: str, cfg: RefilterConfig) -> str | None:
    """Return the rule id that makes ``cand`` equivalent to ``positive``, or None."""
    if cfg.numeric:
        a, b = _as_number(cand), _as_number(positive)
        if a is not None and b is not None:
            if a == b:
                return "R2"                    # '18%' vs '18', '0' vs '0.0', '$2,000' vs '2,000'
            # Two DIFFERENT integers are different counts ('295' vs '296' — the spot check confirmed
            # the chart shows only one of them). Only a rounding/precision difference, which needs at
            # least one non-integer side ('12.9' vs '12.93', '58' vs '58.2'), counts as the same value.
            if not (a.is_integer() and b.is_integer()):
                denom = max(abs(a), abs(b))
                if denom > 0 and abs(a - b) / denom < cfg.num_rel_tol:
                    return "R2"
            return None            # both numeric and materially different -> a genuine negative
    if cfg.lists:
        for members, other in ((_list_members(cand), positive), (_list_members(positive), cand)):
            if members and any(normalize(m) == normalize(other) for m in members):
                return "R3"
    if cfg.lexical:
        na, nb = normalize(cand), normalize(positive)
        if na and nb:
            if na == nb:
                return "R1"
            sa, sb = set(na.split()), set(nb.split())
            if sa and sb and (sa <= sb or sb <= sa):
                return "R1"
    return None


def select(top_ids, top_scores, *, pos_idx: int, pos_score: float, pool_texts, positive: str,
           excluded_ids=(), same_image_ids=(), cfg: RefilterConfig = RefilterConfig()) -> dict:
    """Apply R1-R5 to one record's raw top-100. Returns the kept ids/scores and per-rule drop counts."""
    thr = min(cfg.ratio * pos_score, pos_score - cfg.margin)
    excl, same_img = set(int(i) for i in excluded_ids), set(int(i) for i in same_image_ids)
    kept_ids, kept_scores, drops = [], [], {"positive": 0, "excluded": 0, "R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    for cid, s in zip(top_ids, top_scores):
        cid, s = int(cid), float(s)
        if cid == int(pos_idx):
            drops["positive"] += 1
            continue
        if cid in excl:
            drops["excluded"] += 1
            continue
        if cfg.drop_same_image and cid in same_img:
            drops["R4"] += 1
            continue
        if not (s < thr):
            drops["R5"] += 1
            continue
        rule = equivalent(pool_texts[cid], positive, cfg)
        if rule is not None:
            drops[rule] += 1
            continue
        kept_ids.append(cid)
        kept_scores.append(s)
        if len(kept_ids) >= cfg.keep:
            break
    return {"ids": kept_ids, "scores": kept_scores, "thr": thr, "drops": drops}


# ---------------------------------------------------------------- calibration on judged samples

def calibrate(judge_path: str, cfg: RefilterConfig) -> dict:
    """Replay the rules over a judge result file: what the rates would be for the pairs that survive.

    Each judged pair is one (record, negative) sample of what training would ship. A pair is removed
    when a rule fires on it; the surviving pairs give the projected false-negative / effective-hard
    rates. ``neg_rank`` is the rank inside the OLD filtered list, so this is an estimate of the rates,
    not of the list length (the real list is rebuilt from the top-100 by ``select``).
    """
    d = json.load(open(judge_path, encoding="utf-8"))
    real = [r for r in d["results"] if r.get("kind") == "real"]
    kept, fired = [], {"R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    for r in real:
        if cfg.drop_same_image and r.get("neg_same_image"):
            fired["R4"] += 1
            continue
        if not (r["neg_score"] < min(cfg.ratio * r["pos_score"], r["pos_score"] - cfg.margin)):
            fired["R5"] += 1
            continue
        rule = equivalent(r["cand"], r["positive"], cfg)
        if rule is not None:
            fired[rule] += 1
            continue
        kept.append(r)
    n = len(kept)
    fn = sum(1 for r in kept if r["answers"])
    hard = sum(1 for r in kept if not r["answers"] and r["related"])
    base = len(real)
    return {"dataset_id": d["summary"]["dataset_id"], "n_judged": base, "n_kept": n,
            "keep_rate": n / base if base else 0.0,
            "false_negative_rate": fn / n if n else 0.0, "effective_hard_rate": hard / n if n else 0.0,
            "weak_rate": (n - fn - hard) / n if n else 0.0, "rules_fired": fired,
            "fn_removed": sum(1 for r in real if r["answers"]) - fn,
            "hard_removed": sum(1 for r in real if not r["answers"] and r["related"]) - hard,
            "config": cfg.as_dict()}


# ---------------------------------------------------------------- full re-filter of a dataset

def refilter_dataset(topk_npz: str, pool_json: str, sidecar_jsonl: str, out_jsonl: str,
                     cfg: RefilterConfig = RefilterConfig(), dataset_id: str = "",
                     old_stats: dict | None = None) -> dict:
    """Rebuild a dataset's side-car from the stored raw top-100. Returns a stats dict.

    ``old_stats`` is the first pass's ``stats.json``; the fields ``openembed.mining.publish`` reads
    (``rows.coverage``, ``rows.dataset_card``, ``pool.sha256``, ``filter.policy``) are carried over so
    the publisher needs no change, with the re-filter's own numbers layered on top.
    """
    import hashlib
    import numpy as np
    z = np.load(topk_npz, allow_pickle=True)
    pool = json.load(open(pool_json, encoding="utf-8"))
    texts = pool["texts"]
    if pool.get("sha256") and str(z["pool_sha256"]) != pool["sha256"]:
        raise ValueError(f"{dataset_id}: topk pool sha256 != pool.json sha256")
    old = {}
    with open(sidecar_jsonl, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                o = json.loads(line)
                old[int(o["record_key"])] = o
    keys, pos_idx, pos_score = z["record_key"], z["pos_idx"], z["pos_score"]
    top_ids, top_scores, pos_rank = z["top_ids"], z["top_scores"], z["pos_rank"]
    drops_total = {"positive": 0, "excluded": 0, "R1": 0, "R2": 0, "R3": 0, "R4": 0, "R5": 0}
    n_neg, lt_k, zero, written, missing_old = [], 0, 0, 0, 0
    with open(out_jsonl, "w", encoding="utf-8") as out:
        for i in range(len(keys)):
            rk = int(keys[i])
            o = old.get(rk)
            if o is None:
                missing_old += 1
                continue
            sel = select(top_ids[i], top_scores[i], pos_idx=int(pos_idx[i]), pos_score=float(pos_score[i]),
                         pool_texts=texts, positive=texts[int(pos_idx[i])],
                         excluded_ids=o.get("excluded_ids", ()), same_image_ids=o.get("same_image_ids", ()), cfg=cfg)
            for k, v in sel["drops"].items():
                drops_total[k] += v
            n = len(sel["ids"])
            n_neg.append(n)
            lt_k += n < cfg.k_train
            zero += n == 0
            out.write(json.dumps({
                "record_key": rk, "pos_idx": int(pos_idx[i]), "pos_score": float(pos_score[i]),
                "pos_rank": int(pos_rank[i]), "thr": sel["thr"],
                "top_ids": [int(x) for x in top_ids[i]], "top_scores": [float(x) for x in top_scores[i]],
                "neg_texts": [texts[c] for c in sel["ids"]], "neg_text_scores": sel["scores"],
                "excluded_ids": [int(x) for x in o.get("excluded_ids", ())],
                "same_image_ids": [int(x) for x in o.get("same_image_ids", ())],
            }, ensure_ascii=False) + "\n")
            written += 1
    import statistics
    blob = open(out_jsonl, "rb").read()
    o = old_stats or {}
    policy = (f"refilter v1 over the stored top-100: R1 lexical equivalence, R2 numeric equivalence "
              f"(rel tol {cfg.num_rel_tol}, two different integers are NOT equivalent), R3 list containment, "
              f"R4 drop same-image targets, R5 s < min({cfg.ratio} s_pos, s_pos - {cfg.margin}); "
              f"keep <= {cfg.keep} hardest first, k_train {cfg.k_train}")
    stats = {
        "dataset_id": dataset_id or o.get("dataset_id", ""),
        "refilter": cfg.as_dict(),
        "rows": {**o.get("rows", {}), "entries": written, "missing_in_old_sidecar": missing_old,
                 "source_rows": int(len(keys))},
        "negatives": {**o.get("negatives", {}), "mean": statistics.fmean(n_neg) if n_neg else 0.0,
                      "rows_with_lt_k": lt_k, "rows_with_zero": zero, "k_train": cfg.k_train},
        "drops": drops_total,
        "pool": {**o.get("pool", {}), "size": len(texts), "kind": pool.get("kind"),
                 "sha256": pool.get("sha256", o.get("pool", {}).get("sha256", ""))},
        "filter": {**o.get("filter", {}), "policy": policy,
                   "previous_policy": o.get("filter", {}).get("policy", "")},
        "sidecar": {"rows": written, "bytes": len(blob), "sha256": hashlib.sha256(blob).hexdigest()},
        "previous": {"negatives_mean": o.get("negatives", {}).get("mean"),
                     "rows_with_lt7": o.get("negatives", {}).get("rows_with_lt7"),
                     "sidecar_sha256": o.get("sidecar", {}).get("sha256")},
    }
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="calibrate the re-filter rules on judged audit samples")
    ap.add_argument("--judge", nargs="+", required=True, help="judge_<ds>.json files or globs")
    ap.add_argument("--ratio", type=float, nargs="+", default=[0.95, 0.90, 0.85])
    ap.add_argument("--no-same-image-drop", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    import glob as _glob
    files = sorted(f for g in args.judge for f in _glob.glob(g))
    out = []
    for ratio in args.ratio:
        cfg = RefilterConfig(ratio=ratio, drop_same_image=not args.no_same_image_drop)
        for f in files:
            out.append(calibrate(f, cfg))
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    for row in out:
        g = "PASS" if row["false_negative_rate"] <= 0.08 and row["effective_hard_rate"] >= 0.45 else "fail"
        print(f"{row['dataset_id']:<24} ratio {row['config']['ratio']:.2f} keep {row['keep_rate']:.2f} "
              f"FN {100 * row['false_negative_rate']:5.1f}% hard {100 * row['effective_hard_rate']:5.1f}% {g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
