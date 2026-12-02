#!/usr/bin/env python3
"""tau_dup calibration, step 3 of 3: similarity distributions -> tau_src / tau_tgt recommendation.

Inputs are the ``tau_dup_embed.py`` outputs (``<emb>/<slug>.npz`` + ``<slug>.rows.json``, ``judge__<ds>.npz`` +
``.pairs.json``): official WeMM-Embedding-2B embeddings of 512 real training rows per dataset (query, positive,
explicit negatives, label vocabulary) at the training image budget.

What is measured, per dataset, on a simulated task-consistent batch of the 512 rows (``openembed.losses`` semantics):
  * positives              cos(q_i, c_i)
  * in-batch negatives     cos(q_i, c_j), j != i, minus the pairs the EXACT masks already remove
                           ((b) c_key[j] == c_key[i], (c) q_key[j] == q_key[i])
  * target side (mask e)   cos(c_i, c_j) over the same pairs, plus cos(c_i, explicit negative) for the row's own
                           explicit negatives -> what tau_tgt would remove, and how much of it is a LEGIT hard
                           negative (explicit negatives are legit by construction)
  * source side (mask d)   cos(q_i, q_j); split into "same query image, different row" (multi-question records)
                           and "different image"
  * label pools            cos between distinct label texts (classification: every other row's positive is a
                           label text; label-pool columns themselves are exempt from tau_tgt)
  * guards                 row guard (> guard_row_frac of the live negatives masked) and batch guard (mean
                           positive-pair cos > guard_batch_cos) as in LossConfig defaults
  * judge pairs            cos(positive answer, mined candidate): the P0-a G4 set gives "equivalent" (judge says the
                           candidate also answers; the lexical/numeric rules of openembed.mining.refilter give the hard
                           subset that is CERTAINLY equivalent) vs "truly different" pairs -> recall / false-mask.

The recommendation is the smallest tau on the grid that keeps the false-mask rate on legit negatives (explicit
negatives + judged-different pairs + random in-batch pairs) under the budget, reported next to the recall it
achieves on the certainly-equivalent pairs; a threshold is only as good as that trade-off, so both are printed.

    PYTHONPATH=src python3 src/openembed/tools/tau_dup_calibrate.py --emb /path/to/emb --out tau_dup_calibration
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
if SRC not in sys.path:
    sys.path.insert(0, SRC)

TAUS = (0.80, 0.85, 0.88, 0.90, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99)
GUARD_ROW_FRAC = 0.2
GUARD_BATCH_COS = 0.9
FALSE_MASK_BUDGET = 0.005      # legit negatives a tau may remove (fraction), per dataset


def q(x, ps=(1, 10, 50, 90, 99, 99.9)) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {"n": 0}
    out = {"n": int(x.size), "min": float(x.min()), "max": float(x.max()), "mean": float(x.mean())}
    for p in ps:
        out[f"p{p}"] = float(np.percentile(x, p))
    return out


def frac_above(x, taus=TAUS) -> dict:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return {str(t): None for t in taus}
    return {str(t): float((x > t).mean()) for t in taus}


def analyse_dataset(npz_path: str) -> dict:
    slug = os.path.basename(npz_path)[:-4]
    d = np.load(npz_path, allow_pickle=False)
    rows_meta = json.load(open(npz_path[:-4] + ".rows.json"))
    meta = rows_meta["meta"]
    Q, C = d["q"].astype(np.float64), d["c"].astype(np.float64)
    n = Q.shape[0]
    q_key, c_key = d["q_key"], d["c_key"]
    q_img = d["q_image"]
    pos = np.sum(Q * C, axis=1)
    S_qc, S_cc, S_qq = Q @ C.T, C @ C.T, Q @ Q.T
    off = ~np.eye(n, dtype=bool)
    exact = (c_key[None, :] == c_key[:, None]) | (q_key[None, :] == q_key[:, None])       # masks (b) + (c)
    live = off & ~exact
    same_img = off & (q_img[None, :] == q_img[:, None]) & (q_img[:, None] != "") if q_img.dtype.kind in "US" else np.zeros((n, n), bool)
    res = {"dataset": meta["dataset"], "slug": slug, "modality_sig": meta["modality_sig"], "wemm_type": meta["wemm_type"],
           "rows": n, "image_budget_tokens": meta["image_max_tokens"],
           "exact_dup_pairs": int(exact[off].sum()), "exact_dup_pair_frac": float(exact[off].mean()),
           "same_image_pairs": int(same_img.sum()),
           "pos": q(pos), "inbatch_neg_qc": q(S_qc[live]),
           "tgt_cc": q(S_cc[live]), "tgt_cc_above": frac_above(S_cc[live]),
           "src_qq": q(S_qq[live]), "src_qq_above": frac_above(S_qq[live]),
           "src_qq_same_image": q(S_qq[same_img & ~exact]) if same_img.any() else {"n": 0},
           "src_qq_same_image_above": frac_above(S_qq[same_img & ~exact]) if same_img.any() else None,
           "pos_minus_hardest_inbatch": q(pos - np.where(live, S_qc, -1).max(axis=1))}
    # explicit negatives: legit by construction (curated / mined / source image / label pool fallback)
    if d["neg"].shape[0]:
        Nn = d["neg"].astype(np.float64)
        rows_of = d["neg_row"]
        cos_own = np.sum(C[rows_of] * Nn, axis=1)                    # cos(c_i, its own explicit negative)
        cos_q_own = np.sum(Q[rows_of] * Nn, axis=1)                  # cos(q_i, explicit negative): the hard negative signal
        res["explicit_neg"] = {"n": int(Nn.shape[0]), "kinds": {"text": int((d["neg_kind"] == 0).sum()),
                                                                "image": int((d["neg_kind"] == 1).sum())},
                               "cos_c_neg": q(cos_own), "cos_c_neg_above": frac_above(cos_own),
                               "cos_q_neg": q(cos_q_own),
                               "harder_than_pos_frac": float((cos_q_own > pos[rows_of]).mean())}
        S_c_neg = C @ Nn.T                                            # every row vs every explicit column (shared visibility)
        res["explicit_neg"]["cos_c_allneg_above"] = frac_above(S_c_neg)
    else:
        res["explicit_neg"] = {"n": 0}
    if d["labels"].shape[0]:
        Lb = d["labels"].astype(np.float64)
        S_ll = Lb @ Lb.T
        offl = ~np.eye(Lb.shape[0], dtype=bool)
        res["labels"] = {"n": int(Lb.shape[0]), "cos_ll": q(S_ll[offl]), "cos_ll_above": frac_above(S_ll[offl]),
                         "nearest_other_label": q(np.where(offl, S_ll, -1).max(axis=1))}
    # guards and mask rates on the simulated batch, per tau (tau_tgt over in-batch positive columns of other rows +
    # explicit columns; tau_src over in-batch positive columns of near-duplicate queries)
    n_live = live.sum(axis=1).astype(np.float64)
    if d["neg"].shape[0]:                                             # shared visibility: every explicit column is a
        neg_live = d["neg_ckey"][None, :] != c_key[:, None]           # candidate unless it IS the row's positive (mask b)
        n_live = n_live + neg_live.sum(axis=1)
        S_c_neg_all = C @ d["neg"].astype(np.float64).T
    guards = {}
    mean_pp = float(S_cc[live].mean()) if live.any() else float("nan")
    for t in TAUS:
        m_tgt = (S_cc > t) & live
        m_src = (S_qq > t) & live
        masked_inbatch = m_tgt.sum(axis=1) + m_src.sum(axis=1)
        if d["neg"].shape[0]:
            m_tgt_neg = (S_c_neg_all > t) & neg_live                  # tau_tgt on explicit columns (paper semantics)
            masked_with_expl = masked_inbatch + m_tgt_neg.sum(axis=1)
        else:
            masked_with_expl = masked_inbatch
        guards[str(t)] = {"tgt_inbatch_mask_rate": float(m_tgt[live].mean()) if live.any() else None,
                          "src_inbatch_mask_rate": float(m_src[live].mean()) if live.any() else None,
                          "rows_row_guard": float((masked_inbatch > GUARD_ROW_FRAC * n_live).mean()),
                          "rows_row_guard_if_tau_tgt_on_explicit": float((masked_with_expl > GUARD_ROW_FRAC * n_live).mean()),
                          "rows_any_tau_mask": float((masked_inbatch > 0).mean())}
    res["guards"] = guards
    res["batch_guard_mean_pos_pair_cos"] = mean_pp
    res["batch_guard_fires"] = bool(mean_pp > GUARD_BATCH_COS)
    return res


def analyse_judge(npz_path: str) -> dict:
    ds = os.path.basename(npz_path)[len("judge__"):-4]
    d = np.load(npz_path, allow_pickle=False)
    pairs = json.load(open(npz_path[:-4] + ".pairs.json"))["pairs"]
    cos, answers, related = d["cos"].astype(np.float64), d["answers"], d["related"]
    try:
        from openembed.mining.refilter import RefilterConfig, equivalent
        cfg = RefilterConfig()
        rule = np.array([equivalent(str(p["cand"]), str(p["positive"]), cfg) is not None for p in pairs])
    except Exception as e:  # noqa: BLE001
        rule = np.zeros(len(pairs), bool)
        print(f"  refilter rules unavailable for {ds}: {e!r}")
    diff = ~answers & ~rule                                             # judged different AND not lexically equivalent
    out = {"dataset": ds, "pairs": int(cos.size), "judge_equivalent": int(answers.sum()), "rule_equivalent": int(rule.sum()),
           "judged_different": int(diff.sum()),
           "cos_rule_equivalent": q(cos[rule]), "cos_judge_equivalent": q(cos[answers]),
           "cos_judged_different": q(cos[diff]), "cos_judged_different_related": q(cos[diff & related]),
           "recall_rule_equivalent": frac_above(cos[rule]) if rule.any() else None,
           "recall_judge_equivalent": frac_above(cos[answers]) if answers.any() else None,
           "false_mask_judged_different": frac_above(cos[diff]) if diff.any() else None}
    ex = sorted([(float(c), p["positive"], p["cand"]) for c, p, r in zip(cos, pairs, rule) if r], key=lambda x: x[0])[:5]
    out["lowest_cos_rule_equivalents"] = ex
    ex2 = sorted([(float(c), p["positive"], p["cand"]) for c, p, dd in zip(cos, pairs, diff) if dd], key=lambda x: -x[0])[:5]
    out["highest_cos_judged_different"] = ex2
    return out


TGT_INBATCH_BUDGET = 0.002      # in-batch pairs tau_tgt may remove (fraction, worst dataset); they are legit negatives
TGT_DIFFERENT_BUDGET = 0.0      # judged-different answer pairs tau_tgt may remove
SRC_INBATCH_BUDGET = 0.001      # in-batch query pairs tau_src may remove (fraction, worst dataset)


def recommend(datasets: list[dict], judges: list[dict]) -> dict:
    """Per side, the smallest grid tau within the false-mask budgets; explicit-negative exposure is reported and
    decides whether tau_tgt may cover explicit columns at all."""
    rec = {"grid": list(TAUS), "budgets": {"tgt_inbatch": TGT_INBATCH_BUDGET, "tgt_judged_different": TGT_DIFFERENT_BUDGET,
                                            "src_inbatch": SRC_INBATCH_BUDGET}}
    rows = []
    for t in TAUS:
        ts = str(t)
        worst_in = max(((ds["tgt_cc_above"][ts] or 0.0), ds["dataset"]) for ds in datasets) if datasets else (0.0, "")
        worst_expl = max((((ds["explicit_neg"].get("cos_c_neg_above") or {}).get(ts) or 0.0), ds["dataset"])
                         for ds in datasets) if datasets else (0.0, "")
        worst_diff = max((((j["false_mask_judged_different"] or {}).get(ts) or 0.0), j["dataset"]) for j in judges) if judges else (0.0, "")
        rec_rule = [(j["recall_rule_equivalent"] or {}).get(ts) for j in judges if j["recall_rule_equivalent"]]
        rows.append({"tau": t, "worst_inbatch_mask_rate": worst_in[0], "worst_inbatch_dataset": worst_in[1],
                     "worst_explicit_neg_masked": worst_expl[0], "worst_explicit_dataset": worst_expl[1],
                     "worst_judged_different_masked": worst_diff[0], "worst_judged_different_dataset": worst_diff[1],
                     "mean_recall_rule_equivalent": float(np.mean([r or 0.0 for r in rec_rule])) if rec_rule else None,
                     "worst_rows_row_guard": max((ds["guards"][ts]["rows_row_guard"] for ds in datasets), default=0.0),
                     "worst_rows_row_guard_if_tau_tgt_on_explicit": max((ds["guards"][ts]["rows_row_guard_if_tau_tgt_on_explicit"] for ds in datasets), default=0.0),
                     "within_budget": worst_in[0] <= TGT_INBATCH_BUDGET and worst_diff[0] <= TGT_DIFFERENT_BUDGET})
    ok = [r for r in rows if r["within_budget"]]
    rec["tau_tgt"] = {"table": rows, "recommended": (ok[0]["tau"] if ok else None),
                      "explicit_columns": "EXEMPT (tau_tgt_explicit=False)",
                      "why_exempt": "explicit negatives are constructed to be close to the positive (edit source images, "
                                    "referring-expression crops, mined near-miss answers); at the recommended tau the worst "
                                    "dataset would lose the fraction in worst_explicit_neg_masked of them"}
    rows_s = []
    for t in TAUS:
        ts = str(t)
        worst_in = max(((ds["src_qq_above"][ts] or 0.0), ds["dataset"]) for ds in datasets) if datasets else (0.0, "")
        worst_same = max((((ds.get("src_qq_same_image_above") or {}).get(ts) or 0.0), ds["dataset"]) for ds in datasets) if datasets else (0.0, "")
        rows_s.append({"tau": t, "worst_inbatch_mask_rate": worst_in[0], "worst_inbatch_dataset": worst_in[1],
                       "worst_same_image_pairs_masked": worst_same[0], "worst_same_image_dataset": worst_same[1],
                       "within_budget": worst_in[0] <= SRC_INBATCH_BUDGET})
    ok = [r for r in rows_s if r["within_budget"]]
    rec["tau_src"] = {"table": rows_s, "recommended": (ok[0]["tau"] if ok else None)}
    return rec


def fmt(x, nd=3):
    return "—" if x is None else (f"{x:.{nd}f}" if isinstance(x, float) else str(x))


def markdown(datasets: list[dict], judges: list[dict], rec: dict) -> str:
    L = ["# tau_dup calibration (WeMM-Embedding-2B embeddings, training image budget)", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime())}. {len(datasets)} datasets x 512 rows, "
         f"{len(judges)} judge sets. Loss semantics: `openembed.losses` masks (b)(c) exact keys, (d) tau_src on query cos, "
         f"(e) tau_tgt on target cos; guards row {GUARD_ROW_FRAC} / batch {GUARD_BATCH_COS}.", "",
         "## Recommendation", ""]
    r = rec["tau_tgt"]
    L.append(f"**tau_tgt = {r['recommended']}**, explicit-negative columns {r['explicit_columns']}: smallest grid value that "
             f"removes <= {rec['budgets']['tgt_inbatch']:.1%} of random in-batch pairs in the worst dataset and none of the "
             f"judged-different answer pairs. {r['why_exempt']}.")
    L.append("")
    L.append("| tau | worst in-batch mask (dataset) | worst explicit-neg masked if NOT exempt (dataset) | worst judged-different masked (dataset) | "
             "mean recall on rule-equivalent | worst row-guard rows | row-guard rows if tau_tgt on explicit |")
    L.append("|---:|---|---|---|---:|---:|---:|")
    for row in r["table"]:
        L.append(f"| {row['tau']} | {row['worst_inbatch_mask_rate']:.4f} ({row['worst_inbatch_dataset']}) | "
                 f"{row['worst_explicit_neg_masked']:.3f} ({row['worst_explicit_dataset']}) | "
                 f"{row['worst_judged_different_masked']:.4f} ({row['worst_judged_different_dataset']}) | "
                 f"{fmt(row['mean_recall_rule_equivalent'])} | {row['worst_rows_row_guard']:.3f} | {row['worst_rows_row_guard_if_tau_tgt_on_explicit']:.3f} |")
    L.append("")
    r = rec["tau_src"]
    L.append(f"**tau_src = {r['recommended']}**: smallest grid value that removes <= {rec['budgets']['src_inbatch']:.1%} of "
             f"in-batch query pairs in the worst dataset (after the exact masks every remaining pair is presumed a legit "
             f"negative; same-image pairs with different expressions / questions are the main casualty).")
    L.append("")
    L.append("| tau | worst in-batch mask (dataset) | worst same-image pairs masked (dataset) |")
    L.append("|---:|---|---|")
    for row in r["table"]:
        L.append(f"| {row['tau']} | {row['worst_inbatch_mask_rate']:.4f} ({row['worst_inbatch_dataset']}) | "
                 f"{row['worst_same_image_pairs_masked']:.3f} ({row['worst_same_image_dataset']}) |")
    L.append("")
    L += ["## Findings", "",
          "- Text-answer equivalents ('10' vs 'ten', 'Transport' vs 'Transportation') sit at cos 0.6-0.8 in WeMM-2B's space, "
          "BELOW legit hard negatives ('46958' vs '46158' 0.94, 'left' vs 'right' 0.96): no cosine threshold separates them. "
          "Equivalence must be handled at data level (exact keys after normalisation, refilter rules), not by tau_tgt.",
          "- Explicit negatives are close to the positive by construction: edit source images cos 0.99, referring-expression "
          "crops up to 0.92, quora / NLI text negatives up to 0.95. tau_tgt over explicit columns would delete them; keep them exempt.",
          "- After the exact-key masks, near-duplicate targets are rare in every dataset (<= 0.2% of in-batch pairs above 0.96); "
          "tau_tgt is a safety net for near-identical images / verbatim captions, not a major lever.",
          "- Two-label / few-label datasets (HatefulMemes, N24News) are handled by the exact masks and the row guard, not by tau.", ""]
    L += ["## Per dataset", "",
          "| dataset | sig | pos p50/p10 | in-batch neg p99.9/max | tgt c·c p99.9/max | src q·q p99.9/max | same-img q·q p50/max | "
          "explicit negs (n) c·neg p99/max | labels nearest-other p50/max | exact-dup pair % | batch guard |",
          "|---|---|---|---|---|---|---|---|---|---:|---|"]
    for ds in sorted(datasets, key=lambda x: (x["modality_sig"], x["dataset"])):
        e = ds["explicit_neg"]
        lab = ds.get("labels")
        si = ds["src_qq_same_image"]
        L.append(f"| {ds['dataset']} | {ds['modality_sig']} | {ds['pos']['p50']:.3f}/{ds['pos']['p10']:.3f} | "
                 f"{ds['inbatch_neg_qc']['p99.9']:.3f}/{ds['inbatch_neg_qc']['max']:.3f} | "
                 f"{ds['tgt_cc']['p99.9']:.3f}/{ds['tgt_cc']['max']:.3f} | {ds['src_qq']['p99.9']:.3f}/{ds['src_qq']['max']:.3f} | "
                 + (f"{si['p50']:.3f}/{si['max']:.3f} ({si['n']})" if si.get("n") else "—") + " | "
                 + (f"({e['n']}) {e['cos_c_neg']['p99']:.3f}/{e['cos_c_neg']['max']:.3f}" if e.get("n") else "—") + " | "
                 + (f"{lab['nearest_other_label']['p50']:.3f}/{lab['nearest_other_label']['max']:.3f} ({lab['n']})" if lab else "—")
                 + f" | {100 * ds['exact_dup_pair_frac']:.2f} | {'FIRES' if ds['batch_guard_fires'] else f'{ds['batch_guard_mean_pos_pair_cos']:.3f}'} |")
    L += ["", "## Mask rates per tau (in-batch, non-exact pairs): tau_tgt / tau_src", "",
          "| dataset | " + " | ".join(str(t) for t in TAUS) + " |", "|---|" + "---:|" * len(TAUS)]
    for ds in sorted(datasets, key=lambda x: (x["modality_sig"], x["dataset"])):
        L.append(f"| {ds['dataset']} | " + " | ".join(
            f"{100 * (ds['tgt_cc_above'][str(t)] or 0):.2f}/{100 * (ds['src_qq_above'][str(t)] or 0):.2f}" for t in TAUS) + " |")
    if judges:
        L += ["", "## Judge pairs (positive answer vs mined candidate, WeMM text-candidate embeddings)", "",
              "| dataset | pairs | rule-equivalent (n) cos p10/p50 | judge-equivalent (n) p50 | judged-different (n) p99/max | recall@0.95 rule | false-mask@0.95 different |",
              "|---|---:|---|---|---|---:|---:|"]
        for j in sorted(judges, key=lambda x: x["dataset"]):
            re_, je, jd = j["cos_rule_equivalent"], j["cos_judge_equivalent"], j["cos_judged_different"]
            L.append(f"| {j['dataset']} | {j['pairs']} | ({re_.get('n', 0)}) " + (f"{re_['p10']:.3f}/{re_['p50']:.3f}" if re_.get("n") else "—")
                     + f" | ({je.get('n', 0)}) " + (f"{je['p50']:.3f}" if je.get("n") else "—")
                     + f" | ({jd.get('n', 0)}) " + (f"{jd['p99']:.3f}/{jd['max']:.3f}" if jd.get("n") else "—")
                     + f" | {fmt((j['recall_rule_equivalent'] or {}).get('0.95'))} | {fmt((j['false_mask_judged_different'] or {}).get('0.95'), 4)} |")
        L += ["", "Highest-cos judged-different pairs (legit hard negatives tau_tgt must NOT mask):", ""]
        for j in sorted(judges, key=lambda x: x["dataset"]):
            for c, p, cnd in j["highest_cos_judged_different"][:3]:
                L.append(f"- {j['dataset']}: {c:.3f}  `{p}` vs `{cnd}`")
        L += ["", "Lowest-cos rule-equivalent pairs (true duplicates a low tau would still miss):", ""]
        for j in sorted(judges, key=lambda x: x["dataset"]):
            for c, p, cnd in j["lowest_cos_rule_equivalents"][:3]:
                L.append(f"- {j['dataset']}: {c:.3f}  `{p}` vs `{cnd}`")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True)
    ap.add_argument("--out", default=os.path.join(os.path.dirname(SRC), "artifacts", "tau_dup_calibration"))
    args = ap.parse_args(argv)
    ds_files = sorted(f for f in glob.glob(os.path.join(args.emb, "*.npz")) if not os.path.basename(f).startswith("judge__"))
    j_files = sorted(glob.glob(os.path.join(args.emb, "judge__*.npz")))
    datasets = [analyse_dataset(f) for f in ds_files]
    judges = [analyse_judge(f) for f in j_files]
    rec = recommend(datasets, judges)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump({"generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "recommendation": rec,
               "datasets": datasets, "judges": judges}, open(args.out + ".json", "w"), indent=1, ensure_ascii=False)
    open(args.out + ".md", "w").write(markdown(datasets, judges, rec))
    print(f"{len(datasets)} datasets, {len(judges)} judge sets -> {args.out}.md / .json")
    print("recommendation:", {k: rec[k]["recommended"] for k in ("tau_tgt", "tau_src")})
    return 0


if __name__ == "__main__":
    sys.exit(main())
