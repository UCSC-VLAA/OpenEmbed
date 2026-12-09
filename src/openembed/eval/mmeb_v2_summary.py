#!/usr/bin/env python3
"""Summarize an MMEB-V2 run of the official evaluation code (2026-11-19).

Reads <results>/image/<task>_score.json and <results>/visdoc/<task>_score.json, written by the evaluation code, and
reports the two scores of the paper: Image, the mean Hit@1 over the 36 image tasks, and VisDoc, the mean nDCG@5
(linear gain) over the 24 visual-document tasks, with the category means and every task. With <results>/video/ it also
reports Video, the mean Hit@1 over the 18 video tasks (2026-12-09). The paper does not report it: the models were not
trained on video, so it is a zero-shot score. A task whose predictions do not cover its whole test set
(num_pred != num_data) still counts in the means; it is listed, and the exit status is 1.

It writes <results>/summary.md and <results>/summary.json and, with --model-name, <results>/<name>.json in the format
the MMEB leaderboard takes (its "Submit" tab: the metadata and every task's metrics).

    python -m openembed.eval.mmeb_v2_summary --results OUT [--model-name OpenEmbed-2B --model-size 2.21 \\
        --embedding-dim 2048 --url https://github.com/... --release-date 2026-12-01]
"""
from __future__ import annotations

import argparse
import datetime
import json
import os

IMAGE = {
    "CLS": ["ImageNet-1K", "N24News", "HatefulMemes", "VOC2007", "SUN397", "Place365", "ImageNet-A", "ImageNet-R",
            "ObjectNet", "Country211"],
    "VQA": ["OK-VQA", "A-OKVQA", "DocVQA", "InfographicsVQA", "ChartQA", "Visual7W", "ScienceQA", "VizWiz", "GQA",
            "TextVQA"],
    "RET": ["VisDial", "CIRR", "VisualNews_t2i", "VisualNews_i2t", "MSCOCO_t2i", "MSCOCO_i2t", "NIGHTS", "WebQA",
            "FashionIQ", "Wiki-SS-NQ", "OVEN", "EDIS"],
    "GRD": ["MSCOCO", "RefCOCO", "RefCOCO-Matching", "Visual7W-Pointing"],
}
VISDOC = {
    "ViDoRe-V1": ["ViDoRe_arxivqa", "ViDoRe_docvqa", "ViDoRe_infovqa", "ViDoRe_tabfquad", "ViDoRe_tatdqa",
                  "ViDoRe_shiftproject", "ViDoRe_syntheticDocQA_artificial_intelligence", "ViDoRe_syntheticDocQA_energy",
                  "ViDoRe_syntheticDocQA_government_reports", "ViDoRe_syntheticDocQA_healthcare_industry"],
    "ViDoRe-V2": ["ViDoRe_esg_reports_human_labeled_v2", "ViDoRe_biomedical_lectures_v2_multilingual",
                  "ViDoRe_economics_reports_v2_multilingual", "ViDoRe_esg_reports_v2_multilingual"],
    "VisRAG": ["VisRAG_ArxivQA", "VisRAG_ChartQA", "VisRAG_MP-DocVQA", "VisRAG_SlideVQA", "VisRAG_InfoVQA",
               "VisRAG_PlotQA"],
    "OOD": ["ViDoSeek-page", "ViDoSeek-doc", "MMLongBench-page", "MMLongBench-doc"],
}
# the leaderboard's video tasks and their order (VLM2Vec's report_score_v3.py)
VIDEO = {
    "CLS": ["K700", "SmthSmthV2", "HMDB51", "UCF101", "Breakfast"],
    "QA": ["MVBench", "Video-MME", "NExTQA", "EgoSchema", "ActivityNetQA"],
    "RET": ["DiDeMo", "MSR-VTT", "MSVD", "VATEX", "YouCook2"],
    "MRET": ["QVHighlight", "Charades-STA", "MomentSeeker"],
}
# the evaluation code names two OOD tasks by their YAML keys; the leaderboard lists their corrected versions
LEADERBOARD_NAME = {"ViDoSeek-page": "ViDoSeek-page-fixed", "MMLongBench-page": "MMLongBench-page-fixed"}
RUN_NAME = {v: k for k, v in LEADERBOARD_NAME.items()}
SUITES = {"image": (IMAGE, "hit@1"), "video": (VIDEO, "hit@1"), "visdoc": (VISDOC, "ndcg_linear@5")}


def load(results: str, modality: str) -> dict:
    folder = os.path.join(results, modality)
    out = {}
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            if name.endswith("_score.json"):
                task = name[: -len("_score.json")]
                out[RUN_NAME.get(task, task)] = json.load(open(os.path.join(folder, name)))
    return out


def summarize(results: str) -> dict:
    report = {"results": os.path.abspath(results), "suites": {}}
    for modality, (cats, metric) in SUITES.items():
        scores = load(results, modality)
        if not scores:
            continue
        tasks = [t for ts in cats.values() for t in ts]
        rows = {t: round(100 * scores[t][metric], 2) for t in tasks if t in scores}
        incomplete = [t for t in tasks if t in scores and scores[t].get("num_pred") != scores[t].get("num_data")]
        missing = [t for t in tasks if t not in scores]
        by_cat = {c: round(sum(100 * scores[t][metric] for t in ts) / len(ts), 2)
                  for c, ts in cats.items() if all(t in scores for t in ts)}
        overall = round(sum(100 * scores[t][metric] for t in tasks) / len(tasks), 2) if not missing else None
        report["suites"][modality] = {"metric": metric, "tasks": len(tasks), "scored": len(rows), "overall": overall,
                                      "categories": by_cat, "per_task": rows, "missing": missing,
                                      "incomplete": incomplete}
    return report


def markdown(report: dict) -> str:
    lines = []
    for modality, s in report["suites"].items():
        title = {"image": "Image (36 tasks, Hit@1)", "video": "Video (18 tasks, Hit@1, zero-shot)",
                 "visdoc": "VisDoc (24 tasks, nDCG@5)"}[modality]
        overall = f"{s['overall']:.2f}" if s["overall"] is not None else f"incomplete ({s['scored']} of {s['tasks']} tasks)"
        lines += [f"## {title}: {overall}", "", "| Category | Score |", "|---|---:|"]
        lines += [f"| {c} | {v:.2f} |" for c, v in s["categories"].items()]
        lines += ["", "| Task | Score |", "|---|---:|"] + [f"| {t} | {v:.2f} |" for t, v in s["per_task"].items()]
        if s["missing"]:
            lines += ["", "Missing: " + ", ".join(s["missing"])]
        if s["incomplete"]:
            lines += ["", "Predictions do not cover the test set (num_pred != num_data): " + ", ".join(s["incomplete"])]
        lines.append("")
    return "\n".join(lines)


def leaderboard(results: str, a: argparse.Namespace) -> dict:
    """The scores file the MMEB leaderboard takes; modalities we do not run (audio, text, ...) are left out."""
    metrics = {}
    for modality, (cats, _) in SUITES.items():
        scores = load(results, modality)
        tasks = [t for ts in cats.values() for t in ts]
        if scores:
            metrics[modality] = {LEADERBOARD_NAME.get(t, t): scores[t] for t in tasks if t in scores}
    return {
        "metadata": {"model_name": a.model_name, "model_backbone": a.backbone, "model_size": a.model_size,
                     "embedding_dimension": a.embedding_dim, "max_length_tokens": a.max_length,
                     "model_release_date": a.release_date, "data_source": "Self-Reported", "url": a.url,
                     "contact": a.contact, "report_generated_date": datetime.datetime.now().isoformat()},
        "metrics": metrics,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="the output folder of the run (holds image/, video/, visdoc/)")
    ap.add_argument("--model-name", default=None, help="also write the leaderboard file <results>/<name>.json")
    ap.add_argument("--backbone", default="Qwen3.5")
    ap.add_argument("--model-size", default="", help="billions of parameters, as the leaderboard lists them")
    ap.add_argument("--embedding-dim", type=int, default=None)
    ap.add_argument("--max-length", type=int, default=None)
    ap.add_argument("--release-date", default="")
    ap.add_argument("--url", default="")
    ap.add_argument("--contact", default="")
    a = ap.parse_args()
    report = summarize(a.results)
    if not report["suites"]:
        raise SystemExit(f"no *_score.json under {a.results}/image, {a.results}/video or {a.results}/visdoc")
    json.dump(report, open(os.path.join(a.results, "summary.json"), "w"), indent=1)
    md = markdown(report)
    open(os.path.join(a.results, "summary.md"), "w").write(md)
    print(md)
    if a.model_name:
        out = os.path.join(a.results, f"{a.model_name}.json")
        json.dump(leaderboard(a.results, a), open(out, "w"), indent=4)
        print(f"leaderboard file: {out}")
    bad = any(s["incomplete"] for s in report["suites"].values())
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
