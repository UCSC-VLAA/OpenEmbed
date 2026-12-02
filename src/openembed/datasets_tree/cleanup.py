"""Legacy cleanup PROPOSAL (no deletes): directories superseded by the canonical tree or unused, with sizes,
what still references them, and a safety note -> a markdown report.

    PYTHONPATH=src OPENEMBED_GCS_CLIENT=1 python3 -m openembed.datasets_tree.cleanup --out datasets_legacy_cleanup.md

References are searched in (1) the live registry sources, (2) the repository (scripts/, configs/, src/, stage0/,
conversion/, experiments/, tests/), and (3) every training
manifest on GCS (``OpenEmbed-Stage2-Data/*_manifest*.txt``, ``stage0/_manifests/*``).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import time

from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L

B = L.B
S2 = f"{B}/OpenEmbed-Stage2-Data"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
CODE_DIRS = ("scripts", "configs", "src", "stage0", "conversion", "experiments", "tests")
MANIFEST_GLOBS = (f"{S2}/*_manifest*.txt", f"{B}/stage0/_manifests/*")

# (group, path relative to $B, why it is a candidate)
CANDIDATES = [
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/mmeb_train_tfrecords_hn",
     "14 MMEB-train dirs -> datasets/{image_text,classification,qa}/mmeb/*"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/mmeb_train_tfrecords",
     "B1: MSCOCO_t2i / VisualNews_t2i rewritten; WebQA rebuilt from the MMEB-train download (M1); other dirs unused"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/mmeb_extra_tfrecords", "GQA/TextVQA/ScienceQA"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/mmeb_train_cand_tfrecords", "CIRR/NIGHTS/MSCOCO_grd"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/text_retrieval_tfrecords", "msmarco-passage"),
    ("superseded by rewritten tree datasets", "stage0/v3/text_retrieval_msmarco", "text/msmarco_v21"),
    ("superseded by rewritten tree datasets", "stage0/v3/text_retrieval_topup", "text/hotpotqa + text/gooaq"),
    ("superseded by rewritten tree datasets", "stage0/v3/text_retrieval_topup2", "text/paq"),
    ("superseded by rewritten tree datasets", "data/text_pairs_data", "nq / all-nli / quora-duplicates (gooaq dir unused)"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_vqav2", "ext/cauldron_vqav2"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_dvqa", "ext/cauldron_dvqa"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/vqa_tfrecords/cauldron_st_vqa", "ext/cauldron_st_vqa"),
    ("superseded by rewritten tree datasets", "OpenEmbed-Stage2-Data/vqa_tfrecords_v8/lov_tqa", "ext/lov_tqa"),
    ("superseded by rewritten tree datasets", "data/docmatix_data", "ext/docmatix + doc/docvqa_q2page"),
    ("superseded by rewritten tree datasets", "data/colpali_data", "doc/colpali_train (part-00003 truncated)"),
    ("superseded by rewritten tree datasets", "stage0/v3/document", "doc/docbank_spans"),
    ("superseded by rewritten tree datasets", "stage0/topup/docbank_pages", "doc/docbank_pages"),
    ("superseded by rewritten tree datasets", "stage0/v3/classify_places365", "cls/places365"),
    ("superseded by relocated tree datasets", "v2data/m2/refexp_crop", "byte-identical copy in datasets/grounding/grd/"),
    ("superseded by relocated tree datasets", "v2data/m2/oi_crop", "byte-identical copy in datasets/grounding/grd/"),
    ("superseded by relocated tree datasets", "v2data/m2/refexp_matching", "byte-identical copy in datasets/grounding/grd/"),
    ("tree build inputs (staging)", "v2data/m1/WebQA", "RecordV2 staging of mmeb/WebQA (tree build input)"),
    ("tree build inputs (staging)", "v2data/m5/fever", "RecordV2 staging of text/fever (tree build input)"),
    ("tree build inputs (staging)", "v2data/m5/triviaqa", "RecordV2 staging of text/trivia_qa (tree build input)"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_train_tfrecords_mined", "C2 self-mined negatives (answer variants)"),
    ("unused variants", "data/mmE5hn_data", "C3 mmE5 negatives, no builder"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_distill_tfrecords", "H distill (UniME-V2 scores; false negatives)"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_distill_extra", "H distill extra (GQA paraphrase false negatives)"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_distill_baseline", "failed strong-teacher distill"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_distill_reranker", "failed strong-teacher distill"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_distill_reranker_rs", "re-shard duplicate of mmeb_distill_reranker"),
    ("unused variants", "OpenEmbed-Stage2-Data/mmeb_train_cand_tfrecords_dedup", "MSCOCO candidate dedup copy"),
    ("unused variants", "OpenEmbed-Stage2-Data/vqa_tfrecords", "remaining cauldron/VQA dirs not in the registry"),
    ("unused variants", "OpenEmbed-Stage2-Data/vqa_tfrecords_v8", "remaining LLaVA-OneVision dirs not in the registry"),
    ("unused variants", "OpenEmbed-Stage2-Data/stage3b_routed_text", "old experiment data"),
    ("unused variants", "edit_raw", "edit staging copies before conversion -- emptied 2026-09-18 (21 twins of edit_tfrecords + the ultraedit early export, all deleted with proofs)"),
    ("unused variants", "edit_cand/imgedit", "not in the registry"),
    ("unused variants", "edit_cand/picobanana", "not in the registry"),
    ("unused variants", "edit_cand/weave", "not in the registry"),
    ("old stage-0 packs", "stage0/final", "Stage-0 v1 pack"),
    ("old stage-0 packs", "stage0/final_v2", "Stage-0 v2 pack"),
    ("old stage-0 packs", "stage0/final_v3", "Stage-0 v3 sampled pack"),
    ("old stage-0 packs", "stage0/final_caption", "caption-only pack"),
    ("old stage-0 packs", "stage0/v2_full20m", "pre-repack 20M build"),
    ("old stage-0 packs", "stage0/v2_full20m_r2", "pre-repack 20M build"),
    ("old stage-0 packs", "stage0/v2_scale500k", "scaling pilot"),
    ("old stage-0 packs", "stage0/v3/caption", "weaker captions of the enrich image pool"),
    ("old stage-0 packs", "stage0/v3/retrieval", "superseded by enrich/ret"),
    ("mining intermediates", "stage0/step1_dedup", "hard-negative pipeline intermediates"),
    ("mining intermediates", "stage0/step3_top_v2", "byte duplicate of step3_top"),
    ("scratch", "v2data/_scratch/grounding_sample", "superseded M2 samples"),
    ("scratch", "v2data/datasets_tree/_smoke", "this milestone's VOC2007 smoke build"),
]


def du(prefix: str) -> tuple[int, int] | None:
    """(bytes, objects) under a prefix; objects = -1 when only the total is known (gcloud du)."""
    if G.USE_CLIENT:
        try:
            objs = G.list_objects(prefix.rstrip("/") + "/**")
        except Exception:  # noqa: BLE001
            return None
        return (sum(s for _, s in objs), len(objs)) if objs else None
    r = subprocess.run(["gcloud", "storage", "du", "-s", prefix.rstrip("/") + "/"], capture_output=True, text=True,
                       env=G.ENV, timeout=3600)
    # gcloud pads the size column to a fixed width: a size of >= 13 digits touches the URL ("3321995108859gs://...")
    m = re.match(r"\s*(\d+)\s*gs://", r.stdout)
    if r.returncode != 0 or m is None:
        return None
    return int(m.group(1)), -1


def repo_refs(path: str) -> list[str]:
    needle = path.split("/", 1)[-1] if path.startswith("OpenEmbed-Stage2-Data/") else path
    out = []
    for d in CODE_DIRS:
        r = subprocess.run(["grep", "-rl", "--exclude-dir=__pycache__", "-e", needle, os.path.join(REPO_ROOT, d)],
                           capture_output=True, text=True)
        out.extend(os.path.relpath(p, REPO_ROOT) for p in r.stdout.split())
    return sorted(set(out) - {"src/openembed/datasets_tree/cleanup.py"})


def manifest_texts() -> dict[str, str]:
    uris = [u for g in MANIFEST_GLOBS for u, _ in G.list_objects(g)]
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        return dict(zip(uris, ex.map(G.read_text, uris)))


def superseded_candidates(threads: int = 16) -> list[tuple[str, str, str]]:
    """Superseded tree builds named by the cards of rewritten datasets: v1 shards sit in ``<dataset dir>/shards``
    (the card, the current ``vN/`` build and the small provenance objects stay), later builds in ``<dataset dir>/vN``."""
    from openembed.registry import DEFAULT_REGISTRY_PATH, load_registry_module, parse_source
    mod = load_registry_module(DEFAULT_REGISTRY_PATH)
    specs = tuple(mod.REGISTRY)
    legacy = {sp.name: sp for sp in getattr(mod, "LEGACY_REGISTRY", specs)}
    rew = [sp for sp in specs if L.mode_for(sp.name) == "rewritten"]
    with cf.ThreadPoolExecutor(max_workers=threads) as ex:
        cards = list(ex.map(lambda sp: G.read_json(L.card_uri(L.dataset_dir(sp.name, sp.category))), rew))
    out = []
    for sp, card in zip(rew, cards):
        cur = (card or {}).get("physical", {}).get("build_id")
        for b in (card or {}).get("superseded_builds") or []:
            if b.get("mode") in ("in_place", "pool"):
                # the superseded "build" was the ORIGINAL corpus read in place; its objects are the legacy shards,
                # which now have a verified tree copy (same group as the other rewritten datasets' sources)
                prefixes = sorted({parse_source(src)[0].rsplit("/", 1)[0] for src in legacy[sp.name].sources})
                for pref in prefixes:
                    if pref.startswith(B + "/"):
                        out.append(("superseded by rewritten tree datasets", pref[len(B) + 1:],
                                    f"{sp.name} was read in place until it was rewritten into the tree as {cur} "
                                    f"({b.get('reason') or ''})"))
                continue
            d = L.build_tree_dir(L.dataset_dir(sp.name, sp.category), b["build_id"])
            path = f"{d}/shards" if b["build_id"] == L.BUILD_ID else d
            out.append(("superseded tree builds", path[len(B) + 1:],
                        f"{sp.name} {b['build_id']} ({b.get('rows'):,} rows) superseded by "
                        f"{cur}: {b.get('reason') or ''}"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "artifacts", "datasets_legacy_cleanup.md"))
    ap.add_argument("--registry-sources", default="", help="text file with the live registry source URIs")
    args = ap.parse_args(argv)
    manifests = manifest_texts()
    if args.registry_sources:
        reg = open(args.registry_sources).read()
    else:                                   # live registry: every source URI + every tree manifest's shard URIs
        from openembed.registry import load_registry, parse_source
        specs, _ = load_registry()
        srcs = [parse_source(u)[0] for sp in specs for u in sp.sources]
        texts = [src for src in srcs]
        with cf.ThreadPoolExecutor(max_workers=16) as ex:
            texts += [t or "" for t in ex.map(G.read_text, [u for u in srcs if u.endswith(".txt")])]
        reg = "\n".join(texts)
    rows = []
    candidates = list(CANDIDATES) + superseded_candidates()
    with cf.ThreadPoolExecutor(max_workers=12) as ex:
        sizes = list(ex.map(lambda c: du(f"{B}/{c[1]}"), candidates))
    for (group, path, why), size in zip(candidates, sizes):
        full = f"{B}/{path}"
        in_manifests = sorted(u.rsplit("/", 1)[-1] for u, t in manifests.items() if t and full + "/" in t)
        rows.append((group, path, why, size, repo_refs(path), in_manifests, (full + "/") in reg or full in reg))
    total = sum((s or (0, 0))[0] for _, _, _, s, *_ in rows)
    lines = ["# Legacy data cleanup proposal (NO deletes performed)", "",
             f"Generated {time.strftime('%Y-%m-%d %H:%M %Z')} by `src/openembed/datasets_tree/cleanup.py`. Paths are relative to "
             f"`{B}/`. Every candidate needs the user's confirmation; nothing here was deleted.", "",
             f"**Total listed: {total / 1e12:.2f} TB** (overlapping prefixes are listed once each; the umbrella "
             f"`vqa_tfrecords`/`vqa_tfrecords_v8` rows include their rewritten sub-directories).", "",
             "| group | path | size | objects | why | live registry | training manifests referencing it | repo references | safety |",
             "|---|---|---:|---:|---|---|---|---|---|"]
    for group, path, why, size, refs, mans, in_reg in rows:
        size_s = f"{size[0] / 1e9:,.1f} GB" if size else "missing"
        objs = f"{size[1]:,}" if size and size[1] >= 0 else "–"
        if in_reg:
            safety = "KEEP: the live registry still reads it"
        elif group == "superseded tree builds":
            safety = ("never read (the loader refuses a superseded manifest); the current build was checked against "
                      "it record by record; keep its manifest.txt, _COMPLETE.json and removed/ logs (provenance)")
        else:
            notes = []
            if group.startswith(("superseded by", "tree build inputs")):
                notes.append("verified tree copy exists (gate / crc32c); a rebuild or re-gate from the original bytes "
                             "needs this")
            if mans:
                notes.append("old training manifests read it: deleting breaks re-running those experiments")
            elif refs:
                notes.append("only code/scripts mention it: check those before deleting")
            elif not notes:
                notes.append("no references found")
            safety = "; ".join(notes)
        lines.append(f"| {group} | `{path}` | {size_s} | {objs} | {why} | {'yes' if in_reg else 'no'} | "
                     f"{', '.join(mans[:6]) + (' …' if len(mans) > 6 else '') or '–'} | "
                     f"{', '.join(refs[:5]) + (' …' if len(refs) > 5 else '') or '–'} | {safety} |")
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {args.out}: {len(rows)} candidates, {total / 1e12:.2f} TB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
