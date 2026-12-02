#!/usr/bin/env python3
"""Build the label vocabularies that label-pool datasets need (``configs/openembed/label_vocab/*.json``).

Label pools (``neg_primary``/``neg_fallback == "label_pool"``) give every row of a classification step
the dataset's other labels as shared negative columns. Their vocabularies must be in the exact label
format the adapters emit:

* Eval twins (ImageNet-1K, N24News, SUN397, VOC2007, Place365): the MMEB-v2 test ``tgt_text`` label
  set, read from eval metadata (``--eval-labels``, default the copy in
  ``tests/fixtures/adapters/eval_label_sets.json`` taken from eval-host
  ``~/mmeb_eval/data/image-query/<task>/test-*.parquet``). The adapters already map training labels into
  this format (Places365 1:1 map, IN-1K full lemma lists), so vocabulary == eval set, exactly.
* ``cls/imagenet21k`` (no eval twin): the adapter's lemma policy (``adapters.first_lemma``) applied to
  the ImageNet synset -> lemma table, without reading any image: ``imagenet21k_goog_synsets.txt`` (the
  21,843 fall11 synsets) x ``imagenet_synset_to_lemma.txt`` shipped with ``timm`` (the same
  ``words.txt`` the v3 builder used), deduplicated by ``records.normalize_text``. It is a superset of
  the winter21 classes actually present; ``--verify-in21k`` streams a bounded read-only GCS sample and
  reports how many positives and sibling negatives fall inside the vocabulary.

Usage::

    python3 src/openembed/tools/build_label_vocab.py [--out configs/openembed/label_vocab] [--verify-in21k 2000]
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(os.path.dirname(HERE))
REPO = os.path.dirname(SRC)
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from openembed import adapters as A  # noqa: E402
from openembed import negatives as N  # noqa: E402
from openembed import records as R  # noqa: E402
from openembed.registry import load_registry_module  # noqa: E402

DEFAULT_OUT = os.path.join(REPO, "configs", "openembed", "label_vocab")
DEFAULT_EVAL_LABELS = os.path.join(REPO, "tests", "fixtures", "adapters", "eval_label_sets.json")
TWIN_TASK = {"mmeb/ImageNet-1K": "ImageNet-1K", "mmeb/N24News": "N24News", "mmeb/SUN397": "SUN397",
             "mmeb/VOC2007": "VOC2007", "cls/places365": "Place365", "mmeb/Country211": "Country211"}
IN21K = "cls/imagenet21k"


def _timm_info_dir() -> str:
    import timm
    return os.path.join(os.path.dirname(timm.__file__), "data", "_info")


def in21k_labels(info_dir: str | None = None) -> tuple[list[str], dict]:
    info_dir = info_dir or _timm_info_dir()
    syn_path = os.path.join(info_dir, "imagenet21k_goog_synsets.txt")
    lem_path = os.path.join(info_dir, "imagenet_synset_to_lemma.txt")
    synsets = [ln.strip() for ln in open(syn_path, encoding="utf-8") if ln.strip()]
    lemmas = {}
    for ln in open(lem_path, encoding="utf-8"):
        wnid, _, lem = ln.rstrip("\n").partition("\t")
        if wnid:
            lemmas[wnid] = lem
    labels, seen, missing = [], set(), 0
    for wnid in synsets:
        lem = lemmas.get(wnid)
        if not lem:
            missing += 1
            continue
        lab = A.first_lemma(lem)
        key = R.normalize_text(lab)
        if not key or key in seen:
            continue
        seen.add(key)
        labels.append(lab)
    import hashlib
    info = {"synsets": len(synsets), "lemma_rows": len(lemmas), "synsets_without_lemma": missing,
            "labels_after_first_lemma_dedupe": len(labels),
            "synsets_sha256": hashlib.sha256(open(syn_path, "rb").read()).hexdigest(),
            "lemma_table_sha256": hashlib.sha256(open(lem_path, "rb").read()).hexdigest()}
    return labels, info


def verify_in21k_sample(labels: list[str], n_records: int, n_shards: int = 20) -> dict:
    """Stream a bounded read-only sample of the IN-21K shards through the real adapter and count
    positives / negatives inside the vocabulary."""
    from openembed.streams import LocalGcloudLister, resolve_dataset_shards
    from openembed.tools import tfrecord_peek as tp
    mod = load_registry_module()
    spec = next(s for s in mod.REGISTRY if s.name == IN21K)
    shards = resolve_dataset_shards(spec, LocalGcloudLister())
    step = max(1, len(shards) // n_shards)
    picked = shards[::step][:n_shards]
    per = max(1, n_records // len(picked))
    keys = {R.normalize_text(x) for x in labels}
    pos_in = pos_n = neg_in = neg_n = 0
    missing = {}
    for sh in picked:
        src = tp.RecordSource(sh.uri)
        try:
            stream = src.__enter__()
            for i, payload in enumerate(tp.iter_tfrecord(stream, verify="length", limit=per)):
                ctx = A.AdapterContext().at(sh.uri, i)
                for rec in A.adapt(spec, payload, instructions=dict(mod.INSTRUCTIONS), ctx=ctx):
                    pos_n += 1
                    if R.normalize_text(rec.target_text) in keys:
                        pos_in += 1
                    else:
                        missing[rec.target_text] = missing.get(rec.target_text, 0) + 1
                    for neg in rec.neg_texts:
                        neg_n += 1
                        neg_in += R.normalize_text(neg) in keys
        finally:
            src.close()
    return {"shards_read": len(picked), "records_per_shard": per, "positives": pos_n, "positives_in_vocab": pos_in,
            "negatives": neg_n, "negatives_in_vocab": neg_in,
            "missing_examples": sorted(missing.items(), key=lambda kv: -kv[1])[:20]}


def build(out_dir: str, eval_labels_path: str, verify_in21k: int = 0) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    mod = load_registry_module()
    specs = {s.name: s for s in mod.REGISTRY}
    eval_sets = json.load(open(eval_labels_path, encoding="utf-8"))["tasks"]
    report = {}
    for name, spec in sorted(specs.items()):
        if not N.label_pool_active(spec):
            continue
        if name in TWIN_TASK:
            task = TWIN_TASK[name]
            labels = list(eval_sets[task]["labels"])
            source = f"MMEB-v2 test tgt_text label set of {task} ({eval_labels_path}, sha256 {eval_sets[task]['sha256']})"
            extra = {"eval_task": task}
        elif name == IN21K:
            labels, info = in21k_labels()
            source = ("timm imagenet21k_goog_synsets.txt x imagenet_synset_to_lemma.txt, adapters.first_lemma, "
                      "deduplicated by normalize_text (superset of the winter21 classes in the shards)")
            extra = {"derivation": info}
            if verify_in21k:
                extra["gcs_sample_check"] = verify_in21k_sample(labels, verify_in21k)
        else:
            raise SystemExit(f"{name}: label pool active but no vocabulary source is defined")
        vocab = N.LabelVocab(name, tuple(labels), source)
        obj = vocab.to_json()
        obj.update(extra)
        N.LabelVocab.from_json(obj)                       # validates (collisions, blanks, sha)
        path = os.path.join(out_dir, name.replace("/", "__") + ".json")
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, ensure_ascii=False, indent=1)
            fh.write("\n")
        report[name] = {"path": os.path.relpath(path, REPO), "n_labels": len(labels), "sha256": obj["sha256"],
                        **{k: v for k, v in extra.items() if k != "derivation"}}
        print(f"[label_vocab] {name}: {len(labels)} labels -> {path}", flush=True)
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--eval-labels", default=DEFAULT_EVAL_LABELS)
    ap.add_argument("--verify-in21k", type=int, default=0, help="records to stream from GCS for the IN-21K check")
    args = ap.parse_args(argv)
    report = build(args.out, args.eval_labels, args.verify_in21k)
    print(json.dumps(report, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
