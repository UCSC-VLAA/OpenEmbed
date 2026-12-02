"""STAGE-0 v3 — Places365 -> scene-classification rows with confusable-label negatives.

1.8M images / 365 scene categories / 26 GB (train_256 standard). Adds scene-level
classification, which ImageNet-21K's object-level classes do not cover.

WHY NOT WORDNET HERE, even though ImageNet-21K uses it. Measured first: 84.9% of the 365
category names map to a WordNet synset and 72.9% get >=2 siblings, which looks like plenty
until the siblings are read:

    airfield        -> parent "facility" -> depository, source, gas system, backroom
    airport terminal-> parent "terminal" -> CATHODE, subway station, bus terminal
    airplane cabin  -> parent "compartment" -> bay, bay, box, box

ImageNet-21K ships the wnid IN THE DATA, so no sense disambiguation is needed. Places365
ships only a name, and guessing the synset from a bare noun fails exactly where scenes are
concerned — the parent lands on something abstract ("facility") or on the wrong sense
("terminal" the electrical contact). Shipping on the 72.9% coverage number alone would have
produced a large volume of plausible-looking, meaningless negatives.

So confusable labels come from SigLIP2 TEXT embeddings of the 365 category names: nearest
neighbours in the space the retrieval task actually lives in. It costs 365 forward passes.

License: Places365 is research use; carried on every row.
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import os
import random
import subprocess
import sys
import tarfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import GCS_ROOT, host_id, upload_atomic  # noqa: E402

TAR_URL = "https://data.csail.mit.edu/places/places365/train_256_places365standard.tar"
CATS_URL = "https://raw.githubusercontent.com/CSAILVision/places365/master/categories_places365.txt"
MODEL = "google/siglip2-base-patch16-224"
LICENSE = "Places365 (research use)"
K_NEG = 6
MIN_SIDE = 32

TEMPLATES = [
    "What kind of place is shown in this image?",
    "Identify the scene in this photo.",
    "Where was this picture taken?",
]


def pretty(cat: str) -> str:
    """'/a/airport_terminal' or '/b/bedroom' -> 'airport terminal'."""
    return cat.strip("/").split("/", 1)[-1].replace("/", " ").replace("_", " ").strip()


def confusable_table(names, device, topk=12):
    """category -> nearest categories by SigLIP2 text embedding."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoProcessor
    proc = AutoProcessor.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float16).to(device).eval()
    prompts = [f"a photo of a {n}" for n in names]
    embs = []
    with torch.no_grad():
        for i in range(0, len(prompts), 128):
            tk = proc(text=prompts[i:i + 128], padding="max_length", truncation=True,
                      max_length=64, return_tensors="pt").to(device)
            f = model.get_text_features(**tk)
            embs.append(torch.nn.functional.normalize(f, dim=-1).cpu())
    E = torch.cat(embs).float().numpy()
    sim = E @ E.T
    np.fill_diagonal(sim, -2.0)
    out = {}
    for i, n in enumerate(names):
        order = np.argsort(-sim[i])[:topk]
        out[n] = [names[j] for j in order]
    del model
    torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{GCS_ROOT}/v3/classify_places365")
    ap.add_argument("--rows-per-shard", type=int, default=4000)
    ap.add_argument("--tar", default="/data/places365_train.tar")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--device", default="cuda:3")
    args = ap.parse_args()

    host, nhosts = host_id()
    import tensorflow as tf

    cats_p = "/tmp/categories_places365.txt"
    if not os.path.exists(cats_p):
        subprocess.run(["curl", "-sSL", "--max-time", "120", CATS_URL, "-o", cats_p], check=True)
    names, by_dir = [], {}
    for line in open(cats_p):
        p = line.split()
        if not p:
            continue
        n = pretty(p[0])
        by_dir[p[0].strip("/")] = n
        names.append(n)
    print(f"[p365] categories: {len(names)}", flush=True)

    table = confusable_table(names, args.device)
    print("[p365] confusable examples:", flush=True)
    for n in list(table)[:4]:
        print(f"[p365]   {n:<24} -> {table[n][:5]}", flush=True)

    if not os.path.exists(args.tar) or os.path.getsize(args.tar) < 1_000_000_000:
        print(f"[p365] downloading {TAR_URL}", flush=True)
        r = subprocess.run(["curl", "-sSL", "--max-time", "36000", "--retry", "3",
                            TAR_URL, "-o", args.tar], capture_output=True)
        if r.returncode != 0:
            sys.exit(f"[p365] download failed: {r.stderr[-400:]!r}")
    print(f"[p365] tar: {os.path.getsize(args.tar)/1e9:.1f} GB", flush=True)

    def _b(v):
        return tf.train.Feature(bytes_list=tf.train.BytesList(value=[v]))

    def _f(vs):
        return tf.train.Feature(float_list=tf.train.FloatList(value=vs))

    rng = random.Random(31 + host)
    st = collections.Counter()
    buf, shard_i = [], 0

    def flush():
        nonlocal buf, shard_i
        if not buf:
            return
        lp = f"/tmp/p365_{host}_{shard_i:05d}.tfrecord"
        with tf.io.TFRecordWriter(lp) as w:
            for r in buf:
                w.write(r)
        upload_atomic(lp, f"{args.out}/part-h{host:03d}-{shard_i:05d}.tfrecord")
        os.remove(lp)
        shard_i += 1
        buf = []

    # streaming mode: the tar is 26 GB and is never unpacked to disk
    with tarfile.open(args.tar, "r|") as tf_in:
        for i, m in enumerate(tf_in):
            if args.max_rows and st["rows"] >= args.max_rows:
                break
            if not m.isfile() or not m.name.lower().endswith((".jpg", ".jpeg")):
                continue
            if i % nhosts != host:            # stripe by member so hosts stay disjoint
                continue
            # data_256/a/airfield/00000001.jpg -> a/airfield
            parts = m.name.split("/")
            if len(parts) < 3:
                st["unexpected_path"] += 1
                continue
            key = "/".join(parts[1:-1])
            cat = by_dir.get(key)
            if cat is None:
                st["unknown_category"] += 1
                continue
            fh = tf_in.extractfile(m)
            if fh is None:
                continue
            jpg = fh.read()
            if len(jpg) < 512:
                st["tiny_file"] += 1
                continue

            negs = [x for x in table.get(cat, []) if x != cat][:K_NEG]
            if not negs:
                st["no_confusable"] += 1
            buf.append(tf.train.Example(features=tf.train.Features(feature={
                "jpg": _b(jpg),
                "query_text": _b(rng.choice(TEMPLATES).encode("utf8")),
                "text": _b(cat.encode("utf8")),
                "cand_jpg": _b(b""),
                "neg_text": _b("\x1f".join(negs).encode("utf8")),
                "teacher_scores": _f([-1.0] * 9),
                "src": _b(b"classify/places365"),
                "license": _b(LICENSE.encode("utf8")),
            })).SerializeToString())
            st["rows"] += 1
            if len(buf) >= args.rows_per_shard:
                flush()
            if st["rows"] % 100000 == 0:
                print(f"[p365] {st['rows']:,} rows", flush=True)
    flush()
    print(f"[p365] host {host} DONE rows={st['rows']:,} shards={shard_i}", flush=True)
    for k in sorted(st):
        print(f"[p365]   {k:24s} {st[k]:,}", flush=True)


if __name__ == "__main__":
    main()
