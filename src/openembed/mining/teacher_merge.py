#!/usr/bin/env python3
"""Merge two teacher stores into one whose in-batch cosine is the average of the two teachers' cosines (2026-10-04).

A store of ``openembed.mining.teacher_rows`` holds per dataset a ``_COMPLETE.json`` that lists parts (``record_key`` int64
[n]; ``q`` / ``p`` float16 [n, Dt], unit-norm MRL prefixes) and, for label datasets, ``labels.npz`` (``labels`` float16
[V, Dt], ``vocab_sha256``). The training side (``openembed.teacher_store`` + ``losses.kd_loss``) L2-normalises a row's teacher
vectors and uses their dot products, so a store whose vectors are

    v = [ n(a[:da]), n(b[:db]) ] / sqrt(2)          n = L2 normalisation

gives cos(v, w) = (cos_a + cos_b) / 2 at the prefix widths da, db: the similarity-averaging ensemble of teachers A and B.
With da = db = 512 the merged vectors have the usual training width, 1024. On the harness-saved MMEB-v2 embeddings,
Qwen3-VL-Embedding-8B (A) + WeMM-Embedding-9B (B) at 512 + 512 score 82.45 against 81.44 for B's first 1024 dims.

Per dataset held by both stores: the dataset identity, shard fingerprint and label vocabulary must agree; the rows are
the intersection of the two key sets (a row missing from either store is left out, so it stays out of the distillation
term; counted as ``missing_in_a``). A dataset only B holds: v = n(b[:da + db]), B alone (every training step draws from
one dataset, so in-batch similarities never mix the two kinds; recorded as ``kind: "b_only"``). One merged part per B
part, same index. The merged ``_COMPLETE.json`` copies B's identity fields (B was planned against the current registry)
and names both sources; ``MANIFEST.json`` lists the datasets. Every part is checked on a random sample of query /
positive pairs: merged cosine = mean of the source cosines within float16 tolerance.

    python -m openembed.mining.teacher_merge --a gs://.../qwen3vl8b_rows_v3 --b gs://.../wemm9b_rows_v1 \\
        --out-dir /local/out --out-uri gs://.../ens_q8b512_w9b512_rows_v1 --dims 512 512 \\
        --teacher-id ens_q8b512_w9b512 --mirror /local/mirror --datasets d1 d2 ...
    python -m openembed.mining.teacher_merge list-objects --a ... --b ... --datasets ...   # the files a merge reads

Roots are gs:// (or local paths). With ``--mirror``, every gs://BUCKET/NAME is read from MIRROR/NAME (files fetched
beforehand with ``openembed.tools.gcs_token_io download``, whose list ``list-objects`` writes); otherwise through
``openembed.datasets_tree.gcs``. The outputs are written under ``--out-dir`` with the layout of ``--out-uri`` and uploaded
afterwards (``gcs_token_io upload``). numpy only.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import io
import json
import math
import os
import sys
from typing import Callable

import numpy as np

SCHEMA = "wemm_teacher_rows_complete_v1"
CHECK_PAIRS = 64
TOL = 4e-3                       # float16 storage of both the sources and the merged vectors


class MergeError(RuntimeError):
    pass


def make_reader(mirror: str | None) -> Callable[[str], bytes]:
    def read(uri: str) -> bytes:
        if uri.startswith("gs://"):
            if mirror:
                name = uri[len("gs://"):].split("/", 1)[1]
                with open(os.path.join(mirror, name), "rb") as f:
                    return f.read()
            from openembed.datasets_tree import gcs as G
            return G.read_bytes(uri)
        with open(uri, "rb") as f:
            return f.read()
    return read


def _json(read, uri):
    return json.loads(read(uri).decode("utf-8"))


def _npz(read, uri):
    return np.load(io.BytesIO(read(uri)))


def unit(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def merge_vectors(a: np.ndarray | None, b: np.ndarray, da: int, db: int) -> np.ndarray:
    """[n(a[:da]), n(b[:db])] / sqrt(2) as float16; b alone (n(b[:da+db])) when a is None."""
    if a is None:
        if b.shape[1] < da + db:
            raise MergeError(f"B holds {b.shape[1]} dims, B-only rows need {da + db}")
        return unit(b[:, : da + db]).astype(np.float16)
    if a.shape[1] < da or b.shape[1] < db:
        raise MergeError(f"stores hold {a.shape[1]} / {b.shape[1]} dims, need {da} / {db}")
    return (np.concatenate([unit(a[:, :da]), unit(b[:, :db])], axis=1) / math.sqrt(2.0)).astype(np.float16)


def check_pairs(rng, vq, vp, aq, ap, bq, bp, da, db, where: str) -> float:
    """Max |merged cosine - mean of source cosines| over CHECK_PAIRS random (query i, positive j) pairs."""
    n = len(vq)
    if n == 0:
        return 0.0
    i = rng.integers(0, n, CHECK_PAIRS)
    j = rng.integers(0, n, CHECK_PAIRS)
    got = np.sum(unit(vq[i]) * unit(vp[j]), axis=1)
    if aq is None:
        want = np.sum(unit(bq[i, : da + db]) * unit(bp[j, : da + db]), axis=1)
    else:
        want = 0.5 * (np.sum(unit(aq[i, :da]) * unit(ap[j, :da]), axis=1)
                      + np.sum(unit(bq[i, :db]) * unit(bp[j, :db]), axis=1))
    err = float(np.max(np.abs(got - want)))
    if err > TOL:
        raise MergeError(f"{where}: merged cosine off by {err:.2e} (> {TOL})")
    return err


def _complete_uri(root: str, ds: str) -> str:
    return f"{root.rstrip('/')}/{ds}/_COMPLETE.json"


def held(root: str, read) -> set[str]:
    """The datasets a store holds: its MANIFEST.json's ``complete`` list (written by finalize / merge)."""
    return {c["dataset_id"] for c in _json(read, f"{root.rstrip('/')}/MANIFEST.json")["complete"]}


def list_objects(a_root: str, b_root: str, datasets, read) -> list[str]:
    """Every file a merge of ``datasets`` reads: both manifests and both stores' _COMPLETE.json, parts, label tables."""
    a_held, b_held = held(a_root, read), held(b_root, read)
    out = [f"{a_root.rstrip('/')}/MANIFEST.json", f"{b_root.rstrip('/')}/MANIFEST.json"]
    for ds in datasets:
        if ds not in b_held:
            raise MergeError(f"{ds}: store B does not hold it")
        for root in ([b_root, a_root] if ds in a_held else [b_root]):
            c = _json(read, _complete_uri(root, ds))
            out += [_complete_uri(root, ds)] + list(c["parts"]) + ([c["labels"]] if c.get("labels") else [])
    return out


def merge_dataset(ds: str, a_root: str, b_root: str, out_dir: str, out_uri: str, da: int, db: int,
                  teacher_id: str, read, a_has: bool, log=print, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cb = _json(read, _complete_uri(b_root, ds))
    ca = _json(read, _complete_uri(a_root, ds)) if a_has else None
    if cb.get("dataset_id") != ds or (ca is not None and ca.get("dataset_id") != ds):
        raise MergeError(f"{ds}: _COMPLETE.json names another dataset")
    if ca is not None:
        for f in ("dataset_identity", "shards_fingerprint"):
            if ca.get(f) != cb.get(f):
                raise MergeError(f"{ds}: {f} differs between the stores ({ca.get(f)} vs {cb.get(f)})")
        if (ca.get("label_vocab") or {}).get("sha256") != (cb.get("label_vocab") or {}).get("sha256"):
            raise MergeError(f"{ds}: label vocabularies differ")
    a_keys = a_q = a_p = None
    if ca is not None:                                  # all of A's rows for the dataset, first da dims, sorted by key
        ks, qs, ps = [], [], []
        for u in ca["parts"]:
            z = _npz(read, u)
            ks.append(np.asarray(z["record_key"], np.int64))
            qs.append(np.asarray(z["q"][:, :da], np.float16))
            ps.append(np.asarray(z["p"][:, :da], np.float16))
        a_keys = np.concatenate(ks) if ks else np.zeros((0,), np.int64)
        order = np.argsort(a_keys, kind="stable")
        a_keys, a_q, a_p = a_keys[order], np.concatenate(qs)[order], np.concatenate(ps)[order]
        dup = np.flatnonzero(a_keys[1:] == a_keys[:-1]) + 1 if len(a_keys) else np.zeros((0,), np.int64)
        if len(dup):                                    # the same record in two shards: one key, identical vectors
            same = (np.max(np.abs(a_q[dup].astype(np.float32) - a_q[dup - 1].astype(np.float32)), initial=0) < 1e-3
                    and np.max(np.abs(a_p[dup].astype(np.float32) - a_p[dup - 1].astype(np.float32)), initial=0) < 1e-3)
            if not same:
                raise MergeError(f"{ds}: store A holds {len(dup)} duplicate record keys with different vectors")
            keep_a = np.ones(len(a_keys), bool)
            keep_a[dup] = False                         # keep the first copy, as TeacherStore's searchsorted does
            a_keys, a_q, a_p = a_keys[keep_a], a_q[keep_a], a_p[keep_a]
            log(f"  {ds}: store A holds {len(dup)} duplicate keys with identical vectors; kept one copy each")
    parts, enc, missing_in_a, max_err, used_a = [], 0, 0, 0.0, 0
    os.makedirs(os.path.join(out_dir, ds), exist_ok=True)
    for u in cb["parts"]:
        name = u.rsplit("/", 1)[1]
        z = _npz(read, u)
        bk = np.asarray(z["record_key"], np.int64)
        bq, bp = np.asarray(z["q"], np.float16), np.asarray(z["p"], np.float16)
        if ca is None:
            keep = np.arange(len(bk))
            aq = ap = None
        else:
            idx = np.minimum(np.searchsorted(a_keys, bk), max(len(a_keys) - 1, 0))
            hit = (a_keys[idx] == bk) if len(a_keys) else np.zeros(len(bk), bool)
            keep = np.flatnonzero(hit)
            missing_in_a += int(len(bk) - len(keep))
            aq, ap = a_q[idx[keep]], a_p[idx[keep]]
            used_a += len(keep)
        bq, bp, bk = bq[keep], bp[keep], bk[keep]
        vq, vp = merge_vectors(aq, bq, da, db), merge_vectors(ap, bp, da, db)
        max_err = max(max_err, check_pairs(rng, vq, vp, aq, ap, bq, bp, da, db, f"{ds}/{name}"))
        buf = io.BytesIO()
        np.savez(buf, record_key=bk, q=vq, p=vp)
        with open(os.path.join(out_dir, ds, name), "wb") as f:
            f.write(buf.getvalue())
        parts.append(f"{out_uri.rstrip('/')}/{ds}/{name}")
        enc += len(bk)
    labels_uri = None
    if cb.get("labels"):
        zb = _npz(read, cb["labels"])
        lb = np.asarray(zb["labels"], np.float16)
        la = None
        if ca is not None:
            if not ca.get("labels"):
                raise MergeError(f"{ds}: store B has labels, store A has none")
            za = _npz(read, ca["labels"])
            if str(za["vocab_sha256"]) != str(zb["vocab_sha256"]):
                raise MergeError(f"{ds}: labels.npz vocabularies differ")
            la = np.asarray(za["labels"], np.float16)
            if la.shape[0] != lb.shape[0]:
                raise MergeError(f"{ds}: label tables have {la.shape[0]} / {lb.shape[0]} rows")
        buf = io.BytesIO()
        np.savez(buf, labels=merge_vectors(la, lb, da, db), vocab_sha256=zb["vocab_sha256"])
        with open(os.path.join(out_dir, ds, "labels.npz"), "wb") as f:
            f.write(buf.getvalue())
        labels_uri = f"{out_uri.rstrip('/')}/{ds}/labels.npz"
    if ca is not None and used_a < len(a_keys):
        log(f"  {ds}: at most {len(a_keys) - used_a} of A's rows have no B row (left out)")
    failures = dict(cb.get("failures") or {})
    if missing_in_a:
        failures["missing_in_a"] = missing_in_a
    rows = int(cb["rows"])
    comp = {"schema": SCHEMA, "dataset_id": ds, "version": cb.get("version"), "teacher_id": teacher_id,
            "registry_hash": cb.get("registry_hash"), "dataset_identity": cb.get("dataset_identity"),
            "shards_fingerprint": cb.get("shards_fingerprint"), "n_shards": cb.get("n_shards"), "rows": rows,
            "encoded": enc, "coverage": enc / max(rows, 1), "failures": failures, "store_dim": da + db,
            "full_dim": None, "label_vocab": cb.get("label_vocab"), "parts": parts, "labels": labels_uri,
            "kind": "ensemble" if ca is not None else "b_only",
            "merged_from": {"a": {"root": a_root, "teacher_id": (ca or {}).get("teacher_id"), "dims": da if ca else 0,
                                  "encoded": int(ca["encoded"]) if ca else 0},
                            "b": {"root": b_root, "teacher_id": cb.get("teacher_id"), "dims": db if ca else da + db,
                                  "encoded": int(cb["encoded"])}},
            "max_check_error": max_err,
            "finalized_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(os.path.join(out_dir, ds, "_COMPLETE.json"), "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=1)
    log(f"  {ds:30s} {comp['kind']:8s} {enc:>10,d}/{rows:>10,d} rows"
        + (f", {missing_in_a:,d} not in A" if missing_in_a else "") + f"; max check error {max_err:.1e}")
    return comp


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="merge", choices=["merge", "list-objects"])
    ap.add_argument("--a", required=True, help="store root of teacher A (its first --dims[0] dims)")
    ap.add_argument("--b", required=True, help="store root of teacher B (identity source; B-only datasets allowed)")
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--dims", nargs=2, type=int, default=[512, 512])
    ap.add_argument("--out-dir", help="local output root (merge)")
    ap.add_argument("--out-uri", help="URI root the merged store will live at (merge; written into _COMPLETE.json)")
    ap.add_argument("--teacher-id", default="ens_q8b512_w9b512")
    ap.add_argument("--mirror", help="local mirror of gs:// objects (MIRROR/<object name>)")
    ap.add_argument("--list-out", help="list-objects: write the uris here (default stdout)")
    a = ap.parse_args(argv)
    read = make_reader(a.mirror)
    da, db = a.dims
    if a.cmd == "list-objects":
        uris = list_objects(a.a, a.b, a.datasets, read)
        text = "\n".join(uris) + "\n"
        if a.list_out:
            with open(a.list_out, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"{len(uris)} objects -> {a.list_out}")
        else:
            sys.stdout.write(text)
        return 0
    if not (a.out_dir and a.out_uri):
        ap.error("merge needs --out-dir and --out-uri")
    complete, problems = [], []
    a_held, b_held = held(a.a, read), held(a.b, read)
    for ds in a.datasets:
        try:
            if ds not in b_held:
                raise MergeError(f"{ds}: store B does not hold it")
            comp = merge_dataset(ds, a.a, a.b, a.out_dir, a.out_uri, da, db, a.teacher_id, read, ds in a_held)
            complete.append({"dataset_id": ds, "rows": comp["rows"], "encoded": comp["encoded"],
                             "coverage": round(comp["coverage"], 5), "kind": comp["kind"]})
        except MergeError as e:
            problems.append(str(e))
            print(f"  {ds}: FAILED {e}")
    man = {"version": "wemm_teacher_rows_v1", "teacher_id": a.teacher_id, "complete": complete,
           "merged_from": {"a": a.a, "b": a.b, "dims": [da, db]}, "problems": problems,
           "created_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
    print(f"MERGE {'DONE' if not problems else 'FAILED'}: {len(complete)}/{len(a.datasets)} datasets "
          f"({sum(c['kind'] == 'ensemble' for c in complete)} ensemble, {sum(c['kind'] == 'b_only' for c in complete)} B only),"
          f" {sum(c['encoded'] for c in complete):,d} rows -> {a.out_dir}")
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())
