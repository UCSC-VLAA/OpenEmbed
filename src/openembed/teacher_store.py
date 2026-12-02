"""Teacher embeddings of training rows on the loader side (distillation, 2026-10-01).

Reads what ``openembed.mining.teacher_rows`` wrote under ``root``: per dataset ``<root>/<d>/_COMPLETE.json`` (written by
its ``finalize`` step only when every part exists), the parts it lists (``record_key`` int64 [n], ``q`` / ``p``
float16 [n, Dt]: the teacher embeddings of a row's query and positive) and, for label datasets, ``labels.npz``
(``labels`` float16 [V, Dt] in vocabulary order).

One store per host process, held by the loader's main process: every host loads every distilled dataset (a host's
shards change with the epoch), sorted by record_key, and :meth:`TeacherStore.attach` gives the rows their vectors
right before packing (a vectorised ``searchsorted``). Memory: about 4 KiB per row at Dt = 1024 (5.1M supervised
rows: 21 GB per host). A row without a vector stays out of the distillation term; :meth:`coverage` counts them.

Refusals (``allow_mismatch`` turns them into warnings): a ``_COMPLETE.json`` whose ``dataset_identity`` (the spec
fields that decide the adapted rows, ``dataset_identity``) differs from the loader's -- the whole-registry hash only
when the file predates the identity --, whose shard-list fingerprint differs from the loader's resolution of the
dataset, or a label vocabulary whose sha256 differs from the loader's.

numpy + the GCS helpers of ``openembed.datasets_tree.gcs`` (client on TPU hosts, CLI elsewhere); no JAX.
"""
from __future__ import annotations

import collections
import concurrent.futures as cf
import hashlib
import io
import json
import time
from typing import Callable, Mapping, Sequence

import numpy as np

__all__ = ["TEACHER_STORE_VERSION", "TeacherStoreError", "TeacherStore", "complete_uri", "dataset_identity"]

TEACHER_STORE_VERSION = "wemm_teacher_store_v1"
# Spec fields that cannot change what an adapter emits for a raw record (so not a row's record_key): training
# settings. 2026-10-01: the whole-registry hash differs between OPENEMBED_BIN_TIERS=1 (the teacher pass) and 0 (the
# training launcher) through ``geometry`` alone, which refused a valid teacher pass.
IDENTITY_EXCLUDED = frozenset({"geometry", "target_share", "epochs_cap", "rows", "rows_exact", "enabled", "notes",
                               "shuffle_buffer", "k_train_text", "k_train_image", "neg_primary", "neg_fallback",
                               "target_dedup", "eval_twin"})


def dataset_identity(spec, instructions: Mapping[str, str]) -> str:
    """sha256 (16 hex) of the spec fields that decide the adapted rows of one dataset, plus the texts of its
    instruction keys. Equal identities = the same record_keys for the same shards."""
    from openembed.registry import spec_to_dict
    d = {k: v for k, v in spec_to_dict(spec).items() if k not in IDENTITY_EXCLUDED}
    keys = [k for k in (getattr(spec, "instruction_key", None), getattr(spec, "target_instruction_key", None)) if k]
    d["_instructions"] = {k: instructions.get(k) for k in keys}
    return hashlib.sha256(json.dumps(d, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()[:16]


class TeacherStoreError(RuntimeError):
    pass


def complete_uri(root: str, dataset_id: str) -> str:
    return f"{root.rstrip('/')}/{dataset_id}/_COMPLETE.json"


def _read_bytes(uri: str) -> bytes:
    from openembed.datasets_tree import gcs as G
    return G.read_bytes(uri)


def _read_json(uri: str):
    return json.loads(_read_bytes(uri).decode("utf-8"))


class TeacherStore:
    def __init__(self, root: str, datasets: Sequence[str], *, dim: int = 1024, registry_hash: str | None = None,
                 dataset_identities: Mapping[str, str] | None = None,
                 shards_fingerprints: Mapping[str, str] | None = None,
                 label_vocab_sha256: Mapping[str, str] | None = None, allow_mismatch: bool = False,
                 workers: int = 16, log: Callable[[str], None] | None = print,
                 reader: Callable[[str], bytes] | None = None):
        self.root = root.rstrip("/")
        self.dim = int(dim)
        self.log = log or (lambda msg: None)
        self._read = reader or _read_bytes
        self._keys: dict[str, np.ndarray] = {}
        self._q: dict[str, np.ndarray] = {}
        self._p: dict[str, np.ndarray] = {}
        self._labels: dict[str, np.ndarray] = {}
        self._meta: dict[str, dict] = {}
        self.attached: collections.Counter = collections.Counter()
        self.missing: collections.Counter = collections.Counter()
        t0 = time.time()
        problems = []
        for ds in datasets:
            comp = json.loads(self._read(complete_uri(self.root, ds)).decode("utf-8"))
            if comp.get("dataset_id") != ds:
                raise TeacherStoreError(f"{ds}: _COMPLETE.json names {comp.get('dataset_id')}")
            if int(comp["store_dim"]) < self.dim:
                raise TeacherStoreError(f"{ds}: stored dim {comp['store_dim']} < requested {self.dim}")
            ident = (dataset_identities or {}).get(ds)
            if ident and comp.get("dataset_identity"):
                if comp["dataset_identity"] != ident:              # the adaptation of THIS dataset changed
                    problems.append(f"{ds}: dataset identity {comp['dataset_identity']} != loader {ident}")
            elif registry_hash and comp.get("registry_hash") != registry_hash:
                problems.append(f"{ds}: registry {str(comp.get('registry_hash'))[:16]} != loader {registry_hash[:16]}")
            fp = (shards_fingerprints or {}).get(ds)
            if fp and comp.get("shards_fingerprint") != fp:
                problems.append(f"{ds}: shard list changed since the teacher pass")
            vs = (label_vocab_sha256 or {}).get(ds)
            if vs and (comp.get("label_vocab") or {}).get("sha256") != vs:
                problems.append(f"{ds}: label vocabulary changed since the teacher pass")
            self._meta[ds] = comp
        if problems:
            msg = "teacher store mismatch: " + "; ".join(problems)
            if not allow_mismatch:
                raise TeacherStoreError(msg)
            self.log("WARNING " + msg)
        jobs = [(ds, u) for ds in datasets for u in self._meta[ds]["parts"]]
        parts: dict[str, list] = collections.defaultdict(list)
        with cf.ThreadPoolExecutor(max(1, int(workers))) as ex:
            for ds, arrs in ex.map(lambda j: (j[0], self._load_part(j[1])), jobs):
                parts[ds].append(arrs)
        n_bytes = 0
        for ds in datasets:
            keys = np.concatenate([a[0] for a in parts[ds]]) if parts[ds] else np.zeros((0,), np.int64)
            q = np.concatenate([a[1] for a in parts[ds]]) if parts[ds] else np.zeros((0, self.dim), np.float16)
            p = np.concatenate([a[2] for a in parts[ds]]) if parts[ds] else np.zeros((0, self.dim), np.float16)
            order = np.argsort(keys, kind="stable")
            self._keys[ds], self._q[ds], self._p[ds] = keys[order], q[order], p[order]
            n_bytes += q.nbytes + p.nbytes + keys.nbytes
            if len(keys) != int(self._meta[ds]["encoded"]):
                raise TeacherStoreError(f"{ds}: parts hold {len(keys)} rows, _COMPLETE.json says {self._meta[ds]['encoded']}")
            lab = self._meta[ds].get("labels")
            if lab:
                z = np.load(io.BytesIO(self._read(lab)))
                if vs := (label_vocab_sha256 or {}).get(ds):
                    if str(z["vocab_sha256"]) != vs:
                        raise TeacherStoreError(f"{ds}: labels.npz is for another vocabulary")
                self._labels[ds] = np.ascontiguousarray(z["labels"][:, : self.dim]).astype(np.float16)
        self.log(f"teacher store: {len(datasets)} datasets, {sum(len(k) for k in self._keys.values()):,d} rows, "
                 f"{len(self._labels)} label tables, dim {self.dim}, {n_bytes / 2 ** 30:.1f} GiB in {time.time() - t0:.0f}s")

    def _load_part(self, uri: str):
        z = np.load(io.BytesIO(self._read(uri)))
        keys = np.asarray(z["record_key"], np.int64)
        return keys, np.ascontiguousarray(z["q"][:, : self.dim]).astype(np.float16), \
            np.ascontiguousarray(z["p"][:, : self.dim]).astype(np.float16)

    # ------------------------------------------------------------------ use
    @property
    def datasets(self) -> tuple[str, ...]:
        return tuple(self._keys)

    def attach(self, dataset_id: str, rows) -> int:
        """Set ``teacher_q`` / ``teacher_p`` on the rows that have none yet; returns how many got vectors."""
        keys = self._keys.get(dataset_id)
        if keys is None:
            return 0
        todo = [r for r in rows if r.teacher_q is None]
        if not todo or len(keys) == 0:
            self.missing[dataset_id] += len(todo)
            return 0
        want = np.fromiter((r.record_key for r in todo), np.int64, len(todo))
        idx = np.searchsorted(keys, want)
        idx_c = np.minimum(idx, len(keys) - 1)
        hit = keys[idx_c] == want
        q, p = self._q[dataset_id], self._p[dataset_id]
        n = 0
        for r, i, h in zip(todo, idx_c, hit):
            if h:
                r.teacher_q, r.teacher_p = q[i], p[i]
                n += 1
        self.attached[dataset_id] += n
        self.missing[dataset_id] += len(todo) - n
        return n

    def label_vectors(self, dataset_id: str) -> np.ndarray | None:
        return self._labels.get(dataset_id)

    def coverage(self) -> dict[str, float]:
        return {ds: self.attached[ds] / max(self.attached[ds] + self.missing[ds], 1)
                for ds in sorted(set(self.attached) | set(self.missing))}

    def fingerprint(self) -> dict:
        """Identity for the loader fingerprint: a resume onto another teacher pass is refused."""
        per = {ds: {"rows": int(m["encoded"]), "teacher_id": m.get("teacher_id"), "version": m.get("version"),
                    "parts_sha256": hashlib.sha256("\n".join(m["parts"]).encode()).hexdigest()[:16],
                    "labels": bool(m.get("labels"))}
               for ds, m in sorted(self._meta.items())}
        return {"version": TEACHER_STORE_VERSION, "root": self.root, "dim": self.dim, "datasets": per}
