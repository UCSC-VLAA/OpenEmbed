"""Resume checkpoints for OpenEmbed Stage-1 LoRA training (orbax; coordinator decision 12).

What is saved per step (``<dir>/<step>/``):
  * ``state``  (orbax PyTree): ``trainable`` (LoRA float32 + log_logit_scale), ``opt_state`` leaves (flattened by
    index, rebuilt with the optimizer's own treedef - robust to optax NamedTuple / empty nodes), ``step``.
  * ``meta``   (JSON): ``pairs_seen`` (MEASURED valid rows), the loader resume snapshot of the last TRAINED batch
    (pass-through, may be None), the fingerprint (registry hash, geometry table, max_pixels, LoRA config, precision
    flag, tokenizer and base-weights checksums, process_count, ...), wall-clock info.
The frozen base is NOT saved: it is referenced by its checksum in the fingerprint and reloaded from ``weights_path``.

Location: any orbax-supported directory (local path or gs://). Resume refuses a fingerprint mismatch unless the
caller passes ``allow_fingerprint_mismatch`` (then the differing keys are returned for logging). Directories are
LOGICAL: orbax opens ``openembed.gcs_map.physical(directory)`` (``OPENEMBED_GCS_MAP``, 2026-10-10), records keep the logical one.

Starting from ANOTHER run (2026-09-29): :func:`read_trainable` reads the ``trainable`` tree and the meta of a
checkpoint of another run, read-only. The new run takes the weights and nothing else: its optimizer state is fresh, its
step is 0, its learning-rate schedule and its data order are its own.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, Mapping, Optional, Tuple

import jax
import numpy as np
import orbax.checkpoint as ocp

from openembed import gcs_map as M

__all__ = ["CheckpointIO", "fingerprint_diff", "read_trainable", "read_meta", "read_init_weights",
           "read_init_weights_expanded", "parse_init_from",
           "INIT_FROM_MUST_MATCH"]

# keys of the train fingerprint that must be equal in the run that wrote a checkpoint and the run that starts from
# it: the adapter has to fit the same frozen base, read the same tokens and have the same structure
INIT_FROM_MUST_MATCH = ("lora", "base_weights_sha256", "tokenizer_sha256")


def fingerprint_diff(a: Mapping, b: Mapping) -> list:
    keys = sorted(set(a) | set(b))
    return [k for k in keys if json.dumps(a.get(k), sort_keys=True, default=str) !=
            json.dumps(b.get(k), sort_keys=True, default=str)]


def parse_init_from(spec: str) -> Tuple[str, Optional[int]]:
    """'gs://b/ckpt/run/train:2000' -> ('gs://b/ckpt/run/train', 2000); without ':STEP' the latest step (None)."""
    spec = (spec or "").strip()
    head, sep, tail = spec.rpartition(":")
    if sep and tail.isdigit() and head and not head.endswith(":"):
        return head.rstrip("/"), int(tail)
    if not spec:
        raise ValueError("empty --init_from")
    return spec.rstrip("/"), None


def read_trainable(directory: str, template_state, *, step: Optional[int] = None) -> Tuple[Any, Dict[str, Any], int]:
    """(trainable, meta, step) of a checkpoint of ANOTHER run. Read-only: the manager is opened with
    ``read_only=True``, so nothing under ``directory`` is written or removed (a manager with ``max_to_keep`` would be
    free to delete that run's older checkpoints). ``template_state`` gives the structure: the saved tree must have
    this run's LoRA tree and optimizer leaves, or orbax refuses."""
    options = ocp.CheckpointManagerOptions(read_only=True, create=False)
    try:
        mngr = ocp.CheckpointManager(M.physical(directory), options=options, item_names=("state", "meta"))
    except (ValueError, OSError) as e:                 # orbax: "Path ... does not exist" is a ValueError
        raise FileNotFoundError(f"cannot open the checkpoint directory {directory}: {e}") from None
    try:
        steps = sorted(mngr.all_steps())
        if not steps:
            raise FileNotFoundError(f"no checkpoint under {directory}")
        step = steps[-1] if step is None else int(step)
        if step not in steps:
            raise FileNotFoundError(f"no checkpoint of step {step} under {directory} (steps there: {steps})")
        tmpl = CheckpointIO._state_tree(template_state)
        abstract = jax.tree_util.tree_map(lambda x: np.zeros(np.shape(x), np.asarray(x).dtype), tmpl)
        restored = mngr.restore(step, args=ocp.args.Composite(
            state=ocp.args.StandardRestore(abstract), meta=ocp.args.JsonRestore()))
    finally:
        mngr.close()
    trainable = jax.tree_util.tree_map(np.asarray, restored["state"]["trainable"])
    return trainable, dict(restored["meta"]), step


def read_meta(directory: str, *, step: Optional[int] = None) -> Tuple[Dict[str, Any], int]:
    """(meta, step) of a checkpoint of another run without its arrays; read-only like :func:`read_trainable`."""
    options = ocp.CheckpointManagerOptions(read_only=True, create=False)
    try:
        mngr = ocp.CheckpointManager(M.physical(directory), options=options, item_names=("state", "meta"))
    except (ValueError, OSError) as e:
        raise FileNotFoundError(f"cannot open the checkpoint directory {directory}: {e}") from None
    try:
        steps = sorted(mngr.all_steps())
        if not steps:
            raise FileNotFoundError(f"no checkpoint under {directory}")
        step = steps[-1] if step is None else int(step)
        if step not in steps:
            raise FileNotFoundError(f"no checkpoint of step {step} under {directory} (steps there: {steps})")
        restored = mngr.restore(step, args=ocp.args.Composite(meta=ocp.args.JsonRestore()))
    finally:
        mngr.close()
    return dict(restored["meta"]), step


def read_init_weights(directory: str, template_state, *, step: Optional[int] = None, llm_only_template=None):
    """:func:`read_trainable` for a run whose adapter tree may be LARGER than the source's (2026-09-29): a run with
    adapters in the vision tower (``trainable["lora"]["visual"]``) that starts from a run whose tower was frozen.
    Then the source is read into ``llm_only_template`` (this run's state built WITHOUT the tower's adapters: the
    saved tree has neither them nor their optimizer leaves) and the tower's adapters are the fresh ones of
    ``template_state``. A source that has the tower's adapters is read as it is; a source that has them while this
    run does not is refused by the structure. Returns (trainable, meta, step, fresh_vision)."""
    own_vision = "visual" in template_state.trainable["lora"]
    if own_vision:
        meta, step = read_meta(directory, step=step)
        if not ((meta.get("fingerprint") or {}).get("lora") or {}).get("vision"):
            if llm_only_template is None:
                raise ValueError("the source has no adapters of the vision tower: llm_only_template is needed")
            trainable, meta, step = read_trainable(directory, llm_only_template, step=step)
            trainable = dict(trainable)
            trainable["lora"] = dict(trainable["lora"], visual=jax.tree_util.tree_map(
                np.asarray, template_state.trainable["lora"]["visual"]))
            return trainable, meta, step, True
    trainable, meta, step = read_trainable(directory, template_state, step=step)
    return trainable, meta, step, False


def read_init_weights_expanded(directory: str, src_template_state, fresh_lora, *, step: Optional[int] = None):
    """:func:`read_trainable` of a source with a SMALLER LoRA rank (2026-10-02, ``--init_from_expand_lora``): the
    source is read into ``src_template_state`` (a state built with the source's adapter geometry) and every adapter
    is then widened to this run's rank (:func:`openembed.lora.expand_lora_rank` against ``fresh_lora``, this run's fresh
    tree), so the adapted model equals the source at step 0. The logit scale is the source's.

    Adapters in the vision tower (2026-10-08, ``lora["visual"]``): when the source has them (``src_template_state``
    must then hold them with this run's geometry) they are copied unchanged (their rank does not grow); when only this
    run has them, its fresh ones are attached. Returns (trainable, meta, step, fresh_vision)."""
    from openembed.lora import expand_lora_rank

    trainable, meta, step = read_trainable(directory, src_template_state, step=step)
    trainable = dict(trainable)
    fresh = jax.tree_util.tree_map(np.asarray, fresh_lora)
    src_lora = trainable["lora"]
    if "visual" in src_lora and "visual" not in fresh:
        raise ValueError("the source has adapters in the vision tower and this run has none")
    fresh_vision = "visual" in fresh and "visual" not in src_lora
    if fresh_vision:
        out = expand_lora_rank(src_lora, {k: v for k, v in fresh.items() if k != "visual"})
        out["visual"] = fresh["visual"]
    else:
        out = expand_lora_rank(src_lora, fresh)
    trainable["lora"] = out
    return trainable, meta, step, fresh_vision


class CheckpointIO:
    def __init__(self, directory: str, *, max_to_keep: int = 3):
        self.directory = directory
        options = ocp.CheckpointManagerOptions(max_to_keep=max_to_keep, create=True)
        self.mngr = ocp.CheckpointManager(M.physical(directory), options=options, item_names=("state", "meta"))

    @staticmethod
    def _state_tree(state) -> dict:
        leaves = jax.tree_util.tree_leaves(state.opt_state)
        return {"step": state.step, "trainable": state.trainable,
                "opt_leaves": {f"{i:05d}": x for i, x in enumerate(leaves)}}

    def save(self, state, *, pairs_seen: int, loader_state: Optional[Mapping], fingerprint: Mapping,
             extra: Optional[Mapping] = None, wait: bool = True) -> int:
        step = int(np.asarray(state.step))
        meta = {"pairs_seen": int(pairs_seen), "loader_state": loader_state, "fingerprint": dict(fingerprint),
                "saved_unix": time.time(), "step": step, **(dict(extra) if extra else {})}
        self.mngr.save(step, args=ocp.args.Composite(state=ocp.args.StandardSave(self._state_tree(state)),
                                                     meta=ocp.args.JsonSave(meta)))
        if wait:
            self.mngr.wait_until_finished()
        return step

    def latest_step(self) -> Optional[int]:
        return self.mngr.latest_step()

    def all_steps(self):
        return list(self.mngr.all_steps())

    def restore(self, template_state, *, step: Optional[int] = None, fingerprint: Optional[Mapping] = None,
                allow_fingerprint_mismatch: bool = False) -> Tuple[Any, Dict[str, Any], list]:
        """Restore into the structure of ``template_state`` (a freshly initialised OpenEmbedTrainState). Arrays come back
        as host numpy; the caller places them. Returns (state, meta, fingerprint_diff_keys)."""
        from openembed.state import OpenEmbedTrainState

        step = self.latest_step() if step is None else int(step)
        if step is None:
            raise FileNotFoundError(f"no checkpoint under {self.directory}")
        tmpl = self._state_tree(template_state)
        abstract = jax.tree_util.tree_map(lambda x: np.zeros(np.shape(x), np.asarray(x).dtype), tmpl)
        restored = self.mngr.restore(step, args=ocp.args.Composite(
            state=ocp.args.StandardRestore(abstract), meta=ocp.args.JsonRestore()))
        st = restored["state"]
        meta = restored["meta"]
        diff = fingerprint_diff(meta.get("fingerprint", {}), fingerprint) if fingerprint is not None else []
        if diff and not allow_fingerprint_mismatch:
            raise ValueError(f"checkpoint fingerprint mismatch in {diff}")
        treedef = jax.tree_util.tree_structure(template_state.opt_state)
        leaves = [np.asarray(st["opt_leaves"][f"{i:05d}"]) for i in range(treedef.num_leaves)]
        opt_state = jax.tree_util.tree_unflatten(treedef, leaves)
        trainable = jax.tree_util.tree_map(np.asarray, st["trainable"])
        # hparams (the LR schedule) is not in checkpoints: the template carries this run's own (state.schedule_hparams)
        state = OpenEmbedTrainState(step=np.asarray(st["step"]), trainable=trainable, opt_state=opt_state,
                               hparams=template_state.hparams)
        return state, meta, diff

    def close(self):
        self.mngr.wait_until_finished()
        self.mngr.close()
