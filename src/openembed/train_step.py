"""Sharded OpenEmbed Stage-1 train step (jit + NamedSharding + shard_map; coordinator decisions 3-11).

Mesh: one axis ``data`` over all devices of the job (single host: the 4 local chips; multi-host: all 32, built from
``jax.devices()``). Per-chip model compute runs under ``shard_map`` (every chip owns one packed shard of its host's
batch): the frozen vision tower first (outside ``value_and_grad``, ``stop_gradient``), then the LLM + ``<embedding>``
gather. Per-chip document embeddings are all-gathered and the InfoNCE loss runs on the GLOBAL batch in float32
(``openembed.losses.infonce_loss``). Gradients flow only into ``state.trainable`` (LoRA float32 + log logit scale): the
frozen base is a separate, replicated, never-updated argument. Replicated parameter cotangents are summed over chips
by shard_map's transpose, which is exactly the gradient of the single global loss.

LoRA in the vision tower (2026-09-29; ``TrainModelConfig.vision_lora_rank`` > 0, else nothing here changes): the
adapters are ``state.trainable["lora"]["visual"]``. The tower still runs once per step without gradients; the LLM's
backward also yields the cotangent of the vision features (per chip, summed over the micro-batches), and one more
per-chip pass pulls it back through the tower group by group (``model_tpu.vision_lora_grad_for_shard``).

Host -> device: :func:`put_host_batch` places the output of ``model_tpu.prepare_host_batch`` with
``multihost_utils.host_local_array_to_global_array``: sharded arrays (leading shard axis) on ``P("data")``, row /
column arrays on ``P("data")`` too (each host contributes R rows split over its chips; R and C must be divisible by
the local device count). Single host and multi-host run the same code.

FSDP (2026-10-17, ``StepFactory.fsdp``; step 3 of the FSDP plan): the decoder stack
of the frozen tree and of the LLM's LoRA tree are SPLIT over ``data`` (``openembed.fsdp``; the AdamW moments follow their
parameters, everything else stays whole) and the per-chip LLM is ``fsdp.llm_forward_fsdp``, which gathers each layer
inside its own checkpoint. The gradient of a split LoRA leaf comes back split (the transpose of the gather), so the
GradCache accumulator, the update and the new state are split as well; the step pins the new state to the split.
Callers place the frozen tree and the state with :meth:`StepFactory.place` (abstract inputs:
:meth:`StepFactory.abstract`). The GradCache pass-1 stash is refused under FSDP. Off (the default) the factory builds
the programs it always built, byte for byte, under the program keys it always had.
"""
from __future__ import annotations

import dataclasses
from functools import partial
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import multihost_utils
from jax.experimental.shard_map import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from openembed import fsdp as FS
from openembed import model_tpu as MT
from openembed.losses import (KDConfig, LossConfig, QueueConfig, compute_masks, feat_distill_loss, infonce_loss, kd_loss,
                         queue_masks, teacher_fn_gate)
from openembed.lora import POOL_KEY, merge_trees
from openembed import state as ST
from openembed.state import OptimConfig, OpenEmbedTrainState, apply_update, global_norm
from openembed.state import _leaf_name as ST_leaf_name

__all__ = ["make_mesh", "batch_spec", "batch_axes", "replicate_tree", "put_host_batch", "host_batch_signature", "pad_bins_for_micro", "StepFactory",
           "DEFAULT_MRL_DIMS", "default_loss_config", "metrics_to_host", "QUEUE_KEYS", "pop_queue_outputs"]

DEFAULT_MRL_DIMS = (64, 128, 256, 512, 1024, 1536, 2048)
ROWCOL_KEYS = MT.HOST_ROW_KEYS + MT.HOST_COL_KEYS
TEACHER_KEYS = MT.HOST_TEACHER_ROW_KEYS + MT.HOST_TEACHER_COL_KEYS
# cross-batch negative queue (2026-10-17, losses.QueueConfig): the entries of earlier steps of the step's dataset, each host
# contributing its own share along the leading axis like every other batch array (trainer keeps them, openembed.xqueue)
QUEUE_KEYS = ("queue_zq", "queue_zc", "queue_ck", "queue_qk", "queue_valid")
QUEUE_OUT_PREFIX = "queue_new_"      # step outputs: this step's positives, row-sharded, popped before metrics_to_host
# per-task-group temperatures (2026-10-19): the batch's group index ([n_local] int32 per host, all equal; trainer decides
# it), used only when trainable["log_logit_scale"] is a vector (state.init_train_state(n_scale_groups=...))
SCALE_GROUP_KEY = "task_group"


def default_loss_config(**kw) -> LossConfig:
    """Exact target/source key masks on (always), tau masks off and guards at LossConfig defaults, MRL 64..2048."""
    kw.setdefault("mrl_dims", DEFAULT_MRL_DIMS)
    return LossConfig(**kw)


def make_mesh(devices: Optional[Sequence] = None, n_slices: int = 1) -> Mesh:
    """One ``data`` axis over the devices; with ``n_slices`` > 1 (multislice FSDP, 2026-10-17) a 2-D ``slice`` x
    ``data`` mesh: the decoder stack is split inside a slice and replicated across slices, the batch is split over
    both. ``devices`` must then be laid out slice by slice (``trainer.job_devices``)."""
    devs = list(devices) if devices is not None else list(jax.devices())
    if int(n_slices) > 1:
        if len(devs) % int(n_slices):
            raise ValueError(f"{len(devs)} devices do not make {n_slices} equal slices")
        return Mesh(np.asarray(devs).reshape(int(n_slices), -1), ("slice", "data"))
    return Mesh(np.asarray(devs), ("data",))


def batch_spec(mesh: Mesh):
    """The layout of a batch array's leading (shard) axis: over every device of the job, ``P("data")`` or, on the 2-D
    multislice mesh, ``P(("slice", "data"))``."""
    return P(("slice", "data")) if "slice" in mesh.axis_names else P("data")


def batch_axes(mesh: Mesh):
    """The axes a per-chip value is summed over to cover the job: ``"data"`` or ``("slice", "data")``."""
    return ("slice", "data") if "slice" in mesh.axis_names else "data"


def replicate_tree(tree, mesh: Mesh):
    """Host numpy / jax tree -> fully replicated global arrays (works multi-host: every process passes the same)."""
    sh = NamedSharding(mesh, P())

    def one(x):
        x = np.asarray(x)
        return jax.make_array_from_callback(x.shape, sh, lambda idx: x[idx])
    return jax.tree_util.tree_map(one, tree)


def put_host_batch(arrays: Mapping[str, np.ndarray], mesh: Mesh) -> Dict[str, jax.Array]:
    """``prepare_host_batch`` arrays of THIS host -> global arrays sharded on ``data`` (leading axis)."""
    n_local = sum(1 for d in mesh.devices.flat if d.process_index == jax.process_index())
    specs = {}
    for k, v in arrays.items():
        if v.shape[0] % n_local:
            raise ValueError(f"{k}: leading axis {v.shape[0]} not divisible by local devices {n_local}")
        specs[k] = batch_spec(mesh)
    return multihost_utils.host_local_array_to_global_array(dict(arrays), mesh, specs)


def host_batch_signature(arrays: Mapping[str, np.ndarray]) -> Tuple:
    """Static identity of a compiled step (shapes + dtypes)."""
    return tuple(sorted((k, tuple(v.shape), str(v.dtype)) for k, v in arrays.items()))


def pad_bins_for_micro(arrays: Mapping[str, np.ndarray], n_micro: int, pad_id: int) -> Dict[str, np.ndarray]:
    """Host side: append empty bins (dead tokens, no documents, no image tokens) so the per-chip bin count is a multiple
    of ``n_micro``. ``doc_pos`` (``bin * L + pos``, shard-local) and the vision feature index stay valid unchanged."""
    ids = arrays["input_ids"]
    S, bps, L = ids.shape
    extra = (-bps) % int(n_micro)
    out = dict(arrays)
    if extra == 0:
        return out
    out["input_ids"] = np.concatenate([ids, np.full((S, extra, L), pad_id, ids.dtype)], axis=1)
    out["segment_ids"] = np.concatenate([arrays["segment_ids"], np.zeros((S, extra, L), arrays["segment_ids"].dtype)], 1)
    out["vision_token_index"] = np.concatenate(
        [arrays["vision_token_index"], np.full((S, extra, L), -1, arrays["vision_token_index"].dtype)], axis=1)
    out["position_ids"] = np.concatenate(
        [arrays["position_ids"], np.zeros((S, 3, extra, L), arrays["position_ids"].dtype)], axis=2)
    return out


def _split_pool(lora):
    """(the LLM's adapters, the pooling head or None) of an LLM LoRA tree (2026-10-22, ``lora["pool"]``)."""
    if lora is None or POOL_KEY not in lora:
        return lora, None
    return {k: v for k, v in lora.items() if k != POOL_KEY}, lora[POOL_KEY]


def _n_buckets(arrays_keys) -> int:
    n = 0
    while MT.vision_slot_key(n, "u8") in arrays_keys:
        n += 1
    return n


@dataclasses.dataclass
class StepFactory:
    """Builds (and caches by batch signature) the jitted train / forward programs for one model setup."""
    qcfg: Any                    # training Qwen35Config (model_tpu.training_qwen35_config)
    mcfg: MT.TrainModelConfig
    loss_cfg: LossConfig
    ocfg: OptimConfig
    tx: Any                      # optax GradientTransformation (state.make_optimizer)
    mesh: Mesh
    compute_dtype: Any = jnp.bfloat16    # LLM activations (float32 only for parity checks / CPU tests)
    kd_cfg: Optional[KDConfig] = None    # distillation term; used only for batches that carry teacher arrays
    queue_cfg: Optional[QueueConfig] = None   # cross-batch negatives; used only for batches that carry QUEUE_KEYS
    # FSDP (2026-10-17): the decoder stack of the frozen tree and of the LoRA tree split over ``data`` (openembed.fsdp);
    # ``fsdp_min_elements``: leaves smaller than this stay whole (tests split the tiny model's leaves with 1)
    fsdp: bool = False
    fsdp_min_elements: int = FS.MIN_SHARD_ELEMENTS

    def __post_init__(self):
        if self.fsdp and not self.mcfg.scan_layers:
            raise ValueError("FSDP needs scan_layers=True (stacked superblock params)")
        # the batch's layout and the axes of a job-wide sum: P("data") / "data" on the 1-D mesh (the programs every run
        # so far compiled), both axes on the 2-D multislice mesh
        self._data, self._axes = batch_spec(self.mesh), batch_axes(self.mesh)
        self.vision_lora_scale = float(self.mcfg.vision_lora_scale)     # 0 = frozen tower
        # 2026-10-08: adapters in the tower that are NOT trained (they shape the forward, nothing flows back into them)
        self.vision_lora_freeze = bool(getattr(self.mcfg, "vision_lora_freeze", False)) and bool(self.vision_lora_scale)
        # 2026-10-29: the LLM's adapters kept fixed under a full fine-tuning (their gradient is zeroed before the clip
        # and the optimizer, apply_update keeps their leaves bitwise)
        self.lora_freeze = bool(getattr(self.mcfg, "lora_freeze", False)) and bool(self.mcfg.lora_rank)
        # the block whose input the forward keeps for the tower's gradient (None = nothing is kept)
        self.vision_mid_block = self.mcfg.vision_mid_block(self.qcfg.vision_config.depth)
        self.llm = MT.OpenEmbedQwen35LLM(self.qcfg, scan_layers=self.mcfg.scan_layers, dtype=self.compute_dtype)
        self._llms: Dict[str, Any] = {self.mcfg.remat_policy: self.llm}
        self._train: Dict[Tuple, Callable] = {}
        self._fwd: Dict[Tuple, Callable] = {}
        self._exec: Dict[Tuple, Any] = {}      # precompiled executables (jax.stages.Compiled), same keys as _train

    def llm_for(self, remat_policy: Optional[str] = None):
        """The LLM module with another per-layer remat policy (same params, same math; only what the backward
        recomputes differs). ``None`` = the factory's own (``mcfg.remat_policy``)."""
        pol = remat_policy or self.mcfg.remat_policy
        if pol not in self._llms:
            dataclasses.replace(self.mcfg, remat_policy=pol)                  # validates the name
            q = self.qcfg.replace(text=dict(remat_policy=pol))
            self._llms[pol] = MT.OpenEmbedQwen35LLM(q, scan_layers=self.mcfg.scan_layers, dtype=self.compute_dtype)
        return self._llms[pol]

    # ------------------------------------------------------------------ FSDP layout
    @property
    def n_data(self) -> int:
        return int(self.mesh.shape["data"])

    def specs(self, tree):
        """The PartitionSpec tree ``tree`` (frozen tree, train state, LoRA tree, ...) lives in: the FSDP split
        (``openembed.fsdp.tree_specs``) with ``fsdp`` on, whole everywhere otherwise. Depends on paths and shapes only, so
        a subtree gets the specs it has inside the whole tree."""
        if not self.fsdp:
            return jax.tree_util.tree_map(lambda _: P(), tree)
        return FS.tree_specs(tree, self.n_data, min_elements=self.fsdp_min_elements)

    def place(self, host_tree):
        """Host numpy tree -> global arrays laid out by :meth:`specs` (whole = ``replicate_tree``)."""
        return FS.place(host_tree, self.mesh, self.specs(host_tree))

    def abstract(self, tree):
        """ShapeDtypeStructs with the layout of :meth:`specs` (precompile / export / the HBM probe)."""
        return FS.abstract(tree, self.mesh, self.specs(tree))

    def _constrain(self, tree):
        return jax.tree_util.tree_map(lambda x, s: lax.with_sharding_constraint(x, NamedSharding(self.mesh, s)),
                                      tree, self.specs(tree))

    def split_lora(self, lora):
        """(the LLM's adapters, the vision tower's or None) of ``state.trainable["lora"]``. With a frozen tower the
        tree is the LLM's and is handed back as it is."""
        if not self.vision_lora_scale or lora is None or "visual" not in lora:
            return lora, None
        return {k: v for k, v in lora.items() if k != "visual"}, lora["visual"]

    # ------------------------------------------------------------------ per-chip bodies
    @staticmethod
    def _buckets_of(bucket_arrays, n_buckets: int):
        n = len(MT.VISION_SLOT_FIELDS)
        return [{k: v[0] for k, v in zip(MT.VISION_SLOT_FIELDS, bucket_arrays[b * n:(b + 1) * n])}
                for b in range(n_buckets)]

    def _vision_local(self, n_buckets: int, precision: str):
        vc = self.qcfg.vision_config
        mc = self.mcfg

        def body(vparams, *bucket_arrays):
            buckets = []
            for b in range(n_buckets):
                fields = bucket_arrays[b * len(MT.VISION_SLOT_FIELDS):(b + 1) * len(MT.VISION_SLOT_FIELDS)]
                buckets.append({k: v[0] for k, v in zip(MT.VISION_SLOT_FIELDS, fields)})
            feats = MT.vision_features_for_shard(vparams, buckets, vision_config=vc, precision=precision,
                                                 patch_norm=mc.patch_norm, group=mc.vision_group,
                                                 skip_empty=mc.vision_skip_empty_groups,
                                                 attention=mc.vision_attention, flash_opts=mc.vision_flash_opts)
            return feats[None]
        return body

    def _vision_local_adapted(self, n_buckets: int, precision: str, mid_block=None):
        """``_vision_local`` for a tower with adapters (second argument: the vision LoRA tree). ``mid_block``: also
        returns, per bucket, the activations that enter that block (the tower's gradient starts from them)."""
        vc, mc, scale = self.qcfg.vision_config, self.mcfg, self.vision_lora_scale

        def body(vparams, vlora, *bucket_arrays):
            out = MT.vision_features_for_shard(merge_trees(vparams, vlora), self._buckets_of(bucket_arrays, n_buckets),
                                               vision_config=vc, precision=precision, patch_norm=mc.patch_norm,
                                               group=mc.vision_group, skip_empty=mc.vision_skip_empty_groups,
                                               attention=mc.vision_attention, lora_scale=scale, mid_block=mid_block,
                                               flash_opts=mc.vision_flash_opts)
            if mid_block is None:
                return out[None]
            feats, mids = out
            return (feats[None],) + tuple(m[None] for m in mids)
        return body

    def _vision_all_adapted(self, frozen, batch, n_buckets: int, vision_precision: str, vlora):
        """``_vision_all`` for a training step of a tower with adapters: (features or None, the kept activations --
        one array [n_devices, slots, patches, D] per bucket, sharded on the chip axis; () when nothing is kept)."""
        if not n_buckets:
            return None, ()
        mid = self.vision_mid_block
        if mid is None:
            return self._vision_all(frozen, batch, n_buckets, vision_precision, vlora), ()
        data = self._data
        bucket_args = [batch[MT.vision_slot_key(b, k)] for b in range(n_buckets) for k in MT.VISION_SLOT_FIELDS]
        vis = shard_map(self._vision_local_adapted(n_buckets, vision_precision, mid), mesh=self.mesh,
                        in_specs=(P(), P()) + (data,) * len(bucket_args), out_specs=(data,) * (1 + n_buckets),
                        check_rep=False)
        out = vis(frozen["visual"], vlora, *bucket_args)
        return lax.stop_gradient(out[0]), tuple(lax.stop_gradient(m) for m in out[1:])

    def _vision_grad_all(self, frozen, vlora, batch, n_buckets: int, precision: str, g_feats, mids=()):
        """Gradient of ``<g_feats, vision features>`` w.r.t. the vision adapters, summed over chips. ``g_feats``
        [n_devices, F, H] (sharded on its chip axis) is the cotangent of ``_vision_all``'s output; ``mids``: what
        ``_vision_all_adapted`` kept (the blocks before ``vision_mid_block`` are then not run again)."""
        vc, mc, scale = self.qcfg.vision_config, self.mcfg, self.vision_lora_scale
        data = self._data
        bucket_args = [batch[MT.vision_slot_key(b, k)] for b in range(n_buckets) for k in MT.VISION_SLOT_FIELDS]
        n_args = len(bucket_args)
        mid_block = self.vision_mid_block if mids else None

        def body(vparams, vlora_, g, *arrays):
            gr = MT.vision_lora_grad_for_shard(vparams, vlora_, self._buckets_of(arrays[:n_args], n_buckets), g[0],
                                               vision_config=vc, precision=precision, patch_norm=mc.patch_norm,
                                               group=mc.vision_lora_group, skip_empty=mc.vision_skip_empty_groups,
                                               attention=mc.vision_attention, lora_scale=scale,
                                               mids=[m[0] for m in arrays[n_args:]] if mids else None,
                                               mid_block=mid_block, flash_opts=mc.vision_flash_opts)
            return lax.psum(gr, self._axes)
        fn = shard_map(body, mesh=self.mesh, in_specs=(P(), P(), data) + (data,) * (n_args + len(mids)),
                       out_specs=P(), check_rep=False)
        return fn(frozen["visual"], vlora, g_feats, *bucket_args, *mids)

    def _llm_local(self, with_vision: bool, llm=None, split_specs=None):
        """``split_specs`` = (frozen specs, LoRA specs) of the whole stacked trees: the FSDP body (each layer gathers
        its blocks, ``fsdp.llm_forward_fsdp``); None = the whole-copy body."""
        llm = llm if llm is not None else self.llm

        def body(frozen_llm, lora, ids, seg, pos, dpos, vti, *feats):
            f = feats[0][0] if with_vision else None
            lora, pool = _split_pool(lora)          # 2026-10-22: the pooling head is read out, never merged into a layer
            if split_specs is not None:
                if pool is not None:
                    raise NotImplementedError("the pooling head (--pool_latents) with FSDP")
                emb, valid, tok_ok, ntok = FS.llm_forward_fsdp(llm, frozen_llm, lora, split_specs[0], split_specs[1],
                                                               ids[0], seg[0], pos[0], dpos[0], f,
                                                               vti[0] if with_vision else None)
                return emb[None], tok_ok[None], ntok[None]
            params = merge_trees(frozen_llm, lora) if lora is not None else frozen_llm
            emb, valid, tok_ok, ntok = llm.apply({"params": params}, ids[0], seg[0], pos[0], dpos[0], f,
                                                 vti[0] if with_vision else None, pool)
            return emb[None], tok_ok[None], ntok[None]
        return body

    def _vision_all(self, frozen, batch, n_buckets: int, vision_precision: str, vlora=None):
        """The vision tower on every chip, without gradients: merged features [n_devices, F, H] (sharded,
        stop_gradient) or None. ``vlora``: the tower's adapters (None = the frozen tower, the program it always was)."""
        if not n_buckets:
            return None
        data = self._data
        bucket_args = [batch[MT.vision_slot_key(b, k)] for b in range(n_buckets) for k in MT.VISION_SLOT_FIELDS]
        if vlora is not None:
            vis = shard_map(self._vision_local_adapted(n_buckets, vision_precision), mesh=self.mesh,
                            in_specs=(P(), P()) + (data,) * len(bucket_args), out_specs=data, check_rep=False)
            # the adapters' INPUT is cut as well (2026-10-08): with frozen adapters this call sits inside the loss that
            # is differentiated w.r.t. the whole trainable tree, and a stop_gradient on the output alone still makes
            # JAX trace the tower's JVP -- through the forward attention kernel, which has none (vflash2:
            # "NotImplementedError" from pallas_call's JVP rule on the TPU pre-flight). Zero tangents in, no JVP.
            return lax.stop_gradient(vis(frozen["visual"], lax.stop_gradient(vlora), *bucket_args))
        vis = shard_map(self._vision_local(n_buckets, vision_precision), mesh=self.mesh,
                        in_specs=(P(),) + (data,) * len(bucket_args), out_specs=data, check_rep=False)
        return lax.stop_gradient(vis(frozen["visual"], *bucket_args))

    def _llm_all(self, frozen_llm, lora, ids, seg, pos, dpos, vti, feats, llm_module=None, gather=True):
        """LLM + ``<embedding>`` readout on every chip: [n_devices * Dm, H] float32 (replicated), token checks, tokens.
        ``gather=False`` returns the chip-sharded [n_devices, Dm, H] instead (no all-gather): GradCache pass 1
        accumulates per chip and gathers ONCE after its scan, so the micro-batches carry no cross-chip barrier
        (trace7: the per-micro-batch reductions cost it2i_large 0.8-1.2 s/step of straggler wait)."""
        data = self._data
        extra = (feats,) if feats is not None else ()
        if self.fsdp:      # the decoder stack arrives split; specs of the subtrees = their specs in the whole trees
            fz_s = self.specs(frozen_llm)
            lo_s = self.specs(lora) if lora is not None else None
            body = self._llm_local(feats is not None, llm_module, split_specs=(fz_s, lo_s))
            params_specs = (fz_s, lo_s if lora is not None else P())
        else:
            body = self._llm_local(feats is not None, llm_module)
            params_specs = (P(), P())
        llm = shard_map(body, mesh=self.mesh, in_specs=params_specs + (data, data, data, data, data) + (data,) * len(extra),
                        out_specs=(data, data, data), check_rep=False)
        emb, tok_ok, ntok = llm(frozen_llm, lora, ids, seg, pos, dpos, vti, *extra)
        if not gather:
            return emb, tok_ok, ntok
        emb = lax.with_sharding_constraint(emb, NamedSharding(self.mesh, P()))
        return emb.reshape(-1, emb.shape[-1]), tok_ok, ntok

    def stash_shapes(self, ids, k: int):
        """Global shapes of the GradCache stash for ``k`` micro-batches of the bins ``ids`` [n_devices, B, L]:
        layer inputs [k, n_devices, n_super, period, B, L, H], last-layer outputs [k, n_devices, B, L, H]."""
        t = self.qcfg.text_config
        period = len(MT.superblock_period(t))
        n_dev, B, L = ids.shape
        H = t.hidden_size
        return (k, n_dev, len(t.layer_types) // period, period, B, L, H), (k, n_dev, B, L, H)

    def _llm_collect_all(self, frozen_llm, lora, ids, seg, pos, dpos, vti, feats, stash_ins, stash_h, m, gather=True):
        """``_llm_all`` that also writes micro-batch ``m`` of the GradCache stash on every chip, in place
        (``model_tpu.llm_forward_collect``); the stash arrays are sharded on their chip axis (1)."""
        data, sdat = P("data"), P(None, "data")
        extra = (feats,) if feats is not None else ()
        with_vision = feats is not None
        llm = self.llm

        def body(frozen_llm, lora, ids, seg, pos, dpos, vti, stash_ins, stash_h, m, *feats_):
            lora, pool = _split_pool(lora)
            params = merge_trees(frozen_llm, lora)
            emb, _, tok_ok, ntok, si, sh = MT.llm_forward_collect(
                llm, params, ids[0], seg[0], pos[0], dpos[0], feats_[0][0] if with_vision else None,
                vti[0] if with_vision else None, stash_ins[:, 0], stash_h[:, 0], m, pool=pool)
            return emb[None], tok_ok[None], ntok[None], si[:, None], sh[:, None]
        fn = shard_map(body, mesh=self.mesh,
                       in_specs=(P(), P(), data, data, data, data, data, sdat, sdat, P()) + (data,) * len(extra),
                       out_specs=(data, data, data, sdat, sdat), check_rep=False)
        emb, tok_ok, ntok, stash_ins, stash_h = fn(frozen_llm, lora, ids, seg, pos, dpos, vti, stash_ins, stash_h, m,
                                                   *extra)
        if not gather:
            return emb, tok_ok, ntok, stash_ins, stash_h
        emb = lax.with_sharding_constraint(emb, NamedSharding(self.mesh, P()))
        return emb.reshape(-1, emb.shape[-1]), tok_ok, ntok, stash_ins, stash_h

    def _llm_stash_grad_all(self, frozen_llm, lora, ids, seg, pos, dpos, stash_ins, stash_h, m, ct, vti=None,
                            n_features: int = 0):
        """LoRA gradient of ``<ct, E_m(lora)>`` from micro-batch ``m`` of the stash (``model_tpu.llm_lora_grad_from_stash``
        on every chip, summed over chips): ``ct`` is the global [n_devices * Dm, H] embedding cotangent of this
        micro-batch. With ``vti`` (this micro-batch's vision token index) and ``n_features``: also the cotangent of
        the vision features, [n_devices, F, H] float32 sharded on its chip axis -> (grads, feature cotangent)."""
        data, sdat = P("data"), P(None, "data")
        llm = self.llm
        n_dev = ids.shape[0]
        ct = ct.reshape(n_dev, -1, ct.shape[-1])
        if vti is not None:
            def body_v(frozen_llm, lora, ids, seg, pos, dpos, stash_ins, stash_h, m, ct, vti):
                g, g_h0 = MT.llm_lora_grad_from_stash(llm, frozen_llm, lora, stash_ins[:, 0], stash_h[:, 0], m, ct[0],
                                                      ids[0], seg[0], pos[0], dpos[0], with_input_ct=True)
                return lax.psum(g, "data"), MT.vision_feature_cotangent(g_h0, vti[0], n_features)[None]
            fn = shard_map(body_v, mesh=self.mesh,
                           in_specs=(P(), P(), data, data, data, data, sdat, sdat, P(), data, data),
                           out_specs=(P(), data), check_rep=False)
            return fn(frozen_llm, lora, ids, seg, pos, dpos, stash_ins, stash_h, m, ct, vti)

        def body(frozen_llm, lora, ids, seg, pos, dpos, stash_ins, stash_h, m, ct):
            g = MT.llm_lora_grad_from_stash(llm, frozen_llm, lora, stash_ins[:, 0], stash_h[:, 0], m, ct[0], ids[0],
                                            seg[0], pos[0], dpos[0])
            return lax.psum(g, "data")
        fn = shard_map(body, mesh=self.mesh, in_specs=(P(), P(), data, data, data, data, sdat, sdat, P(), data),
                       out_specs=P(), check_rep=False)
        return fn(frozen_llm, lora, ids, seg, pos, dpos, stash_ins, stash_h, m, ct)

    def _embed_all(self, frozen, lora, batch, n_buckets: int, vision_precision: str, llm_module=None):
        """All document embeddings of the global batch: [n_devices * Dm, H] float32 (replicated) + checks."""
        lora, vlora = self.split_lora(lora)
        feats = self._vision_all(frozen, batch, n_buckets, vision_precision, vlora)
        return self._llm_all(frozen["llm"], lora, batch["input_ids"], batch["segment_ids"], batch["position_ids"],
                             batch["doc_pos"], batch["vision_token_index"], feats, llm_module)

    def _loss(self, emb, batch, log_logit_scale, kd_head=None):
        """``kd_head`` (``trainable["kd_head"]`` or None): with ``kd_cfg.feat_weight`` > 0 and teacher arrays in the
        batch, the feature-distillation term is added (``openembed.losses.feat_distill_loss``)."""
        rep = NamedSharding(self.mesh, P())
        if jnp.ndim(log_logit_scale) == 1:              # per-task-group temperatures: this step's group's entry
            if SCALE_GROUP_KEY not in batch:
                raise ValueError("a vector log_logit_scale needs the batch's task_group array")
            log_logit_scale = log_logit_scale[lax.with_sharding_constraint(batch[SCALE_GROUP_KEY], rep)[0]]
        rc = {k: lax.with_sharding_constraint(batch[k], rep) for k in ROWCOL_KEYS}
        z_q = emb[rc["q_doc_g"]]
        z_c = emb[rc["c_doc_g"]]
        args = dict(row_valid=rc["row_valid"], pos_cid=rc["pos_cid"], q_key=rc["q_key"], c_valid=rc["c_valid"],
                    c_key=rc["c_key"], c_is_explicit=rc["c_is_explicit"], c_owner=rc["c_owner"],
                    c_is_label_pool=rc["c_is_label_pool"])
        has_t = self.kd_cfg is not None and MT.HOST_TEACHER_ROW_KEYS[0] in batch
        has_q = self.queue_cfg is not None and self.queue_cfg.size > 0 and QUEUE_KEYS[0] in batch
        if not has_t and not has_q:
            return infonce_loss(z_q, z_c, jnp.exp(log_logit_scale), cfg=self.loss_cfg, **args)
        # distillation (2026-10-01): the teacher's in-batch distribution inside the same masks as InfoNCE
        scale = jnp.exp(log_logit_scale)
        masks = compute_masks(z_q, z_c, cfg=self.loss_cfg, **args)
        masks_ce, gate_m, extra = masks, {}, None
        if has_t:
            tk = {k: lax.with_sharding_constraint(batch[k], rep) for k in TEACHER_KEYS}
            if self.kd_cfg.fn_gate:
                # teacher-gated false negatives (2026-10-17): InfoNCE drops them, the distillation term keeps them.
                # Only other rows' positives: a label is exact, and explicit negatives carry no teacher vector.
                masks_ce, gate_m = teacher_fn_gate(masks, tk["t_row"], tk["t_col"], t_row_ok=tk["t_row_ok"],
                                                   t_col_ok=tk["t_col_ok"], c_valid=rc["c_valid"],
                                                   c_fn_ok=~rc["c_is_label_pool"] & ~rc["c_is_explicit"],
                                                   cfg=self.kd_cfg, n_min_negs=self.loss_cfg.n_min_negs)
        if has_q:
            qb = {k: lax.with_sharding_constraint(batch[k], rep) for k in QUEUE_KEYS}
            x_mask, _ = queue_masks(z_q, z_c, masks_ce, q_key=rc["q_key"], c_key=rc["c_key"], c_valid=rc["c_valid"],
                                    x_zq=qb["queue_zq"],
                                    x_zc=qb["queue_zc"], x_ck=qb["queue_ck"], x_qk=qb["queue_qk"],
                                    x_valid=qb["queue_valid"], cfg=self.loss_cfg)
            extra = (qb["queue_zc"], x_mask, qb["queue_valid"])
        loss, m = infonce_loss(z_q, z_c, scale, cfg=self.loss_cfg, masks=masks_ce, extra=extra, **args)
        m = dict(m, **gate_m)
        total = loss
        if has_t:
            kd, km = kd_loss(z_q, z_c, scale, tk["t_row"], tk["t_col"], masks=masks, t_row_ok=tk["t_row_ok"],
                             t_col_ok=tk["t_col_ok"], c_valid=rc["c_valid"], cfg=self.kd_cfg)
            total = loss + self.kd_cfg.weight * kd
            m.update(km)
            if kd_head is not None and self.kd_cfg.feat_weight > 0:
                fd, fm = feat_distill_loss(z_q, z_c, kd_head["w"], tk["t_row"], tk["t_col"], row_ok=masks.row_ok,
                                           t_row_ok=tk["t_row_ok"], t_col_ok=tk["t_col_ok"], c_valid=rc["c_valid"],
                                           grad_scale=self.kd_cfg.feat_grad_scale, gate=self.kd_cfg.feat_gate)
                total = total + self.kd_cfg.feat_weight * fd
                m.update(fm)
            m["loss_infonce"] = lax.stop_gradient(loss)
        if has_q:
            m.update(self._queue_outputs(z_q, z_c, masks, rc))
        m["loss"] = total
        return total, m

    def _queue_outputs(self, z_q, z_c, masks, rc):
        """This step's entries for the queue: every usable row's query vector, its positive's vector and content keys
        (bf16 vectors; a dataset with a label pool gives none). Row-sharded like the batch, so each host reads back
        exactly the rows it contributed (``pop_queue_outputs``)."""
        sg = lax.stop_gradient
        dsh = NamedSharding(self.mesh, self._data)
        ok = masks.row_ok & ~jnp.any(rc["c_is_label_pool"] & rc["c_valid"])
        c_key = rc["c_key"] if rc["c_key"].ndim == 2 else rc["c_key"][:, None]
        q_key = rc["q_key"] if rc["q_key"].ndim == 2 else rc["q_key"][:, None]
        out = {"zq": jnp.where(ok[:, None], sg(z_q), 0).astype(jnp.bfloat16),
               "zc": jnp.where(ok[:, None], sg(z_c)[masks.pos_safe], 0).astype(jnp.bfloat16),
               "ck": c_key[masks.pos_safe], "qk": q_key, "ok": ok}
        return {QUEUE_OUT_PREFIX + k: lax.with_sharding_constraint(v, dsh) for k, v in out.items()}

    # ------------------------------------------------------------------ programs
    def _grads_single_pass_adapted(self, state: OpenEmbedTrainState, frozen, batch, n_buckets: int, precision: str,
                                   llm_module=None):
        """``_grads_single_pass`` with adapters in the vision tower: the features are an argument of the loss, their
        cotangent goes back through the tower chip by chip (``_vision_grad_all``)."""
        lora, vlora = self.split_lora(state.trainable["lora"])
        feats, mids = self._vision_all_adapted(frozen, batch, n_buckets, precision, vlora)
        trainable = {"lora": lora, "log_logit_scale": state.trainable["log_logit_scale"]}
        if "kd_head" in state.trainable:
            trainable["kd_head"] = state.trainable["kd_head"]

        def loss_fn(tr, feats_):
            emb, tok_ok, ntok = self._llm_all(frozen["llm"], tr["lora"], batch["input_ids"], batch["segment_ids"],
                                              batch["position_ids"], batch["doc_pos"], batch["vision_token_index"],
                                              feats_, llm_module)
            loss, m = self._loss(emb, batch, tr["log_logit_scale"], tr.get("kd_head"))
            return loss, (m, jnp.all(tok_ok), jnp.sum(ntok))

        if feats is None:                               # a step without images: the tower's adapters get zeros
            (loss, (m, tok_all_ok, ntok)), g = jax.value_and_grad(lambda t: loss_fn(t, None), has_aux=True)(trainable)
            g_vis = jax.tree_util.tree_map(jnp.zeros_like, vlora)
        else:
            (loss, (m, tok_all_ok, ntok)), (g, g_feats) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
                trainable, feats)
            g_vis = self._vision_grad_all(frozen, vlora, batch, n_buckets, precision,
                                          lax.stop_gradient(g_feats).astype(jnp.promote_types(g_feats.dtype,
                                                                                               jnp.float32)), mids)
        grads = {"lora": dict(g["lora"], visual=g_vis), "log_logit_scale": g["log_logit_scale"]}
        if "kd_head" in g:
            grads["kd_head"] = g["kd_head"]
        return m, tok_all_ok, ntok, grads

    def _grads_single_pass(self, state: OpenEmbedTrainState, frozen, batch, n_buckets: int, precision: str,
                           llm_module=None):
        if self.vision_lora_scale and not self.vision_lora_freeze:
            return self._grads_single_pass_adapted(state, frozen, batch, n_buckets, precision, llm_module)

        def loss_fn(trainable):
            emb, tok_ok, ntok = self._embed_all(frozen, trainable["lora"], batch, n_buckets, precision, llm_module)
            loss, m = self._loss(emb, batch, trainable["log_logit_scale"], trainable.get("kd_head"))
            return loss, (m, jnp.all(tok_ok), jnp.sum(ntok))

        (loss, (m, tok_all_ok, ntok)), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.trainable)
        return m, tok_all_ok, ntok, grads

    def _grads_gradcache(self, state: OpenEmbedTrainState, frozen, batch, n_buckets: int, precision: str, n_micro: int,
                         llm_module=None, stash: int = 0):
        """GradCache (Gao et al. 2021) over ``n_micro`` bin groups per chip; the frozen vision tower runs once.

        pass 1  embeddings of every micro-batch without gradients -> the global embedding table E (every document lives in
                exactly one micro-batch: its bin's group);
        loss    value_and_grad of the global InfoNCE w.r.t. (E, log logit scale) -> dL/dE;
        pass 2  per micro-batch: gradient of <stop_gradient(dL/dE masked to its documents), E_m(lora)> w.r.t. the LoRA
                tree (recomputed forward + backward, per-layer remat as usual), accumulated over micro-batches.
        Both passes are ``lax.scan``s, so only one micro-batch's activations are alive at a time. Equal to the single-pass
        loss and gradient up to floating-point summation order (tests/test_train_step.py).

        ``stash`` = k (-1 = all): micro-batches 0..k-1 keep every layer's input from pass 1 (``_llm_collect_all``) and
        their pass 2 is per-layer recompute + backward from it (``_llm_stash_grad_all``) -- no second forward. The
        remaining micro-batches run exactly as above (tests/test_gradcache_stash.py)."""
        ids, seg, pos = batch["input_ids"], batch["segment_ids"], batch["position_ids"]
        vti, dpos = batch["vision_token_index"], batch["doc_pos"]
        n_dev, bps, L = ids.shape
        if bps % n_micro:
            raise ValueError(f"bins per chip {bps} not divisible by n_micro {n_micro} (use pad_bins_for_micro)")
        bpm = bps // n_micro
        lora, vlora = self.split_lora(state.trainable["lora"])
        if vlora is not None and not self.vision_lora_freeze:
            feats, mids = self._vision_all_adapted(frozen, batch, n_buckets, precision, vlora)
        else:                                           # frozen tower, or frozen adapters (forward only, no mids)
            feats, mids = self._vision_all(frozen, batch, n_buckets, precision, vlora), ()
        # the tower's adapters receive a gradient in this step (never when they are frozen)
        adapt = vlora is not None and not self.vision_lora_freeze and feats is not None

        def micro(m):
            lo = m * bpm
            dp = jnp.where((dpos >= lo * L) & (dpos < (lo + bpm) * L), dpos - lo * L, -1)
            return (lax.dynamic_slice_in_dim(ids, lo, bpm, axis=1), lax.dynamic_slice_in_dim(seg, lo, bpm, axis=1),
                    lax.dynamic_slice_in_dim(pos, lo, bpm, axis=2), dp,
                    lax.dynamic_slice_in_dim(vti, lo, bpm, axis=1))

        rep = NamedSharding(self.mesh, P())
        H = self.qcfg.text_config.hidden_size
        n_docs = n_dev * dpos.shape[1]

        # Pass 1 accumulates E PER CHIP ([n_devices, Dm, H], sharded) and gathers once after the scan: every chip's
        # rows get the same additions in the same order as the replicated version did (bitwise the same E), but the
        # micro-batches no longer end in a cross-chip collective, so chips with less vision work do not wait for the
        # slowest one at every micro-batch (2026-09-25; trace7 it2i_large: 0.8 s/step of scalar all-reduce waits).
        Dm = dpos.shape[1]
        dsh = NamedSharding(self.mesh, self._data)

        def fwd_body(E, m):
            i, s, p, dp, v = micro(m)
            emb, tok_ok, ntok = self._llm_all(frozen["llm"], lora, i, s, p, dp, v, feats, llm_module, gather=False)
            return E + jnp.where((dp >= 0)[..., None], emb, 0), (tok_ok, ntok)

        k = n_micro if stash < 0 else min(int(stash), n_micro)
        if k and (self.fsdp or "slice" in self.mesh.axis_names):
            # the stash paths (model_tpu.llm_forward_collect / llm_lora_grad_from_stash) apply whole-copy layers and
            # would need gathers of their own; and at the sizes FSDP is for a stashed micro-batch does not fit (every
            # layer's activations of it: per token 6.7x the 2B's for Qwen3.5-27B)
            raise NotImplementedError("the GradCache pass-1 stash with FSDP or on the 2-D mesh (use stash 0)")

        def fwd_stash_body(carry, m):
            E, sins, sh = carry
            i, s, p, dp, v = micro(m)
            emb, tok_ok, ntok, sins, sh = self._llm_collect_all(frozen["llm"], lora, i, s, p, dp, v, feats, sins, sh, m,
                                                                gather=False)
            return (E + jnp.where((dp >= 0)[..., None], emb, 0), sins, sh), (tok_ok, ntok)

        edt = jnp.promote_types(self.compute_dtype, jnp.float32)          # == the readout's l2_normalize_f32 dtype
        E0 = lax.with_sharding_constraint(jnp.zeros((n_dev, Dm, H), edt), dsh)
        if k == 0:
            E, (tok_oks, ntoks) = lax.scan(fwd_body, E0, jnp.arange(n_micro))
        else:
            # the stash is allocated once and filled in place (a loop carry); pass 2 reads it through a closure
            shp_i, shp_h = self.stash_shapes(ids[:, :bpm], k)
            sdat = NamedSharding(self.mesh, P(None, "data"))
            s0 = (lax.with_sharding_constraint(jnp.zeros(shp_i, self.compute_dtype), sdat),
                  lax.with_sharding_constraint(jnp.zeros(shp_h, self.compute_dtype), sdat))
            (E, stash_ins, stash_h), (ok_s, nt_s) = lax.scan(fwd_stash_body, (E0,) + s0, jnp.arange(k))
            if k < n_micro:
                E, (ok_r, nt_r) = lax.scan(fwd_body, E, jnp.arange(k, n_micro))
                ok_s, nt_s = jnp.concatenate([ok_s, ok_r]), jnp.concatenate([nt_s, nt_r])
            tok_oks, ntoks = ok_s, nt_s
        E = lax.with_sharding_constraint(E, rep).reshape(n_docs, H)      # the ONE all-gather of pass 1
        E = lax.stop_gradient(E)

        head = state.trainable.get("kd_head")      # feature distillation: the head's gradient comes from the loss pass

        def loss_E(E_, log_scale, head_=None):
            return self._loss(E_, batch, log_scale, head_)

        if head is None:
            (loss, m), (gE, g_scale) = jax.value_and_grad(loss_E, argnums=(0, 1), has_aux=True)(
                E, state.trainable["log_logit_scale"])
            g_head = None
        else:
            (loss, m), (gE, g_scale, g_head) = jax.value_and_grad(loss_E, argnums=(0, 1, 2), has_aux=True)(
                E, state.trainable["log_logit_scale"], head)
        gE = lax.stop_gradient(gE)

        def bwd_body(acc, m):
            i, s, p, dp, v = micro(m)
            ct = jnp.where((dp >= 0).reshape(-1)[:, None], gE, 0)

            def f(lo_tree):
                emb, _, _ = self._llm_all(frozen["llm"], lo_tree, i, s, p, dp, v, feats, llm_module)
                return jnp.sum(emb * ct)
            g = jax.grad(f)(lora)
            return jax.tree_util.tree_map(jnp.add, acc, g), None

        def bwd_stash_body(acc, m):
            i, s, p, dp, v = micro(m)
            ct = jnp.where((dp >= 0).reshape(-1)[:, None], gE, 0)
            g = self._llm_stash_grad_all(frozen["llm"], lora, i, s, p, dp, stash_ins, stash_h, m, ct)
            return jax.tree_util.tree_map(jnp.add, acc, g), None

        acc0 = jax.tree_util.tree_map(jnp.zeros_like, lora)
        if self.fsdp:                       # the accumulator holds split gradients: keep it split from the start
            acc0 = self._constrain(acc0)
        if adapt:
            # the same two scans, each carrying the cotangent of the vision features next to the LoRA gradient
            F_, Hf = feats.shape[1], feats.shape[2]

            def bwd_body_v(carry, m):
                acc, gf = carry
                i, s, p, dp, v = micro(m)
                ct = jnp.where((dp >= 0).reshape(-1)[:, None], gE, 0)

                def f(lo_tree, feats_):
                    emb, _, _ = self._llm_all(frozen["llm"], lo_tree, i, s, p, dp, v, feats_, llm_module)
                    return jnp.sum(emb * ct)
                g, gfm = jax.grad(f, argnums=(0, 1))(lora, feats)
                return (jax.tree_util.tree_map(jnp.add, acc, g), gf + gfm.astype(gf.dtype)), None

            def bwd_stash_body_v(carry, m):
                acc, gf = carry
                i, s, p, dp, v = micro(m)
                ct = jnp.where((dp >= 0).reshape(-1)[:, None], gE, 0)
                g, gfm = self._llm_stash_grad_all(frozen["llm"], lora, i, s, p, dp, stash_ins, stash_h, m, ct,
                                                  vti=v, n_features=F_)
                return (jax.tree_util.tree_map(jnp.add, acc, g), gf + gfm.astype(gf.dtype)), None

            # summed in float32 (float64 in the exactness tests): a bf16 sum over micro-batches would drop small terms
            gf0 = lax.with_sharding_constraint(jnp.zeros((n_dev, F_, Hf), edt), dsh)
            if k == 0:
                (g_lora, g_feats), _ = lax.scan(bwd_body_v, (acc0, gf0), jnp.arange(n_micro))
            else:
                (g_lora, g_feats), _ = lax.scan(bwd_stash_body_v, (acc0, gf0), jnp.arange(k))
                if k < n_micro:
                    (g_lora, g_feats), _ = lax.scan(bwd_body_v, (g_lora, g_feats), jnp.arange(k, n_micro))
            g_vis = self._vision_grad_all(frozen, vlora, batch, n_buckets, precision, lax.stop_gradient(g_feats),
                                          mids)
            grads = {"lora": dict(g_lora, visual=g_vis), "log_logit_scale": g_scale}
            if g_head is not None:
                grads["kd_head"] = g_head
            return m, jnp.all(tok_oks), jnp.sum(ntoks), grads
        if k == 0:
            g_lora, _ = lax.scan(bwd_body, acc0, jnp.arange(n_micro))
        else:
            g_lora, _ = lax.scan(bwd_stash_body, acc0, jnp.arange(k))
            if k < n_micro:
                g_lora, _ = lax.scan(bwd_body, g_lora, jnp.arange(k, n_micro))
        if vlora is not None:                           # adapters in the tower, no image in this step
            g_lora = dict(g_lora, visual=jax.tree_util.tree_map(jnp.zeros_like, vlora))
        grads = {"lora": g_lora, "log_logit_scale": g_scale}
        if g_head is not None:
            grads["kd_head"] = g_head
        return m, jnp.all(tok_oks), jnp.sum(ntoks), grads

    def resolve_stash(self, n_micro: int, stash: Optional[int] = None) -> int:
        """Stashed micro-batch count of a program: None = ``mcfg.gradcache_stash``; -1 = all; 0 for single pass."""
        stash = self.mcfg.gradcache_stash if stash is None else int(stash)
        if stash < -1:
            raise ValueError(f"stash {stash}")
        return 0 if n_micro == 1 else (n_micro if stash < 0 else min(stash, n_micro))

    def grads(self, state: OpenEmbedTrainState, frozen, batch, n_buckets: int, precision: str, n_micro: int,
              llm_module=None, stash: Optional[int] = None):
        """(metrics, token check, n tokens, grads) of one step -- THE dispatch the train step uses (single pass for
        n_micro 1, else GradCache with the resolved stash); benches that compare gradients must call this too."""
        if n_micro == 1:
            return self._grads_single_pass(state, frozen, batch, n_buckets, precision, llm_module)
        return self._grads_gradcache(state, frozen, batch, n_buckets, precision, n_micro, llm_module,
                                     stash=self.resolve_stash(n_micro, stash))

    def train_step(self, arrays_signature: Tuple, keys: Sequence[str], n_micro: int = 1,
                   remat_policy: Optional[str] = None, stash: Optional[int] = None):
        """``remat_policy`` overrides the factory's per-layer remat policy for this program (None = the default);
        ``stash`` the GradCache pass-1 stash (None = ``mcfg.gradcache_stash``; ignored when n_micro == 1)."""
        pol = remat_policy or self.mcfg.remat_policy
        stash = self.resolve_stash(n_micro, stash)
        key = self.program_key(arrays_signature, n_micro, pol, stash)
        fn = self._exec.get(key) or self._train.get(key)
        if fn is not None:
            return fn
        llm_module = self.llm_for(pol)
        n_buckets = _n_buckets(set(keys))
        ocfg, tx = self.ocfg, self.tx
        precision = self.mcfg.vision_precision
        if n_micro < 1:
            raise ValueError("n_micro must be >= 1")

        def step(state: OpenEmbedTrainState, frozen, batch):
            m, tok_all_ok, ntok, grads = self.grads(state, frozen, batch, n_buckets, precision, n_micro, llm_module,
                                                    stash=stash)
            if self.lora_freeze and "blocks" in grads["lora"]:      # 2026-10-29: frozen adapters: no gradient at all
                grads["lora"] = dict(grads["lora"], blocks=jax.tree_util.tree_map_with_path(
                    lambda p, g: jnp.zeros_like(g) if ST_leaf_name(p) in ST.ADAPTER_LEAVES else g, grads["lora"]["blocks"]))
            gnorm = global_norm(grads)
            finite = jnp.all(jnp.asarray([jnp.all(jnp.isfinite(g)) for g in jax.tree_util.tree_leaves(grads)]))
            new_state, upd = apply_update(state, grads, tx, ocfg, freeze_vision=self.vision_lora_freeze,
                                          freeze_lora=self.lora_freeze)
            if self.fsdp:                   # the next step expects the state laid out as placed (no resharding, no
                new_state = self._constrain(new_state)       # second program for a different input sharding)
            out = dict(m)
            out.update(upd)
            lls_new, g_lls = new_state.trainable["log_logit_scale"], grads["log_logit_scale"]
            if lls_new.ndim == 1:                       # per-task-group temperatures: report this step's group
                grp = batch[SCALE_GROUP_KEY][0]
                out.update(logit_scale_groups=jnp.exp(lls_new), task_group=grp)
                lls_new, g_lls = lls_new[grp], g_lls[grp]
            out.update(grad_norm=gnorm, grads_finite=finite, emb_token_ok=tok_all_ok, tokens=ntok,
                       logit_scale=jnp.exp(lls_new),
                       log_logit_scale=lls_new,
                       rows_valid=jnp.sum(batch["row_valid"], dtype=jnp.int32),
                       cols_valid=jnp.sum(batch["c_valid"], dtype=jnp.int32),
                       cols_explicit=jnp.sum(batch["c_is_explicit"] & batch["c_valid"], dtype=jnp.int32),
                       grad_norm_lora_B=global_norm([v for p, v in _flat(grads["lora"]) if p[-1] == "lora_B"]),
                       grad_log_logit_scale=g_lls, opt_step=new_state.step,
                       n_micro=jnp.asarray(n_micro, jnp.int32))
            if "visual" in grads["lora"]:
                out.update(grad_norm_vision_lora=global_norm(grads["lora"]["visual"]))
            if "kd_head" in grads:
                out.update(grad_norm_kd_head=global_norm(grads["kd_head"]))
            if ST.llm_delta_leaves(grads["lora"]):     # 2026-10-29: the LLM's full-rank deltas
                out.update(grad_norm_llm_delta=global_norm([v for p, v in _flat(grads["lora"]) if p[-1] == ST.DELTA_LEAF]))
            return new_state, out

        fn = jax.jit(step, donate_argnums=(0,))
        self._train[key] = fn
        return fn

    def program_key(self, arrays_signature: Tuple, n_micro: int, remat_policy: Optional[str], stash: Optional[int]):
        pol = remat_policy or self.mcfg.remat_policy
        stash = self.resolve_stash(n_micro, stash)
        key = (arrays_signature, int(n_micro), pol) + ((stash,) if stash else ())
        if self.fsdp:                       # off: the key every stored program has
            key = key + (("fsdp", self.n_data, int(self.fsdp_min_elements)),)
        return key

    def has_executable(self, arrays_signature: Tuple, n_micro: int, remat_policy: Optional[str], stash: Optional[int]):
        return self.program_key(arrays_signature, n_micro, remat_policy, stash) in self._exec

    def precompile(self, arrays_signature: Tuple, keys: Sequence[str], n_micro: int, remat_policy: Optional[str],
                   stash: Optional[int], state_abs, frozen_abs, batch_abs):
        """Lower + compile the train program for these static shapes NOW (a persistent-cache hit or a cold compile)
        and keep the executable: the first real call of that program then skips trace + lower + cache load
        (2026-09-25: 15-25 s per program even with a warm cache, ~15 min of every launch). ``train_step`` returns the
        executable for the same key. The abstract arguments must carry the shardings the real ones will have
        (replicated state / frozen, ``P("data")`` batch, as ``replicate_tree`` / ``put_host_batch`` produce)."""
        fn = self.train_step(arrays_signature, keys, n_micro=n_micro, remat_policy=remat_policy, stash=stash)
        key = self.program_key(arrays_signature, n_micro, remat_policy, stash)
        if key in self._exec:
            return self._exec[key]
        comp = fn.lower(state_abs, frozen_abs, batch_abs).compile()
        self._exec[key] = comp
        return comp

    def export_program(self, arrays_signature: Tuple, keys: Sequence[str], n_micro: int, remat_policy: Optional[str],
                       stash: Optional[int], state_abs, frozen_abs, batch_abs):
        """``jax.export`` the train program for these abstract inputs -> (blob bytes, trees bytes) for a ProgramStore.
        Exported FLAT (leaves in / leaves out): the state / optimizer pytrees hold types jax.export cannot serialize.
        Costs one trace + lower, exactly what the first jit call would have cost; ``install_exported`` then runs it.
        The abstract inputs must carry the real shardings (replicated state / frozen, ``P("data")`` batch)."""
        import pickle
        from jax import export
        fn = self.train_step(arrays_signature, keys, n_micro=n_micro, remat_policy=remat_policy, stash=stash)
        step_fn = getattr(fn, "__wrapped__", None)
        if step_fn is None:
            raise RuntimeError("export_program: this program is already an installed executable")
        lst, tst = jax.tree_util.tree_flatten(state_abs)
        lfr, tfr = jax.tree_util.tree_flatten(frozen_abs)
        ldev, tdev = jax.tree_util.tree_flatten(batch_abs)
        n_st, n_fr = len(lst), len(lfr)
        out_tree = {}

        def flat_step(*leaves):
            st_ = jax.tree_util.tree_unflatten(tst, leaves[:n_st])
            fr_ = jax.tree_util.tree_unflatten(tfr, leaves[n_st:n_st + n_fr])
            dv_ = jax.tree_util.tree_unflatten(tdev, leaves[n_st + n_fr:])
            out_leaves, out_tree["def"] = jax.tree_util.tree_flatten(step_fn(st_, fr_, dv_))
            return tuple(out_leaves)

        exp = export.export(jax.jit(flat_step))(*(lst + lfr + ldev))
        trees = pickle.dumps({"in": (tst, tfr, tdev), "out": out_tree["def"], "n_state": n_st, "n_frozen": n_fr,
                              "n_in": len(lst) + len(lfr) + len(ldev)})
        return bytes(exp.serialize()), trees       # bytes, not the bytearray serialize() gives (GCS upload rejects it)

    def install_exported(self, arrays_signature: Tuple, n_micro: int, remat_policy: Optional[str], stash: Optional[int],
                         blob: bytes, trees: bytes):
        """Deserialize an exported program and make ``train_step`` hand it out for this key. The returned callable
        has the jit's signature (state, frozen, batch) -> (new_state, metrics) and donates the state."""
        import pickle
        from jax import export
        key = self.program_key(arrays_signature, n_micro, remat_policy, stash)
        exp = export.deserialize(blob)
        t = pickle.loads(trees)
        tst, tfr, tdev = t["in"]
        tout, n_st = t["out"], int(t["n_state"])
        call = jax.jit(exp.call, donate_argnums=tuple(range(n_st)))

        def run(state, frozen, batch):
            ls, ts = jax.tree_util.tree_flatten(state)
            lf, tf = jax.tree_util.tree_flatten(frozen)
            ld, td = jax.tree_util.tree_flatten(batch)
            if ts != tst or tf != tfr or td != tdev:
                raise ValueError("exported program: the input tree structure differs from the exported one")
            return jax.tree_util.tree_unflatten(tout, call(*(ls + lf + ld)))

        run.exported = exp
        run.lower = lambda state, frozen, batch: call.lower(*(jax.tree_util.tree_leaves(state) + jax.tree_util.tree_leaves(frozen)
                                                              + jax.tree_util.tree_leaves(batch)))
        self._exec[key] = run
        return run

    def forward(self, arrays_signature: Tuple, keys: Sequence[str], *, with_lora: bool,
                vision_precision: Optional[str] = None):
        key = (arrays_signature, with_lora, vision_precision)
        fn = self._fwd.get(key)
        if fn is not None:
            return fn
        n_buckets = _n_buckets(set(keys))
        precision = vision_precision or self.mcfg.vision_precision

        def fwd(frozen, lora, batch):
            emb, tok_ok, ntok = self._embed_all(frozen, lora if with_lora else None, batch, n_buckets, precision)
            return emb, jnp.all(tok_ok)

        fn = jax.jit(fwd)
        self._fwd[key] = fn
        return fn


def _flat(tree, prefix=()):
    if isinstance(tree, Mapping):
        for k, v in tree.items():
            yield from _flat(v, prefix + (k,))
    else:
        yield prefix, tree


def pop_queue_outputs(m: Dict[str, Any], mesh: Mesh) -> Dict[str, np.ndarray]:
    """Take the queue entries (``QUEUE_OUT_PREFIX`` keys) out of a step's outputs, IN PLACE, and return THIS host's rows
    of them as numpy, keyed zq / zc / ck / qk / ok: the rows this host put into the batch (row-sharded on ``data``).
    {} when the step produced none. Call it before ``metrics_to_host`` (which cannot fetch a sharded array)."""
    keys = [k for k in m if k.startswith(QUEUE_OUT_PREFIX)]
    if not keys:
        return {}
    glob = {k[len(QUEUE_OUT_PREFIX):]: m.pop(k) for k in keys}
    loc = multihost_utils.global_array_to_host_local_array(glob, mesh, {k: batch_spec(mesh) for k in glob})
    return {k: np.asarray(v) for k, v in loc.items()}


def metrics_to_host(m: Mapping[str, Any]) -> Dict[str, Any]:
    out = {}
    for k, v in m.items():
        a = np.asarray(v)
        if a.ndim == 0:
            out[k] = a.item()
        else:
            out[k] = a.tolist()
    return out
