"""FSDP of the decoder stack: which axis of every parameter leaf is split over the chips, how a host tree is put on
the devices split that way, and how per-chip code gathers a leaf back whole (2026-10-17, step 1 of the FSDP plan;
nothing in the train step uses it yet).

Why: the train step keeps the frozen base and the LoRA tree WHOLE on every chip (``train_step.replicate_tree``). For
Qwen3.5-27B the frozen decoder alone is 45 GiB a chip; split over the ``data`` axis it is 45 / n.

The rule looks at a leaf's path and shape only, so a parameter and its two Adam moments (same sub-path under
``mu`` / ``nu``, same shape) are always split alike:
  * only leaves under a ``blocks`` key and outside ``visual`` are split: the stacked decoder superblocks of the frozen
    tree (``frozen["llm"]["blocks"]``), of the LoRA tree (``trainable["lora"]["blocks"]``) and of the optimizer
    moments. The token embedding, the final norm, the vision tower and its adapters, the logit scale and every
    counter stay whole (replicated);
  * the leading axis of a ``blocks`` leaf is the superblock axis that ``lax.scan`` walks: never split;
  * among the other axes, the largest one divisible by n is split (ties: the last one); a leaf with fewer than
    ``MIN_SHARD_ELEMENTS`` elements stays whole (norms, ``A_log``, ``dt_bias``, the rank-clipped GDN a/b adapters);
  * a leaf that is large enough but has no axis divisible by n stays whole and is reported (:func:`plan_report`
    ``not_divisible``): none for Qwen3.5-2B, 9B and 27B at 32, 64, 128 or 256 chips (tests/test_fsdp.py).

Per-chip code receives the local block of a split leaf and calls :func:`gather` (``lax.all_gather(..., tiled=True)``
over ``axis_name``) right before using it. Under ``shard_map`` the transpose of that gather is a ``psum_scatter``: the
gradient of a split LoRA leaf comes back split, summed over the chips. With a mesh of several axes (multislice:
``("slice", "data")``) the split stays on ``data`` alone, so a leaf is whole again inside its slice and the
replication over ``slice`` turns into a ``psum`` of its gradient across slices.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

__all__ = ["AXIS", "MIN_SHARD_ELEMENTS", "path_names", "split_eligible", "leaf_axis", "leaf_spec", "tree_specs",
           "spec_axis", "drop_axis0", "gather", "gather_tree", "place", "abstract", "local_shape", "plan_report",
           "llm_forward_fsdp"]

AXIS = "data"
MIN_SHARD_ELEMENTS = 1 << 18          # 1 MiB in float32, 0.5 MiB in bf16: below that a leaf is not worth a collective


def path_names(path) -> Tuple[str, ...]:
    """jax key path -> plain names (dict keys, attribute names, sequence indices as strings)."""
    out = []
    for k in path:
        for attr in ("key", "name", "idx"):
            if hasattr(k, attr):
                out.append(str(getattr(k, attr)))
                break
        else:
            out.append(str(k))
    return tuple(out)


def split_eligible(names: Sequence[str]) -> bool:
    """A leaf of the stacked decoder superblocks (frozen, LoRA or an optimizer moment of a LoRA leaf)."""
    return "blocks" in names and "visual" not in names


def leaf_axis(shape: Sequence[int], n: int, *, stacked: bool = True,
              min_elements: int = MIN_SHARD_ELEMENTS) -> Tuple[Optional[int], bool]:
    """(axis to split over ``n`` chips or None, whether the leaf was large enough but had no divisible axis).
    ``stacked``: axis 0 is the superblock axis and is never split."""
    shape = tuple(int(d) for d in shape)
    if n <= 1 or int(np.prod(shape, dtype=np.int64)) < int(min_elements):
        return None, False
    first = 1 if stacked else 0
    best = None
    for ax in range(first, len(shape)):
        if shape[ax] % n == 0 and (best is None or shape[ax] >= shape[best]):
            best = ax
    return best, best is None


def leaf_spec(path, shape: Sequence[int], n: int, *, axis_name: str = AXIS,
              min_elements: int = MIN_SHARD_ELEMENTS):
    """PartitionSpec of one leaf: ``axis_name`` at the split axis, ``P()`` for a whole leaf."""
    from jax.sharding import PartitionSpec as P

    if not split_eligible(path_names(path)):
        return P()
    ax, _ = leaf_axis(shape, n, stacked=True, min_elements=min_elements)
    if ax is None:
        return P()
    return P(*([None] * ax + [axis_name]))


def tree_specs(tree, n: int, *, axis_name: str = AXIS, min_elements: int = MIN_SHARD_ELEMENTS):
    """The PartitionSpec tree of ``tree`` (arrays, numpy arrays or ShapeDtypeStructs) for ``n`` chips on
    ``axis_name``: the same structure, PartitionSpec leaves (shard_map ``in_specs``, ``NamedSharding``s)."""
    import jax

    return jax.tree_util.tree_map_with_path(
        lambda p, x: leaf_spec(p, np.shape(x), n, axis_name=axis_name, min_elements=min_elements), tree)


def spec_axis(spec, axis_name: str = AXIS) -> Optional[int]:
    """The axis a PartitionSpec splits over ``axis_name`` (None = whole)."""
    for ax, entry in enumerate(tuple(spec)):
        names = entry if isinstance(entry, tuple) else (entry,)
        if axis_name in names:
            return ax
    return None


def drop_axis0(specs):
    """Specs of stacked superblock leaves -> specs of one superblock's slice (``lax.scan`` takes axis 0 away; that
    axis is never split, so the split axis just moves down by one)."""
    import jax
    from jax.sharding import PartitionSpec as P

    def one(s):
        t = tuple(s)
        if t and t[0] is not None:
            raise ValueError(f"axis 0 (the superblocks) is split in {s}")
        return P(*t[1:])
    return jax.tree_util.tree_map(one, specs)


def gather(x, spec, axis_name: str = AXIS):
    """Inside ``shard_map``: the local block of a split leaf -> the whole leaf (a whole leaf is returned as it is).
    Call it inside the ``jax.checkpoint`` of the layer that uses the leaf, so that the backward gathers again
    instead of keeping every layer's gathered weights alive."""
    from jax import lax

    ax = spec_axis(spec, axis_name)
    if ax is None:
        return x
    return lax.all_gather(x, axis_name, axis=ax, tiled=True)


def gather_tree(tree, specs, axis_name: str = AXIS):
    import jax

    return jax.tree_util.tree_map(lambda x, s: gather(x, s, axis_name), tree, specs)


def place(tree, mesh, specs):
    """Host numpy tree -> global arrays split by ``specs`` (``NamedSharding(mesh, spec)``). Multi-host: every
    process passes the same tree and hands over only the blocks of its own devices (``make_array_from_callback``),
    as ``train_step.replicate_tree`` does for whole arrays."""
    import jax
    from jax.sharding import NamedSharding

    def one(x, spec):
        x = np.asarray(x)
        return jax.make_array_from_callback(x.shape, NamedSharding(mesh, spec), lambda idx: x[idx])
    return jax.tree_util.tree_map(one, tree, specs)


def abstract(tree, mesh, specs):
    """ShapeDtypeStructs carrying the split shardings (precompile, export, the HBM probe)."""
    import jax
    from jax.sharding import NamedSharding

    return jax.tree_util.tree_map(
        lambda x, s: jax.ShapeDtypeStruct(tuple(np.shape(x)), x.dtype, sharding=NamedSharding(mesh, s)), tree, specs)


def local_shape(shape: Sequence[int], spec, n: int, axis_name: str = AXIS) -> Tuple[int, ...]:
    """The block one chip holds."""
    out = [int(d) for d in shape]
    ax = spec_axis(spec, axis_name)
    if ax is not None:
        if out[ax] % n:
            raise ValueError(f"axis {ax} of {tuple(shape)} is not divisible by {n}")
        out[ax] //= n
    return tuple(out)


def plan_report(tree, specs, n: int, *, axis_name: str = AXIS, min_elements: int = MIN_SHARD_ELEMENTS,
                top: int = 5) -> Dict[str, Any]:
    """Bytes of ``tree`` per chip under ``specs``: total, split, whole; the largest whole leaves; the leaves that
    are eligible and large enough but have no axis divisible by ``n``."""
    import jax

    rows = []
    flat_s = jax.tree_util.tree_leaves(specs)
    for (p, x), s in zip(jax.tree_util.tree_flatten_with_path(tree)[0], flat_s):
        shape = tuple(np.shape(x))
        nbytes = int(np.prod(shape, dtype=np.int64)) * np.dtype(x.dtype).itemsize
        names = path_names(p)
        split = spec_axis(s, axis_name) is not None
        nodiv = split_eligible(names) and not split and leaf_axis(shape, n, min_elements=min_elements)[1]
        rows.append(("/".join(names), shape, nbytes, split, nodiv))
    split_b = sum(r[2] for r in rows if r[3])
    whole_b = sum(r[2] for r in rows if not r[3])
    whole = sorted((r for r in rows if not r[3]), key=lambda r: -r[2])
    return dict(n=int(n), leaves=len(rows), split_leaves=sum(1 for r in rows if r[3]), total_bytes=split_b + whole_b,
                split_bytes=split_b, whole_bytes=whole_b, per_chip_bytes=split_b // max(int(n), 1) + whole_b,
                largest_whole=[(r[0], r[1], r[2]) for r in whole[:top]],
                not_divisible=[(r[0], r[1]) for r in rows if r[4]])


# ----------------------------------------------------------------------------------------------------------------------
# the LLM of one shard with the decoder stack split (step 2 of the plan)
# ----------------------------------------------------------------------------------------------------------------------
def llm_forward_fsdp(llm, frozen_llm, lora, frozen_specs, lora_specs, input_ids, segment_ids, position_ids, doc_pos,
                     vision_features=None, vision_token_index=None, *, axis_name: str = AXIS):
    """``OpenEmbedQwen35LLM.__call__`` (``scan_layers=True``) for ONE shard, inside ``shard_map``, with the decoder stack
    split over ``axis_name``. ``frozen_llm`` / ``lora`` hold this chip's blocks (``lora`` may be None); ``frozen_specs``
    / ``lora_specs`` are the PartitionSpec trees of the WHOLE stacked trees (:func:`tree_specs`). Everything outside
    ``blocks`` (embedding, final norm) must be whole.

    The superblocks run under ``lax.scan`` as in the module; every decoder layer is one ``jax.checkpoint`` (the
    module's per-layer remat policy, ``prevent_cse=False`` as ``nn.remat`` inside a scan) whose body gathers that
    layer's frozen and LoRA leaves, merges them and applies the layer. Because the gather is INSIDE the checkpoint,
    the backward gathers again and no gathered weight is a residual: per chip only the split blocks and the layer
    inputs are kept, as for a whole-copy remat'd layer. The gradient of a split LoRA leaf comes back split (the
    transpose of the gather is a psum_scatter). Same layers, same order, same math as the module (the stash functions
    of ``openembed.model_tpu`` apply the same unbound layers). Returns (embeddings float32 [D, H], valid, token_ok,
    n_tokens)."""
    if lora is not None and "pool" in lora:
        raise NotImplementedError("the pooling head (--pool_latents) with FSDP: not wired (2026-10-22)")
    import jax
    from jax import lax

    from models.modeling_qwen3_5 import _remat_policy
    from openembed import model_tpu as MT
    from openembed.lora import merge_trees

    if not llm.scan_layers:
        raise NotImplementedError("FSDP needs scan_layers=True (stacked superblock params)")
    split_outside = [k for k, s in frozen_specs.items() if k != "blocks" and
                     any(spec_axis(x, axis_name) is not None for x in jax.tree_util.tree_leaves(s))]
    if split_outside or (lora is not None and set(lora) != {"blocks"}):
        raise NotImplementedError(f"split leaves outside the decoder blocks: {split_outside}; LoRA keys "
                                  f"{sorted(lora) if lora is not None else None}")
    t = llm.config.text_config
    whole = {k: v for k, v in frozen_llm.items() if k != "blocks"}
    h = llm.apply({"params": whole}, input_ids, vision_features, vision_token_index,
                  method=MT.OpenEmbedQwen35LLM.embed_inputs)
    aux, cos, sin = MT.layer_side_inputs(t, segment_ids, position_ids, llm.dtype)
    layers = MT.superblock_layers(t, llm.dtype)
    fz_specs = drop_axis0(frozen_specs["blocks"])
    lo_specs = drop_axis0(lora_specs["blocks"]) if lora is not None else None

    def make_layer(k):
        def layer_fn(fz, lo, h_, cos_, sin_, aux_, seg_):
            p = gather_tree(fz, fz_specs[f"layer_{k}"], axis_name)
            if lo is not None:
                p = merge_trees(p, gather_tree(lo, lo_specs[f"layer_{k}"], axis_name))
            return layers[k].apply({"params": p}, h_, cos_, sin_, aux_, seg_, None, None)
        if not t.remat:
            return layer_fn
        return jax.checkpoint(layer_fn, prevent_cse=bool(t.remat_prevent_cse), policy=_remat_policy(t.remat_policy))
    fns = [make_layer(k) for k in range(len(layers))]

    def superblock(h_, xs):
        fz_blk, lo_blk = xs
        for k, fn in enumerate(fns):
            h_ = fn(fz_blk[f"layer_{k}"], None if lo_blk is None else lo_blk[f"layer_{k}"], h_, cos, sin, aux,
                    segment_ids)
        return h_, None

    h, _ = lax.scan(superblock, h, (frozen_llm["blocks"], None if lora is None else lora["blocks"]))
    return llm.apply({"params": whole}, h, input_ids, segment_ids, doc_pos, method=MT.OpenEmbedQwen35LLM.readout)


# ----------------------------------------------------------------------------------------------------------------------
# report: python -m openembed.fsdp --hf_config local_qwen35_config/config_27b.json --n 32,64,128,256 --lora_rank 64
# ----------------------------------------------------------------------------------------------------------------------
def model_trees(hf_config: str, *, lora_rank: int = 64, lora_alpha: float = 0.0, vision_lora_rank: int = 64,
                vision_lora_alpha: float = 2.0, llm_full: bool = False):
    """Abstract (frozen, train state) trees the trainer would build for ``hf_config``: the frozen tree as the step
    receives it ({"llm": stacked superblocks + embed + norm, "visual": tower}, the trainer's dtype policy), the
    OpenEmbedTrainState with LoRA (and tower adapters) and the AdamW moments. Shapes only (``jax.eval_shape``)."""
    import jax

    from models.configuration_qwen3_5 import Qwen35Config
    from models.modeling_qwen3_5 import init_qwen35_params
    from openembed import lora as LO
    from openembed import model_tpu as MT
    from openembed import state as ST

    cfg = Qwen35Config.from_json_file(hf_config)
    mc = MT.TrainModelConfig(lora_rank=int(lora_rank), lora_alpha=float(lora_alpha or lora_rank),
                             vision_lora_rank=int(vision_lora_rank), vision_lora_alpha=float(vision_lora_alpha),
                             llm_full=bool(llm_full))
    q = MT.training_qwen35_config(cfg, mc)
    shapes = jax.eval_shape(lambda: init_qwen35_params(cfg, jax.random.PRNGKey(0)))
    dts = ST.frozen_dtype_policy(jax.tree_util.tree_map(lambda a: np.zeros((0,), a.dtype), shapes))
    shapes = jax.tree_util.tree_map(lambda a, d: jax.ShapeDtypeStruct(a.shape, d.dtype), shapes, dts)
    llm = jax.eval_shape(lambda t: MT.stack_superblocks({k: v for k, v in t.items() if k != "visual"},
                                                        q.text_config), shapes)
    frozen = {"llm": llm, "visual": shapes["visual"]}
    ocfg = ST.OptimConfig()
    tx = ST.make_optimizer(ocfg, llm_full=bool(llm_full))

    def init_state():
        lo = LO.init_lora_params(q.text_config, jax.random.PRNGKey(0), scan_layers=True)
        if llm_full:                                  # 2026-10-29: the LLM's full-rank deltas (and their Adam moments)
            lo = LO.merge_trees(lo, LO.init_llm_delta_params(q.text_config, scan_layers=True))
        if mc.vision_lora_rank:
            lo = dict(lo, visual=LO.init_vision_lora_params(q.vision_config, jax.random.PRNGKey(7919),
                                                            rank=mc.vision_lora_rank, alpha=mc.vision_lora_alpha))
        return ST.init_train_state(lo, ocfg, tx)
    return frozen, jax.eval_shape(init_state)


def main(argv=None):
    import argparse
    import json

    ap = argparse.ArgumentParser(description="per-chip bytes of the frozen tree and the train state under FSDP")
    ap.add_argument("--hf_config", action="append", required=True)
    ap.add_argument("--n", default="32,64,128,256")
    ap.add_argument("--lora_rank", type=int, default=64)
    ap.add_argument("--vision_lora_rank", type=int, default=64)
    ap.add_argument("--llm_full", type=int, default=0, help="1 = full-rank deltas on every LLM Linear (2026-10-29)")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)
    gib = 2 ** 30
    for cfg in args.hf_config:
        frozen, state = model_trees(cfg, lora_rank=args.lora_rank, vision_lora_rank=args.vision_lora_rank,
                                    llm_full=bool(args.llm_full))
        print(f"== {cfg} (LoRA rank {args.lora_rank}, tower LoRA rank {args.vision_lora_rank}"
              f"{', LLM full-rank deltas' if args.llm_full else ''})")
        for n in (int(x) for x in args.n.split(",")):
            rf = plan_report(frozen, tree_specs(frozen, n), n)
            rs = plan_report(state, tree_specs(state, n), n)
            if args.json:
                print(json.dumps(dict(config=cfg, n=n, frozen=rf, state=rs), default=str))
                continue
            print(f"  n={n:3d}  frozen {rf['total_bytes'] / gib:6.2f} GiB whole-copy, per chip "
                  f"{rf['per_chip_bytes'] / gib:5.2f} (split {rf['split_bytes'] / gib:6.2f} / {n}, whole "
                  f"{rf['whole_bytes'] / gib:4.2f})  |  state {rs['total_bytes'] / gib:5.2f} GiB, per chip "
                  f"{rs['per_chip_bytes'] / gib:5.2f}  |  not divisible: {len(rf['not_divisible']) + len(rs['not_divisible'])}")
        print("  largest whole frozen leaves:", [(p, s, f"{b / gib:.2f} GiB") for p, s, b in rf["largest_whole"][:3]])


if __name__ == "__main__":
    main()
