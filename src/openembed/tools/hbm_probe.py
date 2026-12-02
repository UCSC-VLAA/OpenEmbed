"""Compile-only HBM probe: how much memory does a training program need, WITHOUT running it?

For each case ``geometry:n_micro:remat_policy:attention_impl`` it builds the production train step (the same
``StepFactory`` / ``TrainModelConfig`` / ``LossConfig`` / optimizer that ``trainer`` builds from the SAME argument
defaults), lowers it with abstract inputs of the geometry's static shapes, compiles it, and reports XLA's compiled
memory analysis (arguments, outputs, aliased, temporaries, generated code) -- or, when the compiler refuses, the
requirement it printed. No data, no weights on device, no step executed.

Topology. By default the program is compiled for the whole v5p-64 slice (``--topology v5p:2x4x4``, 8 hosts x 4 chips)
through ``jax.experimental.topologies`` compile-only devices: the per-chip program is then exactly the multi-host one,
the global InfoNCE batch (4096 rows, 8 x C columns) included, from ONE host. ``--topology local`` compiles for the
local devices instead (a single host's view: the loss is 8x smaller; CPU testing).

Why not ``memory_stats()`` of a running step: on TPU it counts argument and result buffers only
(measured), and a run needs data, weights on device and minutes per program.
What the compiled numbers do not include: other programs' executables resident in the same process (~0.5 GiB each,
measured 2026-09-23) and runtime scratch. A geometry is still signed off on a MEASURED peak before production.

    python src/openembed/tools/hbm_probe.py --weights W --hf_config C \
        --cases 'it2t_s__b36:1:nothing_saveable:xla_sdpa,it2t_s__b36:1:save_mlp:xla_sdpa' --out probe.jsonl
    a 5th field sets the GradCache pass-1 stash (0 off, -1 all): 't2i_doc__b176:4:nothing_saveable:splash_bf16ctx:-1'

FSDP (2026-10-18). With the trainer's ``--fsdp 1`` the frozen tree and the train state take the layout ``trainer``
gives them (``openembed.fsdp.tree_specs``: the decoder stack split over the topology's chips, ``--fsdp_min_elements`` as
there), so the totals are those of an FSDP run. The stash must then be 0 in every case (FSDP refuses it). Without the
flag nothing changes: whole copies, the programs every probe so far compiled. Other slices: ``--topology v5p:4x4x8``
(v5p-256), ``v6e:8x8`` / ``v6e:8x16`` (whether a v6e topology compiles on a v5p host is to be tried with one case).

The trainer's flags pass through (``--vision_attention vflash2 --vision_lora_rank 64 ...``): with ``--vision_lora_rank``
> 0 the programs are the ones with adapters in the tower, the tower's gradient included (2026-10-13).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import dataclasses
import json
import math
import os
import re
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion"), os.path.join(REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GIB = 1024 ** 3


def parse_cases(text: str):
    out = []
    for item in (t.strip() for t in text.split(",") if t.strip()):
        parts = item.split(":")
        if len(parts) not in (4, 5):
            raise SystemExit(f"case {item!r}: want geometry:n_micro:remat_policy:attention_impl[:gradcache_stash]")
        out.append(dict(geometry=parts[0], n_micro=int(parts[1]), remat=parts[2], attention=parts[3],
                        stash=int(parts[4]) if len(parts) == 5 else 0))
    return out


def abstract_batch(g, n_hosts: int, n_micro: int, mesh, teacher_dim: int = 0, queue_host: int = 0,
                   queue_dim: int = 0):
    """ShapeDtypeStructs of the GLOBAL batch ``put_host_batch`` builds from every host's ``prepare_host_batch``
    (+ ``pad_bins_for_micro``) for geometry ``g`` -- every array sharded on its leading axis over ``data``.
    ``teacher_dim`` > 0: the batch also carries the distillation arrays (t_row / t_col float16, t_row_ok / t_col_ok).
    ``queue_host`` > 0: + the cross-batch queue arrays, ``queue_host`` entries per host of width ``queue_dim``
    (openembed.xqueue)."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from openembed import model_tpu as MT

    S = int(g.n_shards)
    bps = int(g.n_bins) // S
    bps += (-bps) % int(n_micro)                                   # pad_bins_for_micro
    L, D, R, C = int(g.bin_len), int(g.max_docs), int(g.rows), int(g.cols)
    H = n_hosts
    shapes = {
        "input_ids": ((H * S, bps, L), np.int32), "segment_ids": ((H * S, bps, L), np.int32),
        "vision_token_index": ((H * S, bps, L), np.int32), "position_ids": ((H * S, 3, bps, L), np.int32),
        "doc_pos": ((H * S, D // S), np.int32),
        "row_valid": ((H * R,), np.bool_), "pos_cid": ((H * R,), np.int32), "q_key": ((H * R, 2), np.int32),
        "q_doc_g": ((H * R,), np.int32),
        "c_valid": ((H * C,), np.bool_), "c_key": ((H * C, 2), np.int32), "c_is_explicit": ((H * C,), np.bool_),
        "c_owner": ((H * C,), np.int32), "c_is_label_pool": ((H * C,), np.bool_), "c_doc_g": ((H * C,), np.int32),
    }
    if teacher_dim:
        shapes.update({"t_row": ((H * R, int(teacher_dim)), np.float16), "t_row_ok": ((H * R,), np.bool_),
                       "t_col": ((H * C, int(teacher_dim)), np.float16), "t_col_ok": ((H * C,), np.bool_)})
    if queue_host:
        import ml_dtypes
        from openembed.xqueue import QUEUE_KEY_WIDTH
        Qh, Dq, bf = int(queue_host), int(queue_dim), ml_dtypes.bfloat16
        shapes.update({"queue_zq": ((H * Qh, Dq), bf), "queue_zc": ((H * Qh, Dq), bf),
                       "queue_ck": ((H * Qh, QUEUE_KEY_WIDTH), np.int32), "queue_qk": ((H * Qh, QUEUE_KEY_WIDTH), np.int32),
                       "queue_valid": ((H * Qh,), np.bool_)})
    for k, (P_k, N_k) in enumerate(tuple(getattr(g, "vision_buckets", ()) or ())):
        n = int(N_k) // S
        shapes[MT.vision_slot_key(k, "u8")] = ((H * S, n, P_k, MT.PATCH_DIM_U8), np.uint8)
        shapes[MT.vision_slot_key(k, "npatch")] = ((H * S, n), np.int32)
        shapes[MT.vision_slot_key(k, "pos_idx")] = ((H * S, n, P_k, 4), np.int32)
        shapes[MT.vision_slot_key(k, "pos_w")] = ((H * S, n, P_k, 4), np.float32)
        shapes[MT.vision_slot_key(k, "rc")] = ((H * S, n, P_k, 2), np.int32)
    sh = NamedSharding(mesh, P("data"))
    return {k: jax.ShapeDtypeStruct(s, np.dtype(d), sharding=sh) for k, (s, d) in shapes.items()}


def local_signature(abstract, n_hosts: int):
    """What ``host_batch_signature`` sees on ONE host (the factory keys programs by it)."""
    return tuple(sorted((k, (int(v.shape[0]) // n_hosts,) + tuple(v.shape[1:]), str(np.dtype(v.dtype)))
                        for k, v in abstract.items()))


def requirement_from_error(msg: str):
    """TPU compiler OOM text -> required GiB, e.g. 'Used 98.07G of 95.74G hbm' / 'Program hbm requirement 98.07G'."""
    for pat in (r"Used\s+([0-9.]+)([GMK])\s+of\s+([0-9.]+)([GMK])\s+hbm", r"hbm requirement\s+([0-9.]+)([GMK])"):
        m = re.search(pat, msg)
        if m:
            v, u = float(m.group(1)), m.group(2)
            return v * {"G": 1.0, "M": 1 / 1024, "K": 1 / 1024 ** 2}[u]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)   # --weights is the trainer's
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--topology", default="v5p:2x4x4", help="compile-only TPU topology, or 'local'")
    ap.add_argument("--chips_per_host", default="2,2,1")
    ap.add_argument("--n_hosts", type=int, default=0, help="0 = from the topology (local: 1)")
    ap.add_argument("--threads", type=int, default=4, help="cases compiled concurrently (XLA compile drops the GIL)")
    ap.add_argument("--scale_rows", type=int, default=0, help="CPU testing: shrink geometries to this many rows")
    ap.add_argument("--hlo_dir", default="", help="also write each case's OPTIMIZED HLO text here (buffer hunting)")
    ap.add_argument("--weights_mode", choices=("file", "init"), default="file",
                    help="frozen-weight shapes from the converted file (exact) or from a fresh init (no read)")
    args, train_argv = ap.parse_known_args(argv)

    from openembed import trainer as TW
    targs = TW.build_parser().parse_args(train_argv)          # the trainer's own defaults for everything else
    import jax
    jax.config.update("jax_default_matmul_precision", targs.matmul_precision)
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from models.configuration_qwen3_5 import Qwen35Config
    import train_config_stage1 as C
    from openembed import lora as LO
    from openembed import model_tpu as MT
    from openembed import smoke_data as SD
    from openembed import state as ST
    from openembed import fsdp as FS
    from openembed import train_step as TS
    from openembed.losses import KDConfig, LossConfig, QueueConfig

    if args.topology == "local":
        devices = list(jax.devices())
        n_hosts = args.n_hosts or 1
    else:
        from jax.experimental import topologies
        cph = tuple(int(x) for x in args.chips_per_host.split(","))
        topo = topologies.get_topology_desc(topology_name=args.topology, platform="tpu", chips_per_host_bounds=cph)
        devices = list(topo.devices)
        n_hosts = args.n_hosts or (len(devices) // int(np.prod(cph)))
    mesh = Mesh(np.asarray(devices), ("data",))
    rep = NamedSharding(mesh, P())
    print(f"hbm_probe: {len(devices)} devices ({args.topology}), {n_hosts} hosts, jax {jax.__version__}", flush=True)

    os.environ["OPENEMBED_VISUAL_BUDGET"] = str(targs.visual_budget)
    os.environ["OPENEMBED_DOC_BUDGET"] = str(targs.doc_budget)
    from openembed.geometry import load_geometry_table
    table = load_geometry_table(targs.geometry_table or C.GEOMETRY_TABLE)
    if args.scale_rows:
        from openembed.registry import tier_bins
        table = {gid: SD.scale_geometry(g, args.scale_rows) for gid, g in table.items() if tier_bins(gid) is None}

    base_cfg = Qwen35Config.from_json_file(targs.hf_config)
    # the trainer's flags for the tower's adapters, distillation and the negative queue build what trainer builds
    # from them (2026-10-17; before, the probe compiled a frozen tower without distillation inputs whatever was passed)
    mcfg0 = MT.TrainModelConfig(attention_impl=targs.attention_impl, gdn_chunk_size=targs.gdn_chunk_size, remat=True,
                                gdn_impl=targs.gdn_impl, gdn_skip_dead=targs.gdn_skip_dead,
                                vision_attention=targs.vision_attention,
                                pool_latents=int(getattr(targs, "pool_latents", 0)),
                                pool_dim=int(getattr(targs, "pool_dim", 256)),
                                patch_norm=targs.patch_norm, remat_policy=targs.remat_policy,
                                remat_barrier=bool(getattr(targs, "remat_barrier", 0)),
                                scan_layers=not targs.no_scan, lora_rank=targs.lora_rank, lora_alpha=targs.lora_alpha,
                                llm_full=bool(getattr(targs, "llm_full", 0)),            # 2026-10-29
                                lora_freeze=bool(getattr(targs, "lora_freeze", 0)),
                                vision_precision=targs.vision_precision, vision_group=targs.vision_group,
                                **({"vision_lora_rank": targs.vision_lora_rank,          # as trainer builds it
                                    "vision_lora_alpha": targs.vision_lora_alpha,
                                    "vision_lora_group": targs.vision_lora_group,
                                    "vision_lora_blocks": targs.vision_lora_blocks,
                                    "vision_lora_keep_mid": bool(targs.vision_lora_keep_mid),
                                    "vision_lora_freeze": bool(targs.vision_lora_freeze)}
                                   if targs.vision_lora_rank else
                                   {"vision_full": True, "vision_lora_group": targs.vision_lora_group,
                                    "vision_lora_blocks": targs.vision_lora_blocks,
                                    "vision_lora_keep_mid": bool(targs.vision_lora_keep_mid)}
                                   if getattr(targs, "vision_full", 0) else {}))
    qcfg0 = MT.training_qwen35_config(base_cfg, mcfg0)

    # frozen base: shapes and dtypes only, never put on a device. "file" reads the converted weights (exactly what
    # trainer loads); "init" takes the shapes of a fresh init with the same dtype policy (no 4 GB read; CPU tests)
    t0 = time.time()
    to_abs = lambda x: jax.ShapeDtypeStruct(tuple(np.shape(x)), x.dtype, sharding=rep)
    if args.weights_mode == "file":
        from convert_qwen35_hf_to_flax import load_params
        params = ST.frozen_dtype_policy(load_params(targs.weights))
    else:
        from models.modeling_qwen3_5 import init_qwen35_params
        shapes = jax.eval_shape(lambda: init_qwen35_params(base_cfg, jax.random.PRNGKey(0)))
        # run the real dtype policy on empty stand-ins, then put the shapes back
        dts = ST.frozen_dtype_policy(jax.tree_util.tree_map(lambda a: np.zeros((0,), a.dtype), shapes))
        params = jax.tree_util.tree_map(lambda a, d: np.broadcast_to(np.zeros((), d.dtype), a.shape), shapes, dts)
    frozen_llm = {k: v for k, v in params.items() if k != "visual"}
    if mcfg0.scan_layers:
        frozen_llm = MT.stack_superblocks(frozen_llm, qcfg0.text_config)
    # FSDP: the split layout trainer places the frozen tree and the state in (whole copies without --fsdp)
    fsdp = bool(getattr(targs, "fsdp", 0))
    min_el = int(getattr(targs, "fsdp_min_elements", FS.MIN_SHARD_ELEMENTS))
    layout = lambda t: FS.tree_specs(t, len(devices), min_elements=min_el)                  # noqa: E731
    frozen_host = {"llm": frozen_llm, "visual": params["visual"]}
    if fsdp:
        frozen_abs = FS.abstract(frozen_host, mesh, layout(frozen_host))
        frozen_rep = FS.plan_report(frozen_host, layout(frozen_host), len(devices), min_elements=min_el)
    else:
        frozen_abs = jax.tree_util.tree_map(to_abs, frozen_host)
    del params, frozen_llm, frozen_host
    ocfg = ST.OptimConfig(peak_lr=targs.peak_lr, warmup_frac=targs.warmup_frac, total_steps=targs.total_steps,
                          weight_decay=targs.weight_decay, grad_clip=targs.grad_clip,
                          logit_scale_lr_mult=targs.logit_scale_lr_mult,
                          log_logit_scale_max=math.log(targs.logit_scale_max))
    hidden = int(qcfg0.text_config.hidden_size)
    teacher_dim = int(targs.teacher_dim) if targs.teacher_root else 0
    kd_head = ({"w": np.zeros((hidden, teacher_dim), np.float32)}
               if targs.teacher_root and targs.kd_feat_weight > 0 else None)
    tx = ST.make_optimizer(ocfg, kd_head=kd_head is not None, vision_full=bool(mcfg0.vision_full),
                           pool_head=bool(mcfg0.pool_latents), llm_full=bool(mcfg0.llm_full))

    def init_state():
        lora = LO.init_lora_params(qcfg0.text_config, jax.random.PRNGKey(0), scan_layers=mcfg0.scan_layers)
        if mcfg0.llm_full:                             # 2026-10-29: the LLM's full-rank deltas (and their Adam moments)
            lora = LO.merge_trees(lora, LO.init_llm_delta_params(qcfg0.text_config, scan_layers=mcfg0.scan_layers))
        if mcfg0.vision_lora_rank:
            lora = dict(lora, visual=LO.init_vision_lora_params(
                qcfg0.vision_config, jax.random.PRNGKey(7919), rank=mcfg0.vision_lora_rank,
                alpha=float(mcfg0.vision_lora_alpha or mcfg0.vision_lora_rank), init_scale=mcfg0.lora_init_scale,
                last_blocks=mcfg0.vision_lora_blocks))
        elif mcfg0.vision_full:                        # 2026-10-21: the full-rank deltas (and their Adam moments)
            lora = dict(lora, visual=LO.init_vision_delta_params(qcfg0.vision_config,
                                                                 last_blocks=mcfg0.vision_lora_blocks))
        if mcfg0.pool_latents:                         # 2026-10-22: the pooling head (and its Adam moments)
            lora = dict(lora, pool=LO.init_pool_head_params(hidden, 0, latents=mcfg0.pool_latents, dim=mcfg0.pool_dim))
        return ST.init_train_state(lora, ocfg, tx, kd_head=kd_head, head_lr_mult=targs.kd_head_lr_mult,
                                   vision_lr_mult=(float(targs.vision_lr_mult) if mcfg0.vision_full else None),
                                   llm_lr_mult=(float(getattr(targs, "llm_lr_mult", 1.0)) if mcfg0.llm_full else None))

    # shapes only: a rank-256 LoRA of a larger model and its Adam moments are never materialised on the host
    state_shapes = jax.eval_shape(init_state)
    if fsdp:
        state_abs = FS.abstract(state_shapes, mesh, layout(state_shapes))
        state_rep = FS.plan_report(state_shapes, layout(state_shapes), len(devices), min_elements=min_el)
    else:
        state_abs = jax.tree_util.tree_map(to_abs, state_shapes)
    n_trainable = sum(int(np.prod(x.shape)) for x in jax.tree_util.tree_leaves(state_abs.trainable))
    tau = lambda v: None if str(v).lower() in ("none", "off", "") else float(v)
    loss_cfg = LossConfig(tau_src=tau(targs.tau_src), tau_tgt=tau(targs.tau_tgt),
                          tau_tgt_explicit=bool(targs.tau_tgt_explicit),
                          mrl_dims=tuple(int(x) for x in targs.mrl_dims.split(",") if x))
    kd_cfg = KDConfig(weight=targs.kd_weight, tau_teacher=targs.kd_tau, mode=targs.kd_mode,
                      min_cols=targs.kd_min_cols, feat_weight=targs.kd_feat_weight,
                      feat_grad_scale=targs.kd_feat_grad_scale,
                      feat_gate=bool(targs.kd_feat_gate), dkd=bool(targs.kd_dkd), dkd_alpha=targs.kd_dkd_alpha,
                      dkd_beta=targs.kd_dkd_beta, fn_gate=bool(targs.kd_fn_gate), fn_margin=targs.kd_fn_margin,
                      fn_row_frac=targs.kd_fn_row_frac) if targs.teacher_root else None
    queue_host = int(targs.neg_queue_size) // n_hosts if targs.neg_queue_size else 0
    queue_cfg = QueueConfig(size=int(targs.neg_queue_size)) if queue_host else None
    model_rec = dict(hf_config=os.path.basename(os.path.dirname(os.path.abspath(targs.hf_config))) + "/"
                     + os.path.basename(targs.hf_config), hidden=hidden,
                     layers=int(qcfg0.text_config.num_hidden_layers), lora_rank=int(targs.lora_rank),
                     vision_lora_rank=int(mcfg0.vision_lora_rank), vision_lora_blocks=int(mcfg0.vision_lora_blocks),
                     vision_attention=mcfg0.vision_attention, teacher_dim=teacher_dim, queue_host=queue_host,
                     scale_rows=int(args.scale_rows), trainable_params=n_trainable,
                     frozen_gib=round(sum(int(np.prod(x.shape)) * np.dtype(x.dtype).itemsize
                                          for x in jax.tree_util.tree_leaves(frozen_abs)) / GIB, 3),
                     **({"fsdp": 1, "fsdp_min_elements": min_el,
                         "frozen_chip_gib": round(frozen_rep["per_chip_bytes"] / GIB, 3),
                         "state_gib": round(state_rep["total_bytes"] / GIB, 3),
                         "state_chip_gib": round(state_rep["per_chip_bytes"] / GIB, 3),
                         "frozen_bytes": int(frozen_rep["total_bytes"]), "frozen_chip_bytes": int(frozen_rep["per_chip_bytes"]),
                         "state_bytes": int(state_rep["total_bytes"]), "state_chip_bytes": int(state_rep["per_chip_bytes"])}
                        if fsdp else {}))
    print(f"hbm_probe: abstract weights/state ready ({time.time() - t0:.1f}s): {json.dumps(model_rec)}", flush=True)

    cases = parse_cases(args.cases)
    for c in cases:
        if c["geometry"] not in table:
            raise SystemExit(f"unknown geometry {c['geometry']}")
        if fsdp and c["stash"]:
            raise SystemExit(f"--fsdp 1 refuses the pass-1 stash: case {c['geometry']}:{c['n_micro']} has stash {c['stash']}")

    def one(c):
        g = table[c["geometry"]]
        mc = dataclasses.replace(mcfg0, remat_policy=c["remat"], attention_impl=c["attention"])
        qcfg = MT.training_qwen35_config(base_cfg, mc)
        fac = TS.StepFactory(qcfg=qcfg, mcfg=mc, loss_cfg=loss_cfg, ocfg=ocfg, tx=tx, mesh=mesh, kd_cfg=kd_cfg,
                             queue_cfg=queue_cfg, fsdp=fsdp, fsdp_min_elements=min_el)
        batch = abstract_batch(g, n_hosts, c["n_micro"], mesh, teacher_dim=teacher_dim, queue_host=queue_host,
                               queue_dim=hidden)
        rec = dict(c, n_bins=int(g.n_bins), bin_len=int(g.bin_len), tokens_per_chip=int(batch["input_ids"].shape[1])
                   * int(g.bin_len), topology=args.topology, **model_rec)
        t = time.time()
        try:
            fn = fac.train_step(local_signature(batch, n_hosts), batch.keys(), n_micro=c["n_micro"],
                                remat_policy=c["remat"], stash=c["stash"])
            low = fn.lower(state_abs, frozen_abs, batch)
            t_low = time.time()
            comp = low.compile()
            ma = comp.memory_analysis()
            if args.hlo_dir:
                os.makedirs(args.hlo_dir, exist_ok=True)
                name = f"{c['geometry']}_m{c['n_micro']}_{c['remat']}_{c['attention']}_s{c['stash']}.hlo.txt"
                with open(os.path.join(args.hlo_dir, name), "w") as fh:
                    fh.write(comp.as_text())
            f = {k: int(getattr(ma, k)) for k in ("argument_size_in_bytes", "output_size_in_bytes",
                                                   "alias_size_in_bytes", "temp_size_in_bytes",
                                                   "generated_code_size_in_bytes")}
            total = (f["argument_size_in_bytes"] + f["output_size_in_bytes"] - f["alias_size_in_bytes"]
                     + f["temp_size_in_bytes"] + f["generated_code_size_in_bytes"])
            rec.update(ok=True, total_gib=round(total / GIB, 3), temp_gib=round(f["temp_size_in_bytes"] / GIB, 3),
                       argument_gib=round(f["argument_size_in_bytes"] / GIB, 3), **f,
                       lower_s=round(t_low - t, 1), compile_s=round(time.time() - t_low, 1))
        except Exception as e:                                                  # noqa: BLE001
            msg = str(e)
            rec.update(ok=False, error=f"{type(e).__name__}: {msg[:20000]}", required_gib=requirement_from_error(msg),
                       compile_s=round(time.time() - t, 1))
        return rec

    with open(args.out, "a") as fo, cf.ThreadPoolExecutor(max_workers=max(1, args.threads)) as ex:
        for rec in ex.map(one, cases):
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            if rec["ok"]:
                print(f"{rec['geometry']:18s} micro {rec['n_micro']:2d} {rec['remat']:17s} {rec['attention']:13s} "
                      f"stash {rec['stash']:2d} tokens/chip {rec['tokens_per_chip']:7d}  total {rec['total_gib']:7.2f} GiB  "
                      f"temp {rec['temp_gib']:7.2f}  args {rec['argument_gib']:6.2f}  compile {rec['compile_s']:.0f}s",
                      flush=True)
            else:
                print(f"{rec['geometry']:18s} micro {rec['n_micro']:2d} {rec['remat']:17s} {rec['attention']:13s} "
                      f"FAILED required={rec['required_gib']} {rec['error'][:300]}", flush=True)


if __name__ == "__main__":
    main()
