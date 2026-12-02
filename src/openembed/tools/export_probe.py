"""Can a train program be exported (jax.export), serialized, deserialized and called back -- bit for bit -- and how
much of a first call does that skip? A warm first call in production is trace ~18 s + lower ~9 s + cache load ~9 s +
first execution ~8 s per program (25 programs, 24 first calls = 19.6 min per launch / resume, 2026-09-26).

  tiny (CPU, the unit-test model):  JAX_PLATFORMS=cpu python3 src/openembed/tools/export_probe.py --mode tiny --geometry t2t
Reports: trace+lower and compile seconds of the plain jit; export (trace+lower) seconds and blob size; deserialize
seconds; lower+compile of jit(exported.call); whether the outputs (new state leaves + metrics) are bit-identical; the
custom-call targets in the exported module (Pallas kernels appear as tpu_custom_call on TPU)."""
from __future__ import annotations

import argparse
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
for _p in (os.path.join(REPO, "src"), os.path.join(REPO, "conversion"), os.path.join(REPO, "tests"), os.path.join(REPO, "configs")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def log(msg):
    print(f"[export_probe {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def abstract(tree):
    import jax
    return jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=x.sharding), tree)


def bits(x) -> np.ndarray:
    a = np.ascontiguousarray(np.asarray(x))
    return a.view(np.uint8).ravel()


def compare(name, a, b) -> int:
    import jax
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb), (name, len(la), len(lb))
    bad = 0
    for i, (x, y) in enumerate(zip(la, lb)):
        if not np.array_equal(bits(x), bits(y)):
            bad += 1
            if bad <= 3:
                xa, ya = np.asarray(x).astype(np.float64).ravel(), np.asarray(y).astype(np.float64).ravel()
                log(f"  {name}: leaf {i} differs: shape {np.shape(x)} max|d| {np.max(np.abs(xa - ya)):.3e}")
    log(f"{name}: {len(la)} leaves, {bad} differ -> {'BITWISE IDENTICAL' if bad == 0 else 'DIFFERENT'}")
    return bad


def custom_call_targets(exp) -> dict:
    text = exp.mlir_module()
    return dict(sorted(((t, text.count(f'call_target_name = "{t}"')) for t in set(re.findall(r'call_target_name = "([^"]+)"', text))),
                       key=lambda kv: -kv[1]))


def run_probe(fn, st, frozen, dev, tag: str, blob_dir: str = ""):
    """fn = the factory's donating jit. Returns (report dict). Consumes nothing (copies the state for the calls)."""
    import jax
    from jax import export

    rep = {}
    t0 = time.time(); low = fn.lower(st, frozen, dev); rep["jit_trace_lower_s"] = round(time.time() - t0, 2)
    t0 = time.time(); comp = low.compile(); rep["jit_compile_s"] = round(time.time() - t0, 2)
    log(f"[{tag}] plain jit: trace+lower {rep['jit_trace_lower_s']} s, compile {rep['jit_compile_s']} s")

    # export a FLAT function: the state / optimizer pytrees hold types jax.export cannot serialize (optax states,
    # the train-state dataclass); leaves in, leaves out, the tree structures stay on the Python side (the output
    # structure is pickled next to the blob so a later launch needs no trace to rebuild it).
    import pickle
    step_fn = getattr(fn, "__wrapped__", None) or getattr(fn, "_fun")
    lst, tst = jax.tree_util.tree_flatten(st); lfr, tfr = jax.tree_util.tree_flatten(frozen)
    ldev, tdev = jax.tree_util.tree_flatten(dev)
    n_st, n_fr = len(lst), len(lfr)
    out_tree = {}

    def flat_step(*leaves):
        st_ = jax.tree_util.tree_unflatten(tst, leaves[:n_st])
        fr_ = jax.tree_util.tree_unflatten(tfr, leaves[n_st:n_st + n_fr])
        dv_ = jax.tree_util.tree_unflatten(tdev, leaves[n_st + n_fr:])
        out_leaves, out_tree["def"] = jax.tree_util.tree_flatten(step_fn(st_, fr_, dv_))
        return tuple(out_leaves)

    flat_in = tuple(lst + lfr + ldev)
    try:
        t0 = time.time(); exp = export.export(jax.jit(flat_step))(*abstract(flat_in))
        rep["export_s"] = round(time.time() - t0, 2)
    except Exception as e:                                                       # noqa: BLE001
        log(f"[{tag}] export failed: {type(e).__name__}: {str(e)[:400]}")
        rep["export_ok"] = False
        return rep
    blob = exp.serialize()
    tree_blob = pickle.dumps((tst, tfr, tdev, out_tree["def"]))
    rep.update(export_ok=True, blob_mb=round(len(blob) / 1e6, 2), tree_blob_kb=round(len(tree_blob) / 1e3, 1),
               platforms=list(exp.platforms), nr_devices=exp.nr_devices, custom_calls=custom_call_targets(exp),
               n_in_leaves=len(flat_in), n_out_leaves=len(exp.out_avals))
    log(f"[{tag}] export {rep['export_s']} s, blob {rep['blob_mb']} MB (+ trees {rep['tree_blob_kb']} kB), platforms "
        f"{rep['platforms']}, devices {rep['nr_devices']}, leaves in/out {rep['n_in_leaves']}/{rep['n_out_leaves']}, "
        f"custom calls {rep['custom_calls']}")
    if blob_dir:
        os.makedirs(blob_dir, exist_ok=True)
        base = os.path.join(blob_dir, tag.replace("/", "_"))
        with open(base + ".bin", "wb") as fh:
            fh.write(blob)
        with open(base + ".trees.pkl", "wb") as fh:
            fh.write(tree_blob)
        log(f"[{tag}] blob written: {base}.bin")
    t0 = time.time(); exp2 = export.deserialize(blob); tst2, tfr2, tdev2, tout2 = pickle.loads(tree_blob)
    rep["deserialize_s"] = round(time.time() - t0, 3)
    donate = tuple(range(n_st))
    call_flat = jax.jit(exp2.call, donate_argnums=donate)
    t0 = time.time(); low2 = call_flat.lower(*flat_in); rep["call_lower_s"] = round(time.time() - t0, 2)
    t0 = time.time(); comp2_flat = low2.compile(); rep["call_compile_s"] = round(time.time() - t0, 2)
    log(f"[{tag}] deserialize {rep['deserialize_s']} s, jit(exported.call): lower {rep['call_lower_s']} s, "
        f"compile {rep['call_compile_s']} s")

    def comp2(st_, fr_, dv_):
        leaves = tuple(jax.tree_util.tree_leaves(st_) + jax.tree_util.tree_leaves(fr_) + jax.tree_util.tree_leaves(dv_))
        return jax.tree_util.tree_unflatten(tout2, comp2_flat(*leaves))

    copy = lambda t: jax.tree_util.tree_map(lambda x: x.copy(), t)           # both jits donate their state
    t0 = time.time(); new_a, m_a = comp(copy(st), frozen, dev); jax.block_until_ready((new_a, m_a)); rep["jit_first_exec_s"] = round(time.time() - t0, 2)
    t0 = time.time(); new_b, m_b = comp2(copy(st), frozen, dev); jax.block_until_ready((new_b, m_b)); rep["call_first_exec_s"] = round(time.time() - t0, 2)
    bad = compare(f"{tag} new state", new_a, new_b) + compare(f"{tag} metrics", m_a, m_b)
    rep["bitwise_identical"] = bad == 0
    rep["loss"] = float(np.asarray(m_a["loss"]))
    return rep


def real_context(targs, geometry_id: str):
    """The production model (weights, LoRA state, optimizer, factory) on this process's devices and a synthetic
    batch of ``geometry_id`` built like ``trainer --data synthetic`` (host 0 of 1)."""
    import dataclasses
    import jax
    from openembed import lora as LO
    from openembed import model_tpu as MT
    from openembed import smoke_data as SD
    from openembed import state as ST
    from openembed import train_step as TS
    from openembed.losses import LossConfig
    from openembed.packer import PAD_ID, StepPacker
    from openembed.geometry import load_geometry_table
    from models.configuration_qwen3_5 import Qwen35Config
    import train_config_stage1 as C
    from convert_qwen35_hf_to_flax import load_params

    shared = getattr(real_context, "shared", None)
    if shared is None:
        jax.config.update("jax_default_matmul_precision", targs.matmul_precision)
    os.environ["OPENEMBED_VISUAL_BUDGET"] = str(targs.visual_budget)
    os.environ["OPENEMBED_DOC_BUDGET"] = str(targs.doc_budget)
    table = load_geometry_table(targs.geometry_table or C.GEOMETRY_TABLE)
    base_cfg = Qwen35Config.from_json_file(targs.hf_config)
    mcfg = MT.TrainModelConfig(attention_impl=targs.attention_impl, gdn_chunk_size=targs.gdn_chunk_size, remat=True,
                               gdn_impl=targs.gdn_impl, gdn_skip_dead=targs.gdn_skip_dead,
                               vision_attention=targs.vision_attention,
                               patch_norm=targs.patch_norm, remat_policy=targs.remat_policy,
                               gradcache_stash=targs.gradcache_stash, scan_layers=not targs.no_scan,
                               lora_rank=targs.lora_rank, lora_alpha=targs.lora_alpha,
                               vision_precision=targs.vision_precision, vision_group=targs.vision_group)
    qcfg = MT.training_qwen35_config(base_cfg, mcfg)
    if shared is not None:
        fac, st, frozen, mesh = shared
    else:
        t0 = time.time()
        params = ST.frozen_dtype_policy(load_params(targs.weights))
        frozen_llm = {k: v for k, v in params.items() if k != "visual"}
        if mcfg.scan_layers:
            frozen_llm = MT.stack_superblocks(frozen_llm, qcfg.text_config)
        frozen_host = {"llm": frozen_llm, "visual": params["visual"]}
        mesh = TS.make_mesh()
        frozen = TS.replicate_tree(frozen_host, mesh)
        lora = LO.init_lora_params(qcfg.text_config, jax.random.PRNGKey(targs.seed), scan_layers=mcfg.scan_layers)
        ocfg = ST.OptimConfig(peak_lr=targs.peak_lr, warmup_frac=targs.warmup_frac, total_steps=targs.total_steps,
                              weight_decay=targs.weight_decay, grad_clip=targs.grad_clip,
                              logit_scale_lr_mult=targs.logit_scale_lr_mult)
        tx = ST.make_optimizer(ocfg)
        st = TS.replicate_tree(ST.init_train_state(lora, ocfg, tx), mesh)
        tau = lambda v: None if str(v).lower() in ("none", "off", "") else float(v)
        loss_cfg = LossConfig(tau_src=tau(targs.tau_src), tau_tgt=tau(targs.tau_tgt),
                              tau_tgt_explicit=bool(targs.tau_tgt_explicit),
                              mrl_dims=tuple(int(x) for x in targs.mrl_dims.split(",") if x))
        fac = TS.StepFactory(qcfg=qcfg, mcfg=mcfg, loss_cfg=loss_cfg, ocfg=ocfg, tx=tx, mesh=mesh)
        log(f"model ready on {len(jax.devices())} devices ({time.time() - t0:.0f}s): {targs.attention_impl} / {targs.gdn_impl} / "
            f"{targs.vision_attention}")
        real_context.shared = (fac, st, frozen, mesh)
    mb_map = {k: int(v) for k, v in (it.split(":") for it in targs.micro_batches_by_geometry.split(",") if it)}
    rp_map = {k.strip(): v.strip() for k, v in (it.split(":") for it in (targs.remat_policy_by_geometry or "").split(",") if it)}
    gs_map = {k.strip(): int(v) for k, v in (it.split(":") for it in (targs.gradcache_stash_by_geometry or "").split(",") if it)}
    g = table[geometry_id]
    kind = geometry_id.split("__")[0]
    if kind not in SD.LADDER_SPECS and kind.endswith("_s"):      # small-image variants share the base kind's spec
        kind = kind[:-2]
    spec = dataclasses.replace(SD.LADDER_SPECS[kind], image_budget=g.image_max_tokens)
    n_micro = mb_map.get(geometry_id, int(targs.micro_batches))

    def make_dev(step: int):
        rows = SD.synthetic_rows(spec, int(g.rows), seed=targs.seed, step=step, dataset_id=geometry_id)
        res = StepPacker(g).pack(step=step, dataset_id=geometry_id, rows=rows, n_carry=0, host_index=0, n_hosts=1)
        arrays, _ = MT.prepare_host_batch(res.batch, g, vision_config=qcfg.vision_config, host_index=0, n_hosts=1)
        if n_micro > 1:
            arrays = TS.pad_bins_for_micro(arrays, n_micro, pad_id=PAD_ID)
        return TS.put_host_batch(arrays, mesh), TS.host_batch_signature(arrays), res, arrays

    dev, sig, res, arrays = make_dev(0)
    remat = rp_map.get(geometry_id, mcfg.remat_policy)
    stash = gs_map.get(geometry_id, mcfg.gradcache_stash) if n_micro > 1 else 0
    fn = fac.train_step(sig, arrays.keys(), n_micro=n_micro, remat_policy=remat, stash=stash)
    log(f"program {geometry_id}: n_micro {n_micro} remat {remat} stash {stash} rows_valid "
        f"{int(res.batch['meta']['counts'].get('rows_valid', -1))}")
    fn.make_dev = lambda step: make_dev(step)[0]
    fn.program = (fac, sig, tuple(arrays.keys()), n_micro, remat, stash)
    return fn, st, frozen, dev


def run_warm(st, frozen, dev, tag: str, blob_dir: str, make_dev=None):
    """What a later launch would do for this program: read the blob, deserialize, lower + compile jit(call)
    (persistent-cache hit expected), run once."""
    import pickle
    import jax
    from jax import export
    base = os.path.join(blob_dir, tag.replace("/", "_"))
    rep = {}
    t0 = time.time()
    with open(base + ".bin", "rb") as fh:
        blob = fh.read()
    with open(base + ".trees.pkl", "rb") as fh:
        tst, tfr, tdev, tout = pickle.loads(fh.read())
    exp = export.deserialize(blob)
    rep["read_deserialize_s"] = round(time.time() - t0, 3)
    n_st = len(jax.tree_util.tree_leaves(st))
    flat_in = tuple(jax.tree_util.tree_leaves(st) + jax.tree_util.tree_leaves(frozen) + jax.tree_util.tree_leaves(dev))
    donate = () if os.environ.get("EXPORT_PROBE_NO_DONATE") else tuple(range(n_st))
    call_flat = jax.jit(exp.call, donate_argnums=donate)
    t0 = time.time(); low = call_flat.lower(*flat_in); rep["call_lower_s"] = round(time.time() - t0, 2)
    t0 = time.time(); comp = low.compile(); rep["call_compile_s"] = round(time.time() - t0, 2)
    t0 = time.time(); outs = comp(*flat_in); jax.block_until_ready(outs); rep["call_first_exec_s"] = round(time.time() - t0, 2)
    new_state, m = jax.tree_util.tree_unflatten(tout, outs)
    rep["loss"] = float(np.asarray(m["loss"]))
    n_rep = int(os.environ.get("EXPORT_PROBE_REPEAT", "0"))
    for i in range(n_rep):                                   # repeated calls with the chained state (the trainer's use)
        st_leaves = jax.tree_util.tree_leaves(new_state)
        if os.environ.get("EXPORT_PROBE_GC"):
            import gc
            gc.collect()
        dv = make_dev(i + 1) if (make_dev is not None and os.environ.get("EXPORT_PROBE_NEWBATCH")) else dev
        t0 = time.time()
        outs = call_flat(*(st_leaves + jax.tree_util.tree_leaves(frozen) + jax.tree_util.tree_leaves(dv)))
        jax.block_until_ready(outs)
        new_state, m = jax.tree_util.tree_unflatten(tout, outs)
        log(f"[{tag}] repeat {i + 1}: {time.time() - t0:.2f} s, loss {float(np.asarray(m['loss'])):.4f}, "
            f"step {int(np.asarray(new_state.step))}")
    rep["repeats_ok"] = n_rep
    rep["warm_total_s"] = round(rep["read_deserialize_s"] + rep["call_lower_s"] + rep["call_compile_s"] + rep["call_first_exec_s"], 2)
    log(f"[{tag}] WARM: read+deserialize {rep['read_deserialize_s']} s, lower {rep['call_lower_s']} s, compile "
        f"{rep['call_compile_s']} s, first exec {rep['call_first_exec_s']} s = {rep['warm_total_s']} s; loss {rep['loss']:.4f}")
    return rep


def run_interleave(targs, geometries, blob_dir: str, n_rounds: int = 2):
    """The trainer's situation: several exported programs installed in one process (StepFactory.export_program /
    install_exported, exactly the trainer's code path), called in turn with the chained state."""
    import jax
    entries = []
    fac = st = frozen = None
    for g in geometries:
        if fac is None:
            fn, st, frozen, dev = real_context(targs, g)
            fac = fn.program[0]
        else:                                                        # reuse weights / state: rebuild only the batch
            fn, _, _, dev = real_context(targs, g)
        entries.append((g, fn, dev))
    runs = {}
    for g, fn, dev in entries:
        fac_, sig, keys, nm, pol, k_ = fn.program
        t0 = time.time()
        blob, trees = fac_.export_program(sig, keys, nm, pol, k_, abstract(st), abstract(frozen), abstract(dev))
        runs[g] = fac_.install_exported(sig, nm, pol, k_, blob, trees)
        log(f"[interleave] {g}: exported + installed ({len(blob) / 1e6:.2f} MB) in {time.time() - t0:.1f}s")
    state = st
    seq = [e for _ in range(n_rounds) for e in entries]
    for i, (g, fn, dev) in enumerate(seq):
        t0 = time.time()
        state, m = runs[g](state, frozen, dev)
        jax.block_until_ready((state, m))
        log(f"[interleave] call {i}: {g} {time.time() - t0:.2f} s loss {float(np.asarray(m['loss'])):.4f} step {int(np.asarray(state.step))}")
    log("[interleave] all calls OK")
    return {"interleave_ok": True, "calls": len(seq)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    ap.add_argument("--mode", default="tiny", choices=("tiny", "real"))
    ap.add_argument("--geometry", default="t2t")
    ap.add_argument("--attention_impl_tiny", default="xla_sdpa")
    ap.add_argument("--blob_dir", default="", help="write <geometry>.bin / .trees.pkl here (and read them with --warm)")
    ap.add_argument("--warm", action="store_true", help="skip jit + export: load the blob and time deserialize -> call")
    ap.add_argument("--interleave", action="store_true", help="real mode, --geometry a,b[,c]: export + install all, call in turn")
    ap.add_argument("--cache_dir", default="", help="persistent compilation cache directory for this probe")
    args, train_argv = ap.parse_known_args(argv)
    import jax
    if args.cache_dir:
        jax.config.update("jax_compilation_cache_dir", args.cache_dir)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    log(f"jax {jax.__version__}, devices {jax.device_count()} {jax.devices()[0].platform}")
    if args.mode == "tiny":
        from openembed import model_tpu as MT
        from openembed import train_step as TS
        import test_train_step as T
        g = T.geometry(args.geometry)
        batch = T.host_batch(args.geometry, g)
        ctx = T.make_ctx(attention_impl=args.attention_impl_tiny)
        arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
        dev = TS.put_host_batch(arrays, ctx["mesh"])
        sig = TS.host_batch_signature(arrays)
        frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
        st = TS.replicate_tree(ctx["state"], ctx["mesh"])
        fn = ctx["factory"].train_step(sig, arrays.keys())
    else:
        from openembed import trainer as TW
        targs = TW.build_parser().parse_args(train_argv)
        if args.interleave:
            rep = run_interleave(targs, [g for g in args.geometry.split(",") if g], args.blob_dir)
            log(f"REPORT {rep}")
            return 0
        fn, st, frozen, dev = real_context(targs, args.geometry)
    tag = f"{args.mode}/{args.geometry}"
    rep = (run_warm(st, frozen, dev, tag, args.blob_dir, getattr(fn, "make_dev", None)) if args.warm
           else run_probe(fn, st, frozen, dev, tag, args.blob_dir))
    log(f"REPORT {rep}")
    return 0 if rep.get("bitwise_identical", True) else 1


if __name__ == "__main__":
    sys.exit(main())
