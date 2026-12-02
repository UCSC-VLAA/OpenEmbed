"""CPU (Pallas interpret mode) tests for models/vision_flash2_lean.py, the opt-in options of the vflash2 kernels
(TrainModelConfig.vision_flash_opts). Pinned:
  * this module's custom_vjp (vision_flash2's forward kernel and its two backward kernels, as "bq512" runs them)
    gives vision_flash2's dq, dk and dv BIT FOR BIT, float32 and bf16, prefix lengths at and around block
    boundaries (0 and 1 included), several backward block shapes;
  * "bq512" (forward query blocks of 512) gives the same bits as 1024 on a matmul that computes each row on its own,
    as the MXU does: XLA:CPU's default Eigen GEMM runs the last rows of a 512-row product through its remainder kernel
    (other bits, ~1 ulp), so that check runs in a subprocess on XNNPACK's GEMM (--xla_cpu_use_xnnpack=true);
  * "mxusum" (row sums from the p @ v dots, 2026-10-17), "fusedbwd" (one backward kernel, 2026-10-18) and "lean"
    (q times 1/8 before the forward kernel, the key mask only on the edge block, 2026-10-20) are gone: the knob,
    the config and trainer's flag refuse them and the module has no such switch or kernel;
  * the options through openembed.model_tpu's packed block (forward and gradient), the block_q each bucket gets in both
    paths, the default path never entering this module and calling the tower's blocks as before, every tower path
    of the train step and the step's three tower calls carrying the set, the config (canonical order, record only
    when set, only with vflash2, a --bench_ab arm, its own program-store key);
  * trainer's --vision_flash_opts reaching the TrainModelConfig, and every block of the tower's gradient (from the
    pixels and from the kept activations) getting the options.
No test here needs init_qwen35_params (the tower's legacy module at origin/main predates modeling_qwen3_5.py).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import types

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
for _p in (os.path.join(_REPO, "src"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models import vision_flash2 as VF2  # noqa: E402
from models import vision_flash2_lean as VL  # noqa: E402

N_EDGES = [1024, 0, 1, 255, 256, 257, 512, 700]          # full, empty slot, 1, around a 256 / 512 block boundary


@pytest.fixture(autouse=True)
def _float32_as_in_training():
    """Training runs with jax_enable_x64 OFF, and so do these tests: tests/test_losses.py turns x64 on for the
    whole pytest session at import, and under x64 the kernels' Python-float constants (MASK_VALUE) become float64,
    which Mosaic cannot lower for a TPU ("Unsupported cast: float64 -> float32"; vision_flash2.py's kernels alike)."""
    from jax.experimental import disable_x64
    with disable_x64():
        yield


def _packed(B, HP, N, dtype, seed):
    rng = np.random.default_rng(seed)
    return [jnp.asarray(rng.standard_normal((B, HP, N, 128)) * 2.0, dtype) for _ in range(3)]


def _same_bits(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint8), b.view(np.uint8))


# --------------------------------------------------------------------------------------------------------- forward
def test_mxusum_is_refused():
    """"mxusum" (the forward's row sums from the p @ v dots) was removed 2026-10-17: it sums the bf16-rounded p, and on
    a v6e train step every gradient leaf was ~3% less precise against float32 (omni:bits-vision). The option name is
    refused, the kernels take no such switch."""
    import inspect
    from openembed import model_tpu as MT
    with pytest.raises(ValueError, match="mxusum"):
        MT.vision_flash_options("bq512:mxusum")
    assert "mxusum" not in MT.VISION_FLASH_OPTS
    for f in (VL.packed_flash_attention, VL.packed_flash_attention_with_lse, VL.packed_flash_attention_vjp):
        assert "mxu_sums" not in inspect.signature(f).parameters, f.__name__


def test_fusedbwd_is_refused():
    """"fusedbwd" (one backward kernel instead of vision_flash2's two) was removed 2026-10-18: its dq, dk, dv kept every
    bit, but on a v6e train step the program around it did not (XLA placed the buffers differently, and other fusions
    rounded otherwise), and its largest-leaf errors against float32 were larger than without it (omni:bits-vision).
    The option name is refused; the gradient path's backward is vision_flash2's two kernels."""
    import inspect
    from openembed import model_tpu as MT
    with pytest.raises(ValueError, match="fusedbwd"):
        MT.vision_flash_options("bq512:fusedbwd")
    with pytest.raises(ValueError, match="fusedbwd"):
        MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts="fusedbwd")
    assert MT.VISION_FLASH_OPTS == ("bq512",)
    assert "fused_bwd" not in inspect.signature(VL.packed_flash_attention_vjp).parameters
    assert not hasattr(VL, "packed_flash_attention_backward_fused")


def test_lean_is_refused():
    """"lean" (q times the exact 1/8 before the forward kernel, the key mask only on the block that holds n_valid) was
    removed 2026-10-20: its kernel kept every bit (CPU, and v6e and v5p kernel benches), but on v5p the train step of
    the document families (t2i_neg_doc, t2i_doc) did not (XLA compiled the tower's backward otherwise, from vision
    block 11 down), and against float32 it was not shown not less precise than without it (ov5:lean). The option
    name is refused, alone and with bq512, by the knob, the config and trainer's flag (before anything loads);
    the module has no lean switch, prescale or kernel of its own."""
    import inspect
    from openembed import model_tpu as MT
    for spec in ("lean", "lean:bq512", "bq512:lean"):
        with pytest.raises(ValueError, match="lean"):
            MT.vision_flash_options(spec)
        with pytest.raises(ValueError, match="lean"):
            MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts=spec)
    assert MT.VISION_FLASH_OPTS == ("bq512",)
    for f in (VL.attention, VL.packed_flash_attention, VL.packed_flash_attention_with_lse,
              VL.packed_flash_attention_vjp):
        assert "lean" not in inspect.signature(f).parameters, f.__name__
    for name in ("_fwd_kernel", "_forward", "_prescale", "SCALE"):
        assert not hasattr(VL, name), name
    code = textwrap.dedent(f"""
        import sys, tempfile
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}]
        from openembed import model_tpu as MT
        from openembed import trainer as TW

        def loaded(*a, **k):
            raise SystemExit("LOADED: the trainer got past its config")

        MT.training_qwen35_config = loaded
        with tempfile.TemporaryDirectory() as out:
            try:
                TW.main(["--run_id", "t", "--out_dir", out, "--weights", "w", "--vision_attention", "vflash2",
                         "--vision_lora_rank", "4", "--hf_config",
                         {os.path.join(_REPO, 'local_qwen35_config', 'config_base.json')!r},
                         "--vision_flash_opts", "lean"])
            except ValueError as e:
                print("REFUSED=" + str(e))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, JAX_PLATFORMS="cpu"))
    refused = [ln[8:] for ln in r.stdout.splitlines() if ln.startswith("REFUSED=")]
    assert len(refused) == 1 and "lean" in refused[0], r.stdout[-2000:] + r.stderr[-4000:]


def test_bq512_keeps_every_bit_on_a_row_independent_matmul():
    """block_q 512 vs 1024 for the 1024 and 2048 buckets: each row meets the same key blocks in the same order, so
    only the matmul could tell the two apart. Run where it computes each row on its own (XNNPACK here, the MXU on a
    chip); the default Eigen GEMM computes the last 2 rows of a 512-row block in its remainder kernel."""
    code = textwrap.dedent(f"""
        import os, sys, json
        os.environ["XLA_FLAGS"] = "--xla_cpu_use_xnnpack=true"
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}]
        import numpy as np, jax, jax.numpy as jnp
        from models import vision_flash2 as VF2
        from models import vision_flash2_lean as VL
        def same(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return bool(a.dtype == b.dtype and np.array_equal(a.view(np.uint8), b.view(np.uint8)))
        out = {{}}
        for N, ns in ((1024, [1024, 0, 511, 512, 513]), (2048, [2048, 600, 1024, 1025, 1537])):
            for dt in (jnp.float32, jnp.bfloat16):
                rng = np.random.default_rng(N)
                q, k, v = (jnp.asarray(rng.standard_normal((len(ns), 1, N, 128)) * 2.0, dt) for _ in range(3))
                n = jnp.asarray(ns, jnp.int32)
                ref = VF2.packed_flash_attention_with_lse(q, k, v, n, block_q=1024, interpret=True, return_o32=True)
                got = VL.packed_flash_attention_with_lse(q, k, v, n, block_q=512, interpret=True, return_o32=True)
                out[f"{{N}}_{{dt.__name__}}"] = [same(a, b) for a, b in zip(got, ref)]
        print("RESULT" + json.dumps(out))
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1500)
    assert r.returncode == 0, r.stderr[-3000:]
    out = json.loads(r.stdout.split("RESULT", 1)[1])
    assert len(out) == 4 and all(all(v) for v in out.values()), out


# -------------------------------------------------------------------------------------------------------- backward
def _grads(fn, q, k, v, g):
    def loss(a, b, c):
        return jnp.sum(fn(a, b, c).astype(jnp.float32) * g.astype(jnp.float32))
    return jax.grad(loss, argnums=(0, 1, 2))(q, k, v)


@pytest.mark.parametrize("dtype,bq,bk", [(jnp.float32, 512, 512), (jnp.bfloat16, 512, 512), (jnp.float32, 256, 512),
                                         (jnp.bfloat16, 512, 256)])
def test_option_vjp_keeps_every_bit(dtype, bq, bk):
    """dq, dk, dv of this module's custom_vjp (the one bq512 runs; here at the forward's 1024 block) ==
    vision_flash2's custom_vjp, the backward's blocks passed on."""
    q, k, v = _packed(len(N_EDGES), 1, 1024, dtype, seed=4)
    n = jnp.asarray(N_EDGES, jnp.int32)
    g = jnp.asarray(np.random.default_rng(5).standard_normal(q.shape), dtype)
    ref = _grads(lambda a, b, c: VF2.packed_flash_attention_vjp(a, b, c, n, bwd_block_q=bq, bwd_block_k=bk,
                                                                 interpret=True), q, k, v, g)
    dead = np.arange(1024)[None, :] >= np.asarray(N_EDGES)[:, None]
    got = _grads(lambda a, b, c: VL.packed_flash_attention_vjp(a, b, c, n, bwd_block_q=bq, bwd_block_k=bk,
                                                                interpret=True), q, k, v, g)
    for name, a, b in zip("qkv", got, ref):
        assert _same_bits(a, b), name
        assert float(jnp.max(jnp.abs(jnp.where(dead[:, None, :, None], a, 0)))) == 0.0, name


@pytest.mark.parametrize("dtype,tol", [(jnp.float32, 2e-4), (jnp.bfloat16, 3e-2)])
def test_every_option_gradient_close_to_float32_reference(dtype, tol):
    """bq512 (the forward's block of 512, vision_flash2's backward) against float32 dense attention, with the
    tolerances of tests/test_vision_flash2.py::test_gradient_matches_dense_reference /
    test_gradient_bf16_close_to_float32_reference."""
    q, k, v = _packed(6, 2, 1024, dtype, seed=8)
    n = jnp.asarray([1024, 1, 256, 257, 700, 100], jnp.int32)
    g = jnp.asarray(np.random.default_rng(9).standard_normal(q.shape), dtype)
    ref = _grads(lambda a, b, c: VF2.reference(a, b, c, n), *(t.astype(jnp.float32) for t in (q, k, v)), g)
    got = _grads(lambda a, b, c: VL.packed_flash_attention_vjp(a, b, c, n, block_q=512, block_k=256, interpret=True),
                 q, k, v, g)
    for name, r, t in zip("qkv", ref, got):
        assert t.dtype == dtype, name
        scale = float(jnp.max(jnp.abs(r)))
        err = float(jnp.max(jnp.abs(t.astype(jnp.float32) - r)))
        assert err < tol * scale, (name, err, scale)


def _mosaic_kernels(fn, *args, generation=5):
    """Export ``fn`` for TPU on this host (jax.export) and run jax's own Mosaic passes for that TPU generation on
    every kernel body, as the TPU compiler's first stage would (layouts, vector shapes, rolls, transposes). Returns
    the number of kernels; skips where jaxlib lacks the Mosaic Python bindings."""
    import base64
    import re
    from jax import export
    try:
        from jax._src import tpu_custom_call as TCC
        from jax._src.interpreters import mlir as jmlir
        from jax._src.lib import tpu
        from jaxlib.mlir import ir
        from jaxlib.mlir.passmanager import PassManager
    except ImportError as e:                                                         # pragma: no cover
        pytest.skip(f"no Mosaic Python bindings: {e}")
    txt = export.export(jax.jit(fn), platforms=["tpu"])(*args).mlir_module()
    n = 0
    for m in re.finditer(r'stablehlo\.custom_call @tpu_custom_call\(.*?backend_config = "(.*?)"', txt):
        cfg = json.loads(re.sub(r"\\([0-9A-Fa-f]{2})", lambda mm: chr(int(mm.group(1), 16)), m.group(1)))
        ctx = ir.Context()
        ctx.append_dialect_registry(jmlir.upstream_dialects)
        ctx.load_all_available_dialects()
        tpu.register_dialect(ctx)
        ctx.allow_unregistered_dialects = True
        with ctx, ir.Location.unknown():
            mod = ir.Module.parse(base64.b64decode(cfg["custom_call_config"]["body"]))
            PassManager.parse("builtin.module(mosaic-serde{serialize=false})").run(mod.operation)
            ctx.allow_unregistered_dialects = False
            TCC._lower_tpu_kernel(mod, generation, (8, 128))
        n += 1
    return n


@pytest.mark.parametrize("N", [1024, 2048])
def test_option_kernels_pass_the_mosaic_passes_for_v5(monkeypatch, N):
    """vision_flash2's kernels at the blocks bq512 gives them (a forward query block of 512 for the 1024 and 2048
    buckets), exported for a TPU on this CPU host, through Mosaic's passes for TPU v5 (the real compile is libtpu's;
    this catches layout and shape errors before a chip does). Bodies as the model traces them: bf16, the trainer's
    global float32 matmul precision."""
    monkeypatch.delenv("OPENEMBED_PALLAS_INTERPRET", raising=False)                     # the real kernels, not interpret
    q = jax.ShapeDtypeStruct((2, 8, N, 128), jnp.bfloat16)
    n = jax.ShapeDtypeStruct((2,), jnp.int32)
    prev = jax.config.jax_default_matmul_precision
    jax.config.update("jax_default_matmul_precision", "float32")
    try:
        for opts in (("bq512",),):
            assert _mosaic_kernels(lambda a, b, c, m, o=opts: VL.attention(a, b, c, m, o), q, q, q, n) == 1, opts
        for opts, kernels in ((("bq512",), 3),):                            # the forward + vision_flash2's two
            def grad(a, b, c, m, o=opts):
                return jax.grad(lambda x, y, z: jnp.sum(VL.attention(x, y, z, m, o, differentiable=True)
                                                        .astype(jnp.float32)), argnums=(0, 1, 2))(a, b, c)
            assert _mosaic_kernels(grad, q, q, q, n) == kernels, opts
    finally:
        jax.config.update("jax_default_matmul_precision", prev)


# ------------------------------------------------------------------------------------------- model-level wiring
def _block_case(dtype):
    import test_vision_lora as VLT
    p, x, cos, sin, key_mask, heads = VLT.packed_block_inputs(seed=3, B=2, N=256)
    p = jax.tree_util.tree_map(lambda a: a.astype(dtype), p)
    return p, x.astype(dtype), cos, sin, key_mask, heads, VLT.SCALE


@pytest.mark.parametrize("precision,dtype", [("f32", jnp.float32), ("bf16", jnp.bfloat16)])
def test_packed_block_with_options(monkeypatch, precision, dtype):
    """openembed.model_tpu's packed block (adapters on): the exact options give the block's output and its gradient bit
    for bit."""
    from openembed import model_tpu as MT
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    p, x, cos, sin, key_mask, heads, scale = _block_case(dtype)
    ct = jnp.asarray(np.random.default_rng(2).normal(0, 1, x.shape), dtype) * key_mask[..., None].astype(dtype)

    def run(opts, differentiable=False):
        return jax.jit(lambda x_: MT._vision_block(x_, p, cos, sin, key_mask, heads, precision, "vflash2", scale,
                                                   differentiable=differentiable, flash_opts=opts))(x)

    def grads(opts):
        def loss(params, x_):
            return jnp.sum((MT._vision_block(x_, params, cos, sin, key_mask, heads, precision, "vflash2", scale,
                                             differentiable=True, flash_opts=opts) * ct).astype(jnp.float32))
        return jax.tree_util.tree_leaves(jax.jit(jax.grad(loss, argnums=(0, 1)))(p, x))

    base_fwd, base_grads = run(""), grads("")
    for opts in ("bq512",):                                          # every option
        assert _same_bits(run(opts), base_fwd), opts
        assert _same_bits(run(opts, differentiable=True), run("", differentiable=True)), opts
        assert all(_same_bits(a, b) for a, b in zip(grads(opts), base_grads)), opts


def test_forward_block_q_per_bucket(monkeypatch):
    """"bq512": block_q 512 for buckets of at most 2048 patches, 1024 above, in both paths; without it 1024
    everywhere. Without options the block never reaches this module (vision_flash2's calls, as before)."""
    from openembed import model_tpu as MT
    assert [VL.forward_block_q(N, True) for N in (256, 1024, 2048, 3072, 4096, 5120)] == [512] * 3 + [1024] * 3
    assert {VL.forward_block_q(N, False) for N in (256, 1024, 2048, 5120)} == {1024}
    seen = []

    def fake(name):
        def f(q, k, v, n_valid, **kw):
            seen.append((name, q.shape[2], kw["block_q"]))
            return jnp.zeros_like(q)
        return f
    monkeypatch.setattr(VL, "packed_flash_attention", fake("fwd"))
    monkeypatch.setattr(VL, "packed_flash_attention_vjp", fake("vjp"))
    D, heads = 128, 2
    p = {"norm1": {"scale": jnp.ones(D), "bias": jnp.zeros(D)}, "norm2": {"scale": jnp.ones(D), "bias": jnp.zeros(D)},
         "attn": {"qkv": {"kernel": jnp.zeros((D, 3 * D)), "bias": jnp.zeros(3 * D)},
                  "proj": {"kernel": jnp.zeros((D, D)), "bias": jnp.zeros(D)}},
         "mlp": {"linear_fc1": {"kernel": jnp.zeros((D, 8)), "bias": jnp.zeros(8)},
                 "linear_fc2": {"kernel": jnp.zeros((8, D)), "bias": jnp.zeros(D)}}}

    def block(N, opts, differentiable=False):
        x = jnp.zeros((1, N, D), jnp.float32)
        cs = jnp.zeros((1, N, D // heads), jnp.float32)                            # cos / sin of each 64-wide head
        jax.eval_shape(lambda x_: MT._vision_block(x_, p, cs, cs, jnp.ones((1, N), bool), heads, "f32", "vflash2",
                                                   differentiable=differentiable, flash_opts=opts), x)
    for N in (1024, 2048, 4096, 5120):
        block(N, "bq512")
    block(1024, "bq512", differentiable=True)
    block(4096, "bq512", differentiable=True)
    assert seen == [("fwd", 1024, 512), ("fwd", 2048, 512), ("fwd", 4096, 1024), ("fwd", 5120, 1024),
                    ("vjp", 1024, 512), ("vjp", 4096, 1024)], seen

    def refuse(*a, **k):
        raise AssertionError("the default path called vision_flash2_lean")
    monkeypatch.setattr(VL, "attention", refuse)
    block(1024, "")
    block(1024, "", differentiable=True)

    # and the tower calls its blocks as it always did (the spies of tests/test_vision_lora.py take no options)
    calls = []

    def spy(x, p, cos, sin, key_mask, n_heads, precision, attention="dense", lora_scale=0.0, differentiable=False):
        calls.append(bool(differentiable))
        return x
    monkeypatch.setattr(MT, "_vision_block", spy)
    vc = types.SimpleNamespace(depth=2, hidden_size=D, num_heads=heads, spatial_merge_size=2,
                               merger_gelu_approximate=False)
    adapted = dict(p, attn=dict(p["attn"], qkv=dict(p["attn"]["qkv"], lora_A=jnp.zeros((D, 4)))))
    vp = {"0": p, "1": adapted, "merger": {"norm": {"scale": jnp.ones(D), "bias": jnp.zeros(D)},
                                           "linear_fc1": {"kernel": jnp.zeros((4 * D, 8)), "bias": jnp.zeros(8)},
                                           "linear_fc2": {"kernel": jnp.zeros((8, 16)), "bias": jnp.zeros(16)}}}
    for remat in (False, True):                       # remat: block 0 runs as in the forward, block 1 differentiable
        jax.eval_shape(lambda x_: MT.vision_tower_bins(vp, None, None, None, jnp.zeros((1, 1024, 2), jnp.int32),
                                                       jnp.ones((1, 1024), bool), vision_config=vc, precision="f32",
                                                       attention="vflash2", lora_scale=1.0, remat=remat, mid_block=0,
                                                       x_mid=x_), jnp.zeros((1, 1024, D), jnp.float32))
    assert calls == [False, False, False, True], calls


def _tiny_tower(D=128, heads=2, out=16, inter=8):
    """A two-block tower's parameters by hand (block 1 with adapters on its qkv), its vision_config, one bucket of
    two 64-patch slots and the adapters' tree: what the tower's entry points need to trace, without
    init_qwen35_params."""
    def lin(i, o):
        return {"kernel": jnp.zeros((i, o)), "bias": jnp.zeros(o)}
    norm = {"scale": jnp.ones(D), "bias": jnp.zeros(D)}
    blk = {"norm1": norm, "norm2": norm, "attn": {"qkv": lin(D, 3 * D), "proj": lin(D, D)},
           "mlp": {"linear_fc1": lin(D, inter), "linear_fc2": lin(inter, D)}}
    vp = {"patch_embed": {"proj": {"kernel": jnp.zeros((2, 16, 16, 3, D)), "bias": jnp.zeros(D)}},
          "pos_embed": {"embedding": jnp.zeros((16, D))}, "0": blk, "1": blk,
          "merger": {"norm": norm, "linear_fc1": lin(4 * D, inter), "linear_fc2": lin(inter, out)}}
    vlora = {"1": {"attn": {"qkv": {"lora_A": jnp.zeros((D, 4)), "lora_B": jnp.zeros((4, 3 * D))}}}}
    vc = types.SimpleNamespace(depth=2, hidden_size=D, num_heads=heads, spatial_merge_size=2, out_hidden_size=out,
                               merger_gelu_approximate=False)
    nb, Nb = 2, 64
    bk = {"u8": jnp.zeros((nb, Nb, 768), jnp.uint8), "npatch": jnp.asarray([64, 16], jnp.int32),
          "pos_idx": jnp.zeros((nb, Nb, 4), jnp.int32), "pos_w": jnp.zeros((nb, Nb, 4), jnp.float32),
          "rc": jnp.zeros((nb, Nb, 2), jnp.int32)}
    return vp, vlora, vc, bk


def test_every_tower_path_of_the_step_runs_its_blocks_with_the_options(monkeypatch):
    """TrainModelConfig.vision_flash_opts reaches every block on each path the train step takes through the tower:
    the forward (vision_features_for_shard, also when it keeps the activations that enter a block) and the adapters'
    gradient (vision_lora_grad_for_shard, from the pixels and from the kept activations); "" reaches none."""
    from openembed import lora as LO
    from openembed import model_tpu as MT
    vp, vlora, vc, bk = _tiny_tower()
    calls = []

    def spy(x, p, cos, sin, key_mask, n_heads, precision, attention="dense", lora_scale=0.0, differentiable=False,
            **kw):
        calls.append((bool(differentiable), kw.get("flash_opts", "")))
        return x
    monkeypatch.setattr(MT, "_vision_block", spy)
    kw = dict(vision_config=vc, precision="f32", attention="vflash2", lora_scale=1.0)
    g = jnp.zeros((2 * 64 // 4, vc.out_hidden_size))
    mids = [jnp.zeros((2, 64, vc.hidden_size))]
    for opts in ("bq512", ""):
        paths = {"features": lambda: MT.vision_features_for_shard(LO.merge_trees(vp, vlora), [bk], group=2,
                                                                  flash_opts=opts, **kw),
                 "features_and_mids": lambda: MT.vision_features_for_shard(LO.merge_trees(vp, vlora), [bk], group=2,
                                                                           mid_block=1, flash_opts=opts, **kw),
                 "gradient": lambda: MT.vision_lora_grad_for_shard(vp, vlora, [bk], g, group=1, flash_opts=opts, **kw),
                 "gradient_from_mids": lambda: MT.vision_lora_grad_for_shard(vp, vlora, [bk], g, group=1, mids=mids,
                                                                             mid_block=1, flash_opts=opts, **kw)}
        for name, fn in paths.items():
            del calls[:]
            jax.eval_shape(fn)
            want = {"features": [False] * 2, "features_and_mids": [False] * 2, "gradient": [False, True],
                    "gradient_from_mids": [True]}[name]
            assert [d for d, _ in calls] == want, (opts, name, calls)
            assert {o for _, o in calls} == {opts}, (opts, name, calls)


def test_train_step_hands_the_options_to_the_tower(monkeypatch):
    """The step's three tower calls (frozen forward, forward with adapters, the adapters' gradient) pass
    TrainModelConfig.vision_flash_opts on."""
    from openembed import model_tpu as MT
    from openembed import train_step as TS
    vp, vlora, vc, bk = _tiny_tower()
    seen = []

    def feats(vparams, buckets, **kw):
        seen.append(("features", kw.get("flash_opts")))
        return jnp.zeros((2 * 64 // 4, vc.out_hidden_size))

    def grad(vparams, vlora_, buckets, g, **kw):
        seen.append(("gradient", kw.get("flash_opts")))
        return vlora_
    monkeypatch.setattr(MT, "vision_features_for_shard", feats)
    monkeypatch.setattr(MT, "vision_lora_grad_for_shard", grad)
    mc = MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts="bq512", vision_lora_rank=4)
    mesh = TS.make_mesh(jax.devices()[:1])
    fac = types.SimpleNamespace(qcfg=types.SimpleNamespace(vision_config=vc), mcfg=mc, vision_lora_scale=1.0,
                                vision_mid_block=None, mesh=mesh,
                                _data=TS.batch_spec(mesh), _axes=TS.batch_axes(mesh),   # as StepFactory sets them (FSDP, 2026-10-18)
                                _buckets_of=TS.StepFactory._buckets_of)
    arrays = [bk[k][None] for k in MT.VISION_SLOT_FIELDS]
    TS.StepFactory._vision_local(fac, 1, "f32")(vp, *arrays)
    TS.StepFactory._vision_local_adapted(fac, 1, "f32")(vp, vlora, *arrays)
    batch = {MT.vision_slot_key(0, k): a for k, a in zip(MT.VISION_SLOT_FIELDS, arrays)}
    TS.StepFactory._vision_grad_all(fac, {"visual": vp}, vlora, batch, 1, "f32",
                                    jnp.zeros((1, 2 * 64 // 4, vc.out_hidden_size)))
    assert seen == [("features", "bq512")] * 2 + [("gradient", "bq512")], seen


# vision_flash_opts from trainer's flags to every block of the tower's gradient (2026-10-15; the saved-blocks knob
# that went down the same calls was removed 2026-10-17)
_OPTS = ["", "bq512"]


@pytest.mark.parametrize("opts", _OPTS)
def test_gradient_blocks_run_their_attention_with_the_options(monkeypatch, opts):
    """The adapters' gradient, from the pixels and from the kept activations: every block call carries the options."""
    from openembed import model_tpu as MT
    vp, vlora, vc, bk = _tiny_tower()
    calls = []

    def block(x, p, *a, **kw):                    # records the call; a block-like function of the adapters
        calls.append((bool(kw.get("differentiable", False)), kw.get("flash_opts", "")))
        qkv, D = p["attn"]["qkv"], x.shape[-1]
        y = x @ qkv["kernel"][:, :D]
        if "lora_A" in qkv:
            y = y + (x @ qkv["lora_A"]) @ qkv["lora_B"][:, :D]
        return x + jnp.tanh(y)
    monkeypatch.setattr(MT, "_vision_block", block)
    kw = dict(vision_config=vc, precision="f32", attention="vflash2", lora_scale=1.0, group=1, flash_opts=opts)
    g = jnp.ones((2 * 64 // 4, vc.out_hidden_size))
    for path, extra in (("gradient", {}),
                        ("gradient_from_mids", dict(mids=[jnp.ones((2, 64, vc.hidden_size))], mid_block=1))):
        del calls[:]
        jax.eval_shape(lambda: MT.vision_lora_grad_for_shard(vp, vlora, [bk], g, **kw, **extra))
        assert any(d for d, _ in calls) and {o for _, o in calls} == {opts}, (path, calls)


def test_trainer_hands_the_options_to_the_model_config():
    """trainer.main, stopped where it hands its TrainModelConfig on (nothing loads; a child process, as main sets
    jax's process-wide config), with and without --vision_flash_opts."""
    sets = [[], ["--vision_flash_opts", "bq512"]]
    code = textwrap.dedent(f"""
        import sys, tempfile
        sys.path[:0] = [{os.path.join(_REPO, 'src')!r}]
        from openembed import model_tpu as MT
        from openembed import trainer as TW

        class Stop(Exception):
            pass

        def capture(base_cfg, mcfg):
            print("MC=" + repr(mcfg.vision_flash_opts))
            raise Stop

        MT.training_qwen35_config = capture
        for flags in {sets!r}:
            with tempfile.TemporaryDirectory() as out:
                try:
                    TW.main(["--run_id", "t", "--out_dir", out, "--weights", "w", "--vision_attention", "vflash2",
                             "--vision_lora_rank", "4", "--hf_config",
                             {os.path.join(_REPO, 'local_qwen35_config', 'config_base.json')!r}] + flags)
                except Stop:
                    pass
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ, JAX_PLATFORMS="cpu"))
    seen = [ln[3:] for ln in r.stdout.splitlines() if ln.startswith("MC=")]
    assert seen == [repr(""), repr("bq512")], r.stdout[-2000:] + r.stderr[-4000:]


def test_config_options_record_and_program_key():
    from openembed import model_tpu as MT
    from openembed import program_store as PS
    from openembed.trainer import parse_bench_arms
    base = MT.TrainModelConfig(vision_attention="vflash2")
    assert base.vision_flash_opts == "" and "vision_flash_opts" not in base.to_json()      # the record it had
    a = MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts="bq512:bq512")
    b = MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts="bq512")
    assert a == b and a.vision_flash_opts == "bq512" and a.to_json()["vision_flash_opts"] == "bq512"
    with pytest.raises(ValueError):
        MT.TrainModelConfig(vision_attention="vflash2", vision_flash_opts="bq512:fast")
    with pytest.raises(ValueError):
        MT.TrainModelConfig(vision_attention="vflash2d", vision_flash_opts="bq512")
    arms = parse_bench_arms("vision_flash_opts=,vision_flash_opts=bq512", "float32", base)
    assert [o for _, _, o in arms] == [{"vision_flash_opts": ""}, {"vision_flash_opts": "bq512"}]

    def key(mc):
        return PS.program_key(("sig",), configs={"model": mc}, n_devices=4, n_processes=1, code="c")
    assert key(a) == key(b) != key(base)                       # a warm launch never takes another set's program
