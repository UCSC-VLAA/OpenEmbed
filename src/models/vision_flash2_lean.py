"""An opt-in block size for models/vision_flash2.py's forward kernel: less work, the same attention (2026-10-13).

vision_flash2.py itself is not touched: with no option set, openembed.model_tpu calls it exactly as before, so every
program is the one it compiled before, byte for byte (the Mosaic bodies carry vision_flash2.py's source lines, which
the persistent compilation cache's key keeps, so even a moved line would have changed the key). The option
(``TrainModelConfig.vision_flash_opts``, ':'-separated; :func:`attention` is what the model calls):

  bq512     the forward's query blocks of 512 instead of 1024 for buckets of at most 2048 patches
            (:func:`forward_block_q`): a 490-patch image in a 1024 slot then computes 512 x 512 instead of 1024 x 512
            score pairs per key block. Every row sees the same key blocks in the same order, so every bit stays
            wherever a matmul computes each row on its own, as the MXU does (on CPU, XLA's default Eigen GEMM gives
            the rows of its remainder blocks other bits; the test runs on XNNPACK's GEMM). Full slots take twice the
            grid steps. It runs vision_flash2's kernels (forward and backward) with that block.

Checked in Pallas interpret mode on CPU (tests/test_vision_flash2_lean.py): bq512 equals the vision_flash2 kernels
bit for bit (outputs, lse, float32 output, and dq, dk, dv through vision_flash2's backward). Removed after train
steps on a chip: "mxusum" (2026-10-17, v6e), the forward's row sums on the matrix unit: it adds the bf16-rounded p,
and every gradient leaf was about 3% less precise against float32; "fusedbwd" (2026-10-18, v6e), one backward kernel
instead of two: its dq, dk, dv kept every bit, but the step around it did not (XLA placed the program's buffers
differently and other fusions rounded otherwise), and its largest-leaf errors against float32 were larger than
without it; "lean" (2026-10-20, v5p), q times the exact 1/8 before the forward kernel (in XLA, next to the rotary)
and the key mask only on the block that holds the last valid patch: its kernel kept every bit, but on v5p the train
step of the document families did not (XLA compiled the tower's backward otherwise), and against float32 it was not
shown not less precise than without it. src/openembed/tools/vis_attn_lean_bench.py times each option set on a chip and
counts the bits that differ.
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp

from models import vision_flash2 as VF2

BQ512_MAX_PATCHES = 2048                            # "bq512": query blocks of 512 for buckets up to this size


def forward_block_q(n_patches: int, bq512: bool) -> int:
    """The forward's query block for a bucket of ``n_patches``: vision_flash2's 1024, or 512 with ``bq512`` for the
    buckets of at most BQ512_MAX_PATCHES patches (the 1024 and 2048 buckets), where small images sit in large slots;
    the larger buckets keep 1024 (fewer grid steps)."""
    return 512 if bq512 and int(n_patches) <= BQ512_MAX_PATCHES else 1024


def attention(q, k, v, n_valid, opts=(), *, differentiable: bool = False, bwd_block_q: int = 512,
              bwd_block_k: int = 512, bwd_vmem_limit_bytes=None):
    """The packed attention as openembed.model_tpu runs it with the option names ``opts`` (TrainModelConfig
    .vision_flash_opts, parsed): the gradient path (``differentiable``) is the custom_vjp, the forward-only path the
    plain kernel, both traced at bfloat16 matmul precision as the model does. ``opts`` empty = vision_flash2's
    kernels as they are (what the model calls without options, and the "base" arm of vis_attn_lean_bench.py).
    ``bwd_block_q`` / ``bwd_block_k`` / ``bwd_vmem_limit_bytes``: the backward's (vision_flash2's two kernels) blocks
    and scoped-VMEM limit, for experiments (vis_attn_lean_bench.py); the model keeps vision_flash2's defaults
    (512 x 512, the compiler's limit)."""
    opts = tuple(opts)
    kw = dict(block_q=forward_block_q(q.shape[2], "bq512" in opts))
    bwd = dict(bwd_block_q=bwd_block_q, bwd_block_k=bwd_block_k, bwd_vmem_limit_bytes=bwd_vmem_limit_bytes)
    with jax.default_matmul_precision("bfloat16"):
        if not opts:
            return (VF2.packed_flash_attention_vjp(q, k, v, n_valid, **bwd) if differentiable
                    else VF2.packed_flash_attention(q, k, v, n_valid))
        if differentiable:
            return packed_flash_attention_vjp(q, k, v, n_valid, **kw, **bwd)
        return packed_flash_attention(q, k, v, n_valid, **kw)


# ------------------------------------------------------------------------------------------------------- forward

def packed_flash_attention(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512, interpret=None):
    """:func:`models.vision_flash2.packed_flash_attention` with any forward ``block_q`` (``bq512``): its kernel."""
    return VF2._forward(q, k, v, n_valid, block_q, block_k, VF2._interpret(interpret), False)


def packed_flash_attention_with_lse(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512, interpret=None,
                                    return_o32: bool = False):
    """:func:`models.vision_flash2.packed_flash_attention_with_lse` with any forward ``block_q``."""
    o, lse, o32 = VF2._forward(q, k, v, n_valid, block_q, block_k, VF2._interpret(interpret), True)
    return (o, lse, o32) if return_o32 else (o, lse)


# ---------------------------------------------------------------------------------------------------- custom_vjp

@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7, 8, 9))
def _pfa(q, k, v, n_valid, block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret):
    return VF2._forward(q, k, v, n_valid, block_q, block_k, interpret, False)


def _pfa_fwd(q, k, v, n_valid, block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret):
    o, lse, o32 = VF2._forward(q, k, v, n_valid, block_q, block_k, interpret, True)
    return o, (q, k, v, n_valid, o32, lse)                   # vision_flash2's two backward kernels read q as it came


def _pfa_bwd(block_q, block_k, bwd_block_q, bwd_block_k, bwd_vmem, interpret, res, do):
    q, k, v, n_valid, o, lse = res
    dq, dk, dv = VF2.packed_flash_attention_backward(
        q, k, v, n_valid, o, lse, do.astype(o.dtype), block_q=bwd_block_q, block_k=bwd_block_k,
        vmem_limit_bytes=bwd_vmem, interpret=interpret)
    return dq, dk, dv, jnp.zeros(n_valid.shape, jax.dtypes.float0)


_pfa.defvjp(_pfa_fwd, _pfa_bwd)


def packed_flash_attention_vjp(q, k, v, n_valid, *, block_q: int = 1024, block_k: int = 512,
                               bwd_block_q: int = 512, bwd_block_k: int = 512, bwd_vmem_limit_bytes=None,
                               interpret=None):
    """:func:`models.vision_flash2.packed_flash_attention_vjp` with any forward ``block_q`` (``bq512``); the backward
    is vision_flash2's. No option: use vision_flash2's (openembed.model_tpu does)."""
    return _pfa(q, k, v, jnp.asarray(n_valid, jnp.int32), int(block_q), int(block_k), int(bwd_block_q),
                int(bwd_block_k), int(bwd_vmem_limit_bytes) if bwd_vmem_limit_bytes else None,
                VF2._interpret(interpret))
