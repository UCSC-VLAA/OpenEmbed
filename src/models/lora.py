"""LoRA for the Qwen3-VL LLM Dense projections (SOTA-recipe front 2).

WHY: from-base FULL fine-tuning of the 2B on MMEB-train 662k OVERFITS (2026-07-17:
converged to train loss_ema 0.31 but eval only 0.461, well below the warm-start
0.558). The 2B MMEB-SOTA models (LLaVE 65.2, UniME-V2 63.6) all train from base with
LoRA — a low-rank update constraint that regularizes against exactly this overfit.

`LoRADense` is a drop-in for `flax.linen.Dense` that keeps the base `kernel`/`bias` at
the IDENTICAL param path (so a base checkpoint loads unchanged) and adds low-rank
`lora_A`/`lora_B`. With `lora_rank == 0` it is bit-identical to `nn.Dense`. B is
zero-initialised so the INITIAL forward equals the base (LoRA contributes nothing until
trained). Freeze the base and train only `lora_*` via the `lora_only` trainable mode.
"""
from __future__ import annotations

from typing import Any, Callable

import flax.linen as nn
import jax.numpy as jnp
from jax import lax


class LoRADense(nn.Module):
    """Dense with an optional additive low-rank adapter.

    y = x @ kernel (+ bias) + (lora_rank>0 ? (x @ lora_A) @ lora_B * alpha/rank : 0)

    Param names match ``nn.Dense`` (``kernel``, ``bias``) so a plain-Dense checkpoint
    restores into this module untouched; ``lora_A``/``lora_B`` are extra params that a
    base checkpoint lacks (fresh-init at load, exactly like the attention_pool head).
    """
    features: int
    use_bias: bool = True
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32
    kernel_init: Callable = nn.initializers.lecun_normal()
    bias_init: Callable = nn.initializers.zeros
    lora_rank: int = 0
    lora_alpha: float = 16.0
    lora_init_scale: float = 0.01
    # 2026-10-29 (full fine-tuning of the LLM, Qwen35TextConfig.llm_full): a float32 full-rank ``delta`` param of the
    # kernel's shape. The kernel the dot sees is W + delta, added at float32 (or the wider of the two dtypes) and
    # rounded ONCE to the compute dtype: delta is a float32 master weight as in any mixed-precision training, the
    # forward sees a change once it exceeds W's bf16 step, the gradient reaches delta through the cast whatever its
    # size (model_tpu._eff_kernel of the vision tower, 2026-10-21). Zero at init: the module IS the base Dense.
    full_delta: bool = False

    @nn.compact
    def __call__(self, x):
        in_dim = x.shape[-1]
        kernel = self.param("kernel", self.kernel_init, (in_dim, self.features), self.param_dtype)
        if self.full_delta:
            delta = self.param("delta", nn.initializers.zeros, (in_dim, self.features), self.param_dtype)
            fdt = jnp.promote_types(jnp.promote_types(kernel.dtype, delta.dtype), jnp.float32)
            kernel = (kernel.astype(fdt) + delta.astype(fdt)).astype(self.dtype)
        y = lax.dot_general(x, kernel.astype(self.dtype),
                            (((x.ndim - 1,), (0,)), ((), ())), precision=None)
        if self.use_bias:
            bias = self.param("bias", self.bias_init, (self.features,), self.param_dtype)
            y = y + bias.astype(self.dtype)
        if self.lora_rank and self.lora_rank > 0:
            # A: [in, r] small-random; B: [r, out] ZERO -> initial delta is exactly 0,
            # so a freshly-LoRA'd base model has the identical forward to the base.
            lora_A = self.param("lora_A", nn.initializers.normal(self.lora_init_scale),
                                (in_dim, self.lora_rank), self.param_dtype)
            lora_B = self.param("lora_B", nn.initializers.zeros,
                                (self.lora_rank, self.features), self.param_dtype)
            scale = self.lora_alpha / float(self.lora_rank)
            delta = (x @ lora_A.astype(self.dtype)) @ lora_B.astype(self.dtype)
            y = y + delta * scale
        return y
