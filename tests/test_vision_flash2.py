"""CPU (Pallas interpret mode) tests for models/vision_flash2.py: two heads packed per 128 lanes. The kernel equals
float32 dense attention per head (rows >= n zero) for prefix lengths at and around block boundaries, several block
shapes, bf16 and float32 inputs; pack/unpack round-trip; and the packed output equals vision_flash.py's."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from models import vision_flash as VF  # noqa: E402
from models import vision_flash2 as VF2  # noqa: E402


def _inputs(B, H, N, dtype, seed=0):
    rng = np.random.default_rng(seed)
    q, k, v = (jnp.asarray(rng.standard_normal((B, N, H, 64)) * 2.0, dtype) for _ in range(3))   # model layout
    return q, k, v


def test_pack_unpack_round_trip_and_lane_layout():
    x = jnp.arange(2 * 5 * 4 * 64, dtype=jnp.float32).reshape(2, 5, 4, 64)
    p = VF2.pack_heads(x)
    assert p.shape == (2, 2, 5, 128)
    assert bool(jnp.all(p[1, 1, 3, :64] == x[1, 3, 2])) and bool(jnp.all(p[1, 1, 3, 64:] == x[1, 3, 3]))
    assert bool(jnp.all(VF2.unpack_heads(p) == x))


@pytest.mark.parametrize("bq,bk", [(256, 256), (512, 256), (256, 512)])
def test_matches_dense_reference(bq, bk):
    B, H, N = 6, 4, 1024
    q, k, v = _inputs(B, H, N, jnp.float32)
    qp, kp, vp = (VF2.pack_heads(t) for t in (q, k, v))
    n = jnp.asarray([1024, 1, 256, 257, 700, 100], jnp.int32)            # full, 1, one block, block+1, ragged, < bq
    out = VF2.packed_flash_attention(qp, kp, vp, n, block_q=bq, block_k=bk, interpret=True)
    ref = VF2.reference(qp, kp, vp, n)
    err = float(jnp.max(jnp.abs(out - ref)))
    assert err < 2e-5 * float(jnp.max(jnp.abs(ref))), err
    rows = np.arange(N)[None, :] >= np.asarray(n)[:, None]
    assert float(jnp.max(jnp.abs(jnp.where(rows[:, None, :, None], out, 0)))) == 0.0     # padding rows exactly 0


def test_equals_vision_flash_v1():
    B, H, N = 3, 4, 512
    q, k, v = _inputs(B, H, N, jnp.float32, seed=2)
    n = jnp.asarray([512, 300, 129], jnp.int32)
    v1 = VF.vision_flash_attention(*(jnp.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)), n,
                                   block_q=256, block_k=256, interpret=True)               # [B, H, N, 64]
    v2 = VF2.packed_flash_attention(*(VF2.pack_heads(t) for t in (q, k, v)), n, block_q=256, block_k=256,
                                    interpret=True)
    err = float(jnp.max(jnp.abs(VF2.unpack_heads(v2) - jnp.transpose(v1, (0, 2, 1, 3)))))
    assert err < 1e-5 * float(jnp.max(jnp.abs(v1))), err


def test_bf16_inputs_close_to_float32_reference():
    B, H, N = 3, 2, 512
    q, k, v = _inputs(B, H, N, jnp.bfloat16, seed=1)
    qp, kp, vp = (VF2.pack_heads(t) for t in (q, k, v))
    n = jnp.asarray([512, 300, 129], jnp.int32)
    out = VF2.packed_flash_attention(qp, kp, vp, n, block_q=256, block_k=256, interpret=True)
    assert out.dtype == jnp.bfloat16
    ref = VF2.reference(qp, kp, vp, n)
    err = float(jnp.max(jnp.abs(out.astype(jnp.float32) - ref)))
    assert err < 2e-2 * float(jnp.max(jnp.abs(ref))), err


def test_rejects_bad_shapes():
    q, k, v = (VF2.pack_heads(t) for t in _inputs(1, 2, 384, jnp.float32))
    with pytest.raises(ValueError):
        VF2.packed_flash_attention(q, k, v, jnp.asarray([384]), block_q=256, block_k=256, interpret=True)
    with pytest.raises(ValueError):
        VF2.packed_flash_attention(q[..., :64], k[..., :64], v[..., :64], jnp.asarray([384]), interpret=True)


# ----------------------------------------------------------------------------------------------- model-level wiring
def _packed_tower_case():
    """A tiny tower whose heads are 64 wide (hidden 128, 2 heads = the packed kernel's layout), random params."""
    import json
    sys.path.insert(0, _HERE)
    import jax
    import test_model_tpu as T
    from models.configuration_qwen3_5 import Qwen35Config
    from models.modeling_qwen3_5 import init_qwen35_params
    d = json.loads(json.dumps(T.TINY))
    d["vision_config"].update(hidden_size=128, num_heads=2, intermediate_size=256)
    cfg = Qwen35Config.from_dict(d)
    return T, cfg, T._randomize(init_qwen35_params(cfg, jax.random.PRNGKey(0)), 0)


def _one_image_bin(T, cfg, pv, u8, grid, Nb, precision, attention):
    """test_model_tpu.one_image_bin with this config and a vision_attention choice."""
    from models.modeling_qwen3_5 import build_vision_inputs
    from openembed import model_tpu as MT
    from openembed.pixels import normalize_patches_np
    vc = cfg.vision_config
    n = u8.shape[0]
    vi = build_vision_inputs([grid], vc)
    m = vc.spatial_merge_size
    _, gh, gw = grid
    br, bc, ir, ic = np.meshgrid(np.arange(gh // m), np.arange(gw // m), np.arange(m), np.arange(m), indexing="ij")
    rc = np.stack([(br * m + ir).ravel(), (bc * m + ic).ravel()], -1).astype(np.int32)
    pad = Nb - n
    pix = np.concatenate([normalize_patches_np(u8), np.zeros((pad, 1536), np.float32)])[None]
    pidx = np.concatenate([vi["pos_idx"], np.zeros((4, pad), np.int32)], axis=1)[None]
    pw = np.concatenate([vi["pos_w"], np.zeros((4, pad), np.float32)], axis=1)[None]
    rc = np.concatenate([rc, np.zeros((pad, 2), np.int32)])[None]
    valid = (np.arange(Nb) < n)[None]
    out = MT.vision_tower_bins(pv, jnp.asarray(pix), jnp.asarray(pidx), jnp.asarray(pw), jnp.asarray(rc),
                               jnp.asarray(valid), vision_config=vc, precision=precision, attention=attention)
    return np.asarray(out, np.float64)[0, : n // 4]


def test_packed_block_matches_dense_tower(monkeypatch):
    """vision_attention='vflash2' through the real tower (packed projection einsums, rotary per 64-lane head, kernel,
    packed out-proj) == the dense tower: float32 to 1e-5, bf16 within the usual tower noise."""
    monkeypatch.setenv("OPENEMBED_PALLAS_INTERPRET", "1")
    import jax
    T, cfg, params = _packed_tower_case()
    p16 = jax.tree_util.tree_map(lambda x: x.astype(jnp.bfloat16), params)
    for i, grid in enumerate([(1, 8, 8), (1, 12, 12), (1, 16, 16)]):                # 64, 144, 256 of 256 patches
        u8 = T.rand_u8(grid[1] * grid[2], 20 + i)
        dense = _one_image_bin(T, cfg, params["visual"], u8, grid, 256, "f32", "dense")
        packed = _one_image_bin(T, cfg, params["visual"], u8, grid, 256, "f32", "vflash2")
        rel = float(np.max(np.abs(dense - packed)) / np.max(np.abs(dense)))
        assert rel <= 1e-5, (grid, rel)
        d16 = _one_image_bin(T, cfg, p16["visual"], u8, grid, 256, "bf16", "dense")
        k16 = _one_image_bin(T, cfg, p16["visual"], u8, grid, 256, "bf16", "vflash2")
        assert np.isfinite(k16).all()
        cos = (d16 * k16).sum(-1) / np.linalg.norm(d16, axis=-1) / np.linalg.norm(k16, axis=-1)
        assert cos.min() > 0.995, (grid, cos.min())
        cos_ref = (k16 * dense).sum(-1) / np.linalg.norm(k16, axis=-1) / np.linalg.norm(dense, axis=-1)
        assert cos_ref.min() > 0.99, (grid, cos_ref.min())


# ------------------------------------------------------------------------------------- backward (2026-10-06)

def _ref_lse(qp, kp, n):
    """log-sum-exp of the scaled, masked logits per head: [B, H, N] float32."""
    qu, ku = (VF2.unpack_heads(t.astype(jnp.float32)) for t in (qp, kp))
    N = qu.shape[1]
    s = jnp.einsum("bqhd,bkhd->bhqk", qu, ku, precision="highest") * 64 ** -0.5
    s = jnp.where((jnp.arange(N)[None, :] < n[:, None])[:, None, None, :], s, VF2.MASK_VALUE)
    return jax.nn.logsumexp(s, axis=-1)


def test_forward_with_lse_matches_reference():
    B, H, N = 4, 4, 512
    q, k, v = _inputs(B, H, N, jnp.float32, seed=3)
    qp, kp, vp = (VF2.pack_heads(t) for t in (q, k, v))
    n = jnp.asarray([512, 1, 256, 300], jnp.int32)
    o, lse = VF2.packed_flash_attention_with_lse(qp, kp, vp, n, block_q=256, block_k=256, interpret=True)
    o2 = VF2.packed_flash_attention(qp, kp, vp, n, block_q=256, block_k=256, interpret=True)
    assert lse.shape == (B, H // 2, 2, N, 128) and lse.dtype == jnp.float32
    assert float(jnp.max(jnp.abs(o - o2))) == 0.0                                     # the same forward
    ref = _ref_lse(qp, kp, n)                                                        # [B, H, N]
    rows = np.arange(N)[None, :] < np.asarray(n)[:, None]
    for p in range(H // 2):
        for j in range(2):
            got = lse[:, p, j, :, :]                                                   # [B, N, 128]
            assert float(jnp.max(jnp.abs(got - got[..., :1]))) == 0.0                  # lanes equal
            err = jnp.abs(got[..., 0] - ref[:, 2 * p + j])
            assert float(jnp.max(jnp.where(rows, err, 0.0))) < 1e-4, (p, j)
            assert float(jnp.max(jnp.abs(jnp.where(rows, 0.0, got[..., 0])))) == 0.0  # dead rows 0


@pytest.mark.parametrize("bq,bk", [(256, 256), (512, 256), (256, 512)])
def test_gradient_matches_dense_reference(bq, bk):
    B, H, N = 6, 4, 1024
    q, k, v = _inputs(B, H, N, jnp.float32, seed=4)
    qp, kp, vp = (VF2.pack_heads(t) for t in (q, k, v))
    n = jnp.asarray([1024, 1, 256, 257, 700, 100], jnp.int32)
    g = jnp.asarray(np.random.default_rng(5).standard_normal(qp.shape), jnp.float32)

    def loss_ref(a, b, c):
        return jnp.sum(VF2.reference(a, b, c, n) * g)

    def loss_kern(a, b, c):
        return jnp.sum(VF2.packed_flash_attention_vjp(a, b, c, n, block_q=512, block_k=256, bwd_block_q=bq,
                                                      bwd_block_k=bk, interpret=True) * g)

    ref = jax.grad(loss_ref, argnums=(0, 1, 2))(qp, kp, vp)
    got = jax.grad(loss_kern, argnums=(0, 1, 2))(qp, kp, vp)
    rows = np.arange(N)[None, :] >= np.asarray(n)[:, None]                              # dead rows / keys
    for name, r, t in zip("qkv", ref, got):
        assert t.shape == r.shape and t.dtype == r.dtype, name
        scale = float(jnp.max(jnp.abs(r)))
        err = float(jnp.max(jnp.abs(t - r)))
        assert err < 2e-4 * scale, (name, err, scale)
        assert float(jnp.max(jnp.abs(jnp.where(rows[:, None, :, None], t, 0.0)))) == 0.0, name   # exactly zero


def test_gradient_bf16_close_to_float32_reference():
    B, H, N = 3, 2, 512
    q, k, v = _inputs(B, H, N, jnp.bfloat16, seed=6)
    qp, kp, vp = (VF2.pack_heads(t) for t in (q, k, v))
    n = jnp.asarray([512, 300, 129], jnp.int32)
    g = jnp.asarray(np.random.default_rng(7).standard_normal(qp.shape), jnp.bfloat16)
    ref = jax.grad(lambda a, b, c: jnp.sum(VF2.reference(a, b, c, n) * g.astype(jnp.float32)), argnums=(0, 1, 2))(
        *(t.astype(jnp.float32) for t in (qp, kp, vp)))
    got = jax.grad(lambda a, b, c: jnp.sum(VF2.packed_flash_attention_vjp(
        a, b, c, n, block_q=256, block_k=256, bwd_block_q=256, bwd_block_k=256, interpret=True).astype(jnp.float32) * g),
        argnums=(0, 1, 2))(qp, kp, vp)
    for name, r, t in zip("qkv", ref, got):
        assert t.dtype == jnp.bfloat16, name
        err = float(jnp.max(jnp.abs(t.astype(jnp.float32) - r)))
        assert err < 3e-2 * float(jnp.max(jnp.abs(r))), (name, err)


def test_backward_rejects_bad_shapes():
    q, k, v = (VF2.pack_heads(t) for t in _inputs(1, 2, 256, jnp.float32))
    n = jnp.asarray([256], jnp.int32)
    o, lse = VF2.packed_flash_attention_with_lse(q, k, v, n, block_q=256, block_k=256, interpret=True)
    with pytest.raises(ValueError):
        VF2.packed_flash_attention_backward(q, k, v, n, o, lse[:, :, :1], o, block_q=256, block_k=256, interpret=True)
    with pytest.raises(ValueError):
        VF2.packed_flash_attention_backward(q, k, v, n, o, lse, o, block_q=256, block_k=100, interpret=True)
