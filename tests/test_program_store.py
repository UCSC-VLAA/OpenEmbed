"""Program store (jax.export of train programs): an exported + reinstalled program gives bit-identical outputs to
the jit, round-trips through a local store, refuses a different input structure, and its key changes with code /
config."""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(os.path.dirname(_HERE), "src"), os.path.join(os.path.dirname(_HERE), "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402

from openembed import model_tpu as MT  # noqa: E402
from openembed import program_store as PS  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402


def _abstract(tree):
    return jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=x.sharding), tree)


def _bits(x):
    return np.ascontiguousarray(np.asarray(x)).view(np.uint8).ravel()


def _same(a, b):
    la, lb = jax.tree_util.tree_leaves(a), jax.tree_util.tree_leaves(b)
    assert len(la) == len(lb)
    return all(np.array_equal(_bits(x), _bits(y)) for x, y in zip(la, lb))


def test_exported_program_roundtrips_and_matches_the_jit_bitwise(tmp_path):
    g = T.geometry("t2t")
    batch = T.host_batch("t2t", g)
    ctx = T.make_ctx()
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    sig = TS.host_batch_signature(arrays)
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    st = TS.replicate_tree(ctx["state"], ctx["mesh"])
    fac = ctx["factory"]
    copy = lambda t: jax.tree_util.tree_map(lambda x: x.copy(), t)
    fn = fac.train_step(sig, arrays.keys())
    new_j, m_j = fn(copy(st), frozen, dev)

    blob, trees = fac.export_program(sig, arrays.keys(), 1, None, None, _abstract(st), _abstract(frozen), _abstract(dev))
    assert len(blob) > 1000 and len(trees) > 100
    store = PS.ProgramStore(str(tmp_path / "programs"))
    key = PS.program_key(fac.program_key(sig, 1, None, None), configs={"model": fac.mcfg}, n_devices=1, n_processes=1)
    assert store.get(key) is None
    store.put(key, blob, trees, meta={"geometry": "t2t"})
    got = store.get(key)
    assert got == (blob, trees)
    assert (tmp_path / "programs" / f"{key}.json").exists()

    run = fac.install_exported(sig, 1, None, None, *got)
    assert fac.has_executable(sig, 1, None, None) and fac.train_step(sig, arrays.keys()) is run
    new_e, m_e = run(copy(st), frozen, dev)
    assert _same(new_j, new_e) and _same(m_j, m_e)
    assert abs(float(np.asarray(m_e["loss"])) - float(np.asarray(m_j["loss"]))) == 0.0
    with pytest.raises(ValueError):
        run(copy(st), frozen, dict(dev, extra=dev["input_ids"]))


def test_program_key_tracks_code_and_config(tmp_path):
    f = tmp_path / "prog.py"
    f.write_text("x = 1\n")
    d1 = PS.code_digest((str(f),))
    assert d1 == PS.code_digest((str(f),))
    f.write_text("x = 2\n")
    assert PS.code_digest((str(f),)) != d1
    k = lambda cfg, code: PS.program_key((("a", (1, 2), "int32"), 1, "nothing_saveable"), configs=cfg, n_devices=4,
                                         n_processes=1, code=code)
    assert k({"lr": 1.0}, "c1") == k({"lr": 1.0}, "c1")
    assert k({"lr": 1.0}, "c1") != k({"lr": 2.0}, "c1") != k({"lr": 2.0}, "c2")
    assert len(PS.code_digest()) == 16 and "jax" in PS.versions()


def test_store_accepts_bytearray_payloads(tmp_path):
    """Exported.serialize() returns a bytearray; the store must write it as bytes (GCS upload_from_string rejects
    bytearray -- 2026-09-26 this silently left every .bin unwritten while .json/.trees.pkl landed)."""
    store = PS.ProgramStore(str(tmp_path))
    store.put("k1", bytearray(b"\x01" * 10), bytearray(b"t"), meta={"geometry": "x"})
    got = store.get("k1")
    assert got == (b"\x01" * 10, b"t") and all(isinstance(x, bytes) for x in got)



def test_program_key_ignores_the_lr_schedule():
    """The schedule is a runtime input (state.hparams): 2026-09-26 the formal run missed all 25 stored programs because
    --total_steps 2000 was in the key. Compile-time optimizer constants must still change the key."""
    import dataclasses
    from openembed import trainer as TW
    from openembed.state import OptimConfig
    base = OptimConfig(peak_lr=3e-5, warmup_frac=0.1, total_steps=150)
    other = OptimConfig(peak_lr=1e-5, warmup_frac=0.05, total_steps=2000, min_lr=1e-6, logit_scale_lr_mult=5.0)

    def k(o):
        cfg = TW.program_store_configs("mcfg", o, "loss", "sha", ("data",), "TPU v5")
        return PS.program_key((("a", (1, 2), "int32"), 1, "nothing_saveable"), configs=cfg, n_devices=4, n_processes=1,
                              code="c")

    assert k(base) == k(other)
    assert k(base) != k(dataclasses.replace(base, b2=0.95))
    assert k(base) != k(dataclasses.replace(base, weight_decay=0.0))
    assert k(base) != k(dataclasses.replace(base, grad_clip=0.0))
