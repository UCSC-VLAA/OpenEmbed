"""StepFactory.precompile: compiling a train program from abstract inputs ahead of time yields an executable that
train_step() then hands out for the same key, callable with the real arrays and giving the jit's results."""
from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.join(os.path.dirname(_HERE), "src"), os.path.join(os.path.dirname(_HERE), "conversion"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax  # noqa: E402

from openembed import model_tpu as MT  # noqa: E402
from openembed import train_step as TS  # noqa: E402
import test_train_step as T  # noqa: E402


def _abstract(tree):
    return jax.tree_util.tree_map(lambda x: jax.ShapeDtypeStruct(tuple(x.shape), x.dtype, sharding=x.sharding), tree)


def test_precompiled_executable_is_used_and_matches_jit():
    g = T.geometry("t2t")
    batch = T.host_batch("t2t", g)
    ctx = T.make_ctx()
    arrays, _ = MT.prepare_host_batch(batch, g, vision_config=ctx["qcfg"].vision_config)
    dev = TS.put_host_batch(arrays, ctx["mesh"])
    sig = TS.host_batch_signature(arrays)
    frozen = TS.replicate_tree(ctx["frozen_host"], ctx["mesh"])
    st = TS.replicate_tree(ctx["state"], ctx["mesh"])
    fac = ctx["factory"]
    assert not fac.has_executable(sig, 1, None, None)
    comp = fac.precompile(sig, arrays.keys(), 1, None, None, _abstract(st), _abstract(frozen), _abstract(dev))
    assert fac.has_executable(sig, 1, None, None)
    assert fac.train_step(sig, arrays.keys()) is comp                       # the loop gets the executable
    assert fac.precompile(sig, arrays.keys(), 1, None, None, _abstract(st), _abstract(frozen), _abstract(dev)) is comp
    new_c, m_c = comp(st, frozen, dev)
    m_c = TS.metrics_to_host(m_c)
    # a fresh factory (no executable) runs the plain jit on the same inputs
    ctx2 = T.make_ctx()
    new_j, m_j, _, _ = T.run_step(ctx2, g, batch)
    assert np.isfinite(m_c["loss"]) and abs(float(m_c["loss"]) - float(m_j["loss"])) <= 1e-6 * max(1.0, abs(float(m_j["loss"])))
    assert int(m_c["tokens"]) == int(m_j["tokens"]) and int(new_c.step) == int(new_j.step) == 1
    la, lb = jax.tree_util.tree_leaves(new_c.trainable), jax.tree_util.tree_leaves(new_j.trainable)
    assert all(np.allclose(np.asarray(a), np.asarray(b), rtol=1e-6, atol=1e-7) for a, b in zip(la, lb))
