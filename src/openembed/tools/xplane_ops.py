"""Device-time breakdown straight from a profiler ``*.xplane.pb`` (no tensorboard, no trace.json event cap).

WHY: ``jax.profiler`` writes the xplane AND a Chrome ``trace.json.gz`` converted from it, but the conversion keeps at
most ~1M events. On a long step the host threads fill that budget and the TPU lines vanish (2026-09-23,
it2i_large__b400: 1,000,000 host events, 0 device events). The xplane has everything; this reads it with a
descriptor built in code (only ``google.protobuf`` is needed) and aggregates the TPU ``XLA Ops`` line.

What it reports, for ONE TPU core (default the first ``/device:TPU:`` plane):
  * the op timeline span, and the LEAF op time (events that contain no other event -- the ``XLA Ops`` line nests
    ``while`` / ``conditional`` / ``call`` around their bodies, so plain sums double count; see trace_breakdown.py);
  * leaf time by COMPONENT, from the op's framework name (the JAX name stack, ``tf_op`` stat) -- vision tower,
    GDN mixer core, GDN projections, full attention, MLP, norms/other LLM, loss, optimizer, collectives -- and by
    PASS where the name stack says so (``jvp`` / ``transpose`` = backward, ``remat`` = recomputation);
  * the top leaf ops by time with their framework names.

    python src/openembed/tools/xplane_ops.py <dir-or-xplane.pb> [--device TPU:0] [--top 30] [--json out.json]
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
import sys


def _build_messages():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
    F = descriptor_pb2.FieldDescriptorProto
    fdp = descriptor_pb2.FileDescriptorProto(name="xplane_min.proto", package="xmin", syntax="proto3")

    def msg(name, fields, maps=()):
        m = fdp.message_type.add(name=name)
        for fname, num, ftype, label, tname, oneof in fields:
            f = m.field.add(name=fname, number=num, type=ftype, label=label)
            if tname:
                f.type_name = tname
            if oneof is not None:
                f.oneof_index = oneof
        for entry_name, fname, num, vtype in maps:        # map<int64, V>
            e = m.nested_type.add(name=entry_name)
            e.options.map_entry = True
            e.field.add(name="key", number=1, type=F.TYPE_INT64, label=F.LABEL_OPTIONAL)
            e.field.add(name="value", number=2, type=F.TYPE_MESSAGE, label=F.LABEL_OPTIONAL, type_name=vtype)
            m.field.add(name=fname, number=num, type=F.TYPE_MESSAGE, label=F.LABEL_REPEATED,
                        type_name=f".xmin.{name}.{entry_name}")
        return m

    O, R = F.LABEL_OPTIONAL, F.LABEL_REPEATED
    st = msg("XStat", [("metadata_id", 1, F.TYPE_INT64, O, None, None),
                       ("double_value", 2, F.TYPE_DOUBLE, O, None, 0), ("uint64_value", 3, F.TYPE_UINT64, O, None, 0),
                       ("int64_value", 4, F.TYPE_INT64, O, None, 0), ("str_value", 5, F.TYPE_STRING, O, None, 0),
                       ("bytes_value", 6, F.TYPE_BYTES, O, None, 0), ("ref_value", 7, F.TYPE_UINT64, O, None, 0)])
    st.oneof_decl.add(name="value")
    ev = msg("XEvent", [("metadata_id", 1, F.TYPE_INT64, O, None, None), ("offset_ps", 2, F.TYPE_INT64, O, None, 0),
                        ("num_occurrences", 5, F.TYPE_INT64, O, None, 0), ("duration_ps", 3, F.TYPE_INT64, O, None, None),
                        ("stats", 4, F.TYPE_MESSAGE, R, ".xmin.XStat", None)])
    ev.oneof_decl.add(name="data")
    msg("XLine", [("id", 1, F.TYPE_INT64, O, None, None), ("display_id", 10, F.TYPE_INT64, O, None, None),
                  ("name", 2, F.TYPE_STRING, O, None, None), ("display_name", 11, F.TYPE_STRING, O, None, None),
                  ("timestamp_ns", 3, F.TYPE_INT64, O, None, None), ("duration_ps", 9, F.TYPE_INT64, O, None, None),
                  ("events", 4, F.TYPE_MESSAGE, R, ".xmin.XEvent", None)])
    msg("XEventMetadata", [("id", 1, F.TYPE_INT64, O, None, None), ("name", 2, F.TYPE_STRING, O, None, None),
                           ("display_name", 4, F.TYPE_STRING, O, None, None), ("metadata", 3, F.TYPE_BYTES, O, None, None),
                           ("stats", 5, F.TYPE_MESSAGE, R, ".xmin.XStat", None),
                           ("child_id", 6, F.TYPE_INT64, R, None, None)])
    msg("XStatMetadata", [("id", 1, F.TYPE_INT64, O, None, None), ("name", 2, F.TYPE_STRING, O, None, None),
                          ("description", 3, F.TYPE_STRING, O, None, None)])
    msg("XPlane", [("id", 1, F.TYPE_INT64, O, None, None), ("name", 2, F.TYPE_STRING, O, None, None),
                   ("lines", 3, F.TYPE_MESSAGE, R, ".xmin.XLine", None),
                   ("stats", 6, F.TYPE_MESSAGE, R, ".xmin.XStat", None)],
        maps=[("EventMetadataEntry", "event_metadata", 4, ".xmin.XEventMetadata"),
              ("StatMetadataEntry", "stat_metadata", 5, ".xmin.XStatMetadata")])
    msg("XSpace", [("planes", 1, F.TYPE_MESSAGE, R, ".xmin.XPlane", None),
                   ("errors", 2, F.TYPE_STRING, R, None, None), ("warnings", 3, F.TYPE_STRING, R, None, None),
                   ("hostnames", 4, F.TYPE_STRING, R, None, None)])
    pool = descriptor_pool.DescriptorPool()
    pool.Add(fdp)
    get = getattr(message_factory, "GetMessageClass", None)
    if get is None:                                                         # older protobuf
        fac = message_factory.MessageFactory(pool)
        return fac.GetPrototype(pool.FindMessageTypeByName("xmin.XSpace"))
    return get(pool.FindMessageTypeByName("xmin.XSpace"))


def _stat_value(s):
    which = s.WhichOneof("value")
    return getattr(s, which) if which else None


# component rules on the framework op name (JAX name stack), first match wins
COMPONENT_RULES = [
    ("collective", re.compile(r"all-gather|all-reduce|reduce-scatter|collective-permute|all-to-all|psum|all_gather",
                              re.I)),
    # the frozen vision tower is functional code (no flax module names): it runs inside the shard_map body under
    # lax.map (while) + the skip-empty-group lax.cond, outside OpenEmbedQwen35LLM
    # "\)+": in a single-pass program the tower is under jvp(jit(shmap_body)) -- two closing parens; with one the
    # whole tower fell through to "other" (2026-09-25, trace7 it2t_s / t2i_s)
    ("vision", re.compile(r"_vision_local|vision_features|vision_tower|_vision_block|visual|"
                          r"shmap_body\)+/while/body/cond", re.I)),
    ("loss", re.compile(r"infonce|losses|_loss|log_softmax|logsumexp", re.I)),
    ("optimizer", re.compile(r"apply_update|adam|optax|global_norm|clip_by", re.I)),
    ("gdn_proj", re.compile(r"linear_attn/(in_proj_|out_proj)", re.I)),
    ("gdn_core", re.compile(r"linear_attn|gdn_mixer_core|gdr_packed|segment_causal_conv|gated_rms_norm|triangular",
                            re.I)),
    ("attention", re.compile(r"self_attn|dot_product_attention|flash", re.I)),
    ("mlp", re.compile(r"/mlp", re.I)),
    ("llm_other", re.compile(r"OpenEmbedQwen35LLM|blocks|_llm_local|embed_tokens|layernorm|norm", re.I)),
    # LAST resort for unclaimed ops in a while loop at the top of main (outside the shard_map): the row-chunked InfoNCE
    # loss (f32 logits against every gathered column; its name stack carries no "loss"). In GradCache programs the
    # micro-batch loops are also top-level whiles, so read this bucket as "loss + loop glue" there.
    ("loss_loop", re.compile(r"jit\(main\)/(?:transpose\()?(?:jvp\()?while\)*/body", re.I)),
]
# ops the profiler gives no framework name: GDN scan-carried state copies, f32[..., 16, 128, 128]
GDN_STATE_COPY = re.compile(r"^%?copy[.\d]* = f32\[[0-9,]*16,128,128\]")


def component(tf_op: str, hlo_name: str) -> str:
    text = f"{tf_op} {hlo_name}"
    for name, rx in COMPONENT_RULES:
        if rx.search(text):
            return name
    if not tf_op and GDN_STATE_COPY.search(hlo_name or ""):
        return "gdn_core"
    return "other"


def pass_of(tf_op: str) -> str:
    """rematted_computation = the backward's recompute; transpose = backward; jvp = the differentiated forward
    (single pass, or GradCache pass 2); none of these = a forward that is not differentiated (GradCache pass 1).
    Note ``.../checkpoint/...`` alone is just the remat wrapper and appears in every pass."""
    t = tf_op or ""
    if "rematted_computation" in t:
        return "recompute"
    if "transpose(" in t:
        return "backward"
    if "jvp(" in t:
        return "fwd_grad"
    return "fwd_nograd"


def load_xspace(path: str):
    if os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "**", "*.xplane.pb"), recursive=True))
        if not hits:
            sys.exit(f"no *.xplane.pb under {path}")
        path = hits[-1]
    XSpace = _build_messages()
    sp = XSpace()
    with open(path, "rb") as f:
        sp.ParseFromString(f.read())
    return path, sp


def analyze(sp, device: str = "TPU:0", top: int = 30):
    planes = [p for p in sp.planes if p.name.startswith("/device:TPU:")]
    names = sorted(p.name for p in planes)
    pick = [p for p in planes if p.name.endswith(device)] or planes[:1]
    if not pick:
        sys.exit(f"no TPU plane; planes: {[p.name for p in sp.planes]}")
    pl = pick[0]
    smeta = {k: v.name for k, v in pl.stat_metadata.items()}
    emeta = pl.event_metadata
    lines = {ln.name: ln for ln in pl.lines}
    ops = lines.get("XLA Ops")
    if ops is None:
        sys.exit(f"no 'XLA Ops' line on {pl.name}; lines: {list(lines)}")

    def md_stats(md):
        return {smeta.get(s.metadata_id, str(s.metadata_id)): _stat_value(s) for s in md.stats}

    evs = []
    for e in ops.events:
        md = emeta.get(e.metadata_id)
        st = md_stats(md) if md is not None else {}
        for s in e.stats:
            st.setdefault(smeta.get(s.metadata_id, str(s.metadata_id)), _stat_value(s))
        evs.append((e.offset_ps, e.duration_ps, md.name if md is not None else "?",
                    str(st.get("tf_op") or st.get("long_name") or ""), str(st.get("hlo_category") or "")))
    evs.sort(key=lambda x: (x[0], -x[1]))
    # leaves: an event that contains no later-starting event
    leaf = [True] * len(evs)
    stack = []
    for i, (off, dur, *_r) in enumerate(evs):
        while stack and evs[stack[-1]][0] + evs[stack[-1]][1] <= off:
            stack.pop()
        if stack:
            leaf[stack[-1]] = False
        stack.append(i)
    span_ps = (max(o + d for o, d, *_ in evs) - min(o for o, *_ in evs)) if evs else 0
    by_comp, by_pass, by_cat, by_op = (collections.Counter() for _ in range(4))
    op_comp = {}
    op_name = {}
    leaf_ps = 0
    for (off, dur, name, tf_op, cat), lf in zip(evs, leaf):
        if not lf:
            continue
        leaf_ps += dur
        c = component(tf_op, name)
        by_comp[c] += dur
        by_pass[(c, pass_of(tf_op))] += dur
        by_cat[cat or "?"] += dur
        by_op[name] += dur
        op_name.setdefault(name, tf_op)
        op_comp.setdefault(name, c)
    ms = lambda ps: round(ps / 1e9, 2)
    out = {"plane": pl.name, "devices": names, "events": len(evs), "span_ms": ms(span_ps), "leaf_ms": ms(leaf_ps),
           "idle_ms": ms(span_ps - leaf_ps),
           "by_component": {k: ms(v) for k, v in by_comp.most_common()},
           "by_component_pass": {f"{k[0]}/{k[1]}": ms(v) for k, v in by_pass.most_common()},
           "by_hlo_category": {k: ms(v) for k, v in by_cat.most_common()},
           "top_ops": [(n, ms(v), op_name.get(n, "")[:240]) for n, v in by_op.most_common(top)],
           "top_ops_by_component": {c: [(n, ms(v), op_name.get(n, "")[:240]) for n, v in by_op.most_common()
                                        if op_comp.get(n) == c][:top] for c in by_comp},
           "stat_names": sorted(set(smeta.values()))[:60]}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("path")
    ap.add_argument("--device", default="TPU:0")
    ap.add_argument("--top", type=int, default=30)
    ap.add_argument("--json", default="")
    ap.add_argument("--component", default="", help="also list the top ops of this component")
    a = ap.parse_args(argv)
    path, sp = load_xspace(a.path)
    out = analyze(sp, a.device, a.top)
    out["file"] = path
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)
    span = out["span_ms"] or 1.0
    print(f"{path}\n{out['plane']}: {out['events']} op events, span {out['span_ms']} ms, leaf {out['leaf_ms']} ms, "
          f"idle/gaps {out['idle_ms']} ms")
    print("by component (leaf ms, % of span):")
    for k, v in out["by_component"].items():
        print(f"  {k:12s} {v:10.1f}  {100 * v / span:5.1f}%")
    print("by component/pass:")
    for k, v in list(out["by_component_pass"].items())[:24]:
        print(f"  {k:28s} {v:10.1f}  {100 * v / span:5.1f}%")
    print("by HLO category:")
    for k, v in list(out["by_hlo_category"].items())[:15]:
        print(f"  {k:28s} {v:10.1f}  {100 * v / span:5.1f}%")
    print(f"top {a.top} leaf ops:")
    for n, v, tf in out["top_ops"]:
        print(f"  {v:9.1f} ms  {n[:40]:40s} {tf}")
    if a.component:
        print(f"top ops of component {a.component}:")
        for n, v, tf in out["top_ops_by_component"].get(a.component, []):
            print(f"  {v:9.1f} ms  {n[:40]:40s} {tf}")
    print("stat names:", out["stat_names"])


if __name__ == "__main__":
    main()
