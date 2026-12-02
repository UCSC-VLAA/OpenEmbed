"""Tables for the datasets-tree report, rendered from CATALOG.json, the cards and the build gate reports.

    PYTHONPATH=src python3 -m openembed.datasets_tree.report --out <scratch>/tree_tables.md
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import sys

from openembed.datasets_tree import gcs as G
from openembed.datasets_tree import layout as L


def _n(x) -> str:
    return f"{x:,}" if isinstance(x, int) else ("–" if x in (None, "") else str(x))


def _gb(b) -> str:
    return f"{b / 1e9:,.2f}" if isinstance(b, (int, float)) and b else "–"


def load(tree_root: str, build_root: str) -> tuple[dict, dict, dict]:
    cat = G.read_json(f"{tree_root}/CATALOG.json")
    if cat is None:
        raise SystemExit(f"no CATALOG.json under {tree_root}")
    with cf.ThreadPoolExecutor(max_workers=16) as ex:
        cards = dict(zip([e["id"] for e in cat["datasets"]], ex.map(G.read_json, [e["card"] for e in cat["datasets"]])))

        def gate_uri(e):                 # the card names its build's gate report (rebuilds live in another root)
            return (((cards.get(e["id"]) or {}).get("build") or {}).get("gate_report")
                    or f"{build_root}/gate/{L.slug(e['id'])}.json")

        rew = [e for e in cat["datasets"] if e["mode"] == "rewritten"]
        gates = dict(zip([e["id"] for e in rew], ex.map(G.read_json, [gate_uri(e) for e in rew])))
    return cat, cards, gates


def tables(cat: dict, cards: dict, gates: dict) -> str:
    out = []
    A = out.append
    modes = collections.Counter(e["mode"] for e in cat["datasets"])
    status = collections.Counter((e["mode"], e["status"]) for e in cat["datasets"])
    A("### Counts")
    A("")
    A("| mode | datasets | status |")
    A("|---|---:|---|")
    for m in L.MODES:
        st = ", ".join(f"{s} {n}" for (mm, s), n in sorted(status.items()) if mm == m)
        A(f"| {m} | {modes.get(m, 0)} | {st} |")
    A("")
    removed = collections.Counter()
    for e in cat["datasets"]:
        if e["mode"] == "rewritten" and e["status"] == "ready":
            for k, v in (e.get("removed") or {}).items():
                if isinstance(v, int):
                    removed[k] += v
    A("### Rows removed by the rewrite (ready rewritten datasets)")
    A("")
    A("| reason | rows |")
    A("|---|---:|")
    for k in ("contamination", "duplicates_within", "duplicates_cross_dataset", "invalid"):
        A(f"| {k} | {removed.get(k, 0):,} |")
    A("")
    A("### Per dataset")
    A("")
    A("| dataset | mode | status | shards | GB | clean rows | adapter rows in | contamination | dup within | "
      "dup cross | invalid (raw) | gate |")
    A("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for e in sorted(cat["datasets"], key=lambda e: (L.MODES.index(e["mode"]), e["category_dir"], e["id"])):
        card = cards.get(e["id"]) or {}
        rem = (card.get("cleaning") or {}).get("removed") or {}
        g = gates.get(e["id"]) or {}
        gate = ("PASS" if g.get("passed") else "FAIL") if g else ("relocation " + ("PASS" if ((card.get("results") or {})
                .get("relocation") or {}).get("passed") else "–") if e["mode"] == "relocated" else "–")
        rows_in = ((card.get("cleaning") or {}).get("rows_in") or {}).get("adapter_rows")
        mode = e["mode"] + (f" {e['build_id']}" if e.get("build_id") not in (None, "v1") else "")
        A(f"| `{e['id']}` | {mode} | {e['status']} | {_n(e.get('shards'))} | {_gb(e.get('bytes'))} | "
          f"{_n(e.get('rows')) if e.get('rows_exact') else '~' + _n(e.get('rows'))} | {_n(rows_in)} | "
          f"{_n((rem.get('contamination') or {}).get('rows'))} | {_n((rem.get('duplicates_within') or {}).get('rows'))} | "
          f"{_n((rem.get('duplicates_cross_dataset') or {}).get('rows'))} | "
          f"{_n((rem.get('invalid') or {}).get('raw_records'))} | {gate} |")
    A("")
    rebuilt = [(e["id"], cards.get(e["id"]) or {}) for e in cat["datasets"] if e.get("superseded_builds")]
    if rebuilt:
        A("### Rebuilds (current build vs the build it supersedes)")
        A("")
        A("| dataset | current | superseded | rows before -> after | removed on top | kept records byte-identical | "
          "unexpected | reason |")
        A("|---|---|---|---:|---:|---:|---:|---|")
        for name, card in sorted(rebuilt):
            sup = (card.get("superseded_builds") or [{}])[-1]
            pc = (card.get("results") or {}).get("previous_build_check") or {}
            unexpected = sum(int(pc.get(k, 0)) for k in ("dropped_unexpected", "changed_unexpected", "added"))
            A(f"| `{name}` | {card['physical'].get('build_id')} | {sup.get('build_id')} | {_n(sup.get('rows'))} -> "
              f"{_n(card['physical'].get('rows'))} | {_n(pc.get('dropped_removed'))} | {_n(pc.get('identical'))} | "
              f"{unexpected} | {sup.get('reason', '')} |")
        A("")
    A("### Equivalence gate details (rewritten)")
    A("")
    A("| dataset | adapter rows | expected | shards rows | sampled records byte-equal | mismatches | record problems |")
    A("|---|---:|---:|---:|---:|---:|---:|")
    for name, g in sorted(gates.items()):
        if g:
            A(f"| `{name}` | {g['adapter_rows']:,} | {g['expected_rows']:,} | {g['rows']:,} | {g['sampled_checked']:,} | "
              f"{g['field_mismatches']} | {g['record_problems']} |")
    A("")
    return "\n".join(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--tree-root", default=L.TREE_ROOT)
    ap.add_argument("--build-root", default=L.build_dir())
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    cat, cards, gates = load(args.tree_root, args.build_root)
    with open(args.out, "w") as fh:
        fh.write(tables(cat, cards, gates))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
