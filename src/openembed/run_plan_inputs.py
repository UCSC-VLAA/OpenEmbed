"""Inputs of openembed.run_plan read from the registry and the geometry table (kept apart from run_plan so that module
stays importable with the standard library only)."""
from __future__ import annotations

import dataclasses
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse_share_multipliers(spec: str) -> dict:
    """'enrich/cap_web:2.5,edit/:0.7' -> {'enrich/cap_web': 2.5, 'edit/': 0.7}; factors must be finite and > 0."""
    out = {}
    for item in (spec or "").split(","):
        item = item.strip()
        if not item:
            continue
        name, sep, factor = item.rpartition(":")
        try:
            f = float(factor)
        except ValueError:
            f = float("nan")
        if not sep or not name or not (0.0 < f < float("inf")):
            raise ValueError(f"--share_multipliers: bad entry {item!r} (want NAME:FACTOR with FACTOR > 0)")
        out[name] = f
    return out


def disable_datasets(specs, spec: str):
    """The specs with the datasets that ``spec`` names disabled (--registry_disable). ``spec`` is comma-separated:
    a name prefix disables every dataset whose name starts with it (2026-10-10: 'enrich/,gen/' for runs on the us-east5
    copy of the data, which holds no web-group shards; the loader opens only datasets with a share, so a tiny multiplier
    would still open them); '=<name>' disables that dataset only (2026-11-12: the release's data installer names the
    datasets it did not install this way, since 'mmeb/Visual7W' as a prefix also disables mmeb/Visual7W-Pointing).
    Empty = unchanged. An entry that matches no dataset of the registry is an error (a typo would otherwise leave the
    datasets on)."""
    entries = tuple(p.strip() for p in (spec or "").split(",") if p.strip())
    if not entries:
        return tuple(specs)

    def hit(entry: str, name: str) -> bool:
        return name == entry[1:] if entry.startswith("=") else name.startswith(entry)
    unused = [p for p in entries if not any(hit(p, s_.name) for s_ in specs)]
    if unused:
        raise ValueError(f"--registry_disable: no dataset of the registry matches {unused}")
    return tuple(dataclasses.replace(s_, enabled=False) if any(hit(p, s_.name) for p in entries) else s_
                 for s_ in specs)


def share_multiplier(name: str, multipliers: dict) -> float:
    """The factor of one dataset: its own entry, else the longest family prefix ('edit/') that matches, else 1."""
    if name in multipliers:
        return multipliers[name]
    best = max((k for k in multipliers if k.endswith("/") and name.startswith(k)), key=len, default=None)
    return multipliers[best] if best is not None else 1.0


def training_shares(specs, epoch_cap_budget_pairs: float = 0.0, multipliers: dict | None = None):
    """Shares of the full mixture (--real_datasets all) -> (shares, names of the datasets held at their epoch cap).

    0 = the registry's raw target_share of every enabled dataset (the behaviour of every run up to 2026-09-27).
    > 0 = registry.capped_shares at that many seen pairs: share_i <= epochs_cap_i * rows_i / budget, the excess goes
    to the uncapped datasets of the same category (then to everyone). The schedule normalises the shares, so the two
    forms differ only in the datasets a cap actually binds. ``multipliers`` (parse_share_multipliers) scale the
    target_share of the named datasets / families first; an entry that matches no enabled dataset is an error."""
    multipliers = dict(multipliers or {})
    if multipliers:
        names = [s_.name for s_ in specs if s_.enabled and s_.target_share > 0]
        unused = [k for k in multipliers
                  if not any(n == k or (k.endswith("/") and n.startswith(k)) for n in names)]
        if unused:
            raise ValueError(f"--share_multipliers: no enabled dataset matches {unused}")
        specs = [dataclasses.replace(s_, target_share=float(s_.target_share) * share_multiplier(s_.name, multipliers))
                 for s_ in specs]
    raw = {s_.name: float(s_.target_share) for s_ in specs if s_.enabled and s_.target_share > 0}
    if not epoch_cap_budget_pairs or epoch_cap_budget_pairs <= 0:
        return raw, []
    from openembed.registry import capped_shares
    capped = {n: v for n, v in capped_shares(specs, float(epoch_cap_budget_pairs)).items() if v > 0}
    total = sum(raw.values())
    held = sorted(n for n, v in capped.items() if v < raw[n] / total - 1e-12)
    return capped, held


def geometry_rows_of(specs, table) -> dict[str, int]:
    """dataset -> query rows per host of its geometry, for the enabled datasets."""
    return {s_.name: int(table[s_.geometry].rows) for s_ in specs if s_.enabled and s_.geometry in table}


def plan_inputs(registry: str = "", geometry_table: str = "", *, rows_override: int = 0,
                epoch_cap_budget_pairs: float = 0.0, share_multipliers: str = "", registry_disable: str = ""):
    """(shares of pairs, dataset -> rows, dataset -> geometry rows) of the full mixture."""
    from openembed.registry import load_registry
    specs, _ = load_registry(registry or os.path.join(REPO_ROOT, "configs", "openembed", "stage1_registry.py"))
    specs = disable_datasets(specs, registry_disable)
    shares, _ = training_shares(specs, epoch_cap_budget_pairs, parse_share_multipliers(share_multipliers))
    rows = {s_.name: int(s_.rows or 0) for s_ in specs if s_.name in shares}
    if rows_override:
        grows = {n: int(rows_override) for n in shares}
    else:
        os.environ.setdefault("OPENEMBED_VISUAL_BUDGET", "1024")
        os.environ.setdefault("OPENEMBED_DOC_BUDGET", "1280")
        from openembed.geometry import load_geometry_table
        table = load_geometry_table(geometry_table or os.path.join(REPO_ROOT, "configs", "openembed", "geometries_stage1.py"))
        grows = {n: v for n, v in geometry_rows_of(specs, table).items() if n in shares}
    return shares, rows, grows
