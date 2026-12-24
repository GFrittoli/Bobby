"""The data vector of a scenario: which probes, which probe pairs, which spectra.

Pure logic, no widgets. A selection is

    active   the probes used (names of the config's probes), no two sharing a field
    kept     the spectra kept, as a set of (field, field) pairs in the global field order

``from_case`` reads a Bobby case into a selection; ``to_case`` writes a
selection as the shortest case that means the same (probes, exclude_fields,
exclude_crosses, auto_only, and only for what is left exclude_spectra or
only_spectra). ``selected_spectra(cfg, case)`` is the reference both directions
are checked against. Probe pairs (the sidebar grid) are blocks of the spectrum
matrix (the Data vector tab); ``presets`` are generated from whatever probes
the config has.
"""
from __future__ import annotations

from fnmatch import fnmatchcase
from itertools import combinations

import numpy as np

from .. import cuts
from ..config import Case

SHORT = {"T": "T", "E": "E", "P": "φ"}


def _matches(a, b, patterns):
    return any(fnmatchcase(f"{a}x{b}", p) or fnmatchcase(f"{b}x{a}", p) for p in patterns)


def probe_label(cfg, name, among=None) -> str:
    """Short label of a probe: T, E, φ for single CMB fields, GC, WL, SN; the probe's name when
    two probes (of ``among``, default all) would get the same label."""
    def short(n):
        p = cfg.probes[n]
        if p.kind == "cmb":
            return "+".join(SHORT.get(f, f) for f in p.fields)
        return {"galaxy_clustering": "GC", "weak_lensing": "WL", "supernovae": "SN"}[p.kind]
    labels = [short(n) for n in (among if among is not None else cfg.probes)]
    lab = short(name)
    return lab if labels.count(lab) == 1 else name


def conflicts(cfg, name) -> list[str]:
    """Other probes sharing a field with this one (they cannot be in the same case)."""
    mine = set(cfg.probes[name].fields)
    return [n for n, p in cfg.probes.items() if n != name and mine & set(p.fields)]


def field_order(cfg) -> list[str]:
    return cfg.all_fields


def _pair(cfg, a, b):
    order = {f: i for i, f in enumerate(field_order(cfg))}
    return (a, b) if order[a] <= order[b] else (b, a)


def owner(cfg, active) -> dict:
    """field -> probe name, over the active probes."""
    return {f: n for n in active if cfg.probes[n].is_cl for f in cfg.probes[n].fields}


def all_spectra(cfg, active) -> list[tuple]:
    """Every spectrum between the fields of the active Cl probes."""
    own = owner(cfg, active)
    fields = [f for f in field_order(cfg) if f in own]
    return [(a, b) for i, a in enumerate(fields) for b in fields[i:]]


def selected_spectra(cfg, case) -> set:
    """The spectra a case keeps by its selection rules (ℓ ranges aside)."""
    fp = cfg.case_fields(case)
    names = [f for f, _ in fp]
    probe_of = {f: p.name for f, p in fp}
    out = set()
    for i, a in enumerate(names):
        for b in names[i:]:
            pa, pb = probe_of[a], probe_of[b]
            if a != b and pa != pb and any({pa, pb} == {x, y} for x, y in case.exclude_crosses):
                continue
            if a != b and pa == pb and pa in case.auto_only:
                continue
            if case.exclude_spectra and _matches(a, b, case.exclude_spectra):
                continue
            if case.only_spectra and not _matches(a, b, case.only_spectra):
                continue
            out.add(_pair(cfg, a, b))
    return out


def from_case(cfg, case) -> tuple[list, set]:
    return list(case.probes), selected_spectra(cfg, case)


def to_case(cfg, name, active, kept) -> dict:
    """The shortest case (JSON dict) with these probes and exactly these spectra."""
    active = [n for n in cfg.probes if n in active]
    cl = [n for n in active if cfg.probes[n].is_cl]
    own = owner(cfg, cl)
    kept = {_pair(cfg, a, b) for a, b in kept if a in own and b in own}
    used = {f for pair in kept for f in pair}
    case = {"name": name, "probes": active}
    exclude_fields = [f for f in field_order(cfg) if f in own and f not in used]
    if exclude_fields:
        case["exclude_fields"] = exclude_fields
    live = [f for f in field_order(cfg) if f in used]
    crosses = []
    for a, b in combinations(cl, 2):
        if not any({own[x], own[y]} == {a, b} for x, y in kept):
            crosses.append([a, b])
    if crosses:
        case["exclude_crosses"] = crosses
    auto = []
    for n in cl:
        mine = [f for f in live if own[f] == n]
        if len(mine) > 1 and not any(own[x] == own[y] == n and x != y for x, y in kept):
            auto.append(n)
    if auto:
        case["auto_only"] = auto
    implied = selected_spectra(cfg, Case(name, active, [tuple(c) for c in crosses], auto, [], [], exclude_fields))
    extra = sorted(implied - kept, key=lambda p: (field_order(cfg).index(p[0]), field_order(cfg).index(p[1])))
    if extra:
        if len(extra) <= len(kept):
            case["exclude_spectra"] = [f"{a}x{b}" for a, b in extra]
        else:
            case["only_spectra"] = [f"{a}x{b}" for a, b in sorted(kept, key=lambda p: (
                field_order(cfg).index(p[0]), field_order(cfg).index(p[1])))]
    return case


# ---------------------------------------------------------------------- probe-pair blocks
def block(cfg, active, a, b) -> set:
    """Spectra of the probe pair (a, b) (a == b: the probe's own spectra)."""
    own = owner(cfg, active)
    return {(x, y) for x, y in all_spectra(cfg, active) if {own[x], own[y]} == {a, b} and (a != b or own[x] == a)}


def block_state(cfg, active, kept, a, b) -> str:
    s = block(cfg, active, a, b)
    if not s:
        return "none"
    n = len(s & kept)
    return "all" if n == len(s) else ("none" if n == 0 else "some")


def set_block(cfg, active, kept, a, b, on, cross_bins=True) -> set:
    """Switch a probe pair on/off. For a == b without cross_bins, only the autos of the bins."""
    s = block(cfg, active, a, b)
    if a == b and not cross_bins:
        s = {(x, y) for x, y in s if x == y}
    return (kept | s) if on else (kept - block(cfg, active, a, b))


def set_cross_bins(cfg, active, kept, on) -> set:
    """Cross-bin spectra (i != j) within every tomographic probe on or off (their autos must be on)."""
    out = set(kept)
    for n in active:
        p = cfg.probes[n]
        if not p.is_cl or len(p.fields) < 2:
            continue
        for x, y in block(cfg, active, n, n):
            if x == y:
                continue
            if on and (x, x) in kept and (y, y) in kept:
                out.add((x, y))
            elif not on:
                out.discard((x, y))
    return out


def activate(cfg, active, kept, name, on) -> tuple[list, set]:
    """Add or remove a probe: adding switches off the probes sharing its fields and keeps all
    its spectra with the probes already on; removing drops its spectra."""
    if on:
        active = [n for n in active if n not in conflicts(cfg, name)] + [name]
        active = [n for n in cfg.probes if n in active]
        own = owner(cfg, active)
        kept = {p for p in kept if p[0] in own and p[1] in own}
        mine = set(cfg.probes[name].fields)
        kept |= {(x, y) for x, y in all_spectra(cfg, active) if x in mine or y in mine}
    else:
        active = [n for n in active if n != name]
        own = owner(cfg, active)
        kept = {p for p in kept if p[0] in own and p[1] in own}
    return active, kept


# ---------------------------------------------------------------------- presets
def describe(cfg, probes, kept) -> str:
    """A name that says what a selection contains: its probes and which crosses are in or out."""
    probes = [n for n in cfg.probes if n in probes]
    lab = {n: probe_label(cfg, n, among=probes) for n in probes}
    cl = [n for n in probes if cfg.probes[n].is_cl]
    names = " + ".join(lab[n] for n in probes)
    pairs = [(a, b) for a, b in combinations(cl, 2) if block(cfg, probes, a, b)]
    missing = [(a, b) for a, b in pairs if block_state(cfg, probes, kept, a, b) == "none"]
    partial = [(a, b) for a, b in pairs if block_state(cfg, probes, kept, a, b) == "some"]
    nb = any(block_state(cfg, probes, kept, n, n) == "some" for n in cl)
    kinds = {cfg.probes[n].kind for n in cl}
    tag = ""
    if {"galaxy_clustering", "weak_lensing"} <= kinds and not missing and not partial:
        extra = [lab[n] for n in cl if cfg.probes[n].kind not in ("galaxy_clustering", "weak_lensing")]
        tag = " (3x2pt" + (" × " + " + ".join(extra) if extra else "") + ")"
    if len(probes) == 1:
        text = f"{names} only"
    elif not pairs:
        text = names
    elif not missing and not partial:
        text = f"{names}, all crosses"
    elif len(missing) == len(pairs):
        text = f"{names}, no crosses between probes"
    else:
        text = f"{names}, without " + ", ".join(f"{lab[a]} × {lab[b]}" for a, b in missing)
        if partial:
            text += " (some " + ", ".join(f"{lab[a]} × {lab[b]}" for a, b in partial) + ")"
    if nb:
        text += ", neighbouring bins only"
    return text + tag


def presets(cfg, active) -> dict:
    """{name: (probes, kept)} generated from the probes of the config, named by their content
    (``describe``), each selection once: everything; each probe alone; each pair of probes with
    its cross; the galaxy block (GC + WL with GC × WL = 3x2pt) crossed with each other probe;
    everything without one probe; everything without one cross; no cross-probe spectra;
    neighbouring bins only."""
    base = [n for n in cfg.probes if n in active] or _default_active(cfg)

    def full(names):
        names = [n for n in cfg.probes if n in names]
        return names, set(all_spectra(cfg, names))

    G = {}                                          # group of each candidate (for the menu)

    def add(group, sel):
        G.setdefault(group, []).append(sel)
    add("Everything", full(base))
    for n in base:
        add("One probe", full([n]))
    cl = [n for n in base if cfg.probes[n].is_cl]
    for a, b in combinations(cl, 2):
        add("Two probes, with their cross", full([a, b]))
    gc = [n for n in cl if cfg.probes[n].kind == "galaxy_clustering"]
    wl = [n for n in cl if cfg.probes[n].kind == "weak_lensing"]
    if gc and wl:
        g = [gc[0], wl[0]]
        others = [n for n in cl if n not in g]
        add("3x2pt and extensions", full(g))
        for n in others:
            add("3x2pt and extensions", full(g + [n]))
        if len(others) > 1:
            add("3x2pt and extensions", full(g + others))
    if len(base) > 1:
        for n in base:
            add("Everything except one probe", full([m for m in base if m != n]))
    names, kept = full(base)
    for a, b in combinations(cl, 2):
        add("Everything except one cross", (names, kept - block(cfg, names, a, b)))
    if len(cl) > 1:
        add("Other", (names, set().union(*(block(cfg, names, n, n) for n in cl))))
    nb = set(kept)
    for n in cl:
        f = cfg.probes[n].fields
        for x, y in block(cfg, names, n, n):
            if x != y and abs(f.index(x) - f.index(y)) > 1:
                nb.discard((x, y))
    if nb != kept:
        add("Other", (names, nb))
    out, seen = {}, set()
    for group, sels in G.items():
        for probes, k in sels:
            key = (tuple(probes), frozenset(k))
            if not k or key in seen:
                continue
            seen.add(key)
            out[describe(cfg, probes, k)] = (probes, k, group)
    return out


def _default_active(cfg):
    out = []
    for n in cfg.probes:
        if not conflicts(cfg, n) or all(c not in out for c in conflicts(cfg, n)):
            out.append(n)
    return out


# ---------------------------------------------------------------------- multipole ranges
def spectrum_ranges(cfg, case, ell_max) -> dict:
    """{(a, b): (lmin, lmax)} of the spectra between the case's fields, with the probes' ℓ blocks,
    the case's ell_cap and spectrum_ell, and covariance.pair_rule (as covariance.case_setup)."""
    fp = cfg.case_fields(case)
    names = [f for f, _ in fp]
    lmin, lmax = cuts.field_ranges(fp, ell_max)
    if case.ell_cap:
        lmin = np.maximum(lmin, case.ell_cap[0])
        lmax = np.minimum(lmax, case.ell_cap[1])
    plo, phi = cuts.pair_ranges(names, lmin, lmax, cfg.covariance["pair_rule"])
    pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i, len(names))]
    out = {}
    for k, (a, b) in enumerate(pairs):
        lo, hi = int(plo[k]), int(phi[k])
        for pattern, (slo, shi) in case.spectrum_ell.items():
            if _matches(a, b, [pattern]):
                lo = int(slo) if slo is not None else lo
                hi = min(int(shi), ell_max) if shi is not None else hi
        out[_pair(cfg, a, b)] = (lo, hi)
    return out
