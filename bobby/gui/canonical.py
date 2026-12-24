"""The GUI's view of a config: physical probes from the grid's header, the config's probes as presets.

A config may define several probes for the same fields: CMB lensing as seen by
Planck, SO or S4; the Euclid bins with pessimistic or optimistic cuts. In the
GUI there is one probe per physical observable, read from the header of the
grid's fiducial file:

    cmb_T  (T)   cmb_E  (E)   cmb_phi  (P = CMB lensing φ)
    clustering   (the W bins that respond to galaxy bias)
    lensing      (the W bins that respond to intrinsic alignments)
    supernovae   (when the config or the user gives a supernova sample)

and how a probe is observed (experiment, ℓ cuts, noise, f_sky) is a *preset*
of that probe, chosen in Settings. Every probe of the original config becomes
a preset of the physical probe(s) it observes, named after it (``SO_lensing``,
``euclid_gc_opt``, …). Physical probes the config does not use (T and E in a
3x2pt × φ config) get a default preset: the noise of a CMB experiment of the
config when its noise file has them, else white noise.

``canonicalize(raw, base_dir, case)`` turns one case of a config into a config
of physical probes with exactly the same spectra and settings (so the same
Fisher matrix); the presets travel with it in ``_presets`` and the chosen ones
in ``_chosen`` (keys starting with "_" are comments for Bobby).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from .. import config as config_mod
from . import datavector as dvl

CMB = (("cmb_T", "T"), ("cmb_E", "E"), ("cmb_phi", "P"))
NOISE_KEY = {"T": "T-T", "E": "E-E", "P": "phi-phi"}


def grid_fields(cfg) -> list[str]:
    """Fields in the header of the grid's fiducial file (or in the tables)."""
    th = cfg.theory
    if "cl_grid" in th:
        fid = cfg.resolve(th["cl_grid"]["path"]) / "fiducial" / "unlensed" / "fiducial.npz"
        with np.load(fid) as d:
            keys = [k for k in d.files if "x" in k]
    elif "cl_tables" in th:
        spec = th["cl_tables"]
        if spec.get("format", "npz") == "npz":
            with np.load(cfg.resolve(spec["file"])) as d:
                keys = [str(k) for k in d["keys"]]
        else:
            return cfg.all_fields
    else:
        return []
    from .discover import _fields
    return _fields(keys)


def _split_cmb(spec, f):
    """The part of a CMB probe spec that concerns field f."""
    out = copy.deepcopy(spec)
    out["fields"] = [f]
    ell = out.get("ell", {"method": "uniform", "lmin": 2, "lmax": 10 ** 9})
    if ell.get("method") == "per_field":
        idx = spec["fields"].index(f) if isinstance(spec.get("fields"), list) else 0
        pick = (lambda v: v[f] if isinstance(v, dict) else (v[idx] if isinstance(v, list) else v))
        out["ell"] = {"method": "uniform", "lmin": int(pick(ell["lmin"])), "lmax": int(pick(ell["lmax"]))}
    noise = out.get("noise", {"method": "zero"})
    if noise.get("method") == "file" and "keys" in noise:
        out["noise"] = {**noise, "keys": {f: noise["keys"].get(f, NOISE_KEY[f])}}
    return out


def _default_cmb(f, presets, lmax, resolve):
    """Presets for a CMB field the config does not use: one per CMB experiment of the config whose
    noise file has this field (same file, block, f_sky); else white noise."""
    out = {}
    for unit, ps in presets.items():
        for label, spec in ps.items():
            n = spec.get("noise", {})
            if spec.get("kind") != "cmb" or n.get("method") != "file" or label in out:
                continue
            try:
                with np.load(resolve(n["file"]), allow_pickle=True, encoding="latin1") as d:
                    has = NOISE_KEY[f] in d[n["block"]].item()
            except Exception:                        # noqa: BLE001
                has = False
            if has:
                lo = 2 if f != "P" else 8
                out[label] = {"kind": "cmb", "fields": [f], "fsky": spec.get("fsky", 0.7),
                              "ell": {"method": "uniform", "lmin": lo, "lmax": int(min(lmax, 3000))},
                              "noise": {"method": "file", "file": str(resolve(n["file"])), "block": n["block"],
                                        "keys": {f: NOISE_KEY[f]}}}
    if not out:
        noise = {"method": "white", "T_uK_arcmin": 6.0, "P_uK_arcmin": 8.5, "beam_fwhm_arcmin": 1.4} if f != "P" \
            else {"method": "zero"}
        out["white noise"] = {"kind": "cmb", "fields": [f], "fsky": 0.7,
                              "ell": {"method": "uniform", "lmin": 2, "lmax": int(min(lmax, 3000))}, "noise": noise}
    return out


def _label(name, unit):
    """Preset label: the probe's name without the words that only repeat the probe."""
    out = name
    for w in ("_lensing", "lensing_", "euclid_", "_gc", "gc_", "_wl", "wl_", "cmb_"):
        out = out.replace(w, "_")
    out = out.strip("_")
    return out or name


def canonicalize(raw, base_dir, case_name, sn_spec=None) -> dict:
    """A config of physical probes for one case of ``raw`` (same spectra and settings)."""
    raw = copy.deepcopy(raw)
    cfg = config_mod.load_config(raw, None, base_dir)
    case = cfg.case(case_name)
    fields = grid_fields(cfg) or cfg.all_fields
    gc = [f for p in cfg.probes.values() if p.kind == "galaxy_clustering" for f in p.fields]
    wl = [f for p in cfg.probes.values() if p.kind == "weak_lensing" for f in p.fields]
    if not gc and not wl and "cl_grid" in cfg.theory:
        from .discover import classify_bins
        w = [f for f in fields if f.startswith("W")]
        gc, wl, _ = classify_bins(cfg.resolve(cfg.theory["cl_grid"]["path"]), w, list(cfg.parameters),
                                  cfg.theory["cl_grid"]["epsilons"])
    gc = [f for f in fields if f in set(gc)]
    wl = [f for f in fields if f in set(wl)]
    units = [(u, f) for u, f in CMB if f in fields]
    unit_fields = {u: [f] for u, f in units}
    if gc:
        unit_fields["clustering"] = gc
    if wl:
        unit_fields["lensing"] = wl
    has_sn = any(not p.is_cl for p in cfg.probes.values()) or sn_spec is not None
    if has_sn:
        unit_fields["supernovae"] = []
    kinds = {"cmb_T": "cmb", "cmb_E": "cmb", "cmb_phi": "cmb", "clustering": "galaxy_clustering",
             "lensing": "weak_lensing", "supernovae": "supernovae"}
    # every config probe becomes a preset of the physical probe(s) it observes
    presets = {u: {} for u in unit_fields}
    source = {}                                     # (unit, label) -> original probe name
    for name, p in cfg.probes.items():
        spec = {k: v for k, v in copy.deepcopy(raw["probes"][name]).items() if not k.startswith("_")}
        if p.kind == "cmb":
            for u, f in units:
                if f in p.fields:
                    lab = _label(name, u)
                    presets[u][lab] = _split_cmb(spec, f)
                    source[(u, lab)] = name
        elif p.kind == "supernovae":
            lab = _label(name, "supernovae")
            presets["supernovae"][lab] = spec
            source[("supernovae", lab)] = name
        else:
            u = "clustering" if p.kind == "galaxy_clustering" else "lensing"
            if u in presets:
                lab = _label(name, u)
                presets[u][lab] = {**spec, "fields": list(p.fields)}
                source[(u, lab)] = name
    if sn_spec is not None and not presets.get("supernovae"):
        presets["supernovae"]["sample"] = sn_spec
    lmax = 10 ** 9
    for u, f in units:
        if not presets[u]:
            presets[u] = _default_cmb(f, presets, lmax, cfg.resolve)
    for u in ("clustering", "lensing"):
        if u in presets and not presets[u]:
            noise = {"method": "shot", "n_gal_arcmin2": 30.0} if u == "clustering" else \
                {"method": "shape", "n_gal_arcmin2": 30.0, "sigma_e": 0.3}
            presets[u]["default"] = {"kind": kinds[u], "fields": unit_fields[u], "fsky": 0.36,
                                     "ell": {"method": "uniform", "lmin": 10, "lmax": 1500}, "noise": noise}
    # the preset of each physical probe in this case: the one made from a probe of the case
    chosen = {}
    for u in presets:
        used = [lab for lab in presets[u] if source.get((u, lab)) in case.probes]
        if used:
            chosen[u] = used[0]
    for u in presets:                               # unused probes follow the experiment of the used ones
        if u not in chosen:
            same = [lab for lab in chosen.values() if lab in presets[u]]
            chosen[u] = same[0] if same else next(iter(presets[u]))
    probes = {u: {**copy.deepcopy(presets[u][chosen[u]]), "kind": kinds[u]} for u in presets}
    for u in ("clustering", "lensing"):
        if u in probes:
            probes[u]["fields"] = unit_fields[u]
    new = {k: v for k, v in raw.items() if k not in ("probes", "cases", "bias", "plots")}
    new["probes"] = probes
    new["cases"] = [{"name": case_name, "probes": list(probes)}]
    new["_presets"] = presets
    new["_chosen"] = chosen
    # same spectra as the original case
    ccfg = config_mod.load_config(new, None, base_dir)
    kept = dvl.selected_spectra(cfg, case)
    active = [u for u in probes if (u == "supernovae" and any(not cfg.probes[p].is_cl for p in case.probes))
              or (u != "supernovae" and any(f in {x for s in kept for x in s} for f in unit_fields[u]))]
    spec = dvl.to_case(ccfg, case_name, active, kept)
    for key in ("ell_cap", "spectrum_ell"):
        if getattr(case, key):
            spec[key] = copy.deepcopy(getattr(case, key))
    new["cases"] = [spec]
    return new


def apply_preset(raw, unit, label) -> dict:
    """The probes block with physical probe ``unit`` switched to one of its presets."""
    spec = copy.deepcopy(raw["_presets"][unit][label])
    probes = copy.deepcopy(raw["probes"])
    keep_fields = probes[unit].get("fields")
    probes[unit] = {**spec, "kind": probes[unit]["kind"]}
    if keep_fields and probes[unit]["kind"] in ("galaxy_clustering", "weak_lensing"):
        probes[unit]["fields"] = keep_fields
    return probes


def preset_summary(spec, lmax=None) -> str:
    """What a probe preset sets, in a few words: ℓ cuts, f_sky, noise."""
    ell = spec.get("ell", {})
    m = ell.get("method", "uniform")
    if m == "uniform":
        hi = ell.get("lmax", 10 ** 9)
        hi = "grid max" if hi >= 10 ** 8 else (min(hi, lmax) if lmax else hi)
        e = f"ℓ {ell.get('lmin', 2)}–{hi}"
    elif m == "per_field":
        lo, hi = ell.get("lmin"), ell.get("lmax")
        lo = lo if np.isscalar(lo) else (min(lo.values()) if isinstance(lo, dict) else min(lo))
        his = list(hi.values()) if isinstance(hi, dict) else ([hi] if np.isscalar(hi) else hi)
        e = f"ℓ from {lo}, ℓ_max {min(his)}–{max(his)} per bin" if len(set(his)) > 1 else f"ℓ {lo}–{his[0]}"
    elif m == "kmax_nl":
        e = (f"k_max(z): σ(π/2k) = {ell.get('sigma_max', 0.5)}" if ell.get("criterion", "sigma_R") == "sigma_R"
             else f"k_max(z) = {ell.get('c', 0.75)}/σ_d")
    else:
        e = f"k_max {ell.get('kmax')} {ell.get('k_units', 'h/Mpc')}"
    n = spec.get("noise", {})
    if n.get("method") == "file":
        keys = n.get("keys") or {}
        what = n.get("block") or Path(str(n.get("file", ""))).name
        key = next(iter(keys.values()), None) or n.get("key") or n.get("key_pattern")
        noise = f"noise {what}" + (f" {key}" if key else "")
    else:
        noise = {"shot": "shot noise", "shape": "shape noise", "white": "white noise", "constant": "constant noise",
                 "zero": "no noise"}.get(n.get("method"), n.get("method", ""))
    return f"{e}, f_sky {spec.get('fsky', '?')}, {noise}"
