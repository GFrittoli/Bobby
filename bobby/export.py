"""Write the Fisher matrices in another pipeline's format, and compare with reference products.

``export`` (JSON block)::

    "export": {"format": "cmbx", "dir": ".../products/MODEL", "model": "MODEL",
               "names": {"3x2pt_pess": "3x2pt", "SO_opt": "SO_opt", ...},
               "template": ".../old/products", "fsky_per_probe": {"phi": 0.4, "G": 0.36, "L": 0.36}}

cmbx    one pickled dict per case, for external plotting suites: ``<dir>/euclid_outputs_as_ssc_data_<model>_<suffix>_with_SSC.npy``,
        a pickled dict with params, Fish_Gauss, dFish_SSC, Fish_tot (prior-free),
        Fish_prior, the enabled priors and the validation checks of
        ``ssc_pipeline``. ``names`` maps case -> suffix (default: the case names
       , 3x2pt_pess -> 3x2pt, planck_opt -> planck_opt, ...);
        cases without a suffix are skipped. ``template`` copies the multipole
        metadata (ell_min, ell_max, n_ells, ell_ref, n_Cl_ref, fsky_per_probe)
        from the files being replaced.

``compare_with``::

    "compare_with": {"dir": ".../reference_products", "format": "cmbx",
                     "model": "MODEL"}
    "compare_with": {"dir": "../outputs/other_run", "format": "bobby"}

prints, case by case, the relative difference ||A - B|| / ||B|| of Fish_Gauss,
dFish_SSC and Fish_tot and the largest |sigma/sigma_ref - 1| (Fish_tot), the
parameters matched by name, and writes outputs/<run>/comparison.csv.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from . import priors as priors_mod

CMBX_SUFFIX = {
    "3x2pt_pess": "3x2pt", "3x2pt_opt": "opt_3x2pt",
    "planck_pess": "planck", "planck_opt": "planck_opt",
    "SO_pess": "SO", "SO_opt": "SO_opt",
    "S4_pess": "S4", "S4_opt": "S4_opt",
}


def cmbx_stem(model: str, suffix: str) -> str:
    return f"euclid_outputs_as_ssc_data_{model}_{suffix}"


def validation(F_G, dF, F_t):
    """The checks of ssc_pipeline.compute_ssc_for_file."""
    v = {"fish_tot_posdef": True, "min_eig_fish_tot": None,
         "n_neg_dF_diag": int(np.sum(np.diag(dF) < 0)), "sigma_check": None}
    try:
        np.linalg.cholesky(F_t)
    except np.linalg.LinAlgError:
        v["fish_tot_posdef"] = False
    v["min_eig_fish_tot"] = float(np.linalg.eigvalsh(F_t)[0])
    if v["fish_tot_posdef"]:
        sG = np.sqrt(np.diag(np.linalg.inv(F_G)))
        sT = np.sqrt(np.diag(np.linalg.inv(F_t)))
        v["sigma_check"] = float(np.min((sT - sG) / sG))
    v["ok"] = bool(v["fish_tot_posdef"] and v["n_neg_dF_diag"] == 0
                   and (v["sigma_check"] is None or v["sigma_check"] > -1e-8))
    return v


def _names(block, cases):
    names = block.get("names") or {c: s for c, s in CMBX_SUFFIX.items() if c in cases}
    return {c: s for c, s in names.items() if c in cases}


def write(cfg, results, say=print) -> list[Path]:
    """Write the products of ``cfg.export`` for every case of ``results``."""
    block = cfg.export
    dest = cfg.resolve(block["dir"])
    dest.mkdir(parents=True, exist_ok=True)
    names = _names(block, results)
    skipped = [c for c in results if c not in names]
    if skipped:
        say(f"export: no product name for {skipped} (export.names): skipped")
    written = []
    for case, suffix in names.items():
        r = results[case]
        stem = cmbx_stem(block["model"], suffix)
        F_G, dF, F_t = r["Fish_Gauss"], r["dFish_SSC"], r["Fish_tot"]
        out = {
            "Fish_Gauss": F_G, "dFish_SSC": dF, "Fish_tot": F_t,
            "params": [str(p) for p in r["params"]], "n_params": int(len(r["params"])),
            "ell_min": None, "ell_max": None, "n_ells": None, "ell_ref": None, "n_Cl_ref": None,
            "cosmo_tag": "default", "source_file": f"bobby:{cfg.run_name}/{case}",
            "response_mode": "per_ell", "fsky_per_probe": block.get("fsky_per_probe"),
            "validation": validation(F_G, dF, F_t),
            # priors are NOT included in Fish_Gauss / Fish_tot; add Fish_prior to use them
            "Fish_prior": r["Fish_prior"], "priors": [dict(p) for p in priors_mod.enabled_priors(cfg.priors)],
            "fiducials": np.asarray([cfg.fiducials[p] for p in r["params"]]),
            "producer": f"bobby run {cfg.run_name}",
        }
        if block.get("template"):
            old = np.load(cfg.resolve(block["template"]) / f"{stem}_with_SSC.npy", allow_pickle=True).item()
            for k in ("ell_min", "ell_max", "n_ells", "ell_ref", "n_Cl_ref", "fsky_per_probe"):
                out[k] = old.get(k)
            if out["params"] != list(old["params"]):
                raise ValueError(f"export: parameter order of {stem} differs from the template")
        path = dest / f"{stem}_with_SSC.npy"
        np.save(path, out, allow_pickle=True)
        written.append(path)
        say(f"export: {path.name}  ok={out['validation']['ok']}")
    return written


def _reference(cfg, case):
    """(params, Fish_Gauss, dFish_SSC, Fish_tot) of the reference product of a case, or None."""
    block = cfg.compare_with
    root = cfg.resolve(block["dir"])
    if block["format"] == "bobby":
        for path in (root / "fishers" / f"{case}.npz", root / f"{case}.npz"):
            if path.exists():
                with np.load(path, allow_pickle=True) as d:
                    dF = d["dFish_SSC"] if "dFish_SSC" in d.files else np.zeros_like(d["Fish_Gauss"])
                    F_t = d["Fish_tot"] if "Fish_tot" in d.files else d["Fish_Gauss"] - dF
                    return [str(p) for p in d["params"]], d["Fish_Gauss"], dF, F_t
        return None
    model = block.get("model") or (cfg.export or {}).get("model")
    suffix = _names(block, [case]).get(case)
    if not model or not suffix:
        return None
    for folder in (root / model, root):
        path = folder / f"{cmbx_stem(model, suffix)}_with_SSC.npy"
        if path.exists():
            d = np.load(path, allow_pickle=True).item()
            return [str(p) for p in d["params"]], d["Fish_Gauss"], d["dFish_SSC"], d["Fish_tot"]
    return None


def compare(cfg, results, say=print) -> list[dict]:
    """Relative differences against ``cfg.compare_with``, printed and written to comparison.csv."""
    def rel(a, b):
        nb = np.linalg.norm(b)
        return float(np.linalg.norm(a - b) / nb) if nb > 0 else float(np.linalg.norm(a))

    rows = []
    say(f"comparison with {cfg.resolve(cfg.compare_with['dir'])} ({cfg.compare_with['format']})")
    say(f"  {'case':14s} {'Fish_Gauss':>11s} {'dFish_SSC':>11s} {'Fish_tot':>11s} {'sigma (max)':>12s}")
    for case, r in results.items():
        ref = _reference(cfg, case)
        if ref is None:
            say(f"  {case:14s} (no reference product)")
            continue
        names, G, dF, T = ref
        params = list(r["params"])
        missing = [p for p in params if p not in names]
        if missing:
            say(f"  {case:14s} (reference lacks {missing})")
            continue
        idx = [names.index(p) for p in params]
        G, dF, T = (np.asarray(M)[np.ix_(idx, idx)] for M in (G, dF, T))
        live = [params.index(p) for p in r["live"]]
        s_new = np.sqrt(np.diag(np.linalg.inv(r["Fish_tot"][np.ix_(live, live)])))
        s_ref = np.sqrt(np.diag(np.linalg.inv(T[np.ix_(live, live)])))
        row = {"case": case, "Fish_Gauss": rel(r["Fish_Gauss"], G), "dFish_SSC": rel(r["dFish_SSC"], dF),
               "Fish_tot": rel(r["Fish_tot"], T), "sigma_max": float(np.max(np.abs(s_new / s_ref - 1)))}
        rows.append(row)
        say(f"  {case:14s} {row['Fish_Gauss']:11.1e} {row['dFish_SSC']:11.1e} {row['Fish_tot']:11.1e} "
            f"{row['sigma_max']:12.1e}")
    if rows:
        with open(cfg.output_dir / "comparison.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows
