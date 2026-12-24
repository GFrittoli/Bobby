"""Build a starting configuration from a grid (or tables) folder.

    from bobby.gui.discover import inspect_grid, starter_config
    info = inspect_grid("/path/to/grid", sn_folder="/path/to/dL")   # what is in it
    raw = starter_config(info)                                       # a valid config to start from

Read from the grid (layout in bobby/grids.py):

* the varied parameters: every sub-folder with ``unlensed/`` (except fiducial/),
  grouped by name (``parameter_groups``);
* the stencil ε: the ``_pl_eps_*/_mn_eps_*`` file names;
* the fields: the keys of ``fiducial/unlensed/fiducial.npz`` (T, E, P = CMB
  lensing φ, and W1, W2, … for the tomographic bins), and ℓ_max;
* **which W bins are galaxy clustering and which weak lensing**, from the grid
  itself (``classify_bins``): a bin whose auto-spectrum responds to a
  galaxy-bias parameter (b1, b2, …) is clustering; one that responds to an
  intrinsic-alignment parameter (AIA, …) but not to bias is lensing. Without
  such parameters the split is guessed and flagged;
* the fiducials: ``grid_meta.json``; else those of a config in ``configs/``
  that uses the same grid; else 1.0, flagged (the derivative is divided by the
  fiducial, so they must be entered).

An optional supernova folder (one d_L .npy per parameter, ``z.npy``) adds a
supernova probe; its sample is copied from a config using that folder when
there is one, else built from ``z.npy`` with σ_μ = 0.15 (flagged).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .. import grids

ROOT = Path(__file__).resolve().parents[2]
COSMOLOGY = {"Omegam", "Omegab", "Omegac", "omegam", "ob", "om", "obh2", "omch2", "H0", "h", "ns", "sigma8", "s8",
             "As", "logA", "ln10As", "mnu", "Mnu", "tau", "w0", "wa", "w", "Omegak", "Omk", "Neff", "YHe", "M"}
GROUPS = (("galaxy bias", re.compile(r"^(b\d+|bias.*|b_\w+)$")),
          ("magnification", re.compile(r"^(m\d+|mag.*|s\d+)$")),
          ("intrinsic alignments", re.compile(r"^(A_?IA|eps_?IA|beta_?IA|eta_?IA|.*IA)$")),
          ("shear bias", re.compile(r"^(shear_bias_\d+|m_shear_\d+)$")))
GROUP_ORDER = ("cosmology", "model", "galaxy bias", "magnification", "intrinsic alignments", "shear bias", "supernovae")


def parameter_group(name: str) -> str:
    """cosmology / galaxy bias / magnification / intrinsic alignments / shear bias / model (the rest)."""
    if name in COSMOLOGY:
        return "cosmology"
    for group, pattern in GROUPS:
        if pattern.match(name):
            return group
    return "model"


def parameter_groups(names) -> dict:
    out = {}
    for n in names:
        out.setdefault(parameter_group(n), []).append(n)
    return {g: out[g] for g in GROUP_ORDER if g in out}


def _eps_from_name(name: str):
    m = re.fullmatch(r"_(pl|mn)_eps_(\d)p(\d)E-(\d+)\.npz", name)
    if not m:
        return None
    value = float(f"{m.group(2)}.{m.group(3)}e-{m.group(4)}")
    return value if m.group(1) == "pl" else -value


def _fields(keys) -> list[str]:
    seen = []
    for k in keys:
        for f in k.split("x"):
            if f not in seen:
                seen.append(f)
    order = {"T": 0, "E": 1, "P": 2}
    return sorted(seen, key=lambda f: (0, order[f]) if f in order else (1, int(re.sub(r"\D", "", f) or 0), f))


def classify_bins(path, w_fields, parameters, eps) -> tuple[list, list, str]:
    """(clustering bins, lensing bins, how) of the tomographic fields of a grid."""
    path = Path(path)
    meta = path / "grid_meta.json"
    if meta.exists():                                    # written by Bobby's grid maker
        fields = json.loads(meta.read_text()).get("fields") or {}
        if fields and all(f in fields for f in w_fields):
            gc = [f for f in w_fields if fields[f]["kind"] == "counts"]
            wl = [f for f in w_fields if fields[f]["kind"] == "lensing"]
            return gc, wl, "from grid_meta.json (written when the grid was made)"
    bias = [p for p in parameters if parameter_group(p) == "galaxy bias"]
    ia = [p for p in parameters if parameter_group(p) == "intrinsic alignments"]
    step = max((e for e in eps if e > 0), default=None)
    if not w_fields or step is None or not (bias or ia):
        return _halves(w_fields) + ("guessed: first half clustering, second half lensing",)
    keys = [f"{f}x{f}" for f in w_fields]
    name = grids.perturbation_filename(step)
    _, fid = grids._read_block(path / "fiducial" / "unlensed" / "fiducial.npz",
                               path / "fiducial" / "lensed" / "fiducial.npz", keys)

    def responds(param):
        _, up = grids._read_block(path / param / "unlensed" / name, path / param / "lensed" / name, keys)
        rel = np.abs(up[2:] - fid[2:]) / np.maximum(np.abs(fid[2:]), 1e-300)
        return np.nanmax(rel, axis=0) > 1e-6

    to_bias = np.zeros(len(w_fields), bool)
    for p in bias:
        to_bias |= responds(p)
    to_ia = np.zeros(len(w_fields), bool)
    for p in ia:
        to_ia |= responds(p)
    gc = [f for f, b in zip(w_fields, to_bias) if b]
    wl = [f for f, b, a in zip(w_fields, to_bias, to_ia) if a and not b]
    unknown = [f for f in w_fields if f not in gc and f not in wl]
    how = f"from the grid: bins responding to {', '.join(bias) or '-'} = clustering, " \
          f"to {', '.join(ia) or '-'} (and not to bias) = lensing"
    if unknown:
        how += f"; undecided: {unknown} (put with clustering, check)"
        gc += unknown
    return gc, wl, how


def _halves(w):
    n = len(w) // 2 if len(w) % 2 == 0 and len(w) > 1 else len(w)
    return w[:n], w[n:]


def configs_using(grid_path, folder=ROOT / "configs"):
    """Configs whose theory.cl_grid.path (or sn_grid) is this folder: [(path, raw)]."""
    grid_path = Path(grid_path).resolve()
    out = []
    for p in sorted(Path(folder).glob("*.json"), key=lambda q: (q.name == "TEMPLATE.json", q.name)):
        try:
            raw = json.loads(p.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        th = raw.get("theory", {})
        for key in ("cl_grid", "sn_grid"):
            g = th.get(key, {}).get("path")
            if g and (p.parent / g).resolve() == grid_path:
                out.append((p, raw))
    return out


def inspect_sn(folder) -> dict:
    folder = Path(folder).expanduser().resolve()
    files = sorted(f.stem for f in folder.glob("*.npy") if f.stem != "z")
    if not files:
        raise ValueError(f"{folder}: no d_L .npy files")
    shape = np.load(folder / f"{files[0]}.npy", mmap_mode="r").shape
    return {"path": str(folder), "files": files, "n_sn": int(shape[-1]),
            "z": str(folder / "z.npy") if (folder / "z.npy").exists() else None}


def inspect_grid(path, sn_folder=None) -> dict:
    """What a grid or tables source holds. Raises ValueError if it is neither."""
    path = Path(path).expanduser().resolve()
    warnings = []
    if path.is_file() and path.suffix == ".npz":
        with np.load(path) as d:
            if not {"cls", "ell", "derivatives", "keys", "params"} <= set(d.files):
                raise ValueError(f"{path}: not a tables file (needs cls, ell, derivatives, keys, params)")
            keys = [str(k) for k in d["keys"]]
            params = [str(p) for p in d["params"]]
            fid = dict(zip(params, map(float, d["fiducials"]))) if "fiducials" in d.files else {}
            ell = d["ell"]
        fields = _fields(keys)
        w = [f for f in fields if f.startswith("W")]
        gc, wl = _halves(w)
        info = {"kind": "tables", "path": str(path), "parameters": params, "fiducials": fid, "fields": fields,
                "keys": keys, "lmax": int(ell[-1]), "lmin": int(ell[0]), "epsilons": [], "clustering": gc,
                "lensing": wl, "bins_how": "guessed (tables carry no derivative stencil)", "fiducials_from": "tables"}
        if not fid:
            warnings.append("no fiducials in the tables: enter them")
    else:
        fid_file = path / "fiducial" / "unlensed" / "fiducial.npz"
        if not fid_file.exists():
            raise ValueError(f"{path}: no fiducial/unlensed/fiducial.npz (not a Bobby grid)")
        with np.load(fid_file) as d:
            keys = [k for k in d.files if "x" in k]
            lmax = int(np.asarray(d["ls"])[-1])
        params = sorted(p.name for p in path.iterdir()
                        if p.is_dir() and p.name != "fiducial" and (p / "unlensed").is_dir())
        eps = set()
        for p in params[:3]:
            eps |= {e for e in (_eps_from_name(f.name) for f in (path / p / "unlensed").iterdir()) if e is not None}
        eps = sorted(eps | {0.0})
        fields = _fields(keys)
        w = [f for f in fields if f.startswith("W")]
        gc, wl, how = classify_bins(path, w, params, eps)
        fid = grids.meta_fiducials(path)
        source = "grid_meta.json" if fid else ""
        if not all(p in fid for p in params):
            for cfg_path, raw in configs_using(path):
                given = {k: v for k, v in raw.get("model", {}).get("parameters", {}).items()
                         if not k.startswith("_") and v is not None}
                if any(p in given for p in params if p not in fid):
                    fid = {**{p: float(v) for p, v in given.items()}, **fid}
                    source = (source + " + " if source else "") + f"configs/{cfg_path.name}"
                    break
        missing = [p for p in params if p not in fid]
        if missing:
            source = (source + "; " if source else "") + f"missing for {missing}"
            warnings.append(f"no fiducial for {missing}: enter them, or keep them fixed "
                            "(the derivative is divided by the fiducial)")
        info = {"kind": "grid", "path": str(path), "parameters": params,
                "fiducials": {p: fid[p] for p in params if p in fid}, "fields": fields, "keys": keys,
                "lmax": lmax, "lmin": 2, "epsilons": eps, "clustering": gc, "lensing": wl, "bins_how": how,
                "fiducials_from": source}
    info["groups"] = parameter_groups(info["parameters"])
    info["cmb"] = [f for f in info["fields"] if f in ("T", "E", "P")]
    info["sn"] = inspect_sn(sn_folder) if sn_folder else None
    info["warnings"] = warnings
    return info


def starter_config(info: dict, name: str = "my_forecast", fsky: float = 0.36, lmin: int = 10,
                   lmax: int | None = None, gc=None, wl=None) -> dict:
    """A valid config for the grid/tables in ``info``: one probe per CMB field (T, E, φ), one
    for the clustering and one for the lensing bins, the supernovae if given, and one case
    with everything. ``gc``/``wl`` override the detected bin split. Guessed values carry a _note."""
    lmax = min(lmax or info["lmax"], info["lmax"])
    gc = list(info["clustering"] if gc is None else gc)
    wl = list(info["lensing"] if wl is None else wl)
    probes, notes = {}, []
    names = {"T": "cmb_T", "E": "cmb_E", "P": "cmb_phi"}
    for f in info["cmb"]:
        noise = {"method": "white", "T_uK_arcmin": 6.0, "P_uK_arcmin": 8.5, "beam_fwhm_arcmin": 1.4} \
            if f != "P" else {"method": "zero"}
        probes[names[f]] = {"kind": "cmb", "fields": [f], "fsky": 0.7,
                            "ell": {"method": "uniform", "lmin": 2 if f != "P" else 8, "lmax": min(lmax, 2000)},
                            "noise": noise}
    if "P" in info["cmb"]:
        notes.append("CMB lensing φ has zero noise: give its reconstruction noise as a file")
    if gc:
        probes["clustering"] = {"kind": "galaxy_clustering", "fields": gc, "fsky": fsky,
                                "ell": {"method": "uniform", "lmin": lmin, "lmax": lmax},
                                "noise": {"method": "shot", "n_gal_arcmin2": 30.0}}
    if wl:
        probes["lensing"] = {"kind": "weak_lensing", "fields": wl, "fsky": fsky, "shear_bias": False,
                             "ell": {"method": "uniform", "lmin": lmin, "lmax": lmax},
                             "noise": {"method": "shape", "n_gal_arcmin2": 30.0, "sigma_e": 0.3}}
    theory = ({"cl_grid": {"path": info["path"], "epsilons": info["epsilons"]}} if info["kind"] == "grid"
              else {"cl_tables": {"format": "npz", "file": info["path"]}})
    sn = info.get("sn")
    if sn:
        used = configs_using(sn["path"])
        spec = next((dict(v) for _, raw in used for v in raw.get("probes", {}).values()
                     if isinstance(v, dict) and v.get("kind") == "supernovae"), None)
        if spec is None:
            spec = {"kind": "supernovae", "sample": {"survey": "custom", "z": sn["z"], "sigma_mu": 0.15}}
            notes.append("supernova sample: redshifts of z.npy, sigma_mu 0.15 (guessed)")
        probes["supernovae"] = spec
        theory["sn_grid"] = {"path": sn["path"],
                             "epsilons": info["epsilons"] or [-0.03, -0.018, -0.006, -0.003, 0.0, 0.003, 0.006, 0.018, 0.03]}
        if "Omegab" in info["parameters"] and "Omegab" not in sn["files"] and "d_ob" in sn["files"]:
            theory["sn_grid"]["files"] = {"Omegab": "d_ob"}
    fid = {p: info["fiducials"].get(p, 1.0) for p in info["parameters"]}
    fixed = [p for p in info["parameters"] if p not in info["fiducials"]]      # no fiducial: fixed until entered
    return {"_note": f"Made by bobby.gui.discover from {info['path']}. Bins: {info['bins_how']}. "
                     f"Fiducials: {info['fiducials_from']}. " + " ".join(notes + info["warnings"]),
            "run_name": name, "output_dir": f"outputs/gui/{name}",
            "model": {"parameters": fid, "fixed": fixed}, "theory": theory, "probes": probes,
            "cases": [{"name": "all", "probes": list(probes)}]}


def examples_for(grid_path) -> list[dict]:
    """Ready-made setups for a grid: every case of the configs that use it (configs/ of Bobby,
    and any .json in the grid folder or its examples/ subfolder). [{label, path, case, note}]"""
    grid_path = Path(grid_path).expanduser().resolve()
    sources = [p for p, _ in configs_using(grid_path)]
    for folder in (grid_path, grid_path / "examples"):
        if folder.is_dir():
            sources += sorted(folder.glob("*.json"))
    out = []
    for path in sources:
        try:
            raw = json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError):
            continue
        note = raw.get("_note", raw.get("description", ""))
        for case in raw.get("cases", []):
            if isinstance(case, dict) and case.get("name"):
                out.append({"label": f"{case['name']}  ({Path(path).name})", "path": str(path), "case": case["name"],
                            "note": note if isinstance(note, str) else ""})
    return out
