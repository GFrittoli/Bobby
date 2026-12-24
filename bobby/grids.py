"""Read precomputed theory: angular power spectra (Cls) and luminosity distances.

Cl grid (CAMB/EFTCAMB output, one folder per varied parameter)::

    <grid>/fiducial/{unlensed,lensed}/fiducial.npz
    <grid>/<param>/{unlensed,lensed}/_pl_eps_3p0E-03.npz ... _mn_eps_3p0E-02.npz

Each file maps a spectrum label ('W1xW14', 'PxP', 'TxE', ...) to
D_ell = ell(ell+1)C_ell/2pi, plus 'ls'. '_pl_eps_3p0E-03' holds the spectra at
theta*(1 + 0.003), '_mn_' at theta*(1 - 0.003). TT, TE, EE are read from the
lensed files, everything else from the unlensed ones.

An optional ``<grid>/grid_meta.json`` (written by the EFTCAMB grid scripts)
records the cosmology the grid was made at; ``meta_fiducials`` reads it, to fill
null fiducials and to check the given ones (``theory.cl_grid.check_meta``).

Single points off the stencil (``derivatives.per_parameter`` method 'points')
are folders with ``unlensed.npz`` and ``lensed.npz`` (any other ``filename``
inside unlensed/ and lensed/ subfolders also works); ``load_point`` reads them.

SN grid (one .npy per parameter, rows = stencil points, columns = supernovae)::

    <grid>/<file>.npy      shape (n_epsilon, n_sn), d_L in Mpc
    <grid>/z.npy           optional: the redshifts, checked against the sample
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

LENSED_KEYS = {"TxT", "TxE", "ExE"}


def get_keys(fields: Sequence[str]) -> tuple[str, ...]:
    """All spectra 'AxB' of a field list: the upper triangle, row by row."""
    if len(fields) != len(set(fields)):
        raise ValueError("field names must be unique")
    return tuple(f"{a}x{b}" for i, a in enumerate(fields) for b in fields[i:])


def perturbation_filename(epsilon: float) -> str:
    if epsilon == 0:
        return "fiducial.npz"
    sign = "pl" if epsilon > 0 else "mn"
    encoded = format(abs(float(epsilon)), ".1E").replace(".", "p").replace("+", "")
    return f"_{sign}_eps_{encoded}.npz"


def _pad_to_indexed_ell(ell, arrays):
    """Prepend ell = 0, 1 (zeros) so that array index == multipole."""
    ell = np.asarray(ell, int)
    if ell[0] == 2:
        ell = np.concatenate(([0, 1], ell))
        arrays = {k: np.concatenate((np.zeros((2,) + v.shape[1:], dtype=v.dtype), v), axis=0)
                  for k, v in arrays.items()}
    if not np.array_equal(ell, np.arange(len(ell))):
        raise ValueError("after padding, the array index must equal the multipole")
    return ell, arrays


def _read_block(path_unlensed: Path, path_lensed: Path, keys) -> tuple[np.ndarray, np.ndarray]:
    """D_ell of the requested spectra from one pair of files, shape (ell, key)."""
    with np.load(path_unlensed) as unlensed, np.load(path_lensed) as lensed:
        ell = np.asarray(unlensed["ls"], int)
        if not np.array_equal(ell, lensed["ls"]):
            raise ValueError(f"lensed and unlensed multipoles differ in {path_unlensed.parent.parent}")
        columns = []
        for key in keys:
            source = lensed if key in LENSED_KEYS else unlensed
            actual = key if key in source else "x".join(key.split("x")[::-1])
            if actual not in source:
                raise KeyError(f"spectrum {key} is not in {source.filename}")
            columns.append(np.asarray(source[actual], float))
    ell, padded = _pad_to_indexed_ell(ell, {"b": np.stack(columns, axis=1)})
    return ell, padded["b"]


def d_to_c(values: np.ndarray, ell: np.ndarray, keys, lensing: str) -> np.ndarray:
    """D_ell -> C_ell for an array (ell, key, ...), with the CMB-lensing convention.

    CAMB stores lensing columns (keys containing 'P') scaled by
    [ell(ell+1)]^(p/2), p = number of 'P' legs. 'potential' removes that
    (C_ell^phiphi), 'convergence' gives C_ell^kappakappa, 'none' keeps it.
    """
    values = np.array(values, float)
    ell = np.asarray(ell, float)
    root = np.sqrt(ell * (ell + 1.0))
    extra = values.ndim - 2
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, key in enumerate(keys):
            p = key.count("P")
            if p and lensing in ("potential", "convergence"):
                scale = root ** (-p) if lensing == "potential" else (root / 2.0) ** p
                scale[~np.isfinite(scale)] = 0.0
                values[:, j] *= scale.reshape((-1,) + (1,) * extra)
        norm = (ell * (ell + 1.0) / (2.0 * np.pi)).reshape((-1, 1) + (1,) * extra)
        values = np.divide(values, norm, out=np.zeros_like(values), where=norm != 0)
    return values


def load_fiducial_cls(grid: Path, fields, lensing: str = "potential") -> dict:
    """Fiducial C_ell of every spectrum of ``fields``: {'AxB': array indexed by ell, 'ls': ell}.

    Same arithmetic, in the same order, as the validated Euclid code
    (divide by ell(ell+1)/2pi, then the lensing factor).
    """
    return load_cls(grid, fields, lensing)


def load_cls(grid: Path, fields, lensing: str = "potential", folder: str = "fiducial",
             filename: str = "fiducial.npz") -> dict:
    """C_ell of every spectrum from any file pair <grid>/<folder>/{unlensed,lensed}/<filename>
    (the fiducial by default; e.g. folder "Omegam", filename "_pl_eps_3p0E-02.npz")."""
    keys = get_keys(fields)
    root = Path(grid) / folder
    ell, block = _read_block(root / "unlensed" / filename, root / "lensed" / filename, keys)
    ell_f = np.asarray(ell, float)
    norm = ell_f * (ell_f + 1.0) / (2.0 * np.pi)
    out = {"ls": ell}
    with np.errstate(divide="ignore", invalid="ignore"):
        for j, key in enumerate(keys):
            converted = block[:, j] / norm
            p = key.count("P")
            if p:
                if lensing == "potential":
                    converted *= np.sqrt(ell_f * (ell_f + 1.0)) ** (-p)
                elif lensing == "convergence":
                    converted *= (np.sqrt(ell_f * (ell_f + 1.0)) / 2.0) ** p
            converted[~np.isfinite(converted)] = 0.0
            out[key] = converted
    return out


def load_cl_stencil(grid: Path, parameter: str, epsilons, fields, folder: str | None = None):
    """D_ell of every spectrum at theta*(1+eps) for each eps: (ell, array (n_eps, ell, key))."""
    keys = get_keys(fields)
    grid = Path(grid)
    result, ell0 = None, None
    for i, eps in enumerate(epsilons):
        directory = grid / ("fiducial" if eps == 0 else (folder or parameter))
        name = perturbation_filename(float(eps))
        u, l = directory / "unlensed" / name, directory / "lensed" / name
        if not u.exists():
            raise FileNotFoundError(f"{u} is missing (parameter {parameter}, epsilon {eps})")
        ell, block = _read_block(u, l, keys)
        if result is None:
            ell0 = ell
            result = np.empty((len(epsilons),) + block.shape)
        elif not np.array_equal(ell, ell0):
            raise ValueError(f"{parameter}: the multipoles differ between stencil files")
        result[i] = block
    return ell0, result


def load_point(folder: Path, keys, filename: str | None = None):
    """D_ell of the spectra ``keys`` at one point: (ell, array (ell, key)).

    ``folder/unlensed.npz`` + ``folder/lensed.npz`` (the layout of the one-off
    EFTCAMB runs), or ``folder/{unlensed,lensed}/<filename>`` (a grid folder)."""
    folder = Path(folder)
    if filename:
        return _read_block(folder / "unlensed" / filename, folder / "lensed" / filename, keys)
    return _read_block(folder / "unlensed.npz", folder / "lensed.npz", keys)


def meta_fiducials(grid: Path) -> dict:
    """Parameter values recorded in ``<grid>/grid_meta.json`` ({} if there is none).

    Names as in the configs: Omegam, Omegab, H0, ns, sigma8, b1.., m1.. and the
    model parameters of its "mg" block."""
    path = Path(grid) / "grid_meta.json"
    if not path.exists():
        return {}
    meta = json.loads(path.read_text())
    cosmo = meta.get("cosmology", {})
    out = {"Omegam": cosmo.get("Omega_m"), "Omegab": cosmo.get("Omega_b"), "H0": cosmo.get("H0"),
           "ns": cosmo.get("ns"), "sigma8": cosmo.get("sigma8_fid"), "tau": cosmo.get("tau"),
           "mnu": cosmo.get("mnu"), "w0": cosmo.get("w0"), "wa": cosmo.get("wa")}
    out.update({f"b{i + 1}": v for i, v in enumerate(meta.get("bias_coeff", []))})
    out.update({f"m{i + 1}": v for i, v in enumerate(meta.get("mag_coeff", []))})
    out.update(meta.get("mg", {}))
    out.update(meta.get("nuisance") or {})               # AIA, epsIA, ... (Bobby's grid maker)
    return {k: float(v) for k, v in out.items() if v is not None}


def check_meta(grid: Path, fiducials: dict, parameters) -> None:
    """Raise if a fiducial differs from the value the grid was made at (grid_meta.json).

    The derivative is divided by the fiducial (theta(1+eps)): a wrong value would
    rescale it silently."""
    meta = meta_fiducials(grid)
    bad = [f"{p}: {fiducials[p]} in the config, {meta[p]} in grid_meta.json" for p in parameters
           if p in meta and not np.isclose(fiducials[p], meta[p], rtol=1e-6, atol=0)]
    if bad:
        raise ValueError(f"{grid}: fiducials differ from the grid's (set theory.cl_grid.check_meta "
                         f"false to skip this check): " + "; ".join(bad))


def grid_has_parameter(grid: Path, parameter: str, folder: str | None = None) -> bool:
    return (Path(grid) / (folder or parameter) / "unlensed").is_dir()


def load_dl_stencil(grid: Path, filename: str, z=None) -> np.ndarray | None:
    """d_L stencil (n_eps, n_sn) of one parameter, or None if the grid has no file."""
    path = Path(grid) / f"{filename}.npy"
    if not path.exists():
        return None
    values = np.load(path)
    zfile = Path(grid) / "z.npy"
    if z is not None:
        if values.shape[1] != len(z):
            raise ValueError(f"{path}: {values.shape[1]} supernovae, the sample has {len(z)}")
        if zfile.exists() and not np.allclose(np.load(zfile), z, rtol=0, atol=1e-12):
            raise ValueError(f"{path.parent} was built for other redshifts than the sample")
    return values


def param_steps(grid_cfg: dict, name: str):
    """(stencil, absolute) of a parameter in a cl_grid / sn_grid block: its own absolute offsets
    (``absolute``: theta + eps), its own relative stencil (``epsilons_per_parameter``) or the grid's
    ``epsilons`` (theta (1 + eps)). Every stencil includes 0 (the fiducial)."""
    absolute = grid_cfg.get("absolute") or {}
    if name in absolute:
        eps, is_abs = absolute[name], True
    else:
        eps, is_abs = (grid_cfg.get("epsilons_per_parameter") or {}).get(name, grid_cfg["epsilons"]), False
    eps = sorted(set(float(e) for e in eps) | {0.0})
    return np.asarray(eps, float), is_abs
