"""Multipole range of every field and spectrum, from the ``ell`` block of each probe.

Per field (methods):

uniform    {"method": "uniform", "lmin": 10, "lmax": 1500}
per_field  {"method": "per_field", "lmin": 10 or [...], "lmax": [...]}
           lists are in the probe's field order; for CMB probes a dict by
           field also works: {"lmin": {"T": 30, "E": 30}, "lmax": {...}}
kmax       {"method": "kmax", "lmin": 10, "kmax": 0.25, "z_mean": [...],
            "background": {"Omegam": 0.32, "H0": 67.0}}
           lmax_i = floor(kmax * chi(z_i) * h - 1/2), chi the comoving distance
           of flat LCDM in Mpc and kmax in h/Mpc (the Limber scale cut).
           Or give the distances of the bins directly, in Mpc/h (e.g. from the
           model's own background):
           {"method": "kmax", "lmin": 10, "kmax": 0.1, "chi_mean": [...], "lmax": 300}
           lmax_i = floor(kmax * chi_i - 1/2). An optional "lmax" caps every bin
           (a k_max cut per tomographic bin).
           "k_units": "1/Mpc" gives kmax in 1/Mpc (as Euclid quotes it); h then
           comes from background.H0.
kmax_nl    k_max of every bin from the fiducial linear matter power spectrum
           P_lin(k, z_i), at the bin's mean redshift:
           {"method": "kmax_nl", "criterion": "sigma_R", "sigma_max": 0.5,
            "power": {...}, "z_mean": [...], "background": {...} or "chi_mean": [...],
            "lmin": 10, "lmax": 3000}
           criterion "sigma_R" (Seo & Eisenstein 2003): sigma(R = pi/(2 k_max), z_i)
           = sigma_max (default 0.5), with sigma the rms linear density contrast in
           spheres of radius R; criterion "displacement" (Karagiannis et al. 2020):
           k_max = c / sigma_d, sigma_d^2 = int P_lin dk / (6 pi^2) the 1D linear
           (Zel'dovich) displacement, c default 0.75. The power spectrum:
           {"file": "pk.npz"} (arrays k [h/Mpc], z, pk [(Mpc/h)^3], pk of shape
           (z, k)), {"grid": ".../grid"} (its fiducial/pk_lin.npz, written by the
           grid maker), {"camb": {set_params arguments}} or {"class": {classy
           parameters}}; a list of them takes the smallest k_max in every bin
           (e.g. a modified-gravity model and its GR limit).

Every lmax is capped at the last multipole of the grid.

Per spectrum AB (covariance.pair_rule):

strict     lmin(AB) = max(lmin_A, lmin_B), lmax(AB) = min(lmax_A, lmax_B).
           With this rule the active spectra at every ell are all the pairs
           of the active fields, which the fast 'field' inversion needs.
legacy     the rule of the original notebooks: lmin of a W x W cross is the
           first field's; other crosses of the same type take the smaller
           lmin, crosses of different types the larger; lmax = min.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

C_KM_S = 299792.458


def comoving_distance(z, omegam: float, h0: float, n: int = 20001) -> np.ndarray:
    """chi(z) in Mpc for flat LCDM (trapezoidal integral of c/H)."""
    z = np.atleast_1d(np.asarray(z, float))
    grid = np.linspace(0.0, z.max(), n)
    inv_e = 1.0 / np.sqrt(omegam * (1.0 + grid) ** 3 + 1.0 - omegam)
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (inv_e[1:] + inv_e[:-1]) * np.diff(grid))))
    return C_KM_S / h0 * np.interp(z, grid, integral)


def _per_field(values, fields, what, probe):
    if isinstance(values, dict):
        missing = [f for f in fields if f not in values]
        if missing:
            raise ValueError(f"probe {probe}: {what} has no value for {missing}")
        return [int(values[f]) for f in fields]
    if np.isscalar(values):
        return [int(values)] * len(fields)
    values = [int(v) for v in values]
    if len(values) != len(fields):
        raise ValueError(f"probe {probe}: {len(values)} {what} values for {len(fields)} fields")
    return values


def probe_ranges(probe, ell_max_grid: int) -> dict:
    """{field: (lmin, lmax)} for one probe."""
    spec = probe.spec["ell"]
    fields = probe.fields
    method = spec["method"]
    if method == "uniform":
        lmin, lmax = [int(spec["lmin"])] * len(fields), [int(spec["lmax"])] * len(fields)
    elif method == "per_field":
        lmin = _per_field(spec["lmin"], fields, "lmin", probe.name)
        lmax = _per_field(spec["lmax"], fields, "lmax", probe.name)
    elif method in ("kmax", "kmax_nl"):
        chi_h = bin_distances(spec, len(fields), probe.name)       # Mpc/h
        lmax = [int(np.floor(k * c - 0.5)) for k, c in zip(bin_kmax(spec, len(fields), probe.name), chi_h)]
        if "lmax" in spec:
            lmax = [min(v, int(spec["lmax"])) for v in lmax]
        lmin = _per_field(spec.get("lmin", 2), fields, "lmin", probe.name)
    else:
        raise ValueError(f"unknown ell method {method!r}")
    return {f: (a, min(b, ell_max_grid)) for f, a, b in zip(fields, lmin, lmax)}


def _bin_redshifts(spec, n, probe):
    if "z_mean" not in spec:
        raise ValueError(f"probe {probe}: give z_mean, the mean redshift of each bin")
    z = np.asarray(spec["z_mean"], float)
    if len(z) != n:
        raise ValueError(f"probe {probe}: {len(z)} z_mean for {n} bins")
    return z


def bin_distances(spec, n, probe) -> np.ndarray:
    """Comoving distance of every bin in Mpc/h: ``chi_mean``, or flat LCDM at ``z_mean``."""
    if "chi_mean" in spec:
        chi_h = np.asarray(spec["chi_mean"], float)
        if len(chi_h) != n:
            raise ValueError(f"probe {probe}: {len(chi_h)} chi_mean for {n} bins")
        return chi_h
    bg = spec["background"]
    return comoving_distance(_bin_redshifts(spec, n, probe), bg["Omegam"], bg["H0"]) * bg["H0"] / 100.0


def _h(spec, probe) -> float:
    bg = spec.get("background") or {}
    if "H0" not in bg:
        raise ValueError(f"probe {probe}: k_units '1/Mpc' needs background.H0 (for h)")
    return float(bg["H0"]) / 100.0


def bin_kmax(spec, n, probe) -> np.ndarray:
    """k_max of every bin in h/Mpc: fixed (``kmax``) or from the linear P(k) (``kmax_nl``)."""
    if spec["method"] == "kmax":
        k = np.full(n, float(spec["kmax"]))
        return k / _h(spec, probe) if spec.get("k_units", "h/Mpc") == "1/Mpc" else k
    z = _bin_redshifts(spec, n, probe)
    powers = spec["power"] if isinstance(spec["power"], list) else [spec["power"]]
    return np.min([linear_kmax(load_linear_power(p, z.max()), z, spec.get("criterion", "sigma_R"),
                               float(spec.get("sigma_max", 0.5)), float(spec.get("c", 0.75)))
                   for p in powers], axis=0)


# ---------------------------------------------------------------------------
# k_max from the linear matter power spectrum (kmax_nl)
# ---------------------------------------------------------------------------
_POWER = {}


def load_linear_power(source: dict, z_max: float = 3.0):
    """(k [h/Mpc], z, P_lin [(Mpc/h)^3] of shape (z, k)) from a file, a grid, CAMB or CLASS (cached)."""
    key = json.dumps(source, sort_keys=True, default=str)
    if key in _POWER and _POWER[key][1].max() >= z_max - 1e-9:
        return _POWER[key]
    if "file" in source or "grid" in source:
        path = Path(source["file"]) if "file" in source else Path(source["grid"]) / "fiducial" / "pk_lin.npz"
        if not path.exists():
            raise ValueError(f"linear power spectrum {path} not found"
                             + (" (the grid maker writes it: python make_grid.py SPEC --pk-lin)"
                                if "grid" in source else ""))
        with np.load(path) as d:
            out = (np.asarray(d["k"], float), np.atleast_1d(np.asarray(d["z"], float)),
                   np.atleast_2d(np.asarray(d["pk"], float)))
    else:
        zs = np.linspace(0.0, max(3.0, float(z_max) + 0.2), 33)
        out = _camb_power(source["camb"], zs) if "camb" in source else _class_power(source["class"], zs)
    order = np.argsort(out[1])
    out = (out[0], out[1][order], out[2][order])
    _POWER[key] = out
    return out


def _camb_power(params: dict, zs):
    import camb
    pars = camb.set_params(**params)
    pars.NonLinear = camb.model.NonLinear_none
    pars.set_matter_power(redshifts=list(zs[::-1]), kmax=50.0)
    k, z, pk = camb.get_results(pars).get_matter_power_spectrum(minkh=1e-4, maxkh=30.0, npoints=1500)
    return np.asarray(k), np.asarray(z), np.asarray(pk)


def _class_power(params: dict, zs):
    from classy import Class
    c = Class()
    c.set({"output": "mPk", "P_k_max_h/Mpc": 30.0, "z_max_pk": float(zs.max()), **params})
    c.compute()
    h = c.h()
    k = np.logspace(-4, np.log10(30.0), 1500)
    pk = np.array([[c.pk_lin(kk * h, float(z)) * h ** 3 for kk in k] for z in zs])
    c.struct_cleanup()
    c.empty()
    return k, np.asarray(zs), pk


def _power_at(power, z) -> np.ndarray:
    """P_lin(k) at each redshift of z (log-linear interpolation in z), shape (len(z), k)."""
    k, zg, pk = power
    z = np.atleast_1d(np.asarray(z, float))
    if z.min() < zg.min() - 1e-9 or z.max() > zg.max() + 1e-9:
        raise ValueError(f"the linear P(k) covers z = {zg.min():g}-{zg.max():g}; bins at z = {z.min():g}-{z.max():g}")
    if len(zg) == 1:
        return np.repeat(pk, len(z), axis=0)
    lnp = np.log(np.maximum(pk, 1e-300))
    i = np.clip(np.searchsorted(zg, z) - 1, 0, len(zg) - 2)
    t = ((z - zg[i]) / (zg[i + 1] - zg[i]))[:, None]
    return np.exp((1 - t) * lnp[i] + t * lnp[i + 1])


def sigma_tophat(k, pk, R) -> np.ndarray:
    """rms linear density contrast in spheres of radius R [Mpc/h] (R may be an array)."""
    R = np.atleast_1d(np.asarray(R, float))
    x = np.outer(R, k)
    w = np.where(x > 1e-3, 3.0 * (np.sin(x) - x * np.cos(x)) / np.maximum(x, 1e-3) ** 3, 1.0 - x ** 2 / 10.0)
    integrand = k ** 3 * pk / (2.0 * np.pi ** 2) * w ** 2
    return np.sqrt(np.trapz(integrand, np.log(k), axis=1))


def linear_kmax(power, z, criterion: str = "sigma_R", sigma_max: float = 0.5, c: float = 0.75) -> np.ndarray:
    """k_max [h/Mpc] at each z: sigma(pi/(2k)) = sigma_max ('sigma_R', Seo & Eisenstein 2003) or
    c / sigma_d with sigma_d^2 = int P dk / (6 pi^2) ('displacement', Karagiannis et al. 2020)."""
    k = power[0]
    out = []
    for pk in _power_at(power, z):
        if criterion == "displacement":
            out.append(c / np.sqrt(np.trapz(pk, k) / (6.0 * np.pi ** 2)))
            continue
        trial = np.logspace(np.log10(max(k.min() * 20, 1e-3)), np.log10(k.max() / 3), 400)
        s = sigma_tophat(k, pk, np.pi / (2.0 * trial))           # rises with k (smaller spheres)
        if s[-1] < sigma_max:
            raise ValueError(f"sigma never reaches {sigma_max} below k = {trial[-1]:.3g} h/Mpc")
        if s[0] > sigma_max:
            raise ValueError(f"sigma is above {sigma_max} already at k = {trial[0]:.3g} h/Mpc")
        out.append(float(np.exp(np.interp(np.log(sigma_max), np.log(s), np.log(trial)))))
    return np.asarray(out)


def field_ranges(field_probe, ell_max_grid: int):
    """Arrays (lmin, lmax) per field of a case, in the case's field order."""
    cache = {}
    lo, hi = [], []
    for f, probe in field_probe:
        if probe.name not in cache:
            cache[probe.name] = probe_ranges(probe, ell_max_grid)
        a, b = cache[probe.name][f]
        lo.append(a)
        hi.append(b)
    return np.asarray(lo), np.asarray(hi)


def pair_ranges(fields, lmin, lmax, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """(lmin, lmax) of every spectrum of ``fields`` (upper triangle, row by row)."""
    lo, hi = [], []
    for i, a in enumerate(fields):
        for j in range(i, len(fields)):
            b = fields[j]
            hi.append(min(lmax[i], lmax[j]))
            if rule == "strict" or i == j:
                lo.append(max(lmin[i], lmin[j]))
            elif a[0] == b[0]:
                lo.append(lmin[i] if a[0] == "W" else min(lmin[i], lmin[j]))
            else:
                lo.append(max(lmin[i], lmin[j]))
    return np.asarray(lo), np.asarray(hi)
