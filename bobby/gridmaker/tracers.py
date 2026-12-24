"""Galaxy tracers of a grid: n(z) of each bin, galaxy bias, magnification slope.

n(z): one text file with columns z, n_1(z) ... n_N(z) (one tabulated file for all bins), or
a list of two-column files. With ``taper`` each n_i(z) is
multiplied by a smooth window 1/4 (1 + tanh a(z - z_lo)) (1 - tanh a(z - z_hi)),
with z_lo, z_hi where n_i first falls to the order of magnitude of ``threshold``
on each side of the peak (a = ``sharpness``).

Bias: ``polynomial`` b(z) = sum_k c_k z^k, a continuous function of z (CAMB's
bias_z; CLASS builds that support it), or ``per_bin`` constants. The polynomial
coefficients are the parameters b1, b2, ... of the grid.

Magnification: ``polynomial_bM`` s_i = (b_M(zbar_i) + 2) / 5 with
b_M(z) = sum_k c_k z^k (coefficients m1, m2, ...), ``polynomial_s`` s_i = sum_k c_k zbar_i^k,
or ``per_bin`` values s_i. zbar_i: ``z_mean`` of the spec (a list, or "centres": the
mid-points of analytic bin edges), or the mean of n_i(z).

n(z) can also be analytic: {"analytic": "euclid", "z_med": 0.9, "edges": [...], photo-z
parameters} (``analytic_nofz``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def analytic_nofz(a: dict) -> tuple[np.ndarray, np.ndarray]:
    """The Euclid analytic n(z) with photometric errors (Euclid IST:F; as used in Euclid preparation VII and XV).

    dN/dz ~ (z/z0)^2 exp[-(z/z0)^1.5], z0 = z_med / sqrt(2), split into bins with edges z_i by a
    Gaussian photo-z of width sigma_b (1+z) (bias c_b, offset z_b) plus a fraction f_out of
    outliers (c_0, z_0, sigma_0): n_i = dN/dz [(1-f)/(2 c_b) (erf(..z_i..) - erf(..z_i+1..)) + f/(2 c_0) (...)].
    Not normalised (as in the grid scripts: CAMB normalises each window).
    """
    from scipy.special import erf
    zg = a.get("z", {"min": 0.001, "max": 2.501, "step": 0.001})
    z = np.arange(zg["min"], zg["max"], zg["step"])
    z0 = a.get("z_med", 0.9) / np.sqrt(2)
    tot = ((z / z0) ** 2) * np.exp(-(z / z0) ** (3. / 2.))
    cb, zb, sb = a.get("c_b", 1.0), a.get("z_b", 0.0), a.get("sigma_b", 0.05)
    co, zo, so, f = a.get("c_0", 1.0), a.get("z_0", 0.1), a.get("sigma_0", 0.05), a.get("f_out", 0.1)
    e = a["edges"]

    def part(c, off, sig, lo, hi):
        return erf((z - c * lo - off) / (np.sqrt(2) * sig * (1 + z))) - erf((z - c * hi - off) / (np.sqrt(2) * sig * (1 + z)))
    # the same order of operations as the grid scripts (bit-for-bit the same n(z))
    n = np.array([tot * ((1 - f) / (2 * cb)) * part(cb, zb, sb, e[i], e[i + 1])
                  + tot * (f / (2 * co)) * part(co, zo, so, e[i], e[i + 1]) for i in range(len(e) - 1)])
    return z, n


def load_nofz(source, resolve=lambda p: Path(p)) -> tuple[np.ndarray, np.ndarray]:
    """(z, n) with n of shape (bins, z): a file, a list of files, or {"analytic": "euclid", ...}."""
    if isinstance(source, dict):
        return analytic_nofz(source)
    if isinstance(source, (list, tuple)):
        cols = [np.loadtxt(resolve(f)) for f in source]
        z = cols[0][:, 0]
        n = np.array([np.interp(z, c[:, 0], c[:, 1], left=0, right=0) for c in cols])
        return z, n
    d = np.loadtxt(resolve(source))
    return d[:, 0], d[:, 1:].T


def _edges_at(y: np.ndarray, threshold: float) -> tuple[int, int] | None:
    """Indices on each side of the peak where y is first of the order of magnitude of threshold."""
    om = np.floor(np.log10(threshold))
    p = int(np.argmax(y))
    lo = next((i for i in range(p, -1, -1) if y[i] > 0 and np.floor(np.log10(y[i])) == om), None)
    hi = next((i for i in range(p, len(y)) if y[i] > 0 and np.floor(np.log10(y[i])) == om), None)
    return None if lo is None or hi is None else (lo, hi)


def taper(z: np.ndarray, n: np.ndarray, threshold: float = 1e-3, sharpness: float = 50.0) -> np.ndarray:
    out = np.empty_like(n)
    for i, y in enumerate(n):
        e = _edges_at(y, threshold)
        if e is None:
            out[i] = y
            continue
        lo, hi = z[e[0]], z[e[1]]
        w = 0.25 * (1 + np.tanh(sharpness * (z - lo))) * (1 - np.tanh(sharpness * (z - hi)))
        out[i] = np.abs(w * y)
    return out


def mean_z(z: np.ndarray, n: np.ndarray) -> np.ndarray:
    return np.trapz(n * z, z, axis=1) / np.trapz(n, z, axis=1)


def poly(coeff, z) -> np.ndarray:
    return sum(c * np.asarray(z, float) ** k for k, c in enumerate(coeff))


def build(galaxies: dict, state: dict, resolve) -> dict:
    """Arrays the backends need: z, n (bins, z) for counts and lensing, bias, magnification."""
    z, n = load_nofz(galaxies["nofz"], resolve)
    t = galaxies.get("taper")
    if t:
        n = taper(z, n, float(t.get("threshold", 1e-3)), float(t.get("sharpness", 50.0)))
    nbins = n.shape[0]
    gc = _bins(galaxies.get("clustering_bins", "all"), nbins)
    wl = _bins(galaxies.get("lensing_bins", "all"), nbins)
    if galaxies.get("lensing_nofz"):
        z2, n2 = load_nofz(galaxies["lensing_nofz"], resolve)
        if t:
            n2 = taper(z2, n2, float(t.get("threshold", 1e-3)), float(t.get("sharpness", 50.0)))
        n_wl = np.array([np.interp(z, z2, y, left=0, right=0) for y in n2])[wl]
    else:
        n_wl = n[wl]
    n_gc = n[gc]
    zm = galaxies.get("z_mean")
    if zm == "centres":                                  # mid-points of the analytic bins' edges
        e = galaxies["nofz"]["edges"]
        zbar = np.array([(e[i] + e[i + 1]) / 2 for i in range(len(e) - 1)])[gc]
    elif zm:
        zbar = np.asarray(zm, float)[gc]
    else:
        zbar = mean_z(z, n_gc)
    b = galaxies.get("bias", {"model": "polynomial"})
    if b.get("model", "polynomial") == "polynomial":
        bias = {"model": "polynomial", "bz": poly(state["bias_coeff"], z), "coeff": list(state["bias_coeff"]),
                "at_mean": poly(state["bias_coeff"], zbar)}
    else:                                                # per bin: b1.. are the values (stepped in the state)
        vals = per_bin(state.get("bias_coeff") or b["values"], gc, nbins)
        bias = {"model": "per_bin", "values": vals, "at_mean": vals}
    m = galaxies.get("magnification")
    if not m:
        s = np.zeros(len(gc))
    elif m.get("model", "polynomial_bM") == "polynomial_bM":
        s = (poly(state["mag_coeff"], zbar) + 2.0) / 5.0
    elif m["model"] == "polynomial_s":                   # s(z) itself a polynomial (the 10-bin grids)
        s = poly(state["mag_coeff"], zbar)
    else:                                                # per bin: m1.. are the values s_i
        s = per_bin(state.get("mag_coeff") or m["values"], gc, nbins)
    return {"z": z, "n_gc": n_gc, "n_wl": n_wl, "gc_bins": [i + 1 for i in gc], "wl_bins": [i + 1 for i in wl],
            "z_mean": zbar, "bias": bias, "s": s,
            "mag_model": (m or {}).get("model", "polynomial_bM") if m else "none"}


def per_bin(values, gc, nbins) -> np.ndarray:
    """Per-bin values of the clustering bins used: given for every bin (picked with gc), or for those only."""
    v = np.asarray(values, float)
    return v[gc] if len(v) == nbins else v


def shift_nofz(z: np.ndarray, n: np.ndarray, dz: float) -> np.ndarray:
    """n(z) -> n(z - dz) (photo-z shift; zero outside the tabulated range)."""
    return np.interp(z - dz, z, n, left=0.0, right=0.0)


def _bins(sel, nbins) -> list[int]:
    """0-based indices of the bins used ('all' or 1-based numbers)."""
    if sel in (None, "all"):
        return list(range(nbins))
    if sel in ("none", []):
        return []
    return [int(i) - 1 for i in sel]
