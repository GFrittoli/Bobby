"""Derivatives of the observables with respect to the parameters.

The grids hold the observable at theta*(1 + eps) for a stencil of relative
steps eps (the fiducial is eps = 0; the grids here have eps = 0, +-0.003,
+-0.006, +-0.018, +-0.03). ``cl_grid`` / ``sn_grid`` can give a parameter its
own stencil (``epsilons_per_parameter``) or absolute offsets theta + eps
(``absolute``: {param: [eps...]}, for zero fiducials such as photo-z shifts),
as made by the grid maker's ``epsilons_per_parameter`` / ``absolute_steps``. ``stencil_derivative`` turns such a stencil into
d(observable)/d(theta) at the fiducial, with the method chosen in
``derivatives`` of the JSON, using the stencil points chosen by ``stencil``:
"all", a number n (the n points closest to the fiducial: 3, 5, 7, 9) or an
explicit list of eps.

polyfit            least-squares polynomial of order ``polyfit_order`` in theta
                   through the chosen points, differentiated at the fiducial.
                   Order 2 through all 9 points is the method of the validated
                   code (the default). Smooths numerical noise of the grid.
finite_difference  finite-difference weights on the chosen points (Fornberg's
                   algorithm, any non-uniform stencil): exact for a polynomial
                   of degree n-1 through n points. n = 3 is the classic
                   central difference (f(+h) - f(-h))/2h, n = 5 the 4th-order
                   five-point stencil, n = 9 the highest order the grid allows.
newton             Newton divided-difference interpolation through the chosen
                   points, differentiated at the fiducial. Mathematically the
                   same estimator as finite_difference on the same points,
                   computed independently: a cross-check of the weights.
precomputed        read the derivatives from ``precomputed`` (an .npz with
                   'derivatives' (ell, spectrum, parameter), 'params', 'keys').

Per parameter (``per_parameter``), any of these settings can differ from the
global ones, e.g. a derivative refitted on the inner points of the stencil
(a parameter whose outer points are numerically noisy) or taken from a file::

    "per_parameter": {"mnu": {"stencil": [-0.006, -0.003, 0.0, 0.003, 0.006]},
                      "w0":  {"method": "finite_difference", "stencil": 5},
                      "c0":  {"method": "precomputed", "precomputed": "dC_dc0.npz"}}

and one more method, for spectra computed at absolute offsets off the grid
stencil (e.g. one-sided steps of a parameter whose fiducial is ~0)::

    "c0": {"method": "points", "polyfit_order": 2,
           "anchor": ".../points/fiducial",                 (offset 0)
           "points": [{"delta": -2.5e-4, "dir": ".../points/c0_m1"}, ...]}

points             least-squares polynomial of order ``polyfit_order`` in the
                   offset delta through the anchor and the points; the
                   derivative is its linear coefficient. Every folder holds
                   unlensed.npz and lensed.npz (``filename``, globally or per
                   point, for grid-style folders), as written by the one-off
                   EFTCAMB runs.

Interpolating methods (finite_difference, newton) go exactly through every
point, so the grid's numerical noise is amplified more as points get closer
(eps = 0.003); the least-squares polyfit averages it down. Compare them with
the 'derivative_methods' plot.

Analytic derivatives, used whatever the method: multiplicative shear biases
(C^AB -> (1+m_A)(1+m_B) C^AB) here, and the SN magnitude offset and H0 in
``supernovae.py``.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import grids

PROGRESS = None        # optional f(done, total, parameter), called per parameter while fitting (GUI progress bars)


def _select(epsilons, wanted):
    """Indices of the stencil points to use: "all", n (closest to eps=0) or a list of eps."""
    epsilons = np.asarray(epsilons, float)
    if wanted == "all":
        return np.arange(len(epsilons))
    if isinstance(wanted, (int, np.integer)):
        if not 2 <= wanted <= len(epsilons):
            raise ValueError(f"stencil = {wanted}: choose between 2 and {len(epsilons)} points")
        order = np.lexsort((epsilons, np.abs(epsilons)))
        return np.sort(order[:int(wanted)])
    idx = []
    for e in wanted:
        hits = np.flatnonzero(np.isclose(epsilons, float(e), rtol=0, atol=1e-12))
        if hits.size != 1:
            raise ValueError(f"stencil point eps={e} is not in the grid stencil {list(epsilons)}")
        idx.append(int(hits[0]))
    return np.asarray(sorted(idx))


def fornberg_weights(x, x0=0.0, m=1):
    """Weights w_k with f^(m)(x0) ~ sum_k w_k f(x_k), for arbitrary points x (Fornberg 1988)."""
    x = np.asarray(x, float)
    n = len(x)
    c = np.zeros((n, m + 1))
    c1, c4 = 1.0, x[0] - x0
    c[0, 0] = 1.0
    for i in range(1, n):
        mn = min(i, m)
        c2, c5, c4 = 1.0, c4, x[i] - x0
        for j in range(i):
            c3 = x[i] - x[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i, k] = c1 * (k * c[i - 1, k - 1] - c5 * c[i - 1, k]) / c2
                c[i, 0] = -c1 * c5 * c[i - 1, 0] / c2
            for k in range(mn, 0, -1):
                c[j, k] = (c4 * c[j, k] - k * c[j, k - 1]) / c3
            c[j, 0] = c4 * c[j, 0] / c3
        c1 = c2
    return c[:, m]


def newton_derivative(x, y, x0):
    """d/dx at x0 of the Newton interpolating polynomial through (x_k, y_k); y has the points on axis 0."""
    order = np.argsort(np.abs(np.asarray(x) - x0), kind="stable")   # closest points first
    x = np.asarray(x, float)[order]
    table = np.array(y, float)[order]
    n = len(x)
    coef = [table[0].copy()]
    for level in range(1, n):
        table = (table[1:] - table[:-1]) / (x[level:] - x[:-level]).reshape((-1,) + (1,) * (table.ndim - 1))
        coef.append(table[0].copy())
    p, dp = coef[-1], np.zeros_like(coef[-1])
    for k in range(n - 2, -1, -1):
        dp = dp * (x0 - x[k]) + p
        p = p * (x0 - x[k]) + coef[k]
    return dp


def stencil_derivative(values: np.ndarray, theta: float, epsilons, settings: dict, absolute: bool = False):
    """d(values)/d(theta) at the fiducial. ``values`` has the stencil on axis 0.

    ``absolute``: the stencil is theta + eps (absolute offsets, e.g. a zero fiducial), not theta (1 + eps).
    Returns (derivative with the shape of values[0], R^2 of the fit or None).
    """
    epsilons = np.asarray(epsilons, float)
    method = settings["method"]
    shape = values.shape[1:]
    idx = _select(epsilons, settings.get("stencil", "all"))
    offsets = epsilons[idx] if absolute else theta * epsilons[idx]     # x - theta
    if method == "polyfit":
        order = int(settings.get("polyfit_order", 2))
        if len(idx) <= order:
            raise ValueError(f"a polynomial of order {order} needs more than {len(idx)} stencil points")
        x = theta + offsets if absolute else theta * (1.0 + epsilons[idx])
        y = values[idx].reshape(len(idx), -1)
        c = np.polyfit(x, y, order)
        if order == 2:                            # the validated expression, kept verbatim
            deriv = 2.0 * c[0] * theta + c[1]
        else:
            powers = np.arange(order, 0, -1)       # d/dx sum c_k x^k
            deriv = np.sum((powers[:, None] * c[:-1]) * theta ** (powers[:, None] - 1), axis=0)
        fit = np.polyval(c, x[:, None])
        resid = np.sum((y - fit) ** 2, axis=0)
        total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
        r2 = np.where(total > 0, 1.0 - np.divide(resid, total, out=np.zeros_like(total), where=total > 0), 0.0)
        return deriv.reshape(shape), r2.reshape(shape)
    if method == "finite_difference":
        if len(idx) < 2:
            raise ValueError("finite differences need at least 2 stencil points")
        w = fornberg_weights(offsets)                            # offsets from the fiducial
        return np.tensordot(w, values[idx], axes=(0, 0)), None
    if method == "newton":
        return newton_derivative(theta + offsets, values[idx], theta), None
    raise ValueError(f"stencil_derivative does not handle method {method!r}")


# ---------------------------------------------------------------------------
# Cls
# ---------------------------------------------------------------------------
def shear_bias_derivatives(cls: dict, keys, shear_fields, names) -> dict:
    """dC^AB/dm_i: C^AB if one leg is shear field i, 2 C^AB if both. {name: (ell, key)}."""
    n_ell = len(cls["ls"])
    out = {}
    for field, name in zip(shear_fields, names):
        d = np.zeros((n_ell, len(keys)))
        for k, key in enumerate(keys):
            a, b = key.split("x")
            if a == field:
                d[:, k] += cls[key]
            if b == field:
                d[:, k] += cls[key]
        out[name] = d
    return out


def cl_derivatives(cfg, cls: dict, fields, parameters, progress=True):
    """Derivative cube (ell, spectrum, parameter) of every spectrum of ``fields``.

    Grid parameters come from the Cl grid, shear biases analytically, and any
    parameter the Cls do not depend on (e.g. a SN magnitude offset) is zero.
    Returns (cube, quality rows).
    """
    keys = grids.get_keys(fields)
    settings = cfg.derivatives
    grid_cfg = cfg.theory["cl_grid"]
    grid = cfg.resolve(grid_cfg["path"])
    eps = np.asarray(grid_cfg["epsilons"], float)
    n_ell = len(cls["ls"])
    cube = np.zeros((n_ell, len(keys), len(parameters)))
    quality = []

    shear = {}
    for p in cfg.cl_probes:
        if p.kind == "weak_lensing" and p.spec["shear_bias"]:
            names = [p.spec["shear_bias_names"].format(i=i) for i in range(1, len(p.fields) + 1)]
            shear.update(shear_bias_derivatives(cls, keys, p.fields, names))

    fiducials = cfg.fiducials
    if grid_cfg.get("check_meta", True):
        grids.check_meta(grid, fiducials, [p for p in parameters if p not in shear])
    precomputed = {}
    for j, name in enumerate(parameters):
        if PROGRESS is not None:
            PROGRESS(j, len(parameters), name)
        t0 = time.time()
        if name in shear:
            cube[:, :, j] = shear[name]
            continue
        own = {**settings, **settings.get("per_parameter", {}).get(name, {})}
        if own["method"] == "precomputed":
            path = cfg.resolve(own["precomputed"])
            if path not in precomputed:
                precomputed[path] = _read_precomputed(path, keys)
            pre, pre_par = precomputed[path]
            if name in pre_par:
                cube[:, :, j] = pre[:n_ell, :, pre_par.index(name)]
                quality.append({"parameter": name, "source": f"precomputed ({path.name})"})
            continue
        if own["method"] == "points":
            d, r2 = points_derivative(cfg, own, keys, n_ell)
            cube[:, :, j] = grids.d_to_c(d, np.arange(n_ell), keys, grid_cfg["lensing"])
            row = {"parameter": name, "source": f"points ({len(own['points'])} + anchor)",
                   "seconds": round(time.time() - t0, 2)}
        else:
            folder = grid_cfg["folders"].get(name)
            if not grids.grid_has_parameter(grid, name, folder):
                quality.append({"parameter": name, "source": "not in the Cl grid: derivative 0"})
                continue
            eps_p, is_abs = grids.param_steps(grid_cfg, name)
            ell, stencil = grids.load_cl_stencil(grid, name, eps_p, fields, folder)
            if len(ell) < n_ell:
                raise ValueError(f"{name}: the stencil stops at ell={ell[-1]}, the fiducial at {n_ell - 1}")
            d, r2 = stencil_derivative(stencil[:, :n_ell], fiducials[name], eps_p, own, absolute=is_abs)
            cube[:, :, j] = grids.d_to_c(d, ell[:n_ell], keys, grid_cfg["lensing"])
            row = {"parameter": name, "source": f"grid ({method_label(own)})",
                   "seconds": round(time.time() - t0, 2)}
        if r2 is not None:
            informative = np.abs(d) > 0
            row["r2_median"] = float(np.median(r2[informative])) if informative.any() else float("nan")
            row["r2_min"] = float(np.min(r2[informative])) if informative.any() else float("nan")
        quality.append(row)
        if progress:
            extra = f"  median R2 {row['r2_median']:.5f}" if "r2_median" in row else ""
            print(f"  {name:10s}{extra}  {row['seconds']:.1f}s", flush=True)
    if not np.all(np.isfinite(cube)):
        raise ValueError("non-finite Cl derivative")
    return cube, quality


def _read_precomputed(path, keys):
    """(derivatives (ell, keys, parameter), parameter names) of a precomputed .npz, in ``keys`` order."""
    with np.load(path) as data:
        pre_keys, pre_par = list(data["keys"]), [str(p) for p in data["params"]]
        missing = [k for k in keys if k not in pre_keys and "x".join(k.split("x")[::-1]) not in pre_keys]
        if missing:
            raise KeyError(f"{path}: no derivatives of {missing[:5]}{' ...' if len(missing) > 5 else ''}")
        kidx = [pre_keys.index(k) if k in pre_keys else pre_keys.index("x".join(k.split("x")[::-1]))
                for k in keys]
        return np.asarray(data["derivatives"])[:, kidx, :], pre_par


def points_derivative(cfg, spec, keys, n_ell):
    """dD_ell/dtheta from spectra at absolute offsets (method 'points'): the linear
    coefficient of a least-squares polynomial in delta through the anchor (delta 0)
    and every point. Returns (derivative (ell, key), R^2 of the fit)."""
    filename = spec.get("filename")
    order = int(spec.get("polyfit_order", 2))
    deltas, values = [0.0], []
    ell, block = grids.load_point(cfg.resolve(spec["anchor"]), keys, filename)
    values.append(block[:n_ell])
    for pt in spec["points"]:
        e, b = grids.load_point(cfg.resolve(pt["dir"]), keys, pt.get("filename", filename))
        if len(e) < n_ell or len(ell) < n_ell:
            raise ValueError(f"point {pt['dir']} stops before ell={n_ell - 1}")
        deltas.append(float(pt["delta"]))
        values.append(b[:n_ell])
    if len(deltas) <= order:
        raise ValueError(f"a polynomial of order {order} needs more than {len(deltas)} points")
    x = np.asarray(deltas)
    y = np.stack(values).reshape(len(x), -1)
    A = np.vander(x, order + 1, increasing=True)
    coef = np.linalg.lstsq(A, y, rcond=None)[0]
    fit = A @ coef
    resid = np.sum((y - fit) ** 2, axis=0)
    total = np.sum((y - y.mean(axis=0)) ** 2, axis=0)
    r2 = np.where(total > 0, 1.0 - np.divide(resid, total, out=np.zeros_like(total), where=total > 0), 0.0)
    return coef[1].reshape(values[0].shape), r2.reshape(values[0].shape)


def derivative_file(cfg):
    """outputs/<run>/derivatives/cl_<method>.npz: one file per derivative setting, so that
    switching between methods reuses what was already computed."""
    d = cfg.derivatives
    st = d.get("stencil", "all")
    st = "all" if st == "all" else (str(st) if isinstance(st, int) else "eps" + "_".join(f"{float(e):g}" for e in st))
    tag = {"polyfit": f"polyfit{d.get('polyfit_order', 2)}_{st}", "finite_difference": f"fd_{st}",
           "newton": f"newton_{st}", "precomputed": "precomputed"}[d["method"]]
    if d.get("per_parameter"):
        import hashlib
        tag += "_pp" + hashlib.sha1(json.dumps(d["per_parameter"], sort_keys=True).encode()).hexdigest()[:8]
    return cfg.output_dir / "derivatives" / f"cl_{tag}.npz"


def _signature(cfg) -> str:
    """What the saved derivatives depend on (a change forces a recomputation)."""
    d = cfg.derivatives
    g = cfg.theory["cl_grid"]
    sig = {"method": d["method"], "polyfit_order": d.get("polyfit_order"),
           "stencil": d.get("stencil"), "precomputed": str(d.get("precomputed")),
           "grid": str(cfg.resolve(g["path"])), "lensing": g["lensing"],
           "folders": g.get("folders", {}), "epsilons": list(map(float, g["epsilons"]))}
    if g.get("epsilons_per_parameter") or g.get("absolute"):     # only when used: older saved files stay valid
        sig["steps"] = {"per_parameter": g.get("epsilons_per_parameter"), "absolute": g.get("absolute")}
    if d.get("per_parameter"):          # only when used: older saved files stay valid
        sig["per_parameter"] = d["per_parameter"]
    return json.dumps(sig, sort_keys=True, default=str)


def save_cl_derivatives(cfg, cube, keys, parameters):
    path = derivative_file(cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, derivatives=cube, keys=np.asarray(keys), params=np.asarray(parameters),
             fiducials=np.asarray([cfg.fiducials[p] for p in parameters]),
             signature=np.asarray(_signature(cfg)))
    return path


def load_saved_cl_derivatives(cfg, keys, parameters):
    """The saved cube if it matches keys, parameters, fiducials, grid and method; else None."""
    path = derivative_file(cfg)
    if not path.exists():
        return None
    with np.load(path) as d:
        same = ("signature" in d.files and str(d["signature"]) == _signature(cfg)
                and list(d["keys"]) == list(keys) and list(d["params"]) == list(parameters)
                and np.array_equal(d["fiducials"], [cfg.fiducials[p] for p in parameters]))
        return np.asarray(d["derivatives"]) if same else None


def compare_methods(cfg, parameter, fields, alternatives):
    """Derivatives of the auto-spectra of ``fields`` w.r.t. one parameter with several
    settings: {label: array (ell, field)}. ``alternatives``: list of derivative blocks."""
    grid_cfg = cfg.theory["cl_grid"]
    grid = cfg.resolve(grid_cfg["path"])
    eps, is_abs = grids.param_steps(grid_cfg, parameter)
    folder = grid_cfg["folders"].get(parameter)
    if not grids.grid_has_parameter(grid, parameter, folder):
        return {}
    ell, stencil = grids.load_cl_stencil(grid, parameter, eps, fields, folder)
    keys = grids.get_keys(fields)
    auto = [keys.index(f"{f}x{f}") for f in fields]
    out = {}
    for alt in alternatives:
        settings = {"method": "polyfit", "polyfit_order": 2, "stencil": "all", **alt}
        d, _ = stencil_derivative(stencil[:, :, auto], cfg.fiducials[parameter], eps, settings, absolute=is_abs)
        out[method_label(settings)] = grids.d_to_c(d, ell, [keys[a] for a in auto], grid_cfg["lensing"])
    return out


def method_label(settings) -> str:
    st = settings.get("stencil", "all")
    pts = "all points" if st == "all" else (f"{st} points" if isinstance(st, int) else f"eps {st}")
    if settings["method"] == "polyfit":
        return f"polyfit order {settings.get('polyfit_order', 2)}, {pts}"
    return f"{settings['method']}, {pts}"
