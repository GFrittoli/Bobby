"""Fisher bias: the shift of the best-fit parameters when the data come from a
'truth' model and are fitted with the 'analysis' model (the grid of the
forecast):

    Delta theta = F^-1 B,
    B_i = sum_ell (dC/dtheta_i)^T Cov^-1 (C_truth - C_analysis)     (Cls)
        + (dm/dtheta_i)^T C_SN^-1 (m_truth - m_analysis)             (supernovae)

with the derivatives of the analysis model and the covariance of the case
(Gaussian, + SSC with ``include_ssc``) built from the truth spectra
(``covariance_from: "truth"``)
or from the analysis ones. F is the Fisher matrix with that same covariance,
plus the priors with ``include_priors``.

The sigma in shift/sigma (``sigma_from``):

    "bias_fisher"  sqrt(diag F^-1) of the F above (covariance from the truth when
                   covariance_from is "truth");
    "analysis"     the ordinary marginalised errors of the case, i.e. the analysis
                   model with its own covariance (the "K_W metric" normalisation). Both are saved.

Diagnostics of how well a parameter shift can mimic the difference:

    chi2_tot   = Delta C^T Cov^-1 Delta C     total significance of the difference
    chi2_expl  = B^T F^-1 B                   part absorbed by the parameter shift
    f_expl     = chi2_expl / chi2_tot         (cos^2 of the angle between Delta C and
                                               the parameter directions, metric Cov^-1)
    chi2_resid = chi2_tot - chi2_expl         what no parameter shift can absorb
    snr_tot    = sqrt(chi2_tot),  snr_perp = sqrt(chi2_resid)
    cos_K(p)   = B_p / sqrt(F_pp chi2_tot)    alignment of Delta C with parameter p
    chi2_ell, B_ell, F_ell                    the per-multipole terms of the sums
                                              (Gaussian part; SSC is not per ell)
    snr2_pair  = sum_ell Delta C^2 / Var[C]   per spectrum, with the diagonal of the
                                              truth covariance only

Metrics (``bias.metrics``): every quantity above in each requested metric,
"truth" (K_ALL: covariance of the truth spectra) and/or "analysis" (K_W: of the
analysis-model spectra). ``covariance_from`` names the main one (the top-level
results); the others are under ``metrics``.

F^-1 (``bias.fisher``, default the ``fisher`` block): with an exact inversion,
parameters along an exact degeneracy of F get NaN; with a pseudo-inverse
(numpy_pinv, svd, mpmath_pseudo) the generalised-inverse values are kept, e.g.
{"inversion": "numpy_pinv", "precondition": true, "rcond": 1e-12} for a
singular F (the exact counterpart is {"inversion": "numpy_inv", "precondition": true}).

The truth (``bias.truth``):

    {"method": "grid", "path": ".../other_grid"}          its fiducial spectra
        optional "folder"/"filename" for any other file pair of that grid, and
        "lensing" if its convention differs;
    {"method": "file", "file": "truth_cls.npz"}           {'AxB': C_ell indexed by ell}
    {"method": "tables", "format": "npz", "file": ...}    spectra (and covariance) of
        precomputed tables, as theory.cl_tables (tables.py);
    {"method": "forecast"}                                the theory of the forecast
        itself, when the analysis models are ``bias.comparisons`` (forecast.py):
        one JSON then holds the reference model and every reduced model.
    {"method": "parameter_shift", "shifts": {"Omegam": 0.003}}
        truth = analysis + sum_i dC/dtheta_i shift_i: a self-test, the bias
        must return the shifts (with include_priors false).

and for the supernovae (``bias.sn_truth``; a parameter_shift truth applies to
both): {"method": "dl_file", "file": "d_L.npy"} (d_L at the sample supernovae,
or a stencil file whose eps = 0 row is used) or "parameter_shift".

Implementation: Delta C is appended to the derivative cube as one more
"parameter", so the code that builds F (multipole cuts, exclusions, noise,
f_sky, inversion, SSC) builds B = F_aug[:n, n] and chi2_tot = F_aug[n, n] at
the same time.
"""
from __future__ import annotations

import numpy as np

from . import covariance as cov_mod
from . import fisher as fs
from . import grids, linalg, ssc, supernovae, tables


def _shift_vector(shifts: dict, params) -> np.ndarray:
    unknown = [p for p in shifts if p not in params]
    if unknown:
        raise ValueError(f"bias parameter_shift: unknown parameters {unknown}")
    v = np.zeros(len(params))
    for p, d in shifts.items():
        v[list(params).index(p)] = float(d)
    return v


def truth_spectra(cfg, theory, given=None):
    """Truth C_ell of every spectrum of the forecast ({key: array}), or None for a parameter shift.
    ``given``: the truth spectra for method 'forecast' (passed by forecast.py)."""
    t = cfg.bias["truth"]
    if not t or t["method"] == "parameter_shift":
        return None
    if t["method"] == "forecast":
        if given is None:
            raise ValueError("bias.truth 'forecast' is set by bias.comparisons (forecast.py)")
        return given
    if t["method"] == "tables":
        cls, _, _, covariance = tables.load_tables(_TableCfg(cfg, t), theory["fields"], [])
        if covariance is not None:
            cls["_covariance"] = covariance
        return cls
    if t["method"] == "grid":
        lensing = t.get("lensing", cfg.theory["cl_grid"]["lensing"])
        return grids.load_cls(cfg.resolve(t["path"]), theory["fields"], lensing,
                              t.get("folder", "fiducial"), t.get("filename", "fiducial.npz"))
    with np.load(cfg.resolve(t["file"])) as d:
        return {k: np.nan_to_num(np.asarray(d[k], float)) for k in d.files}


class _TableCfg:
    """A view of the config whose theory.cl_tables is a truth block (tables.load_tables reads it)."""
    def __init__(self, cfg, block):
        self._cfg = cfg
        self.theory = {"cl_tables": {k: v for k, v in block.items() if k != "method"}}

    def __getattr__(self, name):
        return getattr(self._cfg, name)


def cl_difference(cfg, theory, params, given=None):
    """(Delta C = C_truth - C_analysis with shape (ell, key), the truth spectra
    {key: array} with the truth covariance if it has one)."""
    keys, cls, cube = theory["keys"], theory["cls"], theory["cube"]
    n_ell = len(cls["ls"])
    t = cfg.bias["truth"]
    truth = None
    if not t:
        delta = np.zeros((n_ell, len(keys)))
    elif t["method"] == "parameter_shift":
        delta = cube @ _shift_vector(t["shifts"], params)
    else:
        truth = truth_spectra(cfg, theory, given)
        delta = np.zeros((n_ell, len(keys)))
        for k, key in enumerate(keys):
            a, b = key.split("x")
            arr = truth.get(key, truth.get(f"{b}x{a}"))
            if arr is None:
                raise KeyError(f"the bias truth has no spectrum {key}")
            if len(arr) < n_ell:
                raise ValueError(f"bias truth {key} stops at ell={len(arr) - 1}; ell={n_ell - 1} is needed")
            delta[:, k] = np.asarray(arr[:n_ell], float) - cls[key]
    truth_cls = {"ls": cls["ls"], **{key: cls[key] + delta[:, k] for k, key in enumerate(keys)}}
    shipped = (truth or {}).get("_covariance")
    if shipped is not None:
        truth_cls["_covariance"] = shipped
    return delta, truth_cls


def metric_spectra(cfg, theory, truth_cls, metric):
    """The spectra that define the covariance of a metric: 'truth' (K_ALL) or 'analysis' (K_W)."""
    if metric == "truth":
        if cfg.covariance.get("source") == "shipped" and "_covariance" not in truth_cls:
            raise ValueError("covariance.source 'shipped' with the 'truth' metric needs a truth with a "
                             "covariance (method 'tables' or 'forecast' with cl_tables covariance)")
        return truth_cls
    return theory["cls"]


def pair_snr2(cfg, case, theory, delta, var_cls):
    """sum_ell Delta C^2 / Var[C] per spectrum of the case ({key: value}), with the
    diagonal of the covariance of ``var_cls`` only."""
    out = np.zeros(len(theory["keys"]))
    used = np.zeros(len(theory["keys"]), bool)
    for ell, spectra, var in cov_mod.case_variances(cfg, case, var_cls, theory["fields"], theory["keys"]):
        out[spectra] += delta[ell, spectra] ** 2 / var
        used[spectra] = True
    return {theory["keys"][k]: float(out[k]) for k in np.flatnonzero(used)}


def sn_difference(cfg, probe, sample, D, params):
    """m_truth - m_analysis at the supernovae of the sample."""
    t = cfg.bias["sn_truth"]
    if not t and cfg.bias["truth"] and cfg.bias["truth"]["method"] == "parameter_shift":
        t = cfg.bias["truth"]
    if not t:
        return np.zeros(sample.n)
    if t["method"] == "parameter_shift":
        return D.T @ _shift_vector(t["shifts"], params)
    grid_cfg = cfg.theory["sn_grid"]
    eps = np.asarray(grid_cfg["epsilons"], float)
    zero = int(np.flatnonzero(np.isclose(eps, 0.0))[0])

    def fiducial_row(values):
        values = np.asarray(values, float)
        return values[zero] if values.ndim == 2 else values

    truth = fiducial_row(np.load(cfg.resolve(t["file"])))
    analysis = None
    for p in params:
        name = grid_cfg.get("files", {}).get(p, p)
        stencil = grids.load_dl_stencil(cfg.resolve(grid_cfg["path"]), name, sample.z)
        if stencil is not None:
            analysis = fiducial_row(stencil)
            break
    if analysis is None:
        raise FileNotFoundError("sn bias: no d_L file in theory.sn_grid to take the fiducial from")
    if truth.shape != analysis.shape:
        raise ValueError(f"sn bias: truth d_L has {truth.shape}, the sample {analysis.shape}")
    return 5.0 * np.log10(truth / analysis)


def sn_augmented_fisher(cfg, probe, params):
    """(n+1)x(n+1) SN Fisher matrix with the magnitude difference as the last row."""
    sample = supernovae.load_sample(cfg, probe.spec["sample"])
    D, _ = supernovae.magnitude_derivatives(cfg, probe, sample, params)
    delta = sn_difference(cfg, probe, sample, D, params)
    cov, multiplier = supernovae.rescaled(sample, probe.spec["rescale"])
    A = np.vstack([D, delta])
    F = A @ np.linalg.inv(cov) @ A.T * multiplier
    return 0.5 * (F + F.T)


def cl_augmented_fisher(cfg, case, theory, aug_cube, cov_cls, responses, include_ssc, per_ell=False):
    """(Gaussian, SSC correction[, (ells, per-ell Gaussian terms)]) of the augmented
    Cl Fisher matrix of a case."""
    got = fs.gaussian_fisher(cfg, case, aug_cube, cov_cls, theory["fields"], theory["keys"], per_ell=per_ell)
    if per_ell:
        F, ells, cumulative = got
        terms = np.diff(np.concatenate([np.zeros((1,) + F.shape), cumulative]), axis=0)
    else:
        F = got
    dF = np.zeros_like(F)
    if include_ssc and responses is not None:
        res = ssc.ssc_correction(cfg, case, aug_cube, cov_cls, theory["fields"], theory["keys"],
                                 responses, F)
        if res is not None:
            dF = res["dFish_SSC"]
    return (F, dF, (ells, terms)) if per_ell else (F, dF)


def solve_bias(cfg, F_aug, params, prior=None, per_ell=None):
    """Delta theta, sigma and the chi2 diagnostics from an augmented Fisher matrix.
    ``per_ell``: (ells, per-ell augmented terms) for chi2_ell, B_ell, F_ell."""
    n = len(params)
    fid = cfg.fiducials
    F = F_aug[:n, :n] + (prior if prior is not None else 0.0)
    B = F_aug[:n, n]
    chi2_tot = float(F_aug[n, n])
    free = [i for i, p in enumerate(params) if p not in set(cfg.fixed)]
    live = fs.informative_parameters(F[np.ix_(free, free)], [params[i] for i in free], fid)
    idx = [params.index(p) for p in live]
    Fl, Bl = F[np.ix_(idx, idx)], B[idx]
    settings = cfg.bias.get("fisher") or cfg.fisher
    pseudo = linalg.canonical(settings["inversion"]) in linalg.PSEUDO
    degenerate = fs.degenerate_parameters(Fl)
    if degenerate.any() and not pseudo:
        settings = {**settings, "inversion": "numpy_pinv"}
    C = fs.inverse(Fl, settings)
    shift = C @ Bl
    sigma = np.sqrt(np.maximum(np.diag(C), 0.0)) if pseudo else np.sqrt(np.abs(np.diag(C)))
    if not pseudo:
        shift[degenerate] = np.nan
        sigma[degenerate] = np.nan
    chi2_expl = float(Bl @ C @ Bl)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(sigma > 0, shift / sigma, np.nan)
        cos = Bl / np.sqrt(np.maximum(np.diag(Fl), 0.0) * max(chi2_tot, 0.0))
    out = dict(params=live, delta_theta=dict(zip(live, shift)), sigma=dict(zip(live, sigma)),
               ratio=dict(zip(live, ratio)), B=dict(zip(live, Bl)), cos_K=dict(zip(live, cos)),
               chi2_tot=chi2_tot, chi2_expl=chi2_expl, chi2_resid=chi2_tot - chi2_expl,
               f_expl=chi2_expl / chi2_tot if chi2_tot > 0 else float("nan"),
               snr_tot=float(np.sqrt(max(chi2_tot, 0.0))),
               snr_perp=float(np.sqrt(max(chi2_tot - chi2_expl, 0.0))),
               fisher=Fl, covariance=C, inversion=settings["inversion"])
    if per_ell is not None:
        ells, terms = per_ell
        out.update(ells=np.asarray(ells), chi2_ell=terms[:, n, n], B_ell=terms[:, idx, n],
                   F_ell=terms[:, idx][:, :, idx])
    return out
