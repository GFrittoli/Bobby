"""Gaussian Fisher matrix of the angular power spectra, and reading a Fisher matrix.

    F_ij = sum_ell (dC/dtheta_i)^T Cov^-1 (dC/dtheta_j)

summed over the blocks of ``covariance.case_blocks``.
"""
from __future__ import annotations

import numpy as np

from . import covariance, linalg


def gaussian_fisher(cfg, case, cube, cls, all_fields, keys, per_ell=False, snr=None):
    """Gaussian Fisher of the Cl probes of a case, in the parameter order of ``cube``.

    With ``per_ell`` also returns (ells, cumulative Fisher at each ell), for
    the 'information' plot. ``snr``: an ``snr.Accumulator`` fed every block
    (the signal-to-noise of the spectra, from the same covariance).
    """
    n = cube.shape[-1]
    F = np.zeros((n, n))
    ells, cumulative = [], []
    for b in covariance.case_blocks(cfg, case, cls, all_fields, keys):
        weighted = b.weight[:, None] * cube[b.ell, b.spectra, :]
        F += weighted.T @ b.precision @ weighted
        if snr is not None:
            snr.add(b)
        if per_ell:
            if ells and ells[-1] == b.ell:          # 'split': several sky regions at one ell
                ells.pop(), cumulative.pop()
            ells.append(b.ell)
            cumulative.append(0.5 * (F + F.T))
    F = 0.5 * (F + F.T)
    if per_ell:
        return F, np.asarray(ells), np.asarray(cumulative)
    return F


# ---------------------------------------------------------------------------
# Reading a Fisher matrix
# ---------------------------------------------------------------------------
def _options(settings) -> dict:
    """``fisher`` block of the JSON (or just a method name) -> inversion options."""
    if isinstance(settings, str):
        settings = {"inversion": settings}
    return {"inversion": "solve", "precondition": "auto", "regularization": 0.0, "digits": 50,
            "rcond": None, **settings}


def inverse(F: np.ndarray, settings="solve") -> np.ndarray:
    """Parameter covariance F^-1 with the ``fisher`` options of the JSON (see linalg.py)."""
    o = _options(settings)
    F = 0.5 * (np.asarray(F, float) + np.asarray(F, float).T)
    return linalg.invert(F, o["inversion"], digits=o["digits"], regularization=o["regularization"],
                         precondition=linalg.wants_precondition(o["precondition"], o["inversion"], "fisher"),
                         rcond=o.get("rcond"))


def degenerate_parameters(F, rtol=1e-12):
    """Mask of the parameters lying along an exact degeneracy (null direction) of F.

    For example a Hubble diagram alone measures M - 5 log10(H0), never H0 and
    M apart: both are flagged, while Omega_m is not.

    The test uses the normalised matrix F_ij / sqrt(F_ii F_jj), so that very
    different parameter scales (H0 ~ 70, epsIA ~ 1e-4), which make F itself
    ill-conditioned, are not mistaken for degeneracies. An exact degeneracy
    has a normalised eigenvalue ~1e-16; a physical one stays far above rtol.
    """
    F = 0.5 * (np.asarray(F, float) + np.asarray(F, float).T)
    d = np.sqrt(np.abs(np.diag(F)))
    if np.any(d == 0):
        raise ValueError("degenerate_parameters: remove the parameters with no information first")
    w, V = np.linalg.eigh(F / np.outer(d, d))
    null = w <= rtol * w.max()
    if not null.any():
        return np.zeros(len(F), bool)
    return np.linalg.norm(V[:, null], axis=1) > 1e-6


def informative_parameters(F, params, fiducials, rtol=1e-20):
    """Parameters a Fisher matrix actually constrains.

    Compares the information on ln(theta), F_ii theta_i^2 (theta_i = 1 when the
    fiducial is 0), which does not depend on the parameter's units. Derivatives
    that are pure round-off of the grid (e.g. CMB spectra vs galaxy bias) give
    ~1e-30 of the largest value; weak but real ones (e.g. epsIA) stay >1e-15.
    """
    scale = np.array([fiducials[p] if fiducials[p] != 0 else 1.0 for p in params])
    d = np.abs(np.diag(F)) * scale ** 2
    return [p for p, v in zip(params, d) if v > rtol * max(d.max(), 1e-300)]


def parameter_covariance(F, settings="solve"):
    """Parameter covariance F^-1.

    If F has exact degeneracies, the other parameters are marginalised with
    the pseudo-inverse and the degenerate ones get NaN rows and columns (they
    are not measured).
    """
    degenerate = degenerate_parameters(F)
    if not degenerate.any():
        return inverse(F, settings)
    C = inverse(F, {**_options(settings), "inversion": "numpy_pinv"})
    C[degenerate, :] = np.nan
    C[:, degenerate] = np.nan
    return C


def marginalised_errors(F, settings="solve"):
    """1-sigma marginalised errors sqrt(diag F^-1) (NaN along exact degeneracies)."""
    var = np.diag(parameter_covariance(F, settings))
    with np.errstate(invalid="ignore"):
        return np.where(var > 0, np.sqrt(np.abs(var)), np.nan)


def fix_parameters(F, params, fixed):
    """Remove fixed parameters (rows and columns): conditioning on their fiducial."""
    keep = [i for i, p in enumerate(params) if p not in set(fixed)]
    return F[np.ix_(keep, keep)], [params[i] for i in keep]


def embed(F, params, full_params):
    """Place a Fisher matrix into a larger parameter space, by name."""
    idx = [full_params.index(p) for p in params]
    out = np.zeros((len(full_params), len(full_params)))
    out[np.ix_(idx, idx)] = F
    return out
