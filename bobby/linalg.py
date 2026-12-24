"""Matrix inversion, shared by the covariance blocks and the Fisher matrix.

The method names are those of the original ``Fisher_Matrix.py`` (``inv_sigma``
and ``get_fisher``):

numpy_inv      numpy.linalg.inv                                  (alias: direct)
numpy_pinv     numpy.linalg.pinv, the pseudo-inverse; singular values below
               rcond * max(s) are dropped (rcond default 1e-15) (aliases: pinv, pseudo)
svd            pseudo-inverse from an SVD; singular values below
               max(s) * n * machine-epsilon are dropped
cholesky       through the Cholesky factor; fails loudly if the matrix is
               not positive definite (a useful check on a covariance)
solve          numpy.linalg.solve(M, identity)
mpmath         mpmath.inverse with ``digits`` significant digits (slow)
mpmath_pseudo  pseudo-inverse from an mpmath SVD with ``digits`` digits (slower)
flint          exact rational arithmetic (python-flint fmpq_mat): every float
               is converted exactly to a fraction, inverted exactly and
               rounded back. Only for small matrices (a Fisher matrix).
SFX_method     ball arithmetic with ``digits`` digits (python-flint arb_mat);
               the method of the original notebooks               (alias: arb)

Options (the same keys in the ``covariance`` and ``fisher`` blocks of the JSON):

precondition   rescale to unit diagonal before inverting and undo it after
               (Jacobi). It removes the dynamic range between very different
               spectra or parameters, which is what limits double precision.
               "auto": on for covariance blocks inverted in double precision,
               off for the multi-precision methods and for the Fisher matrix.
regularization add lambda * identity before inverting (default 0 = none). A
               diagnostic, never for results: on a covariance it swamps the
               weakest spectra, on a Fisher matrix it is an undeclared prior of
               width 1/sqrt(lambda) in each parameter's own units.
digits         precision of mpmath, mpmath_pseudo and SFX_method (default 50).
rcond          cutoff of numpy_pinv (default 1e-15). With precondition the cut acts
               on the correlations, not on the parameters' units: numpy_pinv +
               precondition + rcond 1e-12 is the 'pinv_scaled' generalised inverse
               of the relativistic-contributions code, numpy_inv + precondition its
               exact 'inv' (both on the unit-diagonal matrix).
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

METHODS = ("numpy_inv", "numpy_pinv", "svd", "cholesky", "solve",
           "mpmath", "mpmath_pseudo", "flint", "SFX_method")
ALIASES = {"direct": "numpy_inv", "pinv": "numpy_pinv", "pseudo": "numpy_pinv", "arb": "SFX_method"}
HIGH_PRECISION = ("mpmath", "mpmath_pseudo", "flint", "SFX_method")
PSEUDO = ("numpy_pinv", "svd", "mpmath_pseudo")


def canonical(method: str) -> str:
    """The method name, with the aliases resolved."""
    m = ALIASES.get(method, method)
    if m not in METHODS:
        raise ValueError(f"unknown inversion {method!r}; allowed: {', '.join(METHODS + tuple(ALIASES))}")
    return m


def wants_precondition(setting, method: str, context: str) -> bool:
    """Resolve precondition = true / false / "auto" (see the module docstring)."""
    if setting == "auto":
        return context == "covariance" and canonical(method) not in HIGH_PRECISION
    return bool(setting)


def _core(M: np.ndarray, method: str, digits: int, rcond: float | None = None) -> np.ndarray:
    n = M.shape[0]
    if method == "numpy_inv":
        return np.linalg.inv(M)
    if method == "numpy_pinv":
        return np.linalg.pinv(M, rcond=1e-15 if rcond is None else float(rcond), hermitian=True)
    if method == "svd":
        U, s, Vh = np.linalg.svd(M)
        tol = s.max() * n * np.finfo(float).eps
        s_inv = np.divide(1.0, s, out=np.zeros_like(s), where=s > tol)
        return (Vh.T * s_inv) @ U.T
    if method == "cholesky":
        L = np.linalg.cholesky(M)                      # LinAlgError if not positive definite
        L_inv = np.linalg.solve(L, np.eye(n))
        return L_inv.T @ L_inv
    if method == "solve":
        return np.linalg.solve(M, np.eye(n))
    if method in ("mpmath", "mpmath_pseudo"):
        import mpmath
        mpmath.mp.dps = int(digits)
        A = mpmath.matrix(M.tolist())
        if method == "mpmath":
            return np.array(mpmath.inverse(A).tolist(), dtype=float)
        U, S, V = mpmath.svd_r(A)
        tol = max(S) * n * mpmath.mpf(10) ** (-int(digits))
        S_inv = mpmath.diag([1 / s if s > tol else 0 for s in S])
        return np.array((V.T * S_inv * U.T).tolist(), dtype=float)
    if method == "flint":
        from flint import fmpq, fmpq_mat
        Q = fmpq_mat(n, n, [fmpq(*float(x).as_integer_ratio()) for x in M.flat])
        inv = Q.inv()
        return np.array([float(Fraction(int(e.p), int(e.q))) for e in inv.entries()]).reshape(n, n)
    if method == "SFX_method":
        from flint import arb_mat, ctx
        ctx.dps = int(digits)
        inv = arb_mat(n, n, M.flatten().tolist()).inv()
        return np.array([float(x) for x in inv.entries()]).reshape(n, n)
    raise ValueError(f"unknown inversion {method!r}")


def invert(M, method: str = "numpy_inv", *, digits: int = 50, precondition: bool = False,
           regularization: float = 0.0, rcond: float | None = None) -> np.ndarray:
    """Inverse (or pseudo-inverse) of a symmetric matrix, symmetrised."""
    M = np.asarray(M, float)
    method = canonical(method)
    if regularization:
        M = M + float(regularization) * np.eye(len(M))
    if precondition:
        d = np.diag(M)
        if np.any(d <= 0) or not np.all(np.isfinite(d)):
            raise np.linalg.LinAlgError("cannot precondition: non-positive or non-finite diagonal")
        s = 1.0 / np.sqrt(d)
        out = s[:, None] * _core(M * np.outer(s, s), method, digits, rcond) * s[None, :]
    else:
        out = _core(M, method, digits, rcond)
    return 0.5 * (out + out.T)
