"""End-to-end checks of Forecast on synthetic spectra (no grid, no Boltzmann code).

Every result has a reference computed here from the formulas.
"""
import itertools

import numpy as np
import pytest

from bobby import ConfigError, Forecast

FIELDS = ["W1", "W2", "W3", "W4"]
KEYS = [f"{a}x{b}" for a, b in itertools.combinations_with_replacement(FIELDS, 2)]
PARAMS = {"Omegam": 0.32, "sigma8": 0.81, "ns": 0.96}
ELL = np.arange(2, 201)
FSKY, LMIN, LMAX = 0.36, 10, 150


def tables(path):
    rng = np.random.default_rng(3)
    amp = np.array([1.0, 0.8, 0.6, 0.5])
    corr = 0.4 + 0.6 * np.eye(4)
    shape = (ELL / 50.0) ** -1.2 * 1e-8
    cls = np.array([[s * amp[int(k[1]) - 1] * amp[int(k[4]) - 1] * corr[int(k[1]) - 1, int(k[4]) - 1] for k in KEYS]
                    for s in shape])
    d = cls[:, :, None] * (rng.uniform(0.5, 3, (1, len(KEYS), 3))
                           * np.stack([np.ones_like(ELL), (ELL / 60.0) ** 0.3, np.log(ELL / 40.0)], -1)[:, None, :])
    np.savez(path, cls=cls, ell=ELL, derivatives=d, keys=np.array(KEYS), params=np.array(list(PARAMS)),
             fiducials=np.array(list(PARAMS.values())))
    return cls, d


def config(folder, **extra):
    ell = {"method": "uniform", "lmin": LMIN, "lmax": LMAX}
    raw = {"run_name": "synthetic", "output_dir": str(folder / "out"), "model": {"parameters": dict(PARAMS)},
           "theory": {"cl_tables": {"format": "npz", "file": str(folder / "t.npz")}},
           "probes": {"gc": {"kind": "galaxy_clustering", "fields": "W1-W2", "fsky": FSKY, "ell": ell,
                             "noise": {"method": "constant", "value": 2e-9}},
                      "wl": {"kind": "weak_lensing", "fields": "W3-W4", "fsky": FSKY, "ell": ell,
                             "noise": {"method": "constant", "value": 1e-9}}},
           "cases": [{"name": "3x2pt", "probes": ["gc", "wl"]}], "plots": {"make": []}}
    raw.update(extra)
    return raw


def reference_fisher(cls, d):
    """sum_l dC^T Cov^-1 dC with the Gaussian covariance written out."""
    noise = dict(zip(FIELDS, (2e-9, 2e-9, 1e-9, 1e-9)))
    pairs = [k.split("x") for k in KEYS]
    F = np.zeros((3, 3))
    for i, l in enumerate(ELL):
        if not LMIN <= l <= LMAX:
            continue
        C = {}
        for j, (a, b) in enumerate(pairs):
            C[a, b] = C[b, a] = cls[i, j] + (noise[a] if a == b else 0.0)
        cov = np.array([[C[a, c] * C[b, e] + C[a, e] * C[b, c] for c, e in pairs] for a, b in pairs])
        cov /= (2 * l + 1) * FSKY
        F += d[i].T @ np.linalg.solve(cov, d[i])
    return F


def test_fisher_matches_the_formula(tmp_path):
    F = reference_fisher(*tables(tmp_path / "t.npz"))
    fc = Forecast(config(tmp_path), progress=False)
    res = fc.errors(save=False)["3x2pt"]
    np.testing.assert_allclose(fc.gauss["3x2pt"]["Fish_cl"], F, rtol=1e-9)
    sig = np.sqrt(np.diag(np.linalg.inv(F)))
    np.testing.assert_allclose([res["sigma_final"][p] for p in PARAMS], sig, rtol=1e-8)


@pytest.mark.parametrize("inversion", ["numpy_inv", "cholesky", "svd", "SFX_method"])
def test_inversions_agree(tmp_path, inversion):
    F = reference_fisher(*tables(tmp_path / "t.npz"))
    fc = Forecast(config(tmp_path, covariance={"inversion": inversion}), progress=False)
    fc.fisher()
    np.testing.assert_allclose(fc.gauss["3x2pt"]["Fish_cl"], F, rtol=1e-8)


def test_bias_returns_the_shift(tmp_path):
    tables(tmp_path / "t.npz")
    shift = {"Omegam": 0.004, "ns": -0.01}
    raw = config(tmp_path, bias={"enabled": True, "covariance_from": "analysis", "include_priors": False,
                                 "truth": {"method": "parameter_shift", "shifts": shift}})
    b = Forecast(raw, progress=False).bias(save=False)["3x2pt"]
    for p in PARAMS:
        assert abs(b["delta_theta"][p] - shift.get(p, 0.0)) < 1e-9
    assert abs(b["f_expl"] - 1) < 1e-9


def test_gaussian_prior(tmp_path):
    F = reference_fisher(*tables(tmp_path / "t.npz"))
    fc = Forecast(config(tmp_path, priors={"list": [{"name": "ns", "type": "gaussian", "parameter": "ns",
                                                     "sigma": 0.001}]}), progress=False)
    res = fc.errors(save=False)["3x2pt"]
    F[2, 2] += 1 / 0.001 ** 2
    np.testing.assert_allclose(res["sigma_final"]["ns"], np.sqrt(np.linalg.inv(F)[2, 2]), rtol=1e-8)


def test_typos_are_errors(tmp_path):
    tables(tmp_path / "t.npz")
    with pytest.raises(ConfigError, match="fsky_method"):
        Forecast(config(tmp_path, covariance={"fsky_mehtod": "min"}), progress=False)
