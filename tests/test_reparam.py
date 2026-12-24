"""reparam: the Jacobian Fisher equals the Fisher built directly in the standard basis (toy model)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bobby import reparam

H0, WB, WC, AS, NS = 67.37, 0.0222, 0.120, 2.1e-9, 0.966
MNU = 0.06


def sigma8(wb, wc, h0, As, ns):                          # any smooth function of the camb inputs
    return 0.81 * (As / AS) ** 0.5 * (wc / WC) ** 0.6 * (wb / WB) ** -0.1 * (h0 / H0) ** 0.3 * (ns / NS) ** 0.8


def obs(wb, wc, h0, As, ns):
    """Toy data vector, written through the standard-basis quantities so both bases are natural."""
    h = h0 / 100
    Ob, Om, s8 = wb / h ** 2, (wb + wc + MNU / 93.14) / h ** 2, sigma8(wb, wc, h0, As, ns)
    x = np.linspace(0.1, 2, 40)
    return np.concatenate([s8 ** 2 * Om ** 0.5 * x ** -ns, Ob / Om * np.exp(-x * h), np.log1p(Om * x) * s8])


def fisher(f, theta):
    J = []
    for k in range(len(theta)):
        d = np.zeros(len(theta)); d[k] = 1e-6 * theta[k]
        J.append((f(theta + d) - f(theta - d)) / (2 * d[k]))
    J = np.array(J)
    return J @ J.T                                       # unit covariance


def to_camb(q):
    """standard (Ob, Om, H0, s8, ns) -> camb (wb, wc, H0, As, ns), inverting sigma8 in As."""
    Ob, Om, h0, s8, ns = q
    h = h0 / 100
    wb = Ob * h ** 2
    wc = Om * h ** 2 - wb - MNU / 93.14
    As = AS * (s8 / sigma8(wb, wc, h0, AS, ns)) ** 2
    return np.array([wb, wc, h0, As, ns])


def test_jacobian_matches_direct_fisher():
    p = np.array([WB, WC, H0, AS, NS])
    Fp = fisher(lambda t: obs(*t), p)
    eps = 1e-6
    ds8 = {}
    for k, name in enumerate(["ombh2", "omch2", "H0", "As", "ns"]):
        d = np.zeros(5); d[k] = eps * p[k]
        ds8[name] = (sigma8(*(p + d)) - sigma8(*(p - d))) / (2 * d[k])
    ds8["_fid"] = sigma8(*p)
    fid = dict(zip(["ombh2", "omch2", "H0", "As", "ns"], p))
    new, newfid, K = reparam.camb_to_standard(["ombh2", "omch2", "H0", "As", "ns"], fid, ds8, MNU, True)
    assert new == ["Omegab", "Omegam", "H0", "sigma8", "ns"]
    Fq = reparam.transform(Fp, K)
    Fq_direct = fisher(lambda q: obs(*to_camb(q)), newfid)
    s = np.sqrt(np.diag(np.linalg.inv(Fq)))
    s_direct = np.sqrt(np.diag(np.linalg.inv(Fq_direct)))
    assert np.allclose(s, s_direct, rtol=1e-5)
    # marginalised errors of the parameters common to both bases are unchanged
    sp = np.sqrt(np.diag(np.linalg.inv(Fp)))
    assert np.isclose(sp[2], s[2], rtol=1e-8) and np.isclose(sp[4], s[4], rtol=1e-8)


def test_camb_basis_stepping():
    from bobby.gridmaker import stepping
    fid = {"h": 0.6737, "Omega_b": 0.049, "Omega_cdm": 0.26, "As": 2.1e-9, "ns": 0.966, "tau": 0.0544,
           "mnu": 0.06, "basis": "camb", "hold_sigma8": False, "model": {"eps2_0": {"value": -0.04}},
           "bias_coeff": [1.0], "mag_coeff": [0.1]}
    wb, wc = 0.049 * 0.6737 ** 2, 0.26 * 0.6737 ** 2
    s, hold = stepping.step("H0", 0.03, fid)
    assert not hold and np.isclose(s["h"], 0.6737 * 1.03)
    assert np.isclose(s["Omega_b"] * s["h"] ** 2, wb) and np.isclose(s["Omega_cdm"] * s["h"] ** 2, wc)
    s, hold = stepping.step("ombh2", 0.03, fid)
    assert not hold and np.isclose(stepping.value("ombh2", s), 1.03 * wb) and s["Omega_cdm"] == 0.26
    s, hold = stepping.step("omch2", -0.03, fid)
    assert not hold and np.isclose(stepping.value("omch2", s), 0.97 * wc) and s["Omega_b"] == 0.049
    s, hold = stepping.step("As", 0.006, fid)
    assert not hold and np.isclose(s["As"], 2.1e-9 * 1.006)
    s, hold = stepping.step("eps2_0", 0.018, fid)
    assert not hold and np.isclose(s["model"]["eps2_0"]["value"], -0.04 * 1.018)


def test_absolute_steps_and_photoz():
    from bobby import derivatives as dv
    from bobby.gridmaker import stepping, tracers
    fid = {"h": 0.67, "Omega_b": 0.05, "Omega_cdm": 0.26, "As": 2.1e-9, "ns": 0.966, "tau": 0.05, "mnu": 0.06,
           "basis": "camb", "hold_sigma8": False, "epsIA": 0.0, "dz": {}, "absolute": ["epsIA", "dz3"],
           "model": {}, "bias_coeff": [1.0, 1.2], "mag_coeff": [0.2, 0.3]}
    s, hold = stepping.step("epsIA", 0.018, fid)
    assert s["epsIA"] == 0.018 and not hold and stepping.value("epsIA", s) == 0.018
    s, _ = stepping.step("dz3", -0.0006, fid)
    assert s["dz"] == {"3": -0.0006} and stepping.value("dz3", s) == -0.0006 and fid["dz"] == {}
    s, _ = stepping.step("b2", 0.03, fid)                      # per-bin value, relative
    assert np.isclose(s["bias_coeff"][1], 1.2 * 1.03)
    # n(z) shift: the mean moves by dz
    z = np.linspace(0, 3, 3001)
    n = np.exp(-0.5 * ((z - 1) / 0.1) ** 2)
    m = tracers.shift_nofz(z, n, 0.002)
    assert np.isclose(np.trapz(m * z, z) / np.trapz(m, z) - 1.0, 0.002, atol=1e-6)
    # derivative from absolute offsets of a quadratic f(x) = 3 + 2 x + 5 x^2 at x0 = 0
    eps = np.array([-0.03, -0.018, -0.006, -0.003, 0, 0.003, 0.006, 0.018, 0.03])
    vals = (3 + 2 * eps + 5 * eps ** 2)[:, None]
    for method in ("polyfit", "finite_difference", "newton"):
        d, _ = dv.stencil_derivative(vals, 0.0, eps, {"method": method, "polyfit_order": 2, "stencil": "all"},
                                     absolute=True)
        assert np.isclose(d[0], 2.0), method
    # and relative steps at x0 = 0.5 (unchanged behaviour)
    x = 0.5 * (1 + eps)
    d, _ = dv.stencil_derivative((3 + 2 * x + 5 * x ** 2)[:, None], 0.5, eps, {"method": "polyfit", "polyfit_order": 2})
    assert np.isclose(d[0], 2 + 10 * 0.5)


def test_theta_basis_jacobian():
    """camb basis with theta: H0 derived; the Jacobian Fisher equals the direct standard-basis Fisher."""
    TH = 1.0414

    def h0_of(wb, wc, th):                                # any smooth H0(omegas, theta)
        return H0 * (th / TH) ** 4.5 * (wc / WC) ** -0.45 * (wb / WB) ** 0.2

    def obs_t(wb, wc, th, As, ns):
        return obs(wb, wc, h0_of(wb, wc, th), As, ns)

    def to_theta(q):                                      # standard -> (wb, wc, theta, As, ns)
        wb, wc, h0, As, ns = to_camb(q)
        th = TH * (h0 / H0 * (wc / WC) ** 0.45 * (wb / WB) ** -0.2) ** (1 / 4.5)
        return np.array([wb, wc, th, As, ns])

    p = np.array([WB, WC, TH, AS, NS])
    names = ["ombh2", "omch2", "theta", "As", "ns"]
    Fp = fisher(lambda t: obs_t(*t), p)
    ds8, dh0 = {}, {}
    for k, name in enumerate(names):
        d = np.zeros(5); d[k] = 1e-6 * p[k]
        s8 = lambda t: sigma8(t[0], t[1], h0_of(t[0], t[1], t[2]), t[3], t[4])
        ds8[name] = (s8(p + d) - s8(p - d)) / (2 * d[k])
        dh0[name] = (h0_of(*(p + d)[:3]) - h0_of(*(p - d)[:3])) / (2 * d[k])
    ds8["_fid"] = sigma8(WB, WC, H0, AS, NS)
    new, newfid, K = reparam.camb_to_standard(names, dict(zip(names, p)), ds8, MNU, True, dh0=dh0, h0_fid=H0)
    assert new == ["Omegab", "Omegam", "H0", "sigma8", "ns"]
    Fq = reparam.transform(Fp, K)
    Fq_direct = fisher(lambda q: obs_t(*to_theta(q)), newfid)
    s, s_direct = (np.sqrt(np.diag(np.linalg.inv(F))) for F in (Fq, Fq_direct))
    assert np.allclose(s, s_direct, rtol=1e-5), (s, s_direct)


if __name__ == "__main__":
    test_jacobian_matches_direct_fisher()
    test_camb_basis_stepping()
    test_absolute_steps_and_photoz()
    test_theta_basis_jacobian()
    print("reparam and camb-basis stepping: all checks passed")
