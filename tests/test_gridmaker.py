"""The grid maker (bobby/gridmaker): stepping rules, spec, presets and tracers."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from bobby import grids  # noqa: E402
from bobby.gridmaker import stepping, tracers  # noqa: E402
from bobby.gridmaker.spec import Spec, SpecError, presets  # noqa: E402



def test_stepping_rules():
    fid = Spec({"output": "/tmp/x", "survey": "euclid_analytic_10", "omegam_includes_nu": True, "model": {"parameters": {"c0": {"key": "c", "value": -1e-5}}}}).state()
    om, ob, onu = stepping.omega_m(fid), fid["Omega_b"], stepping.omega_nu(fid)
    s, hold = stepping.step("Omegam", 0.01, fid)
    assert hold and np.isclose(stepping.omega_m(s), om * 1.01) and s["Omega_b"] == ob
    s, hold = stepping.step("Omegab", 0.01, fid)
    assert hold and np.isclose(stepping.omega_m(s), om) and np.isclose(s["Omega_b"], ob * 1.01)
    s, hold = stepping.step("mnu", 0.01, fid)
    assert hold and np.isclose(stepping.omega_m(s), om) and np.isclose(s["mnu"], fid["mnu"] * 1.01)
    s, hold = stepping.step("H0", 0.01, fid)
    assert hold and s["Omega_b"] == ob and s["Omega_cdm"] == fid["Omega_cdm"] and np.isclose(s["h"], fid["h"] * 1.01)
    s, hold = stepping.step("sigma8", 0.01, fid)
    assert not hold and np.isclose(s["As"], fid["As"] * 1.01 ** 2)
    s, hold = stepping.step("b2", 0.01, fid)
    assert not hold and np.isclose(s["bias_coeff"][1], fid["bias_coeff"][1] * 1.01) and s["As"] == fid["As"]
    s, hold = stepping.step("c0", 0.01, fid)
    assert hold and np.isclose(s["model"]["c0"]["value"], -1e-5 * 1.01)
    s, hold = stepping.step("AIA", 0.01, fid)
    assert not hold and np.isclose(s["AIA"], 1.01)
    print("  Omegam, Omegab, mnu, H0, sigma8, bias, model and IA steps hold the right things fixed")


def test_names_match_bobby():
    for e in (-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03):
        assert stepping.point_name(e) + ".npz" == grids.perturbation_filename(e), e
    print("  point file names are the ones Bobby reads")


def test_spec():
    assert set(presets("model")) >= {"LCDM_SN10", "LCDM", "w0wa", "alphaB", "JBD"}
    assert set(presets("survey")) >= {"euclid_analytic_10", "euclid_ilic2022"}
    s = Spec({"preset": "alphaB", "output": "/tmp/x"})
    assert np.isclose(stepping.omega_m(s.state()), 0.315) and s.code == "hi_class"
    s = Spec({"preset": "alphaB", "output": "/tmp/x", "cosmology": {"Omegacdm": 0.26}})
    assert s.state()["Omega_cdm"] == 0.26                 # the user's Omegacdm replaces the preset's Omegam
    for bad, why in (({"preset": "w0wa", "cosmology": {"wa": 0.0}}, "fiducial is 0"),
                     ({"preset": "alphaB", "cosmology": {"sigma8": 0.8}}, "A_s"),
                     ({"vary": ["b1"]}, "model has 0"),
                     ({"vary": ["dz1"]}, "absolute_steps"),
                     ({"vary": ["foo"]}, "unknown parameter")):
        try:
            Spec({"output": "/tmp/x", **bad})
        except SpecError as e:
            assert why in str(e), (bad, str(e))
        else:
            raise AssertionError(f"accepted {bad}")
    print(f"  presets {sorted(presets('model'))}; zero fiducials, sigma8 for hi_class, unknown parameters refused")


def test_taper():
    """The tanh window is 1 inside a bin and removes the tails."""
    z, n = tracers.analytic_nofz({"edges": [0.001, 0.42, 0.56, 0.68, 0.79, 0.90, 1.02, 1.15, 1.32, 1.58, 2.50]})
    n = n / np.trapz(n, z, axis=1)[:, None]
    t = tracers.taper(z, n)
    assert np.all(t <= n * (1 + 1e-12)) and np.allclose(t.max(axis=1), n.max(axis=1), rtol=1e-2)


def test_ilic2022_nofz():
    """The survey of Ilic et al. 2022: n(z) and photo-z errors of Blanchard et al. 2020 (Eqs. 113-115),
    checked by direct integration over the photometric redshift, and equipopulated bins."""
    s = Spec({"output": "/tmp/x", "survey": "euclid_ilic2022"})
    g = s.d["galaxies"]
    z, n = tracers.load_nofz(g["nofz"])
    e = g["nofz"]["edges"]
    z0 = 0.9 / np.sqrt(2)
    true = (z / z0) ** 2 * np.exp(-(z / z0) ** 1.5)

    def p_ph(zp, zz):
        sig = 0.05 * (1 + zz)
        gauss = lambda off: np.exp(-0.5 * ((zz - zp - off) / sig) ** 2) / (np.sqrt(2 * np.pi) * sig)
        return 0.9 * gauss(0.0) + 0.1 * gauss(0.1)
    for i in range(10):
        zp = np.linspace(e[i], e[i + 1], 801)[:, None]
        assert np.allclose(n[i], true * np.trapz(p_ph(zp, z[None, :]), zp, axis=0), rtol=0, atol=1e-5), i
    # equal numbers of galaxies between the edges (true redshifts; the published edges have two decimals)
    fine = np.linspace(e[0], e[-1], 100001)
    cum = np.cumsum((fine / z0) ** 2 * np.exp(-(fine / z0) ** 1.5))
    number = np.diff(np.interp(e, fine, cum / cum[-1]))
    assert np.all(np.abs(number / 0.1 - 1) < 0.06), number
    centres = (np.array(e[1:]) + np.array(e[:-1])) / 2
    tr = tracers.build(g, s.state(), s.resolve)
    assert np.allclose(tr["bias"]["values"], np.sqrt(1 + centres), atol=1e-6) and np.all(tr["s"] == 0)


def test_default_is_the_10_bin_setup():
    """No preset: the 10 analytic bins, against the n(z) formula written out."""
    import json
    from scipy.special import erf
    s = Spec({"output": "/tmp/x", "galaxies": {"enabled": True}})
    st = s.state()
    cfg = json.loads((HERE / "configs" / "TEMPLATE.json").read_text())["model"]["parameters"]
    for p in ("Omegam", "Omegab", "H0", "ns", "b1", "b2", "b3", "b4", "m1", "m2", "m3", "m4", "AIA", "epsIA", "betaIA"):
        assert np.isclose(stepping.value(p, st), cfg[p], rtol=1e-12, atol=0), (p, stepping.value(p, st), cfg[p])
    zz = np.arange(0.001, 2.501, 0.001)
    z0 = 0.9 / np.sqrt(2)
    tot = ((zz / z0) ** 2) * np.exp(-(zz / z0) ** (3. / 2.))
    edges = [0.001, 0.418, 0.560, 0.678, 0.789, 0.900, 1.019, 1.155, 1.324, 1.576, 2.500]

    def nbin(lo, hi, cb=1.0, zb=0.0, sb=0.05, c0=1.0, z0_=0.1, s0=0.05, f=0.1):
        return (tot * ((1 - f) / (2 * cb)) * (erf((zz - cb * lo - zb) / (np.sqrt(2) * sb * (1 + zz)))
                                              - erf((zz - cb * hi - zb) / (np.sqrt(2) * sb * (1 + zz))))
                + tot * (f / (2 * c0)) * (erf((zz - c0 * lo - z0_) / (np.sqrt(2) * s0 * (1 + zz)))
                                          - erf((zz - c0 * hi - z0_) / (np.sqrt(2) * s0 * (1 + zz)))))
    tr = tracers.build(s.d["galaxies"], st, s.resolve)
    for i in range(10):
        assert np.array_equal(tr["n_gc"][i], nbin(edges[i], edges[i + 1])), i
    zmed = [(edges[i + 1] + edges[i]) / 2 for i in range(10)]
    sref = [0.0842 + 0.0532 * z + 0.298 * z ** 2 - 0.0113 * z ** 3 for z in zmed]
    assert np.allclose(tr["s"], sref, rtol=1e-15) and s.d["nonlinear"]["model"] == "mead2020_feedback"
    # IA with L/L* = 1, so betaIA has no effect
    from bobby.gridmaker.runner import Grid
    s = Spec({"output": tempfile.mkdtemp(prefix="gridmaker_ia_"), "galaxies": {"enabled": True}})
    assert s.d["galaxies"]["ia_luminosity"] is False
    job = json.loads(Grid(s)._job("point", s.state(), "t").read_text())
    lum = np.loadtxt(job["ia_luminosity_file"])
    assert lum.shape == (221, 2) and np.all(lum[:, 1] == 1.0)
    assert job["ia_growth_state"]["Omega_cdm"] == s.state()["Omega_cdm"]      # D(z) of the fiducial


def test_ia_response_and_per_bin():
    """eftcamb_SN IA options: the ia_response block becomes code settings; AIA1.. step the bin amplitude."""
    base = {"output": "/tmp/x", "code": {"name": "eftcamb", "path": None}, "galaxies": {"enabled": True},
            "ia": {"AIA": 1.0, "epsIA": 0.0}, "vary": ["AIA"]}
    s = Spec({**base, "ia_response": {"bracket": "formation", "mu_power": 0.0, "zform": 2.0, "per_bin": True},
              "vary": ["AIA3"]})
    s.validate()
    st = s.state()
    assert st["settings"]["IA_bracket"] == 1 and st["settings"]["IA_mu_power"] == 0.0
    assert st["settings"]["IA_zform"] == 2.0 and st["settings"]["IA_window_amplitude"] == 1
    assert stepping.kind("AIA3", st) == "iabin" and stepping.value("AIA3", st) == 1.0
    up, hold = stepping.step("AIA3", 0.01, st)
    assert abs(up["ia_bins"]["3"] - 1.01) < 1e-15 and not hold and st["ia_bins"] == {}
    assert not any(k.startswith("IA_") for k in Spec({**base}).state()["settings"])   # no block: jobs as before
    for bad in ({"ia_response": {"bracket": "sometimes"}}, {"ia_response": {"model": 2, "bracket": 1}},
                {"vary": ["AIA1"]}, {"ia_response": {"zform": -1}}):
        try:
            Spec({**base, **bad}).validate()
        except SpecError:
            continue
        raise AssertionError(f"accepted {bad}")


if __name__ == "__main__":
    for n, fn in list(globals().items()):
        if n.startswith("test_"):
            print(n)
            fn()
    print("all checks passed")
