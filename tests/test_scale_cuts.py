"""Scale cuts: named sets (scale_cuts / case cuts), k units, k_max(z) from the linear P(k)
(kmax_nl), the scan and its selection criteria, and the GUI session's handling of sets.

    pytest tests/test_scale_cuts.py
"""
import copy
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from bobby import cuts, scalecuts
from bobby.config import ConfigError, load_config

Z = [0.3, 0.6, 0.9, 1.2]
BG = {"Omegam": 0.32, "H0": 67.0}


def _raw(**extra):
    raw = {"run_name": "t", "model": {"parameters": {"x": 1.0}},
           "theory": {"cl_grid": {"path": "unused", "epsilons": [-0.1, 0.0, 0.1]}},
           "probes": {"gc": {"kind": "galaxy_clustering", "fields": "W1-W4", "fsky": 0.36,
                             "ell": {"method": "uniform", "lmin": 10, "lmax": 1500}},
                      "wl": {"kind": "weak_lensing", "fields": "W5-W8", "fsky": 0.36,
                             "ell": {"method": "uniform", "lmin": 10, "lmax": 3000}}},
           "cases": [{"name": "own", "probes": ["gc", "wl"]},
                     {"name": "pess", "probes": ["gc", "wl"], "cuts": "pess"}],
           "scale_cuts": {"pess": {"gc": {"method": "kmax", "kmax": 0.1, "lmin": 10, "z_mean": Z, "background": BG},
                                   "wl": {"method": "uniform", "lmin": 10, "lmax": 1500}}}}
    raw.update(extra)
    return raw


def _power_file(folder):
    """A smooth linear P(k, z) = D(z)^2 P0(k) (BBKS-like shape), D = 1/(1+z)^0.8."""
    k = np.logspace(-4, np.log10(30), 1500)
    q = k / 0.2
    T = np.log(1 + 2.34 * q) / (2.34 * q) * (1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3
                                            + (6.71 * q) ** 4) ** -0.25
    p0 = 2.0e7 * k * T ** 2
    z = np.linspace(0, 3, 31)
    D = (1 + z) ** -0.8
    path = Path(folder) / "pk.npz"
    np.savez(path, k=k, z=z, pk=D[:, None] ** 2 * p0[None, :])
    return path, D, z


def test_case_uses_its_set_of_cuts():
    cfg = load_config(_raw(), base_dir="/tmp")
    own, pess = cfg.case("own"), cfg.case("pess")
    assert dict(cfg.case_fields(own))["W1"].spec["ell"]["method"] == "uniform"
    assert dict(cfg.case_fields(pess))["W1"].spec["ell"]["method"] == "kmax"
    lo, hi = cuts.field_ranges(cfg.case_fields(pess), 5000)
    chi_h = cuts.comoving_distance(Z, 0.32, 67.0) * 0.67
    assert list(hi[:4]) == [int(np.floor(0.1 * c - 0.5)) for c in chi_h] and list(hi[4:]) == [1500] * 4
    assert cfg.probes["gc"].spec["ell"]["method"] == "uniform"          # the probe itself is unchanged


def test_set_errors():
    for change, msg in ((lambda r: r["cases"][1].update(cuts="nope"), "not a set of scale_cuts"),
                        (lambda r: r["scale_cuts"]["pess"].update(cmb={"method": "uniform"}), "not a Cl probe"),
                        (lambda r: r["scale_cuts"]["pess"]["gc"].pop("kmax"), "needs 'kmax'")):
        raw = _raw()
        change(raw)
        try:
            load_config(raw, base_dir="/tmp")
        except ConfigError as e:
            assert msg in str(e), (msg, str(e))
        else:
            raise AssertionError(f"no error for {msg}")


def test_k_units():
    p = lambda ell: SimpleNamespace(name="gc", fields=["W1", "W2", "W3", "W4"], spec={"ell": ell})
    h_units = cuts.probe_ranges(p({"method": "kmax", "kmax": 0.15, "z_mean": Z, "background": BG}), 5000)
    mpc = cuts.probe_ranges(p({"method": "kmax", "kmax": 0.15 * 0.67, "k_units": "1/Mpc", "z_mean": Z,
                               "background": BG}), 5000)
    assert h_units == mpc


def test_kmax_nl_criteria():
    with tempfile.TemporaryDirectory() as d:
        path, D, zg = _power_file(d)
        power = cuts.load_linear_power({"file": str(path)}, 2.0)
        k_sig = cuts.linear_kmax(power, Z, "sigma_R", 0.5)
        k_dis = cuts.linear_kmax(power, Z, "displacement", c=0.75)
        assert np.all(np.diff(k_sig) > 0) and np.all(np.diff(k_dis) > 0)      # less non-linear at high z
        # sigma(pi / 2 k_max) is the threshold at every z
        for zi, ki in zip(Z, k_sig):
            pk = cuts._power_at(power, [zi])[0]
            assert abs(cuts.sigma_tophat(power[0], pk, np.pi / (2 * ki))[0] - 0.5) < 2e-3
        # the displacement scale goes as 1/D exactly
        Dz = np.interp(Z, zg, D)
        np.testing.assert_allclose(k_dis * Dz, k_dis[0] * Dz[0], rtol=2e-3)
        # through the config: a list of spectra takes the smaller k_max (here: the same one, then a 2x amplitude)
        with np.load(path) as f:
            np.savez(Path(d) / "pk2.npz", k=f["k"], z=f["z"], pk=4 * f["pk"])
        ell = {"method": "kmax_nl", "criterion": "sigma_R", "z_mean": Z, "background": BG,
               "power": [{"file": str(path)}, {"file": str(Path(d) / "pk2.npz")}]}
        both = cuts.bin_kmax(ell, 4, "gc")
        np.testing.assert_allclose(both, cuts.linear_kmax(cuts.load_linear_power({"file": str(Path(d) / "pk2.npz")}),
                                                          Z))
        assert np.all(both < k_sig)


def test_kmax_nl_relative_file_and_validation():
    with tempfile.TemporaryDirectory() as d:
        _power_file(d)
        raw = _raw()
        raw["scale_cuts"]["pess"]["gc"] = {"method": "kmax_nl", "z_mean": Z, "background": BG,
                                           "power": {"file": "pk.npz"}}
        cfg = load_config(raw, base_dir=d)
        assert Path(cfg.scale_cuts["pess"]["gc"]["power"]["file"]).is_absolute()
        lo, hi = cuts.field_ranges(cfg.case_fields(cfg.case("pess")), 5000)
        assert np.all(np.diff(hi[:4]) > 0)
        raw["scale_cuts"]["pess"]["gc"].pop("power")
        try:
            load_config(raw, base_dir=d)
        except ConfigError as e:
            assert "power" in str(e)
        else:
            raise AssertionError("no error without power")


def test_cut_changes_only_invalidate_the_fisher():
    from bobby.forecast import _probe_stage
    assert _probe_stage({"gc": {"ell": {"kmax": 0.2}}}) == "fisher"
    assert _probe_stage({"gc": {"fsky": 0.3, "noise": {}}}) == "fisher"
    assert _probe_stage({"gc": {"ssc_tracer": "G"}}) == "ssc"
    assert _probe_stage({"gc": {"fields": "W1-W3"}}) == "derivatives"


def test_selection_logic():
    sc = SimpleNamespace(rows=[{"value": v, "chi2": c, "ratio": {"a": b, "b": b / 2}}
                               for v, c, b in ((0.1, 0.2, 0.05), (0.2, 0.7, 0.2), (0.3, 1.6, 0.4), (0.4, 0.5, 0.1))])
    first_fail = scalecuts.Scan.select.__get__(sc)
    assert first_fail({"chi2": 1.0})[0] == 0.2               # stops at the first failure (0.4 passing again is ignored)
    assert first_fail({"bias": 0.3})[0] == 0.2
    assert first_fail({"bias": 0.3, "params": ["b"]})[0] == 0.4
    assert first_fail({"chi2": 0.1})[0] is None
    assert scalecuts.parse_criterion("bias<=0.3:a,b") == {"bias": 0.3, "params": ["a", "b"]}
    assert scalecuts.parse_criterion("chi2 < 1") == {"chi2": 1.0}


def test_session_sets():
    from bobby.gui.session import Session
    s = Session(_raw(), base_dir="/tmp")
    s.shown_cases = ["own"]
    s.save_cuts("mine")
    assert s.case_cuts() == "mine" and s.cfg.scale_cuts["mine"]["gc"]["lmax"] == 1500
    s.set_probe("gc", ell={"method": "uniform", "lmin": 20, "lmax": 800})     # goes into the set
    assert s.cfg.scale_cuts["mine"]["gc"]["lmax"] == 800 and s.cfg.probes["gc"].spec["ell"]["lmax"] == 1500
    assert s.effective_probe("gc").spec["ell"]["lmax"] == 800
    s.set_probe("gc", fsky=0.3)                                                # other fields: the probe
    assert s.cfg.probes["gc"].spec["fsky"] == 0.3
    s.use_cuts(None)
    assert s.case_cuts() is None and s.effective_probe("gc").spec["ell"]["lmax"] == 1500
    s.use_cuts("mine")
    s.delete_cuts("mine")
    assert "mine" not in s.cfg.scale_cuts and s.case_cuts() is None
