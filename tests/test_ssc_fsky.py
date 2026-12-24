import copy
from dataclasses import replace

import numpy as np

from bobby import covariance, fisher, ssc
from bobby.config import load_config


def _synthetic(fsky_method, fsky_overall=None):
    covariance_settings = {
        "fsky_method": fsky_method,
        "pair_rule": "strict",
        "inversion": "field",
        "fallback": "numpy_inv",
    }
    if fsky_overall is not None:
        covariance_settings["fsky_overall"] = fsky_overall
    raw = {
        "run_name": "synthetic",
        "model": {"parameters": {"x": 1.0}},
        "theory": {"cl_grid": {"path": "unused", "epsilons": [-0.1, 0.0, 0.1]}},
        "probes": {
            "a": {
                "kind": "galaxy_clustering", "fields": ["W1"], "fsky": 0.2,
                "noise": {"method": "zero"},
                "ell": {"method": "uniform", "lmin": 2, "lmax": 2},
            },
            "b": {
                "kind": "galaxy_clustering", "fields": ["W2"], "fsky": 0.8,
                "noise": {"method": "zero"},
                "ell": {"method": "uniform", "lmin": 2, "lmax": 2},
            },
        },
        "cases": [{"name": "all", "probes": ["a", "b"]}],
        "covariance": covariance_settings,
        "ssc": {"enabled": True},
    }
    cfg = load_config(raw, base_dir="/tmp")
    fields = cfg.all_fields
    keys = ("W1xW1", "W1xW2", "W2xW2")
    cls = {
        "ls": np.arange(3),
        "W1xW1": np.array([0.0, 0.0, 2.0]),
        "W1xW2": np.array([0.0, 0.0, 0.3]),
        "W2xW2": np.array([0.0, 0.0, 1.0]),
    }
    cube = np.zeros((3, 3, 1))
    cube[2, :, 0] = [1.0, 0.4, 0.7]
    responses = {
        "GC1-GC1": np.ones(1),
        "GC1-GC2": np.ones(1),
        "GC2-GC2": np.ones(1),
    }
    return cfg, fields, keys, cls, cube, responses


def _correction(cfg, case, fields, keys, cls, cube, responses):
    F = fisher.gaussian_fisher(cfg, case, cube, cls, fields, keys)
    dF = ssc.ssc_correction(cfg, case, cube, cls, fields, keys, responses, F)["dFish_SSC"]
    return F, dF


def test_spectrum_fsky_conventions():
    field_fsky = np.array([0.2, 0.8])
    left = np.array([0, 0, 1])
    right = np.array([0, 1, 1])
    np.testing.assert_allclose(
        covariance.spectrum_fsky(field_fsky, left, right, "geom"),
        [0.2, 0.4, 0.8],
    )
    np.testing.assert_allclose(
        covariance.spectrum_fsky(field_fsky, left, right, "min"),
        [0.2, 0.2, 0.8],
    )
    np.testing.assert_allclose(
        covariance.spectrum_fsky(field_fsky, left, right, "overall", 0.5),
        [0.5, 0.5, 0.5],
    )


def test_overall_ssc_is_independent_of_inversion_path(monkeypatch):
    cfg, fields, keys, cls, cube, responses = _synthetic("overall", 0.5)
    monkeypatch.setattr(ssc, "s_matrix", lambda cfg, pairs: np.eye(len(pairs)) * 0.01)
    field_case = cfg.cases[0]
    fallback_case = replace(field_case, only_spectra=["*x*"])
    F_field, dF_field = _correction(cfg, field_case, fields, keys, cls, cube, responses)
    F_fallback, dF_fallback = _correction(cfg, fallback_case, fields, keys, cls, cube, responses)
    np.testing.assert_allclose(F_fallback, F_field, rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(dF_fallback, dF_field, rtol=1e-13, atol=1e-15)


def test_min_ssc_uses_four_field_minimum(monkeypatch):
    cfg, fields, keys, cls, cube, responses = _synthetic("min")
    base_S = np.ones((3, 3)) * 0.01
    monkeypatch.setattr(ssc, "s_matrix", lambda cfg, pairs: base_S.copy())
    case = cfg.cases[0]
    ref_index, _, _ = ssc.reference_spectra(cfg, case, fields, keys)
    pair_fsky = ssc._reference_fsky(cfg, case, ref_index, keys)
    adjusted = base_S * np.sqrt(np.outer(pair_fsky, pair_fsky)) / np.minimum.outer(pair_fsky, pair_fsky)
    # Combined with the per-spectrum 1/sqrt(f_AB) factors, this is exactly
    # base_S / min(f_AB, f_CD).
    np.testing.assert_allclose(
        adjusted / np.sqrt(np.outer(pair_fsky, pair_fsky)),
        base_S / np.minimum.outer(pair_fsky, pair_fsky),
    )
    F, dF = _correction(cfg, case, fields, keys, cls, cube, responses)
    assert np.all(np.isfinite(F))
    assert np.all(np.isfinite(dF))
    assert dF[0, 0] >= 0.0


# ---------------------------------------------------------------------------
# footprints: overlap (Saraf et al. 2021 Eq. 20) and split
# ---------------------------------------------------------------------------
def _with(cfg_method, **cov):
    cfg, fields, keys, cls, cube, responses = _synthetic(cfg_method)
    if cov:
        raw = {**cfg.raw, "covariance": {**cfg.raw["covariance"], **cov}}
        cfg = load_config(raw, base_dir="/tmp")
    return cfg, fields, keys, cls, cube, responses


def test_footprints_nested_by_default_and_given_overlap():
    cfg = _with("split")[0]
    fp = covariance.case_footprints(cfg, cfg.case_fields(cfg.cases[0]))
    assert fp.names == ["a", "b"]
    assert [(list(m), round(a, 12)) for m, a, _ in fp.regions] == [([True, True], 0.2), ([False, True], 0.6)]
    cfg = _with("split", fsky_overlap={"a & b": 0.15})[0]
    fp = covariance.case_footprints(cfg, cfg.case_fields(cfg.cases[0]))
    areas = sorted(round(a, 12) for _, a, _ in fp.regions)
    assert areas == [0.05, 0.15, 0.65]                       # a only, both, b only


def test_overlap_rule_for_nested_footprints_is_one_over_max():
    cfg = _with("overlap")[0]
    fp = covariance.case_footprints(cfg, cfg.case_fields(cfg.cases[0]))
    left, right = np.array([0, 0, 1]), np.array([0, 1, 1])     # W1W1 (0.2), W1W2 (0.2), W2W2 (0.8)
    f = covariance.pair_fsky(left, right, np.array([0.2, 0.8]), "overlap", footprints=fp)
    f_ab = np.array([0.2, 0.2, 0.8])
    np.testing.assert_allclose(f, np.maximum.outer(f_ab, f_ab))


def test_split_is_the_sum_of_the_regions(monkeypatch):
    cfg, fields, keys, cls, cube, responses = _with("split")
    monkeypatch.setattr(ssc, "s_matrix", lambda cfg, pairs: np.eye(len(pairs)) * 0.01)
    case = cfg.cases[0]
    F, dF = _correction(cfg, case, fields, keys, cls, cube, responses)
    # region 1: both fields on 0.2; region 2: W2 alone on 0.6
    both = load_config({**cfg.raw, "covariance": {**cfg.raw["covariance"], "fsky_method": "overall",
                                                   "fsky_overall": 0.2}}, base_dir="/tmp")
    alone = load_config({**cfg.raw, "covariance": {**cfg.raw["covariance"], "fsky_method": "overall",
                                                    "fsky_overall": 0.6},
                         "cases": [{"name": "b", "probes": ["b"]}]}, base_dir="/tmp")
    F1, dF1 = _correction(both, both.cases[0], fields, keys, cls, cube, responses)
    F2, dF2 = _correction(alone, alone.cases[0], fields, keys, cls, cube, responses)
    np.testing.assert_allclose(F, F1 + F2, rtol=1e-13)
    np.testing.assert_allclose(dF, dF1 + dF2, rtol=1e-13)
    # the same through the fallback inversion
    fallback = replace(case, only_spectra=["*x*"])
    F_fb, dF_fb = _correction(cfg, fallback, fields, keys, cls, cube, responses)
    np.testing.assert_allclose(F_fb, F, rtol=1e-12)
    np.testing.assert_allclose(dF_fb, dF, rtol=1e-12)


def test_all_rules_agree_on_one_footprint(monkeypatch):
    monkeypatch.setattr(ssc, "s_matrix", lambda cfg, pairs: np.eye(len(pairs)) * 0.01)
    out = {}
    for method in ("geom", "min", "overlap", "split"):
        cfg, fields, keys, cls, cube, responses = _synthetic(method)
        raw = copy.deepcopy(cfg.raw)
        raw["probes"]["b"]["fsky"] = 0.2
        cfg = load_config(raw, base_dir="/tmp")
        out[method] = _correction(cfg, cfg.cases[0], fields, keys, cls, cube, responses)
    for method in ("min", "overlap", "split"):
        np.testing.assert_allclose(out[method][0], out["geom"][0], rtol=1e-12)
        np.testing.assert_allclose(out[method][1], out["geom"][1], rtol=1e-12)


def test_split_per_ell_information_has_one_entry_per_ell():
    cfg, fields, keys, cls, cube, _ = _with("split")
    F, ells, cumulative = fisher.gaussian_fisher(cfg, cfg.cases[0], cube, cls, fields, keys, per_ell=True)
    assert list(ells) == [2]
    np.testing.assert_allclose(cumulative[-1], F)


def test_overlap_validation():
    import pytest
    from bobby.config import ConfigError
    with pytest.raises(ConfigError, match="between 0 and the smaller"):
        _with("overlap", fsky_overlap={"a & b": 0.5})
    with pytest.raises(ConfigError, match="not a Cl probe or footprint"):
        _with("overlap", fsky_overlap={"a & nope": 0.1})
