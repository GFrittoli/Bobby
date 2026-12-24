"""Multipole cuts from a fixed k_max (Limber: lmax_i = floor(k_max chi_i - 1/2))."""
from types import SimpleNamespace

import numpy as np

from bobby import cuts

Z = [0.2 + 0.15 * i for i in range(6)]
BG = {"Omegam": 0.32, "H0": 67.0}


def _probe(ell):
    return SimpleNamespace(name="gc", fields=[f"W{i + 1}" for i in range(len(Z))], spec={"ell": ell})


def test_kmax_from_redshifts_and_cap():
    ell = {"method": "kmax", "kmax": 0.2, "lmin": 10, "z_mean": Z, "background": BG}
    got = cuts.probe_ranges(_probe(ell), 5000)
    chi_h = cuts.comoving_distance(Z, 0.32, 67.0) * 0.67
    assert [v for v in got.values()] == [(10, int(np.floor(0.2 * c - 0.5))) for c in chi_h]
    capped = cuts.probe_ranges(_probe({**ell, "lmax": 300}), 5000)
    assert max(v[1] for v in capped.values()) == 300


def test_kmax_with_given_distances():
    chi = [500.0 + 300 * i for i in range(len(Z))]
    got = cuts.probe_ranges(_probe({"method": "kmax", "kmax": 0.1, "chi_mean": chi}), 5000)
    assert [v[1] for v in got.values()] == [int(np.floor(0.1 * c - 0.5)) for c in chi]
