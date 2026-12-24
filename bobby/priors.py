"""Gaussian priors added to a Fisher matrix.

An independent Gaussian measurement of a quantity q(θ) with error σ adds, in
Fisher space (same approach as Euclid_Forecast_code/SSC_new/priors.py),

    F_prior = v vᵀ / σ²,     v_i = ∂q/∂θ_i  at the fiducial.

Priors are listed in the JSON, under "priors":

    {"name": "ns_Planck", "type": "gaussian", "parameter": "ns", "sigma": 0.0042}
        a prior on one parameter (v = 1 for that parameter);
    {"name": "omega_b_BBN", "type": "omega_b_h2", "sigma": 0.00038}
        the BBN prior on ω_b = Ω_b h², the one the Euclid overview paper uses
        (Mellier et al. 2024). It constrains a combination of Ω_b and h, so
        the block is rank 1 with off-diagonal terms:
        v = (h², 2 Ω_b h · dh/dH0) on (Ω_b, H0).

    {"name": "CMB_primary", "type": "fisher", "file": "cmb_fisher.npz",
     "matrix": "fisher", "params": "params"}
        a whole Fisher matrix from another forecast (e.g. CMB TT/TE/EE), matched
        by parameter name. Its parameters that this forecast does not vary are
        marginalised over first (invert, drop them, invert back); set
        "marginalise_missing": false to fix them instead (drop the rows).

Entries with "enabled": false are skipped. The prior matrix is saved apart
(``Fish_prior`` in outputs/<run>/fishers/<case>.npz), so Fish_Gauss and
Fish_tot stay prior-free; ``sigma_final`` includes it.
"""
from __future__ import annotations

import numpy as np

# names of Omega_b and of the Hubble parameter in the two conventions used here
_OMEGA_B = ("Omegab", "ob")
_HUBBLE = {"H0": 0.01, "h": 1.0}     # name -> dh/d(name)


def _pick(params, candidates):
    found = [p for p in candidates if p in params]
    if len(found) != 1:
        raise ValueError(f"expected exactly one of {candidates} among the parameters, found {found}")
    return found[0]


def gradient(prior: dict, params, fiducials: dict) -> dict:
    """∂q/∂θ of the prior's quantity q, as {parameter: derivative}."""
    kind = prior["type"]
    if kind == "gaussian":
        if prior["parameter"] not in params:
            raise ValueError(f"prior {prior['name']!r}: {prior['parameter']!r} is not a parameter")
        return {prior["parameter"]: 1.0}
    if kind == "omega_b_h2":
        ob_name = _pick(params, _OMEGA_B)
        h_name = _pick(params, tuple(_HUBBLE))
        dh = _HUBBLE[h_name]
        h = fiducials[h_name] * dh
        return {ob_name: h ** 2, h_name: 2.0 * fiducials[ob_name] * h * dh}
    raise ValueError(f"prior {prior.get('name')!r}: unknown type {kind!r} "
                     "(use 'gaussian', 'omega_b_h2' or 'fisher')")


def enabled_priors(prior_config: dict | None) -> list[dict]:
    if not prior_config:
        return []
    return [p for p in prior_config.get("list", []) if p.get("enabled", True)]


def external_fisher(prior: dict, params, resolve=lambda x: x) -> np.ndarray:
    """A Fisher matrix read from a file, reduced and reordered to ``params``."""
    with np.load(resolve(prior["file"]), allow_pickle=True) as d:
        F = np.asarray(d[prior.get("matrix", "fisher")], float)
        names = [str(x) for x in d[prior.get("params", "params")]]
    F = 0.5 * (F + F.T)
    missing = [i for i, n in enumerate(names) if n not in params]
    if missing:
        keep = [i for i, n in enumerate(names) if n in params]
        if prior.get("marginalise_missing", True):
            C = np.linalg.inv(F)
            F = np.linalg.inv(C[np.ix_(keep, keep)])
        else:
            F = F[np.ix_(keep, keep)]
        names = [names[i] for i in keep]
    out = np.zeros((len(params), len(params)))
    idx = [list(params).index(n) for n in names]
    out[np.ix_(idx, idx)] = F
    return 0.5 * (out + out.T)


def prior_block(prior_config: dict | None, params, fiducials: dict, resolve=lambda x: x) -> np.ndarray:
    """Sum of the enabled priors' Fisher blocks, in the order of ``params``."""
    params = list(params)
    block = np.zeros((len(params), len(params)))
    for prior in enabled_priors(prior_config):
        if prior["type"] == "fisher":
            block += external_fisher(prior, params, resolve)
            continue
        v = np.zeros(len(params))
        for name, g in gradient(prior, params, fiducials).items():
            v[params.index(name)] = g
        block += np.outer(v, v) / float(prior["sigma"]) ** 2
    return 0.5 * (block + block.T)


def describe(prior_config: dict | None) -> str:
    items = enabled_priors(prior_config)
    if not items:
        return "none"
    return ", ".join(f"{p['name']} (σ={p['sigma']})" if "sigma" in p else f"{p['name']} ({p['file']})"
                     for p in items)
