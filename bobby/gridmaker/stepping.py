"""How each parameter is stepped: theta -> theta (1 + eps), and what is held fixed.

The rules, for every code:

==========  =====================================================  ==============
parameter   step                                                   sigma8
==========  =====================================================  ==============
sigma8      A_s (1 + eps)^2  (sigma8 ~ A_s^1/2)                    varied
H0          h (1 + eps) at fixed Omega_b, Omega_cdm                held fixed
Omegam      Omega_cdm + eps Omega_m at fixed Omega_b, Omega_nu, h  held fixed
            (Omega_m with or without the neutrinos: omegam_includes_nu)
Omegab      Omega_b (1 + eps), Omega_cdm - eps Omega_b (Omega_m)   held fixed
mnu         m_nu (1 + eps), Omega_cdm - eps Omega_nu (Omega_m)     held fixed
ns, tau     theta (1 + eps)                                        held fixed
w0, wa      theta (1 + eps)                                        held fixed
model       theta (1 + eps) (EFTCAMB / hi_class parameters)        held fixed *
nuisance    theta (1 + eps): AIA, epsIA, betaIA, CIA, logT_AGN,    not touched
            galaxy-bias coefficients b1.., magnification m1..
==========  =====================================================  ==============

"held fixed": A_s is rescaled by (sigma8_fid / sigma8)^2 after the step, with
sigma8 from a cheap linear run (``hold_sigma8: false`` in the spec turns this
off). * a model parameter can opt out with ``"hold_sigma8": false``.

``"basis": "camb"`` in the spec steps the code's own inputs instead (no sigma8
held anywhere; sigma8 of every point is recorded, so Bobby's
``reparam`` turns the Fisher matrix into Omegab, Omegam, sigma8 with a Jacobian):

==========  =====================================================  ==============
ombh2       Omega_b h^2 (1 + eps) (Omega_b (1 + eps), h fixed)     varied
omch2       Omega_cdm h^2 (1 + eps)                                varied
H0          h (1 + eps) at fixed Omega_b h^2, Omega_cdm h^2        varied
As          A_s (1 + eps)                                          varied
theta       100 theta_MC (1 + eps) at fixed omegas (cosmology       varied
            "theta_mc"; ombh2, omch2 then at fixed theta, H0 derived)
ns, tau,    theta (1 + eps)                                        varied
model, ...
==========  =====================================================  ==============

Bobby divides the derivative by theta (it fits theta (1 + eps)), so a
parameter with a zero fiducial cannot be stepped relatively: give it absolute steps
(spec ``absolute_steps: {"epsIA": [-0.03, ..., 0.03], "dz1": [...]}``: theta -> theta + delta;
Bobby's cl_grid / sn_grid then list it in ``absolute``). Photo-z shifts dz1.. (n_i(z) ->
n_i(z - dz_i) for the clustering and lensing windows of bin i) always take absolute steps.
"""
from __future__ import annotations

import copy

NU_MASS_OVER_OMEGA_H2 = 93.14          # m_nu [eV] / (Omega_nu h^2), as in the grid scripts
COSMO = ("sigma8", "H0", "Omegam", "Omegab", "mnu", "ns", "tau", "w0", "wa", "ombh2", "omch2", "As", "theta")
CAMB_BASIS = ("ombh2", "omch2", "As", "theta")   # only with "basis": "camb" ("theta": 100 theta_MC, with
                                                 # cosmology.theta_mc; H0 then derived)
STANDARD_BASIS = ("sigma8", "Omegam", "Omegab")   # not with "basis": "camb"
NUISANCE = ("AIA", "epsIA", "betaIA", "CIA", "logT_AGN")


def omega_nu(state) -> float:
    return state["mnu"] / NU_MASS_OVER_OMEGA_H2 / state["h"] ** 2


def omega_m(state) -> float:
    """Omega_m as the grid's parameter Omegam: with the massive neutrinos, or without them
    (``omegam_includes_nu: false``, the convention of the 10-bin grids)."""
    return state["Omega_b"] + state["Omega_cdm"] + (omega_nu(state) if state.get("omegam_includes_nu", True) else 0.0)


def kind(param: str, state: dict) -> str:
    """'cosmo', 'model', 'bias', 'mag', 'photoz' or 'nuisance'."""
    if param in COSMO:
        return "cosmo"
    if param in NUISANCE:
        return "nuisance"
    if param in state.get("model", {}):
        return "model"
    if param[0] in "bm" and param[1:].isdigit():
        return {"b": "bias", "m": "mag"}[param[0]]
    if param.startswith("dz") and param[2:].isdigit():   # photo-z shift of bin i: n_i(z) -> n_i(z - dz_i)
        return "photoz"
    if param.startswith("AIA") and param[3:].isdigit():  # IA amplitude of lensing bin i (x AIA), fiducial 1
        return "iabin"
    raise ValueError(f"unknown parameter {param!r}: not cosmological ({', '.join(COSMO)}), a nuisance "
                     f"({', '.join(NUISANCE)}, b1.., m1.., dz1.., AIA1..) or a model parameter of the spec")


def _shift(s: dict, param: str, k: str, delta: float):
    """theta -> theta + delta (absolute steps)."""
    if k == "model":
        s["model"][param]["value"] += delta
    elif k in ("bias", "mag"):
        s["bias_coeff" if k == "bias" else "mag_coeff"][int(param[1:]) - 1] += delta
    elif k == "photoz":
        s["dz"][param[2:]] = s["dz"].get(param[2:], 0.0) + delta
    elif k == "iabin":
        s.setdefault("ia_bins", {})[param[3:]] = s.get("ia_bins", {}).get(param[3:], 1.0) + delta
    elif k == "nuisance" or param in ("ns", "tau", "w0", "wa"):
        s[param] += delta
    else:
        raise ValueError(f"{param}: absolute steps only for nuisance, model, ns, tau, w0, wa parameters")


def value(param: str, state: dict) -> float:
    """The fiducial value Bobby sees (and divides the derivative by)."""
    if param == "sigma8":
        return state["sigma8"]
    if param == "H0":
        return 100 * state["h"]
    if param == "Omegam":
        return omega_m(state)
    if param == "Omegab":
        return state["Omega_b"]
    if param == "ombh2":
        return state["ombh2"] if "theta_mc" in state else state["Omega_b"] * state["h"] ** 2
    if param == "omch2":
        return state["omch2"] if "theta_mc" in state else state["Omega_cdm"] * state["h"] ** 2
    if param == "theta":
        return state["theta_mc"]
    k = kind(param, state)
    if k == "model":
        return state["model"][param]["value"]
    if k in ("bias", "mag"):
        return state["bias_coeff" if k == "bias" else "mag_coeff"][int(param[1:]) - 1]
    if k == "photoz":
        return state.get("dz", {}).get(param[2:], 0.0)
    if k == "iabin":
        return state.get("ia_bins", {}).get(param[3:], 1.0)
    return state[param]


def step(param: str, eps: float, fid: dict) -> tuple[dict, bool]:
    """(state at param (1 + eps), or param + eps for the spec's ``absolute_steps`` parameters; whether
    sigma8 is to be held at the fiducial)."""
    s = copy.deepcopy(fid)
    if param == "fiducial" or eps == 0:
        return s, False
    k = kind(param, s)
    if param in fid.get("absolute", ()):
        _shift(s, param, k, eps)
        hold = k == "model" and bool(s["model"][param].get("hold_sigma8", True)) and fid.get("hold_sigma8", True)
        return s, hold or (param in ("ns", "tau", "w0", "wa") and bool(fid.get("hold_sigma8", True)))
    if k == "photoz":
        raise ValueError(f"{param}: photo-z shifts have a zero fiducial, give them absolute_steps")
    if k == "iabin":                             # relative step of the bin's IA amplitude (fiducial 1)
        s.setdefault("ia_bins", {})[param[3:]] = s.get("ia_bins", {}).get(param[3:], 1.0) * (1 + eps)
        return s, False
    if fid.get("basis") == "camb" and "theta_mc" in fid:    # 100 theta_MC given: omegas and theta are the inputs
        if param in ("ombh2", "omch2"):
            s[param] *= 1 + eps                  # at fixed theta (H0 re-solved by the code)
        elif param == "theta":
            s["theta_mc"] *= 1 + eps             # at fixed omegas
        elif param == "H0":
            raise ValueError("H0 is derived when theta_mc is given: vary theta instead")
        elif k == "model":
            s["model"][param]["value"] *= 1 + eps
        elif k in ("bias", "mag"):
            key = "bias_coeff" if k == "bias" else "mag_coeff"
            s[key][int(param[1:]) - 1] *= 1 + eps
        else:
            s[param] *= 1 + eps
        return s, False
    if fid.get("basis") == "camb":               # the code's inputs; sigma8 never held
        if param == "ombh2":
            s["Omega_b"] *= 1 + eps
        elif param == "omch2":
            s["Omega_cdm"] *= 1 + eps
        elif param == "H0":
            s["h"] *= 1 + eps
            s["Omega_b"] /= (1 + eps) ** 2       # Omega_b h^2, Omega_cdm h^2 (and m_nu) fixed
            s["Omega_cdm"] /= (1 + eps) ** 2
        elif k == "model":
            s["model"][param]["value"] *= 1 + eps
        elif k in ("bias", "mag"):
            key = "bias_coeff" if k == "bias" else "mag_coeff"
            s[key][int(param[1:]) - 1] *= 1 + eps
        else:                                    # As, ns, tau, w0, wa, nuisances
            s[param] *= 1 + eps
        return s, False
    if param == "sigma8":
        s["As"] *= (1 + eps) ** 2
        return s, False
    if param == "H0":
        s["h"] *= 1 + eps                       # Omega_b, Omega_cdm fixed (physical densities x (1+eps)^2)
    elif param == "Omegam":
        s["Omega_cdm"] += eps * omega_m(fid)
    elif param == "Omegab":
        s["Omega_cdm"] -= eps * fid["Omega_b"]
        s["Omega_b"] *= 1 + eps
    elif param == "mnu":
        s["mnu"] *= 1 + eps
        s["Omega_cdm"] -= eps * omega_nu(fid)
    elif k == "model":
        s["model"][param]["value"] *= 1 + eps
        return s, bool(s["model"][param].get("hold_sigma8", True)) and fid.get("hold_sigma8", True)
    elif k in ("bias", "mag"):
        key = "bias_coeff" if k == "bias" else "mag_coeff"
        s[key][int(param[1:]) - 1] *= 1 + eps
        return s, False
    elif k == "nuisance":
        s[param] *= 1 + eps
        return s, False
    else:                                       # ns, tau, w0, wa
        s[param] *= 1 + eps
    return s, bool(fid.get("hold_sigma8", True))


def point_name(eps: float) -> str:
    """'fiducial', '_pl_eps_3p0E-03', '_mn_eps_1p8E-02' (the file names Bobby reads)."""
    if eps == 0:
        return "fiducial"
    s = format(abs(eps), ".1E").replace(".", "p").replace("+", "")
    return ("_pl_eps_" if eps > 0 else "_mn_eps_") + s
