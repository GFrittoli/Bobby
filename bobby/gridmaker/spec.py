"""The grid spec: one JSON file that says everything a grid is made of.

    {
      "name": "my_grid",
      "output": "/path/to/grids/my_grid",                  # the grid folder Bobby reads
      "preset": "LCDM_SN10",                                   # presets/model_<name>.json (default LCDM_SN10)
      "survey": "euclid_analytic_10",                          # presets/survey_<name>.json (the default
                                                               # when galaxies are enabled without an n(z))
      "code": {"name": "eftcamb", "path": "/path/to/eftcamb", "python": null},
      "cosmology": {"H0": 67 | "theta_mc": 1.04137 (100 theta_MC, with omegab_h2, omegacdm_h2; H0 derived),
                    "Omegab": 0.05 | "omegab_h2": 0.0224,
                    "Omegacdm": 0.268565 | "Omegam": 0.32 | "omegacdm_h2": 0.12,
                    "ns": 0.96, "As": 2.12605e-9 | "sigma8": 0.8157, "tau": 0.058, "mnu": 0.06,
                    "w0": -1, "wa": 0},
      "model": {"settings": {...code keys, passed as they are...},
                "parameters": {"c0": {"key": "c", "value": -1e-5, "hold_sigma8": true}, ...}},
      "nonlinear": {"model": "mead2016" | "mead2020_feedback" | "takahashi" | "hmcode" | "none", "logT_AGN": 7.8},
      "cmb": {"enabled": true, "lmax": 3000},
      "galaxies": {"enabled": true, "nofz": "file.txt", "clustering_bins": "all", "lensing_bins": "all",
                   "taper": {...}, "bias": {...}, "magnification": {...}, "z_mean": [...], "lmax": 1500,
                   "ia_luminosity_file": "@data/ia/scaledmeanlum-E2Sa.dat",   # L/L*(z) of the eNLA (L/L*)^betaIA
                   "ia_luminosity": true,                    # false: L/L* = 1 (betaIA has no effect)
                   "ia_growth_fiducial": false},             # true: IA growth D(z) of the fiducial at every point
                                                             # (some EFTCAMB builds run in one process, as the 10-bin grids)
      "ia": {"AIA": 0.16, "epsIA": 1.66, "betaIA": 0.0},
      "ia_response": {"model": 0, "bracket": "none" | "formation" | "instantaneous", "mu_power": 1.0,
                      "zform": 5.0, "per_bin": false},     # eftcamb_SN only: IA_model,
                                                             # amplitude B(z) = mu_eff(z_r)^mu_power D(z_r)/a_r / [D/a](30)
                                                             # with z_r = max(z, zform) (formation) or z; per_bin: the
                                                             # IA of lensing bin i times AIA<i> (vary AIA1.., fiducial 1)
      "supernovae": {"enabled": true, "sample": {"survey": "des", "dir": "..."}},
      "vary": ["sigma8", "H0", ..., "b1", "m1", "AIA", "c0"],
      "epsilons": [-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03],
      "epsilons_per_parameter": {"cK": [...]},
      "absolute_steps": {"epsIA": [-0.03, ..., 0.03], "dz1": [-0.003, ..., 0.003]},   # theta + delta (zero
                                                               # fiducials; photo-z shifts dz1.. need them)
      "hold_sigma8": true,
      "basis": "standard" | "camb",                            # camb: vary ombh2, omch2, H0 (fixed omega's), As,
                                                               # ns, tau, ... with no sigma8 held (stepping.py)
      "omegam_includes_nu": true,                              # Omegam with the massive neutrinos
      "precision": {...code precision keys...},
      "source_terms": {...CAMB SourceTerms / CLASS number-count contributions...},
      "run": {"workers": "auto", "threads": "auto", "memory_per_worker_gb": "auto"}
    }

Paths starting with '@' are relative to the Bobby folder, other
relative paths to the spec file. Presets are merged first, the spec's own keys win.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from . import stepping

ROOT = Path(__file__).resolve().parents[2]
PRESETS = Path(__file__).resolve().parent / "presets"
EPSILONS = [-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03]
DEFAULT_MODEL = "LCDM_SN10"                    # the default setup: 10 analytic bins
DEFAULT_SURVEY = "euclid_analytic_10"
CODES = ("camb", "eftcamb", "class", "hi_class")
NONLINEAR = ("none", "mead", "mead2016", "mead2020", "mead2020_feedback", "takahashi", "halofit", "hmcode")
DEFAULTS = {
    "code": {"name": "camb", "path": None, "python": None},
    "cosmology": {"H0": 67.0, "Omegab": 0.05, "Omegacdm": 0.268565, "ns": 0.96, "As": 2.12605e-9, "tau": 0.058,
                  "mnu": 0.06},
    "model": {"settings": {}, "parameters": {}},
    "nonlinear": {"model": "mead2016"},
    "cmb": {"enabled": True, "lmax": 3000},
    "galaxies": {"enabled": False},
    "ia": {},
    "ia_response": {},
    "supernovae": {"enabled": False},
    "vary": ["sigma8", "H0", "Omegab", "Omegam", "ns"],
    "epsilons": EPSILONS,
    "epsilons_per_parameter": {},
    "absolute_steps": {},
    "hold_sigma8": True,
    "basis": "standard",
    "omegam_includes_nu": True,
    "precision": {},
    "source_terms": {},
    "run": {"workers": "auto", "threads": "auto", "memory_per_worker_gb": "auto"},
}


class SpecError(ValueError):
    pass


def presets(kind: str) -> dict:
    """{name: note} of the model or survey presets."""
    out = {}
    for f in sorted(PRESETS.glob(f"{kind}_*.json")):
        out[f.stem.split("_", 1)[1]] = json.loads(f.read_text()).get("_note", "")
    return out


def preset(kind: str, name: str) -> dict:
    f = PRESETS / f"{kind}_{name}.json"
    if not f.exists():
        raise SpecError(f"no {kind} preset {name!r}: {', '.join(presets(kind))}")
    return json.loads(f.read_text())


PAIRS = (("Omegam", "Omegacdm", "omegacdm_h2"), ("Omegab", "omegab_h2"), ("As", "sigma8"), ("H0", "h", "theta_mc"))


def merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    if "cosmology" in b and "cosmology" in out:          # a later layer's Omegam replaces Omegacdm, etc.
        for group in PAIRS:
            given = [k for k in group if k in b["cosmology"]]
            if given:
                for k in group:
                    if k not in given:
                        out["cosmology"].pop(k, None)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("parameters",):
            out[k] = merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class Spec:
    def __init__(self, source, base_dir=None):
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve()
            raw = json.loads(path.read_text())
            base_dir = base_dir or path.parent
        else:
            raw = copy.deepcopy(source)
        self.base_dir = Path(base_dir or Path.cwd()).resolve()
        full = copy.deepcopy(DEFAULTS)
        # defaults: the 10-bin setup (model LCDM_SN10; survey euclid_analytic_10 when galaxies
        # are asked for without an n(z))
        full = merge(full, preset("model", raw.get("preset") or DEFAULT_MODEL))
        survey = raw.get("survey")
        if survey is None and (raw.get("galaxies") or {}).get("enabled") and not raw["galaxies"].get("nofz"):
            survey = DEFAULT_SURVEY
        nuisance = []
        if survey:
            s = preset("survey", survey)
            nuisance = s.pop("vary_nuisance", [])
            full = merge(full, s)
            full["galaxies"]["enabled"] = True
        if "vary" not in raw:                            # the model's parameters and the survey's nuisances
            full["vary"] = list(dict.fromkeys(list(full["vary"]) + nuisance))
        full = merge(full, {k: v for k, v in raw.items() if not k.startswith("_")})
        full.pop("_note", None)
        full.pop("vary_nuisance", None)
        self.raw = raw
        self.d = full
        self.validate()

    # ------------------------------------------------------------------ paths
    def resolve(self, p) -> Path:
        p = str(p)
        if p.startswith("@"):
            return ROOT / p[1:].lstrip("/")
        q = Path(p).expanduser()
        return q if q.is_absolute() else (self.base_dir / q).resolve()

    @property
    def name(self) -> str:
        return self.d.get("name") or Path(self.d["output"]).name

    @property
    def output(self) -> Path:
        if not self.d.get("output"):
            raise SpecError("the spec needs an 'output' folder (the grid folder)")
        return self.resolve(self.d["output"])

    @property
    def code(self) -> str:
        return self.d["code"]["name"]

    # ------------------------------------------------------------------ fiducial
    def state(self) -> dict:
        """The fiducial point: h, Omega_b, Omega_cdm, mnu, As (or sigma8 to calibrate), ..."""
        c = self.d["cosmology"]
        h = c["H0"] / 100.0 if "H0" in c else c.get("h", 0.67)   # with theta_mc: provisional, set by the runner
        if "omegab_h2" in c:                             # physical densities, as in the CAMB grid scripts
            c = {**c, "Omegab": c["omegab_h2"] / h ** 2}
            if "omegacdm_h2" in c:
                c["Omegacdm"] = c["omegacdm_h2"] / h ** 2
        st = {"h": h, "Omega_b": c["Omegab"], "mnu": c.get("mnu", 0.0), "ns": c["ns"], "tau": c.get("tau", 0.058),
              "w0": c.get("w0", -1.0), "wa": c.get("wa", 0.0), "basis": self.d.get("basis", "standard"),
              "hold_sigma8": bool(self.d["hold_sigma8"]) and self.d.get("basis", "standard") != "camb",
              "omegam_includes_nu": bool(self.d.get("omegam_includes_nu", True))}
        onu = st["mnu"] / stepping.NU_MASS_OVER_OMEGA_H2 / h ** 2 if st["omegam_includes_nu"] else 0.0
        if "Omegacdm" in c:
            st["Omega_cdm"] = c["Omegacdm"]
        elif "Omegam" in c:
            st["Omega_cdm"] = c["Omegam"] - c["Omegab"] - onu
        else:
            raise SpecError("cosmology needs Omegacdm or Omegam")
        if c.get("theta_mc") is not None:               # 100 theta_MC given: H0 derived (runner sets h from the code)
            if "omegab_h2" not in c or "omegacdm_h2" not in c:
                raise SpecError("cosmology.theta_mc needs omegab_h2 and omegacdm_h2 (physical densities)")
            st["theta_mc"] = float(c["theta_mc"])
            st["ombh2"], st["omch2"] = float(c["omegab_h2"]), float(c["omegacdm_h2"])
            st["Omega_b"], st["Omega_cdm"] = st["ombh2"] / h ** 2, st["omch2"] / h ** 2   # provisional h
        st["As"] = c.get("As") or 2.1e-9                 # with sigma8 given, A_s is calibrated first
        st["sigma8_target"] = c.get("sigma8") if c.get("As") is None else None
        for k, v in self.d.get("ia", {}).items():
            st[k] = float(v)
        nl = self.d["nonlinear"]
        if "logT_AGN" in nl:
            st["logT_AGN"] = float(nl["logT_AGN"])
        g = self.d["galaxies"]
        # bias / magnification parameters b1.., m1..: the polynomial coefficients, or the per-bin values
        b, m = g.get("bias", {}), (g.get("magnification") or {})
        def params_of(block, poly_models):
            if block.get("model", poly_models[0]) in poly_models:
                return list(block.get("coeff") or [])
            return list(block.get("values") or [])       # per_bin (a preset's coeff, if merged in, is ignored)
        st["bias_coeff"] = params_of(b, ("polynomial",)) if g.get("enabled") else []
        st["mag_coeff"] = params_of(m, ("polynomial_bM", "polynomial_s")) if g.get("enabled") else []
        st["dz"] = {}                                    # photo-z shifts of the bins ("1": dz_1, ...): 0 at the fiducial
        st["absolute"] = sorted(self.d.get("absolute_steps", {}))
        st["settings"] = dict(self.d["model"].get("settings", {}))
        st["settings"].update(self.ia_response_settings())
        st["ia_per_bin"] = bool(self.d.get("ia_response", {}).get("per_bin", False))
        st["ia_bins"] = {}                               # per-bin IA amplitudes AIA1..: 1 at the fiducial
        st["model"] = copy.deepcopy(self.d["model"].get("parameters", {}))
        return st

    BRACKETS = {"none": 0, "formation": 1, "instantaneous": 2, 0: 0, 1: 1, 2: 2}

    def ia_response_settings(self) -> dict:
        """eftcamb_SN keys of the 'ia_response' block (IA_model, IA_bracket, IA_mu_power, IA_zform,
        IA_window_amplitude); {} when the block is absent, so older specs give the same jobs."""
        r = self.d.get("ia_response") or {}
        out = {}
        if "model" in r:
            out["IA_model"] = int(r["model"])
        if "bracket" in r:
            if r["bracket"] not in self.BRACKETS:
                raise SpecError("ia_response.bracket must be none, formation or instantaneous")
            out["IA_bracket"] = self.BRACKETS[r["bracket"]]
        if "mu_power" in r:
            out["IA_mu_power"] = float(r["mu_power"])
        if "zform" in r:
            out["IA_zform"] = float(r["zform"])
        if r.get("per_bin"):
            out["IA_window_amplitude"] = 1
        return out

    def epsilons(self, param: str) -> list[float]:
        """The steps of ``param``: relative eps (theta (1 + eps)), or absolute offsets for absolute_steps."""
        if param in self.d.get("absolute_steps", {}):
            eps = self.d["absolute_steps"][param]
        else:
            eps = self.d["epsilons_per_parameter"].get(param, self.d["epsilons"])
        return [float(e) for e in eps if float(e) != 0.0]

    def jobs(self) -> list[tuple[str, float]]:
        out = [("fiducial", 0.0)]
        for p in self.d["vary"]:
            out += [(p, e) for e in self.epsilons(p)]
        return out

    # ------------------------------------------------------------------ checks
    def validate(self):
        d = self.d
        if d["code"]["name"] not in CODES:
            raise SpecError(f"code.name must be one of {', '.join(CODES)}")
        if d["nonlinear"].get("model", "none") not in NONLINEAR and d["code"]["name"] in ("camb", "eftcamb"):
            raise SpecError(f"nonlinear.model must be one of {', '.join(NONLINEAR)}")
        if not d["cmb"].get("enabled") and not d["galaxies"].get("enabled") and not d["supernovae"].get("enabled"):
            raise SpecError("nothing to compute: enable cmb, galaxies or supernovae")
        st = self.state()
        problems = []
        basis = d.get("basis", "standard")
        if basis not in ("standard", "camb"):
            problems.append("basis must be 'standard' or 'camb'")
        wrong = [p for p in d["vary"] if p in (stepping.STANDARD_BASIS if basis == "camb" else stepping.CAMB_BASIS)]
        if "theta_mc" in st:
            if basis != "camb":
                problems.append("cosmology.theta_mc needs basis 'camb'")
            if "H0" in d["vary"]:
                problems.append("H0 is derived when cosmology.theta_mc is given: vary theta instead")
            if d["code"]["name"] not in ("camb", "eftcamb"):
                problems.append("theta_mc: CAMB/EFTCAMB only")
        elif "theta" in d["vary"]:
            problems.append("theta: give cosmology.theta_mc (100 theta_MC)")
        if wrong:
            problems.append(f"{', '.join(wrong)}: not a parameter of the {basis!r} basis (camb: ombh2, omch2, H0, "
                            "As, ns, tau, ...; standard: sigma8, Omegam, Omegab, H0, ns, tau, ...)")
        for p in d["vary"]:
            try:
                k = stepping.kind(p, st)
            except ValueError as e:
                problems.append(str(e))
                continue
            if k in ("bias", "mag"):
                n = len(st["bias_coeff" if k == "bias" else "mag_coeff"])
                if int(p[1:]) > n:
                    problems.append(f"{p}: the {'bias' if k == 'bias' else 'magnification'} model has {n} "
                                    "coefficients / bins")
                    continue
            if k == "nuisance" and p not in st:
                problems.append(f"{p}: not set (put it in 'ia' or nonlinear.logT_AGN)")
                continue
            if k == "photoz":
                nb = len(d["galaxies"]["nofz"]["edges"]) - 1 if isinstance(d["galaxies"].get("nofz"), dict) else None
                if nb is not None and not 1 <= int(p[2:]) <= nb:
                    problems.append(f"{p}: there are {nb} bins")
                if p not in d.get("absolute_steps", {}):
                    problems.append(f"{p}: photo-z shifts need absolute_steps (fiducial 0)")
                continue
            if p in d.get("absolute_steps", {}):
                if any(float(e) == 0 for e in d["absolute_steps"][p]) or not d["absolute_steps"][p]:
                    problems.append(f"{p}: absolute_steps must be non-zero offsets")
                continue
            if p != "sigma8" and stepping.value(p, {**st, "sigma8": 1.0}) == 0:
                problems.append(f"{p}: the fiducial is 0, and the grid steps theta (1 + eps); give it "
                                "absolute_steps (or use a small non-zero value)")
        r = d.get("ia_response") or {}
        if r:
            unknown = set(r) - {"model", "bracket", "mu_power", "zform", "per_bin"}
            if unknown:
                problems.append(f"ia_response: unknown keys {sorted(unknown)}")
            if d["code"]["name"] != "eftcamb":
                problems.append("ia_response: eftcamb (eftcamb_SN build) only")
            if r.get("bracket", "none") not in self.BRACKETS:
                problems.append("ia_response.bracket must be none, formation or instantaneous")
            if int(r.get("model", 0)) not in (0, 1, 2, 3):
                problems.append("ia_response.model must be 0, 1, 2 or 3")
            if self.BRACKETS.get(r.get("bracket", "none"), 0) and int(r.get("model", 0)) > 1:
                problems.append("ia_response.bracket applies to model 0 or 1 only")
            if int(r.get("model", 0)) > 1 and d["nonlinear"].get("model", "none") != "none":
                problems.append("ia_response.model 2/3 need nonlinear.model 'none' (linear sources)")
            if "zform" in r and not 0 < float(r["zform"]) <= 1000:
                problems.append("ia_response.zform must be in (0, 1000]")
        if any(stepping.kind(p, st) == "iabin" for p in d["vary"] if p[:3] == "AIA" and p[3:].isdigit()) \
                and not r.get("per_bin"):
            problems.append("AIA1..: set ia_response.per_bin true")
        if d["galaxies"].get("enabled") and not d["galaxies"].get("nofz"):
            problems.append("galaxies need an n(z) file (galaxies.nofz)")
        if d["code"]["name"] == "hi_class" and st.get("sigma8_target"):
            problems.append("hi_class needs A_s, not sigma8, as input (its sigma8 shooting breaks the Omega_smg "
                            "tuning)")
        if problems:
            raise SpecError("; ".join(problems))

    def lmax(self) -> int:
        lm = []
        if self.d["cmb"].get("enabled"):
            lm.append(int(self.d["cmb"].get("lmax", 3000)))
        if self.d["galaxies"].get("enabled"):
            lm.append(int(self.d["galaxies"].get("lmax", 1500)))
        return max(lm) if lm else 100

    def to_json(self) -> dict:
        return copy.deepcopy(self.d)
