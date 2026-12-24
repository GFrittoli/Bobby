"""Read and check a forecast configuration (JSON).

Everything a forecast needs is in one JSON file; ``configs/TEMPLATE.json``
lists every option with its explanation. ``load_config(path)`` returns a
``Config``: the JSON as nested dicts, with

* relative paths resolved against the JSON's folder,
* field lists expanded (``"W1-W13"`` -> ``["W1", ..., "W13"]``),
* defaults filled in, every choice checked against the allowed values and
  every key checked against the known ones, so that a typo fails at once
  with a readable message (and a suggestion) instead of being ignored.

Keys starting with ``_`` (``"_note"``) are comments and are ignored.
"""
from __future__ import annotations

import copy
import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import linalg

# ---------------------------------------------------------------------------
# Allowed values of every option (also the reference for the README)
# ---------------------------------------------------------------------------
PROBE_KINDS = ("galaxy_clustering", "weak_lensing", "cmb", "supernovae")
ELL_METHODS = ("uniform", "per_field", "kmax", "kmax_nl")
K_UNITS = ("h/Mpc", "1/Mpc")
KMAX_CRITERIA = ("sigma_R", "displacement")
NOISE_METHODS = ("file", "shot", "shape", "white", "constant", "zero")
FSKY_METHODS = ("geom", "overall", "min", "overlap", "split")
PAIR_RULES = ("strict", "legacy")
COV_INVERSIONS = ("field",) + linalg.METHODS + tuple(linalg.ALIASES)
FISHER_INVERSIONS = linalg.METHODS + tuple(linalg.ALIASES)
DERIVATIVE_METHODS = ("polyfit", "finite_difference", "newton", "precomputed")
PARAMETER_DERIVATIVE_METHODS = DERIVATIVE_METHODS + ("points",)
TABLE_FORMATS = ("npz", "class")
COVARIANCE_SOURCES = ("gaussian", "shipped")
LENSING_CONVENTIONS = ("potential", "convergence", "deflection_angle", "none")
SN_SAMPLES = ("des", "pantheon", "custom")
SN_RESCALE_MODES = ("stat", "fisher", "statonly")
BIAS_TRUTH_METHODS = ("grid", "file", "tables", "forecast", "parameter_shift")
BIAS_METRICS = ("truth", "analysis")
EXPORT_FORMATS = ("cmbx",)
BIAS_SN_METHODS = ("dl_file", "parameter_shift")
PLOT_KINDS = ("triangle", "errors", "correlation", "spectra", "derivatives", "derivative_methods",
              "information", "covariance", "ssc", "bias", "sn_derivatives")

# known keys of every block (anything else is reported as a probable typo)
KNOWN = {
    "top": {"run_name", "output_dir", "model", "theory", "probes", "cases", "covariance",
            "derivatives", "fisher", "fisher_inversion", "ssc", "priors", "bias", "plots",
            "export", "compare_with", "description", "scale_cuts"},
    "model": {"parameters", "fisher_order", "fixed"},
    "theory": {"cl_grid", "cl_tables", "sn_grid"},
    "cl_grid": {"path", "epsilons", "lensing", "folders", "check_meta", "epsilons_per_parameter", "absolute"},
    "cl_tables": {"format", "file", "cl_file", "derivatives_file", "ells_file", "covariance_file",
                  "parameter_names", "rename", "keys", "fields"},
    "sn_grid": {"path", "epsilons", "files", "epsilons_per_parameter", "absolute"},
    "cl_probe": {"kind", "fields", "fsky", "footprint", "ell", "noise", "ssc_tracer", "shear_bias",
                 "shear_bias_names"},
    "sn_probe": {"kind", "sample", "rescale", "magnitude_offset", "analytic_H0", "null_parameters"},
    "ell": {"method", "lmin", "lmax", "kmax", "z_mean", "chi_mean", "background", "k_units", "criterion",
            "sigma_max", "c", "power"},
    "noise": {"method", "file", "block", "keys", "key", "key_pattern", "first_ell", "n_gal_arcmin2",
              "n_gal_arcmin2_per_bin", "sigma_e", "T_uK_arcmin", "P_uK_arcmin", "beam_fwhm_arcmin",
              "factor", "value"},
    "case": {"name", "probes", "exclude_crosses", "auto_only", "exclude_spectra", "only_spectra",
             "exclude_fields", "ell_cap", "spectrum_ell", "add_cases", "cuts"},
    "covariance": {"source", "fsky_method", "fsky_overall", "fsky_overlap", "pair_rule", "inversion", "fallback",
                   "precondition", "regularization", "digits", "cache", "cache_max_gb"},
    "derivatives": {"method", "polyfit_order", "stencil", "precomputed", "reuse_saved", "per_parameter"},
    "parameter_derivative": {"method", "polyfit_order", "stencil", "precomputed", "anchor", "points",
                             "filename"},
    "fisher": {"inversion", "precondition", "regularization", "digits", "rcond"},
    "ssc": {"enabled", "kernels_dir", "response_file", "pyssc_dir", "response_cleaning",
            "response_threshold", "pyssc_convention", "s_method", "s_file", "spaceborne_python",
            "spaceborne_main", "spaceborne_config", "spaceborne_nodes", "spaceborne_tol", "spaceborne_responses",
            "z_source"},
    "bias": {"enabled", "truth", "sn_truth", "covariance_from", "sigma_from", "cases", "include_ssc",
             "include_priors", "metrics", "fisher", "comparisons", "pair_snr"},
    "comparison": {"name", "theory", "fixed", "truth"},
    "export": {"format", "dir", "model", "names", "template", "fsky_per_probe"},
    "compare_with": {"dir", "format", "model", "names"},
    "plots": {"make", "parameters", "cases", "format", "dpi", "labels", "colors", "covariance_ell",
              "triangle_bias", "derivative_methods"},
}


class ConfigError(ValueError):
    """A problem in the JSON file."""


def _clean(value):
    """Drop the '_note'-style comment keys, recursively."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if not str(k).startswith("_")}
    if isinstance(value, list):
        return [_clean(v) for v in value]
    return value


def _known(where: str, block: dict, kind: str):
    unknown = [k for k in block if k not in KNOWN[kind]]
    if unknown:
        hints = []
        for k in unknown:
            close = difflib.get_close_matches(k, KNOWN[kind], n=1)
            hints.append(f"{k!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        raise ConfigError(f"{where}: unknown key(s) {', '.join(hints)}; known: {sorted(KNOWN[kind])}")


def expand_fields(spec) -> list[str]:
    """``["P", "W1-W13"]`` or ``"W1-W13"`` -> explicit list of field names."""
    items = [spec] if isinstance(spec, str) else list(spec)
    out = []
    for item in items:
        m = re.fullmatch(r"([A-Za-z]+)(\d+)-\1?(\d+)", str(item))
        if m:
            name, a, b = m.group(1), int(m.group(2)), int(m.group(3))
            if b < a:
                raise ConfigError(f"field range {item!r} goes backwards")
            out += [f"{name}{i}" for i in range(a, b + 1)]
        else:
            out.append(str(item))
    if len(out) != len(set(out)):
        raise ConfigError(f"duplicate field names in {spec!r}")
    return out


def _choice(section: str, key: str, value, allowed):
    if value not in allowed:
        raise ConfigError(f"{section}.{key} = {value!r}; allowed: {', '.join(map(repr, allowed))}")
    return value


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------
@dataclass
class Probe:
    """One observable: a set of fields (Cls) or a supernova sample."""
    name: str
    kind: str
    spec: dict                     # the JSON block, cleaned and with defaults
    fields: list[str] = field(default_factory=list)

    @property
    def is_cl(self) -> bool:
        return self.kind != "supernovae"


@dataclass
class Case:
    """One forecast: a combination of probes, and what to keep of their spectra."""
    name: str
    probes: list[str]
    exclude_crosses: list = field(default_factory=list)   # [(probe, probe)]: no cross-spectra between them
    auto_only: list = field(default_factory=list)         # probes whose fields are not crossed with each other
    exclude_spectra: list = field(default_factory=list)   # spectrum patterns to drop ("TxT", "W1x*")
    only_spectra: list = field(default_factory=list)      # if given, keep only matching spectra
    exclude_fields: list = field(default_factory=list)    # fields removed from the case altogether
    ell_cap: list | None = None                           # [lmin, lmax] applied to every field
    spectrum_ell: dict = field(default_factory=dict)      # pattern -> [lmin, lmax] for single spectra
    add_cases: list = field(default_factory=list)         # independent cases whose Fisher matrices are added
    cuts: str | None = None                               # named set of scale_cuts replacing probes' ell blocks

    @property
    def spectrum_level(self) -> bool:
        """True if the case selects single spectra (so 'field' inversion cannot be used)."""
        return bool(self.exclude_crosses or self.auto_only or self.exclude_spectra
                    or self.only_spectra or self.spectrum_ell)


@dataclass
class Config:
    raw: dict
    path: Path
    run_name: str
    output_dir: Path
    parameters: dict               # name -> fiducial, in derivative order
    fisher_order: list | None
    fixed: list
    theory: dict
    probes: dict                   # name -> Probe (JSON order)
    cases: list
    covariance: dict
    derivatives: dict
    fisher: dict
    ssc: dict
    priors: dict
    bias: dict
    plots: dict
    export: dict | None = None
    compare_with: dict | None = None
    scale_cuts: dict = field(default_factory=dict)  # name -> {probe: ell block}, chosen per case by Case.cuts

    def resolve(self, value) -> Path:
        p = Path(value).expanduser()
        return p if p.is_absolute() else (self.path.parent / p).resolve()

    @property
    def fisher_inversion(self) -> str:
        return self.fisher["inversion"]

    # ---- derived -----------------------------------------------------------
    @property
    def cl_probes(self) -> list[Probe]:
        return [p for p in self.probes.values() if p.is_cl]

    @property
    def sn_probes(self) -> list[Probe]:
        return [p for p in self.probes.values() if not p.is_cl]

    @property
    def all_fields(self) -> list[str]:
        """Every Cl field used anywhere, in order of first appearance."""
        seen = []
        for p in self.cl_probes:
            for f in p.fields:
                if f not in seen:
                    seen.append(f)
        return seen

    def case(self, name: str) -> Case:
        for c in self.cases:
            if c.name == name:
                return c
        raise KeyError(f"no case {name!r}; the cases are {[c.name for c in self.cases]}")

    def case_cl_probes(self, case: Case) -> bool:
        """True if the case has Cl probes of its own (not counting add_cases)."""
        return any(self.probes[p].is_cl for p in case.probes)

    def case_probe(self, case: Case, name: str) -> Probe:
        """The probe as the case uses it: with the ell block of the case's scale-cut set, if any."""
        probe = self.probes[name]
        ell = self.scale_cuts.get(case.cuts, {}).get(name) if case.cuts else None
        return probe if ell is None else Probe(probe.name, probe.kind, {**probe.spec, "ell": ell}, probe.fields)

    def case_fields(self, case: Case) -> list[tuple[str, Probe]]:
        """(field, probe) of the Cl probes of a case, in global field order (ell blocks from the
        case's scale-cut set, see ``scale_cuts``)."""
        owner = {}
        for name in case.probes:
            probe = self.case_probe(case, name)
            if not probe.is_cl:
                continue
            for f in probe.fields:
                if f in case.exclude_fields:
                    continue
                if f in owner:
                    raise ConfigError(f"case {case.name!r}: field {f} is in both "
                                      f"{owner[f].name!r} and {probe.name!r}")
                owner[f] = probe
        return [(f, owner[f]) for f in self.all_fields if f in owner]

    def nuisance_parameters(self) -> dict:
        """Parameters added by the probes: shear biases (fiducial 1) and SN offsets."""
        out = {}
        for p in self.probes.values():
            if p.kind == "weak_lensing" and p.spec["shear_bias"]:
                for i, _ in enumerate(p.fields, start=1):
                    out[p.spec["shear_bias_names"].format(i=i)] = 1.0
            if p.kind == "supernovae":
                out[p.spec["magnitude_offset"]["name"]] = float(p.spec["magnitude_offset"]["fiducial"])
        return out

    @property
    def all_parameters(self) -> list[str]:
        """Row/column order of the Fisher matrices (before fixing)."""
        names = list(self.parameters) + [n for n in self.nuisance_parameters() if n not in self.parameters]
        if self.fisher_order:
            if sorted(self.fisher_order) != sorted(names):
                missing = sorted(set(names) - set(self.fisher_order))
                extra = sorted(set(self.fisher_order) - set(names))
                raise ConfigError(f"model.fisher_order must list every parameter once; "
                                  f"missing {missing}, unknown {extra}")
            return list(self.fisher_order)
        return names

    @property
    def fiducials(self) -> dict:
        return {**self.nuisance_parameters(), **self.parameters}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def _probe_defaults(name: str, spec: dict) -> dict:
    kind = spec["kind"]
    s = copy.deepcopy(spec)
    where = f"probes.{name}"
    if kind in ("galaxy_clustering", "weak_lensing", "cmb"):
        _known(where, s, "cl_probe")
        for key in ("fields", "fsky"):
            if key not in s:
                raise ConfigError(f"{where}: {key!r} is required")
        s.setdefault("noise", {"method": "zero"})
        s.setdefault("ell", {"method": "uniform", "lmin": 2, "lmax": 10**9})
        _check_ell(f"{where}.ell", s["ell"])
        _known(f"{where}.noise", s["noise"], "noise")
        _choice(f"{where}.noise", "method", s["noise"]["method"], NOISE_METHODS)
        s.setdefault("ssc_tracer", {"galaxy_clustering": "G", "weak_lensing": "L", "cmb": None}[kind])
        if kind == "weak_lensing":
            s.setdefault("shear_bias", False)
            s.setdefault("shear_bias_names", "shear_bias_{i}")
        elif "shear_bias" in s:
            raise ConfigError(f"{where}: shear_bias is for weak_lensing probes")
    else:
        _known(where, s, "sn_probe")
        if "sample" not in s:
            raise ConfigError(f"{where}: 'sample' is required")
        _choice(f"{where}.sample", "survey", s["sample"].get("survey"), SN_SAMPLES)
        s.setdefault("rescale", None)
        if s["rescale"]:
            s["rescale"].setdefault("mode", "stat")
            s["rescale"].setdefault("sys_factor", 1.0)
            _choice(f"{where}.rescale", "mode", s["rescale"]["mode"], SN_RESCALE_MODES)
        s.setdefault("magnitude_offset", {"name": "M", "fiducial": -19.3})
        s.setdefault("analytic_H0", True)
        s.setdefault("null_parameters", [])
    return s


def _check_ell(where: str, ell: dict):
    """An ``ell`` block (of a probe or of a scale-cut set): known keys and what each method needs."""
    if not isinstance(ell, dict) or "method" not in ell:
        raise ConfigError(f"{where}: give an ell block with a 'method' ({', '.join(ELL_METHODS)})")
    _known(where, ell, "ell")
    _choice(where, "method", ell["method"], ELL_METHODS)
    m = ell["method"]
    if m in ("kmax", "kmax_nl"):
        _choice(where, "k_units", ell.get("k_units", "h/Mpc"), K_UNITS)
        if "chi_mean" not in ell and not ("z_mean" in ell and "background" in ell):
            raise ConfigError(f"{where}: {m} needs chi_mean [Mpc/h] or z_mean + background (Omegam, H0)")
        if ell.get("k_units") == "1/Mpc" and "H0" not in (ell.get("background") or {}):
            raise ConfigError(f"{where}: k_units '1/Mpc' needs background.H0 (for h)")
    if m == "kmax" and "kmax" not in ell:
        raise ConfigError(f"{where}: kmax needs 'kmax'")
    if m == "kmax_nl":
        _choice(where, "criterion", ell.get("criterion", "sigma_R"), KMAX_CRITERIA)
        if "z_mean" not in ell:
            raise ConfigError(f"{where}: kmax_nl needs z_mean (the linear P(k) is taken at each bin's mean z)")
        powers = ell.get("power")
        powers = powers if isinstance(powers, list) else [powers]
        for p in powers:
            if not isinstance(p, dict) or len({"file", "grid", "camb", "class"} & set(p)) != 1:
                raise ConfigError(f"{where}: kmax_nl needs power = {{'file': ...}}, {{'grid': ...}}, "
                                  f"{{'camb': {{params}}}} or {{'class': {{params}}}} (or a list of them: the "
                                  f"smallest k_max is used)")


def _resolve_power(ell: dict, base: Path):
    """Make the linear-power files of a kmax_nl block absolute (relative to the JSON)."""
    if ell.get("method") != "kmax_nl":
        return
    powers = ell["power"] if isinstance(ell["power"], list) else [ell["power"]]
    for p in powers:
        for key in ("file", "grid"):
            if key in p and not Path(str(p[key])).expanduser().is_absolute():
                p[key] = str((base / Path(str(p[key])).expanduser()).resolve())


def _scale_cuts(sets, probes) -> dict:
    """``scale_cuts``: {set name: {probe: ell block}}; a case picks one with ``cuts``."""
    if not sets:
        return {}
    if not isinstance(sets, dict):
        raise ConfigError("scale_cuts: give {set name: {probe: ell block}}")
    out = {}
    for name, blocks in sets.items():
        if name.startswith("_"):
            continue
        if not isinstance(blocks, dict):
            raise ConfigError(f"scale_cuts.{name}: give {{probe: ell block}}")
        out[name] = {}
        for probe, ell in blocks.items():
            if probe.startswith("_"):
                continue
            if probe not in probes or not probes[probe].is_cl:
                raise ConfigError(f"scale_cuts.{name}: {probe!r} is not a Cl probe ({sorted(probes)})")
            ell = copy.deepcopy(ell)
            _check_ell(f"scale_cuts.{name}.{probe}", ell)
            out[name][probe] = ell
    return out


def _case(c_spec: dict, probes: dict, scale_cuts: dict | None = None) -> Case:
    name = c_spec.get("name")
    where = f"case {name!r}"
    _known(where, c_spec, "case")
    names = c_spec.get("probes") or []
    unknown = [p for p in names if p not in probes]
    if unknown or not (names or c_spec.get("add_cases")):
        raise ConfigError(f"{where}: unknown or missing probes {unknown}")
    excl = [tuple(x) for x in c_spec.get("exclude_crosses", [])]
    for a, b in excl:
        if a not in names or b not in names:
            raise ConfigError(f"{where}: exclude_crosses {a, b} must name probes of the case")
    auto = list(c_spec.get("auto_only", []))
    if any(a not in names for a in auto):
        raise ConfigError(f"{where}: auto_only must name probes of the case")
    fields = {f for p in names for f in probes[p].fields}
    ex_fields = expand_fields(c_spec.get("exclude_fields", [])) if c_spec.get("exclude_fields") else []
    bad = [f for f in ex_fields if f not in fields]
    if bad:
        raise ConfigError(f"{where}: exclude_fields {bad} are not fields of its probes")
    cap = c_spec.get("ell_cap")
    if cap is not None and (len(cap) != 2 or int(cap[0]) > int(cap[1])):
        raise ConfigError(f"{where}: ell_cap must be [lmin, lmax]")
    sp_ell = dict(c_spec.get("spectrum_ell", {}))
    for pat, rng in sp_ell.items():
        if not (isinstance(rng, (list, tuple)) and len(rng) == 2):
            raise ConfigError(f"{where}: spectrum_ell[{pat!r}] must be [lmin, lmax] (null keeps the default)")
    cuts = c_spec.get("cuts")
    if cuts is not None and cuts not in (scale_cuts or {}):
        raise ConfigError(f"{where}: cuts {cuts!r} is not a set of scale_cuts ({sorted(scale_cuts or {})})")
    for key in ("exclude_spectra", "only_spectra"):
        for pat in c_spec.get(key, []):
            if "x" not in pat:
                raise ConfigError(f"{where}: {key} entries look like 'TxE', 'W1xW3' or 'W1x*'; got {pat!r}")
    return Case(name, list(names), excl, auto, list(c_spec.get("exclude_spectra", [])),
                list(c_spec.get("only_spectra", [])), ex_fields,
                [int(cap[0]), int(cap[1])] if cap is not None else None, sp_ell,
                list(c_spec.get("add_cases", [])), cuts)


def merge(base: dict, overrides: dict) -> dict:
    """Deep merge: dictionaries are merged key by key, anything else is replaced."""
    out = copy.deepcopy(base)
    for k, v in (overrides or {}).items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def dotted(assignments) -> dict:
    """["covariance.inversion=SFX_method", "plots.make=[\"errors\"]"] -> nested overrides.
    Values are read as JSON when possible (numbers, lists, true/false/null), else as text."""
    out = {}
    for item in assignments or []:
        if "=" not in item:
            raise ConfigError(f"--set {item!r}: use section.key=value")
        key, value = item.split("=", 1)
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            pass
        node = out
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value
    return out


def _check_overlaps(overlaps, probes):
    """covariance.fsky_overlap: {"<probe or footprint> & <probe or footprint>": sky fraction}."""
    area = {}
    for p in probes.values():
        if p.is_cl:
            name = p.spec.get("footprint") or p.name
            if name in area and abs(area[name] - float(p.spec["fsky"])) > 1e-12:
                raise ConfigError(f"footprint {name!r}: its probes have different f_sky")
            area[name] = float(p.spec["fsky"])
    if not overlaps:
        return
    if not isinstance(overlaps, dict):
        raise ConfigError('covariance.fsky_overlap: give {"<probe or footprint> & <probe or footprint>": f}')
    for key, value in overlaps.items():
        parts = [x.strip() for x in str(key).split("&")]
        if len(parts) != 2:
            raise ConfigError(f"covariance.fsky_overlap: {key!r} should name two footprints joined by '&'")
        names = [(probes[x].spec.get("footprint") or x) if x in probes else x for x in parts]
        bad = [x for x in names if x not in area]
        if bad:
            raise ConfigError(f"covariance.fsky_overlap: {bad} is not a Cl probe or footprint ({sorted(area)})")
        if not 0 <= float(value) <= min(area[x] for x in names) + 1e-12:
            raise ConfigError(f"covariance.fsky_overlap: {key!r} = {value} must lie between 0 and the "
                              f"smaller f_sky ({min(area[x] for x in names)})")


def load_config(source, overrides: dict | None = None, base_dir=None) -> Config:
    """Read a JSON file (or take a dict), apply ``overrides`` (nested dict) and check it all.

    Relative paths are resolved against the JSON's folder (``base_dir`` for a dict).
    """
    if isinstance(source, dict):
        raw = copy.deepcopy(source)
        path = Path(base_dir or Path.cwd()).expanduser().resolve() / "<in-memory>.json"
    else:
        path = Path(source).expanduser().resolve()
        try:
            raw = json.loads(path.read_text())
        except json.JSONDecodeError as e:
            raise ConfigError(f"{path}: not valid JSON ({e})") from None
    raw = merge(raw, overrides)
    c = _clean(raw)
    _known(path.name, c, "top")
    for key in ("run_name", "model", "probes", "cases"):
        if key not in c:
            raise ConfigError(f"{path.name}: missing top-level key {key!r}")

    model = c["model"]
    _known("model", model, "model")
    if not model.get("parameters"):
        raise ConfigError("model.parameters: give the varied parameters and their fiducial values")
    parameters = dict(model["parameters"])          # null values: read from the theory (below)

    probes = {}
    for name, spec in c["probes"].items():
        _choice(f"probes.{name}", "kind", spec.get("kind"), PROBE_KINDS)
        s = _probe_defaults(name, spec)
        fields = expand_fields(s["fields"]) if s["kind"] != "supernovae" else []
        if s["kind"] == "cmb":
            bad = [f for f in fields if f not in ("T", "E", "P")]
            if bad:
                raise ConfigError(f"probe {name!r}: CMB fields are T, E, P; got {bad}")
        probes[name] = Probe(name, s["kind"], s, fields)

    scale_cuts = _scale_cuts(c.get("scale_cuts"), probes)
    for p in probes.values():
        if p.is_cl:
            _resolve_power(p.spec["ell"], path.parent)
    for blocks in scale_cuts.values():
        for ell in blocks.values():
            _resolve_power(ell, path.parent)
    cases = [_case(cs, probes, scale_cuts) for cs in c["cases"]]
    if len({x.name for x in cases}) != len(cases):
        raise ConfigError("case names must be unique")
    order = [x.name for x in cases]
    for x in cases:
        bad = [n for n in x.add_cases if n not in order or order.index(n) >= order.index(x.name)]
        if bad:
            raise ConfigError(f"case {x.name!r}: add_cases {bad} must name cases listed before it")

    cov = {"source": "gaussian", "fsky_method": "geom", "pair_rule": "strict", "inversion": "field",
           "fallback": "numpy_inv", "precondition": "auto", "regularization": 0.0, "digits": 50,
           "cache": "auto", "cache_max_gb": 2.0, **c.get("covariance", {})}
    _known("covariance", cov, "covariance")
    _choice("covariance", "source", cov["source"], COVARIANCE_SOURCES)
    _choice("covariance", "fsky_method", cov["fsky_method"], FSKY_METHODS)
    _choice("covariance", "pair_rule", cov["pair_rule"], PAIR_RULES)
    _choice("covariance", "inversion", cov["inversion"], COV_INVERSIONS)
    _choice("covariance", "fallback", cov["fallback"], FISHER_INVERSIONS)
    if cov["fsky_method"] == "overall" and "fsky_overall" not in cov:
        raise ConfigError("covariance.fsky_overall is required with fsky_method 'overall'")
    _check_overlaps(cov.get("fsky_overlap"), probes)

    der = {"method": "polyfit", "polyfit_order": 2, "stencil": "all", "precomputed": None,
           "reuse_saved": True, "per_parameter": {}, **c.get("derivatives", {})}
    _known("derivatives", der, "derivatives")
    _choice("derivatives", "method", der["method"], DERIVATIVE_METHODS)
    if der["method"] == "precomputed" and not der["precomputed"]:
        raise ConfigError("derivatives.precomputed: give the .npz file of the derivatives")
    for name, spec in der["per_parameter"].items():
        where = f"derivatives.per_parameter.{name}"
        _known(where, spec, "parameter_derivative")
        method = spec.get("method", der["method"])
        _choice(where, "method", method, PARAMETER_DERIVATIVE_METHODS)
        if method == "precomputed" and not spec.get("precomputed"):
            raise ConfigError(f"{where}: give the .npz file of the derivative ('precomputed')")
        if method == "points" and not (spec.get("anchor") and spec.get("points")):
            raise ConfigError(f"{where}: method 'points' needs 'anchor' (folder of the fiducial) and "
                              "'points' ([{\"delta\": ..., \"dir\": ...}, ...])")

    fisher_block = c.get("fisher", {})
    if "fisher_inversion" in c:                     # short form, kept for old configs
        fisher_block = {"inversion": c["fisher_inversion"], **fisher_block}
    fis = _fisher_block("fisher", fisher_block)

    theory = c.get("theory", {})
    _known("theory", theory, "theory")
    if any(p.is_cl for p in probes.values()):
        if ("cl_grid" in theory) == ("cl_tables" in theory):
            raise ConfigError("give exactly one of theory.cl_grid (a grid of spectra, derivatives fitted "
                              "here) or theory.cl_tables (spectra and derivatives already computed)")
    if "cl_grid" in theory:
        _known("theory.cl_grid", theory["cl_grid"], "cl_grid")
        theory["cl_grid"].setdefault("lensing", "potential")
        theory["cl_grid"].setdefault("folders", {})
        theory["cl_grid"].setdefault("check_meta", True)
        _choice("theory.cl_grid", "lensing", theory["cl_grid"]["lensing"], LENSING_CONVENTIONS)
    if "cl_tables" in theory:
        _known("theory.cl_tables", theory["cl_tables"], "cl_tables")
        theory["cl_tables"].setdefault("format", "npz")
        _choice("theory.cl_tables", "format", theory["cl_tables"]["format"], TABLE_FORMATS)
        if der["method"] != "polyfit" or der["per_parameter"]:
            raise ConfigError("theory.cl_tables already holds the derivatives: leave the derivatives block "
                              "at its defaults")
    if cov["source"] == "shipped" and "cl_tables" not in theory:
        raise ConfigError("covariance.source 'shipped' reads the covariance of theory.cl_tables "
                          "(covariance / covariance_file)")
    if any(not p.is_cl for p in probes.values()) and "sn_grid" not in theory:
        raise ConfigError("theory.sn_grid is required when there are supernova probes")
    if "sn_grid" in theory:
        _known("theory.sn_grid", theory["sn_grid"], "sn_grid")

    ssc = {"enabled": False, **c.get("ssc", {})}
    _known("ssc", ssc, "ssc")
    if ssc["enabled"] and cov["source"] == "shipped":
        raise ConfigError("ssc cannot be combined with covariance.source 'shipped'")

    bias = {"enabled": False, "truth": None, "sn_truth": None, "covariance_from": "truth",
            "sigma_from": "bias_fisher", "cases": None, "include_ssc": True, "include_priors": True,
            "metrics": None, "fisher": None, "comparisons": [], "pair_snr": True,
            **c.get("bias", {})}
    _known("bias", bias, "bias")
    if bias["enabled"]:
        if not bias["truth"] and not bias["sn_truth"]:
            raise ConfigError("bias.enabled: give bias.truth (Cls) and/or bias.sn_truth (supernovae)")
        if bias["truth"]:
            _choice("bias.truth", "method", bias["truth"].get("method"), BIAS_TRUTH_METHODS)
        if bias["sn_truth"]:
            _choice("bias.sn_truth", "method", bias["sn_truth"].get("method"), BIAS_SN_METHODS)
        _choice("bias", "covariance_from", bias["covariance_from"], ("truth", "analysis"))
        _choice("bias", "sigma_from", bias["sigma_from"], ("bias_fisher", "analysis"))
        bias["metrics"] = list(bias["metrics"] or [bias["covariance_from"]])
        for m in bias["metrics"]:
            _choice("bias", "metrics", m, BIAS_METRICS)
        if bias["covariance_from"] not in bias["metrics"]:
            raise ConfigError("bias.metrics must include bias.covariance_from (the main result)")
        if bias["fisher"] is not None:
            bias["fisher"] = _fisher_block("bias.fisher", {**fis, **bias["fisher"]})
        names_seen = set()
        for comp in bias["comparisons"]:
            _known("bias.comparisons", comp, "comparison")
            if not comp.get("name") or comp["name"] in names_seen:
                raise ConfigError("bias.comparisons: every comparison needs a unique 'name'")
            names_seen.add(comp["name"])
            if "theory" not in comp:
                raise ConfigError(f"bias.comparisons[{comp['name']!r}]: give the analysis model's 'theory'")
            if comp.get("truth"):
                _choice(f"bias.comparisons[{comp['name']!r}].truth", "method", comp["truth"].get("method"),
                        BIAS_TRUTH_METHODS)

    export = c.get("export")
    if export:
        export = {"format": "cmbx", "names": None, "template": None, "fsky_per_probe": None, **export}
        _known("export", export, "export")
        _choice("export", "format", export["format"], EXPORT_FORMATS)
        for key in ("dir", "model"):
            if not export.get(key):
                raise ConfigError(f"export.{key} is required")
    compare = c.get("compare_with")
    if compare:
        compare = {"format": "bobby", "model": None, "names": None, **compare}
        _known("compare_with", compare, "compare_with")
        _choice("compare_with", "format", compare["format"], ("bobby",) + EXPORT_FORMATS)
        if not compare.get("dir"):
            raise ConfigError("compare_with.dir is required")

    plots = {"make": [], "parameters": None, "cases": None, "format": "pdf", "dpi": 200,
             "labels": {}, "colors": {}, "covariance_ell": 100, "triangle_bias": True,
             "derivative_methods": None, **c.get("plots", {})}
    _known("plots", plots, "plots")
    for kind in plots["make"]:
        _choice("plots", "make", kind, PLOT_KINDS)

    cfg = Config(raw=raw, path=path, run_name=c["run_name"], output_dir=Path(),
                 parameters=parameters, fisher_order=model.get("fisher_order"),
                 fixed=list(model.get("fixed", [])), theory=theory, probes=probes, cases=cases,
                 covariance=cov, derivatives=der, fisher=fis, ssc=ssc,
                 priors=c.get("priors", {}), bias=bias, plots=plots, export=export, compare_with=compare,
                 scale_cuts=scale_cuts)
    cfg.output_dir = cfg.resolve(c.get("output_dir", f"outputs/{cfg.run_name}"))
    _fill_fiducials(cfg)
    unknown_pp = [p for p in der["per_parameter"] if p not in parameters]
    if unknown_pp:
        raise ConfigError(f"derivatives.per_parameter names unknown parameters {unknown_pp}")
    _ = cfg.all_parameters            # checks fisher_order
    bad_fixed = [p for p in cfg.fixed if p not in cfg.all_parameters]
    if bad_fixed:
        raise ConfigError(f"model.fixed names unknown parameters {bad_fixed}")
    names = [x.name for x in cases]
    for section, listed in (("bias", bias.get("cases")), ("plots", plots.get("cases"))):
        unknown = [n for n in listed or [] if n not in names]
        if unknown:
            raise ConfigError(f"{section}.cases names unknown cases {unknown}; the cases are {names}")
    return cfg


def _fisher_block(where: str, block: dict) -> dict:
    out = {"inversion": "solve", "precondition": "auto", "regularization": 0.0, "digits": 50,
           "rcond": None, **block}
    _known(where, out, "fisher")
    _choice(where, "inversion", out["inversion"], FISHER_INVERSIONS)
    return out


def _fill_fiducials(cfg: Config) -> None:
    """Fiducials given as null are read from the theory: the grid's grid_meta.json
    (theory.cl_grid) or the 'fiducials' of the tables (theory.cl_tables)."""
    missing = [p for p, v in cfg.parameters.items() if v is None]
    if missing:
        from . import grids, tables
        found = {}
        if "cl_grid" in cfg.theory:
            found = grids.meta_fiducials(cfg.resolve(cfg.theory["cl_grid"]["path"]))
        elif "cl_tables" in cfg.theory:
            found = tables.table_fiducials(cfg, cfg.theory["cl_tables"])
        still = [p for p in missing if p not in found]
        if still:
            raise ConfigError(f"model.parameters: no fiducial given or found in the theory for {still}")
        for p in missing:
            cfg.parameters[p] = found[p]
    try:
        cfg.parameters = {k: float(v) for k, v in cfg.parameters.items()}
    except (TypeError, ValueError) as e:
        raise ConfigError(f"model.parameters: fiducials must be numbers or null ({e})") from None


PATH_KEYS = {"path", "file", "cl_file", "derivatives_file", "ells_file", "covariance_file", "kernels_dir",
             "response_file", "pyssc_dir", "s_file", "spaceborne_config", "spaceborne_main", "precomputed",
             "filename", "template", "output_dir", "dir"}


def absolute_paths(raw: dict, base_dir) -> dict:
    """A copy of a config whose relative paths (resolved against ``base_dir``, the JSON's folder) are
    absolute, so the file can be saved anywhere. Output folders are made absolute too; other values
    are made absolute only when they name something that exists ("@data/..." and plain names stay)."""
    base = Path(base_dir).expanduser().resolve()

    def fix(key, value):
        if isinstance(value, dict):
            return {k: fix(k, v) for k, v in value.items()}
        if isinstance(value, list):
            return [fix(key, v) for v in value]
        if key in PATH_KEYS and isinstance(value, str) and value and not value.startswith("@"):
            p = Path(value).expanduser()
            if not p.is_absolute() and (key in ("output_dir", "dir") or (base / p).exists()):
                return str((base / p).resolve())
        return value
    return fix(None, copy.deepcopy(raw))


def resolved(cfg: Config) -> dict:
    """The configuration as it is used (defaults filled in), for the output folder."""
    return {
        "run_name": cfg.run_name, "config_file": str(cfg.path),
        "parameters": cfg.parameters, "all_parameters": cfg.all_parameters, "fixed": cfg.fixed,
        "theory": cfg.theory,
        "probes": {n: {"kind": p.kind, "fields": p.fields, **{k: v for k, v in p.spec.items() if k != "fields"}}
                   for n, p in cfg.probes.items()},
        "cases": [c.__dict__ for c in cfg.cases],
        "covariance": cfg.covariance, "derivatives": cfg.derivatives, "fisher": cfg.fisher,
        "ssc": cfg.ssc, "priors": cfg.priors, "bias": cfg.bias, "plots": cfg.plots,
        "export": cfg.export, "compare_with": cfg.compare_with,
    }
