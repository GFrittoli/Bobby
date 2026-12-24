"""A forecast, stage by stage.

    from bobby import Forecast

    fc = Forecast("configs/my_forecast.json")
    fc.describe()             # what the JSON asks for, in words
    fc.derivatives()          # 1. fiducial spectra and derivatives (saved, reused)
    fc.covariance("3x2pt")    # 2. the Gaussian covariance of a case (to look at / save)
    fc.fisher()               # 3. Gaussian Fisher matrices: Cl part + SN part
    fc.ssc()                  # 4. super-sample covariance correction
    fc.priors()               # 5. prior Fisher matrix
    fc.errors()               # 6. total Fisher, marginalised errors -> outputs/<run>/
    fc.export()               #    products in another format / comparison with references
    fc.bias()                 # 7. Fisher bias against a 'truth' model (+ diagnostics)
    fc.plots()                # 8. figures of plots.make
    fc.run()                  # 1-8, skipping what the JSON switches off

A case with ``add_cases`` adds the Fisher matrices of those (independent)
cases to its own, e.g. Planck at low ell + SO at high ell. With
``bias.comparisons`` the bias stage runs one analysis model per comparison
(each with its own theory) against the truth, which by default
(``truth: {"method": "forecast"}``) is the theory of this forecast.

Each stage stores its result on the object (``fc.theory``, ``fc.gauss``,
``fc.ssc_terms``, ``fc.prior``, ``fc.results``, ``fc.bias_results``) and runs
the earlier stages it needs if they have not run yet. ``cases=[...]`` limits a
stage to some cases.

Settings can be changed between stages, without editing the JSON:

    fc.set(covariance={"inversion": "SFX_method"})         # a whole block
    fc.set(derivatives={"method": "finite_difference", "stencil": 5})
    fc.set(**{"cases": [...]})                             # any top-level key

``set`` reloads and re-checks the configuration and forgets the results of
the stages that depend on what changed (a new covariance keeps the
derivatives; new derivatives redo everything after them).
"""
from __future__ import annotations

import copy
import csv
import json
import time

import numpy as np

from . import bias as bias_mod
from . import config as config_mod
from . import covariance as cov_mod
from . import cuts
from . import derivatives as dv
from . import fisher as fs
from . import export as export_mod
from . import grids, priors as priors_mod, ssc as ssc_mod, supernovae, tables
from . import snr as snr_mod

STAGES = ("derivatives", "fisher", "ssc", "priors", "errors", "export", "bias", "plots")

# which stored results each configuration block invalidates
_INVALIDATES = {
    "model": "derivatives", "theory": "derivatives", "probes": "derivatives", "derivatives": "derivatives",
    "cases": "fisher", "covariance": "fisher",
    "ssc": "ssc", "priors": "priors", "fisher": "errors", "fisher_inversion": "errors",
    "bias": "bias", "plots": None, "run_name": None, "output_dir": None, "scale_cuts": "fisher",
    "export": None, "compare_with": None, "description": None,
}


def _probe_stage(changes) -> str:
    """The first stage a change of probes invalidates: cuts, sky fraction and noise only change the
    covariance (Fisher onwards), the SSC tracers only the SSC; anything else the derivatives."""
    keys = {k for spec in (changes or {}).values() if isinstance(spec, dict) for k in spec}
    if not isinstance(changes, dict) or any(not isinstance(v, dict) for v in changes.values()):
        return "derivatives"
    if keys <= {"ell", "fsky", "noise", "footprint"}:
        return "fisher"
    if keys <= {"ell", "fsky", "noise", "footprint", "ssc_tracer"}:
        return "ssc" if keys == {"ssc_tracer"} else "fisher"
    return "derivatives"


def per_ell_arrays(information, snr=None, Fish_sn=None, n=200) -> dict:
    """Arrays saved with a Fisher matrix so that it keeps its ℓ dependence once loaded: the
    cumulative Gaussian Cl Fisher matrix at about n multipoles (info_ells, info_cumulative; the
    case's own Cl part, without SN, SSC and priors), Fish_sn, and the S/N arrays (snr.py)."""
    out = {}
    if information is not None and information[0] is not None and len(information[0]):
        ells, cum = information
        k = snr_mod.subsample(ells, n)
        out.update(info_ells=np.asarray(ells)[k], info_cumulative=np.asarray(cum)[k])
    if Fish_sn is not None:
        out["Fish_sn"] = np.asarray(Fish_sn)
    if snr:
        out.update(snr_mod.compact(snr, n))
    return out


class Forecast:
    def __init__(self, config, overrides: dict | None = None, progress: bool = True):
        if isinstance(config, config_mod.Config):
            self.cfg = config
            self.progress = progress
            if overrides:
                self.set(**overrides)
        else:
            self.cfg = config_mod.load_config(config, overrides)
        self.progress = progress
        self._clear("derivatives")

    # ------------------------------------------------------------------ utilities
    def _say(self, *args):
        if self.progress:
            print(*args, flush=True)

    def _clear(self, stage):
        order = list(STAGES)
        start = order.index(stage)
        if start <= order.index("derivatives"):
            self.theory = {}
        if start <= order.index("fisher"):
            self.gauss = {}
        if start <= order.index("ssc"):
            self.ssc_terms, self._responses = {}, None
        if start <= order.index("priors"):
            self.prior = None
        if start <= order.index("errors"):
            self.results = {}
        if start <= order.index("bias"):
            self.bias_results, self.comparisons = {}, {}

    def set(self, **blocks):
        """Change configuration blocks (merged into the JSON) and forget dependent results."""
        if "cases" in blocks:       # plots/bias may name cases that no longer exist: drop those
            names = {c.get("name") for c in blocks["cases"]}
            for section in ("plots", "bias"):
                listed = (blocks.get(section) or {}).get("cases", self.cfg.raw.get(section, {}).get("cases"))
                if listed:
                    kept = [c for c in listed if c in names]
                    blocks[section] = {**blocks.get(section, {}), "cases": kept or None}
        new = config_mod.load_config(self.cfg.raw, blocks, self.cfg.path.parent)
        new.path = self.cfg.path
        new.output_dir = self.cfg.resolve(new.raw.get("output_dir", f"outputs/{new.run_name}"))
        stages = [_probe_stage(blocks[k]) if k == "probes" else _INVALIDATES.get(k, "derivatives") for k in blocks]
        stages = [s for s in stages if s]
        self.cfg = new
        if stages:
            self._clear(min(stages, key=STAGES.index))
        return self

    def _cases(self, cases):
        if cases is None:
            return list(self.cfg.cases)
        return [self.cfg.case(c) if isinstance(c, str) else c for c in cases]

    @property
    def params(self):
        return self.cfg.all_parameters

    # ------------------------------------------------------------------ 0. describe
    def describe(self):
        """Print the forecast set-up in words (nothing is computed)."""
        cfg = self.cfg
        fid = cfg.fiducials
        lines = [f"Forecast '{cfg.run_name}'   config: {cfg.path}", f"outputs -> {cfg.output_dir}", ""]
        free = [p for p in cfg.all_parameters if p not in cfg.fixed]
        lines.append(f"Parameters ({len(free)} varied): " + ", ".join(f"{p}={fid[p]:.6g}" for p in free))
        if cfg.fixed:
            lines.append(f"  fixed at the fiducial: {', '.join(cfg.fixed)}")
        if "cl_grid" in cfg.theory:
            g = cfg.theory["cl_grid"]
            lines.append(f"Cl grid: {g['path']}  (lensing '{g['lensing']}', {len(g['epsilons'])}-point stencil)")
        if "cl_tables" in cfg.theory:
            t = cfg.theory["cl_tables"]
            lines.append(f"Cl tables ({t['format']}): {t.get('file') or t.get('cl_file')}")
        if "sn_grid" in cfg.theory:
            lines.append(f"SN d_L grid: {cfg.theory['sn_grid']['path']}")
        lines.append("")
        lines.append("Probes:")
        for p in cfg.probes.values():
            if p.is_cl:
                rng = cuts.probe_ranges(p, 10**9)
                if len(p.fields) <= 3:
                    ells = ", ".join(f"{f} {a}-{b}" for f, (a, b) in rng.items())
                else:
                    ells = f"{p.fields[0]} {rng[p.fields[0]][0]}-{rng[p.fields[0]][1]} ... " \
                           f"{p.fields[-1]} {rng[p.fields[-1]][0]}-{rng[p.fields[-1]][1]}"
                n = p.spec["noise"]
                noise = n["method"] + (f" {n.get('file', '')}[{n.get('block', '')}]" if n["method"] == "file" else "")
                sb = "  + shear biases" if p.spec.get("shear_bias") else ""
                fields = ", ".join(p.fields) if len(p.fields) <= 3 else f"{p.fields[0]}..{p.fields[-1]} ({len(p.fields)})"
                lines.append(f"  {p.name:14s} {p.kind:18s} {fields:22s} fsky {p.spec['fsky']:<5}"
                             f" ell {ells};  noise {noise}{sb}")
            else:
                rs = p.spec["rescale"]
                lines.append(f"  {p.name:14s} supernovae         {p.spec['sample']['survey']} sample"
                             + (f", rescaled to {rs['n_target']} SNe ({rs['mode']})" if rs else ", as observed")
                             + f";  offset {p.spec['magnitude_offset']['name']}")
        lines.append("")
        lines.append("Cases:")
        for c in cfg.cases:
            inv, why = cov_mod.case_inversion(cfg, c)
            extra = []
            for key in ("exclude_crosses", "auto_only", "exclude_spectra", "only_spectra", "exclude_fields"):
                if getattr(c, key):
                    extra.append(f"{key} {getattr(c, key)}")
            if c.ell_cap:
                extra.append(f"ell_cap {c.ell_cap}")
            if c.spectrum_ell:
                extra.append(f"spectrum_ell {c.spectrum_ell}")
            if c.add_cases:
                extra.append(f"+ the Fisher matrices of {c.add_cases}")
            has_cl = any(cfg.probes[p].is_cl for p in c.probes)
            lines.append(f"  {c.name:18s} {' + '.join(c.probes) or '-'}"
                         + (f"   [covariance inversion: {inv}" + (f" (instead of 'field': {why})" if why else "") + "]"
                            if has_cl else "")
                         + ("\n" + " " * 21 + "; ".join(extra) if extra else ""))
        cv, d, f = cfg.covariance, cfg.derivatives, cfg.fisher
        pp = d.get("per_parameter") or {}
        lines += ["",
                  f"Covariance: {cv['source']}, fsky '{cv['fsky_method']}', pair rule '{cv['pair_rule']}', inversion "
                  f"'{cv['inversion']}' (fallback '{cv['fallback']}'), precondition {cv['precondition']}, "
                  f"regularization {cv['regularization']}",
                  ("Derivatives: in the tables" if "cl_tables" in cfg.theory else
                   f"Derivatives: {dv.method_label(d) if d['method'] != 'precomputed' else 'precomputed ' + str(d['precomputed'])}"
                   + (f"; own settings for {', '.join(pp)}" if pp else "")),
                  f"Fisher inversion: {f['inversion']} (precondition {f['precondition']}, regularization {f['regularization']})",
                  f"SSC: {'on' if cfg.ssc.get('enabled') else 'off'}",
                  f"Priors: {priors_mod.describe(cfg.priors)}"]
        b = cfg.bias
        if b["enabled"]:
            t = b["truth"] or b["sn_truth"]
            lines.append(f"Bias: truth {t['method']} {t.get('path') or t.get('file') or t.get('shifts') or ''}, "
                         f"metrics {b['metrics']} (main: covariance from {b['covariance_from']}), "
                         f"SSC {b['include_ssc']}, priors {b['include_priors']}")
            for comp in b["comparisons"]:
                ct = comp["theory"].get("cl_grid") or comp["theory"].get("cl_tables") or {}
                lines.append(f"  comparison {comp['name']!r}: analysis model {ct.get('path') or ct.get('file') or ct.get('cl_file')}"
                             + (f", fixed {comp['fixed']}" if comp.get("fixed") else ""))
        else:
            lines.append("Bias: off")
        if cfg.export:
            lines.append(f"Export: {cfg.export['format']} products -> {cfg.export['dir']}")
        if cfg.compare_with:
            lines.append(f"Compare with: {cfg.compare_with['dir']} ({cfg.compare_with['format']})")
        lines.append(f"Plots: {', '.join(cfg.plots['make']) or 'none'}")
        print("\n".join(lines))

    # ------------------------------------------------------------------ 1. derivatives
    def derivatives(self, recompute: bool = False):
        """Fiducial spectra and the derivative cube (ell, spectrum, parameter) of all Cl fields.

        Saved to outputs/<run>/derivatives/ and reused while grid, fields,
        parameters and derivative settings are unchanged.
        """
        cfg = self.cfg
        if not cfg.cl_probes:
            self.theory = {"fields": [], "keys": ()}
            return self.theory
        if self.theory and not recompute:
            return self.theory
        fields = cfg.all_fields
        keys = grids.get_keys(fields)
        if "cl_tables" in cfg.theory:
            return self._tables_theory(fields, keys)
        g = cfg.theory["cl_grid"]
        cls = grids.load_fiducial_cls(cfg.resolve(g["path"]), fields, g["lensing"])
        cube = None
        if cfg.derivatives["reuse_saved"] and not recompute:
            cube = dv.load_saved_cl_derivatives(cfg, keys, self.params)
        quality = []
        if cube is None:
            t0 = time.time()
            self._say(f"derivatives of {len(keys)} spectra x {len(self.params)} parameters "
                      f"({dv.method_label(cfg.derivatives) if cfg.derivatives['method'] != 'precomputed' else 'precomputed'}):")
            cube, quality = dv.cl_derivatives(cfg, cls, fields, self.params, self.progress)
            path = dv.save_cl_derivatives(cfg, cube, keys, self.params)
            self._say(f"  done in {time.time() - t0:.0f}s -> {path}")
        else:
            self._say(f"derivatives loaded from {dv.derivative_file(cfg)}")
        self.theory = dict(fields=fields, keys=keys, cls=cls, cube=cube, quality=quality)
        return self.theory

    def _tables_theory(self, fields, keys):
        """Spectra and derivatives from theory.cl_tables (+ analytic shear biases)."""
        cfg = self.cfg
        cls, cube, quality, covariance = tables.load_tables(cfg, fields, self.params)
        for p in cfg.cl_probes:
            if p.kind == "weak_lensing" and p.spec["shear_bias"]:
                names = [p.spec["shear_bias_names"].format(i=i) for i in range(1, len(p.fields) + 1)]
                for name, d in dv.shear_bias_derivatives(cls, keys, p.fields, names).items():
                    cube[:, :, self.params.index(name)] = d
        if covariance is not None:
            cls["_covariance"] = covariance
        t = cfg.theory["cl_tables"]
        self._say(f"spectra and derivatives read from {t.get('file') or t.get('cl_file')}"
                  f" ({len([q for q in quality])} parameters)")
        self.theory = dict(fields=fields, keys=keys, cls=cls, cube=cube, quality=quality)
        return self.theory

    # ------------------------------------------------------------------ 2. covariance
    def covariance(self, case, ells=None, save: bool = False) -> dict:
        """Gaussian covariance of the spectra of one case: {ell: (spectrum names, matrix)}.

        ``ells`` (default: the first, last and every 100th active multipole)
        chooses the multipoles; save=True also writes them (all multipoles if
        ells="all") to outputs/<run>/covariance/<case>.npz. Only for looking
        at the covariance: the Fisher stage builds its own, ell by ell.
        """
        th = self.derivatives()
        case = self.cfg.case(case) if isinstance(case, str) else case
        spectra = cov_mod.case_spectra(self.cfg, case, th["cls"], th["fields"])
        lo = min(s[1] for s in spectra)
        hi = max(s[2] for s in spectra)
        if ells is None:
            ells = sorted({lo, hi, *range((lo // 100 + 1) * 100, hi, 100)})
        elif ells == "all":
            ells = range(lo, hi + 1)
        out = {ell: (names, cov) for ell, names, cov in
               cov_mod.case_covariances(self.cfg, case, th["cls"], th["fields"], th["keys"], ells)}
        if save:
            d = self.cfg.output_dir / "covariance"
            d.mkdir(parents=True, exist_ok=True)
            arrays = {}
            for ell, (names, cov) in out.items():
                arrays[f"cov_ell{ell}"] = cov
                arrays[f"spectra_ell{ell}"] = np.asarray(names)
            np.savez(d / f"{case.name}.npz", ells=np.asarray(list(out)), **arrays)
            self._say(f"covariance of {case.name} at {len(out)} multipoles -> {d / (case.name + '.npz')}")
        return out

    def spectra(self, case):
        """(spectrum, lmin, lmax) of every spectrum a case uses."""
        th = self.derivatives()
        case = self.cfg.case(case) if isinstance(case, str) else case
        return cov_mod.case_spectra(self.cfg, case, th["cls"], th["fields"])

    # ------------------------------------------------------------------ 3. Gaussian Fisher
    def fisher(self, cases=None, per_ell: bool | None = None, snr: bool | None = None):
        """Gaussian Fisher matrix of every case: Cl part (with the covariance
        options) and SN part. per_ell=True (default when the 'information' plot
        is requested) also keeps the cumulative Fisher matrix at every ell.
        snr=True (default: as per_ell) also computes the signal-to-noise of the
        spectra, overall and per probe pair (see snr.py), from the same loop."""
        cfg = self.cfg
        per_ell = ("information" in cfg.plots["make"]) if per_ell is None else per_ell
        snr = per_ell if snr is None else snr
        th = self.derivatives()
        n = len(self.params)
        for case in self._cases(cases):
            t0 = time.time()
            cl_names = [p for p in case.probes if cfg.probes[p].is_cl]
            sn_names = [p for p in case.probes if not cfg.probes[p].is_cl]
            F_cl, info, inversion, why, acc = np.zeros((n, n)), None, None, "", None
            if cl_names:
                inversion, why = cov_mod.case_inversion(cfg, case)
                acc = snr_mod.Accumulator(cfg, case, th["cls"], th["keys"]) if snr else None
                got = fs.gaussian_fisher(cfg, case, th["cube"], th["cls"], th["fields"], th["keys"], per_ell=per_ell,
                                         snr=acc)
                F_cl, info = (got[0], (got[1], got[2])) if per_ell else (got, None)
            F_sn, reports = np.zeros((n, n)), {}
            for name in sn_names:
                F, rep = supernovae.sn_fisher(cfg, cfg.probes[name], self.params)
                F_sn += F
                reports[name] = rep
            self.gauss[case.name] = dict(Fish_cl=F_cl, Fish_sn=F_sn, information=info, sn=reports,
                                         inversion=inversion, fallback_reason=why,
                                         snr=acc.result() if acc is not None else None)
            self._say(f"[{case.name}] Gaussian Fisher in {time.time() - t0:.1f}s"
                      + (f"  (covariance inversion {inversion}" + (f": {why}" if why else "") + ")" if inversion else ""))
        return self.gauss

    # ------------------------------------------------------------------ 4. SSC
    def ssc(self, cases=None):
        """SSC correction dF of the Cl part of every case (F_tot = F_Gauss - dF)."""
        cfg = self.cfg
        if not cfg.ssc.get("enabled") or not cfg.cl_probes:
            self._say("SSC: off")
            return self.ssc_terms
        th = self.derivatives()
        if self._responses is None:
            # spaceborne_full: Spaceborne's own responses, no response file
            self._responses = ({} if cfg.ssc.get("s_method") == "spaceborne_full"
                               else ssc_mod.load_responses(cfg))
        for case in self._cases(cases):
            if case.name not in self.gauss:
                self.fisher([case])
            if not any(cfg.probes[p].is_cl for p in case.probes):
                self.ssc_terms[case.name] = np.zeros((len(self.params),) * 2)
                continue
            t0 = time.time()
            res = ssc_mod.ssc_correction(cfg, case, th["cube"], th["cls"], th["fields"], th["keys"],
                                         self._responses, self.gauss[case.name]["Fish_cl"])
            self.ssc_terms[case.name] = res["dFish_SSC"] if res is not None else np.zeros((len(self.params),) * 2)
            self._say(f"[{case.name}] SSC in {time.time() - t0:.1f}s"
                      + ("" if res is not None else " (no responding spectra)"))
        return self.ssc_terms

    # ------------------------------------------------------------------ 5. priors
    def priors(self):
        """Fisher matrix of the enabled priors (zero if none)."""
        self.prior = priors_mod.prior_block(self.cfg.priors, self.params, self.cfg.fiducials, self.cfg.resolve)
        self._say(f"priors: {priors_mod.describe(self.cfg.priors)}")
        return self.prior

    # ------------------------------------------------------------------ 6. errors
    def errors(self, cases=None, save: bool = True):
        """Total Fisher matrix (Gaussian - SSC + priors) of every case, fixed
        parameters removed, marginalised errors. Saves outputs/<run>/fishers/
        and sigma_summary.csv."""
        cfg = self.cfg
        params, fid, n = self.params, cfg.fiducials, len(self.params)
        if self.prior is None:
            self.priors()
        for case in self._cases(cases):
            if case.name not in self.gauss:
                self.fisher([case])
            if cfg.ssc.get("enabled") and case.name not in self.ssc_terms:
                self.ssc([case])
            g = self.gauss[case.name]
            F_cl, F_sn, dF = self._combined(case)
            F_gauss = F_cl + F_sn
            F_tot = F_gauss - dF
            free = [p for p in params if p not in set(cfg.fixed)]
            idx = [params.index(p) for p in free]
            live = fs.informative_parameters((F_tot + self.prior)[np.ix_(idx, idx)], free, fid)

            def sigmas(M):
                """Errors from M on the parameters it constrains (NaN for the others,
                e.g. a parameter constrained only by a prior, in the prior-free columns)."""
                own = fs.informative_parameters(M[np.ix_(idx, idx)], free, fid)
                own = [p for p in live if p in own]
                oi = [params.index(p) for p in own]
                out = dict.fromkeys(live, float("nan"))
                out.update(zip(own, fs.marginalised_errors(M[np.ix_(oi, oi)], cfg.fisher)))
                return out

            self.results[case.name] = dict(
                case=case, params=params, live=live, unconstrained=[p for p in free if p not in live],
                Fish_Gauss=F_gauss, dFish_SSC=dF, Fish_tot=F_tot, Fish_prior=self.prior,
                Fish_cl=F_cl, Fish_sn=F_sn, sigma_gauss=sigmas(F_gauss),
                sigma_tot=sigmas(F_tot), sigma_final=sigmas(F_tot + self.prior),
                information=g["information"], sn=g["sn"], inversion=g["inversion"], snr=g.get("snr"))
            if save:
                (cfg.output_dir / "fishers").mkdir(parents=True, exist_ok=True)
                np.savez(cfg.output_dir / "fishers" / f"{case.name}.npz",
                         params=np.asarray(params), fiducials=np.asarray([fid[p] for p in params]),
                         Fish_Gauss=F_gauss, dFish_SSC=dF, Fish_tot=F_tot, Fish_prior=self.prior,
                         Fish_cl=F_cl, Fish_sn=F_sn, fixed=np.asarray(cfg.fixed, dtype=str),
                         probes=np.asarray(case.probes), add_cases=np.asarray(case.add_cases, dtype=str),
                         inversion=np.asarray(str(g["inversion"])),
                         config=np.asarray(json.dumps(cfg.raw)),
                         **per_ell_arrays(g["information"], g.get("snr")))
            dropped = self.results[case.name]["unconstrained"]
            if dropped:
                self._say(f"[{case.name}] not constrained by this case (left out): {dropped}")
        if save and self.results:
            self._write_summary()
        return self.results

    def _combined(self, case, seen=()):
        """(Fish_cl, Fish_sn, dFish_SSC) of a case plus those of its add_cases (independent data)."""
        cfg, n = self.cfg, len(self.params)
        if case.name in seen:
            raise ValueError(f"add_cases loop through {case.name!r}")
        if case.name not in self.gauss:
            self.fisher([case])
        if cfg.ssc.get("enabled") and case.name not in self.ssc_terms:
            self.ssc([case])
        g = self.gauss[case.name]
        F_cl, F_sn = g["Fish_cl"].copy(), g["Fish_sn"].copy()
        dF = self.ssc_terms.get(case.name, np.zeros((n, n))).copy()
        for other in case.add_cases:
            a, b, c = self._combined(cfg.case(other), seen + (case.name,))
            F_cl, F_sn, dF = F_cl + a, F_sn + b, dF + c
        return F_cl, F_sn, dF

    # ------------------------------------------------------------------ 6b. export / compare
    def export(self):
        """Write the products of the ``export`` block and compare with ``compare_with``."""
        if not self.results:
            self.errors()
        out = {}
        if self.cfg.export:
            out["written"] = export_mod.write(self.cfg, self.results, self._say)
        if self.cfg.compare_with:
            out["comparison"] = export_mod.compare(self.cfg, self.results, self._say)
        return out

    def _write_summary(self):
        fid = self.cfg.fiducials
        rows = []
        for name, r in self.results.items():
            for p in r["live"]:
                rows.append({"case": name, "param": p, "fiducial": fid[p],
                             "sigma_gauss": r["sigma_gauss"][p], "sigma_with_ssc": r["sigma_tot"][p],
                             "sigma_final": r["sigma_final"][p],
                             "relative_final": r["sigma_final"][p] / abs(fid[p]) if fid[p] else float("nan")})
        out = self.cfg.output_dir
        with open(out / "sigma_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        (out / "config_used.json").write_text(json.dumps(config_mod.resolved(self.cfg), indent=1, default=str))

    # ------------------------------------------------------------------ 7. bias
    def bias(self, cases=None, save: bool = True):
        """Fisher bias of every case (``bias`` block of the JSON; see bias.py).

        With ``bias.comparisons`` one analysis model per comparison, results keyed
        '<comparison>/<case>', each comparison's own Fisher matrices and errors in
        outputs/<run>/comparisons/<name>/."""
        cfg = self.cfg
        if not cfg.bias["enabled"]:
            self._say("bias: off (set bias.enabled and bias.truth)")
            return self.bias_results
        wanted = cases if cases is not None else cfg.bias.get("cases")
        if not cfg.bias["comparisons"]:
            self.bias_results = self._bias_core(wanted)
        else:
            truth = self.derivatives()["cls"] if cfg.cl_probes else None
            self.comparisons = {}
            for comp in cfg.bias["comparisons"]:
                self._say(f"comparison {comp['name']!r}:")
                sub = self._comparison(comp)
                given = truth if (comp.get("truth") or cfg.bias["truth"] or {}).get("method") == "forecast" else None
                for case, res in sub._bias_core(wanted, given).items():
                    res["comparison"] = comp["name"]
                    self.bias_results[f"{comp['name']}/{case}"] = res
                sub.errors(save=save)
                self.comparisons[comp["name"]] = sub
        if save and self.bias_results:
            self._write_bias()
        return self.bias_results

    def _comparison(self, comp):
        """A Forecast for one analysis model of bias.comparisons."""
        raw = copy.deepcopy(self.cfg.raw)
        theory = dict(raw.get("theory", {}))
        if "cl_grid" in comp["theory"] or "cl_tables" in comp["theory"]:
            theory.pop("cl_grid", None)
            theory.pop("cl_tables", None)
        theory.update(copy.deepcopy(comp["theory"]))
        raw["theory"] = theory
        raw["model"] = {**raw["model"], "parameters": dict(self.cfg.parameters),
                        "fixed": list(self.cfg.fixed) + [p for p in comp.get("fixed", []) if p not in self.cfg.fixed]}
        if "cl_tables" in theory:
            raw["derivatives"] = {"reuse_saved": False}
        raw["bias"] = {**raw["bias"], "comparisons": [], "truth": comp.get("truth") or raw["bias"].get("truth")}
        raw["run_name"] = f"{self.cfg.run_name}_{comp['name']}"
        raw["output_dir"] = str(self.cfg.output_dir / "comparisons" / comp["name"])
        raw["plots"] = {"make": []}
        raw.pop("export", None)
        raw.pop("compare_with", None)
        cfg = config_mod.load_config(raw, None, self.cfg.path.parent)
        cfg.path = self.cfg.path
        return Forecast(cfg, progress=self.progress)

    def _bias_core(self, wanted, given=None):
        """Bias results of the cases ``wanted`` against the truth (``given``: truth spectra
        for method 'forecast'), in every metric of bias.metrics."""
        cfg = self.cfg
        params, n = self.params, len(self.params)
        if self.prior is None:
            self.priors()
        th = self.derivatives()
        aug, truth_cls, delta = None, None, None
        if cfg.cl_probes:
            delta, truth_cls = bias_mod.cl_difference(cfg, th, params, given)
            aug = np.concatenate([th["cube"], delta[:, :, None]], axis=2)
        use_ssc = cfg.bias["include_ssc"] and cfg.ssc.get("enabled")
        if use_ssc and self._responses is None:
            self._responses = ({} if cfg.ssc.get("s_method") == "spaceborne_full"
                               else ssc_mod.load_responses(cfg))
        main = cfg.bias["covariance_from"]
        sn_cache, out = {}, {}
        for case in self._cases(wanted):
            t0 = time.time()
            by_metric = {}
            for metric in cfg.bias["metrics"]:
                F_aug = np.zeros((n + 1, n + 1))
                per_ell = None
                if cfg.case_cl_probes(case):
                    cov_cls = bias_mod.metric_spectra(cfg, th, truth_cls, metric)
                    F, dF, per_ell = bias_mod.cl_augmented_fisher(
                        cfg, case, th, aug, cov_cls, self._responses if use_ssc else None, use_ssc, per_ell=True)
                    F_aug += F - dF
                for name in case.probes:
                    if not cfg.probes[name].is_cl:
                        if name not in sn_cache:
                            sn_cache[name] = bias_mod.sn_augmented_fisher(cfg, cfg.probes[name], params)
                        F_aug += sn_cache[name]
                prior = self.prior if cfg.bias["include_priors"] else None
                res = bias_mod.solve_bias(cfg, F_aug, params, prior, per_ell)
                res["F_aug"] = F_aug
                res["metric"] = metric
                by_metric[metric] = res
            res = dict(by_metric[main])
            res["metrics"] = by_metric
            # sigma of the analysis model with its own covariance (ordinary errors of the case)
            if case.name not in self.results:
                self.errors([case], save=False)
            column = "sigma_final" if cfg.bias["include_priors"] else ("sigma_tot" if use_ssc else "sigma_gauss")
            res["sigma_analysis"] = {p: self.results[case.name][column].get(p, float("nan")) for p in res["params"]}
            res["sigma_bias_fisher"] = dict(res["sigma"])
            if cfg.bias["sigma_from"] == "analysis":
                res["sigma"] = dict(res["sigma_analysis"])
            res["ratio"] = {p: res["delta_theta"][p] / res["sigma"][p] for p in res["params"]}
            if cfg.bias["pair_snr"] and cfg.case_cl_probes(case):
                res["snr2_pair"] = bias_mod.pair_snr2(cfg, case, th, delta, truth_cls)
            out[case.name] = res
            finite = [kv for kv in res["ratio"].items() if np.isfinite(kv[1])]
            worst = max(finite, key=lambda kv: abs(kv[1])) if finite else ("-", float("nan"))
            other = "".join(f"; {m}: S/N {r['snr_tot']:.4g}, explained {100 * r['f_expl']:.1f}%"
                            for m, r in by_metric.items() if m != main)
            self._say(f"[{case.name}] bias in {time.time() - t0:.1f}s: S/N {res['snr_tot']:.4g} "
                      f"(chi2 {res['chi2_tot']:.4g}), explained {100 * res['f_expl']:.1f}%, "
                      f"largest |shift|/sigma {abs(worst[1]):.2f} ({worst[0]}){other}")
        return out

    def _write_bias(self):
        out = self.cfg.output_dir / "bias"
        out.mkdir(parents=True, exist_ok=True)
        rows = []
        fid = self.cfg.fiducials
        main = self.cfg.bias["covariance_from"]

        def arrays(r, prefix=""):
            P = r["params"]
            a = {f"{prefix}{k}": np.asarray([r[k][p] for p in P])
                 for k in ("delta_theta", "sigma", "B", "cos_K") if k in r}
            a.update({f"{prefix}{k}": r[k] for k in ("chi2_tot", "chi2_expl", "chi2_resid", "f_expl",
                                                     "snr_tot", "snr_perp", "fisher", "covariance", "F_aug")})
            a.update({f"{prefix}{k}": r[k] for k in ("ells", "chi2_ell", "B_ell", "F_ell") if k in r})
            a[f"{prefix}ratio"] = np.asarray([r["ratio"][p] for p in P])
            a[f"{prefix}params"] = np.asarray(P)
            return a

        for name, r in self.bias_results.items():
            data = arrays(r)
            data.update(sigma_bias_fisher=np.asarray([r["sigma_bias_fisher"][p] for p in r["params"]]),
                        sigma_analysis=np.asarray([r["sigma_analysis"][p] for p in r["params"]]),
                        sigma_from=np.asarray(self.cfg.bias["sigma_from"]), metric=np.asarray(main),
                        all_params=np.asarray(self.params),
                        bias_config=np.asarray(json.dumps(self.cfg.bias, default=str)))
            for metric, rm in r["metrics"].items():
                data.update(arrays(rm, f"{metric}_"))
            if "snr2_pair" in r:
                data["pair_keys"] = np.asarray(list(r["snr2_pair"]))
                data["snr2_pair"] = np.asarray(list(r["snr2_pair"].values()))
            path = out / f"{name}.npz"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, **data)
            for metric, rm in r["metrics"].items():
                for p in rm["params"]:
                    rows.append({"case": name, "metric": metric, "param": p, "fiducial": fid[p],
                                 "delta_theta": rm["delta_theta"][p],
                                 "sigma": r["sigma"][p] if metric == main else rm["sigma"][p],
                                 "shift_over_sigma": r["ratio"][p] if metric == main else rm["ratio"][p],
                                 "sigma_bias_fisher": rm["sigma"][p],
                                 "sigma_analysis": r["sigma_analysis"].get(p, float("nan")),
                                 "cos_K": rm["cos_K"][p], "chi2_tot": rm["chi2_tot"], "chi2_expl": rm["chi2_expl"],
                                 "f_expl": rm["f_expl"], "snr_tot": rm["snr_tot"], "snr_perp": rm["snr_perp"]})
        with open(self.cfg.output_dir / "bias_summary.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

    # ------------------------------------------------------------------ 8. plots
    def plots(self, kinds=None):
        """Draw the figures of plots.make (or ``kinds``) into outputs/<run>/plots/."""
        from . import plots as plots_mod
        if kinds is not None:
            self.cfg.plots["make"] = list(kinds)
        if not self.results:
            self.errors()
        if self.cfg.bias["enabled"] and "bias" in self.cfg.plots["make"] and not self.bias_results:
            self.bias()
        return plots_mod.make_all(self.cfg, self.results, self.theory, self.bias_results, self.progress)

    # ------------------------------------------------------------------ all
    def run(self, stages=None, plots: bool = True):
        """Run the stages in order (default: all that the JSON switches on)."""
        t0 = time.time()
        stages = list(stages or STAGES)
        unknown = [s for s in stages if s not in STAGES]
        if unknown:
            raise ValueError(f"unknown stages {unknown}; the stages are {STAGES}")
        self.cfg.output_dir.mkdir(parents=True, exist_ok=True)
        if "derivatives" in stages:
            self.derivatives()
        if "fisher" in stages:
            self.fisher()
        if "ssc" in stages and self.cfg.ssc.get("enabled"):
            self.ssc()
        if "priors" in stages:
            self.priors()
        if "errors" in stages:
            self.errors()
        if "export" in stages and (self.cfg.export or self.cfg.compare_with):
            self.export()
        if "bias" in stages and self.cfg.bias["enabled"]:
            self.bias()
        if "plots" in stages and plots and self.cfg.plots["make"]:
            self.plots()
        self._say(f"forecast done in {time.time() - t0:.0f}s -> {self.cfg.output_dir}")
        return self

    def summary(self, parameters=None, which: str = "sigma_final"):
        """Table of marginalised errors (default: SSC and priors included)."""
        if not self.results:
            self.errors()
        names = parameters or [p for p in self.cfg.parameters][:8]
        width = max(len(c) for c in self.results) + 2
        print(f"{'':{width}s}" + "".join(f"{p:>11s}" for p in names))
        for case, r in self.results.items():
            cells = [f"{r[which][p]:11.4g}" if p in r[which] else f"{'-':>11s}" for p in names]
            print(f"{case:{width}s}" + "".join(cells))

    def bias_summary(self, parameters=None):
        """Table of shift/sigma per case, with the chi2 diagnostics."""
        if not self.bias_results:
            self.bias()
        names = parameters or [p for p in self.cfg.parameters][:8]
        width = max(len(c) for c in self.bias_results) + 2
        print(f"{'shift/sigma':{width}s}" + "".join(f"{p:>9s}" for p in names) + "    S/N_tot  f_expl  S/N_perp")
        for case, r in self.bias_results.items():
            cells = [f"{r['ratio'][p]:9.3f}" if p in r["ratio"] else f"{'-':>9s}" for p in names]
            print(f"{case:{width}s}" + "".join(cells)
                  + f"   {r['snr_tot']:8.4g}  {r['f_expl']:.4f}  {r['snr_perp']:8.4g}")
