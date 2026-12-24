"""The 'Make a grid' page: build a grid spec step by step, run it, open the grid in Bobby.

Sidebar: 1 Code, 2 Model and cosmology, 3 Observables, 4 Parameters and steps, 5 Run.
Main: the spec being built, the run (progress, running points, log), a preview of the
fiducial spectra, and 'Open in Bobby' once the grid is finished. The run is
bobby.gridmaker.runner.Grid in a background thread (each point its own process);
closing the page does not stop it, and starting again resumes it.
"""
from __future__ import annotations

import copy
import json
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn

from ..gridmaker import spec as specmod
from ..gridmaker import stepping, tracers
from ..gridmaker.runner import Grid

ROOT = Path(__file__).resolve().parents[2]
GRIDS = ROOT / "outputs" / "grids"
SPECS = ROOT / "configs" / "grids"
RUNNING: dict = {}                       # output folder -> (Grid, thread): shared by every browser tab
CODE_NOTES = {
    "camb": "CAMB's Python wrapper (pip install camb, or a CAMB folder). No intrinsic alignments.",
    "eftcamb": "An EFTCAMB folder (its camb/ Python package); model flags go in the model settings. "
               "Modified builds can also have intrinsic alignments (AIA, epsIA, betaIA).",
    "class": "A CLASS folder with its Python wrapper built (python/build/lib.*). Tabulated per-bin n(z) and "
             "IA need the Euclid-modified CLASS (selection = cosmosis, A_IA).",
    "hi_class": "A hi_class folder with its Python wrapper built. Give A_s (not sigma8); model parameters "
                "are elements of parameters_smg.",
}


def _float_list(text):
    return [float(x) for x in str(text).replace(",", " ").split()] if str(text).strip() else []


class GridMakerApp:
    def __init__(self):
        pn.extension("tabulator", "codeeditor", notifications=True, sizing_mode="stretch_width")
        self.grid = None
        self.spec_view = pn.widgets.CodeEditor(language="json", readonly=True, height=420, sizing_mode="stretch_width")
        self._build_widgets()
        self.apply_preset(specmod.DEFAULT_MODEL)              # the 10 analytic bins: the default
        self.apply_survey(specmod.DEFAULT_SURVEY)
        self.status = pn.pane.Markdown("*Set up the grid in the sidebar, then **Start** in step 5.*")
        self.progress = pn.indicators.Progress(max=100, value=0, height=14, visible=False, sizing_mode="stretch_width")
        self.running = pn.pane.Markdown("")
        self.log = pn.pane.Markdown("", styles={"font-family": "monospace", "font-size": "12px"})
        self.preview = pn.Column(sizing_mode="stretch_width")
        self.open_link = pn.pane.HTML("")
        steps = [("Code", self.step_code()), ("Model and cosmology", self.step_model()),
                 ("Observables", self.step_observables()), ("Parameters and steps", self.step_parameters()),
                 ("Run", self.step_run())]
        self.cards = []
        for k, (title, body) in enumerate(steps):
            card = pn.Card(body, title=f"{k + 1} {title}", collapsed=k != 0, sizing_mode="stretch_width", margin=(3, 5))
            card.param.watch(lambda e, k=k: self._toggled(k, e.new), "collapsed")
            self.cards.append(card)
        back = pn.pane.HTML("<a href='/bobby' style='color:white;font-size:14px;text-decoration:none;"
                            "border:1px solid white;border-radius:5px;padding:6px 12px'>← Fisher forecasts</a>",
                            margin=(12, 10), sizing_mode="fixed", width=180)
        self.template = pn.template.FastListTemplate(
            title="Bobby · Make a grid", sidebar=list(self.cards), sidebar_width=440, accent="#2f6d9e",
            header=[pn.Row(pn.Spacer(), back, sizing_mode="stretch_width")], busy_indicator=None,
            font="system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", font_url="",
            main=[pn.Column(pn.pane.Markdown("### Run"), self.status, self.progress, self.running, self.open_link,
                            self.preview, pn.Card(self.log, title="Log", collapsed=True),
                            pn.Card(self.spec_view, title="Spec (what is saved and run)", collapsed=True),
                            sizing_mode="stretch_width")])
        self.refresh_spec()
        self._timer = pn.state.add_periodic_callback(self.tick, period=1500)
        pn.state.on_session_destroyed(lambda ctx: self._timer.stop())

    def _toggled(self, k, collapsed):
        if not collapsed:
            for j, c in enumerate(self.cards):
                if j != k and not c.collapsed:
                    c.collapsed = True

    def notify(self, text, kind="info"):
        if pn.state.notifications is not None:
            getattr(pn.state.notifications, kind)(text, duration=8000)

    # ================================================================== widgets
    def _build_widgets(self):
        W = pn.widgets
        self.code = W.Select(name="Code", options=list(specmod.CODES), value="eftcamb")
        self.code_path = W.TextInput(name="Folder of the build", placeholder="/path/to/eftcamb or CLASS folder")
        self.code_python = W.TextInput(name="Python for this build (empty: this one)", placeholder="/path/to/python")
        self.code_note = pn.pane.Markdown("", styles={"font-size": "12px"})
        self.code_check = pn.pane.Markdown("")
        self.preset = W.Select(name="Model preset", options={f"{k}": k for k in specmod.presets("model")})
        self.preset_note = pn.pane.Markdown("", styles={"font-size": "12px"})
        self.H0 = W.FloatInput(name="H0", step=0.1, width=120)
        self.Ob = W.FloatInput(name="Ω_b", step=0.001, width=120, format="0.000000")
        self.om_kind = W.RadioButtonGroup(options=["Ω_cdm", "Ω_m (with ν)"], button_type="light")
        self.Om = W.FloatInput(name="value", step=0.001, width=120, format="0.000000")
        self.ns = W.FloatInput(name="n_s", step=0.001, width=120, format="0.0000")
        self.amp_kind = W.RadioButtonGroup(options=["A_s", "σ8"], button_type="light")
        self.amp = W.FloatInput(name="value", width=150, format="0.000000e+0")
        self.tau = W.FloatInput(name="τ", step=0.001, width=120)
        self.mnu = W.FloatInput(name="Σm_ν [eV]", step=0.01, width=120)
        self.w0 = W.FloatInput(name="w0", step=0.01, width=120)
        self.wa = W.FloatInput(name="wa", step=0.01, width=120, format="0.000000")
        self.om_nu = W.Checkbox(name="Ω_m includes the massive neutrinos (off: Ω_m = Ω_b + Ω_cdm, as in the 10-bin grids)",
                                value=False)
        self._extra_terms = {}
        self.nonlinear = W.Select(name="Non-linear P(k)", options=list(specmod.NONLINEAR))
        self.logT = W.FloatInput(name="log T_AGN (mead2020_feedback)", value=7.8, width=200)
        self.settings = W.CodeEditor(language="json", height=180, sizing_mode="stretch_width")
        self.model_params = W.Tabulator(pd.DataFrame(columns=["name", "key", "index", "value", "hold σ8"]),
                                        show_index=False, height=150, sizing_mode="stretch_width",
                                        editors={"hold σ8": {"type": "tickCross"}},
                                        formatters={"hold σ8": {"type": "tickCross"}})
        self.cmb_on = W.Checkbox(name="CMB: T, E, φ", value=True)
        self.cmb_lmax = W.IntInput(name="ℓ_max", value=3000, width=120)
        self.gal_on = W.Checkbox(name="Galaxy clustering and lensing", value=False)
        self.survey = W.Select(name="Survey preset", options={"(none)": "", **{k: k for k in specmod.presets("survey")}},
                               value=specmod.DEFAULT_SURVEY)
        self.nofz_kind = W.RadioButtonGroup(options=["analytic (Euclid photo-z)", "from a file"], button_type="light")
        self.an_edges = W.TextInput(name="Bin edges", value="0.001, 0.418, 0.560, 0.678, 0.789, 0.900, 1.019, 1.155, "
                                    "1.324, 1.576, 2.500")
        self.an_zmed = W.FloatInput(name="z_med", value=0.9, step=0.05, width=100)
        self.an_sigb = W.FloatInput(name="σ_b (photo-z)", value=0.05, step=0.01, width=110)
        self.an_fout = W.FloatInput(name="outliers f_out", value=0.1, step=0.01, width=110)
        self.an_z0 = W.FloatInput(name="z_0 (outliers)", value=0.1, step=0.01, width=110)
        self.an_sig0 = W.FloatInput(name="σ_0 (outliers)", value=0.05, step=0.01, width=110)
        self._an_extra = {"c_b": 1.0, "z_b": 0.0, "c_0": 1.0, "z": {"min": 0.001, "max": 2.501, "step": 0.001}}
        self.nofz = W.TextInput(name="n(z) file (columns z, n_1, ..., n_N)", placeholder="/path/to/nofz.txt")
        self.nofz_up = W.FileInput(accept=".txt,.dat,.csv", sizing_mode="stretch_width")
        self.nofz_info = pn.pane.Markdown("", styles={"font-size": "12px"})
        self.gc_bins = W.MultiChoice(name="Clustering bins", options=[])
        self.wl_bins = W.MultiChoice(name="Lensing bins", options=[])
        self.taper = W.Checkbox(name="tanh taper of each n(z)", value=True)
        self.bias_model = W.Select(name="Galaxy bias", options={"polynomial b(z) = Σ c_k z^k": "polynomial",
                                                                "one value per bin": "per_bin"})
        self.bias_vals = W.TextInput(name="coefficients (or per-bin values)", placeholder="1.33291, -0.72414, ...")
        self.mag_model = W.Select(name="Magnification", options={"s(z̄) polynomial": "polynomial_s",
                                                                  "s = (b_M(z̄)+2)/5, b_M polynomial": "polynomial_bM",
                                                                  "s per bin": "per_bin", "none": "none"})
        self.mag_vals = W.TextInput(name="coefficients (or per-bin s)", placeholder="-1.50685, 1.35034, ...")
        self.zmean = W.TextInput(name="Bin redshifts z̄ (empty: mean of each n(z); 'centres': mid-points of the edges)",
                                 placeholder="0.29, 0.38, ... or centres")
        self.rsd = W.Checkbox(name="RSD", value=True)
        self.lensmag = W.Checkbox(name="lensing magnification in the counts", value=True)
        self.doppler = W.Checkbox(name="Doppler (velocity) term (CAMB)", value=True)
        self.ia = {k: W.TextInput(name=k, width=95, placeholder="off") for k in ("AIA", "epsIA", "betaIA", "CIA")}
        self.ia_lum = W.Checkbox(name="IA luminosity dependence (L/L*)^betaIA (off: L/L* = 1, betaIA has no effect, "
                                      ")", value=True)
        self.ia_growth = W.Checkbox(name="IA growth D(z) of the fiducial at every point (some EFTCAMB builds run in one "
                                         "process)", value=False)
        self.gal_lmax = W.IntInput(name="ℓ_max", value=1500, width=120)
        self.sn_on = W.Checkbox(name="Supernova luminosity distances", value=False)
        self.sn_kind = W.Select(name="Supernova redshifts", options={"DES-SN5YR folder": "des",
                                                                      "Pantheon+ folder": "pantheon",
                                                                      "a file of redshifts (.npy/.txt)": "file"})
        self.sn_path = W.TextInput(name="Folder or file", placeholder="/path/to/DES-SN5YR")
        self.vary = W.MultiChoice(name="Parameters to vary", options=[])
        self.eps = W.TextInput(name="Steps ε (θ → θ(1+ε))", value="-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03")
        self.hold = W.Checkbox(name="hold σ8 fixed when stepping (A_s rescaled)", value=True)
        self.name = W.TextInput(name="Grid name", value="my_grid")
        self.output = W.TextInput(name="Grid folder", value=str(GRIDS / "my_grid"))
        self.workers = W.TextInput(name="Points at once", value="auto", width=150,
                                   description="auto: as many as fit in the memory (one until the first has finished)")
        self.threads = W.TextInput(name="Threads per point", value="auto", width=150)
        self.mem = W.TextInput(name="GB per point (auto: measured)", value="auto", width=200)
        for w in (self.code, self.code_path, self.code_python, self.H0, self.Ob, self.om_kind, self.Om, self.ns,
                  self.amp_kind, self.amp, self.tau, self.mnu, self.w0, self.wa, self.nonlinear, self.logT,
                  self.settings, self.cmb_on, self.cmb_lmax, self.gal_on, self.nofz, self.gc_bins, self.wl_bins,
                  self.taper, self.nofz_kind, self.an_edges, self.an_zmed, self.an_sigb, self.an_fout, self.an_z0,
                  self.an_sig0, self.bias_model, self.bias_vals, self.mag_model, self.mag_vals, self.zmean, self.rsd,
                  self.lensmag, self.doppler, self.gal_lmax, self.sn_on, self.sn_kind, self.sn_path, self.vary,
                  self.eps, self.hold, self.name, self.output, self.workers, self.threads, self.mem,
                  self.ia_lum, self.ia_growth, *self.ia.values()):
            w.param.watch(lambda e: self.refresh_spec(), "value")
        self.model_params.on_edit(lambda e: self.refresh_spec())
        self.code.param.watch(lambda e: self._code_note(), "value")
        self.name.param.watch(lambda e: setattr(self.output, "value", str(GRIDS / e.new))
                              if Path(self.output.value).parent == GRIDS else None, "value")
        self.nofz.param.watch(lambda e: self._read_nofz(), "value")
        for w in (self.nofz_kind, self.an_edges, self.an_zmed, self.an_sigb, self.an_fout, self.an_z0, self.an_sig0):
            w.param.watch(lambda e: self._read_nofz(), "value")
        self.nofz_up.param.watch(self._upload_nofz, "value")
        self._code_note()

    def _code_note(self):
        self.code_note.object = CODE_NOTES[self.code.value]

    # ================================================================== steps
    def step_code(self):
        check = pn.widgets.Button(name="Check the code", button_type="primary", width=150)
        check.on_click(lambda e: self._check_code())
        return pn.Column(self.code, self.code_note, self.code_path, self.code_python, check, self.code_check)

    def step_model(self):
        load = pn.widgets.Button(name="Use this preset", width=150)
        load.on_click(lambda e: self.apply_preset(self.preset.value))
        self.preset.param.watch(lambda e: setattr(self.preset_note, "object",
                                                  json.loads((specmod.PRESETS / f"model_{e.new}.json").read_text())
                                                  .get("_note", "")), "value")
        add = pn.widgets.Button(name="Add a model parameter", width=190)
        add.on_click(lambda e: self._add_model_param())
        return pn.Column(
            pn.Row(self.preset, load), self.preset_note, pn.layout.Divider(),
            pn.pane.Markdown("**Cosmology** (the fiducial)"), pn.Row(self.H0, self.Ob), self.om_kind, self.Om,
            self.amp_kind, self.amp, pn.Row(self.ns, self.tau), pn.Row(self.mnu, self.w0, self.wa), self.om_nu,
            self.nonlinear, self.logT, pn.layout.Divider(),
            pn.pane.Markdown("**Code settings** (passed to the code as they are: EFTCAMB flags, hi_class keys, …)"),
            self.settings,
            pn.pane.Markdown("**Model parameters** (can be varied; *key*: the code's name, *index*: element of a "
                             "list-valued key such as parameters_smg)"),
            self.model_params, add)

    def step_observables(self):
        apply = pn.widgets.Button(name="Use this survey", width=150)
        apply.on_click(lambda e: self.apply_survey(self.survey.value))
        analytic = pn.Column(self.an_edges, pn.Row(self.an_zmed, self.an_sigb, self.an_fout),
                             pn.Row(self.an_z0, self.an_sig0), sizing_mode="stretch_width")
        from_file = pn.Column(self.nofz, self.nofz_up, sizing_mode="stretch_width")

        def kind(e=None):
            analytic.visible = self.nofz_kind.value.startswith("analytic")
            from_file.visible = not analytic.visible
        self.nofz_kind.param.watch(kind, "value")
        kind()
        gal = pn.Column(pn.Row(self.survey, apply), pn.pane.Markdown("**n(z)**", margin=(5, 5, 0, 5)), self.nofz_kind,
                        analytic, from_file, self.nofz_info,
                        pn.Row(self.gc_bins, self.wl_bins), self.taper, self.bias_model, self.bias_vals,
                        self.mag_model, self.mag_vals, self.zmean, pn.Row(self.rsd, self.lensmag), self.doppler,
                        pn.pane.Markdown("Intrinsic alignments (eNLA; empty = off)"), pn.Row(*self.ia.values()),
                        self.ia_lum, self.ia_growth, self.gal_lmax)
        self.gal_on.param.watch(lambda e: setattr(gal, "visible", e.new), "value")
        gal.visible = self.gal_on.value
        sn = pn.Column(self.sn_kind, self.sn_path)
        self.sn_on.param.watch(lambda e: setattr(sn, "visible", e.new), "value")
        sn.visible = False
        return pn.Column(pn.Row(self.cmb_on, self.cmb_lmax), pn.layout.Divider(), self.gal_on, gal,
                         pn.layout.Divider(), self.sn_on, sn)

    def step_parameters(self):
        note = pn.pane.Markdown(
            "<span style='font-size:12px'>σ8 via A_s(1+ε)²; H0 at fixed Ω_b, Ω_cdm; Ω_m via Ω_cdm; Ω_b and m_ν at "
            "fixed Ω_m; bias, magnification and IA parameters times (1+ε). A parameter with a zero fiducial "
            "cannot be stepped (use e.g. −1e-5).</span>")
        return pn.Column(self.vary, self.eps, self.hold, note)

    def step_run(self):
        save = pn.widgets.Button(name="Save spec", width=110)
        save.on_click(lambda e: self._save_spec())
        load_path = pn.widgets.TextInput(name="…or load a spec", placeholder=str(SPECS / "x.json"))
        load = pn.widgets.Button(name="Load", width=80)
        load.on_click(lambda e: self.load_spec(load_path.value))
        dry = pn.widgets.Button(name="Count points", width=130)
        dry.on_click(lambda e: self._dry())
        start = pn.widgets.Button(name="Start (or resume)", button_type="success", width=170)
        start.on_click(lambda e: self.start())
        stop = pn.widgets.Button(name="Stop", button_type="danger", width=90)
        stop.on_click(lambda e: self.stop())
        return pn.Column(self.name, self.output, pn.Row(self.workers, self.threads), self.mem,
                         pn.Row(dry, save), pn.Row(load_path, load), pn.Row(start, stop))

    # ================================================================== presets, n(z)
    def apply_preset(self, name):
        p = specmod.preset("model", name)
        c = p.get("cosmology", {})
        self.code.value = p.get("code", {}).get("name", self.code.value)
        self.H0.value = float(c.get("H0", 67.0))
        h = self.H0.value / 100
        if "omegab_h2" in c:
            c = {**c, "Omegab": c["omegab_h2"] / h ** 2}
        if "omegacdm_h2" in c:
            c = {**c, "Omegacdm": c["omegacdm_h2"] / h ** 2}
        self.Ob.value = float(c.get("Omegab", 0.05))
        self.om_nu.value = bool(p.get("omegam_includes_nu", True))
        if p.get("cmb", {}).get("lmax"):
            self.cmb_lmax.value = int(p["cmb"]["lmax"])
        if "Omegam" in c:
            self.om_kind.value, self.Om.value = "Ω_m (with ν)", float(c["Omegam"])
        else:
            self.om_kind.value, self.Om.value = "Ω_cdm", float(c.get("Omegacdm", 0.268565))
        if "sigma8" in c and "As" not in c:
            self.amp_kind.value, self.amp.value = "σ8", float(c["sigma8"])
        else:
            self.amp_kind.value, self.amp.value = "A_s", float(c.get("As", 2.1e-9))
        self.ns.value, self.tau.value = float(c.get("ns", 0.96)), float(c.get("tau", 0.058))
        self.mnu.value, self.w0.value, self.wa.value = float(c.get("mnu", 0.06)), float(c.get("w0", -1.0)), \
            float(c.get("wa", 0.0))
        self.nonlinear.value = p.get("nonlinear", {}).get("model", "mead2016")
        self.settings.value = json.dumps(p.get("model", {}).get("settings", {}), indent=1)
        rows = [{"name": k, "key": v.get("key", k), "index": v.get("index"), "value": v["value"],
                 "hold σ8": v.get("hold_sigma8", True)} for k, v in p.get("model", {}).get("parameters", {}).items()]
        self.model_params.value = pd.DataFrame(rows, columns=["name", "key", "index", "value", "hold σ8"])
        for k, w in self.ia.items():
            w.value = str(p.get("ia", {}).get(k, "")) if p.get("ia", {}).get(k) is not None else ""
        self.preset_note.object = p.get("_note", "")
        self._vary_default = p.get("vary", [])
        self.refresh_spec()
        self.vary.value = [v for v in self._vary_default if v in self.vary.options]

    def apply_survey(self, name):
        if not name:
            return
        s = specmod.preset("survey", name)
        g = s["galaxies"]
        self.gal_on.value = True
        self.set_nofz(g["nofz"])
        for k, v in s.get("source_terms", {}).items():
            self._extra_terms[k] = v
        self.taper.value = bool(g.get("taper"))
        self.bias_model.value = g.get("bias", {}).get("model", "polynomial")
        self.bias_vals.value = ", ".join(map(str, g.get("bias", {}).get("coeff") or g.get("bias", {}).get("values", [])))
        m = g.get("magnification") or {"model": "none"}
        self.mag_model.value = m.get("model", "polynomial_bM")
        self.mag_vals.value = ", ".join(map(str, m.get("coeff") or m.get("values") or []))
        self.zmean.value = g["z_mean"] if isinstance(g.get("z_mean"), str) else ", ".join(map(str, g.get("z_mean") or []))
        self.gal_lmax.value = int(g.get("lmax", 1500))
        for k, v in s.get("ia", {}).items():
            if k in self.ia:
                self.ia[k].value = str(v)
        self.ia_lum.value = g.get("ia_luminosity", True) is not False
        self.ia_growth.value = bool(g.get("ia_growth_fiducial"))
        self.refresh_spec()
        nb = [b + 1 for b in range(self._nbins)] if getattr(self, "_nbins", 0) else []
        self.gc_bins.value, self.wl_bins.value = nb, nb
        self.refresh_spec()
        self.vary.value = list(dict.fromkeys(list(self.vary.value)
                                             + [v for v in s.get("vary_nuisance", []) if v in self.vary.options]))

    def _upload_nofz(self, e):
        folder = ROOT / "outputs" / "gui" / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / Path(self.nofz_up.filename).name
        target.write_bytes(self.nofz_up.value)
        self.nofz.value = str(target)

    def set_nofz(self, nofz):
        if isinstance(nofz, dict):
            self.nofz_kind.value = "analytic (Euclid photo-z)"
            self.an_edges.value = ", ".join(f"{x:g}" for x in nofz["edges"])
            self.an_zmed.value, self.an_sigb.value = nofz.get("z_med", 0.9), nofz.get("sigma_b", 0.05)
            self.an_fout.value, self.an_z0.value = nofz.get("f_out", 0.1), nofz.get("z_0", 0.1)
            self.an_sig0.value = nofz.get("sigma_0", 0.05)
            self._an_extra = {k: nofz[k] for k in ("c_b", "z_b", "c_0", "z") if k in nofz}
        else:
            self.nofz_kind.value = "from a file"
            self.nofz.value = str(specmod.ROOT / nofz[1:]) if str(nofz).startswith("@") else str(nofz)
        self._read_nofz()

    def nofz_source(self):
        if self.nofz_kind.value.startswith("analytic"):
            return {"analytic": "euclid", "z_med": self.an_zmed.value, "edges": _float_list(self.an_edges.value),
                    "sigma_b": self.an_sigb.value, "f_out": self.an_fout.value, "z_0": self.an_z0.value,
                    "sigma_0": self.an_sig0.value, **self._an_extra}
        return self.nofz.value

    def _read_nofz(self):
        try:
            z, n = tracers.load_nofz(self.nofz_source())
        except Exception as err:                         # noqa: BLE001
            self.nofz_info.object = f"⚠ cannot read it: {err}"
            self._nbins = 0
            return
        self._nbins = n.shape[0]
        opts = list(range(1, n.shape[0] + 1))
        self.gc_bins.options, self.wl_bins.options = opts, opts
        if not self.gc_bins.value:
            self.gc_bins.value = opts
        if not self.wl_bins.value:
            self.wl_bins.value = opts
        zm = tracers.mean_z(z, n)
        self.nofz_info.object = (f"{n.shape[0]} bins, z from {z[0]:.3g} to {z[-1]:.3g}; mean redshifts "
                                 + ", ".join(f"{x:.2f}" for x in zm))

    def _add_model_param(self):
        df = self.model_params.value
        self.model_params.value = pd.concat([df, pd.DataFrame([{"name": "new", "key": "new", "index": None,
                                                                 "value": 1.0, "hold σ8": True}])], ignore_index=True)

    # ================================================================== spec
    def spec_dict(self) -> dict:
        try:
            settings = json.loads(self.settings.value or "{}")
        except json.JSONDecodeError as err:
            raise specmod.SpecError(f"code settings: not valid JSON ({err})") from err
        params = {}
        for _, r in self.model_params.value.iterrows():
            if not str(r["name"]).strip():
                continue
            p = {"key": str(r["key"] or r["name"]), "value": float(r["value"])}
            if r["index"] not in (None, "") and not (isinstance(r["index"], float) and np.isnan(r["index"])):
                p["index"] = int(r["index"])
            if not bool(r["hold σ8"]):
                p["hold_sigma8"] = False
            params[str(r["name"])] = p
        cosmo = {"H0": self.H0.value, "Omegab": self.Ob.value, "ns": self.ns.value, "tau": self.tau.value,
                 "mnu": self.mnu.value, "w0": self.w0.value, "wa": self.wa.value,
                 ("Omegacdm" if self.om_kind.value == "Ω_cdm" else "Omegam"): self.Om.value,
                 ("As" if self.amp_kind.value == "A_s" else "sigma8"): self.amp.value}
        d = {"name": self.name.value, "output": self.output.value,
             "code": {"name": self.code.value, "path": self.code_path.value or None,
                      "python": self.code_python.value or None},
             "cosmology": cosmo, "model": {"settings": settings, "parameters": params},
             "nonlinear": {"model": self.nonlinear.value,
                           **({"logT_AGN": self.logT.value} if "feedback" in self.nonlinear.value else {})},
             "cmb": {"enabled": self.cmb_on.value, "lmax": int(self.cmb_lmax.value)},
             "galaxies": {"enabled": self.gal_on.value},
             "supernovae": {"enabled": self.sn_on.value},
             "ia": {k: float(w.value) for k, w in self.ia.items() if w.value.strip() and self.gal_on.value},
             "vary": list(self.vary.value), "epsilons": _float_list(self.eps.value), "hold_sigma8": self.hold.value,
             "source_terms": {**self._extra_terms, "counts_redshift": self.rsd.value,
                              "counts_lensing": self.lensmag.value, "counts_velocity": self.doppler.value},
             "omegam_includes_nu": self.om_nu.value,
             "run": {"workers": self.workers.value, "threads": self.threads.value,
                     "memory_per_worker_gb": self.mem.value}}
        if self.gal_on.value:
            g = {"enabled": True, "nofz": self.nofz_source(), "clustering_bins": list(self.gc_bins.value) or "all",
                 "lensing_bins": list(self.wl_bins.value) or "all", "lmax": int(self.gal_lmax.value),
                 "taper": {"threshold": 1e-3, "sharpness": 50} if self.taper.value else None}
            if not self.ia_lum.value:
                g["ia_luminosity"] = False
            if self.ia_growth.value:
                g["ia_growth_fiducial"] = True
            vals = _float_list(self.bias_vals.value)
            g["bias"] = {"model": "polynomial", "coeff": vals} if self.bias_model.value == "polynomial" else \
                {"model": "per_bin", "values": vals}
            mv = _float_list(self.mag_vals.value)
            g["magnification"] = None if self.mag_model.value == "none" else (
                {"model": self.mag_model.value, "coeff": mv} if self.mag_model.value.startswith("polynomial")
                else {"model": "per_bin", "values": mv})
            if self.zmean.value.strip() == "centres":
                g["z_mean"] = "centres"
            elif self.zmean.value.strip():
                g["z_mean"] = _float_list(self.zmean.value)
            d["galaxies"] = g
        if self.sn_on.value:
            d["supernovae"] = {"enabled": True, "sample": self.sn_path.value if self.sn_kind.value == "file"
                               else {"survey": self.sn_kind.value, "dir": self.sn_path.value}}
        return d

    def _vary_options(self, d) -> list[str]:
        opts = ["sigma8", "H0", "Omegam", "Omegab", "ns", "mnu", "tau"]
        if d["cosmology"].get("w0", -1) != -1 or d["cosmology"].get("wa", 0) != 0:
            opts += ["w0", "wa"]
        opts += list(d["model"]["parameters"])
        opts += [k for k in ("AIA", "epsIA", "betaIA", "CIA") if k in d.get("ia", {})]
        if "logT_AGN" in d["nonlinear"]:
            opts.append("logT_AGN")
        g = d["galaxies"]
        if g.get("enabled"):
            if g.get("bias", {}).get("model") == "polynomial":
                opts += [f"b{i + 1}" for i in range(len(g["bias"].get("coeff", [])))]
            if (g.get("magnification") or {}).get("model", "").startswith("polynomial"):
                opts += [f"m{i + 1}" for i in range(len(g["magnification"].get("coeff", [])))]
        return opts

    def refresh_spec(self):
        try:
            d = self.spec_dict()
        except Exception as err:                         # noqa: BLE001
            self.spec_view.value = f"// {err}"
            return None
        opts = self._vary_options(d)
        if list(self.vary.options) != opts:
            keep = [v for v in self.vary.value if v in opts]
            self.vary.options = opts
            self.vary.value = keep
            d["vary"] = keep
        self.spec_view.value = json.dumps(d, indent=1)
        return d

    def spec(self) -> specmod.Spec | None:
        d = self.refresh_spec()
        if d is None:
            return None
        try:
            return specmod.Spec(d, base_dir=ROOT)
        except specmod.SpecError as err:
            self.notify(str(err), "error")
            return None

    def _save_spec(self):
        s = self.spec()
        if s is None:
            return
        SPECS.mkdir(parents=True, exist_ok=True)
        path = SPECS / f"{s.name}.json"
        path.write_text(json.dumps(s.raw, indent=1))
        self.notify(f"Saved {path}", "success")

    def load_spec(self, path):
        try:
            raw = json.loads(Path(path).expanduser().read_text())
            s = specmod.Spec(raw, base_dir=Path(path).expanduser().resolve().parent)
        except Exception as err:                         # noqa: BLE001
            return self.notify(f"Cannot load {path}: {err}", "error")
        d = s.d
        if raw.get("preset"):
            self.apply_preset(raw["preset"])
        c = dict(d["cosmology"])                         # physical densities -> Omega (as the presets)
        h = c["H0"] / 100
        if "omegab_h2" in c:
            c["Omegab"] = c.pop("omegab_h2") / h ** 2
        if "omegacdm_h2" in c:
            c["Omegacdm"] = c.pop("omegacdm_h2") / h ** 2
        d = {**d, "cosmology": c}
        self.code.value = d["code"]["name"]
        self.code_path.value = d["code"].get("path") or ""
        self.code_python.value = d["code"].get("python") or ""
        self.H0.value, self.Ob.value, self.ns.value = c["H0"], c["Omegab"], c["ns"]
        self.om_kind.value, self.Om.value = ("Ω_cdm", c["Omegacdm"]) if "Omegacdm" in c else ("Ω_m (with ν)", c["Omegam"])
        self.amp_kind.value, self.amp.value = ("A_s", c["As"]) if "As" in c else ("σ8", c["sigma8"])
        self.tau.value, self.mnu.value = c.get("tau", 0.058), c.get("mnu", 0.06)
        self.w0.value, self.wa.value = c.get("w0", -1.0), c.get("wa", 0.0)
        self.nonlinear.value = d["nonlinear"].get("model", "none")
        self.settings.value = json.dumps(d["model"].get("settings", {}), indent=1)
        self.model_params.value = pd.DataFrame(
            [{"name": k, "key": v.get("key", k), "index": v.get("index"), "value": v["value"],
              "hold σ8": v.get("hold_sigma8", True)} for k, v in d["model"].get("parameters", {}).items()],
            columns=["name", "key", "index", "value", "hold σ8"])
        self.cmb_on.value, self.cmb_lmax.value = d["cmb"]["enabled"], int(d["cmb"].get("lmax", 3000))
        g = d["galaxies"]
        self.gal_on.value = bool(g.get("enabled"))
        if g.get("enabled"):
            self.set_nofz(g["nofz"] if isinstance(g["nofz"], dict) else str(s.resolve(g["nofz"])))
            self.taper.value = bool(g.get("taper"))
            b = g.get("bias", {})
            self.bias_model.value = b.get("model", "polynomial")
            self.bias_vals.value = ", ".join(map(str, b.get("coeff") or b.get("values") or []))
            m = g.get("magnification") or {"model": "none"}
            self.mag_model.value = m.get("model", "polynomial_bM")
            self.mag_vals.value = ", ".join(map(str, m.get("coeff") or m.get("values") or []))
            self.zmean.value = g["z_mean"] if isinstance(g.get("z_mean"), str) else \
                ", ".join(map(str, g.get("z_mean") or []))
            self.gal_lmax.value = int(g.get("lmax", 1500))
            self.ia_lum.value = g.get("ia_luminosity", True) is not False
            self.ia_growth.value = bool(g.get("ia_growth_fiducial"))
        self.om_nu.value = bool(d.get("omegam_includes_nu", True))
        self._extra_terms = {k: v for k, v in d.get("source_terms", {}).items()
                             if k not in ("counts_redshift", "counts_lensing", "counts_velocity")}
        for k, w in self.ia.items():
            w.value = str(d.get("ia", {}).get(k, "")) if k in d.get("ia", {}) else ""
        self.name.value, self.output.value = s.name, str(s.output)
        self.eps.value = ", ".join(map(str, d["epsilons"]))
        self.hold.value = bool(d["hold_sigma8"])
        self.refresh_spec()
        self.vary.value = [v for v in d["vary"] if v in self.vary.options]
        self.notify(f"Loaded {path}", "success")

    # ================================================================== actions
    def _check_code(self):
        s = self.spec()
        if s is None:
            return
        try:
            g = Grid(s)
            g.book.mkdir(parents=True, exist_ok=True)
            cap = g._call("probe", s.state(), "probe")
        except Exception as err:                         # noqa: BLE001
            self.code_check.object = f"⚠ **Not usable:** {str(err)[-600:]}"
            return
        self.code_check.object = "✓ **Works.** " + ", ".join(f"{k}: {v}" for k, v in cap.items() if k != "keys")

    def _dry(self):
        s = self.spec()
        if s is None:
            return
        g = Grid(s)
        todo = g.todo()
        self.notify(f"{len(s.jobs())} points ({len(todo)} not on disk yet)", "info")

    def start(self):
        s = self.spec()
        if s is None:
            return
        key = str(s.output)
        if key in RUNNING and RUNNING[key][1].is_alive():
            self.grid = RUNNING[key][0]
            return self.notify("This grid is already running", "warning")
        g = Grid(s, log=lambda m: None)
        t = threading.Thread(target=self._run, args=(g,), daemon=True)
        RUNNING[key] = (g, t)
        self.grid = g
        t.start()
        self.notify(f"Started: {len(s.jobs())} points into {s.output}", "success")

    def _run(self, g):
        try:
            g.run()
        except Exception as err:                         # noqa: BLE001
            g.error = str(err)

    def stop(self):
        if self.grid is not None:
            self.grid.stop()
            self.notify("Stopping after the running points are killed", "warning")

    # ================================================================== status
    def tick(self):
        out = Path(self.grid.out if self.grid is not None else self.output.value).expanduser()
        status_file = out / ".gridmaker" / "status.json"
        err = getattr(self.grid, "error", None) if self.grid is not None else None
        if err:
            self.status.object = f"⚠ **The run stopped:** {err[-800:]}"
            return
        if not status_file.exists():
            return
        try:
            st = json.loads(status_file.read_text())
        except Exception:                                # noqa: BLE001
            return
        frac = st["done"] / max(st["total"], 1)
        self.progress.visible = True
        self.progress.value = int(100 * frac)
        eta = st.get("eta_seconds")
        live = time.time() - st.get("time", 0) < 10
        state = "finished" if st.get("finished") else ("running" if live else "stopped (Start resumes it)")
        self.status.object = (f"**{out.name}**: {st['done']}/{st['total']} points · {state}"
                              + (f" · about {eta / 60:.0f} min left" if eta and live and not st.get('finished') else "")
                              + (f" · ⚠ {len(st['failed'])} failed (Start retries them)" if st["failed"] else ""))
        self.running.object = "\n".join(f"- {r['param']} ε = {r['eps']:+g} · {r['seconds']:.0f} s"
                                        for r in st.get("running", [])) if live else ""
        logf = out / "grid_log.txt"
        if logf.exists():
            self.log.object = "```\n" + "\n".join(logf.read_text().splitlines()[-25:]) + "\n```"
        if (out / "grid_meta.json").exists() and st.get("finished"):
            ex = sorted((out / "examples").glob("*.json"))
            if ex:
                self.open_link.object = (f"<a href='/bobby?config={ex[0]}' target='_blank' style='background:"
                                         "#2e7d32;color:white;padding:8px 16px;border-radius:5px;text-decoration:none'>"
                                         "Open in Bobby</a> <span style='font-size:12px;color:#555'>(the grid's "
                                         "starter forecast; also listed in Bobby's step 1)</span>")
        self._preview(out)

    def _preview(self, out):
        f = out / "fiducial" / "unlensed" / "fiducial.npz"
        if not f.exists() or getattr(self, "_previewed", None) == (str(f), f.stat().st_mtime):
            return
        self._previewed = (str(f), f.stat().st_mtime)
        from bokeh.plotting import figure
        with np.load(f) as d:
            ls = d["ls"]
            figs = []
            for keys, title in ((["TxT", "ExE", "TxE"], "CMB (unlensed)"), (["PxP"], "CMB lensing"),
                                ([k for k in d.files if k.startswith("W") and k.split("x")[0] == k.split("x")[1]][:6],
                                 "galaxy autos")):
                keys = [k for k in keys if k in d.files]
                if not keys:
                    continue
                p = figure(height=240, sizing_mode="stretch_width", x_axis_type="log", y_axis_type="log", title=title,
                           tools="pan,wheel_zoom,reset,save")
                for k, col in zip(keys, ("#2f6d9e", "#d9822b", "#3a8f3a", "#a33", "#7a5ca8", "#555")):
                    y = np.abs(d[k])
                    p.line(ls, np.where(y > 0, y, np.nan), legend_label=k, color=col)
                p.legend.label_text_font_size = "9pt"
                figs.append(pn.pane.Bokeh(p))
        self.preview[:] = [pn.pane.Markdown("**Fiducial spectra** (D_ℓ as Bobby reads them)"),
                           pn.GridBox(*figs, ncols=min(3, len(figs)))]


def create_gridmaker():
    return GridMakerApp().template
