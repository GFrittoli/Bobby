"""The 'Make a grid' window (Qt): build a grid spec step by step, run it, open the grid in Bobby.

Left: 1 Code, 2 Model and cosmology, 3 Observables, 4 Parameters and steps, 5 Run.
Right: the run (progress, running points), a preview of the fiducial spectra,
'Open in Bobby' once the grid is finished, the log and the spec. The run is
bobby.gridmaker.runner.Grid in a background thread (each point its own
process); closing the window does not stop it, and starting again resumes it.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from ...gridmaker import spec as specmod
from ...gridmaker import tracers
from ...gridmaker.runner import Grid
from .qt import QtCore, QtGui, QtWidgets, Qt
from . import widgets as W

ROOT = Path(__file__).resolve().parents[3]
GRIDS = ROOT / "outputs" / "grids"
SPECS = ROOT / "configs" / "grids"
ICON = ROOT / "docs" / "bobby_icon.png"
RUNNING: dict = {}                       # output folder -> (Grid, thread): shared by every window
CODE_NOTES = {
    "camb": "CAMB's Python wrapper (pip install camb, or a CAMB folder). No intrinsic alignments.",
    "eftcamb": "An EFTCAMB folder (its camb/ Python package); model flags go in the model settings. "
               "Modified builds can also have intrinsic alignments (AIA, epsIA, betaIA).",
    "class": "A CLASS folder with its Python wrapper built (python/build/lib.*). Tabulated per-bin n(z) and "
             "IA need the Euclid-modified CLASS (selection = cosmosis, A_IA).",
    "hi_class": "A hi_class folder with its Python wrapper built. Give A_s (not sigma8); model parameters "
                "are elements of parameters_smg.",
}
OM_KINDS = ["Ω_cdm", "Ω_m (with ν)"]
NOFZ_KINDS = ["analytic (Euclid photo-z)", "from a file"]
PARAM_COLUMNS = ["name", "key", "index", "value", "hold σ8"]


def _float_list(text):
    return [float(x) for x in str(text).replace(",", " ").split()] if str(text).strip() else []


def _num(value, kind=float):
    try:
        return kind(float(value))
    except (TypeError, ValueError):
        return None


class GridMakerWindow(QtWidgets.QMainWindow):
    def __init__(self, bobby=None):
        super().__init__()
        self.bobby = bobby                       # the Bobby window (for 'Open in Bobby')
        self.setWindowTitle("Bobby · Make a grid")
        if ICON.exists():
            self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.toasts = W.Toasts(self)
        self.grid = None
        self._quiet = True                               # no spec refresh while building / loading
        self._nbins = 0
        self._extra_terms = {}
        self._an_extra = {"c_b": 1.0, "z_b": 0.0, "c_0": 1.0, "z": {"min": 0.001, "max": 2.501, "step": 0.001}}
        self._vary_default = []
        self._previewed = None
        self._build_widgets()
        self._build_layout()
        self._quiet = False
        self.apply_preset(specmod.DEFAULT_MODEL)          # the 10 analytic bins: the default
        self.apply_survey(specmod.DEFAULT_SURVEY)
        self.refresh_spec()
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.tick)
        self._timer.start(1500)
        self._refresh_timer = QtCore.QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self.refresh_spec)

    def notify(self, text, kind="info"):
        self.toasts.show(text, kind)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.toasts.place()

    def closeEvent(self, event):
        self._timer.stop()                               # the run (if any) goes on in its thread
        super().closeEvent(event)

    def showEvent(self, event):
        super().showEvent(event)
        self._timer.start(1500)

    # ================================================================== widgets
    def _build_widgets(self):
        self.code = W.Combo(list(specmod.CODES), "eftcamb")
        self.code_path = W.PathEdit(placeholder="/path/to/eftcamb or CLASS folder", mode="dir")
        self.code_python = W.PathEdit(placeholder="/path/to/python")
        self.code_note = W.hint("")
        self.code_check = W.label("")
        self.preset = W.Combo(list(specmod.presets("model")))
        self.preset_note = W.hint("")
        self.H0 = W.NumEdit(width=120)
        self.Ob = W.NumEdit(width=120)
        self.om_kind = W.Segmented(OM_KINDS)
        self.Om = W.NumEdit(width=120)
        self.ns = W.NumEdit(width=120)
        self.amp_kind = W.Segmented(["A_s", "σ8"])
        self.amp = W.NumEdit(width=150)
        self.tau = W.NumEdit(width=120)
        self.mnu = W.NumEdit(width=120)
        self.w0 = W.NumEdit(width=120)
        self.wa = W.NumEdit(width=120)
        self.om_nu = W.Check("Ω_m includes the massive neutrinos (off: Ω_m = Ω_b + Ω_cdm, as in the "
                                         "10-bin grids)")
        self.nonlinear = W.Combo(list(specmod.NONLINEAR))
        self.logT = W.NumEdit(7.8, width=120)
        self.settings = QtWidgets.QPlainTextEdit()
        self.settings.setMinimumHeight(140)
        font = self.settings.font()
        font.setFamily("monospace")
        font.setStyleHint(font.StyleHint.Monospace)
        self.settings.setFont(font)
        self.model_params = W.table(height=150)
        self.model_params.setColumnCount(len(PARAM_COLUMNS))
        self.model_params.setHorizontalHeaderLabels(PARAM_COLUMNS)
        self.cmb_on = QtWidgets.QCheckBox("CMB: T, E, φ")
        self.cmb_on.setChecked(True)
        self.cmb_lmax = W.NumEdit(3000, kind=int, width=120)
        self.gal_on = QtWidgets.QCheckBox("Galaxy clustering and lensing")
        self.survey = W.Combo({"(none)": "", **{k: k for k in specmod.presets("survey")}}, specmod.DEFAULT_SURVEY)
        self.nofz_kind = W.Segmented(NOFZ_KINDS)
        self.an_edges = QtWidgets.QLineEdit("0.001, 0.418, 0.560, 0.678, 0.789, 0.900, 1.019, 1.155, 1.324, 1.576, 2.500")
        self.an_zmed = W.NumEdit(0.9, width=90)
        self.an_sigb = W.NumEdit(0.05, width=90)
        self.an_fout = W.NumEdit(0.1, width=90)
        self.an_z0 = W.NumEdit(0.1, width=90)
        self.an_sig0 = W.NumEdit(0.05, width=90)
        self.nofz = W.PathEdit(placeholder="/path/to/nofz.txt", filters="n(z) tables (*.txt *.dat *.csv);;All (*)")
        self.nofz_info = W.hint("")
        self.gc_bins = W.CheckList()
        self.wl_bins = W.CheckList()
        self.taper = W.Check("tanh taper of each n(z)")
        self.taper.setChecked(True)
        self.bias_model = W.Combo({"polynomial b(z) = Σ c_k z^k": "polynomial", "one value per bin": "per_bin"})
        self.bias_vals = QtWidgets.QLineEdit()
        self.bias_vals.setPlaceholderText("1.33291, -0.72414, ...")
        self.mag_model = W.Combo({"s(z̄) polynomial": "polynomial_s", "s = (b_M(z̄)+2)/5, b_M polynomial": "polynomial_bM",
                                  "s per bin": "per_bin", "none": "none"})
        self.mag_vals = QtWidgets.QLineEdit()
        self.mag_vals.setPlaceholderText("-1.50685, 1.35034, ...")
        self.zmean = QtWidgets.QLineEdit()
        self.zmean.setPlaceholderText("0.29, 0.38, ... or centres")
        self.rsd = QtWidgets.QCheckBox("RSD")
        self.lensmag = W.Check("lensing magnification in the counts")
        self.doppler = W.Check("Doppler (velocity) term (CAMB)")
        for b in (self.rsd, self.lensmag, self.doppler):
            b.setChecked(True)
        self.ia = {k: QtWidgets.QLineEdit() for k in ("AIA", "epsIA", "betaIA", "CIA")}
        for k, w in self.ia.items():
            w.setPlaceholderText("off")
            w.setFixedWidth(90)
        self.ia_lum = W.Check("IA luminosity dependence (L/L*)^betaIA (off: L/L* = 1, betaIA has no "
                                          "effect)")
        self.ia_lum.setChecked(True)
        self.ia_growth = W.Check("IA growth D(z) of the fiducial at every point (some EFTCAMB builds run "
                                             "in one process)")
        self.gal_lmax = W.NumEdit(1500, kind=int, width=120)
        self.sn_on = QtWidgets.QCheckBox("Supernova luminosity distances")
        self.sn_kind = W.Combo({"DES-SN5YR folder": "des", "Pantheon+ folder": "pantheon",
                                "a file of redshifts (.npy/.txt)": "file"})
        self.sn_path = W.PathEdit(placeholder="/path/to/DES-SN5YR", mode="dir")
        self.vary = W.CheckList()
        self.eps = QtWidgets.QLineEdit("-0.03, -0.018, -0.006, -0.003, 0.003, 0.006, 0.018, 0.03")
        self.hold = W.Check("hold σ8 fixed when stepping (A_s rescaled)")
        self.hold.setChecked(True)
        self.name = QtWidgets.QLineEdit("my_grid")
        self.output = W.PathEdit(str(GRIDS / "my_grid"), mode="dir")
        self.workers = QtWidgets.QLineEdit("auto")
        self.workers.setToolTip("auto: as many as fit in the memory (one until the first has finished)")
        self.threads = QtWidgets.QLineEdit("auto")
        self.mem = QtWidgets.QLineEdit("auto")
        for w in (self.workers, self.threads, self.mem):
            w.setFixedWidth(120)
        self.spec_view = QtWidgets.QPlainTextEdit()
        self.spec_view.setReadOnly(True)
        self.spec_view.setFont(font)
        self.spec_view.setMinimumHeight(380)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(font)
        self.log.setMinimumHeight(260)

        # every input refreshes the spec (and the parameters that can be varied)
        refresh = self._schedule_refresh
        for w in (self.code, self.preset, self.nonlinear, self.survey, self.bias_model, self.mag_model, self.sn_kind):
            w.changed.connect(refresh)
        for w in (self.om_kind, self.amp_kind):
            w.changed.connect(refresh)
        for w in (self.H0, self.Ob, self.Om, self.ns, self.amp, self.tau, self.mnu, self.w0, self.wa, self.logT,
                  self.cmb_lmax, self.gal_lmax):
            w.committed.connect(refresh)
        for w in (self.code_path, self.code_python, self.sn_path, self.output):
            w.committed.connect(refresh)
        for w in (self.om_nu, self.cmb_on, self.gal_on, self.taper, self.rsd, self.lensmag, self.doppler,
                  self.ia_lum, self.ia_growth, self.sn_on, self.hold):
            w.toggled.connect(refresh)
        for w in (self.bias_vals, self.mag_vals, self.zmean, self.eps, self.workers, self.threads, self.mem,
                  *self.ia.values()):
            w.editingFinished.connect(refresh)
        for w in (self.gc_bins, self.wl_bins, self.vary):
            w.changed.connect(refresh)
        self.settings.textChanged.connect(refresh)
        self.model_params.itemChanged.connect(refresh)
        self.code.changed.connect(lambda v: self._code_note())
        self.name.editingFinished.connect(self._name_changed)
        self.nofz.committed.connect(lambda v: self._read_nofz())
        self.nofz_kind.changed.connect(lambda v: (self._nofz_visibility(), self._read_nofz()))
        for w in (self.an_zmed, self.an_sigb, self.an_fout, self.an_z0, self.an_sig0):
            w.committed.connect(lambda v: self._read_nofz())
        self.an_edges.editingFinished.connect(self._read_nofz)
        self.preset.changed.connect(lambda v: self.preset_note.setText(
            json.loads((specmod.PRESETS / f"model_{v}.json").read_text()).get("_note", "")))
        self._code_note()

    def _schedule_refresh(self, *_):
        if not self._quiet:
            self._refresh_timer.start(150)

    def _name_changed(self):
        if Path(self.output.text()).parent == GRIDS:
            self.output.setText(str(GRIDS / self.name.text()))
        self._schedule_refresh()

    def _code_note(self):
        self.code_note.setText(CODE_NOTES[self.code.value()])

    # ================================================================== layout
    def _build_layout(self):
        self.steps = QtWidgets.QToolBox()
        for k, (title, body) in enumerate([("Code", self.step_code()), ("Model and cosmology", self.step_model()),
                                           ("Observables", self.step_observables()),
                                           ("Parameters and steps", self.step_parameters()), ("Run", self.step_run())]):
            page = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(page)
            lay.setContentsMargins(4, 4, 8, 4)
            lay.addWidget(body)
            lay.addStretch(1)
            self.steps.addItem(W.scrolled(page), f"{k + 1}  {title}")
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 6, 6)
        ll.addWidget(self.steps)
        left.setMinimumWidth(430)

        self.status = W.label("<i>Set up the grid on the left, then <b>Start</b> in step 5.</i>")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMinimumHeight(20)
        self.progress.hide()
        self.running = W.label("")
        self.open_box = W.row(W.button("Open in Bobby", self._open_in_bobby, kind="success"),
                              W.hint("the grid's starter forecast; also listed in Bobby's step 1"))
        self.open_box.hide()
        self.preview = W.Plot(height=300)
        self.preview.hide()
        self.preview_title = W.label("<b>Fiducial spectra</b> (D_ℓ as Bobby reads them)")
        self.preview_title.hide()
        log_card = W.Collapsible("Log", collapsed=True).add(self.log)
        spec_card = W.Collapsible("Spec (what is saved and run)", collapsed=True).add(self.spec_view)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(10, 8, 10, 8)
        for w in (W.label("<h2>Run</h2>"), self.status, self.progress, self.running, self.open_box,
                  self.preview_title, self.preview, log_card, spec_card):
            rl.addWidget(w)
        rl.addStretch(1)

        bar = QtWidgets.QToolBar("Main")
        bar.setMovable(False)
        title = QtWidgets.QLabel("<b style='font-size:15px'>Bobby · Make a grid</b>")
        title.setContentsMargins(8, 0, 8, 0)
        bar.addWidget(title)
        spacer = QtWidgets.QWidget()
        spacer.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        bar.addWidget(spacer)
        bar.addWidget(W.button("← Fisher forecasts", self._show_bobby))
        self.addToolBar(bar)

        split = QtWidgets.QSplitter()
        split.addWidget(left)
        split.addWidget(W.scrolled(right))
        split.setStretchFactor(1, 1)
        split.setSizes([470, 900])
        self.setCentralWidget(split)
        self.resize(1400, 900)

    # ================================================================== steps
    def step_code(self):
        return W.column(W.labeled("Code", self.code), self.code_note, W.labeled("Folder of the build", self.code_path),
                        W.labeled("Python for this build (empty: this one)", self.code_python),
                        W.row(W.button("Check the code", self._check_code, kind="primary")), self.code_check)

    def step_model(self):
        return W.column(
            W.row(W.labeled("Model preset", self.preset),
                  W.button("Use this preset", lambda: self.apply_preset(self.preset.value()))),
            self.preset_note, W.divider(), W.heading("Cosmology (the fiducial)"),
            W.row(W.labeled("H0", self.H0), W.labeled("Ω_b", self.Ob)), self.om_kind, W.labeled("value", self.Om),
            self.amp_kind, W.labeled("value", self.amp), W.row(W.labeled("n_s", self.ns), W.labeled("τ", self.tau)),
            W.row(W.labeled("Σm_ν [eV]", self.mnu), W.labeled("w0", self.w0), W.labeled("wa", self.wa)), self.om_nu,
            W.labeled("Non-linear P(k)", self.nonlinear), W.labeled("log T_AGN (mead2020_feedback)", self.logT),
            W.divider(), W.heading("Code settings (passed to the code as they are: EFTCAMB flags, hi_class keys, …)"),
            self.settings,
            W.label("<b>Model parameters</b> (can be varied; <i>key</i>: the code's name, <i>index</i>: element of a "
                    "list-valued key such as parameters_smg)"),
            self.model_params, W.row(W.button("Add a model parameter", self._add_model_param),
                                     W.button("Remove the selected one", self._remove_model_param)))

    def step_observables(self):
        self.analytic = W.column(W.labeled("Bin edges", self.an_edges),
                                 W.row(W.labeled("z_med", self.an_zmed), W.labeled("σ_b (photo-z)", self.an_sigb),
                                       W.labeled("outliers f_out", self.an_fout)),
                                 W.row(W.labeled("z_0 (outliers)", self.an_z0), W.labeled("σ_0 (outliers)", self.an_sig0)))
        self.from_file = W.labeled("n(z) file (columns z, n_1, ..., n_N)", self.nofz)
        self._nofz_visibility()
        self.gal = W.column(
            W.row(W.labeled("Survey preset", self.survey),
                  W.button("Use this survey", lambda: self.apply_survey(self.survey.value()))),
            W.heading("n(z)"), self.nofz_kind, self.analytic, self.from_file, self.nofz_info,
            W.labeled("Clustering bins", self.gc_bins), W.labeled("Lensing bins", self.wl_bins), self.taper,
            W.labeled("Galaxy bias", self.bias_model), W.labeled("coefficients (or per-bin values)", self.bias_vals),
            W.labeled("Magnification", self.mag_model), W.labeled("coefficients (or per-bin s)", self.mag_vals),
            W.labeled("Bin redshifts z̄ (empty: mean of each n(z); 'centres': mid-points of the edges)", self.zmean),
            W.row(self.rsd, self.lensmag), self.doppler, W.label("Intrinsic alignments (eNLA; empty = off)"),
            W.row(*[W.labeled(k, w) for k, w in self.ia.items()]), self.ia_lum, self.ia_growth,
            W.labeled("ℓ_max", self.gal_lmax))
        self.gal_on.toggled.connect(self.gal.setVisible)
        self.gal.setVisible(self.gal_on.isChecked())
        self.sn_box = W.column(W.labeled("Supernova redshifts", self.sn_kind), W.labeled("Folder or file", self.sn_path))
        self.sn_on.toggled.connect(self.sn_box.setVisible)
        self.sn_box.hide()
        return W.column(W.row(self.cmb_on, W.labeled("ℓ_max", self.cmb_lmax)), W.divider(), self.gal_on, self.gal,
                        W.divider(), self.sn_on, self.sn_box)

    def _nofz_visibility(self):
        analytic = self.nofz_kind.value().startswith("analytic")
        if hasattr(self, "analytic"):
            self.analytic.setVisible(analytic)
            self.from_file.setVisible(not analytic)

    def step_parameters(self):
        return W.column(W.labeled("Parameters to vary", self.vary), W.labeled("Steps ε (θ → θ(1+ε))", self.eps),
                        self.hold,
                        W.hint("σ8 via A_s(1+ε)²; H0 at fixed Ω_b, Ω_cdm; Ω_m via Ω_cdm; Ω_b and m_ν at fixed Ω_m; "
                               "bias, magnification and IA parameters times (1+ε). A parameter with a zero fiducial "
                               "cannot be stepped (use e.g. −1e-5)."))

    def step_run(self):
        load_path = W.PathEdit(placeholder=str(SPECS / "x.json"), filters="Grid specs (*.json)")
        return W.column(W.labeled("Grid name", self.name), W.labeled("Grid folder", self.output),
                        W.row(W.labeled("Points at once", self.workers), W.labeled("Threads per point", self.threads)),
                        W.labeled("GB per point (auto: measured)", self.mem),
                        W.row(W.button("Count points", self._dry), W.button("Save spec", self._save_spec)),
                        W.labeled("…or load a spec", load_path),
                        W.row(W.button("Load", lambda: self.load_spec(load_path.text()))),
                        W.row(W.button("Start (or resume)", self.start, kind="success"),
                              W.button("Stop", self.stop, kind="danger")))

    # ================================================================== presets, n(z), model table
    def _set_params_table(self, rows):
        t = self.model_params
        t.blockSignals(True)
        t.setRowCount(0)
        for r in rows:
            self._append_param_row(r)
        t.blockSignals(False)

    def _append_param_row(self, r):
        t = self.model_params
        i = t.rowCount()
        t.insertRow(i)
        for j, c in enumerate(PARAM_COLUMNS):
            it = QtWidgets.QTableWidgetItem()
            if c == "hold σ8":
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                it.setCheckState(Qt.CheckState.Checked if r.get(c, True) else Qt.CheckState.Unchecked)
            else:
                v = r.get(c)
                it.setText("" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v))
            t.setItem(i, j, it)

    def _param_rows(self):
        t = self.model_params
        rows = []
        for i in range(t.rowCount()):
            r = {}
            for j, c in enumerate(PARAM_COLUMNS):
                it = t.item(i, j)
                r[c] = (it.checkState() == Qt.CheckState.Checked) if c == "hold σ8" else (it.text() if it else "")
            rows.append(r)
        return rows

    def _add_model_param(self):
        self._append_param_row({"name": "new", "key": "new", "index": None, "value": 1.0, "hold σ8": True})
        self._schedule_refresh()

    def _remove_model_param(self):
        r = self.model_params.currentRow()
        if r >= 0:
            self.model_params.removeRow(r)
            self._schedule_refresh()

    def apply_preset(self, name):
        p = specmod.preset("model", name)
        c = p.get("cosmology", {})
        self._quiet = True
        self.code.set_value(p.get("code", {}).get("name", self.code.value()))
        self._code_note()
        self.H0.set_value(float(c.get("H0", 67.0)))
        h = self.H0.value() / 100
        if "omegab_h2" in c:
            c = {**c, "Omegab": c["omegab_h2"] / h ** 2}
        if "omegacdm_h2" in c:
            c = {**c, "Omegacdm": c["omegacdm_h2"] / h ** 2}
        self.Ob.set_value(float(c.get("Omegab", 0.05)))
        self.om_nu.setChecked(bool(p.get("omegam_includes_nu", True)))
        if p.get("cmb", {}).get("lmax"):
            self.cmb_lmax.set_value(int(p["cmb"]["lmax"]))
        if "Omegam" in c:
            self.om_kind.set_value(OM_KINDS[1])
            self.Om.set_value(float(c["Omegam"]))
        else:
            self.om_kind.set_value(OM_KINDS[0])
            self.Om.set_value(float(c.get("Omegacdm", 0.268565)))
        if "sigma8" in c and "As" not in c:
            self.amp_kind.set_value("σ8")
            self.amp.set_value(float(c["sigma8"]))
        else:
            self.amp_kind.set_value("A_s")
            self.amp.set_value(float(c.get("As", 2.1e-9)))
        self.ns.set_value(float(c.get("ns", 0.96)))
        self.tau.set_value(float(c.get("tau", 0.058)))
        self.mnu.set_value(float(c.get("mnu", 0.06)))
        self.w0.set_value(float(c.get("w0", -1.0)))
        self.wa.set_value(float(c.get("wa", 0.0)))
        self.nonlinear.set_value(p.get("nonlinear", {}).get("model", "mead2016"))
        self.settings.setPlainText(json.dumps(p.get("model", {}).get("settings", {}), indent=1))
        self._set_params_table([{"name": k, "key": v.get("key", k), "index": v.get("index"), "value": v["value"],
                                 "hold σ8": v.get("hold_sigma8", True)}
                                for k, v in p.get("model", {}).get("parameters", {}).items()])
        for k, w in self.ia.items():
            w.setText(str(p.get("ia", {}).get(k, "")) if p.get("ia", {}).get(k) is not None else "")
        self.preset.set_value(name)
        self.preset_note.setText(p.get("_note", ""))
        self._vary_default = p.get("vary", [])
        self._quiet = False
        self.refresh_spec()
        self.vary.set_value([v for v in self._vary_default if v in self.vary.options()])
        self.refresh_spec()

    def apply_survey(self, name):
        if not name:
            return
        s = specmod.preset("survey", name)
        g = s["galaxies"]
        self._quiet = True
        self.gal_on.setChecked(True)
        self.set_nofz(g["nofz"])
        for k, v in s.get("source_terms", {}).items():
            self._extra_terms[k] = v
        self.taper.setChecked(bool(g.get("taper")))
        self.bias_model.set_value(g.get("bias", {}).get("model", "polynomial"))
        self.bias_vals.setText(", ".join(map(str, g.get("bias", {}).get("coeff") or g.get("bias", {}).get("values", []))))
        m = g.get("magnification") or {"model": "none"}
        self.mag_model.set_value(m.get("model", "polynomial_bM"))
        self.mag_vals.setText(", ".join(map(str, m.get("coeff") or m.get("values") or [])))
        self.zmean.setText(g["z_mean"] if isinstance(g.get("z_mean"), str) else
                           ", ".join(map(str, g.get("z_mean") or [])))
        self.gal_lmax.set_value(int(g.get("lmax", 1500)))
        for k, v in s.get("ia", {}).items():
            if k in self.ia:
                self.ia[k].setText(str(v))
        self.ia_lum.setChecked(g.get("ia_luminosity", True) is not False)
        self.ia_growth.setChecked(bool(g.get("ia_growth_fiducial")))
        self.survey.set_value(name)
        nb = [b + 1 for b in range(self._nbins)] if self._nbins else []
        self.gc_bins.set_value(nb)
        self.wl_bins.set_value(nb)
        self._quiet = False
        self.refresh_spec()
        self.vary.set_value(list(dict.fromkeys(self.vary.value()
                                               + [v for v in s.get("vary_nuisance", []) if v in self.vary.options()])))
        self.refresh_spec()

    def set_nofz(self, nofz):
        if isinstance(nofz, dict):
            self.nofz_kind.set_value(NOFZ_KINDS[0])
            self.an_edges.setText(", ".join(f"{x:g}" for x in nofz["edges"]))
            self.an_zmed.set_value(nofz.get("z_med", 0.9))
            self.an_sigb.set_value(nofz.get("sigma_b", 0.05))
            self.an_fout.set_value(nofz.get("f_out", 0.1))
            self.an_z0.set_value(nofz.get("z_0", 0.1))
            self.an_sig0.set_value(nofz.get("sigma_0", 0.05))
            self._an_extra = {k: nofz[k] for k in ("c_b", "z_b", "c_0", "z") if k in nofz}
        else:
            self.nofz_kind.set_value(NOFZ_KINDS[1])
            self.nofz.setText(str(specmod.ROOT / nofz[1:]) if str(nofz).startswith("@") else str(nofz))
        self._nofz_visibility()
        self._read_nofz()

    def nofz_source(self):
        if self.nofz_kind.value().startswith("analytic"):
            return {"analytic": "euclid", "z_med": self.an_zmed.value(), "edges": _float_list(self.an_edges.text()),
                    "sigma_b": self.an_sigb.value(), "f_out": self.an_fout.value(), "z_0": self.an_z0.value(),
                    "sigma_0": self.an_sig0.value(), **self._an_extra}
        return self.nofz.text()

    def _read_nofz(self):
        try:
            z, n = tracers.load_nofz(self.nofz_source())
        except Exception as err:                         # noqa: BLE001
            self.nofz_info.setText(f"⚠ cannot read it: {err}")
            self._nbins = 0
            return
        self._nbins = n.shape[0]
        opts = list(range(1, n.shape[0] + 1))
        for w in (self.gc_bins, self.wl_bins):
            keep = [v for v in w.value() if v in opts]
            w.set_options(opts, keep or opts)
        zm = tracers.mean_z(z, n)
        self.nofz_info.setText(f"{n.shape[0]} bins, z from {z[0]:.3g} to {z[-1]:.3g}; mean redshifts "
                               + ", ".join(f"{x:.2f}" for x in zm))
        self._schedule_refresh()

    # ================================================================== spec
    def spec_dict(self) -> dict:
        try:
            settings = json.loads(self.settings.toPlainText() or "{}")
        except json.JSONDecodeError as err:
            raise specmod.SpecError(f"code settings: not valid JSON ({err})") from err
        params = {}
        for r in self._param_rows():
            if not str(r["name"]).strip():
                continue
            value = _num(r["value"])
            if value is None:
                raise specmod.SpecError(f"model parameter {r['name']}: the value must be a number")
            p = {"key": str(r["key"] or r["name"]), "value": value}
            if str(r["index"]).strip() not in ("", "None", "nan"):
                p["index"] = _num(r["index"], int)
            if not bool(r["hold σ8"]):
                p["hold_sigma8"] = False
            params[str(r["name"])] = p
        om_cdm = self.om_kind.value() == OM_KINDS[0]
        cosmo = {"H0": self.H0.value(), "Omegab": self.Ob.value(), "ns": self.ns.value(), "tau": self.tau.value(),
                 "mnu": self.mnu.value(), "w0": self.w0.value(), "wa": self.wa.value(),
                 ("Omegacdm" if om_cdm else "Omegam"): self.Om.value(),
                 ("As" if self.amp_kind.value() == "A_s" else "sigma8"): self.amp.value()}
        gal_on = self.gal_on.isChecked()
        d = {"name": self.name.text(), "output": self.output.text(),
             "code": {"name": self.code.value(), "path": self.code_path.text() or None,
                      "python": self.code_python.text() or None},
             "cosmology": cosmo, "model": {"settings": settings, "parameters": params},
             "nonlinear": {"model": self.nonlinear.value(),
                           **({"logT_AGN": self.logT.value()} if "feedback" in self.nonlinear.value() else {})},
             "cmb": {"enabled": self.cmb_on.isChecked(), "lmax": int(self.cmb_lmax.value() or 3000)},
             "galaxies": {"enabled": gal_on},
             "supernovae": {"enabled": self.sn_on.isChecked()},
             "ia": {k: float(w.text()) for k, w in self.ia.items() if w.text().strip() and gal_on},
             "vary": list(self.vary.value()), "epsilons": _float_list(self.eps.text()),
             "hold_sigma8": self.hold.isChecked(),
             "source_terms": {**self._extra_terms, "counts_redshift": self.rsd.isChecked(),
                              "counts_lensing": self.lensmag.isChecked(), "counts_velocity": self.doppler.isChecked()},
             "omegam_includes_nu": self.om_nu.isChecked(),
             "run": {"workers": self.workers.text(), "threads": self.threads.text(),
                     "memory_per_worker_gb": self.mem.text()}}
        if gal_on:
            g = {"enabled": True, "nofz": self.nofz_source(), "clustering_bins": list(self.gc_bins.value()) or "all",
                 "lensing_bins": list(self.wl_bins.value()) or "all", "lmax": int(self.gal_lmax.value() or 1500),
                 "taper": {"threshold": 1e-3, "sharpness": 50} if self.taper.isChecked() else None}
            if not self.ia_lum.isChecked():
                g["ia_luminosity"] = False
            if self.ia_growth.isChecked():
                g["ia_growth_fiducial"] = True
            vals = _float_list(self.bias_vals.text())
            g["bias"] = {"model": "polynomial", "coeff": vals} if self.bias_model.value() == "polynomial" else \
                {"model": "per_bin", "values": vals}
            mv = _float_list(self.mag_vals.text())
            mm = self.mag_model.value()
            g["magnification"] = None if mm == "none" else (
                {"model": mm, "coeff": mv} if mm.startswith("polynomial") else {"model": "per_bin", "values": mv})
            if self.zmean.text().strip() == "centres":
                g["z_mean"] = "centres"
            elif self.zmean.text().strip():
                g["z_mean"] = _float_list(self.zmean.text())
            d["galaxies"] = g
        if self.sn_on.isChecked():
            d["supernovae"] = {"enabled": True, "sample": self.sn_path.text() if self.sn_kind.value() == "file"
                               else {"survey": self.sn_kind.value(), "dir": self.sn_path.text()}}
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
        if self._quiet:
            return None
        try:
            d = self.spec_dict()
        except Exception as err:                         # noqa: BLE001
            self.spec_view.setPlainText(f"// {err}")
            return None
        opts = self._vary_options(d)
        if self.vary.options() != opts:
            keep = [v for v in self.vary.value() if v in opts]
            self.vary.set_options(opts, keep)
            d["vary"] = keep
        self.spec_view.setPlainText(json.dumps(d, indent=1))
        return d

    def spec(self) -> specmod.Spec | None:
        d = self.refresh_spec()
        if d is None:
            self.notify("The spec is not valid: see the Spec card", "error")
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
        path = QtWidgets.QFileDialog.getSaveFileName(self, "Save the spec", str(SPECS / f"{s.name}.json"),
                                                     "Grid specs (*.json)")[0]
        if not path:
            return
        Path(path).write_text(json.dumps(s.raw, indent=1))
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
        self._quiet = True
        self.code.set_value(d["code"]["name"])
        self._code_note()
        self.code_path.setText(d["code"].get("path") or "")
        self.code_python.setText(d["code"].get("python") or "")
        self.H0.set_value(c["H0"])
        self.Ob.set_value(c["Omegab"])
        self.ns.set_value(c["ns"])
        if "Omegacdm" in c:
            self.om_kind.set_value(OM_KINDS[0])
            self.Om.set_value(c["Omegacdm"])
        else:
            self.om_kind.set_value(OM_KINDS[1])
            self.Om.set_value(c["Omegam"])
        if "As" in c:
            self.amp_kind.set_value("A_s")
            self.amp.set_value(c["As"])
        else:
            self.amp_kind.set_value("σ8")
            self.amp.set_value(c["sigma8"])
        self.tau.set_value(c.get("tau", 0.058))
        self.mnu.set_value(c.get("mnu", 0.06))
        self.w0.set_value(c.get("w0", -1.0))
        self.wa.set_value(c.get("wa", 0.0))
        self.nonlinear.set_value(d["nonlinear"].get("model", "none"))
        self.settings.setPlainText(json.dumps(d["model"].get("settings", {}), indent=1))
        self._set_params_table([{"name": k, "key": v.get("key", k), "index": v.get("index"), "value": v["value"],
                                 "hold σ8": v.get("hold_sigma8", True)}
                                for k, v in d["model"].get("parameters", {}).items()])
        self.cmb_on.setChecked(d["cmb"]["enabled"])
        self.cmb_lmax.set_value(int(d["cmb"].get("lmax", 3000)))
        g = d["galaxies"]
        self.gal_on.setChecked(bool(g.get("enabled")))
        if g.get("enabled"):
            self.set_nofz(g["nofz"] if isinstance(g["nofz"], dict) else str(s.resolve(g["nofz"])))
            self.taper.setChecked(bool(g.get("taper")))
            b = g.get("bias", {})
            self.bias_model.set_value(b.get("model", "polynomial"))
            self.bias_vals.setText(", ".join(map(str, b.get("coeff") or b.get("values") or [])))
            m = g.get("magnification") or {"model": "none"}
            self.mag_model.set_value(m.get("model", "polynomial_bM"))
            self.mag_vals.setText(", ".join(map(str, m.get("coeff") or m.get("values") or [])))
            self.zmean.setText(g["z_mean"] if isinstance(g.get("z_mean"), str) else
                               ", ".join(map(str, g.get("z_mean") or [])))
            self.gal_lmax.set_value(int(g.get("lmax", 1500)))
            self.ia_lum.setChecked(g.get("ia_luminosity", True) is not False)
            self.ia_growth.setChecked(bool(g.get("ia_growth_fiducial")))
            cb = g.get("clustering_bins")
            wb = g.get("lensing_bins")
            if isinstance(cb, list):
                self.gc_bins.set_value(cb)
            if isinstance(wb, list):
                self.wl_bins.set_value(wb)
        self.om_nu.setChecked(bool(d.get("omegam_includes_nu", True)))
        self._extra_terms = {k: v for k, v in d.get("source_terms", {}).items()
                             if k not in ("counts_redshift", "counts_lensing", "counts_velocity")}
        for k, w in self.ia.items():
            w.setText(str(d.get("ia", {}).get(k, "")) if k in d.get("ia", {}) else "")
        sn = d.get("supernovae", {})
        self.sn_on.setChecked(bool(sn.get("enabled")))
        if sn.get("enabled"):
            sample = sn.get("sample")
            if isinstance(sample, dict):
                self.sn_kind.set_value(sample.get("survey", "des"))
                self.sn_path.setText(sample.get("dir", ""))
            else:
                self.sn_kind.set_value("file")
                self.sn_path.setText(str(sample))
        self.name.setText(s.name)
        self.output.setText(str(s.output))
        self.eps.setText(", ".join(map(str, d["epsilons"])))
        self.hold.setChecked(bool(d["hold_sigma8"]))
        self._quiet = False
        self.refresh_spec()
        self.vary.set_value([v for v in d["vary"] if v in self.vary.options()])
        self.refresh_spec()
        self.notify(f"Loaded {path}", "success")

    # ================================================================== actions
    def _check_code(self):
        s = self.spec()
        if s is None:
            return
        self.code_check.setText("Checking…")

        def probe():
            g = Grid(s)
            g.book.mkdir(parents=True, exist_ok=True)
            return g._call("probe", s.state(), "probe")
        W.run_async(probe,
                    lambda cap: self.code_check.setText("✓ <b>Works.</b> " + ", ".join(
                        f"{k}: {v}" for k, v in cap.items() if k != "keys")),
                    lambda err: self.code_check.setText(f"⚠ <b>Not usable:</b> {str(err)[-600:]}"))

    def _dry(self):
        s = self.spec()
        if s is None:
            return
        todo = Grid(s).todo()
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
        self._previewed = None
        t.start()
        self.notify(f"Started: {len(s.jobs())} points into {s.output}", "success")

    @staticmethod
    def _run(g):
        try:
            g.run()
        except Exception as err:                         # noqa: BLE001
            g.error = str(err)

    def stop(self):
        if self.grid is not None:
            self.grid.stop()
            self.notify("Stopping after the running points are killed", "warning")

    def _show_bobby(self):
        if self.bobby is None:
            from .app import MainWindow
            self.bobby = MainWindow()
            self.bobby.gridmaker = self
        self.bobby.show()
        self.bobby.raise_()
        self.bobby.activateWindow()

    def _open_in_bobby(self):
        ex = getattr(self, "_example", None)
        if ex is None:
            return
        self._show_bobby()
        self.bobby.open_config(ex)

    # ================================================================== status
    def tick(self):
        out = Path(self.grid.out if self.grid is not None else self.output.text()).expanduser()
        status_file = out / ".gridmaker" / "status.json"
        err = getattr(self.grid, "error", None) if self.grid is not None else None
        if err:
            self.status.setText(f"⚠ <b>The run stopped:</b> {err[-800:]}")
            return
        if not status_file.exists():
            return
        try:
            st = json.loads(status_file.read_text())
        except Exception:                                # noqa: BLE001
            return
        frac = st["done"] / max(st["total"], 1)
        self.progress.show()
        self.progress.setValue(int(100 * frac))
        eta = st.get("eta_seconds")
        live = time.time() - st.get("time", 0) < 10
        state = "finished" if st.get("finished") else ("running" if live else "stopped (Start resumes it)")
        self.status.setText(f"<b>{out.name}</b>: {st['done']}/{st['total']} points · {state}"
                            + (f" · about {eta / 60:.0f} min left" if eta and live and not st.get('finished') else "")
                            + (f" · ⚠ {len(st['failed'])} failed (Start retries them)" if st["failed"] else ""))
        self.running.setText("<br>".join(f"• {r['param']} ε = {r['eps']:+g} · {r['seconds']:.0f} s"
                                         for r in st.get("running", [])) if live else "")
        now = ", ".join(f"{r['param']} {r['eps']:+g}" for r in st.get("running", [])) if live else ""
        self.progress.setFormat(f"{st['done']} of {st['total']} points"
                                + (f" · computing {now}" if now else f" · {state}")
                                + (f" · ~{eta / 60:.0f} min left" if eta and live and not st.get("finished") else ""))
        logf = out / "grid_log.txt"
        if logf.exists():
            text = "\n".join(logf.read_text().splitlines()[-25:])
            if text != self.log.toPlainText():
                self.log.setPlainText(text)
        if (out / "grid_meta.json").exists() and st.get("finished"):
            ex = sorted((out / "examples").glob("*.json"))
            if ex:
                self._example = ex[0]
                self.open_box.show()
        self._preview(out)

    def _preview(self, out):
        f = out / "fiducial" / "unlensed" / "fiducial.npz"
        if not f.exists() or self._previewed == (str(f), f.stat().st_mtime):
            return
        self._previewed = (str(f), f.stat().st_mtime)
        fig = self.preview.new()
        with np.load(f) as d:
            ls = d["ls"]
            panels = []
            for keys, title in ((["TxT", "ExE", "TxE"], "CMB (unlensed)"), (["PxP"], "CMB lensing"),
                                ([k for k in d.files if k.startswith("W") and k.split("x")[0] == k.split("x")[1]][:6],
                                 "galaxy autos")):
                keys = [k for k in keys if k in d.files]
                if keys:
                    panels.append((keys, title, {k: np.abs(d[k]) for k in keys}))
        axes = fig.subplots(1, max(len(panels), 1), squeeze=False)[0]
        for ax, (keys, title, curves) in zip(axes, panels):
            for k, col in zip(keys, ("#2f6d9e", "#d9822b", "#3a8f3a", "#a33", "#7a5ca8", "#555")):
                y = curves[k]
                ax.loglog(ls, np.where(y > 0, y, np.nan), color=col, label=k, lw=1.2)
            ax.set_title(title, fontsize=10)
            ax.legend(fontsize=7)
            ax.set_xlabel("ℓ")
        self.preview_title.show()
        self.preview.show()
        self.preview.draw()
