"""Scan a scale cut from the desktop window: errors (and bias) against k_max, ell_max or sigma_max.

Runs bobby.scalecuts.Scan in a thread on the draft's configuration; the plot
and the table fill in as each value finishes. "Use this value" writes the chosen
value back into the draft (into its set of scale cuts when it uses one).
"""
from __future__ import annotations

import copy
import threading

import numpy as np

from ... import config as config_mod
from ... import scalecuts
from . import widgets as W
from .qt import QtCore, QtWidgets

DEFAULTS = {"lmax": "300, 500, 750, 1000, 1500, 2000, 3000", "kmax": "0.05, 0.1, 0.15, 0.2, 0.25, 0.3",
            "sigma_max": "0.2, 0.3, 0.4, 0.5, 0.6, 0.7", "c": "0.25, 0.5, 0.75, 1.0, 1.25"}
OPTIONS = {"uniform": ["lmax"], "per_field": ["lmax"], "kmax": ["kmax", "lmax"],
           "kmax_nl": ["sigma_max", "c", "lmax"]}
LABELS = {"lmax": "ℓ_max (every bin)", "kmax": "k_max [h/Mpc]", "sigma_max": "σ_max (Seo–Eisenstein)",
          "c": "c (k_max = c / σ_d)"}


class ScanDialog(QtWidgets.QDialog):
    def __init__(self, main, session, case):
        super().__init__(main)
        self.main, self.s, self.case = main, session, case
        self.setWindowTitle(f"Scan a scale cut · {case}")
        self.resize(980, 760)
        self.scan, self.thread, self.selected = None, None, None
        self._rows_seen = 0
        cfg = session.cfg
        c = cfg.case(case)
        self.probes = [p for p in c.probes if cfg.probes[p].is_cl]
        title = getattr(main, "PROBE_TITLE", {})
        self.probe = W.Combo({title.get(p, p): p for p in self.probes}, self.probes[0])
        self.option = W.Combo({}, None)
        self.values = QtWidgets.QLineEdit()
        bias_on = bool(cfg.bias.get("enabled") and cfg.bias.get("truth"))
        crits = {"none: errors only": ""}
        if bias_on:
            crits.update({"Δχ² ≤ threshold (Planck, DES)": "chi2", "max |shift|/σ ≤ threshold": "bias"})
        self.criterion = W.Combo(crits, "chi2" if bias_on else "")
        self.threshold = W.NumEdit(1.0, width=80)
        self.refine = W.NumEdit(0, kind=int, width=60)
        self.criterion.changed.connect(lambda v: self.threshold.setText("1.0" if v == "chi2" else "0.3"))
        self.probe.changed.connect(lambda v: self._options())
        self.option.changed.connect(lambda v: self.values.setText(DEFAULTS.get(v, "")))
        self.run_button = W.button("Run the scan", self.run, kind="primary")
        self.use_button = W.button("Use the selected value", self.use)
        self.use_button.setEnabled(False)
        self.status = W.hint("")
        self.plot = W.Plot(height=330, toolbar=False)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.itemSelectionChanged.connect(self._pick)
        note = ("The bias needs a truth: the same model with non-linear (or linear) P(k), in the bias block "
                "of the config (bias.enabled, bias.truth). Then Δχ² = ΔCᵀ Cov⁻¹ ΔC and the shift Δθ = F⁻¹B "
                "of every parameter are computed at each value." if not bias_on else
                f"Truth: {cfg.bias['truth'].get('method')} — Δχ² = ΔCᵀ Cov⁻¹ ΔC and max |Δθ|/σ at each value.")
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(W.row(W.labeled("probe", self.probe), W.labeled("option", self.option),
                            W.labeled("values (conservative → aggressive)", self.values)))
        lay.addWidget(W.row(W.labeled("selection", self.criterion), W.labeled("threshold", self.threshold),
                            W.labeled("bisection steps", self.refine), self.run_button, self.use_button))
        lay.addWidget(W.hint(note))
        lay.addWidget(self.status)
        lay.addWidget(self.plot)
        lay.addWidget(self.table, 1)
        self._options()
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._poll)

    # ------------------------------------------------------------------ setup
    def _ell(self, probe):
        return self.s.effective_probe(probe, self.case).spec["ell"]

    def _options(self):
        ell = self._ell(self.probe.value())
        opts = OPTIONS.get(ell["method"], ["lmax"])
        self.option.set_options({LABELS[o]: o for o in opts}, opts[0])
        self.values.setText(DEFAULTS[opts[0]])

    def _path(self, probe, key):
        cuts = self.s.case_cuts(self.case)
        if cuts and probe in self.s.cfg.scale_cuts.get(cuts, {}):
            return f"scale_cuts.{cuts}.{probe}.{key}"
        return f"probes.{probe}.ell.{key}"

    # ------------------------------------------------------------------ run
    def run(self):
        try:
            values = sorted(float(x) for x in self.values.text().replace(",", " ").split())
        except ValueError:
            return self.main.notify("Write the values as numbers separated by commas", "error")
        if len(values) < 2:
            return self.main.notify("Give at least two values", "error")
        self.path = self._path(self.probe.value(), self.option.value())
        self.fields = list(self.s.cfg.probes[self.probe.value()].fields)
        raw = self.s.to_config()
        raw["cases"] = [c for c in raw["cases"] if c["name"] == self.case]
        if not self.criterion.value():
            raw["bias"] = {**raw.get("bias", {}), "enabled": False}
        base = self.s.base_dir
        self.rows, self.error, self.done = [], None, False
        self.run_button.setEnabled(False)
        self.use_button.setEnabled(False)
        self.status.setText(f"loading the spectra and derivatives, then {len(values)} values of {self.path} …")

        def work():
            try:
                from ...forecast import Forecast
                fc = Forecast(config_mod.load_config(copy.deepcopy(raw), None, base), progress=False)
                fc.derivatives()
                self.scan = scalecuts.Scan(fc, self.case, [self.path])
                self.scan.run(values, lambda row: self.rows.append(row))
                if self.criterion.value():
                    crit = {self.criterion.value(): self.threshold.value()}
                    self.selected = self.scan.select(crit, int(self.refine.value() or 0))[0]
            except Exception as e:                       # noqa: BLE001
                self.error = e
            self.done = True
        self.thread = threading.Thread(target=work, daemon=True)
        self.thread.start()
        self.timer.start(300)

    def _poll(self):
        if self.scan is not None and len(self.scan.rows) != self._rows_seen:
            self._rows_seen = len(self.scan.rows)
            self._draw()
        if self.done:
            self.timer.stop()
            self.run_button.setEnabled(True)
            if self.error is not None:
                self.status.setText(f"<span style='color:#b3261e'>{self.error}</span>")
                return
            self._draw()
            sel = self.selected
            self.status.setText(f"{len(self.scan.rows)} values of {self.path}"
                                + (f" · selected <b>{sel:g}</b> ({self.criterion.currentText().split(' (')[0]} "
                                   f"{self.threshold.value():g})" if sel is not None else
                                   (" · no value passes the criterion" if self.criterion.value() else "")))
            if sel is not None:
                self.use_button.setEnabled(True)
            try:
                csv, png = scalecuts.save(self.scan, self.s.cfg.output_dir / "scale_cuts")
                self.status.setText(self.status.text() + f" · saved {csv.name}")
            except Exception:                            # noqa: BLE001
                pass

    def _draw(self):
        rows = list(self.scan.rows)
        if not rows:
            return
        params = [p for p in self.s.shown_params if p in rows[0]["sigma_tot"]] or list(rows[0]["sigma_tot"])[:6]
        fig = self.plot.new()
        scalecuts.figure(self.scan, params, fig)
        self.plot.draw()
        cols = ["value"] + [f"σ({p})" for p in params] + (["Δχ²", "max |Δθ|/σ"] if "chi2" in rows[0] else []) \
            + ["ℓ_max of the probe's bins"]
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            lm = [v for f, v in r["lmax"].items() if f in self.fields]
            vals = [f"{r['value']:g}"] + [f"{r['sigma_tot'][p]:.4g}" for p in params] \
                + ([f"{r['chi2']:.3g}", f"{r['bias']:.3f}"] if "chi2" in r else []) \
                + [f"{min(lm)}–{max(lm)}" if lm else ""]
            for j, v in enumerate(vals):
                item = QtWidgets.QTableWidgetItem(v)
                if self.selected is not None and np.isclose(r["value"], self.selected):
                    item.setBackground(QtCore.Qt.GlobalColor.yellow)
                self.table.setItem(i, j, item)
        self.table.resizeColumnsToContents()

    def _pick(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if rows and self.scan is not None:
            self.selected = self.scan.rows[rows[0].row()]["value"]
            self.use_button.setEnabled(True)

    def use(self):
        if self.selected is None:
            return
        value, path = self.selected, self.path
        blocks = scalecuts._blocks([path], value)
        self.main.act(lambda: self.s.update(**blocks), rebuild=True)
        self.main.notify(f"{path} = {value:g}", "info")
