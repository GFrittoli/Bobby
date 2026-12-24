"""Diagnostics tab: is the forecast numerically sound?

* conditioning of each shown scenario's Fisher matrix (with priors): condition
  number of the normalised matrix F_ij/sqrt(F_ii F_jj), parameters along exact
  degeneracies, parameters the scenario does not constrain;
* stability: the errors from two inversion methods (e.g. solve and SFX_method
  at 50 digits) and their largest relative difference;
* derivatives: dC/dθ of one parameter with several methods and stencils
  (polyfit 2/3, finite differences 3/5/9, Newton), for the active scenario's grid.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import panel as pn

from ... import config as config_mod
from ... import fisher as fs
from . import tab


@tab("Diagnostics", order=60, group="Inspect")
class DiagnosticsView:
    def __init__(self, ws):
        self.app = None
        self.table = pn.widgets.Tabulator(pd.DataFrame(), disabled=True, show_index=False,
                                          sizing_mode="stretch_width", height=230)
        methods = list(config_mod.FISHER_INVERSIONS)
        self.m1 = pn.widgets.Select(name="Method A", options=methods, value="solve", width=160)
        self.m2 = pn.widgets.Select(name="Method B", options=methods, value="SFX_method", width=160)
        self.check = pn.widgets.Button(name="Compare the errors", button_type="default")
        self.check.on_click(lambda e: self._stability())
        self.stab = pn.widgets.Tabulator(pd.DataFrame(), disabled=True, show_index=False,
                                         sizing_mode="stretch_width", height=200)
        self.param = pn.widgets.Select(name="Parameter", width=200)
        self.der_button = pn.widgets.Button(name="Compare derivative methods", button_type="default")
        self.der_button.on_click(lambda e: self._derivatives())
        self.der_plot = pn.pane.Matplotlib(dpi=90, tight=True, sizing_mode="stretch_width")
        self.der_note = pn.pane.Markdown("")
        self.snr = pn.widgets.Tabulator(pd.DataFrame(), disabled=True, show_index=False,
                                        sizing_mode="stretch_width", height=230)
        self.results = {}

    def panel(self):
        return pn.Column(
            pn.pane.Markdown("### Conditioning of each Fisher matrix (with priors)\n"
                             "Condition number of the normalised matrix F_ij/√(F_ii F_jj): above ~1e12 the "
                             "errors are at the mercy of rounding. Degenerate: along an exact null direction. "
                             "Unconstrained: no information in this scenario."), self.table,
            pn.pane.Markdown("### Stability of the inversion\nThe errors with two methods; the column is the "
                             "largest |σ_A/σ_B − 1| over the parameters."),
            pn.Row(self.m1, self.m2, self.check), self.stab,
            pn.pane.Markdown("### Derivatives\ndC/dθ of the auto-spectra of the active scenario's grid with "
                             "several methods and stencils (reads the grid: a few seconds)."),
            pn.Row(self.param, self.der_button), self.der_note, self.der_plot,
            pn.pane.Markdown("### Signal-to-noise of the spectra\nPer probe pair, with the covariance of the Fisher "
                             "matrix (Gaussian, up to the ℓ_max slider). Standalone: the pair alone. Given others: "
                             "an amplitude on the pair, the other spectra known. Marginalised: with the amplitudes "
                             "of the other pairs free. total: every spectrum of the case."), self.snr,
            sizing_mode="stretch_width")

    def update(self, ws, results):
        self.ws, self.results = ws, results
        rows = []
        for name, r in results.items():
            F = r["Fish_tot"] + r["Fish_prior"]
            idx = [r["params"].index(p) for p in r["live"]]
            M = F[np.ix_(idx, idx)]
            d = np.sqrt(np.abs(np.diag(M)))
            try:
                w = np.linalg.eigvalsh(M / np.outer(d, d))
                cond = float(w.max() / w.min()) if w.min() > 0 else float("inf")
            except np.linalg.LinAlgError:
                cond = float("nan")
            deg = [r["live"][k] for k in np.flatnonzero(fs.degenerate_parameters(M))] if len(M) else []
            rows.append({"scenario": name, "parameters": len(idx), "condition number": f"{cond:.2e}",
                         "degenerate": ", ".join(deg) or "-", "unconstrained": ", ".join(r.get("unconstrained", [])) or "-"})
        self.table.value = pd.DataFrame(rows)
        from ... import snr as snr_mod
        srows = []
        for name, r in results.items():
            sc = ws.by_name(name) if name in [s.name for s in ws.scenarios] else None
            cap = sc.session.lmax_cap if sc is not None and sc.session is not None else None
            for row in snr_mod.table(r.get("snr"), cap):
                srows.append({"scenario": name, **{k: (f"{v:.4g}" if isinstance(v, float) else v)
                                                    for k, v in row.items()}})
        self.snr.value = pd.DataFrame(srows)
        sc = ws.current
        if sc.session is not None:
            cfg = sc.session.cfg
            grid_params = [p for p in cfg.parameters if p not in cfg.fixed]
            self.param.options = grid_params
            if self.param.value not in grid_params and grid_params:
                self.param.value = grid_params[0]

    def _stability(self):
        rows = []
        for name, r in self.results.items():
            F = r["Fish_tot"] + r["Fish_prior"]
            idx = [r["params"].index(p) for p in r["live"]]
            M = F[np.ix_(idx, idx)]
            try:
                a = fs.marginalised_errors(M, {"inversion": self.m1.value, "precondition": True})
                b = fs.marginalised_errors(M, {"inversion": self.m2.value, "precondition": False})
                k = int(np.nanargmax(np.abs(a / b - 1)))
                rows.append({"scenario": name, "max |σA/σB − 1|": f"{np.nanmax(np.abs(a / b - 1)):.1e}",
                             "worst parameter": r["live"][k]})
            except Exception as e:                  # noqa: BLE001
                rows.append({"scenario": name, "max |σA/σB − 1|": f"failed: {e}", "worst parameter": "-"})
        self.stab.value = pd.DataFrame(rows)

    def _derivatives(self):
        sc = self.ws.current
        if sc.session is None or "cl_grid" not in sc.session.cfg.theory:
            self.der_note.object = "Needs a scenario computed from a grid (not tables or a loaded matrix)."
            return
        from ... import plots
        cfg = sc.session.cfg
        try:
            theory = sc.session.theory()
            fig = plots.derivative_methods(cfg, theory, parameters=[self.param.value])
            self.der_plot.object = fig
            self.der_note.object = ""
        except Exception as e:                      # noqa: BLE001
            self.der_note.object = f"Could not compare: {type(e).__name__}: {e}"
