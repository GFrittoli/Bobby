"""Bias tab: what happens if the data come from one model and are fitted with another.

Tick exactly two computed Fishers in the Fishers strip, pick which one is the truth and
press "Compute bias". The other one is the analysis model: its derivatives,
data vector and covariance; the truth model's fiducial spectra are the data.
Shown for each computed pair, in both metrics (covariance of the truth spectra,
K_ALL, and of the analysis spectra, K_W):

* Δθ/σ per parameter, and |cos_K| (how much the difference looks like that parameter);
* S/N_tot (how detectable the difference is), f_expl (fraction a parameter shift
  absorbs) and S/N_⊥ (what no parameter shift can absorb).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColumnDataSource, FactorRange, HoverTool
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from . import tab

METRIC = {"truth": "K_ALL (truth covariance)", "analysis": "K_W (analysis covariance)"}


@tab("Bias", order=35, group="Results")
class BiasView:
    def __init__(self, ws):
        self.app = None
        self.body = pn.Column(sizing_mode="stretch_width")

    def panel(self):
        return pn.Column(pn.pane.Markdown(
            "Tick **exactly two** computed Fishers in the Fishers strip, choose which one is the **truth**, and press "
            "**Compute bias**: the other one is fitted to data from the truth model."), self.body,
            sizing_mode="stretch_width")

    def update(self, ws, results):
        items = []
        for (truth, analysis), res in ws.bias_results.items():
            for case, r in res.items():
                items += self._one(truth, analysis, r)
        for (truth, analysis), err in ws.bias_errors.items():
            items.append(pn.pane.Alert(f"Bias of {analysis} (truth {truth}) failed: {err}", alert_type="danger"))
        if not items:
            items = [pn.pane.Markdown("*No bias computed yet.*")]
        self.body[:] = items

    def _one(self, truth, analysis, r):
        rows = []
        for m, rm in r["metrics"].items():
            rows.append({"metric": METRIC.get(m, m), "S/N_tot": round(rm["snr_tot"], 4),
                         "χ²_tot": float(f"{rm['chi2_tot']:.4g}"), "f_expl": round(rm["f_expl"], 4),
                         "S/N_⊥": round(rm["snr_perp"], 4)})
        table = pn.widgets.Tabulator(pd.DataFrame(rows), disabled=True, show_index=False, height=100,
                                     sizing_mode="stretch_width")
        params = [p for p in r["params"] if not p.startswith("shear_bias")]
        x, val, cos, metric = [], [], [], []
        for p in params:
            for m, rm in r["metrics"].items():
                if p in rm["ratio"]:
                    x.append((p, m))
                    val.append(float(rm["ratio"][p]))
                    cos.append(abs(float(rm["cos_K"][p])))
                    metric.append(m)
        src = ColumnDataSource({"x": x, "v": val, "c": cos, "m": metric})
        cmap = factor_cmap("m", ["#2f6d9e", "#d9822b"], ["truth", "analysis"])

        def bars(field, label):
            f = figure(x_range=FactorRange(*x), height=260, sizing_mode="stretch_width", y_axis_label=label,
                       tools="pan,wheel_zoom,reset,save", toolbar_location="right")
            f.vbar(x="x", top=field, width=0.85, source=src, fill_color=cmap, line_color=None)
            f.add_tools(HoverTool(tooltips=[("", "@x"), (label, f"@{field}{{0.000}}")]))
            f.xaxis.major_label_orientation = 1.0
            f.xaxis.group_label_orientation = 0.0
            f.xgrid.visible = False
            return f
        return [pn.pane.Markdown(f"### {analysis} fitted to data from {truth}\n"
                                 "<span style='font-size:12px'>blue: K_ALL (truth covariance) · orange: K_W "
                                 "(analysis covariance)</span>"), table,
                pn.pane.Bokeh(bars("v", "Δθ/σ")), pn.pane.Bokeh(bars("c", "|cos_K|"))]
