"""Errors tab: σ/|θ| per parameter and case (bars), with the Gaussian-only value marked."""
from __future__ import annotations

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource, FactorRange, HoverTool
from bokeh.plotting import figure
from bokeh.transform import factor_cmap

from ...plots import _colors
from . import tab


@tab("Errors", order=20, group="Results")
class ErrorsView:
    def __init__(self, session):
        self.pane = pn.pane.Bokeh(sizing_mode="stretch_width")

    def panel(self):
        return pn.Column(pn.pane.Markdown("σ(θ)/|θ_fid| of the varied parameters (log scale). "
                                          "Bars: Gaussian + SSC + priors; black ticks: Gaussian only."),
                         self.pane, sizing_mode="stretch_width")

    def update(self, ws, results):
        fid = ws.fiducials()
        cases = list(results)
        params = []
        for r in results.values():
            params += [p for p in r["live"] if p not in params and not p.startswith("shear_bias")]
        x, final, gauss, case_col = [], [], [], []
        for p in params:
            for c in cases:
                r = results[c]
                scale = abs(fid[p]) or 1.0
                x.append((p, c))
                final.append(r["sigma_final"].get(p, np.nan) / scale)
                gauss.append(r["sigma_gauss"].get(p, np.nan) / scale)
                case_col.append(c)
        data = {"x": x, "final": final, "gauss": gauss, "case": case_col}
        colors = {c: r["color"] for c, r in results.items()}
        f = figure(x_range=FactorRange(*x), height=380, y_axis_type="log", sizing_mode="stretch_width",
                   toolbar_location="right", tools="pan,wheel_zoom,box_zoom,reset,save")
        src = ColumnDataSource(data)
        f.vbar(x="x", top="final", bottom=1e-6, width=0.85, source=src,
               fill_color=factor_cmap("case", list(colors.values()), list(colors.keys())), line_color=None)
        f.scatter(x="x", y="gauss", marker="dash", size=12, color="black", source=src)
        f.add_tools(HoverTool(tooltips=[("", "@x"), ("σ/|θ|", "@final{0.000e}"), ("Gaussian", "@gauss{0.000e}")]))
        f.xaxis.major_label_orientation = 1.0
        f.xaxis.group_label_orientation = 0.0
        f.xgrid.visible = False
        self.pane.object = f        # a new figure every time: always reaches the browser
