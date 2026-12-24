"""Information tab: σ(θ) as a function of ℓ_max, from the cumulative Fisher matrix of each case.

Gaussian part plus priors (SSC is not additive in ℓ). The vertical line is the
ℓ_max slider of the sidebar.
"""
from __future__ import annotations

import numpy as np
import panel as pn
from bokeh.models import ColumnDataSource, Span
from bokeh.plotting import figure

from ... import fisher as fs
from ...plots import _colors
from . import tab

N_POINTS = 60


@tab("Information vs ℓ", order=30, group="Results")
class InformationView:
    def __init__(self, session):
        self.session = session
        self.param = pn.widgets.Select(name="Parameter", width=220)
        self.pane = pn.pane.Bokeh(sizing_mode="stretch_width")
        self.key = None
        self.param.param.watch(lambda e: self._redraw(), "value")
        self.last = None

    def panel(self):
        return pn.Column(pn.Row(self.param, pn.pane.Markdown(
            "σ of one parameter using only ℓ ≤ ℓ_max (Gaussian + priors). Where the curve flattens, "
            "smaller scales add little.")), self.pane, sizing_mode="stretch_width")

    def update(self, ws, results):
        free = []
        for r in results.values():
            free += [p for p in r["live"] if p not in free]
        self.param.options = free
        if self.param.value not in free:
            self.param.value = next((p for p in ws.shown_params if p in free), free[0] if free else None)
        self.last = (ws, results)
        self._redraw()

    def _redraw(self):
        if self.last is None or self.param.value is None:
            return
        ws, results = self.last
        p = self.param.value
        lines, colors = {}, {}
        for c, r in results.items():
            ells, cum = r["information"]
            if ells is None or not len(ells):
                continue
            colors[c] = r["color"]
            params = r["params"]
            free = list(r["live"])
            sc = ws.by_name(c)
            fisher_opts = sc.session.cfg.fisher if sc is not None and sc.session is not None else "solve"
            pick = np.unique(np.linspace(0, len(ells) - 1, N_POINTS).astype(int))
            xs, ys = [], []
            for k in pick:
                F = cum[k] + r["Fish_sn"] + r["Fish_prior"]
                live = fs.informative_parameters(F[np.ix_([params.index(q) for q in free],
                                                          [params.index(q) for q in free])], free, r["fiducials"])
                if p not in live:
                    continue
                idx = [params.index(q) for q in live]
                try:
                    s = fs.marginalised_errors(F[np.ix_(idx, idx)], fisher_opts)[live.index(p)]
                except np.linalg.LinAlgError:
                    continue
                xs.append(ells[k])
                ys.append(s)
            lines[c] = (xs, ys)
        f = figure(height=380, sizing_mode="stretch_width", y_axis_type="log", x_axis_label="ℓ_max",
                   y_axis_label=f"σ({p})", tools="pan,wheel_zoom,box_zoom,reset,save")
        for c, (xs, ys) in lines.items():
            f.line(xs, ys, color=colors[c], line_width=2, legend_label=c)
        cap = ws.current.session.lmax_cap if ws.current.session else None
        if cap is not None:
            f.add_layout(Span(location=cap, dimension="height", line_dash="dashed", line_color="grey"))
        if f.legend:
            f.legend.location = "top_right"
            f.legend.click_policy = "hide"
        self.pane.object = f
