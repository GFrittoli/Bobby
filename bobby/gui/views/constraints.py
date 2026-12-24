"""Constraints tab: triangle of 68/95% regions of every shown case, and the σ table.

The triangle is rebuilt from the cached Fisher matrices at every change (a few
tens of ms) and handed to the pane as a new object, which is the update Panel
always sends to the browser.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import panel as pn
from bokeh.layouts import gridplot
from bokeh.models import Range1d
from bokeh.plotting import figure

from ...plots import _colors
from . import latex, tab

DCHI2 = {1: 2.30, 2: 6.18}
T = np.linspace(0, 2 * np.pi, 100)


def _ellipse(mean, cov, dchi2):
    w, v = np.linalg.eigh(cov)
    w = np.sqrt(np.maximum(w, 0) * dchi2)
    pts = v @ (w[:, None] * np.vstack([np.cos(T), np.sin(T)]))
    return mean[0] + pts[0], mean[1] + pts[1]


def covariance(r):
    """Marginalised covariance of the live parameters of a result (with SSC and priors)."""
    from ... import fisher as fs
    F = r["Fish_tot"] + r["Fish_prior"]
    idx = [r["params"].index(p) for p in r["live"]]
    return fs.parameter_covariance(F[np.ix_(idx, idx)]), r["live"]


def triangle(cfg, results, params, cases, colors, size):
    fid = {}
    for c in cases:                      # each scenario's own fiducials (scenarios may use other grids)
        fid.update({k: v for k, v in results[c]["fiducials"].items() if k not in fid})
    covs = {c: covariance(results[c]) for c in cases}
    width = {}
    for p in params:
        s = [np.sqrt(C[live.index(p), live.index(p)]) for C, live in covs.values()
             if p in live and np.isfinite(C[live.index(p), live.index(p)])]
        width[p] = 3.3 * max(s) if s else (abs(fid[p]) * 0.1 or 0.1)
    axis = {p: Range1d(fid[p] - width[p], fid[p] + width[p]) for p in params}
    n = len(params)
    rows = []
    for i, pi in enumerate(params):
        row = []
        for j, pj in enumerate(params):
            if j > i:
                row.append(None)
                continue
            f = figure(width=size, height=size, toolbar_location=None, min_border=4,
                       x_range=axis[pj], y_range=Range1d(0, 1.08) if i == j else axis[pi],
                       tools="pan,wheel_zoom,reset")
            f.xaxis.axis_label = latex(cfg, pj) if i == n - 1 else ""
            f.yaxis.axis_label = latex(cfg, pi) if (j == 0 and i > 0) else ""
            f.xaxis.visible = i == n - 1
            f.yaxis.visible = j == 0 and i > 0
            f.xaxis.major_label_orientation = 0.8
            f.grid.visible = False
            xs, ys, fc, fa, lx, ly, lc = [], [], [], [], [], [], []
            for c in cases:
                C, live = covs[c]
                if pi not in live or pj not in live:
                    continue
                a, b = live.index(pi), live.index(pj)
                cf = results[c]["fiducials"]
                if i == j:
                    s = np.sqrt(C[a, a])
                    if np.isfinite(s):
                        x = fid[pi] + np.linspace(-1, 1, 160) * width[pi]
                        lx.append(x)
                        ly.append(np.exp(-0.5 * ((x - cf.get(pi, fid[pi])) / s) ** 2))
                        lc.append(colors[c])
                else:
                    sub = C[np.ix_([b, a], [b, a])]
                    if np.all(np.isfinite(sub)):
                        for k, alpha in ((2, 0.18), (1, 0.45)):
                            ex, ey = _ellipse((cf.get(pj, fid[pj]), cf.get(pi, fid[pi])), sub, DCHI2[k])
                            xs.append(ex)
                            ys.append(ey)
                            fc.append(colors[c])
                            fa.append(alpha)
            if lx:                               # one glyph per panel for all cases: fast to build
                f.multi_line(lx, ly, line_color=lc, line_width=1.6)
            if xs:
                f.patches(xs, ys, fill_color=fc, fill_alpha=fa, line_color=fc, line_width=1)
            row.append(f)
        rows.append(row)
    return gridplot(rows, toolbar_location=None, merge_tools=False)


class _LabelCfg:
    """Enough of a config for the parameter labels (labels need no particular scenario)."""
    def __init__(self, cfg):
        self.plots = cfg.plots if cfg is not None else {"labels": {}}


@tab("Constraints", order=10, group="Results")
class ConstraintsView:
    def __init__(self, session):
        self.grid = pn.pane.Bokeh(sizing_mode="stretch_width")
        self.table = pn.widgets.Tabulator(pd.DataFrame(), disabled=True, show_index=True,
                                          sizing_mode="stretch_width", height=300)
        self.note = pn.pane.Markdown("")
        self.legend = pn.pane.HTML("")

    def panel(self):
        self.table_title = pn.pane.Markdown("**Marginalised 1σ errors** (relative to the fiducial; "
                                            "absolute where the fiducial is 0)")
        return pn.Column(self.note, self.legend, self.grid, self.table_title, self.table,
                         sizing_mode="stretch_width")

    def update(self, ws, results):
        cfg = ws.current.session.cfg if ws.current.session else None
        params = [p for p in ws.shown_params if any(p in r["params"] for r in results.values())]
        cases = list(results)
        colors = {c: r["color"] for c, r in results.items()}
        size = max(130, min(210, 1000 // max(len(params), 1)))
        self.grid.object = triangle(_LabelCfg(cfg), results, params, cases, colors, size) if params and cases else None
        self.legend.object = "<div style='font-size:13px'>68% and 95% regions: " + " ".join(
            f"<span style='white-space:nowrap;margin-right:12px'><span style='display:inline-block;width:12px;"
            f"height:12px;border-radius:2px;background:{colors[c]};vertical-align:-1px'></span> {c}</span>"
            for c in cases) + "</div>"
        fid = ws.fiducials()
        rows = {}
        for c in cases:
            r = results[c]
            rows[c] = {p: (r["sigma_final"].get(p, np.nan) / abs(fid[p]) if fid[p] else r["sigma_final"].get(p, np.nan))
                       for p in params}
        self.table.value = pd.DataFrame(rows).T.map(lambda v: float(f"{v:.4g}") if np.isfinite(v) else None) \
            if rows else pd.DataFrame()
        self.table.visible = self.table_title.visible = self.legend.visible = bool(rows)
        computing = [s.name for s in ws.visible() if s.name not in results and ws.status(s) == "computing"]
        todo = [s.name for s in ws.visible() if s.name not in results and ws.status(s) == "not computed"]
        partial = [c for c in cases if not results[c]["ssc_complete"]]
        bits = []
        if computing:
            bits.append(f"Computing: {', '.join(computing)}")
        if todo:
            bits.append(f"Not computed yet (press Compute Fisher): {', '.join(todo)}")
        if partial:
            bits.append(f"SSC still being computed for {', '.join(partial)} (Gaussian shown)")
        self.note.object = " · ".join(bits)
