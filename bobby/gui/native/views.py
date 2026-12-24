"""The tabs of the Bobby window, drawn with matplotlib inside Qt.

Each tab is a class registered with ``@tab`` (title, order, group):

    @tab("My tab", order=50, group="Results")
    class MyView:
        def __init__(self, ws):        ...    # build the widgets once (ws: the Workspace)
        def widget(self):              ...    # the QWidget shown in the tab
        def update(self, ws, results): ...    # redraw from Workspace.results() (keep it fast)

``update`` is called for the visible tab after every change and every finished
computation, with Workspace.results(): {scenario: result in the layout of
Forecast.errors, plus 'fiducials', 'color', 'scenario'}. ``self.app`` (set by the
window) gives ``act`` (apply a change and recompute) and ``notify``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from ... import config as config_mod
from ... import fisher as fs
from .. import datavector as dvl
from .qt import QtCore, QtWidgets, Qt
from . import widgets as W

ROOT = Path(__file__).resolve().parents[3]
PREVIEWS = ROOT / "docs" / "gallery"
TABS: list = []


def tab(title: str, order: int = 100, group: str = "Results"):
    def register(cls):
        cls.title, cls.order, cls.group = title, order, group
        TABS.append(cls)
        TABS.sort(key=lambda c: c.order)
        return cls
    return register


class _LabelCfg:
    """Enough of a config for the parameter labels (labels need no particular scenario)."""
    def __init__(self, cfg):
        self.plots = cfg.plots if cfg is not None else {"labels": {}}


def _label(cfg, p):
    from ...plots import label
    return label(cfg, p)


def _page(*widgets):
    page = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(page)
    lay.setContentsMargins(4, 4, 4, 4)
    for w in widgets:
        lay.addWidget(w)
    lay.addStretch(1)
    return page


def _style(ws) -> dict:
    """The plot options of the window (workspace.PLOT_STYLE, changed in the Plot style dialog)."""
    from ..workspace import PLOT_STYLE
    return {**PLOT_STYLE, **getattr(ws, "plot_style", {})}


def _legend(ax, st, handles=None, labels=None, figure=False, default_loc="best"):
    """A legend with the window's options (None when switched off)."""
    if not st["legend"]:
        return None
    loc = st["legend_loc"] if st["legend_loc"] != "best" or not figure else default_loc
    kw = dict(loc=loc, fontsize=st["legend_size"], ncol=int(st["legend_cols"]),
              title=st["legend_title"] or None, title_fontsize=st["legend_size"], frameon=True)
    if handles is not None:
        return ax.legend(handles, labels, **kw)
    return ax.legend(**kw)


def _grouped_bars(ax, groups, series, values, colors, width=0.85, labels=None):
    """Bars grouped by ``groups`` (x labels), one bar per series; returns [(bar, group, series, value)]."""
    n = max(len(series), 1)
    w = width / n
    out = []
    for j, s in enumerate(series):
        xs = np.arange(len(groups)) + (j - (n - 1) / 2) * w
        vals = [values.get((g, s), np.nan) for g in groups]
        bars = ax.bar(xs, vals, w * 0.95, color=colors[s], label=(labels or {}).get(s, s))
        out += [(b, g, s, v) for b, g, v in zip(bars, groups, vals)]
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xlim(-0.6, len(groups) - 0.4)
    return out


# ====================================================================== Results
DCHI2 = {1: 2.30, 2: 6.18}
T = np.linspace(0, 2 * np.pi, 100)


def _ellipse(mean, cov, dchi2):
    w, v = np.linalg.eigh(cov)
    w = np.sqrt(np.maximum(w, 0) * dchi2)
    pts = v @ (w[:, None] * np.vstack([np.cos(T), np.sin(T)]))
    return mean[0] + pts[0], mean[1] + pts[1]


def covariance(r):
    """Marginalised covariance of the live parameters of a result (with SSC and priors)."""
    F = r["Fish_tot"] + r["Fish_prior"]
    idx = [r["params"].index(p) for p in r["live"]]
    return fs.parameter_covariance(F[np.ix_(idx, idx)]), r["live"]


def triangle_axes(fig, n):
    """The n x n grid of a triangle plot (built once, reused while the parameters stay the same)."""
    from matplotlib.ticker import MaxNLocator
    fig.clear()
    fig.set_layout_engine(None)
    fig.subplots_adjust(left=0.1, bottom=0.1, right=0.985, top=0.985, wspace=0.06, hspace=0.06)
    axes = fig.subplots(n, n, squeeze=False)
    for i in range(n):
        for j in range(n):
            ax = axes[i][j]
            if j > i:
                ax.set_visible(False)
                continue
            ax.xaxis.set_major_locator(MaxNLocator(3))
            ax.yaxis.set_major_locator(MaxNLocator(3))
            ax.tick_params(labelsize=7)
            if i != n - 1:
                ax.tick_params(labelbottom=False)
            else:
                ax.tick_params(axis="x", labelrotation=45)
            if j != 0 or i == j:
                ax.tick_params(labelleft=False)
            if i == j:
                ax.set_yticks([])
    return axes


def triangle(axes, cfg, results, params, cases, colors, st=None):
    """Draw the 68/95% regions into the axes of triangle_axes (old curves and ellipses removed)."""
    from ..workspace import PLOT_STYLE
    st = {**PLOT_STYLE, **(st or {})}
    levels = ((2, 0.4 * st["alpha"]), (1, st["alpha"])) if st["levels"] == "68+95" else ((1, st["alpha"]),)
    from matplotlib.collections import PolyCollection
    from matplotlib.colors import to_rgba
    fid = {}
    for c in cases:                      # each scenario's own fiducials (scenarios may use other grids)
        fid.update({k: v for k, v in results[c]["fiducials"].items() if k not in fid})
    covs = {c: covariance(results[c]) for c in cases}
    width = {}
    for p in params:
        s = [np.sqrt(C[live.index(p), live.index(p)]) for C, live in covs.values()
             if p in live and np.isfinite(C[live.index(p), live.index(p)])]
        width[p] = 3.3 * max(s) if s else (abs(fid[p]) * 0.1 or 0.1)
    n = len(params)
    for i, pi in enumerate(params):
        for j, pj in enumerate(params[: i + 1]):
            ax = axes[i][j]
            for artist in list(ax.collections) + list(ax.lines):
                artist.remove()
            verts, faces, edges, styles = [], [], [], []
            ax.set_xlim(fid[pj] - width[pj], fid[pj] + width[pj])
            ax.set_ylim((0, 1.08) if i == j else (fid[pi] - width[pi], fid[pi] + width[pi]))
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
                        ax.plot(x, np.exp(-0.5 * ((x - cf.get(pi, fid[pi])) / s) ** 2), color=colors[c],
                                lw=st["line_width"], ls=results[c].get("linestyle", "-"))
                else:
                    sub = C[np.ix_([b, a], [b, a])]
                    if np.all(np.isfinite(sub)):
                        for k, alpha in levels:
                            ex, ey = _ellipse((cf.get(pj, fid[pj]), cf.get(pi, fid[pi])), sub, DCHI2[k])
                            verts.append(np.c_[ex, ey])
                            faces.append(to_rgba(colors[c], alpha if st["fill"] else 0.0))
                            edges.append(to_rgba(colors[c], min(1.0, 2 * alpha) if st["fill"] else 1.0))
                            styles.append(results[c].get("linestyle", "-"))
            if verts:                            # one collection per panel, limits set above (no autoscale)
                ax.add_collection(PolyCollection(verts, facecolors=faces, edgecolors=edges, linestyles=styles,
                                                 linewidths=0.6 * st["line_width"]), autolim=False)
            ax.tick_params(labelsize=st["tick_size"])
            xl, yl = (_label(cfg, pj) if i == n - 1 else ""), (_label(cfg, pi) if (j == 0 and i > 0) else "")
            if ax.get_xlabel() != xl or ax.xaxis.label.get_fontsize() != st["font_size"]:
                ax.set_xlabel(xl, fontsize=st["font_size"])
            if ax.get_ylabel() != yl or ax.yaxis.label.get_fontsize() != st["font_size"]:
                ax.set_ylabel(yl, fontsize=st["font_size"])


@tab("Constraints", order=10, group="Results")
class ConstraintsView:
    def __init__(self, ws):
        self.note = W.label("")
        self.legend = W.label("")
        self.plot = W.Plot(height=600)
        self.table_title = W.label("<b>Marginalised 1σ errors</b> (relative to the fiducial; absolute where the "
                                   "fiducial is 0)")
        self.table = W.table(height=260, rows_label=True)
        self._axes = None                    # (number of parameters, axes grid), reused between redraws
        self._fig_legend = None

    def widget(self):
        return _page(self.note, self.legend, self.plot, self.table_title, self.table)

    def update(self, ws, results):
        cfg = ws.current.session.cfg if ws.current.session else None
        params = [p for p in ws.shown_params if any(p in r["params"] for r in results.values())]
        cases = list(results)
        colors = {c: r["color"] for c, r in results.items()}
        size = max(300, min(900, 175 * max(len(params), 1)))
        if params and cases:
            if self._axes is None or self._axes[0] != len(params):
                self.plot.set_height(size)
                self.plot.canvas.setFixedWidth(int(size * 1.02))
                self._axes = (len(params), triangle_axes(self.plot.fig, len(params)))
            st = _style(ws)
            triangle(self._axes[1], _LabelCfg(cfg), results, params, cases, colors, st)
            self._decorate(st, results, cases, colors)
            self.plot.draw()
        self.plot.setVisible(bool(params and cases))
        st = _style(ws)
        regions = "68% region" if st["levels"] == "68" else "68% and 95% regions"
        self.legend.setText(f"{regions} · legend, colours and fonts: <b>Plot style…</b> (above the tabs) and the "
                            "colour dot of each Fisher")
        fid = ws.fiducials()
        rows = []
        for c in cases:
            r = results[c]
            rows.append({"": c, **{p: (r["sigma_final"].get(p, np.nan) / abs(fid[p]) if fid[p]
                                       else r["sigma_final"].get(p, np.nan)) for p in params}})
        W.fill_table(self.table, rows, [""] + params)
        for w in (self.table, self.table_title, self.legend):
            w.setVisible(bool(rows))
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
        self.note.setText(" · ".join(bits))
        self.note.setVisible(bool(bits))


    def _decorate(self, st, results, cases, colors):
        """The legend (top right, where the triangle has no panels) and the title, redone at each redraw."""
        from matplotlib.patches import Patch
        fig = self.plot.fig
        if self._fig_legend is not None:
            self._fig_legend.remove()
            self._fig_legend = None
        handles = [Patch(facecolor=colors[c] if st["fill"] else "none", edgecolor=colors[c],
                         alpha=None, linestyle=results[c].get("linestyle", "-"), linewidth=st["line_width"])
                   for c in cases]
        self._fig_legend = _legend(fig, st, handles, [results[c].get("label", c) for c in cases], figure=True,
                                   default_loc="upper right")
        fig.suptitle(st["title"], fontsize=st["font_size"] + 2)


@tab("Errors", order=20, group="Results")
class ErrorsView:
    def __init__(self, ws):
        self.plot = W.Plot(height=420)

    def widget(self):
        return _page(W.label("σ(θ)/|θ_fid| of the varied parameters (log scale). Bars: Gaussian + SSC + priors; "
                             "black ticks: Gaussian only. Hover a bar for its value."), self.plot)

    def update(self, ws, results):
        fid = ws.fiducials()
        cases = list(results)
        params = []
        for r in results.values():
            params += [p for p in r["live"] if p not in params and not p.startswith("shear_bias")]
        final, gauss = {}, {}
        for p in params:
            scale = abs(fid[p]) or 1.0
            for c in cases:
                final[(p, c)] = results[c]["sigma_final"].get(p, np.nan) / scale
                gauss[(p, c)] = results[c]["sigma_gauss"].get(p, np.nan) / scale
        fig = self.plot.new()
        ax = fig.add_subplot(111)
        colors = {c: r["color"] for c, r in results.items()}
        st = _style(ws)
        bars = _grouped_bars(ax, params, cases, final, colors, labels={c: r.get("label", c) for c, r in results.items()})
        for b, p, c, v in bars:
            g = gauss[(p, c)]
            if np.isfinite(g):
                ax.plot([b.get_x(), b.get_x() + b.get_width()], [g, g], color="black", lw=st["line_width"])
        ax.set_yscale("log")
        ax.set_xticklabels([_label(_LabelCfg(ws.current.session.cfg if ws.current.session else None), p)
                            for p in params], rotation=45, ha="right")
        ax.set_ylabel("σ / |θ_fid|", fontsize=st["font_size"])
        ax.tick_params(labelsize=st["tick_size"])
        ax.grid(axis="y", alpha=0.3)
        if st["title"]:
            ax.set_title(st["title"], fontsize=st["font_size"] + 2)
        if cases:
            _legend(ax, st)
        self.plot.hover([(b, f"{p} · {results[c].get('label', c)}<br>σ/|θ| {v:.3e}<br>Gaussian {gauss[(p, c)]:.3e}")
                         for b, p, c, v in bars])
        self.plot.draw()


@tab("Information vs ℓ", order=30, group="Results")
class InformationView:
    N_POINTS = 60

    def __init__(self, ws):
        self.param = W.Combo([], width=220)
        self.param.changed.connect(lambda v: self._redraw())
        self.plot = W.Plot(height=420)
        self.plot.canvas.mpl_connect("pick_event", self._pick)
        self.last = None
        self._lines = {}
        self.missing = W.label("")
        self.missing.setVisible(False)

    def widget(self):
        return _page(W.row(W.labeled("Parameter", self.param),
                           W.label("σ of one parameter using only ℓ ≤ ℓ_max (Gaussian + priors). Where the curve "
                                   "flattens, smaller scales add little. Click a legend entry to hide its line.")),
                     self.missing, self.plot)

    def update(self, ws, results):
        free = []
        for r in results.values():
            free += [p for p in r["live"] if p not in free]
        keep = self.param.value()
        want = keep if keep in free else next((p for p in ws.shown_params if p in free), free[0] if free else None)
        self.param.set_options(free, want)
        self.last = (ws, results)
        self._redraw()

    def _redraw(self):
        if self.last is None or self.param.value() is None:
            return
        ws, results = self.last
        p = self.param.value()
        fig = self.plot.new()
        ax = fig.add_subplot(111)
        st = _style(ws)
        self._lines = {}
        missing = []
        for c, r in results.items():
            ells, cum = r["information"]
            if ells is None or not len(ells):
                missing.append(r.get("label") or c)
                continue
            params = r["params"]
            free = list(r["live"])
            sc = ws.by_name(c)
            fisher_opts = sc.session.cfg.fisher if sc is not None and sc.session is not None else "solve"
            pick = np.unique(np.linspace(0, len(ells) - 1, self.N_POINTS).astype(int))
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
            (line,) = ax.plot(xs, ys, color=r["color"], lw=st["line_width"] * 1.25, ls=r.get("linestyle", "-"),
                              label=r.get("label", c))
            self._lines[c] = line
        self.missing.setVisible(bool(missing))
        if missing:
            self.missing.setText(
                f"<b>No ℓ dependence in:</b> {', '.join(missing)}. These files were saved without the per-ℓ "
                "Fisher (older Bobby, or a matrix from another code). To get it: <b>Edit</b> the Fisher, "
                "<b>Compute</b> it and save it again.")
        cap = ws.current.session.lmax_cap if ws.current.session else None
        if cap is not None:
            ax.axvline(cap, ls="--", color="grey")
        ax.set_yscale("log")
        ax.set_xlabel("ℓ_max", fontsize=st["font_size"])
        ax.set_ylabel(f"σ({p})", fontsize=st["font_size"])
        ax.tick_params(labelsize=st["tick_size"])
        ax.grid(alpha=0.3)
        if st["title"]:
            ax.set_title(st["title"], fontsize=st["font_size"] + 2)
        leg = _legend(ax, st) if self._lines else None
        if leg is not None:
            for legline, c in zip(leg.get_lines(), self._lines):
                legline.set_picker(6)
                legline._fk_case = c
        self.plot.draw()

    def _pick(self, event):
        c = getattr(event.artist, "_fk_case", None)
        if c in self._lines:
            line = self._lines[c]
            line.set_visible(not line.get_visible())
            event.artist.set_alpha(1.0 if line.get_visible() else 0.25)
            self.plot.draw()


@tab("Bias", order=35, group="Results")
class BiasView:
    METRIC = {"truth": "K_ALL (truth covariance)", "analysis": "K_W (analysis covariance)"}

    def __init__(self, ws):
        self.app = None
        self.body = QtWidgets.QWidget()
        self.body_layout = QtWidgets.QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)

    def widget(self):
        return _page(W.label("Tick <b>exactly two</b> computed Fishers in the Fishers strip, choose which one is the "
                             "<b>truth</b>, and press <b>Compute bias</b>: the other one is fitted to data from the "
                             "truth model."), self.body)

    def update(self, ws, results):
        W.clear_layout(self.body_layout)
        n = 0
        for (truth, analysis), res in ws.bias_results.items():
            for case, r in res.items():
                for w in self._one(truth, analysis, r):
                    self.body_layout.addWidget(w)
                n += 1
        for (truth, analysis), err in ws.bias_errors.items():
            lab = W.label(f"Bias of {analysis} (truth {truth}) failed: {err}")
            lab.setStyleSheet("background:#fdecea;color:#8a1c1c;padding:6px;border-radius:4px")
            self.body_layout.addWidget(lab)
            n += 1
        if not n:
            self.body_layout.addWidget(W.label("<i>No bias computed yet.</i>"))

    def _one(self, truth, analysis, r):
        rows = [{"metric": self.METRIC.get(m, m), "S/N_tot": round(rm["snr_tot"], 4),
                 "χ²_tot": float(f"{rm['chi2_tot']:.4g}"), "f_expl": round(rm["f_expl"], 4),
                 "S/N_⊥": round(rm["snr_perp"], 4)} for m, rm in r["metrics"].items()]
        t = W.table(height=90)
        W.fill_table(t, rows)
        params = [p for p in r["params"] if not p.startswith("shear_bias")]
        metrics = list(r["metrics"])
        colors = {"truth": "#2f6d9e", "analysis": "#d9822b"}
        out = [W.label(f"<h3>{analysis} fitted to data from {truth}</h3>"
                       "<span style='font-size:12px'>blue: K_ALL (truth covariance) · orange: K_W (analysis "
                       "covariance)</span>"), t]
        for field, lab in (("ratio", "Δθ/σ"), ("cos_K", "|cos_K|")):
            vals = {(p, m): (abs(float(rm[field][p])) if field == "cos_K" else float(rm[field][p]))
                    for m, rm in r["metrics"].items() for p in params if p in rm["ratio"]}
            plot = W.Plot(height=280)
            ax = plot.new().add_subplot(111)
            bars = _grouped_bars(ax, params, metrics, vals, {m: colors.get(m, "#555") for m in metrics})
            ax.set_xticklabels(params, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel(lab)
            ax.axhline(0, color="black", lw=0.6)
            ax.grid(axis="y", alpha=0.3)
            plot.hover([(b, f"{p} · {self.METRIC.get(m, m)}<br>{lab} = {v:.3f}") for b, p, m, v in bars])
            plot.draw()
            out.append(plot)
        return out


# ====================================================================== Inspect
KEPT, DROPPED = "#1D9E75", "#e9e8e3"


@tab("Data vector", order=50, group="Inspect")
class DataVectorView:
    follows_setup = True                  # redrawn after every change of the setup, not only of results
    def __init__(self, ws):
        self.app = None
        self.ws = ws
        self.layer = W.Segmented(["kept", "ℓ max", "ℓ min"], "kept")
        self.layer.changed.connect(lambda v: self.app and self.app.redraw_now(self))
        self.summary = W.label("")
        self.plot = W.Plot(height=520, toolbar=False)
        self.plot.canvas.mpl_connect("button_press_event", self._click)
        self.ells = W.table(height=320)
        self.ells.itemChanged.connect(self._edit_ell)
        self.cfg_text = QtWidgets.QPlainTextEdit()
        self.cfg_text.setReadOnly(True)
        self.cfg_text.setMaximumHeight(150)
        self._cells = None

    def widget(self):
        return _page(W.label("Click a <b>cell</b> to drop or keep one spectrum, a <b>bin label</b> to drop or keep "
                             "the whole bin. Probe pairs are switched in step 2 on the left."),
                     W.row(W.label("<b>Colour:</b>", wrap=False), self.layer), self.summary, self.plot,
                     W.label("<b>ℓ range of each bin</b> (double-click a number to change it)"), self.ells,
                     W.label("In the config:"), self.cfg_text)

    def update(self, ws, results):
        self.ws = ws
        sc = ws.current
        fig = self.plot.new()
        self._cells = None
        if sc.session is None:
            self.plot.draw()
            self.summary.setText("A loaded Fisher matrix has no data vector to edit.")
            return
        s = sc.session
        cfg = s.cfg
        case = cfg.case(sc.name)
        active, kept = dvl.from_case(cfg, case)
        own = dvl.owner(cfg, active)
        fields = [f for f in dvl.field_order(cfg) if f in own]
        n = len(fields)
        if n == 0:
            self.plot.draw()
            self.summary.setText("No angular-spectrum probes in this scenario.")
            return
        lmax_grid = self.app.grid_lmax(s) if self.app else 3000
        ranges = dvl.spectrum_ranges(cfg, case, lmax_grid)
        self.fields, self.active, self.kept, self.case = fields, active, kept, case
        layer = self.layer.value()
        cells = {}
        values = []
        for i, a in enumerate(fields):
            for j, b in enumerate(fields[: i + 1]):
                pair = dvl._pair(cfg, a, b)
                lo, hi = ranges.get(pair, (0, -1))
                on = pair in kept and lo <= hi
                cells[(j, n - 1 - i)] = (pair, on, (hi if layer == "ℓ max" else lo) if on else np.nan, f"{b} × {a}")
                values.append(cells[(j, n - 1 - i)][2])
        size = max(10, min(26, 560 // n))
        side = size * n + 120
        self.plot.set_height(side)
        self.plot.canvas.setFixedWidth(side + (70 if layer != "kept" else 0))
        ax = fig.add_subplot(111)
        from matplotlib import cm, colormaps, colors as mcolors
        from matplotlib.collections import PatchCollection
        from matplotlib.patches import Rectangle
        finite = [v for v in values if np.isfinite(v)]
        norm = mcolors.Normalize(min(finite, default=0), max(finite, default=1))
        cmap = colormaps["viridis"]
        rects, facecolors = [], []
        for (x, y), (pair, on, v, name) in cells.items():
            rects.append(Rectangle((x - 0.46, y - 0.46), 0.92, 0.92))
            if layer == "kept" or not on:
                facecolors.append(KEPT if on else DROPPED)
            else:
                facecolors.append(cmap(norm(v)))
        ax.add_collection(PatchCollection(rects, facecolors=facecolors, edgecolors="none"))
        fs_ = max(6, min(10, 300 // n))
        for k, f in enumerate(fields):
            ax.text(-1.3, n - 1 - k, f, ha="center", va="center", fontsize=fs_, color="#555")
            ax.text(k, n + 0.1, f, ha="center", va="center", fontsize=fs_, color="#555", rotation=90)
        last = None
        for k, fld in enumerate(fields):
            if own[fld] != last and k:
                ax.plot([k - 0.5, k - 0.5], [-0.5, n - k - 0.5], color="#888", lw=1)
                ax.plot([-0.5, k - 0.5], [n - k - 0.5, n - k - 0.5], color="#888", lw=1)
            last = own[fld]
        ax.set_xlim(-2.2, n - 0.5)
        ax.set_ylim(-0.5, n + 0.8)
        ax.set_aspect("equal")
        ax.axis("off")
        if layer != "kept":
            fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=0.6, label=layer)
        self._cells, self._n = cells, n
        self.plot.hover([])
        self.plot.draw()
        n_kept = sum(1 for (pair, on, _, _) in cells.values() if on)
        inv = self.app.inversion_text(s) if self.app else ""
        self.summary.setText(f"<b>{n_kept}</b> of {len(cells)} spectra kept · {inv}")
        spec = dvl.to_case(cfg, sc.name, active, kept)
        short = {k: v for k, v in spec.items() if k not in ("name",)}
        self.cfg_text.setPlainText("\n".join(
            f"{k}: {v if not isinstance(v, list) or len(v) < 8 else str(v[:6])[:-1] + ', …]'}" for k, v in short.items()))
        from ...cuts import field_ranges
        lmin, lmax = field_ranges(cfg.case_fields(case), lmax_grid)
        rows = [{"probe": probe.name, "bin": fld, "ℓ min": int(a), "ℓ max": int(b)}
                for (fld, probe), a, b in zip(cfg.case_fields(case), lmin, lmax)]
        W.fill_table(self.ells, rows, ["probe", "bin", "ℓ min", "ℓ max"], editable=("ℓ min", "ℓ max"))
        self._ell_rows = rows

    # ------------------------------------------------------------------ edits
    def _apply_kept(self, kept):
        sc = self.ws.current
        cfg = sc.session.cfg
        spec = dvl.to_case(cfg, sc.name, self.active, kept)
        cases = [c if c["name"] != sc.name else spec for c in sc.session.raw["cases"]]
        self.app.act(lambda: sc.session.update(cases=cases), compute=True, rebuild=True)

    def _click(self, event):
        if self._cells is None or event.xdata is None or event.ydata is None:
            return
        x, y = int(round(event.xdata)), int(round(event.ydata))
        if (x, y) in self._cells and abs(event.xdata - x) < 0.46 and abs(event.ydata - y) < 0.46:
            return self.toggle_pair(self._cells[(x, y)][0])
        n = self._n
        if abs(event.xdata + 1.3) < 0.6 and 0 <= y < n:                # row label
            return self.toggle_bin(self.fields[n - 1 - y])
        if abs(event.ydata - (n + 0.1)) < 0.6 and 0 <= x < n:          # column label
            return self.toggle_bin(self.fields[x])

    def toggle_pair(self, pair):
        kept = set(self.kept)
        kept.symmetric_difference_update({pair})
        self._apply_kept(kept)

    def toggle_bin(self, fld):
        cfg = self.ws.current.session.cfg
        mine = {p for p in dvl.all_spectra(cfg, self.active) if fld in p}
        kept = set(self.kept)
        kept = (kept - mine) if mine & kept else (kept | mine)
        self._apply_kept(kept)

    def _edit_ell(self, item):
        sc = self.ws.current
        r = item.row()
        probe = self.ells.item(r, 0).text()
        cfg = sc.session.cfg
        table = {}
        for i in range(self.ells.rowCount()):
            if self.ells.item(i, 0).text() == probe:
                try:
                    table[self.ells.item(i, 1).text()] = (int(float(self.ells.item(i, 2).text())),
                                                          int(float(self.ells.item(i, 3).text())))
                except ValueError:
                    return self.app.notify("ℓ ranges must be whole numbers", "error")
        fields = cfg.probes[probe].fields
        lmin = [table[f][0] if f in table else 2 for f in fields]
        lmax = [table[f][1] if f in table else 10 ** 9 for f in fields]
        self.app.act(lambda: sc.session.set_probe(probe, ell={"method": "per_field", "lmin": lmin, "lmax": lmax}),
                     rebuild=True)


@tab("Diagnostics", order=60, group="Inspect")
class DiagnosticsView:
    follows_setup = True                  # cheap; reads the active setup
    def __init__(self, ws):
        self.app = None
        self.ws = ws
        self.results = {}
        self.table = W.table(height=200)
        methods = list(config_mod.FISHER_INVERSIONS)
        self.m1 = W.Combo(methods, "solve", width=160)
        self.m2 = W.Combo(methods, "SFX_method", width=160)
        self.stab = W.table(height=170)
        self.param = W.Combo([], width=200)
        self.der_note = W.label("")
        self.der_box = QtWidgets.QWidget()
        self.der_layout = QtWidgets.QVBoxLayout(self.der_box)
        self.der_layout.setContentsMargins(0, 0, 0, 0)
        self.snr_table = W.table(height=230)
        self.snr_scenario = W.Combo([], width=220)
        self.snr_scenario.changed.connect(lambda v: self._snr_plot())
        self.snr_note = W.label("")
        self.snr_fig = W.Plot(height=320)

    def widget(self):
        return _page(
            W.label("<h3>Conditioning of each Fisher matrix (with priors)</h3>Condition number of the normalised "
                    "matrix F_ij/√(F_ii F_jj): above ~1e12 the errors are at the mercy of rounding. Degenerate: "
                    "along an exact null direction. Unconstrained: no information in this scenario."), self.table,
            W.label("<h3>Stability of the inversion</h3>The errors with two methods; the column is the largest "
                    "|σ_A/σ_B − 1| over the parameters."),
            W.row(W.labeled("Method A", self.m1), W.labeled("Method B", self.m2),
                  W.button("Compare the errors", self._stability)), self.stab,
            W.label("<h3>Derivatives</h3>dC/dθ of the auto-spectra of the active scenario's grid with several methods "
                    "and stencils (reads the grid: a few seconds)."),
            W.row(W.labeled("Parameter", self.param), W.button("Compare derivative methods", self._derivatives)),
            self.der_note, self.der_box,
            W.label("<h3>Signal-to-noise of the spectra</h3>With the covariance of the Fisher matrix (Gaussian, "
                    "up to the ℓ_max of the slider), per probe pair (P: CMB lensing, GC: clustering, WL: weak "
                    "lensing). <b>Standalone</b>: that pair alone, √Σ_ℓ C<sub>g</sub><sup>T</sup> Cov<sub>gg</sub>"
                    "<sup>−1</sup> C<sub>g</sub>. <b>Given others</b>: an amplitude on that pair, the other spectra "
                    "known. <b>Marginalised</b>: the amplitude of that pair with those of the other pairs free (what "
                    "the pair adds to the joint data vector). <b>total</b>: all the spectra of the case."),
            self.snr_table,
            W.row(W.labeled("Scenario", self.snr_scenario),
                  W.button("Compute the missing S/N", self._snr_compute,
                           tip="For Fisher matrices computed before Bobby saved the S/N: one pass over the "
                               "covariance (a few seconds, more for the slow inversions)")),
            self.snr_note, self.snr_fig)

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
                         "degenerate": ", ".join(deg) or "-",
                         "unconstrained": ", ".join(r.get("unconstrained", [])) or "-"})
        W.fill_table(self.table, rows, ["scenario", "parameters", "condition number", "degenerate", "unconstrained"])
        self._snr_table()
        sc = ws.current
        if sc.session is not None:
            cfg = sc.session.cfg
            grid_params = [p for p in cfg.parameters if p not in cfg.fixed]
            keep = self.param.value()
            self.param.set_options(grid_params, keep if keep in grid_params else (grid_params[0] if grid_params else None))

    # ------------------------------------------------------------------ S/N
    def _cap(self, name):
        sc = self.ws.by_name(name) if name in [s.name for s in self.ws.scenarios] else None
        return sc.session.lmax_cap if sc is not None and sc.session is not None else None

    def _snr_table(self):
        from ... import snr as snr_mod
        rows, missing, loaded, names = [], [], [], []
        for name, r in self.results.items():
            snr = r.get("snr")
            if not snr:
                (loaded if r.get("static") else missing).append(name)
                continue
            names.append(name)
            for row in snr_mod.table(snr, self._cap(name)):
                rows.append({"scenario": name, **row})
        W.fill_table(self.snr_table, rows, ["scenario", "group", "spectra", "standalone", "given others",
                                            "marginalised"])
        notes = []
        if missing:
            notes.append(f"No S/N yet for {', '.join(missing)}: computed before Bobby kept it "
                         f"(“Compute the missing S/N”).")
        if loaded:
            notes.append(f"{', '.join(loaded)}: loaded from a file saved without the S/N (save it again "
                         f"from a computed scenario).")
        self.snr_note.setText(" ".join(notes))
        keep = self.snr_scenario.value()
        self.snr_scenario.set_options(names, keep if keep in names else (names[0] if names else None))
        self._snr_plot()

    def _snr_plot(self):
        from ... import snr as snr_mod
        name = self.snr_scenario.value()
        r = self.results.get(name) if name else None
        fig = self.snr_fig.new()
        if not r or not r.get("snr"):
            self.snr_fig.draw()
            return
        st = _style(self.ws)
        ax = fig.add_subplot(111)
        ells, groups, total = snr_mod.cumulative_standalone(r["snr"])
        ax.plot(ells, total, color="k", lw=st["line_width"] * 1.4, label="total")
        for lab, y in groups.items():
            ax.plot(ells, y, lw=st["line_width"], label=lab)
        cap = self._cap(name)
        if cap is not None:
            ax.axvline(cap, ls="--", color="grey")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("ℓ_max", fontsize=st["font_size"])
        ax.set_ylabel("S/N (standalone, ℓ ≤ ℓ_max)", fontsize=st["font_size"])
        ax.tick_params(labelsize=st["tick_size"])
        ax.grid(alpha=0.3, which="both")
        ax.set_title(r.get("label", name), fontsize=st["font_size"])
        _legend(ax, st)
        self.snr_fig.draw()

    def _snr_compute(self):
        todo = [sc for sc in self.ws.visible() if sc.session is not None
                and sc.name in self.results and not self.results[sc.name].get("snr")]
        if not todo:
            self.snr_note.setText("Every shown scenario has its S/N.")
            return
        self.snr_note.setText(f"Computing the S/N of {', '.join(s.name for s in todo)} …")

        def work():
            for sc in todo:
                sc.session.compute_snr(sc.name)

        def done(_):
            self.update(self.ws, self.ws.results())

        def failed(e):
            self.snr_note.setText(f"Could not compute the S/N: {type(e).__name__}: {e}")
        W.run_async(work, done, failed)

    def _stability(self):
        rows = []
        for name, r in self.results.items():
            F = r["Fish_tot"] + r["Fish_prior"]
            idx = [r["params"].index(p) for p in r["live"]]
            M = F[np.ix_(idx, idx)]
            try:
                a = fs.marginalised_errors(M, {"inversion": self.m1.value(), "precondition": True})
                b = fs.marginalised_errors(M, {"inversion": self.m2.value(), "precondition": False})
                k = int(np.nanargmax(np.abs(a / b - 1)))
                rows.append({"scenario": name, "max |σA/σB − 1|": f"{np.nanmax(np.abs(a / b - 1)):.1e}",
                             "worst parameter": r["live"][k]})
            except Exception as e:                  # noqa: BLE001
                rows.append({"scenario": name, "max |σA/σB − 1|": f"failed: {e}", "worst parameter": "-"})
        W.fill_table(self.stab, rows, ["scenario", "max |σA/σB − 1|", "worst parameter"])

    def _derivatives(self):
        sc = self.ws.current
        if sc.session is None or "cl_grid" not in sc.session.cfg.theory:
            self.der_note.setText("Needs a scenario computed from a grid (not tables or a loaded matrix).")
            return
        from ... import plots
        cfg = sc.session.cfg
        try:
            theory = sc.session.theory()
            fig = plots.derivative_methods(cfg, theory, parameters=[self.param.value()])
            _close_pyplot(fig)
            W.clear_layout(self.der_layout)
            self.der_layout.addWidget(W.figure_widget(fig))
            self.der_note.setText("")
        except Exception as e:                      # noqa: BLE001
            self.der_note.setText(f"Could not compare: {type(e).__name__}: {e}")


def _close_pyplot(fig):
    """Detach a figure made with pyplot from pyplot's registry (it is shown in the window instead)."""
    import matplotlib.pyplot as plt
    plt.close(fig)


@tab("Config", order=70, group="Inspect")
class ConfigView:
    follows_setup = True                  # redrawn after every change of the setup, not only of results
    def __init__(self, ws):
        self.app = None
        self.ws = ws
        self.cmd = QtWidgets.QPlainTextEdit()
        self.cmd.setReadOnly(True)
        self.cmd.setMaximumHeight(90)
        self.code = QtWidgets.QPlainTextEdit()
        self.code.setReadOnly(True)
        self.code.setMinimumHeight(520)
        font = self.code.font()
        font.setFamily("monospace")
        font.setStyleHint(font.StyleHint.Monospace)
        self.code.setFont(font)
        self.cmd.setFont(font)
        self.save = W.button("Save all scenarios…", self._save, kind="primary")

    def widget(self):
        return _page(W.label("Each scenario is a Bobby configuration. Saving gives all of them, grouped into one "
                             "config when their settings agree (one case per scenario), or several configs "
                             "otherwise. Run them from the command line for the same numbers, files and figures:"),
                     self.cmd, W.row(self.save), W.label("<b>Active scenario:</b>"), self.code)

    def _save(self):
        bases = {s.name: s.session.base_dir for s in self.ws.scenarios if s.session is not None}
        configs = {name: config_mod.absolute_paths(raw, bases.get(raw["cases"][-1]["name"], ROOT / "configs"))
                   for name, raw in self.ws.export_configs().items()}
        if not configs:
            return self.app and self.app.notify("Nothing to save: no computed scenario", "warning")
        if len(configs) == 1:
            (name, raw), = configs.items()
            path = QtWidgets.QFileDialog.getSaveFileName(self.code, "Save the config", str(ROOT / "configs" / name),
                                                         "JSON (*.json)")[0]
            if path:
                Path(path).write_text(json.dumps(raw, indent=2))
                self.app and self.app.notify(f"Saved {path}", "success")
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.code, "Folder for the configs", str(ROOT / "configs"))
        if folder:
            for name, raw in configs.items():
                (Path(folder) / name).write_text(json.dumps(raw, indent=2))
            self.app and self.app.notify(f"Saved {len(configs)} configs in {folder}", "success")

    def update(self, ws, results):
        self.ws = ws
        configs = ws.export_configs()
        names = list(configs)
        self.cmd.setPlainText("\n".join(f"python run_forecast.py {n}" for n in names) if names else (
            "No Fisher computed yet: set up the forecast on the left and press Compute Fisher. The setup being "
            "edited is shown below." if not ws.scenarios else "Loaded Fisher matrices only: nothing to run."))
        self.save.setEnabled(bool(names))
        sc = ws.current
        self.code.setPlainText(json.dumps(sc.session.to_config(), indent=2) if sc.session else
                               json.dumps({"loaded Fisher matrix": sc.static["source"],
                                           "parameters": sc.static["params"]}, indent=2))


# ====================================================================== Help
RUN = [
    ("triangle", "Triangle", "68% and 95% regions of every pair of parameters, scenarios overlaid."),
    ("errors", "Errors", "σ(θ)/|θ| per parameter and scenario, with the Gaussian-only value marked."),
    ("correlation", "Correlation matrix", "Correlation coefficients of the parameters (active scenario)."),
    ("information", "σ vs ℓ_max", "How each σ shrinks as smaller scales are added."),
    ("ssc", "SSC impact", "Increase of each σ from the super-sample covariance."),
    ("spectra", "Spectra and noise", "Signal and noise of every field, with the ℓ ranges used."),
    ("derivatives", "Derivatives", "dC_ℓ/dθ of the auto-spectra for the shown parameters."),
    ("derivative_methods", "Derivative methods", "One derivative with polyfit, finite differences and Newton."),
    ("covariance", "Covariance at one ℓ", "Correlation matrix of the spectra of the active scenario at ℓ = 100."),
    ("bias", "Fisher bias", "Shift of each parameter over σ (needs a bias block: run_forecast.py)."),
    ("sn_derivatives", "Supernova derivatives", "dμ/dθ along the Hubble diagram (run_forecast.py)."),
]


@tab("Plot gallery", order=80, group="Help")
class GalleryView:
    follows_setup = True                  # cheap; reads the active setup
    def __init__(self, ws):
        self.app = None
        self.ws = ws
        self.results = {}
        self.heading = W.label("Pick a plot below: <b>Draw</b> makes it for your shown scenarios.")
        self.output = QtWidgets.QWidget()
        self.output_layout = QtWidgets.QVBoxLayout(self.output)
        self.output_layout.setContentsMargins(0, 0, 0, 0)
        self.run_cards = W.Flow()
        self.run_cards.set_widgets([self._card(f"run_{k}", t, d, lambda k=k: self._draw_run(k),
                                               disabled=k in ("bias", "sn_derivatives")) for k, t, d in RUN])

    def _card(self, key, title, desc, action, disabled=False):
        f = QtWidgets.QFrame()
        f.setObjectName("card")
        f.setFixedWidth(252)
        lay = QtWidgets.QVBoxLayout(f)
        path = PREVIEWS / f"{key}.png"
        if path.exists():
            img = W.Image(path, max_width=230)
            img.setFixedWidth(230)
        else:
            img = W.label("<i>no preview</i>")
            img.setFixedSize(230, 165)
            img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(img)
        text = W.label(f"<b>{title}</b><br><span style='font-size:12px'>{desc}</span>")
        text.setFixedHeight(70)
        lay.addWidget(text)
        b = W.button("Draw" if not disabled else "From run_forecast.py", action)
        b.setEnabled(not disabled)
        lay.addWidget(b)
        return f

    def widget(self):
        return _page(self.heading, self.output, W.label("<h3>Your scenarios</h3>"), self.run_cards)

    def update(self, ws, results):
        self.ws, self.results = ws, results

    def _cfg(self):
        sc = self.ws.current
        if sc.session is None:
            raise ValueError("select a computed scenario (not a loaded matrix) as the active one")
        cfg = copy.copy(sc.session.cfg)
        cfg.plots = {**cfg.plots, "parameters": list(self.ws.shown_params), "cases": None,
                     "colors": {r.get("label", n): r["color"] for n, r in self.results.items()}}
        return cfg

    def _show(self, widgets):
        W.clear_layout(self.output_layout)
        for w in widgets:
            self.output_layout.addWidget(w)

    def _draw_run(self, kind):
        from ... import plots
        try:
            cfg = self._cfg()
            res = {r.get("label", n): r for n, r in self.results.items()}      # legends show the labels
            sc = self.ws.current
            if kind == "triangle":
                figs = [plots.triangle(cfg, res)]
            elif kind == "errors":
                figs = [plots.errors(cfg, res)]
            elif kind == "correlation":
                own = self.results.get(sc.name, {}).get("label", sc.name)
                figs = [plots.correlation(cfg, res, own if own in res else next(iter(res)))]
            elif kind == "information":
                figs = [plots.information(cfg, {k: v for k, v in res.items() if v["information"][0] is not None})]
            elif kind == "ssc":
                figs = [plots.ssc(cfg, res)]
            elif kind == "spectra":
                figs = list(plots.spectra(cfg, sc.session.theory()).values())
            elif kind == "derivatives":
                figs = list(plots.derivatives(cfg, sc.session.theory(), list(self.ws.shown_params)).values())
            elif kind == "derivative_methods":
                figs = [plots.derivative_methods(cfg, sc.session.theory(), list(self.ws.shown_params)[:3])]
            elif kind == "covariance":
                from ...covariance import case_covariances
                th = sc.session.theory()
                case = cfg.case(sc.name)
                got = {e: (n, m) for e, n, m in case_covariances(cfg, case, th["cls"], th["fields"], th["keys"], [100])}
                figs = [plots.covariance_plot(cfg, got, sc.name, 100)]
            else:
                return
            for f in figs:
                _close_pyplot(f)
            self.heading.setText(f"<b>{dict((k, t) for k, t, _ in RUN)[kind]}</b> for the shown scenarios")
            self._show([W.figure_widget(f) for f in figs])
        except Exception as e:                       # noqa: BLE001
            self.heading.setText(f"Could not draw {kind}: {type(e).__name__}: {e}")
