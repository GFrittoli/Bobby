"""Data vector tab: the spectrum matrix of the active scenario, and the ℓ range of each bin.

One cell per spectrum, blocked by probe pair. Click a cell to drop or keep one
spectrum, a bin label to drop or keep the whole bin. The colour layer shows
which spectra are kept, or their ℓ_max / ℓ_min. The table on the right edits
the ℓ range of every bin (per-field cuts of its probe).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import panel as pn
from bokeh.models import ColorBar, ColumnDataSource, LinearColorMapper, TapTool
from bokeh.palettes import Viridis256
from bokeh.plotting import figure

from .. import datavector as dvl
from . import tab

KEPT, DROPPED = "#1D9E75", "#e9e8e3"


@tab("Data vector", order=50, group="Inspect")
class DataVectorView:
    def __init__(self, ws):
        self.app = None                    # set by the App: applies changes and recomputes
        self.layer = pn.widgets.RadioButtonGroup(options=["kept", "ℓ max", "ℓ min"], value="kept",
                                                 button_type="light")
        self.layer.param.watch(lambda e: self.app and self.app.redraw_now(self), "value")
        self.pane = pn.pane.Bokeh(sizing_mode="stretch_width", max_width=820, min_width=0)
        self.ells = pn.widgets.Tabulator(pd.DataFrame(), show_index=False, height=320, sizing_mode="stretch_width",
                                         layout="fit_columns", editors={"probe": None, "bin": None},
                                         max_width=620)
        self.ells.on_edit(self._edit_ell)
        self.summary = pn.pane.Markdown("", sizing_mode="stretch_width")
        self.cfg_text = pn.pane.Markdown("", styles={"font-size": "12px", "overflow-wrap": "anywhere"},
                                         sizing_mode="stretch_width", min_width=0)

    def panel(self):
        return pn.Column(
            pn.pane.Markdown("Click a **cell** to drop or keep one spectrum, a **bin label** to drop or keep "
                             "the whole bin. Probe pairs are switched in the sidebar (step 2).",
                             sizing_mode="stretch_width"),
            pn.Row(pn.pane.Markdown("**Colour:**", width=70, sizing_mode="fixed"), self.layer,
                   sizing_mode="stretch_width", max_width=520),
            self.summary, self.pane,
            pn.pane.Markdown("**ℓ range of each bin** (double-click a number to change it)"), self.ells,
            self.cfg_text, sizing_mode="stretch_width", min_width=0)

    # ------------------------------------------------------------------ drawing
    def update(self, ws, results):
        self.ws = ws
        sc = ws.current
        if sc.session is None:
            self.pane.object = None
            self.summary.object = "A loaded Fisher matrix has no data vector to edit."
            return
        s = sc.session
        cfg = s.cfg
        case = cfg.case(sc.name)
        active, kept = dvl.from_case(cfg, case)
        own = dvl.owner(cfg, active)
        fields = [f for f in dvl.field_order(cfg) if f in own]
        n = len(fields)
        if n == 0:
            self.pane.object = None
            self.summary.object = "No angular-spectrum probes in this scenario."
            return
        ranges = dvl.spectrum_ranges(cfg, case, self.app.grid_lmax(s) if self.app else 3000)
        self.fields, self.active, self.kept, self.case = fields, active, kept, case
        xs, ys, colors, values, names, pairs = [], [], [], [], [], []
        layer = self.layer.value
        for i, a in enumerate(fields):
            for j, b in enumerate(fields[: i + 1]):
                pair = dvl._pair(cfg, a, b)
                lo, hi = ranges.get(pair, (0, -1))
                on = pair in kept and lo <= hi
                xs.append(j)
                ys.append(n - 1 - i)
                names.append(f"{b} × {a}")
                pairs.append(pair)
                values.append(float(hi if layer == "ℓ max" else lo) if on else np.nan)
                colors.append(KEPT if on else DROPPED)
        size = 20
        f = figure(width=size * n + 110, height=size * n + 70, x_range=(-2.2, n - 0.5), y_range=(-0.5, n + 0.8),
                   toolbar_location=None, tools="tap", min_border=4, sizing_mode="scale_width")
        src = ColumnDataSource({"x": xs, "y": ys, "c": colors, "v": values, "name": names})
        if layer == "kept":
            r = f.rect("x", "y", 0.92, 0.92, source=src, fill_color="c", line_color=None)
        else:
            finite = [v for v in values if np.isfinite(v)]
            mapper = LinearColorMapper(palette=Viridis256, low=min(finite, default=0), high=max(finite, default=1),
                                       nan_color=DROPPED)
            r = f.rect("x", "y", 0.92, 0.92, source=src, fill_color={"field": "v", "transform": mapper},
                       line_color=None)
            f.add_layout(ColorBar(color_mapper=mapper, width=8, title=layer), "right")
        r.nonselection_glyph = None
        r.selection_glyph = None
        # bin labels (clickable): left of each row and above each column
        lab = ColumnDataSource({"x": [-1.3] * n + list(range(n)), "y": [n - 1 - i for i in range(n)] + [n + 0.1] * n,
                                "t": fields + fields})
        lr = f.rect("x", "y", 0.95, 0.95, source=lab, fill_alpha=0, line_alpha=0)
        f.text("x", "y", "t", source=lab, text_font_size=f"{max(7, min(11, 300 // n))}px", text_align="center",
               text_baseline="middle", text_color="#555")
        lr.nonselection_glyph = None
        lr.selection_glyph = None
        # probe boundaries
        last = None
        for k, fld in enumerate(fields):
            if own[fld] != last and k:
                f.line([k - 0.5, k - 0.5], [-0.5, n - k - 0.5], color="#888", line_width=1)
                f.line([-0.5, k - 0.5], [n - k - 0.5, n - k - 0.5], color="#888", line_width=1)
            last = own[fld]
        f.axis.visible = False
        f.grid.visible = False
        f.outline_line_color = None
        f.select(TapTool).renderers = [r, lr]
        src.selected.on_change("indices", lambda attr, old, new: self._tap_cell(pairs, new))
        lab.selected.on_change("indices", lambda attr, old, new: self._tap_label(fields, new))
        self.pane.object = f
        n_kept = sum(1 for p in pairs if p in kept and ranges.get(p, (0, -1))[0] <= ranges.get(p, (0, -1))[1])
        inv = self.app.inversion_text(s) if self.app else ""
        self.summary.object = f"**{n_kept}** of {len(pairs)} spectra kept · {inv}"
        spec = dvl.to_case(cfg, sc.name, active, kept)
        short = {k: v for k, v in spec.items() if k not in ("name",)}
        txt = "\n".join(f"{k}: {v if not isinstance(v, list) or len(v) < 8 else str(v[:6])[:-1] + ', …]'}"
                        for k, v in short.items())
        self.cfg_text.object = f"In the config:\n```\n{txt}\n```"
        rows = []
        lo_hi = {}
        from ...cuts import field_ranges
        lmin, lmax = field_ranges(cfg.case_fields(case), self.app.grid_lmax(s) if self.app else 3000)
        for (fld, probe), a, b in zip(cfg.case_fields(case), lmin, lmax):
            rows.append({"probe": probe.name, "bin": fld, "ℓ min": int(a), "ℓ max": int(b)})
        self.ells.value = pd.DataFrame(rows)

    # ------------------------------------------------------------------ edits
    def _apply_kept(self, kept):
        sc = self.ws.current
        cfg = sc.session.cfg
        spec = dvl.to_case(cfg, sc.name, self.active, kept)
        cases = [c if c["name"] != sc.name else spec for c in sc.session.raw["cases"]]
        self.app.act(lambda: sc.session.update(cases=cases), compute=True, rebuild=True)

    def _tap_cell(self, pairs, idx):
        if not idx:
            return
        pair = pairs[idx[0]]
        kept = set(self.kept)
        kept.symmetric_difference_update({pair})
        self._apply_kept(kept)

    def _tap_label(self, fields, idx):
        if not idx:
            return
        fld = fields[idx[0] % len(fields)]
        cfg = self.ws.current.session.cfg
        mine = {p for p in dvl.all_spectra(cfg, self.active) if fld in p}
        kept = set(self.kept)
        kept = (kept - mine) if mine & kept else (kept | mine)
        self._apply_kept(kept)

    def _edit_ell(self, event):
        sc = self.ws.current
        df = self.ells.value
        row = df.iloc[event.row]
        probe = row["probe"]
        cfg = sc.session.cfg
        spec = dict(sc.session.raw["probes"][probe])
        fields = cfg.probes[probe].fields
        sub = df[df["probe"] == probe].set_index("bin")
        lmin = [int(sub.loc[f, "ℓ min"]) if f in sub.index else 2 for f in fields]
        lmax = [int(sub.loc[f, "ℓ max"]) if f in sub.index else 10 ** 9 for f in fields]
        self.app.act(lambda: sc.session.set_probe(probe, ell={"method": "per_field", "lmin": lmin, "lmax": lmax}),
                     rebuild=True)
