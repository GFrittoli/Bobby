"""Gallery tab: every plot Bobby can draw, as cards with a small preview.

A preview is shown when docs/gallery/run_<plot>.png exists.
"Draw" makes the plot for the shown scenarios and shows it above the cards.
"""
from __future__ import annotations

import copy
from pathlib import Path

import panel as pn

from . import tab

ROOT = Path(__file__).resolve().parents[3]
PREVIEWS = ROOT / "docs" / "gallery"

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


def _preview(key, width=230):
    path = PREVIEWS / f"{key}.png"
    if path.exists():
        return pn.pane.PNG(str(path), width=width, height=int(width * 0.72), fixed_aspect=False)
    return pn.pane.Markdown("*no preview*", width=width, height=int(width * 0.72),
                            styles={"color": "#999", "text-align": "center"})


@tab("Plot gallery", order=80, group="Help")
class GalleryView:
    def __init__(self, ws):
        self.app = None
        self.ws = ws
        self.heading = pn.pane.Markdown("Pick a plot below: **Draw** makes it for your shown scenarios.")
        self.output = pn.Column(sizing_mode="stretch_width")
        cards = [self._card(f"run_{k}", t, d, lambda e, k=k: self._draw_run(k),
                            disabled=k in ("bias", "sn_derivatives")) for k, t, d in RUN]
        self.body = pn.Column(
            pn.pane.Markdown("### Your scenarios"), pn.FlexBox(*cards),
            sizing_mode="stretch_width")

    def _card(self, key, title, desc, action, disabled=False):
        button = pn.widgets.Button(name="Draw" if not disabled else "From run_forecast.py", button_type="default",
                                   width=230, disabled=disabled)
        button.on_click(action)
        return pn.Column(_preview(key), pn.pane.Markdown(f"**{title}**<br><span style='font-size:12px'>{desc}</span>",
                                                         width=230, height=84), button,
                         styles={"border": "1px solid #ddd", "border-radius": "8px", "padding": "6px"},
                         margin=6, width=250)

    def panel(self):
        return pn.Column(self.heading, self.output, self.body, sizing_mode="stretch_width")

    def update(self, ws, results):
        self.ws, self.results = ws, results

    # ------------------------------------------------------------------ drawing
    def _cfg(self):
        sc = self.ws.current
        if sc.session is None:
            raise ValueError("select a computed scenario (not a loaded matrix) as the active one")
        cfg = copy.copy(sc.session.cfg)
        cfg.plots = {**cfg.plots, "parameters": list(self.ws.shown_params), "cases": None,
                     "colors": {n: r["color"] for n, r in self.results.items()}}
        return cfg

    def _draw_run(self, kind):
        from ... import plots
        try:
            cfg = self._cfg()
            res = self.results
            sc = self.ws.current
            if kind == "triangle":
                figs = [plots.triangle(cfg, res)]
            elif kind == "errors":
                figs = [plots.errors(cfg, res)]
            elif kind == "correlation":
                figs = [plots.correlation(cfg, res, sc.name if sc.name in res else next(iter(res)))]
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
            self.heading.object = f"**{dict((k, t) for k, t, _ in RUN)[kind]}** for the shown scenarios"
            self.output[:] = [pn.pane.Matplotlib(f, dpi=110, tight=True, sizing_mode="stretch_width") for f in figs]
        except Exception as e:                       # noqa: BLE001
            self.heading.object = f"Could not draw {kind}: {type(e).__name__}: {e}"
