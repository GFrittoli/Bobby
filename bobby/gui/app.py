"""The widgets and layout of the GUI. Computing is in session.py / workspace.py, drawing in views/.

Layout: a header (the setup being edited, Load Fisher, Compute Fisher), a
sidebar of five steps (1 Data, 2 Data vector, 3 Settings, 4 Parameters,
5 Numerics) that edit the setup, and in the main area the Fishers strip
(tick to plot, edit, remove, bias), a Get started screen while there is no
Fisher, and the tabs (Results, Inspect, Help). Each browser tab gets its own App and
Workspace; the grids and computed matrices are shared between them.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import panel as pn

from .. import config as config_mod
from . import datavector as dvl
from . import discover
from .views import TABS
from .workspace import Workspace

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

# Fully offline: the Fast design adds a Google Fonts link (Open Sans) whatever font the template sets;
# the template below uses the system font instead.
from panel.theme import fast as _fast  # noqa: E402
for _cls in vars(_fast).values():
    if isinstance(_cls, type) and "font" in (getattr(_cls, "_resources", None) or {}):
        _cls._resources = {**_cls._resources, "font": {}}
TIPS = {
    "ssc": "Super-sample covariance: coupling of all spectra to modes larger than the survey. "
           "Off: instant. On: computed once per scenario (seconds).",
    "lmax": "Use only multipoles up to this value in the active scenario. Instant for the Gaussian part; "
            "with SSC on, the SSC term is recomputed for the cut.",
    "fsky": "Sky fraction of the probe: errors scale roughly as 1/sqrt(f_sky). Recomputed in the background.",
    "noise": "Multiplies the noise of the probe (1 = as configured).",
    "pairs": "One button per probe pair: green = all its spectra, amber = some, grey = none. "
             "Click to switch the whole pair. Single bins and spectra: the Data vector tab.",
    "crossbins": "Spectra between different bins of the same probe (i ≠ j).",
    "grid": "A grid folder (fiducial/ + one folder per parameter) or a tables .npz.",
    "sn": "Optional: folder of supernova luminosity distances (one .npy per parameter).",
}


def _configs():
    return sorted(p.name for p in CONFIGS.glob("*.json") if p.name != "TEMPLATE.json")


def _row(widget, tip):
    return pn.Row(widget, pn.widgets.TooltipIcon(value=tip, width=20), sizing_mode="stretch_width")


def json_key(obj):
    return json.dumps(obj, sort_keys=True, default=str)


class App:
    def __init__(self, config=None):
        pn.extension("tabulator", "codeeditor", notifications=True, sizing_mode="stretch_width")
        self.ws = Workspace()
        self._lmax_cache = {}
        self._config_path = None
        self.views = [cls(self.ws) for cls in TABS]
        for v in self.views:
            v.app = self
        self.tabs = pn.Tabs(*[(v.title, v.panel()) for v in self.views], dynamic=False,
                            sizing_mode="stretch_width", stylesheets=[self._tab_groups_css()])
        self.tabs.param.watch(lambda e: self.redraw(), "active")
        self._stale = set()
        self.bar = pn.Column(sizing_mode="stretch_width", min_width=0)
        self.start = pn.Column(sizing_mode="stretch_width", min_width=0)
        self.status = pn.pane.Markdown("", sizing_mode="stretch_width", min_width=0,
                                       styles={"overflow-wrap": "anywhere"})
        self.overall = pn.indicators.Progress(max=100, value=0, bar_color="primary", height=14,
                                              sizing_mode="stretch_width", align="center")
        self.overall_label = pn.pane.HTML("", margin=(0, 5), width=190, sizing_mode="fixed", align="center")
        self.slots = [(pn.pane.HTML("", sizing_mode="stretch_width", margin=(0, 5), min_width=0, align="center",
                                    styles={"font-size": "13px"}),
                       pn.indicators.Progress(max=100, value=0, width=220, height=10, bar_color="info",
                                              sizing_mode="fixed", align="center"))
                      for _ in range(8)]
        self.progress = pn.Column(pn.Row(self.overall_label, self.overall),
                                  *[pn.Row(a, b, visible=False) for a, b in self.slots], visible=False,
                                  sizing_mode="stretch_width")
        self._batch = 0
        self.lmax = None
        self.steps = pn.Column(sizing_mode="stretch_width")      # one card per step, one open at a time
        self._open_step = 0
        self.error = pn.pane.Alert("", alert_type="danger", visible=False)
        self.setup_label = pn.pane.HTML("", sizing_mode="stretch_width", min_width=0,
                                        styles={"color": "white", "font-size": "13px", "overflow": "hidden",
                                                "white-space": "nowrap", "text-overflow": "ellipsis"})
        self.compute_button = pn.widgets.Button(name="Compute Fisher", button_type="success", height=44,
                                                sizing_mode="stretch_width",
                                                description="Compute the Fisher matrix of this setup and save it")
        self.compute_button.on_click(lambda e: self._open_compute_dialog())
        top_compute = pn.widgets.Button(name="Compute Fisher", button_type="success", width=150, height=34,
                                        sizing_mode="fixed", margin=(8, 10),
                                        description="Compute the Fisher matrix of the setup in the sidebar and save it")
        top_compute.on_click(lambda e: self._open_compute_dialog())
        top_load = pn.widgets.Button(name="Load Fisher", button_type="light", width=120, height=34,
                                     sizing_mode="fixed", margin=(8, 4),
                                     description="Load saved Fisher matrices (.npz / .npy) to plot them")
        top_load.on_click(lambda e: self._open_load_dialog())
        top_grid = pn.pane.HTML("<a href='/gridmaker' target='_blank' style='color:white;font-size:14px;"
                                "text-decoration:none;border:1px solid white;border-radius:5px;padding:6px 12px;"
                                "white-space:nowrap'>Make a grid</a>", margin=(14, 6), sizing_mode="fixed", width=125)
        self.dialog = pn.Column(sizing_mode="stretch_width")
        self.template = pn.template.FastListTemplate(
            title="Bobby", sidebar=[self.error, self.steps, self.compute_button],
            header=[pn.Row(self.setup_label, top_grid, top_load, top_compute, sizing_mode="stretch_width",
                           min_width=0)],
            sidebar_width=420, accent="#2f6d9e", busy_indicator=None, modal=[self.dialog],
            font="system-ui, -apple-system, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif", font_url="",
            main=[pn.Column(self.bar, self.status, self.progress, self.start, sizing_mode="stretch_width"),
                  self.tabs])
        names = _configs()
        asked = (pn.state.session_args or {}).get("config") if pn.state.curdoc else None
        if asked:                                        # /bobby?config=... (e.g. from the grid maker)
            config = asked[0].decode()
        start = Path(config) if config else CONFIGS / next(
            (n for n in names if n == "demo.json"), names[0])
        self.open_config(start)
        self._timer = pn.state.add_periodic_callback(self.tick, period=400)
        pn.state.on_session_destroyed(lambda ctx: self._timer.stop())

    # ================================================================== helpers
    def fail(self, e):
        """Report an error as a notification (it fades out); kept in the alert box only before the page exists."""
        import traceback
        traceback.print_exception(e)
        text = f"{type(e).__name__}: {e}"
        if pn.state.notifications is not None and pn.state.curdoc is not None:
            pn.state.notifications.error(text, duration=10000)
        else:
            self.error.object = f"**{text}**"
            self.error.visible = True

    def notify(self, text, kind="info"):
        if pn.state.notifications is not None:
            getattr(pn.state.notifications, kind)(text, duration=8000)

    def grid_lmax(self, session):
        key = json_key(session.cfg.theory)
        if key not in self._lmax_cache:
            th = session.cfg.theory
            if "cl_grid" in th:
                fid = session.cfg.resolve(th["cl_grid"]["path"]) / "fiducial" / "unlensed" / "fiducial.npz"
                with np.load(fid) as d:
                    self._lmax_cache[key] = int(np.asarray(d["ls"])[-1])
            else:
                self._lmax_cache[key] = int(session.theory()["cls"]["ls"][-1])
        return self._lmax_cache[key]

    def inversion_text(self, session):
        from ..covariance import case_inversion
        cfg = session.cfg
        inv, why = case_inversion(cfg, cfg.case(session.shown_cases[0]))
        saved = cfg.covariance.get("cache", "auto")
        save = (saved is True) or (saved == "auto" and inv != "field")
        return f"covariance inversion: **{inv}**" + (f" ({why})" if why else "") + \
            (" · inverses saved and reused" if save else "")

    def grid_path(self):
        d = self.ws.draft
        if d is None:
            return None
        th = d.session.cfg.theory
        if "cl_grid" in th:
            return d.session.cfg.resolve(th["cl_grid"]["path"])
        if "cl_tables" in th and th["cl_tables"].get("file"):
            return d.session.cfg.resolve(th["cl_tables"]["file"]).parent
        return None

    # ================================================================== the setup (draft)
    def open_config(self, path, case=None):
        """Load one case of a config into the sidebar (the setup to compute)."""
        try:
            path = Path(path)
            self.ws.set_draft(path, case=case)
            self._config_path = path
        except Exception as e:                       # noqa: BLE001
            return self.fail(e)
        self.error.visible = False
        self.rebuild()

    def _tab_groups_css(self):
        """Small group labels (Results / Inspect / Help) and a gap before the first tab of each group."""
        css, last = [], None
        for k, v in enumerate(self.views, start=1):
            group = getattr(v, "group", "Results")
            if group != last:
                gap = "" if last is None else "margin-left: 18px; border-left: 1px solid #ccc; padding-left: 10px;"
                css.append(f".bk-header .bk-tab:nth-child({k}) {{ {gap} }}"
                           f".bk-header .bk-tab:nth-child({k})::before {{ content: '{group}'; display: block; "
                           f"font-size: 10px; color: #999; line-height: 1; margin-bottom: 1px; }}")
                last = group
        return "\n".join(css)

    def rebuild(self):
        """Rebuild the Fishers panel and the sidebar (after the setup or its probes change)."""
        d = self.ws.draft
        self.setup_label.object = (f"<b>Setup:</b> {self.ws.draft_label}" if d is not None else
                                   "<b>Setup:</b> none yet: choose a forecast or a grid in step 1")
        self.compute_button.disabled = d is None
        self.build_bar()
        self.build_steps()
        self.changed()

    # ------------------------------------------------------------------ compute dialog
    def _open_compute_dialog(self):
        d = self.ws.draft
        if d is None:
            return self.notify("Set up a forecast first (step 1)", "warning")
        from .workspace import SAVED
        name = pn.widgets.TextInput(name="Name of this Fisher", value=self.ws._unique(d.name))
        folder = pn.widgets.TextInput(name="Save it in the folder", value=str(SAVED))
        go = pn.widgets.Button(name="Compute and save", button_type="success", width=160)
        cancel = pn.widgets.Button(name="Cancel", width=90)

        def run(e):
            try:
                sc = self.ws.compute_draft(name.value, folder.value)
            except Exception as err:                 # noqa: BLE001
                return self.fail(err)
            self.template.close_modal()
            self.notify(f"Computing {sc.name}; it will be saved in {folder.value}", "info")
            self.build_bar()
            self.tick(force=True)
        go.on_click(run)
        cancel.on_click(lambda e: self.template.close_modal())
        self.dialog[:] = [pn.pane.Markdown("### Compute Fisher\nThe Fisher matrix of the current setup (steps 1–5) "
                                           "is computed in the background and saved as a .npz file, which you can "
                                           "load again later to plot it against others."),
                          name, folder, pn.Row(go, cancel)]
        self.template.open_modal()

    # ------------------------------------------------------------------ the Fishers strip
    def build_bar(self):
        """One line of Fishers (computed and loaded): tick to plot, edit, remove; bias when two are ticked."""
        ws = self.ws
        icon = {"computed": ("✓", "computed"), "not computed": ("●", "settings changed: compute again"),
                "computing": ("⏳", "computing"), "loaded": ("⇩", "loaded from a file")}
        self._statuses = {sc.name: ws.status(sc) for sc in ws.scenarios}
        chips = []
        for sc in ws.scenarios:
            mark, what = icon[self._statuses[sc.name]]
            eye = pn.widgets.Checkbox(value=sc.visible, width=18, sizing_mode="fixed", margin=(9, 2, 0, 6))
            eye.param.watch(lambda e, n=sc.name: self._set_visible(n, e.new), "value")
            label = pn.pane.HTML(
                f"<span title='{what}' style='white-space:nowrap;font-size:13px'><span style='display:inline-block;"
                f"width:10px;height:10px;border-radius:50%;background:{sc.color};margin-right:5px'></span>"
                f"{sc.name} <span style='color:#888'>{mark}</span></span>", margin=(7, 2), sizing_mode="fixed",
                height=24)
            edit = pn.widgets.Button(name="✎", width=30, height=28, sizing_mode="fixed", margin=(3, 1),
                                     button_type="light", description="Edit: load its settings into the sidebar",
                                     disabled=sc.session is None and not (sc.static or {}).get("config"))
            edit.on_click(lambda e, n=sc.name: self._edit(n))
            rm = pn.widgets.Button(name="✕", width=30, height=28, sizing_mode="fixed", margin=(3, 4, 3, 1),
                                   button_type="light", description="Remove from the list (the saved file stays)")
            rm.on_click(lambda e, n=sc.name: (self.ws.remove_named(n), self.build_bar(), self.changed()))
            chips.append(pn.Row(eye, label, edit, rm, sizing_mode="fixed", height=36,
                                styles={"border": "1px solid #d0d7de", "border-radius": "6px",
                                        "background": "white" if sc.visible else "#f6f6f6"}))
        shown = [x for x in ws.visible() if self._statuses.get(x.name) in ("computed", "loaded") and ws.can_bias(x)]
        if len(shown) == 2:
            fixed = dict(height=32, sizing_mode="fixed")
            truth = pn.widgets.Select(options=[x.name for x in shown], value=shown[0].name, width=170,
                                      margin=(3, 4), **fixed)
            go = pn.widgets.Button(name="Compute bias", button_type="warning", width=120, margin=(3, 4), **fixed,
                                   description="Fit the other ticked Fisher's model to data from this 'truth' model")
            go.on_click(lambda e: self._bias(truth.value, [x.name for x in shown if x.name != truth.value][0]))
            chips.append(pn.Row(pn.pane.HTML("<span style='font-size:13px;white-space:nowrap'>Truth:</span>",
                                             margin=(9, 4), sizing_mode="fixed", width=42), truth, go,
                                sizing_mode="fixed", height=38))
        if chips:
            hint = ("Tick to plot · ✎ edit · ✕ remove" if len(shown) == 2 or len(ws.scenarios) < 2 else
                    "Tick to plot · ✎ edit · ✕ remove · tick two computed Fishers to compute a bias")
            self.bar[:] = [pn.pane.HTML(f"<b>Fishers</b> <span style='font-size:12px;color:#777'>{hint}</span>",
                                        margin=(4, 5, 0, 5)),
                           pn.FlexBox(*chips, gap="6px", sizing_mode="stretch_width", min_width=0)]
        else:
            self.bar[:] = []
        self.build_start()

    def build_start(self):
        """Shown until there is a Fisher: what to do first."""
        if self.ws.scenarios:
            self.start[:] = []
            return
        examples = []
        grid = self.grid_path()
        if grid is not None:
            examples = [(f"{e['label']}", e) for e in discover.examples_for(grid)]
        if not examples:
            for name in _configs():
                try:
                    raw = json.loads((CONFIGS / name).read_text())
                except Exception:                    # noqa: BLE001
                    continue
                examples += [(f"{name} · {c['name']}", {"path": str(CONFIGS / name), "case": c["name"]})
                             for c in raw.get("cases", []) if isinstance(c, dict)]
        card = dict(sizing_mode="stretch_width", min_width=0, collapsible=False, styles={"background": "white"})
        blocks = []
        if examples:
            pick = pn.widgets.Select(options={lab: k for k, (lab, _) in enumerate(examples)}, sizing_mode="stretch_width")
            go = pn.widgets.Button(name="Compute this example", button_type="success", width=190)

            def run(e):
                ex = examples[pick.value][1]
                self.open_config(Path(ex["path"]), case=ex.get("case"))
                if self.ws.draft is None:
                    return
                from .workspace import SAVED
                try:
                    sc = self.ws.compute_draft(self.ws._unique(self.ws.draft.name), SAVED)
                except Exception as err:             # noqa: BLE001
                    return self.fail(err)
                self.notify(f"Computing {sc.name}; it will be saved in {SAVED}", "info")
                self.build_bar()
                self.tick(force=True)
            go.on_click(run)
            blocks.append(pn.Card(pn.pane.Markdown("A ready-made setup (for the grid in step 1 when there are some), "
                                                   "loaded into the sidebar and computed.",
                                                   styles={"font-size": "13px"}), pick, go,
                                  title="Try an example", **card))
        own = pn.widgets.Button(name="Open step 1", button_type="primary", width=130)
        own.on_click(lambda e: self.open_step(0))
        blocks.append(pn.Card(pn.pane.Markdown("Point step 1 to your grid folder: probes, bins and parameters are "
                                               "read from it. Then go through steps 2–5 and press **Compute Fisher**.",
                                               styles={"font-size": "13px"}), own, title="Use your own grid", **card))
        load = pn.widgets.Button(name="Load Fisher", width=130)
        load.on_click(lambda e: self._open_load_dialog())
        blocks.append(pn.Card(pn.pane.Markdown("Fishers saved earlier (.npz / .npy) to plot them, compare them or "
                                               "compute a bias between two of them.", styles={"font-size": "13px"}),
                              load, title="Load a saved Fisher", **card))
        self.start[:] = [pn.pane.Markdown("### Get started", margin=(0, 5)),
                         pn.GridBox(*blocks, ncols=len(blocks), sizing_mode="stretch_width", min_width=0)]

    def _open_load_dialog(self):
        from .workspace import SAVED
        up = pn.widgets.FileInput(accept=".npz,.npy", multiple=True, sizing_mode="stretch_width")
        folder = pn.widgets.TextInput(name="…or from the folder", value=str(SAVED), sizing_mode="stretch_width")
        files = pn.widgets.MultiChoice(name="Saved Fishers in that folder", options=[], sizing_mode="stretch_width")

        def refresh(e=None):
            root = Path(folder.value).expanduser()
            files.options = {f.relative_to(root).with_suffix("").as_posix(): str(f) for f in self.ws.saved_files(root)}
        folder.param.watch(refresh, "value")
        refresh()
        go = pn.widgets.Button(name="Load", button_type="primary", width=100)
        cancel = pn.widgets.Button(name="Close", width=90)

        def load(e):
            n = 0
            if up.value:
                values = up.value if isinstance(up.value, list) else [up.value]
                names = up.filename if isinstance(up.filename, list) else [up.filename]
                for v, f in zip(values, names):
                    n += self._load_fisher_bytes(v, f)
            for f in list(files.value):
                n += self._load_saved(f)
            if n:
                self.template.close_modal()
                self.notify(f"{n} Fisher(s) loaded", "success")
        go.on_click(load)
        cancel.on_click(lambda e: self.template.close_modal())
        self.dialog[:] = [pn.pane.Markdown("### Load Fisher\nFisher matrices saved by Bobby (.npz, or the .npy "
                                           "of the original codes). Loaded Fishers can be plotted, edited (when they "
                                           "carry their config) and used for a bias."),
                          pn.pane.Markdown("**From your computer**"), up, folder, files, pn.Row(go, cancel)]
        self.template.open_modal()

    def _edit(self, name):
        try:
            self.ws.edit(name)
        except Exception as e:                       # noqa: BLE001
            return self.fail(e)
        self.rebuild()
        self.notify(f"Settings of {name} loaded into the sidebar", "info")

    def _load_saved(self, path):
        try:
            self.ws.load_fisher(Path(path), Path(path).stem, fiducials=self.ws.fiducials())
        except Exception as e:                       # noqa: BLE001
            self.fail(e)
            return 0
        self.build_bar()
        self.changed()
        return 1

    def _bias(self, truth, analysis):
        try:
            self.ws.bias(truth, analysis)
        except Exception as e:                       # noqa: BLE001
            return self.fail(e)
        self.notify(f"Computing the bias of {analysis} with {truth} as the truth (see the Bias tab)", "info")
        self.tick(force=True)

    def _set_visible(self, name, on):
        self.ws.by_name(name).visible = on
        self.build_bar()
        self.changed()

    def _load_fisher_bytes(self, value, filename):
        try:
            self.ws.load_fisher(value, Path(filename).stem, fiducials=self.ws.fiducials())
        except Exception as e:                       # noqa: BLE001
            self.fail(e)
            return 0
        self.build_bar()
        self.changed()
        return 1

    # ================================================================== sidebar steps
    STEPS = ["Data", "Data vector", "Settings", "Parameters", "Numerics"]

    def build_steps(self):
        """Five cards, one open at a time; the header of each says what is chosen in it."""
        d = self.ws.draft
        if d is None:
            none = pn.pane.Markdown("Choose a forecast or a grid in step 1.")
            bodies = [self.step_data()] + [none] * 4
            summaries = ["choose a forecast or a grid"] + [""] * 4
        else:
            bodies = [self.step_data(), self.step_datavector(), self.step_settings(), self.step_parameters(),
                      self.step_numerics()]
            summaries = self.step_summaries()
        cards = []
        for k, (title, body, summary) in enumerate(zip(self.STEPS, bodies, summaries)):
            if k < len(self.STEPS) - 1 and d is not None:
                nxt = pn.widgets.Button(name=f"Next: {k + 2} {self.STEPS[k + 1]} →", button_type="light",
                                        width=200, align="end")
                nxt.on_click(lambda e, k=k: self.open_step(k + 1))
                body = pn.Column(body, nxt, sizing_mode="stretch_width")
            elif d is not None:
                body = pn.Column(body, pn.pane.Markdown("<span style='font-size:12px;color:#555'>Done? Press "
                                                        "<b>Compute Fisher</b> below (or at the top).</span>"),
                                 sizing_mode="stretch_width")
            header = pn.pane.HTML(f"<div style='line-height:1.25'><b>{k + 1} {title}</b><br><span style='font-size:"
                                  f"11.5px;color:#666;font-weight:normal'>{summary}</span></div>",
                                  sizing_mode="stretch_width", min_width=0,
                                  styles={"overflow": "hidden", "text-overflow": "ellipsis", "text-align": "left",
                                          "white-space": "nowrap"})
            card = pn.Card(body, header=header, collapsed=k != self._open_step, sizing_mode="stretch_width",
                           margin=(3, 5), header_background="#f4f6f8" if k != self._open_step else "#e3ecf5")
            card.param.watch(lambda e, k=k: self._step_toggled(k, e.new), "collapsed")
            cards.append(card)
        self.steps[:] = cards

    def _step_toggled(self, k, collapsed):
        if collapsed:
            if self._open_step == k:
                self._open_step = -1
            self.steps[k].header_background = "#f4f6f8"
            return
        self._open_step = k
        for j, c in enumerate(self.steps):
            if j != k and not c.collapsed:
                c.collapsed = True
        self.steps[k].header_background = "#e3ecf5"

    def open_step(self, k):
        """Open step k (0-based) and close the others."""
        if 0 <= k < len(self.steps):
            self.steps[k].collapsed = False
            self._step_toggled(k, False)

    def step_summaries(self):
        """One line per step: what is chosen in it."""
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        case = cfg.case(sc.name)
        data = self.ws.draft_label.replace("case ", "")
        active, kept = dvl.from_case(cfg, case)
        n_all = len(dvl.all_spectra(cfg, active))
        names = " + ".join(dvl.probe_label(cfg, n, among=active) for n in active)
        dv = f"{names} · {len(kept)} of {n_all} spectra" if names else "no probe"
        chosen = s.raw.get("_chosen", {})
        bits = []
        if cfg.ssc.get("enabled"):
            bits.append("SSC on (" + {"pyssc": "PySSC", "spaceborne": "Spaceborne σ²_b", "file": "S file",
                                      "spaceborne_full": "Spaceborne full"}.get(
                cfg.ssc.get("s_method", "pyssc"), "?") + ")")
        else:
            bits.append("SSC off")
        for n in active:
            presets = s.raw.get("_presets", {}).get(n, {})
            if presets:
                from .canonical import apply_preset
                ok = chosen.get(n) in presets and apply_preset(s.raw, n, chosen[n])[n] == s.raw["probes"][n]
                bits.append(f"{dvl.probe_label(cfg, n, among=active)} {chosen[n] if ok else 'custom'}")
        if s.lmax_cap:
            bits.append(f"ℓ ≤ {s.lmax_cap}")
        free = [p for p in cfg.all_parameters if p not in cfg.fixed]
        priors = [p for p in cfg.raw.get("priors", {}).get("list", []) if p.get("enabled", True)]
        par = f"{len(free)} varied · {len(cfg.fixed)} fixed · {len(priors)} prior{'s' if len(priors) != 1 else ''}"
        der = cfg.derivatives["method"] if "cl_grid" in cfg.theory else "derivatives from the tables"
        from ..covariance import case_inversion
        try:
            inv = case_inversion(cfg, case)[0]
        except Exception:                            # noqa: BLE001
            inv = cfg.covariance.get("inversion")
        return [data, dv, " · ".join(bits), par, f"{der} · {inv} inversion"]

    # ------------------------------------------------------------------ 1 Data
    def step_data(self):
        names = _configs()
        current = self._config_path.name if self._config_path is not None and self._config_path.name in names else None
        select = pn.widgets.Select(name="Forecast config", options=names, value=current or names[0])
        cases = pn.widgets.Select(name="Case", options=[], sizing_mode="stretch_width")

        def fill(e=None):
            try:
                raw = json.loads((CONFIGS / select.value).read_text())
                cases.options = [c["name"] for c in raw["cases"] if isinstance(c, dict)]
                if self.ws.draft is not None and select.value == current:
                    cases.value = self.ws.draft_label.split("case ")[-1] if "case " in self.ws.draft_label else None
            except Exception:                        # noqa: BLE001
                cases.options = []
        select.param.watch(fill, "value")
        fill()
        use = pn.widgets.Button(name="Use this case", button_type="primary", width=130)
        use.on_click(lambda e: self.open_config(CONFIGS / select.value, case=cases.value))
        grid = pn.widgets.TextInput(name="Grid / tables folder", placeholder="/path/to/grid",
                                    description=TIPS["grid"])
        sn = pn.widgets.TextInput(name="Supernova d_L folder (optional)", placeholder="/path/to/dL",
                                  description=TIPS["sn"])
        found = pn.Column(sizing_mode="stretch_width")
        inspect = pn.widgets.Button(name="Inspect", width=90)
        inspect.on_click(lambda e: self._inspect(grid.value, sn.value, found))
        return pn.Column(pn.pane.Markdown("**A forecast config**", margin=(0, 5)), select, cases, use,
                         pn.layout.Divider(), pn.pane.Markdown("**…or your own grid**", margin=(0, 5)),
                         grid, sn, inspect, found, pn.layout.Divider(),
                         pn.pane.Markdown("**Ready-made setups for this grid**", margin=(0, 5)), self.step_examples(),
                         sizing_mode="stretch_width")

    def _inspect(self, path, sn, found):
        try:
            info = discover.inspect_grid(path, sn_folder=sn or None)
        except Exception as e:                       # noqa: BLE001
            found[:] = [pn.pane.Alert(str(e), alert_type="warning")]
            return
        w = [f for f in info["fields"] if f.startswith("W")]
        gc = pn.widgets.MultiChoice(name="Galaxy clustering bins", options=w, value=info["clustering"])
        lines = [f"**Found:** CMB {', '.join(dvl.SHORT.get(f, f) for f in info['cmb']) or '-'} · "
                 f"{len(info['clustering'])} clustering + {len(info['lensing'])} lensing bins · ℓ ≤ {info['lmax']}"
                 + (f" · supernovae ({info['sn']['n_sn']})" if info["sn"] else ""),
                 f"<span style='font-size:12px'>Bins: {info['bins_how']}</span>",
                 "**Parameters:** " + "; ".join(f"{g}: {', '.join(v)}" for g, v in info["groups"].items()),
                 f"**Fiducials:** {info['fiducials_from']}"]
        alerts = [pn.pane.Alert(x, alert_type="warning") for x in info["warnings"]]
        name = pn.widgets.TextInput(name="Setup name", value=Path(path).name)
        create = pn.widgets.Button(name="Use this grid", button_type="primary")

        def go(e):
            raw = discover.starter_config(info, name.value or "my_forecast", gc=gc.value,
                                          wl=[f for f in w if f not in gc.value])
            raw["cases"][0]["name"] = name.value or "all"
            try:
                self.ws.set_draft(raw, ROOT, label=f"grid {Path(path).name}")
                self._config_path = None
            except Exception as err:                 # noqa: BLE001
                return self.fail(err)
            self.rebuild()
        create.on_click(go)
        found[:] = [pn.pane.Markdown("\n\n".join(lines)), gc,
                    pn.pane.Markdown("<span style='font-size:12px'>Lensing bins: the other W bins.</span>"),
                    *alerts, name, create]

    # ------------------------------------------------------------------ examples (in step 1)
    def step_examples(self):
        grid = self.grid_path()
        if grid is None:
            return pn.pane.Markdown("<span style='font-size:12px'>Choose a forecast or a grid above first.</span>")
        ex = discover.examples_for(grid)
        if not ex:
            return pn.pane.Markdown(f"No ready-made setups found for `{grid.name}`: configs in `configs/` that use "
                                    "this grid, or .json files in the grid folder (or its `examples/`), appear here.")
        pick = pn.widgets.Select(name=f"Ready-made setups for {grid.name}", options={e["label"]: k for k, e in enumerate(ex)})
        note = pn.pane.Markdown("", styles={"font-size": "12px"}, sizing_mode="stretch_width")

        def show(e=None):
            n = ex[pick.value]["note"]
            note.object = (n[:400] + "…") if len(n) > 400 else n
        pick.param.watch(show, "value")
        show()
        use = pn.widgets.Button(name="Use this setup", button_type="primary", width=140)
        use.on_click(lambda e: self.open_config(Path(ex[pick.value]["path"]), case=ex[pick.value]["case"]))
        return pn.Column(pn.pane.Markdown("<span style='font-size:12px'>Found from the grid's path: the configs "
                                          "that use it and the .json files next to it.</span>"),
                         pick, note, use, sizing_mode="stretch_width")

    # ------------------------------------------------------------------ 2 Data vector
    def _selection(self):
        sc = self.ws.current
        cfg = sc.session.cfg
        active, kept = dvl.from_case(cfg, cfg.case(sc.name))
        return sc, cfg, active, kept

    def _write_selection(self, active, kept, rebuild=True):
        sc, cfg, _, _ = self._selection()
        spec = dvl.to_case(cfg, sc.name, active, kept)
        cases = [c if c["name"] != sc.name else spec for c in sc.session.raw["cases"]]
        self.act(lambda: sc.session.update(cases=cases), compute=True, rebuild=rebuild)

    def step_datavector(self):
        sc, cfg, active, kept = self._selection()
        labels = {n: dvl.probe_label(cfg, n) for n in cfg.probes}
        opts = {labels[n] + (f"  ({n})" if labels[n] != n else ""): n for n in cfg.probes}
        probes = pn.widgets.CheckBoxGroup(options=opts, value=[n for n in cfg.probes if n in active])

        def on_probes(e):
            a, k = list(active), set(kept)
            for n in set(e.new) - set(e.old):
                a, k = dvl.activate(cfg, a, k, n, True)
            for n in set(e.old) - set(e.new):
                a, k = dvl.activate(cfg, a, k, n, False)
            self._write_selection(a, k)
        probes.param.watch(on_probes, "value")
        cl = [n for n in active if cfg.probes[n].is_cl]
        short = {n: dvl.probe_label(cfg, n, among=active) for n in active}
        own = dvl.owner(cfg, active)
        has_bins = any(len(cfg.probes[n].fields) > 1 for n in cl)
        cross_bins = pn.widgets.Checkbox(name="cross-correlations between bins",
                                         value=any(x != y and own[x] == own[y] for x, y in kept), visible=has_bins)
        cross_bins.param.watch(lambda e: self._write_selection(active, dvl.set_cross_bins(cfg, active, kept, e.new)),
                               "value")
        grid = [pn.pane.Markdown("")] + [pn.pane.Markdown(f"**{short[n]}**", align="center") for n in cl]
        for i, a in enumerate(cl):
            grid.append(pn.pane.Markdown(f"**{short[a]}**"))
            for j, b in enumerate(cl):
                if j < i:
                    grid.append(pn.pane.Markdown(""))
                    continue
                state = dvl.block_state(cfg, active, kept, a, b)
                btn = pn.widgets.Button(name={"all": "✓", "some": "◐", "none": "·"}[state], width=38, height=30,
                                        button_type={"all": "success", "some": "warning", "none": "light"}[state])
                btn.on_click(lambda e, a=a, b=b, st=state: self._write_selection(
                    active, dvl.set_block(cfg, active, kept, a, b, st != "all", cross_bins.value)))
                grid.append(btn)
        pre = dvl.presets(cfg, active or dvl._default_active(cfg))
        groups = {}
        for label, (_, _, group) in pre.items():
            groups.setdefault(group, []).append(label)
        preset = pn.widgets.Select(name="Presets of the data vector", groups={"": ["Choose…"], **groups},
                                   value="Choose…")
        preset.param.watch(lambda e: e.new in pre and self._write_selection(pre[e.new][0], pre[e.new][1]), "value")
        n_all = len(dvl.all_spectra(cfg, active))
        return pn.Column(
            pn.pane.Markdown("**Probes**"), probes, preset,
            _row(pn.pane.Markdown(f"**Probe pairs** · {len(kept)} of {n_all} spectra kept"), TIPS["pairs"]),
            pn.GridBox(*grid, ncols=len(cl) + 1) if cl else pn.pane.Markdown("No angular-spectrum probe."),
            _row(cross_bins, TIPS["crossbins"]),
            pn.pane.Markdown("<span style='font-size:12px'>Single bins and single spectra, and ℓ ranges: "
                             "the **Data vector** tab.</span>"), sizing_mode="stretch_width")

    # ------------------------------------------------------------------ 3 Settings
    PROBE_TITLE = {"cmb_T": "CMB temperature T", "cmb_E": "CMB polarisation E", "cmb_phi": "CMB lensing φ",
                   "clustering": "Galaxy clustering (GC)", "lensing": "Weak lensing (WL)", "supernovae": "Supernovae"}

    def step_settings(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        hi = self.grid_lmax(s)
        self.lmax = pn.widgets.IntSlider(name="ℓ_max cap (this scenario)", start=2, end=hi, step=10,
                                         value=int(s.lmax_cap or hi))
        self.lmax.param.watch(lambda e: self.set_lmax(e.new), "value_throttled")
        case = cfg.case(sc.name)
        cards = []
        for n in s.raw["probes"]:
            if n not in cfg.probes:
                continue
            on = n in case.probes
            cards.append(pn.Card(*self._probe_settings(s, n), title=f"{self.PROBE_TITLE.get(n, n)}"
                                 + ("" if on else "  (not in the data vector)"),
                                 collapsed=not on or len(case.probes) > 2, sizing_mode="stretch_width",
                                 **({} if on else {"header_background": "#f2f2f2"})))
        return pn.Column(self._ssc_settings(s), self._cuts_settings(s, sc.name), _row(self.lmax, TIPS["lmax"]),
                         *cards, sizing_mode="stretch_width")

    def _cuts_settings(self, s, case):
        """Named sets of scale cuts (the ℓ cuts of every probe at once)."""
        current = s.case_cuts(case)
        options = {"each probe's own ℓ cuts": "", **{n: n for n in s.cfg.scale_cuts}}
        sel = pn.widgets.Select(name="set of scale cuts", options=options, value=current or "")
        sel.param.watch(lambda e: self.act(lambda: s.use_cuts(e.new or None, case), compute=True, rebuild=True),
                        "value")
        name = pn.widgets.TextInput(name="save the current cuts as", placeholder="pess, opt, kmax0.1, …")
        save = pn.widgets.Button(name="Save", width=70, margin=(24, 5))
        save.on_click(lambda e: name.value.strip() and self.act(lambda: s.save_cuts(name.value, case), rebuild=True))
        items = [sel, pn.Row(name, save)]
        if current:
            delete = pn.widgets.Button(name=f"Delete '{current}'", width=140)
            delete.on_click(lambda e: self.act(lambda: s.delete_cuts(current), compute=True, rebuild=True))
            items.append(delete)
        items.append(pn.pane.Markdown(
            "<span style='font-size:12px'>A set holds the ℓ cuts of every probe; while one is in use, the ℓ cuts "
            "of the probes below edit the set. The scan of a cut (errors and bias against k_max, ℓ_max or σ_max) "
            "is in the desktop window and in <code>run_forecast.py --scan</code>.</span>"))
        return pn.Card(*items, title=f"Scale cuts · {current or 'per probe'}", collapsed=True,
                       sizing_mode="stretch_width")

    S_METHODS = {"PySSC (CLASS), on the redshift kernels": "pyssc",
                 "Spaceborne σ²_b(z₁,z₂) (CCL), on the same kernels": "spaceborne",
                 "From a file (.npz with S and its pairs)": "file",
                 "Spaceborne, full SSC (its responses and kernels)": "spaceborne_full"}
    CLEANING = {"fabien: zero a whole curve if any |R| > threshold": "fabien",
                "entry: zero only the entries with |R| > threshold": "entry",
                "clip: clip R to ± threshold": "clip",
                "none: no magnitude cut (non-finite values zeroed)": "none"}
    SSC_DEFAULTS = {"kernels_dir": ROOT / "data" / "ssc" / "kernels",
                    "response_file": ROOT / "data" / "ssc" / "responses.npz"}

    @staticmethod
    def _save_upload(upload):
        """Save a FileInput's file to outputs/gui/uploads/ and return its path."""
        folder = ROOT / "outputs" / "gui" / "uploads"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / Path(upload.filename).name
        target.write_bytes(upload.value)
        return str(target)

    def _ssc_settings(self, s):
        """Super-sample covariance: on/off, where S comes from, the responses, which probes take part."""
        cfg = s.cfg
        ssc = dict(s.raw.get("ssc", {}))
        on = pn.widgets.Checkbox(name="Include the super-sample covariance", value=bool(cfg.ssc.get("enabled")),
                                 styles={"font-weight": "bold"})
        on.param.watch(lambda e: self.act(lambda: s.set_ssc(e.new), rebuild=True), "value")
        method = pn.widgets.Select(name="S matrix (background variance σ²_b per spectrum)",
                                   options=self.S_METHODS, value=ssc.get("s_method", "pyssc"))
        default = {k: str(ssc.get(k) or self.SSC_DEFAULTS.get(k, "")) for k in ("kernels_dir", "response_file")}
        kernels = pn.widgets.TextInput(name="Redshift kernels folder",
                                       description="Folder with kernels*.npy, keys*.npy and z.npy",
                                       value=default["kernels_dir"])
        pyssc = pn.widgets.TextInput(name="PySSC folder (empty: installed PySSC)",
                                     value=str(ssc.get("pyssc_dir", "")))
        try:
            from ..ssc_spaceborne import spaceborne_python
            found = spaceborne_python(cfg)
        except Exception:                            # noqa: BLE001
            found = ""
        sbpy = pn.widgets.TextInput(name="Spaceborne environment's python (empty: automatic)",
                                    value=str(ssc.get("spaceborne_python", "")),
                                    placeholder=found or "/path/to/envs/spaceborne/bin/python")
        sfile = pn.widgets.TextInput(name="S file (.npz with 'S' and 'pairs')", value=str(ssc.get("s_file", "")),
                                     placeholder="outputs/<run>/intermediates/S_….npz")
        sup = pn.widgets.FileInput(accept=".npz", sizing_mode="stretch_width")
        sup.param.watch(lambda e: setattr(sfile, "value", self._save_upload(sup)), "value")
        from ..ssc_spaceborne_full import TEMPLATE
        try:
            from ..ssc_spaceborne_full import spaceborne_main
            main_found = str(spaceborne_main(cfg))
        except Exception:                            # noqa: BLE001
            main_found = ""
        sbmain = pn.widgets.TextInput(name="Spaceborne's main.py (empty: automatic)",
                                      value=str(ssc.get("spaceborne_main", "")),
                                      placeholder=main_found or "/path/to/Spaceborne/main.py")
        sbcfg = pn.widgets.TextInput(name="Spaceborne config (.yaml): survey, n(z), biases, IA, mask",
                                     value=str(ssc.get("spaceborne_config", "")), placeholder=str(TEMPLATE),
                                     description="Its bins must be the grid's bins, in the same order. Bobby sets "
                                                 "the ℓ nodes, the survey area (from f_sky), the cosmology (from the "
                                                 "fiducials) and the output paths.")
        sbup = pn.widgets.FileInput(accept=".yaml,.yml", sizing_mode="stretch_width")
        sbup.param.watch(lambda e: setattr(sbcfg, "value", self._save_upload(sbup)), "value")
        sbresp = pn.widgets.Select(name="Responses of P(k)", options={"as in the config": "",
                                                                       "halo model": "halo_model",
                                                                       "separate universe": "separate_universe"},
                                   value=ssc.get("spaceborne_responses", ""))
        sbnodes = pn.widgets.IntInput(name="ℓ nodes (log-spaced)", value=int(ssc.get("spaceborne_nodes", 40)),
                                      start=10, end=400, width=150)
        notes = {
            "pyssc": "Sᵢⱼ = ∫∫ dV₁dV₂ Wᵢ σ²_b Wⱼ / (Iᵢ Iⱼ), computed by PySSC with CLASS, convention 0 "
                     "(Lacasa & Grain 2019; the only one valid for these kernels). Cached per set of spectra.",
            "spaceborne": "σ²_b(z₁,z₂) from Spaceborne (full sky, CCL with the same cosmology), averaged here over "
                          "the same kernels. Needs Spaceborne in its own environment. Agrees with PySSC to ~2% for "
                          "the galaxy kernels.",
            "file": "Any precomputed S (e.g. from another code). Bobby saves each S it computes as "
                    "outputs/<run>/intermediates/S_….npz, which can be reused here.",
            "spaceborne_full": "Spaceborne computes the SSC itself: its responses of P(k) inside the redshift "
                               "integral, its kernels and the σ²_b of the survey footprint. Bobby adds CMB "
                               "lensing φ (CCL kernel, Spaceborne's responses). Run once per setup (minutes), "
                               "then cached. No response file."}
        body = pn.Column(sizing_mode="stretch_width")

        responses = pn.Column(sizing_mode="stretch_width")

        def draw(m):
            body[:] = ({"pyssc": [kernels, pyssc], "spaceborne": [kernels, sbpy], "file": [sfile, sup],
                        "spaceborne_full": [sbcfg, sbup, sbresp, sbnodes, sbmain, sbpy]}[m]
                       + [pn.pane.HTML(f"<span style='font-size:12px;color:#555'>{notes[m]}</span>",
                                       sizing_mode="stretch_width")])
            responses.visible = m != "spaceborne_full"
        method.param.watch(lambda e: draw(e.new), "value")
        draw(method.value)
        resp = pn.widgets.TextInput(name="Response file R_ℓ = dlnC_ℓ/dδ_b (.npz)",
                                    description="One response curve per spectrum (e.g. 'G1-L3'), from ℓ = 2",
                                    value=default["response_file"])
        rup = pn.widgets.FileInput(accept=".npz", sizing_mode="stretch_width")
        rup.param.watch(lambda e: setattr(resp, "value", self._save_upload(rup)), "value")
        clean = pn.widgets.Select(name="Cleaning of unstable responses",
                                  description="R = dlnC/dδ_b diverges where C_ℓ crosses zero",
                                  options=self.CLEANING, value=ssc.get("response_cleaning", "fabien"))
        thr = pn.widgets.FloatInput(name="threshold on |R|", value=float(ssc.get("response_threshold", 5.0)), width=130)
        responses[:] = [pn.pane.Markdown("**Responses**", margin=(8, 5, 0, 5)), resp, rup, clean, thr]
        apply = pn.widgets.Button(name="Apply", button_type="primary", width=90)

        def go(e):
            new = {**ssc, "enabled": bool(cfg.ssc.get("enabled")), "s_method": method.value,
                   "kernels_dir": kernels.value, "response_file": resp.value, "response_cleaning": clean.value,
                   "response_threshold": thr.value}
            if method.value == "spaceborne_full" and sbnodes.value != 40:
                new["spaceborne_nodes"] = int(sbnodes.value)
            else:
                new.pop("spaceborne_nodes", None)
            full = method.value == "spaceborne_full"
            for key, w in (("pyssc_dir", pyssc), ("spaceborne_python", sbpy), ("s_file", sfile),
                           ("spaceborne_main", sbmain), ("spaceborne_config", sbcfg), ("spaceborne_responses", sbresp)):
                if w.value and (full or key not in ("spaceborne_main", "spaceborne_config", "spaceborne_responses")):
                    new[key] = w.value
                else:
                    new.pop(key, None)
            if method.value == "file" and not sfile.value:
                return self.notify("Give the S file", "error")
            self.act(lambda: s.replace(ssc=new), rebuild=True)
            self.notify("SSC settings applied" + ("" if cfg.ssc.get("enabled") else " (SSC is off: switch it on "
                                                                                     "to use them)"), "info")
        apply.on_click(go)
        tracers = []
        for n, p in cfg.probes.items():
            if p.kind in ("galaxy_clustering", "weak_lensing"):
                letter = {"galaxy_clustering": "G", "weak_lensing": "L"}[p.kind]
                cb = pn.widgets.Checkbox(name=f"{self.PROBE_TITLE.get(n, n)}", value=bool(p.spec.get("ssc_tracer")))
                cb.param.watch(lambda e, n=n, letter=letter: self.act(
                    lambda: s.set_probe(n, ssc_tracer=letter if e.new else None), rebuild=True), "value")
                tracers.append(cb)
        label = {"pyssc": "PySSC", "spaceborne": "Spaceborne σ²_b", "file": "S from a file",
                 "spaceborne_full": "Spaceborne full"}.get(ssc.get("s_method", "pyssc"), "?")
        state = f"on · {label}" if cfg.ssc.get("enabled") else "off"
        return pn.Card(
            _row(on, TIPS["ssc"]),
            method, body,
            responses,
            pn.pane.Markdown("**Probes with a response**", margin=(8, 5, 0, 5)), *tracers,
            pn.pane.Markdown("<span style='font-size:12px;color:#555'>CMB lensing φ always uses its response; T and "
                             "E have none. f_sky of the SSC follows the f_sky rule of the covariance (5 Numerics → "
                             f"Covariance: now <b>{cfg.covariance['fsky_method']}</b>).</span>"),
            apply, title=f"Super-sample covariance · {state}", collapsed=True, sizing_mode="stretch_width")

    def _probe_settings(self, s, n):
        """Widgets of one physical probe: preset, f_sky, ℓ cuts, noise (and shear bias)."""
        cfg = s.cfg
        p = cfg.probes[n]
        spec = s.raw["probes"][n]
        presets = s.raw.get("_presets", {}).get(n, {})
        chosen = s.raw.get("_chosen", {}).get(n)
        items = []
        if presets:
            from .canonical import apply_preset, preset_summary
            hi_ = self.grid_lmax(s)
            options = {f"{lab}: {preset_summary(sp, hi_)}": lab for lab, sp in presets.items()}
            if chosen not in presets or apply_preset(s.raw, n, chosen)[n] != spec:
                # edited after choosing a preset (ℓ cuts, f_sky, noise...): say so instead of naming the preset
                options = {f"custom: {preset_summary(spec, hi_)}": "__custom__", **options}
                chosen = "__custom__"
            pre = pn.widgets.Select(name="Preset", options=options, value=chosen,
                                    description="Settings of this probe in the config you opened (e.g. the CMB "
                                                "experiment, or the pessimistic / optimistic ℓ cuts). Choosing one "
                                                "sets ℓ cuts, f_sky and noise below.")

            def use(e, n=n):
                if e.new == "__custom__":
                    return
                probes = apply_preset(s.raw, n, e.new)
                self.act(lambda: s.replace(probes=probes, _chosen={**s.raw.get("_chosen", {}), n: e.new}),
                         rebuild=True)
            pre.param.watch(use, "value")
            items.append(pre)
        if not p.is_cl:
            rs = p.spec.get("rescale") or {}
            items.append(pn.pane.Markdown(f"Sample: {p.spec['sample'].get('survey')}"
                                          + (f", rescaled to {rs.get('n_target')} supernovae" if rs else "")))
            return items
        fsky = pn.widgets.FloatSlider(name="f_sky", start=0.01, end=1.0, step=0.01, value=float(p.spec["fsky"]))
        fsky.param.watch(lambda e, n=n: self.act(lambda: s.set_probe(n, fsky=e.new)), "value_throttled")
        items.append(_row(fsky, TIPS["fsky"]))
        items += self._ell_settings(s, n, s.effective_probe(n), spec)
        items += self._noise_settings(s, n, p, spec)
        if p.kind == "weak_lensing":
            sb = pn.widgets.Checkbox(name="multiplicative shear bias per bin", value=bool(p.spec.get("shear_bias")))
            sb.param.watch(lambda e, n=n: self.act(lambda: s.set_probe(n, shear_bias=e.new), rebuild=True), "value")
            items.append(sb)
        return items

    def _ell_settings(self, s, n, p, spec):
        hi = self.grid_lmax(s)
        ell = p.spec["ell"]
        tomographic = len(p.fields) > 1
        modes = ["flat ℓ max", "per bin", "k_max"] if tomographic else ["flat ℓ max"]
        current = {"uniform": "flat ℓ max", "per_field": "per bin", "kmax": "k_max", "kmax_nl": "k_max"}[ell["method"]]
        mode = pn.widgets.RadioButtonGroup(options=modes, value=current if current in modes else modes[0],
                                           button_type="light", sizing_mode="stretch_width")
        body = pn.Column(sizing_mode="stretch_width")

        def draw(m):
            if m == "flat ℓ max":
                lo = pn.widgets.IntInput(name="ℓ min", value=int(ell.get("lmin", 2) if np.isscalar(ell.get("lmin", 2))
                                                                 else min(ell["lmin"])), width=100)
                up = pn.widgets.IntInput(name="ℓ max", value=int(min(ell.get("lmax", hi) if np.isscalar(
                    ell.get("lmax", hi)) else max(ell["lmax"]), hi)), width=100)
                apply = pn.widgets.Button(name="Apply", width=70, margin=(24, 5))
                apply.on_click(lambda e: self.act(lambda: s.set_probe(n, ell={
                    "method": "uniform", "lmin": lo.value, "lmax": up.value}), rebuild=True))
                body[:] = [pn.Row(lo, up, apply)]
            elif m == "per bin":
                body[:] = [pn.pane.Markdown("<span style='font-size:12px'>Edit the ℓ range of each bin in the "
                                            "**Data vector** tab (table next to the matrix). The presets (pess / "
                                            "opt) set them for you.</span>")]
            else:
                fid = s.cfg.fiducials
                kmax = pn.widgets.FloatInput(name="k_max [h/Mpc]", value=float(ell.get("kmax", 0.25)), step=0.05,
                                             width=120)
                cap = pn.widgets.IntInput(name="ℓ max cap (0: none)", width=120,
                                          value=int(ell["lmax"]) if ell["method"] == "kmax" and "lmax" in ell else 0)
                lo = pn.widgets.IntInput(name="ℓ min", value=int(ell.get("lmin", 10) if np.isscalar(ell.get("lmin", 10))
                                                                 else min(ell["lmin"])), width=90)
                z = pn.widgets.TextInput(name=f"mean redshift of each bin ({len(p.fields)} values)",
                                         value=", ".join(f"{x:g}" for x in ell.get("z_mean", [])),
                                         placeholder="0.2, 0.35, 0.5, …")
                bg = ell.get("background") or {}
                om = pn.widgets.FloatInput(name="Ω_m (distances)", width=120,
                                           value=round(float(bg.get("Omegam", fid.get("Omegam", 0.32))), 6))
                h0 = pn.widgets.FloatInput(name="H0", value=round(float(bg.get("H0", fid.get("H0", 67.0))), 4),
                                           width=100)
                note = pn.pane.Markdown("<span style='font-size:12px'>ℓ_max of bin i = ⌊k_max χ(z_i) h − ½⌋ "
                                        "(flat ΛCDM χ).</span>")
                apply = pn.widgets.Button(name="Apply", width=70)

                def go(e):
                    try:
                        zs = [float(x) for x in z.value.replace(",", " ").split()]
                    except ValueError:
                        return self.notify("Write the redshifts as numbers separated by commas", "error")
                    if len(zs) != len(p.fields):
                        return self.notify(f"Give {len(p.fields)} redshifts, one per bin", "error")
                    new = {"method": "kmax", "kmax": kmax.value, "lmin": lo.value, "z_mean": zs,
                           "background": {"Omegam": om.value, "H0": h0.value}}
                    if cap.value:
                        new["lmax"] = int(cap.value)
                    self.act(lambda: s.set_probe(n, ell=new), rebuild=True)
                apply.on_click(go)
                body[:] = [pn.Row(kmax, lo, cap), z, pn.Row(om, h0), note, apply]
        mode.param.watch(lambda e: draw(e.new), "value")
        draw(mode.value)
        return [pn.pane.Markdown("**ℓ cuts**", margin=(10, 5, 0, 5)), mode, body]

    NOISE_METHODS = {"file": "curve file", "shot": "shot noise", "shape": "shape noise", "white": "white + beam",
                     "constant": "constant value", "zero": "no noise"}

    def _noise_settings(self, s, n, p, spec):
        noise = dict(p.spec["noise"])
        kinds = ["file", "constant", "zero"] + {"cmb": ["white"], "galaxy_clustering": ["shot"],
                                                "weak_lensing": ["shape"]}.get(p.kind, [])
        labels = {self.NOISE_METHODS[k]: k for k in kinds}
        method = pn.widgets.Select(name="Noise", options=labels, value=noise["method"] if noise["method"] in kinds
                                   else "zero")
        body = pn.Column(sizing_mode="stretch_width")

        def apply(new):
            new = {k: v for k, v in new.items() if v not in (None, "")}
            if noise.get("factor") not in (None, 1, 1.0):
                new["factor"] = noise["factor"]
            self.act(lambda: s.set_probe(n, noise=new), rebuild=True)

        def draw(m):
            if m == "file":
                path = pn.widgets.TextInput(name="File (.npz with blocks, or .txt/.dat/.npy curve)",
                                            value=str(noise.get("file", "")), placeholder="/path/to/noise.npz")
                upload = pn.widgets.FileInput(accept=".npz,.npy,.txt,.dat", sizing_mode="stretch_width")
                block = pn.widgets.Select(name="Block", options=[], width=150)
                key = pn.widgets.Select(name="Curve", options=[], width=170)
                pattern = pn.widgets.TextInput(name="…or one curve per bin (pattern)", value=noise.get("key_pattern", ""),
                                               placeholder="G{i0}-G{i0}", width=170)

                def read(e=None):
                    path_ = s.cfg.resolve(path.value) if path.value else None
                    if path_ is None or not path_.exists() or path_.suffix != ".npz":
                        block.options, key.options = [], []
                        return
                    try:
                        with np.load(path_, allow_pickle=True, encoding="latin1") as d:
                            blocks = {b: sorted(d[b].item()) for b in d.files}
                    except Exception:                    # noqa: BLE001
                        return
                    block.options = list(blocks)
                    block.value = noise.get("block") if noise.get("block") in blocks else list(blocks)[0]
                    key.options = blocks[block.value]
                    want = (noise.get("keys") or {}).get(p.fields[0]) or noise.get("key")
                    key.value = want if want in key.options else key.options[0]
                    block.param.watch(lambda e: setattr(key, "options", blocks[e.new]), "value")

                def uploaded(e):
                    path.value = self._save_upload(upload)
                    read()
                upload.param.watch(uploaded, "value")
                path.param.watch(read, "value")
                read()
                go = pn.widgets.Button(name="Apply", width=70)

                def done(e):
                    if not path.value:
                        return self.notify("Give a noise file", "error")
                    new = {"method": "file", "file": path.value}
                    if block.options:
                        new["block"] = block.value
                        if p.kind == "cmb":
                            new["keys"] = {f: key.value for f in p.fields}
                        elif pattern.value:
                            new["key_pattern"] = pattern.value
                        else:
                            new["key"] = key.value
                    apply(new)
                go.on_click(done)
                body[:] = [path, upload, pn.Row(block, key), *([pattern] if p.kind != "cmb" else []), go]
            elif m in ("shot", "shape"):
                ng = pn.widgets.FloatInput(name="galaxies per arcmin² (total, split over the bins)",
                                           value=float(noise.get("n_gal_arcmin2", 30.0)))
                se = pn.widgets.FloatInput(name="σ_e (shape noise per component)", value=float(noise.get("sigma_e", 0.3)))
                go = pn.widgets.Button(name="Apply", width=70)
                go.on_click(lambda e: apply({"method": m, "n_gal_arcmin2": ng.value,
                                             **({"sigma_e": se.value} if m == "shape" else {})}))
                body[:] = [ng] + ([se] if m == "shape" else []) + [go]
            elif m == "white":
                t = pn.widgets.FloatInput(name="T depth [μK-arcmin]", value=float(noise.get("T_uK_arcmin", 6.0)), width=150)
                pp = pn.widgets.FloatInput(name="P depth [μK-arcmin]", value=float(noise.get("P_uK_arcmin", 8.5)), width=150)
                beam = pn.widgets.FloatInput(name="beam FWHM [arcmin]", value=float(noise.get("beam_fwhm_arcmin", 1.4)),
                                             width=150)
                go = pn.widgets.Button(name="Apply", width=70)
                go.on_click(lambda e: apply({"method": "white", "T_uK_arcmin": t.value, "P_uK_arcmin": pp.value,
                                             "beam_fwhm_arcmin": beam.value}))
                body[:] = [pn.Row(t, pp), beam, go]
            elif m == "constant":
                v = pn.widgets.TextInput(name="N_ℓ value (sr), one for all bins or one per bin",
                                         value=", ".join(f"{x:g}" for x in np.atleast_1d(noise.get("value", 4.5e-8))))
                go = pn.widgets.Button(name="Apply", width=70)

                def done(e):
                    try:
                        vals = [float(x) for x in v.value.replace(",", " ").split()]
                    except ValueError:
                        return self.notify("Write the noise as numbers", "error")
                    apply({"method": "constant", "value": vals[0] if len(vals) == 1 else vals})
                go.on_click(done)
                body[:] = [v, go]
            else:
                go = pn.widgets.Button(name="Apply: no noise", width=140)
                go.on_click(lambda e: apply({"method": "zero"}))
                body[:] = [go]
        method.param.watch(lambda e: draw(e.new), "value")
        draw(method.value)
        current = self.NOISE_METHODS.get(noise["method"], noise["method"])
        detail = noise.get("block") or Path(str(noise.get("file", ""))).name or ""
        return [pn.pane.Markdown(f"**Noise** · now: {current}" + (f" ({detail})" if detail else ""),
                                 margin=(10, 5, 0, 5)), method, body]

    # ------------------------------------------------------------------ 4 Parameters
    def step_parameters(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        groups = discover.parameter_groups(cfg.all_parameters)
        gauss = {p["parameter"]: p for p in cfg.raw.get("priors", {}).get("list", [])
                 if p.get("type") == "gaussian" and p.get("enabled", True)}
        rows = [{"group": g, "parameter": p, "vary": p not in cfg.fixed, "fiducial": cfg.fiducials[p],
                 "prior σ": float(gauss[p]["sigma"]) if p in gauss else None}
                for g, names in groups.items() for p in names]
        table = pn.widgets.Tabulator(pd.DataFrame(rows), show_index=False, height=360, sizing_mode="stretch_width",
                                     editors={"group": None, "parameter": None, "vary": {"type": "tickCross"},
                                              "fiducial": {"type": "number"}, "prior σ": {"type": "number"}},
                                     formatters={"vary": {"type": "tickCross"}}, groupby=["group"],
                                     hidden_columns=["group"], layout="fit_columns",
                                     widths={"parameter": 105, "vary": 50, "fiducial": 95, "prior σ": 80})
        table.on_edit(lambda e: self._edit_parameter(table, e))
        gsel = pn.widgets.Select(options=list(groups), width=170)
        fix = pn.widgets.Button(name="Fix group", width=90)
        vary = pn.widgets.Button(name="Vary group", width=90)
        fix.on_click(lambda e: self.act(lambda: s.set_fixed(set(cfg.fixed) | set(groups[gsel.value])), rebuild=True))
        vary.on_click(lambda e: self.act(lambda: s.set_fixed(set(cfg.fixed) - set(groups[gsel.value])), rebuild=True))
        shown = pn.widgets.MultiChoice(name="Shown in the triangle", options=self.ws.all_parameters(),
                                       value=list(self.ws.shown_params), max_items=8)
        shown.param.watch(lambda e: e.new and self.act(lambda: setattr(self.ws, "shown_params", list(e.new))),
                          "value")
        others = []
        for p in cfg.raw.get("priors", {}).get("list", []):
            if p.get("type") == "gaussian":
                continue
            on = pn.widgets.Checkbox(name=f"{p['name']} ({p['type']})", value=p.get("enabled", True), width=200)
            on.param.watch(lambda e, n=p["name"]: self.act(lambda: s.set_prior(n, enabled=e.new)), "value")
            row = [on]
            if "sigma" in p:
                sig = pn.widgets.FloatInput(value=float(p["sigma"]), width=110, format="0.00000")
                sig.param.watch(lambda e, n=p["name"]: self.act(lambda: s.set_prior(n, sigma=e.new)), "value")
                row.append(sig)
            others.append(pn.Row(*row))
        return pn.Column(
            pn.pane.Markdown("<span style='font-size:12px'>Tick = varied; untick = fixed at the fiducial. "
                             "Prior σ: Gaussian prior on that parameter (empty = none). Changing a fiducial "
                             "refits the derivatives.</span>"),
            table, pn.Row(gsel, fix, vary), shown,
            pn.pane.Markdown("**Other priors**") if others else pn.Spacer(height=0), *others,
            sizing_mode="stretch_width")

    def _edit_parameter(self, table, e):
        s = self.ws.current.session
        p = table.value.iloc[e.row]["parameter"]
        if e.column == "vary":
            fixed = set(s.cfg.fixed)
            (fixed.discard if e.value else fixed.add)(p)
            self.act(lambda: s.set_fixed(fixed))
        elif e.column == "fiducial":
            self.act(lambda: s.update(model={"parameters": {p: float(e.value)}}), compute=True)
        elif e.column == "prior σ":
            plist = [x for x in copy.deepcopy(s.raw.get("priors", {}).get("list", []))
                     if not (x.get("type") == "gaussian" and x.get("parameter") == p)]
            if e.value not in (None, "") and float(e.value) > 0:
                plist.append({"name": f"{p}_prior", "type": "gaussian", "parameter": p, "sigma": float(e.value)})
            self.act(lambda: s.update(priors={**s.raw.get("priors", {}), "list": plist}))

    # ------------------------------------------------------------------ 5 Numerics
    def step_numerics(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        der = cfg.derivatives
        items = []
        if "cl_grid" in cfg.theory:
            eps = [float(x) for x in cfg.theory["cl_grid"]["epsilons"]]
            method = pn.widgets.Select(name="Derivative method", options=["polyfit", "finite_difference", "newton"],
                                       value=der["method"] if der["method"] != "precomputed" else "polyfit")
            order = pn.widgets.IntInput(name="polyfit order", value=int(der.get("polyfit_order", 2)), width=110)
            st = der.get("stencil", "all")
            chosen = eps if st == "all" else (sorted(eps, key=abs)[:int(st)] if isinstance(st, int) else st)
            stencil = pn.widgets.CheckBoxGroup(options={f"{e:+g}": e for e in eps},
                                               value=[e for e in eps if any(abs(e - c) < 1e-12 for c in chosen)],
                                               inline=True)
            pp = der.get("per_parameter") or {}
            pp_rows = [{"parameter": k, "method": v.get("method", der["method"]),
                        "stencil": ", ".join(f"{x:g}" for x in v["stencil"]) if isinstance(v.get("stencil"), list)
                        else str(v.get("stencil", ""))} for k, v in pp.items()]
            pp_table = pn.widgets.Tabulator(
                pd.DataFrame(pp_rows or [{"parameter": "", "method": "", "stencil": ""}]), show_index=False,
                height=110, sizing_mode="stretch_width",
                editors={"method": {"type": "list", "values": ["polyfit", "finite_difference", "newton"]}})
            add_p = pn.widgets.Select(options=list(cfg.parameters), width=150)
            add_b = pn.widgets.Button(name="Add override", width=110)

            def add_override(e):
                df = pp_table.value
                df = df[df["parameter"] != ""]
                pp_table.value = pd.concat([df, pd.DataFrame([{
                    "parameter": add_p.value, "method": method.value,
                    "stencil": ", ".join(f"{x:g}" for x in stencil.value)}])], ignore_index=True)
            add_b.on_click(add_override)
            refit = pn.widgets.Button(name="Refit derivatives", button_type="primary")

            def do_refit(e):
                block = {"method": method.value, "polyfit_order": order.value,
                         "stencil": "all" if len(stencil.value) == len(eps) else sorted(stencil.value)}
                per = {}
                for _, r in pp_table.value.iterrows():
                    if r["parameter"]:
                        vals = [float(x) for x in str(r["stencil"]).replace(",", " ").split() if x.strip()]
                        if r["method"] != "points":
                            per[r["parameter"]] = {"method": r["method"] or block["method"],
                                                   **({"stencil": vals} if vals else {})}
                for k, v in pp.items():               # keep overrides the table cannot show (points, precomputed)
                    if v.get("method") in ("points", "precomputed"):
                        per[k] = v
                self.act(lambda: s.update(derivatives={**block, "per_parameter": per}), compute=True, rebuild=True)
            refit.on_click(do_refit)
            items.append(pn.Card(method, order, pn.pane.Markdown("Stencil points (relative steps ε):"), stencil,
                                 pn.pane.Markdown("Per-parameter overrides:"), pp_table, pn.Row(add_p, add_b), refit,
                                 title="Derivatives", collapsed=False, sizing_mode="stretch_width"))
        else:
            items.append(pn.pane.Markdown("Derivatives come with the tables (nothing to fit)."))

        def current(block):
            return cfg.covariance if block == "covariance" else cfg.fisher

        def sel(name, key, options, block="covariance"):
            options = list(options)
            value = current(block).get(key)
            w = pn.widgets.Select(name=name, options=options, value=value if value in options else options[0])
            w.param.watch(lambda e: self.act(lambda: s.update(**{block: {key: e.new}}),
                                             compute=block == "covariance"), "value")
            return w

        def num(name, key, block, kind=pn.widgets.FloatInput):
            value = current(block).get(key)
            w = kind(name=name, value=value if value is not None else 0, width=110)
            w.param.watch(lambda e: self.act(lambda: s.update(**{block: {key: e.new if e.new else None}}),
                                             compute=block == "covariance"), "value")
            return w
        overlaps = pn.widgets.TextInput(name="footprint overlaps (overlap, split)", value=s.overlaps_text(),
                                        placeholder="nested (default), or e.g. SO_lensing & euclid_gc_pess = 0.3; ...")
        overlaps.param.watch(lambda e: self.act(lambda: s.set_overlaps(e.new), compute=True), "value")
        items.append(pn.Card(
            sel("source", "source", config_mod.COVARIANCE_SOURCES),
            sel("f_sky rule", "fsky_method", config_mod.FSKY_METHODS),
            overlaps,
            pn.pane.Markdown(f"<span style='color:#5f6368'>geom (f_A f_B f_C f_D)^¼ · min of the four · overlap: "
                             f"f_AB f_CD / f_ABCD from the footprints' common sky (Saraf+2021) · split: one Fisher "
                             f"per sky region, summed (exact). Sky regions of {s.shown_cases[0]}: "
                             f"{s.footprints_text()}</span>"),
            sel("pair rule", "pair_rule", config_mod.PAIR_RULES),
            sel("inversion", "inversion", ("field",) + config_mod.FISHER_INVERSIONS),
            sel("fallback", "fallback", config_mod.FISHER_INVERSIONS),
            sel("precondition", "precondition", ["auto", True, False]),
            pn.Row(num("regularization", "regularization", "covariance"),
                   num("digits", "digits", "covariance", pn.widgets.IntInput)),
            sel("save the inverses", "cache", ["auto", True, False]),
            num("cache limit (GB)", "cache_max_gb", "covariance"),
            pn.pane.Markdown(self.inversion_text(s)), title="Covariance", collapsed=True, sizing_mode="stretch_width"))
        items.append(pn.Card(
            sel("inversion", "inversion", config_mod.FISHER_INVERSIONS, "fisher"),
            sel("precondition", "precondition", ["auto", True, False], "fisher"),
            pn.Row(num("rcond", "rcond", "fisher"), num("regularization", "regularization", "fisher")),
            num("digits", "digits", "fisher", pn.widgets.IntInput),
            pn.pane.Markdown("<span style='font-size:12px'>Conditioning and a stability check: the "
                             "**Diagnostics** tab.</span>"), title="Fisher matrix", collapsed=True,
            sizing_mode="stretch_width"))
        return pn.Column(*items, sizing_mode="stretch_width")

    # ================================================================== actions
    def act(self, change, compute=False, rebuild=False):
        try:
            change()
        except config_mod.ConfigError as e:
            self.notify(str(e), "error")
            return
        if rebuild:
            self.build_steps()
            self.build_bar()
        self.changed()

    def set_lmax(self, value):
        s = self.ws.current.session
        hi = self.grid_lmax(s)
        s.lmax_cap = None if value >= hi else int(value)
        self.changed()

    def changed(self):
        self.ws.request()
        results = self.ws.results()
        self._stale = set(range(len(self.views)))
        self.redraw(results)
        self.tick(force=True)

    def redraw(self, results=None):
        k = self.tabs.active
        if k not in self._stale or k >= len(self.views):
            return
        try:
            self.views[k].update(self.ws, results if results is not None else self.ws.results())
            self._stale.discard(k)
        except Exception as e:                       # noqa: BLE001
            self.fail(e)

    def redraw_now(self, view):
        try:
            view.update(self.ws, self.ws.results())
        except Exception as e:                       # noqa: BLE001
            self.fail(e)

    def tick(self, force=False):
        ws = self.ws
        if not force and (ws.poll() or getattr(ws, "_bias_done", False)):
            ws._bias_done = False
            for f in ws.save_finished():
                self.notify(f"Fisher computed and saved: {f.name}", "success")
            self.changed()
            self.build_bar()
            return
        jobs = ws.busy()
        ready = ws.ready()
        if not jobs and not ready and not ws.messages():
            ws.request()
            jobs = ws.busy()
        if {sc.name: ws.status(sc) for sc in ws.scenarios} != getattr(self, "_statuses", {}):
            self.build_bar()
        self._batch = max(self._batch, len(jobs)) if jobs else 0
        if jobs:
            done = self._batch - len(jobs) + sum(j["fraction"] or 0 for j in jobs)
            self.overall.value = int(100 * done / self._batch)
            self.overall_label.object = f"<b>Computing</b> {self._batch - len(jobs)}/{self._batch} done"
            rows = self.progress.objects[1:]
            for k, (lab, bar) in enumerate(self.slots):
                if k < len(jobs):
                    j = jobs[k]
                    state = (f"{100 * j['fraction']:.0f}%" if j["fraction"] is not None else
                             ("starting" if j["running"] else "waiting"))
                    lab.object = f"{j['description']} · {j.get('stage') or state} · {state} · {j['seconds']:.0f} s"
                    bar.value = int(100 * j["fraction"]) if j["fraction"] is not None else (-1 if j["running"] else 0)
                    bar.active = j["fraction"] is None and j["running"]
                rows[k].visible = k < len(jobs)
        self.progress.visible = bool(jobs)
        msgs = ws.messages()[-3:] + [f"bias {a} vs {t}: {e}" for (t, a), e in ws.bias_errors.items()][-2:]
        n_todo = sum(1 for sc in ws.scenarios if ws.status(sc) == "not computed" and sc.visible)
        idle = ("✓ Up to date" if ws.scenarios else "") if not n_todo else \
            f"● {n_todo} shown Fisher(s) changed since computed: ✎ edit one and press **Compute Fisher** again"
        self.status.object = ("" if jobs else idle) + "".join(f"\n\n⚠ {m}" for m in msgs)


def create_app(config=None):
    return App(config).template
