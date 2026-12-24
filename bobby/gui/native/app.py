"""The Bobby window (Qt): the same layout and controls as the web version, without a browser.

Layout: a header (the setup being edited, Make a grid, Load Fisher, Compute Fisher),
on the left the five steps (1 Data, 2 Data vector, 3 Settings, 4 Parameters,
5 Numerics) that edit the setup, one open at a time, and on the right the
Fishers strip (tick to plot, edit, remove, bias), a Get started panel while there
is no Fisher, and the tabs (Results, Inspect, Help). Computing is in
session.py / workspace.py (background processes), drawing in native/views.py.
"""
from __future__ import annotations

import copy
import json
import re
import traceback
from pathlib import Path

import numpy as np

from ... import config as config_mod
from .. import datavector as dvl
from .. import discover
from ..workspace import SAVED, Workspace
from .qt import QtCore, QtGui, QtWidgets, Qt, exec_
from . import widgets as W
from .views import TABS

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / "configs"
ICON = ROOT / "docs" / "bobby_icon.png"
TIPS = {
    "ssc": "Super-sample covariance: coupling of all spectra to modes larger than the survey. "
           "Off: instant. On: computed once per scenario (seconds).",
    "lmax": "Use only multipoles up to this value in the active scenario. Instant for the Gaussian part; "
            "with SSC on, the SSC term is recomputed for the cut.",
    "fsky": "Sky fraction of the probe: errors scale roughly as 1/sqrt(f_sky). Recomputed in the background.",
    "pairs": "One button per probe pair: green = all its spectra, amber = some, grey = none. "
             "Click to switch the whole pair. Single bins and spectra: the Data vector tab.",
    "crossbins": "Spectra between different bins of the same probe (i ≠ j).",
    "grid": "A grid folder (fiducial/ + one folder per parameter) or a tables .npz.",
    "sn": "Optional: folder of supernova luminosity distances (one .npy per parameter).",
}


def _configs():
    return sorted(p.name for p in CONFIGS.glob("*.json") if p.name != "TEMPLATE.json")


def json_key(obj):
    return json.dumps(obj, sort_keys=True, default=str)


def md(text):
    """The little Markdown the texts use (**bold**, `code`, paragraphs) as Qt rich text."""
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", str(text))
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text.replace("\n\n", "<br><br>").replace("\n", "<br>")


class MainWindow(QtWidgets.QMainWindow):
    STEPS = ["Data", "Data vector", "Settings", "Parameters", "Numerics"]
    PROBE_TITLE = {"cmb_T": "CMB temperature T", "cmb_E": "CMB polarisation E", "cmb_phi": "CMB lensing φ",
                   "clustering": "Galaxy clustering (GC)", "lensing": "Weak lensing (WL)", "supernovae": "Supernovae"}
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
    NOISE_METHODS = {"file": "curve file", "shot": "shot noise", "shape": "shape noise", "white": "white + beam",
                     "constant": "constant value", "zero": "no noise"}

    def __init__(self, config=None):
        super().__init__()
        self.setWindowTitle("Bobby")
        if ICON.exists():
            self.setWindowIcon(QtGui.QIcon(str(ICON)))
        self.ws = Workspace()
        self.toasts = W.Toasts(self)
        self._lmax_cache = {}
        self._config_path = None
        self._open_step = 0
        self._cards_open = {}                     # which cards of step 3 are unfolded (kept across rebuilds)
        self._batch = 0
        self._statuses = {}
        self._pending = set()
        self._step_pages = []
        self.gridmaker = None
        self.lmax = None
        self.views = [cls(self.ws) for cls in TABS]
        for v in self.views:
            v.app = self
        self._stale = set()
        self._build()
        names = _configs()
        start = Path(config) if config else CONFIGS / next(
            (n for n in names if n == "demo.json"), names[0])
        self.open_config(start)
        self._timer = QtCore.QTimer(self)
        self._timer.timeout.connect(self.tick)
        self._timer.start(400)

    # ================================================================== layout
    def _build(self):
        bar = QtWidgets.QToolBar("Main")
        bar.setMovable(False)
        bar.setIconSize(QtCore.QSize(20, 20))
        self.addToolBar(bar)
        title = QtWidgets.QLabel("<b style='font-size:15px'>Bobby</b>")
        title.setContentsMargins(8, 0, 14, 0)
        bar.addWidget(title)
        self.setup_label = QtWidgets.QLabel()
        self.setup_label.setObjectName("setup")
        self.setup_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Preferred)
        self.setup_label.setMinimumWidth(100)
        bar.addWidget(self.setup_label)
        bar.addWidget(W.button("Make a grid", self.open_gridmaker,
                               tip="Produce a grid of spectra with CAMB/EFTCAMB or CLASS/hi_class"))
        bar.addWidget(W.button("Load Fisher", self._open_load_dialog,
                               tip="Load saved Fisher matrices (.npz / .npy) to plot them"))
        self.top_compute = W.button("Compute Fisher", self._open_compute_dialog, kind="success",
                                    tip="Compute the Fisher matrix of the setup on the left and save it")
        bar.addWidget(self.top_compute)

        # left: the steps
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(6, 6, 6, 6)
        self.error = QtWidgets.QLabel()
        self.error.setWordWrap(True)
        self.error.setStyleSheet("background:#fdecea;color:#8a1c1c;border-radius:4px;padding:6px;")
        self.error.hide()
        ll.addWidget(self.error)
        self.steps = QtWidgets.QToolBox()
        self.steps.currentChanged.connect(self._step_changed)
        ll.addWidget(self.steps, 1)
        self.compute_button = W.button("Compute Fisher", self._open_compute_dialog, kind="success",
                                       tip="Compute the Fisher matrix of this setup and save it")
        self.compute_button.setMinimumHeight(38)
        ll.addWidget(self.compute_button)
        left.setMinimumWidth(380)

        # right: Fishers strip, status, progress, get started, tabs
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(8, 6, 8, 6)
        self.bar_title = QtWidgets.QLabel()
        self.bar_flow = W.Flow()
        rl.addWidget(self.bar_title)
        rl.addWidget(self.bar_flow)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.RichText)
        rl.addWidget(self.status)
        self.progress = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(self.progress)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(2)
        self.overall_label = QtWidgets.QLabel()
        self.overall = QtWidgets.QProgressBar()
        self.overall.setMaximumHeight(14)
        self.overall.setTextVisible(False)
        pl.addWidget(W.row(self.overall_label, self.overall, stretch=False))
        self.slots = []
        for _ in range(8):
            lab = QtWidgets.QLabel()
            lab.setStyleSheet("font-size:12px")
            pb = QtWidgets.QProgressBar()
            pb.setFixedWidth(220)
            pb.setMaximumHeight(10)
            pb.setTextVisible(False)
            r = W.row(lab, None, pb, stretch=False)
            r.hide()
            pl.addWidget(r)
            self.slots.append((lab, pb, r))
        self.progress.hide()
        rl.addWidget(self.progress)
        self.start = QtWidgets.QWidget()
        self.start_layout = QtWidgets.QVBoxLayout(self.start)
        self.start_layout.setContentsMargins(0, 4, 0, 4)
        rl.addWidget(self.start)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setDocumentMode(True)
        last = None
        for v in self.views:
            page = W.scrolled(v.widget())
            name = v.title if v.group == last else f"{v.title}"
            k = self.tabs.addTab(page, name)
            self.tabs.setTabToolTip(k, f"{v.group}: {v.title}")
            last = v.group
        self.tabs.currentChanged.connect(lambda i: self.redraw())
        self.tabs.setCornerWidget(W.button("Plot style…", lambda: exec_(self.plot_style_dialog()),
                                           tip="Legend, title, fonts, lines and contours of the result plots"))
        rl.addWidget(self.tabs, 1)

        split = QtWidgets.QSplitter()
        split.addWidget(left)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([430, 1000])
        self.setCentralWidget(split)
        self.resize(1460, 920)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.toasts.place()

    def closeEvent(self, event):
        self._timer.stop()
        if self.gridmaker is not None:
            self.gridmaker.close()
        super().closeEvent(event)

    # ================================================================== helpers
    def fail(self, e):
        """Report an error as a notification (it fades out)."""
        traceback.print_exception(e)
        self.notify(f"{type(e).__name__}: {e}", "error")

    def notify(self, text, kind="info"):
        self.toasts.show(text, kind)

    def later(self, *what):
        """Rebuild parts of the window after the current signal has returned ('steps', 'bar')."""
        first = not self._pending
        self._pending.update(what)
        if first:
            QtCore.QTimer.singleShot(0, self._flush)

    def _flush(self):
        what, self._pending = self._pending, set()
        if "steps" in what:
            self.build_steps()
        if "bar" in what or "steps" in what:
            self.build_bar()
        if "changed" in what:
            self.changed()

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
        from ...covariance import case_inversion
        cfg = session.cfg
        inv, why = case_inversion(cfg, cfg.case(session.shown_cases[0]))
        saved = cfg.covariance.get("cache", "auto")
        save = (saved is True) or (saved == "auto" and inv != "field")
        return f"covariance inversion: <b>{inv}</b>" + (f" ({why})" if why else "") + \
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

    def open_gridmaker(self):
        from .gridmaker import GridMakerWindow
        if self.gridmaker is None:
            self.gridmaker = GridMakerWindow(bobby=self)
        self.gridmaker.show()
        self.gridmaker.raise_()
        self.gridmaker.activateWindow()

    # ================================================================== the setup (draft)
    def open_config(self, path, case=None):
        """Load one case of a config into the steps (the setup to compute)."""
        try:
            path = Path(path).expanduser().resolve()
            self.ws.set_draft(path, case=case, label=self._short(path))
            self._config_path = path
            self._setup_file = path
        except Exception as e:                       # noqa: BLE001
            self.error.setText(f"<b>{type(e).__name__}: {e}</b>")
            self.error.show()
            return self.fail(e)
        self.error.hide()
        self.rebuild()

    def rebuild(self):
        d = self.ws.draft
        self.setup_label.setText(f"<b>Setup:</b> {self.ws.draft_label}" if d is not None else
                                 "<b>Setup:</b> none yet: choose a forecast or a grid in step 1")
        self.setup_label.setToolTip(self.ws.draft_label if d is not None else "")
        self.compute_button.setEnabled(d is not None)
        self.top_compute.setEnabled(d is not None)
        self.later("steps", "bar", "changed")

    # ------------------------------------------------------------------ compute dialog
    def _open_compute_dialog(self):
        d = self.ws.draft
        if d is None:
            return self.notify("Set up a forecast first (step 1)", "warning")
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Compute Fisher")
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(W.label("The Fisher matrix of the current setup (steps 1–5) is computed in the background "
                              "and saved as a .npz file, which you can load again later to plot it against others."))
        name = QtWidgets.QLineEdit(self.ws._unique(d.name))
        folder = W.PathEdit(str(SAVED), mode="dir")
        lay.addWidget(W.labeled("Name of this Fisher", name))
        lay.addWidget(W.labeled("Save it in the folder", folder))
        go = W.button("Compute and save", kind="success")
        cancel = W.button("Cancel", dlg.reject)
        lay.addWidget(W.row(go, cancel))
        dlg.resize(560, 220)

        def run():
            try:
                sc = self.ws.compute_draft(name.text(), folder.text())
            except Exception as err:                 # noqa: BLE001
                return self.fail(err)
            dlg.accept()
            self.notify(f"Computing {sc.name}; it will be saved in {folder.text()}", "info")
            self.build_bar()
            self.tick(force=True)
        go.clicked.connect(run)
        exec_(dlg)

    # ------------------------------------------------------------------ plot styling
    LINESTYLES = {"solid": "-", "dashed": "--", "dotted": ":", "dash-dot": "-."}

    def style_dialog(self, name):
        """Legend label, colour and line style of one Fisher (the ● of its chip)."""
        sc = self.ws.by_name(name)
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle(f"Look of {name}")
        lay = QtWidgets.QVBoxLayout(dlg)
        label = QtWidgets.QLineEdit(sc.label or "")
        label.setPlaceholderText(sc.name)
        chosen = {"color": sc.color}
        colour = W.button("")

        def paint():
            colour.setText(f"  {chosen['color']}  ")
            colour.setStyleSheet(f"background:{chosen['color']}; color:white; font-weight:600;")

        def pick():
            c = QtWidgets.QColorDialog.getColor(QtGui.QColor(chosen["color"]), dlg, "Colour")
            if c.isValid():
                chosen["color"] = c.name()
                paint()
        colour.clicked.connect(pick)
        paint()
        palette = []
        from ..workspace import PALETTE
        for c in PALETTE:
            b = QtWidgets.QToolButton()
            b.setFixedSize(22, 22)
            b.setStyleSheet(f"background:{c}; border:1px solid #bbb; border-radius:3px;")
            b.setToolTip(c)
            b.clicked.connect(lambda *_, c=c: (chosen.update(color=c), paint()))
            palette.append(b)
        style = W.Combo(self.LINESTYLES, sc.linestyle)
        lay.addWidget(W.labeled("Legend label (empty: the Fisher's name)", label))
        lay.addWidget(W.labeled("Colour", W.row(colour, *palette, stretch=False)))
        lay.addWidget(W.labeled("Line style (curves and contour edges)", style))

        def apply():
            self.ws.restyle(name, label=label.text(), color=chosen["color"], linestyle=style.value())
            self.later("bar", "changed")
            dlg.accept()
        lay.addWidget(W.row(W.button("Apply", apply, kind="primary"), W.button("Cancel", dlg.reject)))
        dlg.widgets = {"label": label, "style": style, "chosen": chosen, "apply": apply, "palette": palette}
        return dlg

    def plot_style_dialog(self):
        """Legend, title, fonts, lines and contours of every result plot (Workspace.plot_style)."""
        from ..workspace import PLOT_STYLE
        st = {**PLOT_STYLE, **self.ws.plot_style}
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Plot style")
        lay = QtWidgets.QVBoxLayout(dlg)
        show = W.Check("Show the legend")
        show.setChecked(bool(st["legend"]))
        locs = ["best", "upper right", "upper left", "lower left", "lower right", "right", "center left",
                "center right", "lower center", "upper center", "center"]
        loc = W.Combo(locs, st["legend_loc"])
        lsize = W.NumEdit(st["legend_size"], kind=int, width=70)
        cols = W.NumEdit(st["legend_cols"], kind=int, width=70)
        ltitle = QtWidgets.QLineEdit(st["legend_title"])
        title = QtWidgets.QLineEdit(st["title"])
        title.setPlaceholderText("none")
        font = W.NumEdit(st["font_size"], kind=int, width=70)
        ticks = W.NumEdit(st["tick_size"], kind=int, width=70)
        lw = W.NumEdit(st["line_width"], width=70)
        levels = W.Combo({"68% and 95%": "68+95", "68% only": "68"}, st["levels"])
        fill = W.Check("Fill the contours")
        fill.setChecked(bool(st["fill"]))
        alpha = W.NumEdit(st["alpha"], width=70)
        lay.addWidget(W.heading("Legend"))
        lay.addWidget(show)
        lay.addWidget(W.row(W.labeled("position", loc), W.labeled("font size", lsize), W.labeled("columns", cols),
                            stretch=False))
        lay.addWidget(W.labeled("legend title", ltitle))
        lay.addWidget(W.heading("Figure"))
        lay.addWidget(W.labeled("title", title))
        lay.addWidget(W.row(W.labeled("axis labels", font), W.labeled("tick labels", ticks),
                            W.labeled("line width", lw), stretch=False))
        lay.addWidget(W.heading("Contours (Constraints tab)"))
        lay.addWidget(W.row(W.labeled("regions", levels), W.labeled("opacity of the 68% region", alpha),
                            stretch=False))
        lay.addWidget(fill)
        lay.addWidget(W.hint("Colours, legend labels and line styles of each Fisher: the ● in the Fishers strip. "
                             "Save a figure with the disk icon of its toolbar."))

        def values():
            return {"legend": show.isChecked(), "legend_loc": loc.value(), "legend_size": max(4, lsize.value()),
                    "legend_cols": max(1, cols.value()), "legend_title": ltitle.text(), "title": title.text(),
                    "font_size": max(4, font.value()), "tick_size": max(4, ticks.value()),
                    "line_width": max(0.2, float(lw.value())), "levels": levels.value(), "fill": fill.isChecked(),
                    "alpha": min(1.0, max(0.02, float(alpha.value())))}

        def apply(close=False):
            self.ws.plot_style = values()
            self.later("changed")
            if close:
                dlg.accept()

        def reset():
            self.ws.plot_style = dict(PLOT_STYLE)
            self.later("changed")
            dlg.accept()
        lay.addWidget(W.row(W.button("Apply", lambda: apply(), kind="primary"),
                            W.button("Apply and close", lambda: apply(True)), W.button("Reset", reset),
                            W.button("Close", dlg.reject)))
        dlg.widgets = {"legend": show, "loc": loc, "legend_size": lsize, "cols": cols, "legend_title": ltitle,
                       "title": title, "font": font, "ticks": ticks, "lw": lw, "levels": levels, "fill": fill,
                       "alpha": alpha, "apply": apply, "reset": reset}
        return dlg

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
            chip = QtWidgets.QFrame()
            chip.setObjectName("chip")
            chip.setProperty("off", "false" if sc.visible else "true")
            lay = QtWidgets.QHBoxLayout(chip)
            lay.setContentsMargins(6, 2, 4, 2)
            lay.setSpacing(4)
            eye = QtWidgets.QCheckBox()
            eye.setChecked(sc.visible)
            eye.setToolTip("Tick to plot")
            eye.toggled.connect(lambda on, n=sc.name: self._set_visible(n, on))
            dot = QtWidgets.QToolButton()
            dot.setText("●")
            dot.setStyleSheet(f"QToolButton {{ color:{sc.color}; font-size:17px; border:none; padding:0 1px; }}")
            dot.setToolTip("Colour, legend label and line style of this Fisher in the plots")
            dot.clicked.connect(lambda *_, n=sc.name: exec_(self.style_dialog(n)))
            shown_as = f"{sc.legend}" + (f" <span style='color:#888'>[{sc.name}]</span>" if sc.label else "")
            lab = QtWidgets.QLabel(f"{shown_as} <span style='color:#888'>{mark}</span>")
            lab.setToolTip(what)
            edit = QtWidgets.QToolButton()
            edit.setText("✎")
            edit.setToolTip("Edit: load its settings into the steps on the left")
            edit.setEnabled(not (sc.session is None and not (sc.static or {}).get("config")))
            edit.clicked.connect(lambda *_, n=sc.name: self._edit(n))
            rm = QtWidgets.QToolButton()
            rm.setText("✕")
            rm.setToolTip("Remove from the list (the saved file stays)")
            rm.clicked.connect(lambda *_, n=sc.name: (self.ws.remove_named(n), self.later("bar", "changed")))
            for w in (eye, dot, lab, edit, rm):
                lay.addWidget(w)
            chips.append(chip)
        shown = [x for x in ws.visible() if self._statuses.get(x.name) in ("computed", "loaded") and ws.can_bias(x)]
        if len(shown) == 2:
            truth = W.Combo([x.name for x in shown], shown[0].name, width=170)
            go = W.button("Compute bias", kind="warning",
                          tip="Fit the other ticked Fisher's model to data from this 'truth' model")
            go.clicked.connect(lambda *_: self._bias(truth.value(),
                                                     [x.name for x in shown if x.name != truth.value()][0]))
            chips.append(W.row(QtWidgets.QLabel("Truth:"), truth, go, stretch=False))
        if chips:
            hint = ("Tick to plot · ● colour and legend · ✎ edit · ✕ remove" if len(shown) == 2 or len(ws.scenarios) < 2
                    else "Tick to plot · ● colour and legend · ✎ edit · ✕ remove · tick two computed Fishers to "
                         "compute a bias")
            self.bar_title.setText(f"<b>Fishers</b> <span style='font-size:12px;color:#777'>{hint}</span>")
            self.bar_title.show()
        else:
            self.bar_title.hide()
        self.bar_flow.set_widgets(chips)
        self.bar_flow.setVisible(bool(chips))
        self.build_start()

    def build_start(self):
        """Shown until there is a Fisher: what to do first."""
        W.clear_layout(self.start_layout)
        if self.ws.scenarios:
            self.start.hide()
            return
        self.start.show()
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

        def card(title, text, *widgets):
            f = QtWidgets.QFrame()
            f.setObjectName("card")
            lay = QtWidgets.QVBoxLayout(f)
            lay.addWidget(W.heading(title))
            lay.addWidget(W.hint(text))
            for w in widgets:
                lay.addWidget(w)
            lay.addStretch(1)
            return f
        blocks = []
        if examples:
            pick = W.Combo({lab: k for k, (lab, _) in enumerate(examples)})

            def run():
                ex = examples[pick.value()][1]
                self.open_config(Path(ex["path"]), case=ex.get("case"))
                if self.ws.draft is None:
                    return
                try:
                    sc = self.ws.compute_draft(self.ws._unique(self.ws.draft.name), SAVED)
                except Exception as err:             # noqa: BLE001
                    return self.fail(err)
                self.notify(f"Computing {sc.name}; it will be saved in {SAVED}", "info")
                self.later("bar")
                self.tick(force=True)
            blocks.append(card("Try an example", "A ready-made setup (for the grid in step 1 when there are some), "
                                                 "loaded into the steps and computed.",
                               pick, W.button("Compute this example", run, kind="success")))
        blocks.append(card("Use your own grid", "Point step 1 to your grid folder: probes, bins and parameters are "
                                                "read from it. Then go through steps 2–5 and press <b>Compute "
                                                "Fisher</b>.", W.button("Open step 1", lambda: self.open_step(0),
                                                                        kind="primary")))
        blocks.append(card("Load a saved Fisher", "Fishers saved earlier (.npz / .npy) to plot them, compare them or "
                                                  "compute a bias between two of them.",
                           W.button("Load Fisher", self._open_load_dialog)))
        self.start_layout.addWidget(W.heading("Get started"))
        self.start_layout.addWidget(W.row(*blocks, stretch=False))

    def _open_load_dialog(self):
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Load Fisher")
        lay = QtWidgets.QVBoxLayout(dlg)
        lay.addWidget(W.label("Fisher matrices saved by Bobby (.npz, or the .npy of the original codes). Loaded "
                              "Fishers can be plotted, edited (when they carry their config) and used for a bias."))
        chosen = []
        picked = W.hint("")

        def choose():
            paths = QtWidgets.QFileDialog.getOpenFileNames(dlg, "Fisher matrices", str(SAVED),
                                                           "Fisher matrices (*.npz *.npy)")[0]
            chosen[:] = paths
            picked.setText(", ".join(Path(p).name for p in paths))
        folder = W.PathEdit(str(SAVED), mode="dir")
        files = QtWidgets.QListWidget()
        files.setMinimumHeight(180)

        def refresh(*_):
            files.clear()
            root = Path(folder.text()).expanduser()
            for f in self.ws.saved_files(root):
                it = QtWidgets.QListWidgetItem(f.relative_to(root).with_suffix("").as_posix())
                it.setData(Qt.ItemDataRole.UserRole, str(f))
                it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
                it.setCheckState(Qt.CheckState.Unchecked)
                files.addItem(it)
        folder.committed.connect(refresh)
        refresh()
        lay.addWidget(W.row(W.button("Choose files…", choose), picked))
        lay.addWidget(W.labeled("…or from the folder", folder))
        lay.addWidget(W.labeled("Saved Fishers in that folder (tick to load)", files))
        go = W.button("Load", kind="primary")
        lay.addWidget(W.row(go, W.button("Close", dlg.reject)))
        dlg.resize(620, 480)

        def load():
            n = sum(self._load_saved(p) for p in chosen)
            n += sum(self._load_saved(files.item(i).data(Qt.ItemDataRole.UserRole)) for i in range(files.count())
                     if files.item(i).checkState() == Qt.CheckState.Checked)
            if n:
                dlg.accept()
                self.notify(f"{n} Fisher(s) loaded", "success")
        go.clicked.connect(load)
        exec_(dlg)

    def _edit(self, name):
        try:
            self.ws.edit(name)
        except Exception as e:                       # noqa: BLE001
            return self.fail(e)
        self.rebuild()
        self.notify(f"Settings of {name} loaded into the steps", "info")

    def _load_saved(self, path):
        try:
            self.ws.load_fisher(Path(path), Path(path).stem, fiducials=self.ws.fiducials())
        except Exception as e:                       # noqa: BLE001
            self.fail(e)
            return 0
        self.later("bar", "changed")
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
        self.later("bar", "changed")

    # ================================================================== the steps
    def build_steps(self):
        """Five pages, one open at a time; the title of each says what is chosen in it.

        Only the open page is built now; the others are built when they are opened (a
        rebuild after every change stays fast).
        """
        d = self.ws.draft
        keep = self._open_step
        scroll = None
        if 0 <= keep < self.steps.count():
            page = self.steps.widget(keep)
            scroll = page.verticalScrollBar().value() if isinstance(page, QtWidgets.QScrollArea) else None
        self.steps.blockSignals(True)
        while self.steps.count():
            w = self.steps.widget(0)
            self.steps.removeItem(0)
            w.deleteLater()
        try:
            summaries = self.step_summaries() if d is not None else ["choose a forecast or a grid"] + [""] * 4
        except Exception as e:                       # noqa: BLE001
            summaries = [""] * 5
            self.fail(e)
        self._step_pages = []
        for k, (title, summary) in enumerate(zip(self.STEPS, summaries)):
            inner = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(inner)
            lay.setContentsMargins(4, 4, 8, 4)
            k_ = self.steps.addItem(W.scrolled(inner), f"{k + 1}  {title}" + (f"  ·  {summary}" if summary else ""))
            self.steps.setItemToolTip(k_, summary)
            self._step_pages.append([lay, False])
        current = max(0, min(keep, self.steps.count() - 1))
        self.steps.setCurrentIndex(current)
        self._open_step = current
        self.steps.blockSignals(False)
        self._fill_step(current)
        if scroll is not None:
            page = self.steps.currentWidget()
            QtCore.QTimer.singleShot(0, lambda: page.verticalScrollBar().setValue(scroll))

    def _fill_step(self, k):
        """Build the widgets of step k (once per rebuild)."""
        if not (0 <= k < len(self._step_pages)) or self._step_pages[k][1]:
            return
        lay, _ = self._step_pages[k]
        self._step_pages[k][1] = True
        d = self.ws.draft
        builders = [self.step_data, self.step_datavector, self.step_settings, self.step_parameters,
                    self.step_numerics]
        try:
            body = builders[k]() if (d is not None or k == 0) else W.hint("Choose a forecast or a grid in step 1.")
        except Exception as e:                       # noqa: BLE001
            body = W.label(f"⚠ {type(e).__name__}: {e}")
            self.fail(e)
        lay.addWidget(body)
        if k < len(self.STEPS) - 1 and d is not None:
            lay.addWidget(W.row(None, W.button(f"Next: {k + 2} {self.STEPS[k + 1]} →",
                                               lambda k=k: self.open_step(k + 1)), stretch=False))
        elif d is not None:
            lay.addWidget(W.hint("Done? Press <b>Compute Fisher</b> below (or at the top)."))
        lay.addStretch(1)

    def _step_changed(self, k):
        self._open_step = k
        self._fill_step(k)

    def open_step(self, k):
        """Open step k (0-based) and close the others."""
        if 0 <= k < self.steps.count():
            self.steps.setCurrentIndex(k)

    def step_summaries(self):
        """One line per step: what is chosen in it."""
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        case = cfg.case(sc.name)
        data = (f"{self._config_path.name} · {sc.name}" if self._config_path is not None
                and "case " in self.ws.draft_label else self.ws.draft_label.replace("case ", ""))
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
                from ..canonical import apply_preset
                ok = chosen.get(n) in presets and apply_preset(s.raw, n, chosen[n])[n] == s.raw["probes"][n]
                bits.append(f"{dvl.probe_label(cfg, n, among=active)} {chosen[n] if ok else 'custom'}")
        if s.lmax_cap:
            bits.append(f"ℓ ≤ {s.lmax_cap}")
        free = [p for p in cfg.all_parameters if p not in cfg.fixed]
        priors = [p for p in cfg.raw.get("priors", {}).get("list", []) if p.get("enabled", True)]
        par = f"{len(free)} varied · {len(cfg.fixed)} fixed · {len(priors)} prior{'s' if len(priors) != 1 else ''}"
        der = cfg.derivatives["method"] if "cl_grid" in cfg.theory else "derivatives from the tables"
        from ...covariance import case_inversion
        try:
            inv = case_inversion(cfg, case)[0]
        except Exception:                            # noqa: BLE001
            inv = cfg.covariance.get("inversion")
        return [data, dv, " · ".join(bits), par, f"{der} · {inv} inversion"]

    # ------------------------------------------------------------------ 1 Data
    PROBE_KIND = {"cmb": "CMB", "galaxy_clustering": "GC", "weak_lensing": "WL", "supernovae": "SN"}

    @classmethod
    def _probe_text(cls, raw, name):
        p = raw["probes"].get(name, {})
        kind = cls.PROBE_KIND.get(p.get("kind"), p.get("kind", "?"))
        if p.get("kind") == "cmb":
            fields = p.get("fields", [])
            kind = "CMB " + "".join(dvl.SHORT.get(f, f) for f in (fields if isinstance(fields, list) else [fields]))
        fsky = f" <span style='color:#5f6368'>{p['fsky']:g}</span>" if isinstance(p.get("fsky"), (int, float)) else ""
        return f"{kind}{fsky}"

    @classmethod
    def _case_rows(cls, raw):
        """One line per case of a config: its name, the probes it combines and its data-vector choices."""
        rows = []
        for c in raw.get("cases", []):
            if not isinstance(c, dict):
                continue
            notes = []
            for key, what in (("exclude_crosses", "no crosses"), ("auto_only", "autos only"),
                              ("exclude_fields", "without"), ("only_spectra", "only"), ("exclude_spectra", "without"),
                              ("ell_cap", "ℓ range"), ("add_cases", "plus")):
                if c.get(key):
                    v = c[key]
                    notes.append(f"{what} {', '.join(map(str, v)) if isinstance(v, list) else v}")
            rows.append((c["name"], " + ".join(cls._probe_text(raw, n) for n in c.get("probes", [])),
                         "; ".join(notes), ", ".join(c.get("probes", []))))
        return rows

    # where the setup files are: a folder (remembered between sessions) and the file chosen in it
    def setup_folder(self) -> Path:
        if getattr(self, "_setup_folder", None) is None:
            saved = QtCore.QSettings("Bobby", "Bobby").value("setup_folder", "")
            self._setup_folder = Path(saved) if saved and Path(saved).is_dir() else CONFIGS
        return self._setup_folder

    def set_setup_folder(self, folder, remember=True):
        folder = Path(folder).expanduser()
        if not folder.is_dir():
            return self.notify(f"Not a folder: {folder}", "error")
        self._setup_folder = folder.resolve()
        if remember:
            QtCore.QSettings("Bobby", "Bobby").setValue("setup_folder", str(self._setup_folder))
        self._setup_file = None
        self.later("steps")

    @staticmethod
    def _short(path) -> str:
        return str(path).replace(str(Path.home()), "~", 1)

    @staticmethod
    def _json_files(folder):
        """(path, raw or None, error) of every JSON setup in a folder, by name."""
        out = []
        for path in sorted(Path(folder).glob("*.json")):
            if path.name == "TEMPLATE.json":
                continue
            try:
                raw = json.loads(path.read_text())
                if not isinstance(raw, dict) or "cases" not in raw or "probes" not in raw:
                    continue                         # not a Bobby setup (e.g. grid_meta.json)
                out.append((path, raw, ""))
            except Exception as e:                   # noqa: BLE001
                out.append((path, None, str(e)))
        return out

    def step_data(self):
        folder = self.setup_folder()
        files = self._json_files(folder)
        chosen = getattr(self, "_setup_file", None)
        if chosen is None or not Path(chosen).exists():
            here = [p for p, _, _ in files]
            chosen = (self._config_path if self._config_path in here else here[0] if here else None)
        self._setup_file = chosen

        def table(headers):
            t = QtWidgets.QTableWidget(0, len(headers))
            t.setHorizontalHeaderLabels(headers)
            t.verticalHeader().setVisible(False)
            t.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
            t.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
            t.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
            t.horizontalHeader().setStretchLastSection(True)
            t.setStyleSheet("QTableWidget::item:selected { background:#d6e6f5; }")
            return t

        def fill_table(t, rows, wrap=(), tips=None, max_height=300):
            t.setRowCount(len(rows))
            for k, row in enumerate(rows):
                for j, text in enumerate(row):
                    t.setItem(k, j, QtWidgets.QTableWidgetItem())
                    lab = QtWidgets.QLabel(text)
                    lab.setWordWrap(j in wrap)
                    lab.setContentsMargins(4, 1, 4, 1)
                    if tips:
                        lab.setToolTip(tips[k])
                    t.setCellWidget(k, j, lab)
            t.resizeColumnsToContents()
            t.resizeRowsToContents()
            t.setFixedHeight(min(max_height, 30 + sum(t.rowHeight(k) for k in range(len(rows)))))

        # the folder and its files
        folder_edit = W.PathEdit(str(folder), mode="dir")
        folder_edit.committed.connect(lambda v: self.set_setup_folder(v))
        file_table = table(["file"])
        file_table.horizontalHeader().setVisible(False)
        file_rows, file_tips = [], []
        for path, raw, err in files:
            if raw is None:
                file_rows.append((f"<b>{path.name}</b><br><span style='color:#8a5a00'>⚠ unreadable</span>",))
                file_tips.append(f"{path}\n{err}")
            else:
                n = len(raw.get("cases", []))
                file_rows.append((f"<b>{path.name}</b><br><span style='color:#5f6368;font-size:12px'>"
                                  f"{raw.get('run_name', '')} · {n} case{'s' if n != 1 else ''}</span>",))
                note = str(raw.get("description") or raw.get("_note") or "")
                file_tips.append(f"{path}" + (f"\n\n{note[:400]}" if note else ""))
        fill_table(file_table, file_rows, wrap=(0,), tips=file_tips, max_height=230)
        names = [p for p, _, _ in files]
        if chosen in names:
            file_table.selectRow(names.index(chosen))

        def pick_file(r, *_):
            if 0 <= r < len(names):
                self._setup_file = names[r]
                self.later("steps")
        file_table.cellClicked.connect(pick_file)
        single = W.PathEdit(str(chosen) if chosen is not None and chosen not in names else "",
                            placeholder="/path/to/setup.json", mode="file", filters="JSON (*.json)")

        def use_single(v):
            p = Path(v).expanduser()
            if not p.is_file():
                return self.notify(f"No such file: {p}", "error")
            self._setup_file = p.resolve()
            self.later("steps")
        single.committed.connect(use_single)

        # the chosen file: what it contains and its cases
        selected = W.label("")
        about = W.label("")
        about.setStyleSheet("font-size:12px")
        case_table = table(["case", "probes (f_sky)", "data-vector choices"])
        cases = W.Combo([])
        raw = None
        if chosen is not None:
            try:
                raw = json.loads(Path(chosen).read_text())
            except Exception as e:                   # noqa: BLE001
                about.setText(f"⚠ cannot read it: {e}")
        if raw is not None:
            selected.setText(f"<b>Selected:</b> {self._short(chosen)}")
            rows = self._case_rows(raw)
            want = (self.ws.draft_label.split("case ")[-1] if self.ws.draft is not None and self._config_path is not None
                    and Path(chosen) == self._config_path and "case " in self.ws.draft_label else None)
            cases.set_options([r[0] for r in rows], want)
            fill_table(case_table, [r[:3] for r in rows], wrap=(2,), tips=[f"probes of the file: {r[3]}" for r in rows])
            case_table.setColumnHidden(2, not any(r[2] for r in rows))
            theory = raw.get("theory", {})
            grid = (theory.get("cl_grid") or {}).get("path") or (theory.get("cl_tables") or {}).get("file")
            if grid:
                where = Path(grid).expanduser()
                where = where if where.is_absolute() else (Path(chosen).parent / where).resolve()
                ok = where.exists()
                grid_text = (f"{'✓' if ok else '⚠ missing:'} <code>{self._short(where)}</code>"
                             + ("" if ok else " (is the drive mounted? relative paths are read from the JSON's "
                                              "folder)"))
            else:
                grid_text = "none (supernovae only?)"
            pars = (raw.get("model") or {}).get("parameters") or {}
            fixed = (raw.get("model") or {}).get("fixed") or []
            note = str(raw.get("description") or raw.get("_note") or "")
            note = (note[:240] + "…") if len(note) > 240 else note
            about.setText(md((f"{note}\n\n" if note else "")
                             + f"**Grid of spectra:** {grid_text}  \n**Probes defined:** {len(raw.get('probes', {}))}"
                             f" · **parameters:** {len(pars)} ({len(fixed)} fixed) · **cases:** {len(rows)}"))
        elif chosen is None:
            selected.setText(f"No Bobby setup files in {self._short(folder)}: choose another folder or a file.")

        def pick_case(r, *_):
            if 0 <= r < case_table.rowCount():
                case_table.selectRow(r)
                cases.set_value(case_table.cellWidget(r, 0).text())
        case_table.cellClicked.connect(pick_case)

        def compute_all():
            if raw is None:
                return
            started = []
            for n in [r[0] for r in self._case_rows(raw)]:
                self.open_config(chosen, case=n)
                if self.ws.draft is None:
                    break
                try:
                    started.append(self.ws.compute_draft(self.ws._unique(n), SAVED).name)
                except Exception as err:             # noqa: BLE001
                    self.fail(err)
                    break
            if started:
                self.notify(f"Computing {len(started)} Fishers: {', '.join(started)}", "info")
                self.later("bar")
                self.tick(force=True)
        use = W.button("Use this case", lambda: chosen is not None and self.open_config(chosen, case=cases.value()),
                       kind="primary", tip="Load this combination of probes into steps 2–5 to edit and compute")
        every = W.button("Compute every case", compute_all,
                         tip="One Fisher per case, computed in the background and saved (to compare them)")
        for b in (use, every):
            b.setEnabled(raw is not None)

        # what is loaded now, and saving it
        if self.ws.draft is not None:
            now = W.label(f"<b>In the steps now:</b> {self.ws.draft_label}")
        else:
            now = W.label("<b>In the steps now:</b> nothing yet")
        now.setWordWrap(True)
        save = W.button("Save setup as JSON…", self.save_setup,
                        tip="Write the setup of steps 1–5 as a JSON (paths made absolute), to reload it here or "
                            "run it with run_forecast.py")
        save.setEnabled(self.ws.draft is not None)

        grid = W.PathEdit(placeholder="/path/to/grid", mode="dir")
        sn = W.PathEdit(placeholder="/path/to/dL", mode="dir")
        found = QtWidgets.QWidget()
        found_layout = QtWidgets.QVBoxLayout(found)
        found_layout.setContentsMargins(0, 0, 0, 0)
        inspect = W.button("Inspect", lambda: self._inspect(grid.text(), sn.text(), found_layout))
        intro = W.hint(md(
            "A **setup file** (JSON) is a full forecast recipe: grid of spectra, probes (CMB lensing, GC, WL, SN "
            "with f_sky, ℓ cuts, noise), parameters, priors and covariance options. Its **cases** are named "
            "combinations of those probes: the one you pick becomes the editable setup of steps 2–5."))
        more = W.Collapsible("How the file is used", collapsed=True)
        more.add(W.hint(md(
            "**Use this case** reads the file, turns its probes into presets of the physical probes of the grid "
            "(e.g. `planck_lensing`, `SO_lensing` → presets of CMB lensing φ, chosen in step 3) and loads the case "
            "into steps 2–5. Relative paths in the file (grid, noise, SSC kernels) are read from **the file's own "
            "folder**. Changes in the steps stay in the window: **the file is never modified**. **Compute Fisher** "
            "saves the Fisher and its full setup in `outputs/gui/fishers/<name>.npz` (✎ brings it back); **Compute "
            "every case** does that for each case. **Save setup as JSON…** writes the current setup to a new file "
            "(absolute paths, so it works from any folder) that you can load here or run with `run_forecast.py`.")))
        return W.column(intro, more, W.heading("Setup files"),
                        W.labeled("Setup folder (remembered)", folder_edit),
                        W.labeled(f"JSON setups in this folder ({len(files)}; click one)", file_table),
                        W.labeled("…or a single file anywhere", single),
                        W.divider(), selected, W.labeled("Its cases (click one)", case_table), W.labeled("Case", cases),
                        W.row(use, every), about, W.divider(), now, W.row(save),
                        W.divider(), W.heading("…or your own grid"),
                        W.labeled("Grid / tables folder", grid, TIPS["grid"]),
                        W.labeled("Supernova d_L folder (optional)", sn, TIPS["sn"]), W.row(inspect), found,
                        W.divider(), W.heading("Ready-made setups for this grid"), self.step_examples())

    def save_setup(self, path=None):
        """Write the setup of the steps as a JSON with absolute paths (loadable from any folder)."""
        d = self.ws.draft
        if d is None:
            return self.notify("Nothing to save: choose a setup first", "warning")
        if path is None:
            start = self.setup_folder() / f"{d.session.raw.get('run_name', 'setup')}_{d.name}.json"
            path = QtWidgets.QFileDialog.getSaveFileName(self, "Save the setup", str(start), "JSON (*.json)")[0]
            if not path:
                return None
        path = Path(path)
        if path.suffix != ".json":
            path = path.with_suffix(".json")
        raw = config_mod.absolute_paths(d.session.to_config(), d.session.base_dir)
        path.write_text(json.dumps(raw, indent=2))
        self.notify(f"Setup saved: {self._short(path)}", "success")
        self.later("steps")
        return path

    def _inspect(self, path, sn, found_layout):
        W.clear_layout(found_layout)
        try:
            info = discover.inspect_grid(path, sn_folder=sn or None)
        except Exception as e:                       # noqa: BLE001
            lab = W.label(f"⚠ {e}")
            lab.setStyleSheet("color:#8a5a00")
            found_layout.addWidget(lab)
            return
        w = [f for f in info["fields"] if f.startswith("W")]
        gc = W.CheckList(w, info["clustering"])
        lines = [f"**Found:** CMB {', '.join(dvl.SHORT.get(f, f) for f in info['cmb']) or '-'} · "
                 f"{len(info['clustering'])} clustering + {len(info['lensing'])} lensing bins · ℓ ≤ {info['lmax']}"
                 + (f" · supernovae ({info['sn']['n_sn']})" if info["sn"] else ""),
                 f"Bins: {info['bins_how']}",
                 "**Parameters:** " + "; ".join(f"{g}: {', '.join(v)}" for g, v in info["groups"].items()),
                 f"**Fiducials:** {info['fiducials_from']}"]
        name = QtWidgets.QLineEdit(Path(path).name)

        def go():
            raw = discover.starter_config(info, name.text() or "my_forecast", gc=gc.value(),
                                          wl=[f for f in w if f not in gc.value()])
            raw["cases"][0]["name"] = name.text() or "all"
            try:
                self.ws.set_draft(raw, ROOT, label=f"grid {Path(path).name}")
                self._config_path = None
            except Exception as err:                 # noqa: BLE001
                return self.fail(err)
            self.rebuild()
        found_layout.addWidget(W.label(md("\n\n".join(lines))))
        found_layout.addWidget(W.labeled("Galaxy clustering bins", gc))
        found_layout.addWidget(W.hint("Lensing bins: the other W bins."))
        for x in info["warnings"]:
            lab = W.label(f"⚠ {x}")
            lab.setStyleSheet("color:#8a5a00")
            found_layout.addWidget(lab)
        found_layout.addWidget(W.labeled("Setup name", name))
        found_layout.addWidget(W.row(W.button("Use this grid", go, kind="primary")))

    def step_examples(self):
        grid = self.grid_path()
        if grid is None:
            return W.hint("Choose a forecast or a grid above first.")
        ex = discover.examples_for(grid)
        if not ex:
            return W.hint(md(f"No ready-made setups found for `{grid.name}`: configs in `configs/` that use this "
                             "grid, or .json files in the grid folder (or its `examples/`), appear here."))
        pick = W.Combo({e["label"]: k for k, e in enumerate(ex)})
        note = W.hint("")

        def show(*_):
            n = ex[pick.value()]["note"]
            note.setText((n[:400] + "…") if len(n) > 400 else n)
        pick.changed.connect(show)
        show()
        use = W.button("Use this setup", lambda: self.open_config(Path(ex[pick.value()]["path"]),
                                                                  case=ex[pick.value()]["case"]), kind="primary")
        return W.column(W.hint("Found from the grid's path: the configs that use it and the .json files next to it."),
                        W.labeled(f"Ready-made setups for {grid.name}", pick), note, W.row(use))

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
        boxes = {}
        probes = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(probes)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(1)

        def on_probe(n, on):
            a, k = dvl.activate(cfg, list(active), set(kept), n, on)
            self._write_selection(a, k)
        for n in cfg.probes:
            cb = QtWidgets.QCheckBox(labels[n] + (f"  ({n})" if labels[n] != n else ""))
            cb.setChecked(n in active)
            cb.toggled.connect(lambda on, n=n: on_probe(n, on))
            boxes[n] = cb
            pl.addWidget(cb)
        cl = [n for n in active if cfg.probes[n].is_cl]
        short = {n: dvl.probe_label(cfg, n, among=active) for n in active}
        own = dvl.owner(cfg, active)
        has_bins = any(len(cfg.probes[n].fields) > 1 for n in cl)
        cross_bins = QtWidgets.QCheckBox("cross-correlations between bins")
        cross_bins.setToolTip(TIPS["crossbins"])
        cross_bins.setChecked(any(x != y and own[x] == own[y] for x, y in kept))
        cross_bins.setVisible(has_bins)
        cross_bins.toggled.connect(lambda on: self._write_selection(active, dvl.set_cross_bins(cfg, active, kept, on)))
        grid = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(grid)
        gl.setContentsMargins(0, 0, 0, 0)
        gl.setSpacing(3)
        for j, b in enumerate(cl):
            gl.addWidget(W.label(f"<b>{short[b]}</b>"), 0, j + 1, Qt.AlignmentFlag.AlignCenter)
        for i, a in enumerate(cl):
            gl.addWidget(W.label(f"<b>{short[a]}</b>"), i + 1, 0)
            for j, b in enumerate(cl):
                if j < i:
                    continue
                state = dvl.block_state(cfg, active, kept, a, b)
                btn = QtWidgets.QPushButton({"all": "✓", "some": "◐", "none": "·"}[state])
                btn.setProperty("kind", f"cell-{state}")
                btn.setFixedSize(38, 28)
                btn.setToolTip(f"{short[a]} × {short[b]}: {state}")
                btn.clicked.connect(lambda *_, a=a, b=b, st=state: self._write_selection(
                    active, dvl.set_block(cfg, active, kept, a, b, st != "all", cross_bins.isChecked())))
                gl.addWidget(btn, i + 1, j + 1)
        pre = dvl.presets(cfg, active or dvl._default_active(cfg))
        groups = {}
        for lab, (_, _, group) in pre.items():
            groups.setdefault(group, []).append(lab)
        preset = W.Combo({"Choose…": None, **{lab: lab for lab in pre}}, None,
                         groups={"": ["Choose…"], **groups})
        preset.changed.connect(lambda v: v in pre and self._write_selection(pre[v][0], pre[v][1]))
        n_all = len(dvl.all_spectra(cfg, active))
        pairs_title = W.label(f"<b>Probe pairs</b> · {len(kept)} of {n_all} spectra kept ⓘ")
        pairs_title.setToolTip(TIPS["pairs"])
        return W.column(W.heading("Probes"), probes, W.labeled("Presets of the data vector", preset), pairs_title,
                        grid if cl else W.hint("No angular-spectrum probe."), cross_bins,
                        W.hint("Single bins and single spectra, and ℓ ranges: the <b>Data vector</b> tab."))

    # ------------------------------------------------------------------ 3 Settings
    def _card(self, key, title, collapsed, muted=False):
        """A foldable card that remembers whether it was open across rebuilds."""
        c = W.Collapsible(title, collapsed=self._cards_open.get(key, not collapsed) is False, muted=muted)
        c.toggled.connect(lambda on, key=key: self._cards_open.__setitem__(key, on))
        return c

    def step_settings(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        hi = self.grid_lmax(s)
        self.lmax = W.LabeledSlider(2, hi, int(s.lmax_cap or hi), step=10)
        self.lmax.released.connect(self.set_lmax)
        case = cfg.case(sc.name)
        cards = []
        for n in s.raw["probes"]:
            if n not in cfg.probes:
                continue
            on = n in case.probes
            c = self._card(n, self.PROBE_TITLE.get(n, n) + ("" if on else "  (not in the data vector)"),
                           collapsed=not on or len(case.probes) > 2, muted=not on)
            c.add(*self._probe_settings(s, n))
            cards.append(c)
        return W.column(self._ssc_settings(s), self._cuts_settings(s, sc.name),
                        W.labeled("ℓ_max cap (this scenario)", self.lmax, TIPS["lmax"]), *cards)

    def _cuts_settings(self, s, case):
        """Named sets of scale cuts (the ℓ cuts of every probe at once) and the scan of a cut."""
        current = s.case_cuts(case)
        sets = list(s.cfg.scale_cuts)
        combo = W.Combo({"each probe's own ℓ cuts": "", **{n: n for n in sets}}, current or "")
        combo.changed.connect(lambda v: self.act(lambda: s.use_cuts(v or None, case), compute=True, rebuild=True))

        def save():
            name, ok = QtWidgets.QInputDialog.getText(self, "Save the ℓ cuts as a set",
                                                      "Name of the set (e.g. pess, opt, kmax0.1):")
            if ok and name.strip():
                self.act(lambda: s.save_cuts(name, case), rebuild=True)

        def delete():
            if current:
                self.act(lambda: s.delete_cuts(current), compute=True, rebuild=True)

        def scan():
            from .scan import ScanDialog
            self._scan_dialog = ScanDialog(self, s, case)
            self._scan_dialog.show()
        first = [W.button("Save as…", save)] + ([W.button("Delete", delete)] if current else [])
        card = self._card("scale_cuts", f"Scale cuts · {current or 'per probe'}", collapsed=True)
        card.add(W.labeled("set of scale cuts", combo), W.row(*first), W.row(W.button("Scan a cut…", scan)),
                 W.hint("A set holds the ℓ cuts of every probe (flat ℓ_max, per bin, k_max, or k_max(z) from the "
                        "linear P(k)). While a set is in use, the ℓ cuts of the probes below edit the set; Fishers "
                        "computed with different sets compare in the strip. <b>Scan a cut</b> recomputes this "
                        "scenario over a range of k_max, ℓ_max or σ_max and, with a bias truth, picks the largest "
                        "value with Δχ² or the parameter shifts below a threshold."))
        self._cuts_widgets = {"combo": combo, "save": save, "delete": delete, "scan": scan, "card": card}
        return card

    def _ssc_settings(self, s):
        """Super-sample covariance: on/off, where S comes from, the responses, which probes take part."""
        cfg = s.cfg
        ssc = dict(s.raw.get("ssc", {}))
        on = QtWidgets.QCheckBox("Include the super-sample covariance")
        on.setStyleSheet("font-weight: bold")
        on.setToolTip(TIPS["ssc"])
        on.setChecked(bool(cfg.ssc.get("enabled")))
        on.toggled.connect(lambda v: self.act(lambda: s.set_ssc(v), rebuild=True))
        method = W.Combo(self.S_METHODS, ssc.get("s_method", "pyssc"))
        default = {k: str(ssc.get(k) or self.SSC_DEFAULTS.get(k, "")) for k in ("kernels_dir", "response_file")}
        kernels = W.PathEdit(default["kernels_dir"], mode="dir")
        pyssc = W.PathEdit(str(ssc.get("pyssc_dir", "")), mode="dir")
        try:
            from ...ssc_spaceborne import spaceborne_python
            found = spaceborne_python(cfg)
        except Exception:                            # noqa: BLE001
            found = ""
        sbpy = W.PathEdit(str(ssc.get("spaceborne_python", "")), placeholder=found or "/path/to/envs/spaceborne/bin/python")
        sfile = W.PathEdit(str(ssc.get("s_file", "")), placeholder="outputs/<run>/intermediates/S_….npz",
                           filters="S matrix (*.npz)")
        from ...ssc_spaceborne_full import TEMPLATE
        try:
            from ...ssc_spaceborne_full import spaceborne_main
            main_found = str(spaceborne_main(cfg))
        except Exception:                            # noqa: BLE001
            main_found = ""
        sbmain = W.PathEdit(str(ssc.get("spaceborne_main", "")), placeholder=main_found or "/path/to/Spaceborne/main.py",
                            filters="Python (*.py)")
        sbcfg = W.PathEdit(str(ssc.get("spaceborne_config", "")), placeholder=str(TEMPLATE),
                           filters="Spaceborne config (*.yaml *.yml)")
        sbresp = W.Combo({"as in the config": "", "halo model": "halo_model", "separate universe": "separate_universe"},
                         ssc.get("spaceborne_responses", ""))
        sbnodes = W.NumEdit(int(ssc.get("spaceborne_nodes", 40)), kind=int, width=120)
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
        fields = {
            "kernels": W.labeled("Redshift kernels folder", kernels,
                                 "Folder with kernels*.npy, keys*.npy and z.npy"),
            "pyssc": W.labeled("PySSC folder (empty: installed PySSC)", pyssc),
            "sbpy": W.labeled("Spaceborne environment's python (empty: automatic)", sbpy),
            "sfile": W.labeled("S file (.npz with 'S' and 'pairs')", sfile),
            "sbcfg": W.labeled("Spaceborne config (.yaml): survey, n(z), biases, IA, mask", sbcfg,
                               "Its bins must be the grid's bins, in the same order. Bobby sets the ℓ nodes, the "
                               "survey area (from f_sky), the cosmology (from the fiducials) and the output paths."),
            "sbresp": W.labeled("Responses of P(k)", sbresp),
            "sbnodes": W.labeled("ℓ nodes (log-spaced)", sbnodes),
            "sbmain": W.labeled("Spaceborne's main.py (empty: automatic)", sbmain)}
        uses = {"pyssc": ["kernels", "pyssc"], "spaceborne": ["kernels", "sbpy"], "file": ["sfile"],
                "spaceborne_full": ["sbcfg", "sbresp", "sbnodes", "sbmain", "sbpy"]}
        note = W.hint("")
        resp = W.PathEdit(default["response_file"], filters="Responses (*.npz)")
        clean = W.Combo(self.CLEANING, ssc.get("response_cleaning", "fabien"))
        thr = W.NumEdit(float(ssc.get("response_threshold", 5.0)), width=120)
        responses = W.column(W.heading("Responses"),
                             W.labeled("Response file R_ℓ = dlnC_ℓ/dδ_b (.npz)", resp,
                                       "One response curve per spectrum (e.g. 'G1-L3'), from ℓ = 2"),
                             W.labeled("Cleaning of unstable responses", clean,
                                       "R = dlnC/dδ_b diverges where C_ℓ crosses zero"),
                             W.labeled("threshold on |R|", thr))

        def draw(m):
            for k, w in fields.items():
                w.setVisible(k in uses[m])
            note.setText(notes[m])
            responses.setVisible(m != "spaceborne_full")
        method.changed.connect(draw)
        draw(method.value())

        def go():
            m = method.value()
            new = {**ssc, "enabled": bool(cfg.ssc.get("enabled")), "s_method": m,
                   "kernels_dir": kernels.text(), "response_file": resp.text(), "response_cleaning": clean.value(),
                   "response_threshold": thr.value()}
            if m == "spaceborne_full" and sbnodes.value() != 40:
                new["spaceborne_nodes"] = int(sbnodes.value())
            else:
                new.pop("spaceborne_nodes", None)
            full = m == "spaceborne_full"
            for key, w in (("pyssc_dir", pyssc.text()), ("spaceborne_python", sbpy.text()), ("s_file", sfile.text()),
                           ("spaceborne_main", sbmain.text()), ("spaceborne_config", sbcfg.text()),
                           ("spaceborne_responses", sbresp.value())):
                if w and (full or key not in ("spaceborne_main", "spaceborne_config", "spaceborne_responses")):
                    new[key] = w
                else:
                    new.pop(key, None)
            if m == "file" and not sfile.text():
                return self.notify("Give the S file", "error")
            self.act(lambda: s.replace(ssc=new), rebuild=True)
            self.notify("SSC settings applied" + ("" if cfg.ssc.get("enabled") else " (SSC is off: switch it on "
                                                                                     "to use them)"), "info")
        tracers = []
        for n, p in cfg.probes.items():
            if p.kind in ("galaxy_clustering", "weak_lensing"):
                letter = {"galaxy_clustering": "G", "weak_lensing": "L"}[p.kind]
                cb = QtWidgets.QCheckBox(self.PROBE_TITLE.get(n, n))
                cb.setChecked(bool(p.spec.get("ssc_tracer")))
                cb.toggled.connect(lambda v, n=n, letter=letter: self.act(
                    lambda: s.set_probe(n, ssc_tracer=letter if v else None), rebuild=True))
                tracers.append(cb)
        lab = {"pyssc": "PySSC", "spaceborne": "Spaceborne σ²_b", "file": "S from a file",
               "spaceborne_full": "Spaceborne full"}.get(ssc.get("s_method", "pyssc"), "?")
        state = f"on · {lab}" if cfg.ssc.get("enabled") else "off"
        card = self._card("ssc", f"Super-sample covariance · {state}", collapsed=True)
        card.add(on, W.labeled("S matrix (background variance σ²_b per spectrum)", method), *fields.values(), note,
                 responses, W.heading("Probes with a response"), *tracers,
                 W.hint("CMB lensing φ always uses its response; T and E have none. f_sky of the SSC follows the "
                        "f_sky rule of the covariance (5 Numerics → Covariance: now "
                        f"<b>{cfg.covariance['fsky_method']}</b>)."),
                 W.row(W.button("Apply", go, kind="primary")))
        self._ssc_widgets = {"on": on, "method": method, "clean": clean, "apply": go, "tracers": tracers,
                             "responses": responses, "card": card, "sbcfg": sbcfg, "sbresp": sbresp,
                             "sbnodes": sbnodes, "sfile": sfile}
        return card

    def _probe_settings(self, s, n):
        """Widgets of one physical probe: preset, f_sky, ℓ cuts, noise (and shear bias)."""
        cfg = s.cfg
        p = cfg.probes[n]
        spec = s.raw["probes"][n]
        presets = s.raw.get("_presets", {}).get(n, {})
        chosen = s.raw.get("_chosen", {}).get(n)
        items = []
        if presets:
            from ..canonical import apply_preset, preset_summary
            hi_ = self.grid_lmax(s)
            options = {f"{lab}: {preset_summary(sp, hi_)}": lab for lab, sp in presets.items()}
            if chosen not in presets or apply_preset(s.raw, n, chosen)[n] != spec:
                options = {f"custom: {preset_summary(spec, hi_)}": "__custom__", **options}
                chosen = "__custom__"
            pre = W.Combo(options, chosen)

            def use(v, n=n):
                if v == "__custom__":
                    return
                probes = apply_preset(s.raw, n, v)
                self.act(lambda: s.replace(probes=probes, _chosen={**s.raw.get("_chosen", {}), n: v}), rebuild=True)
            pre.changed.connect(use)
            items.append(W.labeled("Preset", pre, "Settings of this probe in the config you opened (e.g. the CMB "
                                                  "experiment, or the pessimistic / optimistic ℓ cuts). Choosing one "
                                                  "sets ℓ cuts, f_sky and noise below."))
        if not p.is_cl:
            rs = p.spec.get("rescale") or {}
            items.append(W.label(f"Sample: {p.spec['sample'].get('survey')}"
                                 + (f", rescaled to {rs.get('n_target')} supernovae" if rs else "")))
            return items
        fsky = W.LabeledSlider(0.01, 1.0, float(p.spec["fsky"]), step=0.01, scale=0.01, fmt="{:.2f}")
        fsky.released.connect(lambda v, n=n: self.act(lambda: s.set_probe(n, fsky=v)))
        items.append(W.labeled("f_sky", fsky, TIPS["fsky"]))
        items += self._ell_settings(s, n, s.effective_probe(n), spec)
        items += self._noise_settings(s, n, p, spec)
        if p.kind == "weak_lensing":
            sb = QtWidgets.QCheckBox("multiplicative shear bias per bin")
            sb.setChecked(bool(p.spec.get("shear_bias")))
            sb.toggled.connect(lambda v, n=n: self.act(lambda: s.set_probe(n, shear_bias=v), rebuild=True))
            items.append(sb)
        return items

    def _ell_settings(self, s, n, p, spec):
        hi = self.grid_lmax(s)
        ell = p.spec["ell"]
        tomographic = len(p.fields) > 1
        modes = ["flat ℓ max", "per bin", "k_max"] if tomographic else ["flat ℓ max"]
        current = {"uniform": "flat ℓ max", "per_field": "per bin", "kmax": "k_max", "kmax_nl": "k_max"}[ell["method"]]
        mode = W.Segmented(modes, current if current in modes else modes[0])
        lo = W.NumEdit(int(ell.get("lmin", 2) if np.isscalar(ell.get("lmin", 2)) else min(ell["lmin"])), kind=int,
                       width=90)
        up = W.NumEdit(int(min(ell.get("lmax", hi) if np.isscalar(ell.get("lmax", hi)) else max(ell["lmax"]), hi)),
                       kind=int, width=90)
        flat = W.row(W.labeled("ℓ min", lo), W.labeled("ℓ max", up),
                     W.button("Apply", lambda: self.act(lambda: s.set_probe(n, ell={
                         "method": "uniform", "lmin": lo.value(), "lmax": up.value()}), rebuild=True)))
        per = W.hint("Edit the ℓ range of each bin in the <b>Data vector</b> tab (table under the matrix). The "
                     "presets (pess / opt) set them for you.")
        fid = s.cfg.fiducials
        is_k = ell["method"] in ("kmax", "kmax_nl")
        kind = W.Combo({"fixed k_max": "kmax", "k_max(z): σ(R = π/2k) = σ_max (Seo & Eisenstein 2003)": "sigma_R",
                        "k_max(z) = c / σ_d, linear displacement (Karagiannis et al. 2020)": "displacement"},
                       ell.get("criterion", "sigma_R") if ell["method"] == "kmax_nl" else "kmax")
        kmax = W.NumEdit(float(ell.get("kmax", 0.25)), width=100)
        units = W.Combo({"h/Mpc": "h/Mpc", "1/Mpc": "1/Mpc"}, ell.get("k_units", "h/Mpc"), width=90)
        thr = W.NumEdit(float(ell.get("c", 0.75) if ell.get("criterion") == "displacement"
                              else ell.get("sigma_max", 0.5)), width=90)
        power = ell.get("power") or {}
        power = power[0] if isinstance(power, list) else power
        grid = self.grid_path()
        default_src = power.get("file") or power.get("grid") or (
            str(grid) if grid is not None and (grid / "fiducial" / "pk_lin.npz").exists() else "")
        src = W.PathEdit(default_src, placeholder="grid folder with fiducial/pk_lin.npz, or a P(k) .npz file",
                         filters="P(k) (*.npz);;All files (*)")
        cap = W.NumEdit(int(ell["lmax"]) if is_k and "lmax" in ell else 0, kind=int, width=90)
        klo = W.NumEdit(int(ell.get("lmin", 10) if np.isscalar(ell.get("lmin", 10)) else min(ell["lmin"])), kind=int,
                        width=90)
        z = QtWidgets.QLineEdit(", ".join(f"{x:g}" for x in ell.get("z_mean", [])))
        z.setPlaceholderText("0.2, 0.35, 0.5, …")
        bg = ell.get("background") or {}
        om = W.NumEdit(round(float(bg.get("Omegam", fid.get("Omegam", 0.32))), 6), width=100)
        h0 = W.NumEdit(round(float(bg.get("H0", fid.get("H0", 67.0))), 4), width=90)

        def go():
            try:
                zs = [float(x) for x in z.text().replace(",", " ").split()]
            except ValueError:
                return self.notify("Write the redshifts as numbers separated by commas", "error")
            if len(zs) != len(p.fields):
                return self.notify(f"Give {len(p.fields)} redshifts, one per bin", "error")
            new = {"method": "kmax", "kmax": kmax.value(), "lmin": klo.value(), "z_mean": zs,
                   "background": {"Omegam": om.value(), "H0": h0.value()}}
            if units.value() == "1/Mpc":
                new["k_units"] = "1/Mpc"
            if kind.value() != "kmax":
                from pathlib import Path as _P
                path = src.text()
                if not path:
                    return self.notify("Give the linear P(k): a grid folder with fiducial/pk_lin.npz (the grid "
                                       "maker writes it) or a .npz file with k, z, pk", "error")
                new = {k: v for k, v in new.items() if k not in ("kmax", "k_units")}
                new.update(method="kmax_nl", criterion=kind.value(),
                           power={"grid" if _P(path).is_dir() else "file": path},
                           **({"sigma_max": thr.value()} if kind.value() == "sigma_R" else {"c": thr.value()}))
            if cap.value():
                new["lmax"] = int(cap.value())
            self.act(lambda: s.set_probe(n, ell=new), rebuild=True)
        fixed_row = W.row(W.labeled("k_max", kmax), W.labeled("units", units))
        thr_box = W.labeled("σ_max", thr)
        src_box = W.labeled("linear P(k, z) of the fiducial", src)

        def show_kind(v):
            fixed_row.setVisible(v == "kmax")
            thr_box.setVisible(v != "kmax")
            src_box.setVisible(v != "kmax")
            thr_box.findChild(QtWidgets.QLabel).setText("σ_max" if v == "sigma_R" else "c")
            if v != shown["kind"]:                          # switching criterion: its usual threshold
                thr.set_value(0.5 if v == "sigma_R" else 0.75)
                shown["kind"] = v
        shown = {"kind": kind.value()}
        kind.changed.connect(show_kind)
        kbox = W.column(W.labeled("k_max from", kind), W.row(fixed_row, thr_box, W.labeled("ℓ min", klo),
                                                              W.labeled("ℓ max cap (0: none)", cap)),
                        src_box,
                        W.labeled(f"mean redshift of each bin ({len(p.fields)} values)", z),
                        W.row(W.labeled("Ω_m (distances)", om), W.labeled("H0", h0)),
                        W.hint("ℓ_max of bin i = ⌊k_max(z_i) χ(z_i) − ½⌋ (Limber; flat ΛCDM χ in Mpc/h). k_max(z) "
                               "comes from the fiducial linear P(k, z): σ of the linear density in spheres of radius "
                               "π/2k equal to σ_max (0.5: k_max(0) ≈ 0.1 h/Mpc), or c over the rms linear "
                               "displacement. With a modified-gravity grid its own P_lin carries the modified "
                               "growth; a list of P(k) sources (MG and its GR limit, in the JSON) takes the "
                               "smaller k_max."), W.row(W.button("Apply", go)))
        show_kind(kind.value())
        bodies = {"flat ℓ max": flat, "per bin": per, "k_max": kbox}

        def draw(m):
            for k, w in bodies.items():
                w.setVisible(k == m)
        mode.changed.connect(draw)
        draw(mode.value())
        box = W.column(mode, flat, per, kbox)
        box.widgets = {"mode": mode, "lmin": lo, "lmax": up, "kmax": kmax, "klmin": klo, "z": z, "om": om, "h0": h0,
                       "cap": cap, "kind": kind, "units": units, "threshold": thr, "power": src,
                       "apply_flat": flat, "apply_k": go}
        return [W.heading("ℓ cuts"), box]

    def _noise_settings(self, s, n, p, spec):
        noise = dict(p.spec["noise"])
        kinds = ["file", "constant", "zero"] + {"cmb": ["white"], "galaxy_clustering": ["shot"],
                                                "weak_lensing": ["shape"]}.get(p.kind, [])
        labels = {self.NOISE_METHODS[k]: k for k in kinds}
        method = W.Combo(labels, noise["method"] if noise["method"] in kinds else "zero")

        def apply(new):
            new = {k: v for k, v in new.items() if v not in (None, "")}
            if noise.get("factor") not in (None, 1, 1.0):
                new["factor"] = noise["factor"]
            self.act(lambda: s.set_probe(n, noise=new), rebuild=True)
        bodies = {}
        # curve file
        path = W.PathEdit(str(noise.get("file", "")), placeholder="/path/to/noise.npz",
                          filters="Noise (*.npz *.npy *.txt *.dat)")
        block = W.Combo([], width=150)
        key = W.Combo([], width=170)
        pattern = QtWidgets.QLineEdit(noise.get("key_pattern", ""))
        pattern.setPlaceholderText("G{i0}-G{i0}")
        blocks = {}

        def read(*_):
            path_ = s.cfg.resolve(path.text()) if path.text() else None
            blocks.clear()
            if path_ is None or not path_.exists() or path_.suffix != ".npz":
                block.set_options([])
                key.set_options([])
                return
            try:
                with np.load(path_, allow_pickle=True, encoding="latin1") as d:
                    blocks.update({b: sorted(d[b].item()) for b in d.files})
            except Exception:                        # noqa: BLE001
                return
            block.set_options(list(blocks), noise.get("block") if noise.get("block") in blocks else list(blocks)[0])
            want = (noise.get("keys") or {}).get(p.fields[0]) or noise.get("key")
            opts = blocks[block.value()]
            key.set_options(opts, want if want in opts else opts[0])
        block.changed.connect(lambda b: key.set_options(blocks.get(b, [])))
        path.committed.connect(read)
        read()

        def done_file():
            if not path.text():
                return self.notify("Give a noise file", "error")
            new = {"method": "file", "file": path.text()}
            if block.count():
                new["block"] = block.value()
                if p.kind == "cmb":
                    new["keys"] = {f: key.value() for f in p.fields}
                elif pattern.text():
                    new["key_pattern"] = pattern.text()
                else:
                    new["key"] = key.value()
            apply(new)
        bodies["file"] = W.column(W.labeled("File (.npz with blocks, or .txt/.dat/.npy curve)", path),
                                  W.row(W.labeled("Block", block), W.labeled("Curve", key)),
                                  *([W.labeled("…or one curve per bin (pattern)", pattern)] if p.kind != "cmb" else []),
                                  W.row(W.button("Apply", done_file)))
        # shot / shape
        ng = W.NumEdit(float(noise.get("n_gal_arcmin2", 30.0)), width=120)
        se = W.NumEdit(float(noise.get("sigma_e", 0.3)), width=120)
        for m in ("shot", "shape"):
            if m in kinds:
                bodies[m] = W.column(W.labeled("galaxies per arcmin² (total, split over the bins)", ng),
                                     *([W.labeled("σ_e (shape noise per component)", se)] if m == "shape" else []),
                                     W.row(W.button("Apply", lambda m=m: apply(
                                         {"method": m, "n_gal_arcmin2": ng.value(),
                                          **({"sigma_e": se.value()} if m == "shape" else {})}))))
        # white
        t = W.NumEdit(float(noise.get("T_uK_arcmin", 6.0)), width=120)
        pp = W.NumEdit(float(noise.get("P_uK_arcmin", 8.5)), width=120)
        beam = W.NumEdit(float(noise.get("beam_fwhm_arcmin", 1.4)), width=120)
        if "white" in kinds:
            bodies["white"] = W.column(W.row(W.labeled("T depth [μK-arcmin]", t), W.labeled("P depth [μK-arcmin]", pp)),
                                       W.labeled("beam FWHM [arcmin]", beam),
                                       W.row(W.button("Apply", lambda: apply(
                                           {"method": "white", "T_uK_arcmin": t.value(), "P_uK_arcmin": pp.value(),
                                            "beam_fwhm_arcmin": beam.value()}))))
        # constant
        v = QtWidgets.QLineEdit(", ".join(f"{x:g}" for x in np.atleast_1d(noise.get("value", 4.5e-8))))

        def done_const():
            try:
                vals = [float(x) for x in v.text().replace(",", " ").split()]
            except ValueError:
                return self.notify("Write the noise as numbers", "error")
            apply({"method": "constant", "value": vals[0] if len(vals) == 1 else vals})
        bodies["constant"] = W.column(W.labeled("N_ℓ value (sr), one for all bins or one per bin", v),
                                      W.row(W.button("Apply", done_const)))
        bodies["zero"] = W.row(W.button("Apply: no noise", lambda: apply({"method": "zero"})))

        def draw(m):
            for k, w in bodies.items():
                w.setVisible(k == m)
        method.changed.connect(draw)
        draw(method.value())
        current = self.NOISE_METHODS.get(noise["method"], noise["method"])
        detail = noise.get("block") or Path(str(noise.get("file", ""))).name or ""
        box = W.column(W.labeled("Noise", method), *bodies.values())
        box.widgets = {"method": method, "path": path, "block": block, "key": key, "pattern": pattern, "ng": ng,
                       "se": se, "T": t, "P": pp, "beam": beam, "value": v, "bodies": bodies,
                       "apply": {"file": done_file, "constant": done_const}}
        return [W.label(f"<b>Noise</b> · now: {current}" + (f" ({detail})" if detail else "")), box]

    # ------------------------------------------------------------------ 4 Parameters
    def step_parameters(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        groups = discover.parameter_groups(cfg.all_parameters)
        gauss = {p["parameter"]: p for p in cfg.raw.get("priors", {}).get("list", [])
                 if p.get("type") == "gaussian" and p.get("enabled", True)}
        tree = QtWidgets.QTreeWidget()
        tree.setColumnCount(4)
        tree.setHeaderLabels(["parameter", "vary", "fiducial", "prior σ"])
        tree.setMinimumHeight(360)
        tree.setAlternatingRowColors(True)
        tree.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.DoubleClicked
                             | QtWidgets.QAbstractItemView.EditTrigger.EditKeyPressed
                             | QtWidgets.QAbstractItemView.EditTrigger.SelectedClicked)
        for g, names in groups.items():
            top = QtWidgets.QTreeWidgetItem([g])
            f = top.font(0)
            f.setBold(True)
            top.setFont(0, f)
            top.setFlags(Qt.ItemFlag.ItemIsEnabled)
            tree.addTopLevelItem(top)
            for p in names:
                it = QtWidgets.QTreeWidgetItem([p, "", f"{cfg.fiducials[p]:.8g}",
                                                f"{float(gauss[p]['sigma']):.6g}" if p in gauss else ""])
                it.setData(0, Qt.ItemDataRole.UserRole, p)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsEditable
                            | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(1, Qt.CheckState.Unchecked if p in cfg.fixed else Qt.CheckState.Checked)
                top.addChild(it)
            top.setExpanded(True)
        for k, w in enumerate((140, 50, 110)):
            tree.setColumnWidth(k, w)
        tree.itemChanged.connect(lambda it, col: self._edit_parameter(it, col))
        self._param_tree = tree
        gsel = W.Combo(list(groups), width=170)
        fix = W.button("Fix group", lambda: self.act(lambda: s.set_fixed(set(cfg.fixed) | set(groups[gsel.value()])),
                                                     rebuild=True))
        vary = W.button("Vary group", lambda: self.act(lambda: s.set_fixed(set(cfg.fixed) - set(groups[gsel.value()])),
                                                       rebuild=True))
        shown = W.CheckList(self.ws.all_parameters(), list(self.ws.shown_params), max_items=8)
        shown.changed.connect(lambda v: v and self.act(lambda: setattr(self.ws, "shown_params", list(v))))
        others = []
        for p in cfg.raw.get("priors", {}).get("list", []):
            if p.get("type") == "gaussian":
                continue
            on = QtWidgets.QCheckBox(f"{p['name']} ({p['type']})")
            on.setChecked(p.get("enabled", True))
            on.toggled.connect(lambda v, n=p["name"]: self.act(lambda: s.set_prior(n, enabled=v)))
            parts = [on]
            if "sigma" in p:
                sig = W.NumEdit(float(p["sigma"]), width=110)
                sig.committed.connect(lambda v, n=p["name"]: self.act(lambda: s.set_prior(n, sigma=v)))
                parts.append(sig)
            others.append(W.row(*parts))
        return W.column(W.hint("Tick = varied; untick = fixed at the fiducial. Prior σ: Gaussian prior on that "
                               "parameter (empty = none); double-click a number to change it. Changing a fiducial "
                               "refits the derivatives."), tree, W.row(gsel, fix, vary),
                        W.labeled("Shown in the triangle (up to 8)", shown),
                        *([W.heading("Other priors")] + others if others else []))

    def _edit_parameter(self, it, col):
        p = it.data(0, Qt.ItemDataRole.UserRole)
        if p is None:
            return
        s = self.ws.current.session
        if col == 1:
            fixed = set(s.cfg.fixed)
            (fixed.discard if it.checkState(1) == Qt.CheckState.Checked else fixed.add)(p)
            self.act(lambda: s.set_fixed(fixed))
        elif col == 2:
            try:
                value = float(it.text(2))
            except ValueError:
                return self.notify(f"{p}: the fiducial must be a number", "error")
            self.act(lambda: s.update(model={"parameters": {p: value}}), compute=True)
        elif col == 3:
            text = it.text(3).strip()
            plist = [x for x in copy.deepcopy(s.raw.get("priors", {}).get("list", []))
                     if not (x.get("type") == "gaussian" and x.get("parameter") == p)]
            try:
                sigma = float(text) if text else None
            except ValueError:
                return self.notify(f"{p}: the prior σ must be a number", "error")
            if sigma is not None and sigma > 0:
                plist.append({"name": f"{p}_prior", "type": "gaussian", "parameter": p, "sigma": sigma})
            self.act(lambda: s.update(priors={**s.raw.get("priors", {}), "list": plist}))

    # ------------------------------------------------------------------ 5 Numerics
    def step_numerics(self):
        sc = self.ws.current
        s, cfg = sc.session, sc.session.cfg
        der = cfg.derivatives
        items = []
        if "cl_grid" in cfg.theory:
            eps = [float(x) for x in cfg.theory["cl_grid"]["epsilons"]]
            methods = ["polyfit", "finite_difference", "newton"]
            method = W.Combo(methods, der["method"] if der["method"] != "precomputed" else "polyfit")
            order = W.NumEdit(int(der.get("polyfit_order", 2)), kind=int, width=90)
            st = der.get("stencil", "all")
            chosen = eps if st == "all" else (sorted(eps, key=abs)[:int(st)] if isinstance(st, int) else st)
            stencil = W.CheckList(eps, [e for e in eps if any(abs(e - c) < 1e-12 for c in chosen)],
                                  labels={e: f"{e:+g}" for e in eps})
            pp = der.get("per_parameter") or {}
            table = W.table(height=130)
            table.setColumnCount(3)
            table.setHorizontalHeaderLabels(["parameter", "method", "stencil"])
            table.horizontalHeader().setStretchLastSection(True)

            def add_row(param, meth, sten):
                r = table.rowCount()
                table.insertRow(r)
                table.setItem(r, 0, QtWidgets.QTableWidgetItem(param))
                box = W.Combo(methods + (["points"] if meth == "points" else []), meth or method.value())
                table.setCellWidget(r, 1, box)
                table.setItem(r, 2, QtWidgets.QTableWidgetItem(sten))
            for k, v in pp.items():
                add_row(k, v.get("method", der["method"]),
                        ", ".join(f"{x:g}" for x in v["stencil"]) if isinstance(v.get("stencil"), list)
                        else str(v.get("stencil", "")))
            add_p = W.Combo(list(cfg.parameters), width=150)
            add_b = W.button("Add override", lambda: add_row(add_p.value(), method.value(),
                                                            ", ".join(f"{x:g}" for x in stencil.value())))

            def do_refit():
                block = {"method": method.value(), "polyfit_order": order.value(),
                         "stencil": "all" if len(stencil.value()) == len(eps) else sorted(stencil.value())}
                per = {}
                for r in range(table.rowCount()):
                    name = (table.item(r, 0).text() if table.item(r, 0) else "").strip()
                    if not name:
                        continue
                    meth = table.cellWidget(r, 1).value()
                    text = table.item(r, 2).text() if table.item(r, 2) else ""
                    vals = [float(x) for x in text.replace(",", " ").split() if x.strip()]
                    if meth != "points":
                        per[name] = {"method": meth or block["method"], **({"stencil": vals} if vals else {})}
                for k, v in pp.items():               # keep overrides the table cannot show (points, precomputed)
                    if v.get("method") in ("points", "precomputed"):
                        per[k] = v
                self.act(lambda: s.update(derivatives={**block, "per_parameter": per}), compute=True, rebuild=True)
            card = self._card("derivatives", "Derivatives", collapsed=False)
            card.add(W.labeled("Derivative method", method), W.labeled("polyfit order", order),
                     W.labeled("Stencil points (relative steps ε)", stencil),
                     W.labeled("Per-parameter overrides", table), W.row(add_p, add_b),
                     W.row(W.button("Refit derivatives", do_refit, kind="primary")))
            self._numerics_widgets = {"method": method, "order": order, "stencil": stencil, "table": table,
                                      "refit": do_refit, "add": add_row}
            items.append(card)
        else:
            items.append(W.hint("Derivatives come with the tables (nothing to fit)."))

        def current(block):
            return cfg.covariance if block == "covariance" else cfg.fisher

        def sel(name, key, options, block="covariance"):
            options = list(options)
            value = current(block).get(key)
            w = W.Combo({str(o): o for o in options}, value if value in options else options[0])
            w.changed.connect(lambda v: self.act(lambda: s.update(**{block: {key: v}}), compute=block == "covariance"))
            return W.labeled(name, w)

        def num(name, key, block, kind=float):
            value = current(block).get(key)
            w = W.NumEdit(value if value is not None else 0, kind=kind, width=110)
            w.committed.connect(lambda v: self.act(lambda: s.update(**{block: {key: v if v else None}}),
                                                   compute=block == "covariance"))
            return W.labeled(name, w)
        overlaps = QtWidgets.QLineEdit(s.overlaps_text())
        overlaps.setPlaceholderText("nested (default), or e.g. SO_lensing & euclid_gc_pess = 0.3; ...")
        overlaps.editingFinished.connect(lambda: overlaps.text() != s.overlaps_text() and self.act(
            lambda: s.set_overlaps(overlaps.text()), compute=True, rebuild=True))
        cov = self._card("covariance", "Covariance", collapsed=True)
        cov.add(sel("source", "source", config_mod.COVARIANCE_SOURCES),
                sel("f_sky rule", "fsky_method", config_mod.FSKY_METHODS),
                W.hint("geom (f_A f_B f_C f_D)^¼ · min of the four · overlap: f_AB f_CD / f_ABCD from the "
                       "footprints' common sky (Saraf+2021) · split: one Fisher per sky region, summed (exact)."),
                W.labeled("footprint overlaps (overlap, split)", overlaps),
                W.hint(f"Sky regions of {s.shown_cases[0]}: {s.footprints_text()}"),
                sel("pair rule", "pair_rule", config_mod.PAIR_RULES),
                sel("inversion", "inversion", ("field",) + config_mod.FISHER_INVERSIONS),
                sel("fallback", "fallback", config_mod.FISHER_INVERSIONS),
                sel("precondition", "precondition", ["auto", True, False]),
                W.row(num("regularization", "regularization", "covariance"),
                      num("digits", "digits", "covariance", int)),
                sel("save the inverses", "cache", ["auto", True, False]),
                num("cache limit (GB)", "cache_max_gb", "covariance"),
                W.label(self.inversion_text(s)))
        fis = self._card("fisher", "Fisher matrix", collapsed=True)
        fis.add(sel("inversion", "inversion", config_mod.FISHER_INVERSIONS, "fisher"),
                sel("precondition", "precondition", ["auto", True, False], "fisher"),
                W.row(num("rcond", "rcond", "fisher"), num("regularization", "regularization", "fisher")),
                num("digits", "digits", "fisher", int),
                W.hint("Conditioning and a stability check: the <b>Diagnostics</b> tab."))
        items += [cov, fis]
        return W.column(*items)

    # ================================================================== actions
    def act(self, change, compute=False, rebuild=False):
        try:
            change()
        except config_mod.ConfigError as e:
            self.notify(str(e), "error")
            return
        except Exception as e:                       # noqa: BLE001
            return self.fail(e)
        self.later(*(("steps", "bar") if rebuild else ()), "changed")

    def set_lmax(self, value):
        s = self.ws.current.session
        hi = self.grid_lmax(s)
        s.lmax_cap = None if value >= hi else int(value)
        self.later("changed")

    def _signature(self, results):
        """What the result tabs show: redrawn only when it changes (the tabs of the setup always are)."""
        ws = self.ws
        cap = ws.current.session.lmax_cap if ws.current is not None and ws.current.session else None
        return json_key([[name, r["color"], r.get("label"), r.get("linestyle"), r["ssc_complete"], list(r["live"]),
                          {p: float(f"{v:.10g}") for p, v in r["sigma_final"].items()}]
                         for name, r in results.items()] + [list(ws.shown_params), cap,
                                                            sorted(map(str, ws.bias_results)),
                                                            sorted(map(str, ws.bias_errors)), ws.plot_style])

    def changed(self):
        self.ws.request()
        results = self.ws.results()
        sig = self._signature(results)
        if sig != getattr(self, "_last_signature", None):
            self._last_signature = sig
            self._stale = set(range(len(self.views)))
        else:
            self._stale |= {k for k, v in enumerate(self.views) if getattr(v, "follows_setup", False)}
        self.redraw(results)
        self.tick(force=True)

    def redraw(self, results=None):
        k = self.tabs.currentIndex()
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
        if {sc.name: ws.status(sc) for sc in ws.scenarios} != self._statuses:
            self.build_bar()
        self._batch = max(self._batch, len(jobs)) if jobs else 0
        if jobs:
            done = self._batch - len(jobs) + sum(j["fraction"] or 0 for j in jobs)
            self.overall.setValue(int(100 * done / self._batch))
            self.overall_label.setText(f"<b>Computing</b> · {self._batch - len(jobs)} of {self._batch} jobs done")
            for k, (lab, bar, r) in enumerate(self.slots):
                if k < len(jobs):
                    j = jobs[k]
                    if not j["running"]:
                        what = "waiting for a free worker"
                    else:
                        what = j.get("stage") or "starting the worker"
                        if j["fraction"] is not None:
                            what += f" · {100 * j['fraction']:.0f}%"
                    lab.setText(f"<b>{j['description']}</b> — {what} · {j['seconds']:.0f} s")
                    if j["fraction"] is None and j["running"]:
                        bar.setRange(0, 0)                    # busy
                    else:
                        bar.setRange(0, 100)
                        bar.setValue(int(100 * j["fraction"]) if j["fraction"] is not None else 0)
                r.setVisible(k < len(jobs))
        self.progress.setVisible(bool(jobs))
        msgs = ws.messages()[-3:] + [f"bias {a} vs {t}: {e}" for (t, a), e in ws.bias_errors.items()][-2:]
        n_todo = sum(1 for sc in ws.scenarios if ws.status(sc) == "not computed" and sc.visible)
        idle = ("✓ Up to date" if ws.scenarios else "") if not n_todo else \
            f"● {n_todo} shown Fisher(s) changed since computed: ✎ edit one and press <b>Compute Fisher</b> again"
        text = ("" if jobs else idle) + "".join(f"<br>⚠ {m}" for m in msgs)
        self.status.setText(text)
        self.status.setVisible(bool(text))


def run(config=None, gridmaker=False, argv=None):
    """Open the window (or only the grid maker) and run until it is closed."""
    import os
    import sys
    from .qt import API, QT6
    if not QT6:
        QtWidgets.QApplication.setAttribute(Qt.ApplicationAttribute.AA_EnableHighDpiScaling, True)
        QtWidgets.QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseHighDpiPixmaps, True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv or sys.argv[:1])
    app.setApplicationName("Bobby")
    app.setStyle("Fusion")
    app.setStyleSheet(W.STYLE)
    if ICON.exists():
        app.setWindowIcon(QtGui.QIcon(str(ICON)))
    os.environ.setdefault("BOBBY_QT_API", API)
    if gridmaker:
        from .gridmaker import GridMakerWindow
        win = GridMakerWindow()
    else:
        win = MainWindow(config)
    win.show()
    return exec_(app)
