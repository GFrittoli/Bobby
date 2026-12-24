"""Scenarios: several forecasts with different settings, overlaid in the plots.

A scenario is an independent copy of every setting (its own config with one
case named after the scenario): data vector, cuts, noise, SSC, priors, fixed
parameters, numerics, even the grid. Or it is a Fisher matrix loaded from a
file (read-only). The ``Workspace`` keeps the list, which one is being edited
(``active``) and which are shown, and gathers their results for the plots,
matching parameters by name.

Export (``export_configs``): scenarios whose settings agree apart from their
case become one config with several cases; the others get a config each.
"""
from __future__ import annotations

import copy
import io
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .. import fisher as fs
from .. import snr as snr_mod
from .session import Session

# The look of the result plots, changed from the window's "Plot style" dialog.
PLOT_STYLE = {
    "legend": True,          # show the legend
    "legend_loc": "best",    # matplotlib location ("best", "upper right", ...)
    "legend_size": 9,        # legend font size
    "legend_cols": 1,        # legend columns
    "legend_title": "",      # title above the legend entries
    "title": "",             # figure title
    "font_size": 10,         # axis labels
    "tick_size": 8,          # tick labels
    "line_width": 1.6,       # curves and contour edges
    "levels": "68+95",       # triangle contours: "68+95" or "68"
    "fill": True,            # fill the contours
    "alpha": 0.45,           # fill opacity of the 68% region (the 95% one is 40% of it)
}

PALETTE = ["#2f6d9e", "#d9822b", "#479b57", "#8559b2", "#c4483e", "#46b1e3", "#b8509a", "#7d7d7d",
           "#a07c1c", "#1f8a8a"]


@dataclass
class Scenario:
    name: str
    color: str
    visible: bool = True
    session: Session | None = None       # computed from a config
    static: dict | None = None           # loaded: {"params", "F", "fiducials", "source", "config"?,
                                         #          "information"?, "snr"?}
    save_to: Path | None = None          # folder its Fisher matrix is saved to once computed
    label: str | None = None             # legend label (the name when None)
    linestyle: str = "-"                 # matplotlib line style of its curves and contour edges

    @property
    def legend(self) -> str:
        return self.label or self.name

    @property
    def editable(self) -> bool:
        return self.session is not None


ROOT = Path(__file__).resolve().parents[2]
SAVED = ROOT / "outputs" / "gui" / "fishers"


class Workspace:
    def __init__(self):
        self.scenarios: list[Scenario] = []
        self.active = 0
        self.shown_params: list[str] = []
        self.wanted: set = set()             # scenarios the user asked to compute (Compute Fisher)
        self.saved: dict = {}                # scenario -> file it was saved to after its last compute
        self.bias_jobs: dict = {}            # (truth, analysis) -> future
        self.bias_results: dict = {}         # (truth, analysis) -> {case: bias result}
        self.bias_errors: dict = {}
        self.draft: Scenario | None = None   # the setup the sidebar edits (not in the list of Fishers)
        self.draft_label = ""                # where the draft came from, e.g. "configs/x.json · case SO_opt"
        self.plot_style = dict(PLOT_STYLE)   # how the result plots look (see PLOT_STYLE)

    # ------------------------------------------------------------------ the draft
    def set_draft(self, source, base_dir=None, case=None, label=None) -> Scenario:
        """The sidebar's setup: one case of a config (physical probes, the config's probes as presets)."""
        from .canonical import canonicalize
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve()
            raw, base_dir = json.loads(path.read_text()), path.parent
            label = label or f"{path.name}"
        else:
            raw = copy.deepcopy(source)
            label = label or raw.get("run_name", "new setup")
        name = case or raw["cases"][0]["name"]
        one = raw if raw.get("_presets") else canonicalize(raw, base_dir, name)
        s = Session(one, base_dir=base_dir)
        s.name = raw.get("run_name", "forecast")
        s.shown_cases = [one["cases"][-1]["name"]]
        self.draft = Scenario(one["cases"][-1]["name"], "#000000", visible=False, session=s)
        self.draft_label = f"{label} · case {name}"
        if not self.shown_params:
            cfg = s.cfg
            self.shown_params = [p for p in cfg.parameters if p not in cfg.fixed][:6]
        return self.draft

    def compute_draft(self, name: str, folder=None) -> Scenario:
        """Compute Fisher: a copy of the draft, named, computed in the background and saved to ``folder``."""
        if self.draft is None:
            raise ValueError("set up a forecast first (step 1)")
        name = self._unique(name.strip() or self.draft.name)
        raw = self.draft.session.to_config()
        raw["cases"][-1]["name"] = name
        s = Session(raw, base_dir=self.draft.session.base_dir)
        s.name, s.shown_cases = self.draft.session.name, [name]
        sc = Scenario(name, self._color(), True, session=s, save_to=Path(folder or SAVED).expanduser())
        self.scenarios.append(sc)
        self.wanted.add(name)
        s.request()
        return sc

    def edit(self, name: str) -> Scenario:
        """Bring a Fisher of the list back into the sidebar (a copy: the Fisher itself is unchanged)."""
        sc = self.by_name(name)
        if sc.session is not None:
            raw = copy.deepcopy(sc.session.raw)
            base = sc.session.base_dir
        elif sc.static and sc.static.get("config"):
            raw, base = copy.deepcopy(sc.static["config"]), sc.static.get("base_dir") or ROOT / "configs"
        else:
            raise ValueError(f"{name} is a matrix without its settings: it can be plotted, not edited")
        d = self.set_draft(raw, base, raw["cases"][-1]["name"])
        self.draft_label = f"copy of {name} (computing it again makes a new Fisher)"
        return d

    def _session_for(self, sc):
        """A session with the settings of a Fisher: its own, or one rebuilt from the config saved with it."""
        if sc.session is not None:
            return sc.session
        cfg = (sc.static or {}).get("config")
        if not cfg:
            return None
        s = Session(cfg, base_dir=sc.static.get("base_dir") or ROOT / "configs")
        s.shown_cases = [cfg["cases"][-1]["name"]]
        return s

    def can_bias(self, sc) -> bool:
        return sc.session is not None or bool((sc.static or {}).get("config"))

    def by_name(self, name):
        return self.scenarios[[x.name for x in self.scenarios].index(name)]

    def remove_named(self, name):
        self.scenarios = [x for x in self.scenarios if x.name != name]
        self.wanted.discard(name)

    # ------------------------------------------------------------------ building
    def _color(self):
        used = {s.color for s in self.scenarios}
        return next((c for c in PALETTE if c not in used), PALETTE[len(self.scenarios) % len(PALETTE)])

    def _unique(self, name):
        names = {s.name for s in self.scenarios}
        if name not in names:
            return name
        k = 2
        while f"{name} ({k})" in names:
            k += 1
        return f"{name} ({k})"

    def add_config(self, source, base_dir=None, cases=None, visible=None) -> list[Scenario]:
        """One scenario per case of a config (or of ``cases``)."""
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve()
            raw, base_dir, stem = json.loads(path.read_text()), path.parent, path.stem
        else:
            raw, stem = copy.deepcopy(source), source.get("run_name", "forecast")
        added = []
        from .canonical import canonicalize
        for case in raw["cases"]:
            if cases is not None and case["name"] not in cases:
                continue
            name = self._unique(case["name"])
            one = canonicalize(raw, base_dir, case["name"])      # physical probes, the config's as presets
            one["cases"][0]["name"] = name
            s = Session(one, base_dir=base_dir)
            s.name = stem
            s.shown_cases = [name]
            sc = Scenario(name, self._color(), True if visible is None else visible, session=s)
            self.scenarios.append(sc)
            added.append(sc)
        if added and not self.shown_params:
            cfg = added[0].session.cfg
            self.shown_params = [p for p in cfg.parameters if p not in cfg.fixed][:6]
        return added

    def duplicate(self, index=None) -> Scenario:
        src = self.scenarios[self.active if index is None else index]
        name = self._unique(src.name + " copy")
        if src.static is not None:
            sc = Scenario(name, self._color(), static=copy.deepcopy(src.static))
        else:
            raw = copy.deepcopy(src.session.raw)
            raw["cases"][-1]["name"] = name
            s = Session(raw, base_dir=src.session.base_dir)
            s.name, s.lmax_cap, s.shown_cases = src.session.name, src.session.lmax_cap, [name]
            sc = Scenario(name, self._color(), session=s)
        self.scenarios.append(sc)
        self.active = len(self.scenarios) - 1
        return sc

    def remove(self, index=None):
        i = self.active if index is None else index
        if len(self.scenarios) > 1:
            self.scenarios.pop(i)
            self.active = min(self.active, len(self.scenarios) - 1)

    def rename(self, new, index=None):
        sc = self.scenarios[self.active if index is None else index]
        new = self._unique(new.strip()) if new.strip() and new.strip() != sc.name else sc.name
        if sc.session is not None and new != sc.name:
            cases = copy.deepcopy(sc.session.raw["cases"])
            cases[-1]["name"] = new
            sc.session.update(cases=cases)
            sc.session.shown_cases = [new]
        sc.name = new

    def load_fisher(self, data: bytes | str | Path, name: str, fiducials: dict | None = None) -> Scenario:
        """A read-only scenario from a saved Fisher matrix (.npz of Bobby, or the .npy dict of the
        "cmbx" export format): Fish_tot (+ Fish_prior) when present, else
        Fish_Gauss / fisher / Fisher; parameters from 'params'."""
        src = io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else str(data)
        obj = np.load(src, allow_pickle=True)
        if isinstance(obj, np.lib.npyio.NpzFile):            # Bobby fishers/<case>.npz
            d = {k: obj[k] for k in obj.files}
        elif isinstance(obj, np.ndarray) and obj.dtype == object and obj.shape == ():
            d = obj.item()                                   # stage-B *_with_SSC.npy (a pickled dict)
        else:
            raise ValueError("expected a .npz of Bobby or a pickled dict (.npy) with params and a Fisher matrix")
        params = [str(p) for p in d["params"]]
        F = None
        for k in ("Fish_tot", "Fish_Gauss", "fisher", "Fisher", "F"):
            if k in d:
                F = np.asarray(d[k], float)
                break
        if F is None:
            raise ValueError("no Fisher matrix in the file (Fish_tot, Fish_Gauss, fisher, Fisher)")
        if "Fish_prior" in d and np.shape(d["Fish_prior"]) == F.shape:
            F = F + np.asarray(d["Fish_prior"], float)
        # ℓ dependence, when the file has it: cumulative Gaussian Cl Fisher (+ SN + priors, which do
        # not depend on ℓ: the curves of the Information tab), and the S/N of the spectra
        information = (None, None)
        if "info_ells" in d and "info_cumulative" in d and np.shape(d["info_cumulative"])[1:] == F.shape:
            const = np.zeros_like(F)
            for k in ("Fish_sn", "Fish_prior"):
                if k in d and np.shape(d[k]) == F.shape:
                    const = const + np.asarray(d[k], float)
            information = (np.asarray(d["info_ells"]), np.asarray(d["info_cumulative"], float) + const)
        fid = {}
        if "fiducials" in d and len(d["fiducials"]) == len(params):
            fid = dict(zip(params, map(float, d["fiducials"])))
        elif not isinstance(data, (bytes, bytearray)):
            fid = _sidecar_fiducials(Path(data), params)
        fid = {**(fiducials or {}), **fid}
        config = None
        if "config" in d:
            try:
                config = json.loads(str(d["config"]))
            except (ValueError, TypeError):
                config = None
        base = str(d["base_dir"]) if "base_dir" in d else str(ROOT / "configs")
        style = {}
        if "plot_style" in d:                       # the look it had when it was saved
            try:
                style = json.loads(str(d["plot_style"]))
            except (ValueError, TypeError):
                style = {}
        sc = Scenario(self._unique(name), style.get("color") or self._color(),
                      static={"params": params, "F": 0.5 * (F + F.T), "fiducials": fid, "source": name,
                              "config": config, "base_dir": base, "information": information,
                              "snr": snr_mod.from_arrays(d)},
                      label=style.get("label"), linestyle=style.get("linestyle", "-"))
        self.scenarios.append(sc)
        return sc

    def restyle(self, name, label=None, color=None, linestyle=None) -> Scenario:
        """Legend label, colour and line style of a Fisher; kept in its saved file when Bobby saved it."""
        sc = self.by_name(name)
        if label is not None:
            sc.label = label.strip() or None
        if color:
            sc.color = color
        if linestyle:
            sc.linestyle = linestyle
        path = self.saved.get(name)
        if path is not None and Path(path).exists():
            with np.load(path, allow_pickle=False) as d:
                arrays = {k: d[k] for k in d.files}
            arrays["plot_style"] = np.asarray(json.dumps(self._style_of(sc)))
            np.savez(path, **arrays)
        return sc

    @staticmethod
    def _style_of(sc) -> dict:
        return {"label": sc.label, "color": sc.color, "linestyle": sc.linestyle}

    # ------------------------------------------------------------------ state
    @property
    def current(self) -> Scenario:
        """The setup being edited (the draft); before there is one, the active Fisher."""
        return self.draft if self.draft is not None else self.scenarios[self.active]

    def visible(self) -> list[Scenario]:
        return [s for s in self.scenarios if s.visible]

    def request(self):
        """Keep the computations the user asked for going (follow-on jobs after the derivatives)."""
        for s in self.scenarios:
            if s.session is not None and s.name in self.wanted:
                s.session.request()

    def compute(self, names=None):
        """Compute Fisher: the scenarios named (default: the active one)."""
        for n in (names or [self.current.name]):
            sc = self.scenarios[[x.name for x in self.scenarios].index(n)]
            if sc.session is not None:
                self.wanted.add(n)
                self.saved.pop(n, None)
                sc.session.request()

    def status(self, sc) -> str:
        """'loaded', 'computed', 'computing' or 'not computed' (settings changed since)."""
        if sc.session is None:
            return "loaded"
        if sc.session.jobs:
            return "computing"
        r = sc.session.results().get(sc.name)
        return "computed" if r is not None and r["ssc_complete"] else "not computed"

    def save_finished(self) -> list[Path]:
        """Save the Fisher matrix of every asked-for scenario that has finished; returns the files."""
        out = []
        for sc in self.scenarios:
            if sc.name in self.wanted and self.status(sc) == "computed":
                self.wanted.discard(sc.name)
                self.saved[sc.name] = self.save_fisher(sc, sc.save_to or SAVED)
                out.append(self.saved[sc.name])
        return out

    def fisher_arrays(self, sc) -> dict:
        """The Bobby fishers/<case>.npz layout for a computed scenario (prior-free, prior apart)."""
        from ..forecast import per_ell_arrays
        r = sc.session.results()[sc.name]
        cfg = sc.session.cfg
        return dict(params=np.asarray(r["params"]), fiducials=np.asarray([cfg.fiducials[p] for p in r["params"]]),
                    Fish_Gauss=r["Fish_Gauss"], dFish_SSC=r["dFish_SSC"], Fish_tot=r["Fish_tot"],
                    Fish_prior=r["Fish_prior"], fixed=np.asarray(cfg.fixed, dtype=str),
                    **per_ell_arrays(r["information"], r.get("snr"), r["Fish_sn"]),
                    config=np.asarray(json.dumps(sc.session.to_config(), default=str)),
                    base_dir=np.asarray(str(sc.session.base_dir)),
                    plot_style=np.asarray(json.dumps(self._style_of(sc))))

    def save_fisher(self, sc, folder=SAVED) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{sc.name}.npz"
        np.savez(path, **self.fisher_arrays(sc))
        return path

    @staticmethod
    def saved_files(folder=SAVED) -> list[Path]:
        """Fisher files (.npz, .npy; links too) in a folder and its subfolders: the newest first in the
        folder itself, then the subfolders by name. Folders whose name starts with "_" are skipped."""
        folder = Path(folder)
        if not folder.exists():
            return []
        found = [p for ext in ("*.npz", "*.npy") for p in folder.rglob(ext)
                 if p.is_file() and not any(part.startswith("_") for part in p.relative_to(folder).parts[:-1])]
        top = sorted((p for p in found if p.parent == folder), key=lambda p: -p.stat().st_mtime)
        return top + sorted((p for p in found if p.parent != folder), key=lambda p: p.relative_to(folder).as_posix().lower())

    # ------------------------------------------------------------------ bias
    def bias(self, truth: str, analysis: str):
        """Compute bias: the analysis scenario fitted to data from the truth scenario's model (its
        fiducial spectra), with the analysis scenario's data vector and covariance, both metrics."""
        from .session import _pool, _w_bias, _PROGRESS
        Ts, As = self._session_for(self.by_name(truth)), self._session_for(self.by_name(analysis))
        if Ts is None or As is None:
            raise ValueError("the bias needs the settings of both Fishers (computed here, or saved by Bobby "
                             "with their config): the truth's spectra come from its grid")

        class _S:                                   # the two sides, as the code below expects them
            def __init__(self, session):
                self.session = session
        T, A = _S(Ts), _S(As)
        th = T.session.cfg.theory
        if "cl_grid" in th:
            truth_spec = {"method": "grid", "path": str(T.session.cfg.resolve(th["cl_grid"]["path"])),
                          "lensing": th["cl_grid"].get("lensing", "potential")}
        else:
            t = dict(th["cl_tables"])
            for k in ("file", "cl_file", "derivatives_file", "ells_file", "covariance_file"):
                if t.get(k):
                    t[k] = str(T.session.cfg.resolve(t[k]))
            truth_spec = {"method": "tables", **t}
        raw = A.session.to_config()
        raw["bias"] = {"enabled": True, "truth": truth_spec, "metrics": ["truth", "analysis"],
                       "covariance_from": "truth", "include_ssc": bool(A.session.cfg.ssc.get("enabled")),
                       "include_priors": True}
        key = f"bias:{truth}:{analysis}"
        pool = _pool()
        from . import session as sm
        fut = pool.submit(_w_bias, raw, str(A.session.base_dir), sm._PROGRESS, key)
        self.bias_jobs[(truth, analysis)] = (fut, key, __import__("time").time())

        def done(f, k=(truth, analysis)):
            self.bias_jobs.pop(k, None)
            self._bias_done = True
            if f.exception() is None:
                self.bias_results[k] = f.result()
            else:
                self.bias_errors[k] = f"{type(f.exception()).__name__}: {f.exception()}"
        fut.add_done_callback(done)

    def busy(self) -> list[dict]:
        import time as _t
        from . import session as sm
        out = []
        for (t, a), (fut, key, t0) in list(self.bias_jobs.items()):
            out.append({"description": f"bias of {a} (truth: {t})", "seconds": _t.time() - t0,
                        "running": fut.running(), **sm.progress_of(key)})
        for s in self.scenarios:
            if s.session is not None:
                out += [{**j, "description": f"{s.name}: {j['description']}"} for j in s.session.busy()]
        return out

    def poll(self) -> bool:
        return any([s.session.poll() for s in self.scenarios if s.session is not None])

    def ready(self) -> bool:
        """True when nothing the user asked for is still missing."""
        return all(s.session._ready() for s in self.scenarios if s.session is not None and s.name in self.wanted)

    def messages(self) -> list[str]:
        return [m for s in self.scenarios if s.session is not None for m in s.session.messages]

    def all_parameters(self) -> list[str]:
        out = []
        for s in ([self.draft] if self.draft is not None else []) + self.scenarios:
            for p in (s.session.cfg.all_parameters if s.session else s.static["params"]):
                if p not in out:
                    out.append(p)
        return out

    def fiducials(self) -> dict:
        """Fiducial of every parameter of the draft and the Fishers (0 for one that has none)."""
        out = {}
        for s in ([self.draft] if self.draft is not None else []) + self.scenarios:
            out.update(s.static["fiducials"] if s.static else s.session.cfg.fiducials)
        for s in self.scenarios:
            for p in (s.static["params"] if s.static else []):
                out.setdefault(p, 0.0)
        return out

    def results(self) -> dict:
        """{scenario name: result} of the visible scenarios with results, in the layout of
        Forecast.errors plus 'fiducials', 'color' and 'scenario'."""
        out = {}
        for s in self.visible():
            if s.session is not None:
                r = s.session.results().get(s.name)
                if r is None:
                    continue
                r = {**r, "fiducials": s.session.cfg.fiducials}
            else:
                r = _static_result(s.static)
            r.update(color=s.color, scenario=s.name, label=s.legend, linestyle=s.linestyle)
            out[s.name] = r
        return out

    # ------------------------------------------------------------------ export
    def export_configs(self) -> dict:
        """{file name: config dict}: one config per group of scenarios with the same settings."""
        groups = []
        for s in self.scenarios:
            if s.session is None:
                continue
            raw = s.session.to_config()
            key = json.dumps({k: v for k, v in raw.items() if k not in ("cases", "run_name")}, sort_keys=True,
                             default=str)
            for g in groups:
                if g[0] == key:
                    g[1].append(raw)
                    break
            else:
                groups.append((key, [raw]))
        out = {}
        for k, (_, raws) in enumerate(groups):
            merged = copy.deepcopy(raws[0])
            names = set()
            merged["cases"] = []
            for r in raws:
                for c in r["cases"]:
                    if c["name"] not in names:
                        merged["cases"].append(c)
                        names.add(c["name"])
            stem = raws[0].get("run_name", "forecast") + (f"_{k + 1}" if len(groups) > 1 else "")
            merged["run_name"] = stem
            out[f"{stem}.json"] = merged
        return out


def _sidecar_fiducials(path: Path, params) -> dict:
    """Fiducials of a Fisher file that has none, from a fiducials.json in its folder (the folder of
    the link, for a link): {file stem: {parameter: value}} or {parameter: value}."""
    side = path.parent / "fiducials.json"
    if not side.exists():
        return {}
    try:
        table = json.loads(side.read_text())
    except (OSError, ValueError):
        return {}
    table = table.get(path.stem, table) if isinstance(table, dict) else {}
    return {p: float(table[p]) for p in params if isinstance(table.get(p), (int, float))}


def _static_result(st) -> dict:
    params, F, fid = st["params"], st["F"], st["fiducials"]
    live = [p for p, d in zip(params, np.diag(F)) if d > 0]
    idx = [params.index(p) for p in live]
    sig = dict(zip(live, fs.marginalised_errors(F[np.ix_(idx, idx)]))) if idx else {}
    z = np.zeros_like(F)
    return dict(params=params, live=live, unconstrained=[], Fish_Gauss=F, dFish_SSC=z, Fish_tot=F, Fish_prior=z,
                Fish_cl=F, Fish_sn=z, sigma_gauss=sig, sigma_tot=sig, sigma_final=sig,
                information=st.get("information") or (None, None), snr=st.get("snr"),
                ssc_complete=True, fiducials={p: fid.get(p, 0.0) for p in params}, static=True)
