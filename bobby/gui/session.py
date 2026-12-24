"""The GUI engine: no widgets here, so it can be used and tested without a browser.

A ``Session`` holds one user's forecast: the Bobby configuration (``raw``,
always a valid config dict) plus a few view settings (the ℓ_max slider, which
cases and parameters are shown). What it computes is split by cost:

* **everything at the level of a Fisher matrix** (fixed parameters, priors,
  Gaussian vs SSC, the F^-1 options, an ℓ_max cap within the computed range) is
  recomputed on the spot by ``results()``, in milliseconds;
* **the Fisher matrices of a case** (Gaussian, cumulative in ℓ, and the SSC
  correction) are computed in a pool of worker *processes* (true parallelism:
  the interface stays responsive), keyed by a hash of the config blocks they
  depend on. They are kept in memory for every session of the process and
  saved to ``<output_dir>/gui_cache/<key>.npz``, so reopening a forecast, or
  setting something back, finds them at once;
* the expensive inversions of the covariance are also saved by Bobby
  itself (``covariance.cache``, see bobby/covariance.py);
* the derivatives are prepared once per grid by a first job (fitted from the
  grid and saved the first time, read back afterwards).

Each running job reports its progress (fraction of the multipole loop done)
through ``busy()``. ``to_config()`` returns the configuration the current
view corresponds to: running it with ``run_forecast.py`` gives the same numbers.
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
import os
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .. import config as config_mod
from .. import fisher as fs
from .. import priors as priors_mod

_LOCK = threading.Lock()
_CASES: dict = {}            # key -> case result (Gaussian dict, or dF array for SSC)
_MAIN_THEORY: dict = {}      # theory key -> theory, in the GUI process (spectra/derivative plots)
_THEORY_READY: set = set()     # theory keys whose derivatives are saved
_POOL = None
_PROGRESS = None             # Manager dict: key -> {"f": fraction done or None, "stage": what it is doing}


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def workers() -> int:
    return int(os.environ.get("BOBBY_GUI_WORKERS", max(1, min(4, (os.cpu_count() or 2) // 2))))


def _pool():
    global _POOL, _PROGRESS
    with _LOCK:
        if _POOL is None:
            for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
                os.environ.setdefault(var, "2")      # inherited by the workers: no thread oversubscription
            ctx = mp.get_context("spawn")
            _PROGRESS = ctx.Manager().dict()
            _POOL = ProcessPoolExecutor(workers(), mp_context=ctx)
    return _POOL


# ---------------------------------------------------------------------- worker side
_W_THEORY: dict = {}
_W_RESPONSES: dict = {}


class _Reporter:
    """What a worker is doing, written to the shared progress dict: a stage text and the fraction done.

    ``stage(text)`` starts a stage (fraction unknown); the loops of Bobby then call the
    reporter: the derivative fit per parameter (done, total, name), the covariance and SSC
    loops per multipole (ell, ell_last). Written only when the shown fraction changes.
    """

    def __init__(self, progress, key):
        self.progress, self.key = progress, key
        self.text, self.last = "", None

    def _write(self, f, text):
        try:
            self.progress[self.key] = {"f": f, "stage": text}
        except Exception:                        # noqa: BLE001  (the GUI went away)
            pass

    def stage(self, text):
        self.text, self.last = text, None
        self._write(None, text)

    def __call__(self, done, total, what=None):
        f = round(done / max(total, 1), 2)
        if f == self.last:
            return
        self.last = f
        if what is not None:                     # derivative fit, per parameter
            self._write(f, f"fitting dC/dθ of {what} ({done + 1} of {total} parameters)")
        else:                                    # a loop over multipoles
            self._write(f, f"{self.text}: ℓ = {done} of {total}")


def _w_forecast(raw, base_dir, theory_key, progress, key):
    """Forecast for a job, with the theory and SSC responses kept per worker process."""
    import contextlib
    import io

    from .. import covariance
    from .. import derivatives as dv
    from .. import ssc as ssc_mod
    from ..forecast import Forecast
    cfg = config_mod.load_config(raw, None, base_dir)
    rep = _Reporter(progress, key)
    covariance.PROGRESS = rep                  # per multipole of every case loop
    dv.PROGRESS = rep                          # per parameter of a derivative fit
    ssc_mod.STAGE = rep.stage                  # S matrix, responses, Spaceborne
    if theory_key not in _W_THEORY:
        rep.stage("reading the grid: fiducial spectra and saved derivatives")
        _W_THEORY[theory_key] = Forecast(cfg, progress=False).derivatives()
    fc = Forecast(cfg, progress=False)
    fc.theory = _W_THEORY[theory_key]
    if cfg.ssc.get("enabled"):
        rkey = _hash({k: v for k, v in cfg.ssc.items() if k != "enabled"})
        if rkey not in _W_RESPONSES:
            rep.stage("loading the SSC responses")
            with contextlib.redirect_stdout(io.StringIO()):
                _W_RESPONSES[rkey] = ({} if cfg.ssc.get("s_method") == "spaceborne_full"
                                      else ssc_mod.load_responses(cfg))
        fc._responses = _W_RESPONSES[rkey]
    fc._reporter = rep
    return cfg, fc


def _w_theory(raw, base_dir, theory_key, progress, key):
    _w_forecast(raw, base_dir, theory_key, progress, key)
    return True


def _w_gauss(raw, base_dir, theory_key, case_name, progress, key, path):
    import contextlib
    import io
    cfg, fc = _w_forecast(raw, base_dir, theory_key, progress, key)
    fc._reporter.stage("inverting the covariance and summing the Fisher matrix")
    with contextlib.redirect_stdout(io.StringIO()):
        fc.fisher([case_name], per_ell=True, snr=True)
    g = fc.gauss[case_name]
    n = g["Fish_cl"].shape[0]
    ells, cum = g["information"] if g["information"] is not None else (np.zeros(0, int), np.zeros((0, n, n)))
    out = {"ells": np.asarray(ells), "cumulative": np.asarray(cum), "F_cl": g["Fish_cl"], "F_sn": g["Fish_sn"],
           "inversion": str(g["inversion"]), **(g.get("snr") or {})}
    _save(path, out)
    return out


def _w_ssc(raw, base_dir, theory_key, case_name, cap, progress, key, path):
    import contextlib
    import io
    cfg, fc = _w_forecast(raw, base_dir, theory_key, progress, key)
    case = cfg.case(case_name)
    if cap is not None:
        lo, hi = case.ell_cap or [0, 10 ** 9]
        case.ell_cap = [lo, min(hi, cap)]
    n = len(cfg.all_parameters)
    fc.gauss[case_name] = {"Fish_cl": np.zeros((n, n))}   # ssc() only uses it to report F_tot
    fc._reporter.stage("super-sample covariance")
    with contextlib.redirect_stdout(io.StringIO()):
        fc.ssc([case_name])
    dF = fc.ssc_terms[case_name]
    _save(path, {"dF": dF})
    return dF


def _w_bias(raw, base_dir, progress, key):
    """Fisher bias of the config's case against the truth of its bias block (both metrics)."""
    import contextlib
    import io

    from .. import covariance
    from .. import derivatives as dv
    from ..forecast import Forecast
    rep = _Reporter(progress, key)
    covariance.PROGRESS = rep
    dv.PROGRESS = rep
    rep.stage("truth spectra, analysis derivatives and covariance")
    cfg = config_mod.load_config(raw, None, base_dir)
    fc = Forecast(cfg, progress=False)
    with contextlib.redirect_stdout(io.StringIO()):
        res = fc.bias(save=False)
    out = {}
    for name, r in res.items():
        out[name] = {k: v for k, v in r.items() if k not in ("case",)}
    return out


def progress_of(key) -> dict:
    """{"fraction": done or None, "stage": what the worker is doing} of a submitted job."""
    try:
        v = _PROGRESS.get(key) if _PROGRESS is not None else None
    except Exception:                            # noqa: BLE001
        v = None
    if isinstance(v, dict):
        return {"fraction": v.get("f"), "stage": v.get("stage", "")}
    return {"fraction": v, "stage": ""}


def _save(path, arrays):
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(path)
    except OSError:
        pass                                     # read-only output folder: keep it in memory only


def _load(path):
    with np.load(path) as d:
        if "dF" in d.files:
            return np.asarray(d["dF"])
        return {k: (str(d[k]) if k == "inversion" else np.asarray(d[k])) for k in d.files}


def _snr_of(g):
    """The S/N arrays of a cached Gaussian result (None for results cached before they existed)."""
    from .. import snr as snr_mod
    return snr_mod.from_arrays(g)


# ---------------------------------------------------------------------- the session
class Session:
    """One user's forecast in the GUI."""

    def __init__(self, source, base_dir=None, output_dir=None):
        if isinstance(source, (str, Path)):
            path = Path(source).expanduser().resolve()
            self.raw = json.loads(path.read_text())
            self.base_dir = path.parent
            self.name = path.stem
        else:
            self.raw = copy.deepcopy(source)
            self.base_dir = Path(base_dir or Path.cwd()).resolve()
            self.name = self.raw.get("run_name", "forecast")
        if output_dir is not None:
            self.raw["output_dir"] = str(output_dir)
        self.lmax_cap = None                      # None = the full range of every case
        self.jobs: dict = {}                      # key -> (future, description, t0)
        self.messages: list[str] = []
        self._done_since_poll = False
        self.cfg = self._load()
        self.shown_cases = [c.name for c in self.cfg.cases]
        self.shown_params = [p for p in self.cfg.parameters if p not in self.cfg.fixed][:6]

    # ------------------------------------------------------------------ configuration
    def _load(self, raw=None):
        return config_mod.load_config(raw if raw is not None else self.raw, None, self.base_dir)

    def _load_reconciled(self, new):
        """Load ``new``; when a change adds or removes nuisance parameters (e.g. shear bias on/off), keep
        model.fisher_order and model.fixed in step: kept names stay in order, new ones go at the end."""
        model = new.get("model", {})
        if not model.get("fisher_order"):
            return self._load(new)
        free = copy.deepcopy(new)
        free["model"].pop("fisher_order")
        free["model"]["fixed"] = []
        names = self._load(free).all_parameters
        order = [p for p in model["fisher_order"] if p in names]
        model["fisher_order"] = order + [p for p in names if p not in order]
        model["fixed"] = [p for p in model.get("fixed", []) if p in names]
        return self._load(new)

    def update(self, **blocks):
        """Merge changes into the configuration (validated; a ConfigError leaves it unchanged)."""
        new = config_mod.merge(self.raw, blocks)
        cfg = self._load_reconciled(new)
        self.raw, self.cfg = new, cfg
        names = [x.name for x in cfg.cases]
        self.shown_cases = [c for c in self.shown_cases if c in names] or names
        return self

    def replace(self, **blocks):
        """Replace whole top-level blocks (no merging: keys absent from the new block are gone)."""
        new = copy.deepcopy(self.raw)
        for k, v in blocks.items():
            new[k] = copy.deepcopy(v)
        cfg = self._load_reconciled(new)
        self.raw, self.cfg = new, cfg
        return self

    def set_probe(self, name, **fields):
        """Replace fields of one probe (e.g. noise={...}, ell={...}) without merging them. While the
        shown case uses a set of scale cuts, a new ell block goes into that set (``scale_cuts``)."""
        fields = copy.deepcopy(fields)
        blocks = {}
        cuts = self.case_cuts()
        if "ell" in fields and cuts:
            sets = copy.deepcopy(self.raw.get("scale_cuts", {}))
            sets.setdefault(cuts, {})[name] = fields.pop("ell")
            blocks["scale_cuts"] = sets
        if fields:
            probes = copy.deepcopy(self.raw["probes"])
            probes[name].update(fields)
            blocks["probes"] = probes
        return self.replace(**blocks) if blocks else self

    # ------------------------------------------------------------------ scale-cut sets
    def _case_name(self, case=None):
        return case or (self.shown_cases[0] if len(self.shown_cases) == 1 else None)

    def case_cuts(self, case=None):
        """The set of scale cuts the (shown) case uses, or None (the probes' own ell blocks)."""
        name = self._case_name(case)
        return self.cfg.case(name).cuts if name else None

    def effective_probe(self, name, case=None):
        """The probe as the (shown) case uses it: with the ell block of its scale-cut set."""
        c = self._case_name(case)
        return self.cfg.case_probe(self.cfg.case(c), name) if c else self.cfg.probes[name]

    def use_cuts(self, set_name, case=None):
        """Let the case use a set of scale cuts (None: the probes' own ell blocks)."""
        c = self._case_name(case)
        cases = copy.deepcopy(self.raw["cases"])
        for x in cases:
            if x["name"] == c:
                if set_name:
                    x["cuts"] = set_name
                else:
                    x.pop("cuts", None)
        return self.replace(cases=cases)

    def save_cuts(self, set_name, case=None):
        """A new set of scale cuts from the ell blocks the case uses now, and use it."""
        set_name = set_name.strip()
        if not set_name or set_name.startswith("_"):
            raise config_mod.ConfigError("give the set of scale cuts a name")
        c = self.cfg.case(self._case_name(case))
        sets = copy.deepcopy(self.raw.get("scale_cuts", {}))
        sets[set_name] = {p: copy.deepcopy(self.cfg.case_probe(c, p).spec["ell"])
                          for p in c.probes if self.cfg.probes[p].is_cl}
        cases = copy.deepcopy(self.raw["cases"])
        for x in cases:
            if x["name"] == c.name:
                x["cuts"] = set_name
        return self.replace(scale_cuts=sets, cases=cases)

    def delete_cuts(self, set_name):
        """Remove a set of scale cuts (cases that used it go back to the probes' ell blocks)."""
        sets = {k: v for k, v in self.raw.get("scale_cuts", {}).items() if k != set_name}
        cases = copy.deepcopy(self.raw["cases"])
        for x in cases:
            if x.get("cuts") == set_name:
                x.pop("cuts")
        return self.replace(scale_cuts=sets, cases=cases)

    def set_overlaps(self, text):
        """Footprint overlaps from "a & b = 0.3; c & d = 0.2" (empty: nested footprints)."""
        overlaps = {}
        for item in filter(None, (x.strip() for x in text.replace("\n", ";").split(";"))):
            if "=" not in item:
                raise config_mod.ConfigError(f"footprint overlaps: {item!r} should read 'a & b = 0.3'")
            key, value = item.rsplit("=", 1)
            try:
                overlaps[" & ".join(x.strip() for x in key.split("&"))] = float(value)
            except ValueError:
                raise config_mod.ConfigError(f"footprint overlaps: {value.strip()!r} is not a number") from None
        cov = {k: v for k, v in self.raw.get("covariance", {}).items() if k != "fsky_overlap"}
        return self.replace(covariance={**cov, **({"fsky_overlap": overlaps} if overlaps else {})})

    def overlaps_text(self):
        return "; ".join(f"{k} = {v:g}" for k, v in (self.cfg.covariance.get("fsky_overlap") or {}).items())

    def footprints_text(self, case=None):
        """The sky regions of a case's footprints, e.g. 'all fields 0.36 · planck_lensing only 0.34'."""
        from ..covariance import case_footprints
        cfg = self.cfg
        fields = cfg.case_fields(cfg.case(case or self.shown_cases[0]))
        if not fields:
            return ""
        fp = case_footprints(cfg, fields)
        parts = [("all footprints" if len(names) == len(fp.names) else " + ".join(names) + " only") + f" {a:.3g}"
                 for _, a, names in fp.regions]
        return " · ".join(parts)

    def set_fixed(self, names):
        model = {**self.raw["model"], "fixed": [p for p in self.cfg.all_parameters if p in set(names)]}
        return self.update(model=model)

    def set_prior(self, name, enabled=None, sigma=None):
        plist = copy.deepcopy(self.raw.get("priors", {}).get("list", []))
        for p in plist:
            if p.get("name") == name:
                if enabled is not None:
                    p["enabled"] = bool(enabled)
                if sigma is not None:
                    p["sigma"] = float(sigma)
        return self.update(priors={**self.raw.get("priors", {}), "list": plist})

    def set_ssc(self, on: bool):
        return self.update(ssc={**self.raw.get("ssc", {}), "enabled": bool(on)})

    def to_config(self) -> dict:
        """The configuration of the current view (the ℓ_max cap as each case's ell_cap)."""
        out = copy.deepcopy(self.raw)
        if self.lmax_cap is not None:
            for c in out["cases"]:
                lo, hi = c.get("ell_cap") or [0, 10 ** 9]
                c["ell_cap"] = [int(lo), int(min(hi, self.lmax_cap))]
        return out

    # ------------------------------------------------------------------ cache keys
    def _theory_key(self, cfg=None):
        cfg = cfg or self.cfg
        return _hash({"theory": cfg.theory, "derivatives": cfg.derivatives, "params": cfg.all_parameters,
                      "fiducials": cfg.fiducials, "fields": cfg.all_fields, "out": str(cfg.output_dir),
                      "base": str(self.base_dir)})

    def _case_key(self, case, cfg=None):
        cfg = cfg or self.cfg
        probes = sorted(case.probes)
        return _hash({"theory": self._theory_key(cfg), "case": case.__dict__,
                      "probes": {p: cfg.raw["probes"][p] for p in probes},
                      "cuts": cfg.scale_cuts.get(case.cuts) if case.cuts else None,
                      "cov": {k: v for k, v in cfg.covariance.items() if k not in ("cache", "cache_max_gb")}})

    def _ssc_key(self, case, cfg=None, cap=None):
        cfg = cfg or self.cfg
        ssc = {k: v for k, v in cfg.ssc.items() if k != "enabled"}
        return _hash({"case": self._case_key(case, cfg), "ssc": ssc, "cap": cap})

    def theory(self):
        """Spectra and derivative cube in this process (for plots of spectra and derivatives):
        read from the saved derivatives, kept per grid for every session."""
        key = self._theory_key()
        with _LOCK:
            if key in _MAIN_THEORY:
                return _MAIN_THEORY[key]
        from ..forecast import Forecast
        th = Forecast(self.cfg, progress=False).derivatives()
        with _LOCK:
            _MAIN_THEORY.setdefault(key, th)
        return _MAIN_THEORY[key]

    def _cache_path(self, key, cfg=None):
        return (cfg or self.cfg).output_dir / "gui_cache" / f"{key}.npz"

    def _cached(self, key, cfg=None):
        """The result of a key, from memory or from the saved file (then kept in memory)."""
        with _LOCK:
            if key in _CASES:
                return _CASES[key]
        path = self._cache_path(key, cfg)
        if path.exists():
            try:
                value = _load(path)
            except Exception:                    # noqa: BLE001  (a damaged file: recompute)
                return None
            with _LOCK:
                _CASES[key] = value
            return value
        return None

    # ------------------------------------------------------------------ jobs
    def _submit(self, key, description, fn, *args):
        with _LOCK:
            if key in _CASES or key in self.jobs:
                return
        if self._cached(key) is not None:
            with _LOCK:
                self._done_since_poll = True
            return
        fut = _pool().submit(fn, *args, _PROGRESS, key, *([str(self._cache_path(key))] if fn is not _w_theory else []))
        with _LOCK:
            self.jobs[key] = (fut, description, time.time())

        def done(f, key=key):
            ok = f.exception() is None
            with _LOCK:
                self.jobs.pop(key, None)
                self._done_since_poll = True
                if ok and fn is not _w_theory:
                    _CASES[key] = f.result()
                elif ok:
                    _THEORY_READY.add(key.removeprefix("theory:"))
                else:
                    self.messages.append(f"{description} failed: {type(f.exception()).__name__}: {f.exception()}")
            try:
                _PROGRESS.pop(key, None)
            except Exception:                    # noqa: BLE001
                pass
            # nothing is submitted from here (this runs in the pool's management thread): the next
            # request() -- the GUI calls it on every tick that follows a finished job -- does it
        fut.add_done_callback(done)

    def request(self, cases=None):
        """Start the computations the current view needs (returns at once)."""
        cfg = copy.deepcopy(self.cfg)
        raw = copy.deepcopy(cfg.raw)
        tkey = self._theory_key(cfg)
        if tkey not in _THEORY_READY:
            # derivatives first (fitted and saved by one worker); the cases on the next request()
            self._submit("theory:" + tkey, "Preparing the derivatives (fitted from the grid the first time)",
                         _w_theory, raw, str(self.base_dir), tkey)
            return
        for name in cases or self.shown_cases:
            case = cfg.case(name)
            for part in [case] + [cfg.case(n) for n in case.add_cases]:
                key = self._case_key(part, cfg)
                self._submit(key, f"Fisher matrix of {part.name}", _w_gauss, raw, str(self.base_dir), tkey, part.name)
                if cfg.ssc.get("enabled"):
                    cap = self._ssc_cap(part, cfg)
                    skey = self._ssc_key(part, cfg, cap)
                    what = f"SSC of {part.name}" + (f" (ℓ ≤ {cap})" if cap else "")
                    self._submit(skey, what, _w_ssc, raw, str(self.base_dir), tkey, part.name, cap)

    def _ssc_cap(self, case, cfg=None):
        """ℓ_max cap for the SSC of a case, None when the slider is at the full range."""
        if self.lmax_cap is None:
            return None
        g = self._cached(self._case_key(case, cfg), cfg)
        if g is not None and len(g["ells"]) and self.lmax_cap >= g["ells"][-1]:
            return None
        return int(self.lmax_cap)

    def busy(self) -> list[dict]:
        """The running or queued computations of this session: description, seconds, fraction
        done (None before the multipole loop starts), whether it is running or waiting."""
        with _LOCK:
            jobs = list(self.jobs.items())
        return [{"description": desc, "seconds": time.time() - t0, "running": fut.running(), **progress_of(key)}
                for key, (fut, desc, t0) in jobs]

    def poll(self) -> bool:
        """True once after any of this session's computations has finished."""
        with _LOCK:
            done, self._done_since_poll = self._done_since_poll, False
        return done

    def wait(self, timeout=600):
        """Block until this session's computations are done (for scripts and tests)."""
        t0 = time.time()
        while (self.jobs or not (self._ready() or self.messages)) and time.time() - t0 < timeout:
            if not self.jobs:
                self.request()                   # what the GUI's timer does after a finished job
            time.sleep(0.05)

    def _ready(self):
        """Every matrix of the shown cases is there: the Gaussian part and, with SSC on, the SSC term
        (a cached Gaussian part alone is not enough, e.g. after changing only the SSC settings)."""
        cfg = self.cfg
        for name in self.shown_cases:
            case = cfg.case(name)
            for part in [case] + [cfg.case(x) for x in case.add_cases]:
                if self._cached(self._case_key(part)) is None:
                    return False
                if cfg.ssc.get("enabled") and self._cached(self._ssc_key(part, cfg, self._ssc_cap(part))) is None:
                    return False
        return True

    def compute_snr(self, case_name=None):
        """S/N of the spectra of a case, for a Gaussian result cached before Bobby computed it:
        one pass over the covariance blocks (read back when saved), here in this process. Added to
        the cached result (memory and file); returns the S/N dict."""
        import contextlib
        import io

        from .. import covariance
        from .. import snr as snr_mod
        cfg = self.cfg
        case = cfg.case(case_name or self.shown_cases[0])
        key = self._case_key(case)
        g = self._cached(key)
        if g is not None and _snr_of(g) is not None:
            return _snr_of(g)
        th = self.theory()
        acc = snr_mod.Accumulator(cfg, case, th["cls"], th["keys"])
        with contextlib.redirect_stdout(io.StringIO()):
            for b in covariance.case_blocks(cfg, case, th["cls"], th["fields"], th["keys"]):
                acc.add(b)
        snr = acc.result()
        if g is not None:
            g = {**g, **snr}
            with _LOCK:
                _CASES[key] = g
            _save(self._cache_path(key), g)
        return snr

    # ------------------------------------------------------------------ instant results
    def _case_matrices(self, case):
        """(F_cl, F_sn, dF, ells, cumulative, ssc complete) of a case and its add_cases at the
        current ℓ_max cap; None if the Gaussian part is not there yet."""
        cfg = self.cfg
        n = len(cfg.all_parameters)
        F_cl, F_sn, dF = np.zeros((n, n)), np.zeros((n, n)), np.zeros((n, n))
        complete = True
        ells, cum, snr = None, None, None
        for part in [case] + [cfg.case(x) for x in case.add_cases]:
            g = self._cached(self._case_key(part))
            if g is None:
                return None
            if part is case:
                ells, cum, snr = g["ells"], g["cumulative"], _snr_of(g)
            if self.lmax_cap is not None and len(g["ells"]):
                k = int(np.searchsorted(g["ells"], self.lmax_cap, side="right")) - 1
                F_cl += g["cumulative"][k] if k >= 0 else 0.0
            else:
                F_cl += g["F_cl"]
            F_sn += g["F_sn"]
            if cfg.ssc.get("enabled"):
                d = self._cached(self._ssc_key(part, cfg, self._ssc_cap(part)))
                if d is None:
                    complete = False
                else:
                    dF += d
        return F_cl, F_sn, dF, ells, cum, complete, snr

    def results(self) -> dict:
        """Results of the shown cases that are available, in the layout of Forecast.errors
        (so bobby.plots can draw them), computed now from the cached matrices."""
        cfg = self.cfg
        params, fid = cfg.all_parameters, cfg.fiducials
        prior = priors_mod.prior_block(cfg.priors, params, fid, cfg.resolve)
        free = [p for p in params if p not in set(cfg.fixed)]
        idx = [params.index(p) for p in free]
        out = {}
        for name in self.shown_cases:
            got = self._case_matrices(cfg.case(name))
            if got is None:
                continue
            F_cl, F_sn, dF, ells, cum, complete, snr = got
            F_gauss = F_cl + F_sn
            F_tot = F_gauss - dF
            live = fs.informative_parameters((F_tot + prior)[np.ix_(idx, idx)], free, fid)

            def sigmas(M, live=live):
                own = fs.informative_parameters(M[np.ix_(idx, idx)], free, fid)
                own = [p for p in live if p in own]
                oi = [params.index(p) for p in own]
                res = dict.fromkeys(live, float("nan"))
                if oi:
                    res.update(zip(own, fs.marginalised_errors(M[np.ix_(oi, oi)], cfg.fisher)))
                return res

            out[name] = dict(case=cfg.case(name), params=params, live=live,
                             unconstrained=[p for p in free if p not in live],
                             Fish_Gauss=F_gauss, dFish_SSC=dF, Fish_tot=F_tot, Fish_prior=prior,
                             Fish_cl=F_cl, Fish_sn=F_sn, sigma_gauss=sigmas(F_gauss), sigma_tot=sigmas(F_tot),
                             sigma_final=sigmas(F_tot + prior), information=(ells, cum),
                             ssc_complete=complete, snr=snr)
        return out

    def ell_range(self):
        """(smallest, largest) multipole over the computed shown cases, for the ℓ_max slider."""
        lo, hi = None, None
        for name in self.shown_cases:
            g = self._cached(self._case_key(self.cfg.case(name)))
            if g is not None and len(g["ells"]):
                lo = g["ells"][0] if lo is None else min(lo, g["ells"][0])
                hi = g["ells"][-1] if hi is None else max(hi, g["ells"][-1])
        return lo, hi
