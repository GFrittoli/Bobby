"""Scale-cut scans: how the errors (and the bias from unmodelled small scales) depend on a cut.

A knob is one or more options of the JSON set to the same value (dotted paths, as
``--set``), e.g. the k_max of the clustering probe, the ell_max of weak lensing,
or the sigma_max of a kmax_nl cut:

    knob = ["probes.euclid_gc_pess.ell.kmax"]
    knob = ["scale_cuts.opt.euclid_gc_opt.kmax", "scale_cuts.opt.euclid_wl_opt.lmax"]

For every value the case is recomputed (the derivatives are reused, only the
covariance blocks change) and the scan keeps the marginalised errors and, when
the ``bias`` block is on, the Fisher bias of the case:

    chi2      Delta C^T Cov^-1 Delta C            (Planck 2015 XIV; DES Y1/Y3 extended models)
    bias      max_p |Delta theta_p| / sigma_p      Delta theta = F^-1 B (see bias.py)

with Delta C the truth minus the analysis spectra: for scale cuts, the same model
with non-linear and with linear P(k) (one of them the forecast's grid, the other
``bias.truth``). Since Delta theta^T F Delta theta <= chi2, chi2 < 1 keeps the
combined parameter shift below 1 sigma; the bias criterion is less strict and
targets the parameters that matter.

``select`` returns the most aggressive value that passes a criterion
({"chi2": 1.0} or {"bias": 0.3, "params": [...]}), assuming the values are ordered
from conservative to aggressive (larger k_max, ell_max or sigma_max), with an
optional bisection between the last value that passes and the first that fails.
"""
from __future__ import annotations

import copy
import csv
from pathlib import Path

import numpy as np

from . import config as config_mod
from . import cuts as cuts_mod


def _number(value):
    value = float(value)
    return int(value) if value.is_integer() else value


def _blocks(knob, value) -> dict:
    return config_mod.dotted([f"{path}={_number(value)}" for path in knob])


def _resolved_lmax(fc, case) -> dict:
    """ell_max of every field of the case as the cut leaves it."""
    th = fc.derivatives()
    n_ell = len(th["cls"]["ls"]) if th.get("cls") else 0
    field_probe = fc.cfg.case_fields(fc.cfg.case(case))
    lo, hi = cuts_mod.field_ranges(field_probe, max(n_ell - 1, 0))
    return {f: int(h) for (f, _), h in zip(field_probe, hi)}


class Scan:
    """Recompute one case over the values of a knob (sharing the forecast's theory)."""

    def __init__(self, forecast, case: str, knob):
        from .forecast import Forecast
        self.knob = [knob] if isinstance(knob, str) else list(knob)
        self.case = case
        cfg = config_mod.load_config(copy.deepcopy(forecast.cfg.raw), None, forecast.cfg.path.parent)
        cfg.path, cfg.output_dir = forecast.cfg.path, forecast.cfg.output_dir
        self.fc = Forecast(cfg, progress=False)
        self.fc.theory = forecast.derivatives()                 # derivatives are independent of the cuts
        self._responses = forecast._responses               # SSC responses, kept across values
        self.rows = []

    def evaluate(self, value) -> dict:
        fc = self.fc
        fc.set(**_blocks(self.knob, value))
        if self._responses is not None:
            fc._responses = self._responses
        res = fc.errors([self.case], save=False)[self.case]
        self._responses = fc._responses
        row = {"value": float(value), "sigma_tot": dict(res["sigma_tot"]), "sigma_final": dict(res["sigma_final"]),
               "lmax": _resolved_lmax(fc, self.case)}
        if fc.cfg.bias["enabled"]:
            b = fc.bias([self.case], save=False)[self.case]
            row.update(chi2=float(b["chi2_tot"]), ratio=dict(b["ratio"]), shift=dict(b["delta_theta"]),
                       bias=float(np.nanmax(np.abs(list(b["ratio"].values())))) if b["ratio"] else float("nan"))
        self.rows.append(row)
        self.rows.sort(key=lambda r: r["value"])
        return row

    def run(self, values, progress=None):
        for v in sorted(float(x) for x in values):
            row = self.evaluate(v)
            if progress:
                progress(row)
        return self.rows

    def select(self, criterion: dict, refine: int = 0):
        """(value, row) of the most aggressive value passing ``criterion``; ``refine`` bisection steps."""
        ok = [passes(r, criterion) for r in self.rows]
        if not ok or not ok[0]:
            return None, None
        last = max(i for i in range(len(ok)) if all(ok[:i + 1]))
        good, row = self.rows[last]["value"], self.rows[last]
        if refine and last + 1 < len(self.rows):
            bad = self.rows[last + 1]["value"]
            for _ in range(int(refine)):
                mid = 0.5 * (good + bad)
                r = self.evaluate(mid)
                if passes(r, criterion):
                    good, row = mid, r
                else:
                    bad = mid
        return good, row


def passes(row: dict, criterion: dict) -> bool:
    if "chi2" in criterion:
        if "chi2" not in row:
            raise ValueError("the chi2 criterion needs the bias block on (bias.enabled and bias.truth)")
        return row["chi2"] <= float(criterion["chi2"])
    if "bias" in criterion:
        if "ratio" not in row:
            raise ValueError("the bias criterion needs the bias block on (bias.enabled and bias.truth)")
        params = criterion.get("params") or list(row["ratio"])
        worst = max(abs(row["ratio"].get(p, np.nan)) for p in params)
        return bool(np.isfinite(worst) and worst <= float(criterion["bias"]))
    raise ValueError(f"criterion {criterion}: give {{'chi2': 1.0}} or {{'bias': 0.3}}")


def parse_criterion(text: str) -> dict:
    """'chi2<=1', 'bias<=0.3', 'bias<=0.3:Omegam,sigma8' -> criterion dict."""
    text = text.replace(" ", "")
    params = None
    if ":" in text:
        text, plist = text.split(":", 1)
        params = [p for p in plist.split(",") if p]
    for op in ("<=", "<"):
        if op in text:
            name, value = text.split(op, 1)
            if name not in ("chi2", "bias"):
                break
            return {name: float(value), **({"params": params} if params else {})}
    raise ValueError(f"--select {text!r}: write chi2<=1 or bias<=0.3 (optionally :param1,param2)")


def save(scan: Scan, folder: Path, params=None) -> tuple[Path, Path | None]:
    """CSV of the scan (one row per value and parameter) and a figure, in ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tag = "+".join("_".join(p.split(".")[-3:]) for p in scan.knob)
    stem = folder / f"{scan.case}_{tag}"
    rows = scan.rows
    params = params or (list(rows[0]["sigma_tot"]) if rows else [])
    with open(stem.with_suffix(".csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["value", "param", "sigma_tot", "sigma_final", "shift_over_sigma", "chi2", "max_bias", "lmax"])
        for r in rows:
            lm = " ".join(f"{f}:{v}" for f, v in r["lmax"].items())
            for p in params:
                w.writerow([r["value"], p, r["sigma_tot"].get(p), r["sigma_final"].get(p),
                            r.get("ratio", {}).get(p, ""), r.get("chi2", ""), r.get("bias", ""), lm])
    fig_path = None
    try:
        fig = figure(scan, params)
        fig_path = stem.with_suffix(".png")
        fig.savefig(fig_path, dpi=130, bbox_inches="tight")
        import matplotlib.pyplot as plt
        plt.close(fig)
    except Exception:                                    # noqa: BLE001 - the CSV is the result
        pass
    return stem.with_suffix(".csv"), fig_path


def figure(scan: Scan, params=None, fig=None):
    """sigma(value)/sigma(first value) per parameter, and chi2 and max |shift|/sigma if computed."""
    from matplotlib.figure import Figure
    rows = scan.rows
    params = params or list(rows[0]["sigma_tot"])
    has_bias = "chi2" in rows[0]
    fig = fig or Figure(figsize=(8.5, 3.6 if not has_bias else 6.4))
    fig.clear()
    axes = fig.subplots(2 if has_bias else 1, 1, sharex=True, squeeze=False)[:, 0]
    x = [r["value"] for r in rows]
    for p in params:
        s = np.array([r["sigma_tot"].get(p, np.nan) for r in rows])
        axes[0].plot(x, s / s[0], marker="o", ms=3, lw=1.2, label=p)
    axes[0].set_ylabel(f"σ / σ({x[0]:g})")
    axes[0].legend(fontsize=7, ncol=4, frameon=False)
    axes[0].grid(alpha=0.3)
    if has_bias:
        ax = axes[1]
        ax.plot(x, [r["chi2"] for r in rows], marker="o", ms=3, color="k", label="Δχ²")
        ax.plot(x, [r["bias"] for r in rows], marker="s", ms=3, color="C3", label="max |Δθ|/σ")
        ax.axhline(1.0, color="k", lw=0.7, ls=":")
        ax.axhline(0.3, color="C3", lw=0.7, ls=":")
        ax.set_yscale("log")
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel(" = ".join(scan.knob))
    fig.suptitle(f"scale-cut scan · {scan.case}", fontsize=10)
    return fig
