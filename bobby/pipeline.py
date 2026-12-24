"""Run a whole forecast in one call (kept for scripts written against the first version).

    results, theory = pipeline.run(cfg)

is ``Forecast(cfg).run(plots=False)``; use ``bobby.Forecast`` directly to
run the stages one by one (see forecast.py and the tutorial).
"""
from __future__ import annotations

from .forecast import Forecast


def run(cfg, progress=True):
    fc = Forecast(cfg, progress=progress).run(plots=False)
    return fc.results, fc.theory


def print_summary(cfg, results, parameters=None):
    names = parameters or list(cfg.parameters)[:8]
    width = max(len(c) for c in results) + 2
    print(f"{'':{width}s}" + "".join(f"{p:>11s}" for p in names))
    for case, r in results.items():
        cells = [f"{r['sigma_final'][p]:11.4g}" if p in r["sigma_final"] else f"{'-':>11s}" for p in names]
        print(f"{case:{width}s}" + "".join(cells))
