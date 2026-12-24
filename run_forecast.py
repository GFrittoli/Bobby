#!/usr/bin/env python
"""Run a Fisher forecast described by a JSON file.

    python run_forecast.py configs/demo.json              # everything
    python run_forecast.py configs/demo.json --check      # only read the JSON and describe it
    python run_forecast.py CONFIG --stages derivatives fisher errors     # some stages
    python run_forecast.py CONFIG --cases CMB Euclid                     # some cases
    python run_forecast.py CONFIG --set covariance.inversion=SFX_method --set derivatives.stencil=5
    python run_forecast.py CONFIG --no-plots
    python run_forecast.py CONFIG --cases SO_pess --scan probes.euclid_gc_pess.ell.kmax=0.05,0.1,0.15,0.2,0.25
    python run_forecast.py CONFIG --cases SO_pess --scan ... --select "bias<=0.3" --refine 4

The stages, in order: derivatives, fisher, ssc, priors, errors, bias, plots
(ssc and bias only run when the JSON switches them on). Results go to the
output_dir of the JSON: fishers/<case>.npz, sigma_summary.csv, bias/,
plots/, config_used.json. --set changes any option for this run only
(section.key=value, the value read as JSON when possible).

--scan PATH=v1,v2,... recomputes each case for every value of an option (a scale
cut: k_max, ell_max, sigma_max; repeat --scan to move several options together)
and writes outputs/<run>/scale_cuts/<case>_<option>.csv/.png: the errors, and with
the bias block on, Delta chi2 and max |shift|/sigma (see bobby/scalecuts.py).
--select picks the most aggressive value with chi2<=X or bias<=X.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from bobby import ConfigError, Forecast  # noqa: E402
from bobby.config import dotted  # noqa: E402
from bobby.forecast import STAGES  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", help="the forecast JSON")
    ap.add_argument("--stages", nargs="+", choices=STAGES, help="stages to run (default: all)")
    ap.add_argument("--cases", nargs="+", help="cases to run (default: all of the JSON)")
    ap.add_argument("--set", action="append", default=[], metavar="SECTION.KEY=VALUE",
                    help="override an option, e.g. covariance.inversion=SFX_method (repeatable)")
    ap.add_argument("--check", action="store_true", help="check the JSON, describe the forecast, stop")
    ap.add_argument("--no-plots", action="store_true", help="skip the figures")
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--scan", action="append", default=[], metavar="PATH=V1,V2,...",
                    help="scan a scale cut (repeat to move several options together)")
    ap.add_argument("--select", metavar="CRITERION", help="with --scan: chi2<=1 or bias<=0.3[:param,param]")
    ap.add_argument("--refine", type=int, default=0, help="with --select: bisection steps")
    args = ap.parse_args(argv)

    try:
        fc = Forecast(args.config, dotted(args.set), progress=not args.quiet)
        if args.cases:
            keep = [c for c in fc.cfg.raw["cases"] if c["name"] in args.cases]
            missing = set(args.cases) - {c["name"] for c in keep}
            if missing:
                raise ConfigError(f"--cases: unknown {sorted(missing)}; the JSON has {[c.name for c in fc.cfg.cases]}")
            fc.set(cases=keep)
    except ConfigError as e:
        print(f"configuration error: {e}", file=sys.stderr)
        return 2

    fc.describe()
    if args.check:
        return 0
    if args.scan:
        return scan(fc, args)
    print()
    fc.run(stages=args.stages, plots=not args.no_plots)
    if fc.results:
        print()
        fc.summary()
    if fc.bias_results:
        print()
        fc.bias_summary()
    return 0


def scan(fc, args):
    from bobby import scalecuts
    paths, values = [], None
    for item in args.scan:
        if "=" not in item:
            print(f"--scan {item!r}: write PATH=v1,v2,...", file=sys.stderr)
            return 2
        path, vals = item.split("=", 1)
        vals = [float(v) for v in vals.split(",") if v]
        if values is not None and vals != values:
            print("--scan: options moved together need the same values", file=sys.stderr)
            return 2
        paths.append(path)
        values = vals
    criterion = scalecuts.parse_criterion(args.select) if args.select else None
    for case in [c.name for c in fc.cfg.cases]:
        print(f"\nscan of {' + '.join(paths)} for case {case}:")
        sc = scalecuts.Scan(fc, case, paths)
        pars = None

        def show(row):
            nonlocal pars
            pars = pars or [p for p in row["sigma_tot"]][:6]
            extra = (f"  chi2 {row['chi2']:9.3g}  max|shift|/sigma {row['bias']:6.3f}" if "chi2" in row else "")
            print(f"  {row['value']:10.4g}  " + "  ".join(f"{p} {row['sigma_tot'][p]:.4g}" for p in pars) + extra,
                  flush=True)
        sc.run(values, show)
        if criterion:
            value, row = sc.select(criterion, args.refine)
            print(f"  selected ({args.select}): " + (f"{value:.4g}" if value is not None else
                                                       "none of the values passes"))
        csv_path, png = scalecuts.save(sc, fc.cfg.output_dir / "scale_cuts")
        print(f"  -> {csv_path}" + (f", {png}" if png else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
