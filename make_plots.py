#!/usr/bin/env python
"""Draw chosen figures of a forecast, by name.

    python make_plots.py --list
    python make_plots.py triangle errors --config configs/demo.json

Nothing is drawn unless it is named. The figures go to the plots/ folder of the
forecast; stages that are already cached are reused.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main(argv=None):
    from bobby.config import PLOT_KINDS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("figures", nargs="*", help="names from --list")
    ap.add_argument("--config", help="the forecast JSON")
    ap.add_argument("--list", action="store_true", help="list the figures")
    a = ap.parse_args(argv)
    if a.list or not a.figures:
        print("\n".join(PLOT_KINDS))
        return 0
    unknown = [f for f in a.figures if f not in PLOT_KINDS]
    if unknown:
        ap.error(f"unknown figure {', '.join(unknown)} (see --list)")
    if not a.config:
        ap.error("give the forecast with --config FILE")
    import matplotlib
    matplotlib.use("Agg")
    from bobby import Forecast
    Forecast(a.config).plots(kinds=a.figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
