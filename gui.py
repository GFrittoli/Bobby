#!/usr/bin/env python
"""Start the Bobby GUI: a desktop window (Qt), no browser needed.

    python gui.py                          # the Bobby window with the default forecast
    python gui.py configs/my_forecast.json # start from a config
    python gui.py --gridmaker              # only the grid maker
    python gui.py --web                    # the browser version (Panel), as before
    python gui.py --web --port 5010 --no-show

The window needs Qt for Python (PySide6, PyQt6 or PyQt5: pip install PySide6);
the browser version needs Panel. In the browser version every tab is an
independent session; the grids and computed Fisher matrices are shared.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def serve_web(config, a):
    import panel as pn
    from bobby.gui.app import create_app
    from bobby.gui.gridmaker_app import create_gridmaker
    pn.serve({"bobby": lambda: create_app(config), "gridmaker": create_gridmaker}, port=a.port,
             address=a.address, websocket_origin=a.allow_origin or [f"localhost:{a.port}"], show=not a.no_show,
             title="Bobby")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?", help="forecast JSON to open first")
    ap.add_argument("--gridmaker", action="store_true", help="open only the grid maker")
    ap.add_argument("--web", action="store_true", help="the browser version (Panel) instead of the window")
    ap.add_argument("--port", type=int, default=5006, help="--web: port")
    ap.add_argument("--address", default="localhost", help="--web: address to listen on")
    ap.add_argument("--allow-origin", action="append", default=[], help="--web: host:port allowed to connect")
    ap.add_argument("--no-show", action="store_true", help="--web: do not open a browser")
    a = ap.parse_args(argv)
    config = str(Path(a.config).resolve()) if a.config else None
    if a.web:
        return serve_web(config, a)
    from bobby.gui.native import run
    return run(config, gridmaker=a.gridmaker)


if __name__.startswith("bokeh"):              # panel serve gui.py --args CONFIG
    from bobby.gui.app import create_app
    create_app(sys.argv[1] if len(sys.argv) > 1 else None).servable()
elif __name__ == "__main__":
    sys.exit(main())
