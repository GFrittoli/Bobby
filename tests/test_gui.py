"""The desktop window, driven without a screen on the demo forecast.

Needs Qt and the demo grid (python make_grid.py configs/grids/demo.json); skipped otherwise.
BOBBY_SHOT=file.png saves a screenshot.
"""
import os
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "configs" / "demo.json"
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.mark.skipif(not (ROOT / "outputs" / "grids" / "demo" / "grid_meta.json").exists(), reason="no demo grid")
def test_window_equals_forecast(tmp_path):
    pytest.importorskip("PySide6")
    from bobby import Forecast, load_config
    from bobby.gui.native import widgets as W
    from bobby.gui.native.app import MainWindow
    from bobby.gui.native.qt import QtWidgets
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    app.setStyle("Fusion")
    app.setStyleSheet(W.STYLE)

    def spin(sec):
        t = time.time()
        while time.time() - t < sec:
            app.processEvents()
            time.sleep(0.02)

    w = MainWindow(str(DEMO))
    w.resize(1460, 860)
    w.show()
    done = []
    for case in ("WL", "3x2pt", "3x2pt x CMB"):
        w.open_config(DEMO, case=case)
        spin(0.3)
        done.append(w.ws.compute_draft(case, tmp_path))
        t = time.time()
        while w.ws.status(done[-1]) != "computed" and time.time() - t < 60:
            spin(0.1)
        assert w.ws.status(done[-1]) == "computed", w.ws.messages()
    for sc in done:
        mine = sc.session.results()[sc.name]["Fish_tot"]
        cfg = load_config(sc.session.to_config(), base_dir=sc.session.base_dir)
        ref = Forecast(cfg, progress=False).errors(save=False)[sc.name]["Fish_tot"]
        assert np.max(np.abs(mine - ref)) < 1e-10 * np.max(np.abs(ref))
    for k in reversed(range(w.tabs.count())):
        w.tabs.setCurrentIndex(k)
        spin(0.8)
        assert k not in w._stale, w.tabs.tabText(k)
    if os.environ.get("BOBBY_SHOT"):
        w.open_step(1)
        spin(6)
        w.grab().save(os.environ["BOBBY_SHOT"])
    w.close()
