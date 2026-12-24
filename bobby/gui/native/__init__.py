"""Bobby's desktop window (Qt): the forecast GUI and the grid maker, without a browser.

    python gui.py [config.json]          the Bobby window
    python gui.py --gridmaker            only the grid maker

Same engine as the web version (session.py, workspace.py); widgets in widgets.py,
the window in app.py, the tabs in views.py, the grid maker in gridmaker.py.
"""
from .app import MainWindow, run

__all__ = ["MainWindow", "run"]
