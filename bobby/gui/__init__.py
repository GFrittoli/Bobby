"""Graphical user interface of Bobby: a desktop window (Qt), or the browser version (Panel).

    python gui.py [config.json]          the window (bobby.gui.native)
    python gui.py --web [config.json]    the browser version

``session.py`` and ``workspace.py`` are the engine (no widgets: usable and testable
on their own), ``discover.py`` builds a starting config from a grid folder.
``native/`` is the window (widgets, tabs, grid maker); ``app.py``, ``views/`` and
``gridmaker_app.py`` the browser version. See docs/GUI_PLAN.md.
"""
from .session import Session

__all__ = ["Session"]
