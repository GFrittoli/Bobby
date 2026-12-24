"""The tabs of the GUI. Each tab is a class registered with ``@tab``:

    from bobby.gui.views import tab

    @tab("My tab", order=50, group="Results")
    class MyView:
        def __init__(self, ws):       ...          # build the widgets once (ws: the Workspace)
        def panel(self):              ...          # the Panel object shown in the tab
        def update(self, ws, results): ...         # redraw from Workspace.results() (keep it fast)

``update`` is called for the visible tab after every change and every finished
computation, with Workspace.results(): {scenario: result in the layout of
Forecast.errors, plus 'fiducials', 'color', 'scenario'}. ``self.app`` (set by
the App) gives access to ``act`` (apply a change and recompute). Put a new
module in this folder and import it below: it appears as a new tab.
"""
from __future__ import annotations

TABS: list = []


def tab(title: str, order: int = 100, group: str = "Results"):
    """Register a tab. ``group`` (Results / Inspect / Help) is the small label over the tab bar."""
    def register(cls):
        cls.title, cls.order, cls.group = title, order, group
        TABS.append(cls)
        TABS.sort(key=lambda c: c.order)
        return cls
    return register


def latex(cfg, p: str) -> str:
    """Parameter label for Bokeh (MathJax): the Bobby label with $$ delimiters."""
    from ...plots import label
    text = label(cfg, p)
    return text.replace("$", "$$") if text.startswith("$") else text


from . import constraints, errors, information, datavector_view, diagnostics, bias_view, gallery, config_view  # noqa: E402,F401
