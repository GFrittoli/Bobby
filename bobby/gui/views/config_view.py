"""Config tab: the Bobby configuration of what is on screen, ready to save and run.

The editor shows the active scenario; the download gives every scenario,
grouped into as few configs as possible (Workspace.export_configs): one file,
or a zip when the scenarios need several configs.
"""
from __future__ import annotations

import io
import json
import zipfile

import panel as pn

from . import tab


@tab("Config", order=70, group="Inspect")
class ConfigView:
    def __init__(self, ws):
        self.ws = ws
        self.code = pn.widgets.CodeEditor(language="json", readonly=True, sizing_mode="stretch_width",
                                          height=520, theme="github")
        self.download = pn.widgets.FileDownload(callback=self._file, filename="scenarios.json",
                                                button_type="primary", label="Download all scenarios")
        self.cmd = pn.pane.Markdown("")

    def _file(self):
        configs = self.ws.export_configs()
        if len(configs) == 1:
            (name, raw), = configs.items()
            self.download.filename = name
            return io.StringIO(json.dumps(raw, indent=2))
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for name, raw in configs.items():
                z.writestr(name, json.dumps(raw, indent=2))
        buf.seek(0)
        self.download.filename = "scenarios.zip"
        return buf

    def panel(self):
        return pn.Column(pn.pane.Markdown(
            "Each scenario is a Bobby configuration. The download gives all of them, grouped into one "
            "config when their settings agree (one case per scenario), or a zip of configs otherwise. Run "
            "them from the command line for the same numbers, files and figures:"),
            self.cmd, self.download, pn.pane.Markdown("**Active scenario:**"), self.code,
            sizing_mode="stretch_width")

    def update(self, ws, results):
        self.ws = ws
        configs = ws.export_configs()
        names = list(configs)
        self.cmd.object = "```bash\n" + "\n".join(f"python run_forecast.py {n}" for n in names) + "\n```" \
            if names else ("No Fisher computed yet: set up the forecast in the sidebar and press **Compute Fisher**. "
                          "The setup being edited is shown below." if not ws.scenarios else
                          "Loaded Fisher matrices only: nothing to run.")
        sc = ws.current
        self.code.value = json.dumps(sc.session.to_config(), indent=2) if sc.session else \
            json.dumps({"loaded Fisher matrix": sc.static["source"], "parameters": sc.static["params"]}, indent=2)
