"""The Qt binding: PySide6 if installed, else PyQt6, else PyQt5 (``BOBBY_QT`` picks one).

Everything else imports Qt from here, so the GUI runs with whichever binding the
environment has. Matplotlib is told the same binding (``QT_API``).
"""
from __future__ import annotations

import importlib
import os

_ORDER = {"pyside6": "PySide6", "pyqt6": "PyQt6", "pyqt5": "PyQt5"}
_wanted = os.environ.get("BOBBY_QT", "").lower()
_names = [_ORDER[_wanted]] if _wanted in _ORDER else list(_ORDER.values())
API = None
for _name in _names:
    try:
        QtCore = importlib.import_module(f"{_name}.QtCore")
        QtGui = importlib.import_module(f"{_name}.QtGui")
        QtWidgets = importlib.import_module(f"{_name}.QtWidgets")
        API = _name
        break
    except ImportError:
        continue
if API is None:
    raise ImportError("Bobby's window needs Qt for Python: pip install PySide6 (or PyQt5)")

os.environ.setdefault("QT_API", API.lower())
Signal = getattr(QtCore, "Signal", None) or QtCore.pyqtSignal
Qt = QtCore.Qt
QT6 = API in ("PySide6", "PyQt6")


def exec_(obj, *args):
    """QApplication.exec / QDialog.exec / QMenu.exec in every binding."""
    return (obj.exec if hasattr(obj, "exec") else obj.exec_)(*args)
