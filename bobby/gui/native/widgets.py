"""Small widgets shared by the Bobby and grid-maker windows (Qt, no browser).

Inputs mirror the ones of the web version: a labelled field, a drop-down with
labels mapped to values, segmented buttons, a list of ticks, a number field that
reports when editing is finished, a path field with Browse, a collapsible card,
a matplotlib canvas with its toolbar, and toast notifications.
"""
from __future__ import annotations

import threading
import traceback

import numpy as np

from .qt import QtCore, QtGui, QtWidgets, Qt, Signal

ACCENT = "#2f6d9e"
STYLE = f"""
QPushButton {{ padding: 4px 10px; }}
QPushButton[kind="primary"] {{ background: {ACCENT}; color: white; border: 1px solid #245a83; border-radius: 4px;
                               padding: 5px 12px; }}
QPushButton[kind="primary"]:hover {{ background: #285f8a; }}
QPushButton[kind="success"] {{ background: #2e7d32; color: white; border: 1px solid #23662a; border-radius: 4px;
                               padding: 5px 12px; font-weight: bold; }}
QPushButton[kind="success"]:hover {{ background: #276b2b; }}
QPushButton[kind="warning"] {{ background: #d9822b; color: white; border: 1px solid #b86d22; border-radius: 4px;
                               padding: 5px 12px; }}
QPushButton[kind="danger"] {{ background: #c62828; color: white; border: 1px solid #a32020; border-radius: 4px;
                              padding: 5px 12px; }}
QPushButton:disabled {{ background: #c8c8c8; color: #777; border: 1px solid #bbb; }}
QPushButton[kind="cell-all"] {{ background: #2e7d32; color: white; border-radius: 3px; }}
QPushButton[kind="cell-some"] {{ background: #d9822b; color: white; border-radius: 3px; }}
QPushButton[kind="cell-none"] {{ background: #eceae4; color: #777; border-radius: 3px; }}
QToolBox::tab {{ background: #eef2f6; border: 1px solid #d0d7de; border-radius: 4px; padding: 3px 6px;
                 color: #222; }}
QToolBox::tab:selected {{ background: #dbe7f3; font-weight: bold; }}
QFrame#card {{ border: 1px solid #d0d7de; border-radius: 6px; }}
QFrame#chip {{ border: 1px solid #d0d7de; border-radius: 6px; background: palette(base); }}
QFrame#chip[off="true"] {{ background: palette(window); }}
QToolButton#cardHeader {{ border: none; font-weight: bold; padding: 4px; text-align: left; }}
QLabel#hint {{ color: #5f6368; font-size: 11.5px; }}
QLabel#fieldLabel {{ font-size: 12px; }}
QLabel#setup {{ font-size: 13px; }}
QLabel#toast {{ border-radius: 6px; padding: 9px 14px; color: white; font-size: 13px; }}
"""
TOAST_COLORS = {"info": "#2f6d9e", "success": "#2e7d32", "warning": "#b86d22", "error": "#c62828"}


# ====================================================================== layout helpers
def hint(text, wrap=True):
    """A small explanatory label (rich text)."""
    w = QtWidgets.QLabel(text)
    w.setObjectName("hint")
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.TextFormat.RichText)
    w.setOpenExternalLinks(True)
    return w


def heading(text):
    w = QtWidgets.QLabel(f"<b>{text}</b>")
    w.setWordWrap(True)
    return w


def label(text, wrap=True):
    w = QtWidgets.QLabel(text)
    w.setWordWrap(wrap)
    w.setTextFormat(Qt.TextFormat.RichText)
    w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return w


def labeled(text, widget, tip=None):
    """A field: its name above the input, like the web version."""
    box = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(box)
    lay.setContentsMargins(0, 2, 0, 2)
    lay.setSpacing(1)
    lab = QtWidgets.QLabel(text + (" ⓘ" if tip else ""))
    lab.setObjectName("fieldLabel")
    lab.setWordWrap(True)
    if tip:
        lab.setToolTip(tip)
        widget.setToolTip(tip)
    lay.addWidget(lab)
    lay.addWidget(widget)
    box.field = widget
    return box


def row(*widgets, stretch=True, spacing=6):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for w in widgets:
        if w is None:
            lay.addStretch(1)
        elif isinstance(w, QtWidgets.QLayout):
            lay.addLayout(w)
        else:
            lay.addWidget(w)
    if stretch:
        lay.addStretch(1)
    return box


def column(*widgets, margins=(0, 0, 0, 0), spacing=6):
    box = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(box)
    lay.setContentsMargins(*margins)
    lay.setSpacing(spacing)
    for w in widgets:
        lay.addWidget(w)
    return box


def divider():
    line = QtWidgets.QFrame()
    line.setFrameShape(QtWidgets.QFrame.Shape.HLine)
    line.setFrameShadow(QtWidgets.QFrame.Shadow.Sunken)
    return line


def button(text, on_click=None, kind=None, tip=None, width=None):
    b = QtWidgets.QPushButton(text)
    if kind:
        b.setProperty("kind", kind)
    if tip:
        b.setToolTip(tip)
    if width:
        b.setFixedWidth(width)
    if on_click is not None:
        b.clicked.connect(lambda *_: on_click())
    return b


def clear_layout(layout):
    """Remove (and delete later) every widget of a layout."""
    while layout.count():
        item = layout.takeAt(0)
        w = item.widget()
        if w is not None:
            w.hide()
            w.setParent(None)
            w.deleteLater()
        elif item.layout() is not None:
            clear_layout(item.layout())


def scrolled(widget):
    area = QtWidgets.QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


# ====================================================================== inputs
class Combo(QtWidgets.QComboBox):
    """A drop-down whose items are (label, value); ``changed`` sends the value."""
    changed = Signal(object)

    def __init__(self, options=(), value=None, width=None, groups=None):
        super().__init__()
        self.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(16)
        if width:
            self.setFixedWidth(width)
        self._silent = False
        self.set_options(options, value, groups=groups)
        self.currentIndexChanged.connect(self._emit)

    def _emit(self, i):
        if not self._silent and i >= 0:
            self.changed.emit(self.itemData(i))

    def set_options(self, options, value=None, groups=None):
        self._silent = True
        self.clear()
        if groups:                                           # {group: [labels]} with options {label: value}
            model = self.model()
            for g, labels in groups.items():
                if g:
                    self.addItem(f"— {g} —", None)
                    model.item(self.count() - 1).setEnabled(False)
                for lab in labels:
                    self.addItem(str(lab), options.get(lab, lab) if isinstance(options, dict) else lab)
        else:
            items = options.items() if isinstance(options, dict) else [(str(o), o) for o in options]
            for lab, val in items:
                self.addItem(str(lab), val)
        self.set_value(value)
        self._silent = False

    def value(self):
        return self.itemData(self.currentIndex()) if self.currentIndex() >= 0 else None

    def values(self):
        return [self.itemData(i) for i in range(self.count())]

    def set_value(self, value, silent=True):
        old, self._silent = self._silent, silent
        for i in range(self.count()):
            if self.itemData(i) == value and value is not None:
                self.setCurrentIndex(i)
                break
        else:
            if self.currentIndex() < 0 and self.count():
                self.setCurrentIndex(0)
        self._silent = old


class Check(QtWidgets.QWidget):
    """A tick box whose label wraps (QCheckBox does not), with the QCheckBox calls the code uses."""
    toggled = Signal(bool)

    def __init__(self, text, checked=False):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.box = QtWidgets.QCheckBox()
        self.box.setChecked(checked)
        self.text = QtWidgets.QLabel(text)
        self.text.setWordWrap(True)
        self.text.mousePressEvent = lambda e: self.box.toggle()
        lay.addWidget(self.box, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.text, 1)
        self.box.toggled.connect(self.toggled.emit)

    def isChecked(self):
        return self.box.isChecked()

    def setChecked(self, on):
        self.box.setChecked(bool(on))


class Segmented(QtWidgets.QWidget):
    """Segmented buttons (one of a few options)."""
    changed = Signal(str)

    def __init__(self, options, value=None):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QtWidgets.QButtonGroup(self)
        self.buttons = {}
        for o in options:
            b = QtWidgets.QPushButton(o)
            b.setCheckable(True)
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[o] = b
        self.set_value(value if value in self.buttons else options[0])
        self.group.buttonClicked.connect(lambda b: self.changed.emit(b.text()))

    def value(self):
        b = self.group.checkedButton()
        return b.text() if b else None

    def set_value(self, value):
        if value in self.buttons:
            self.buttons[value].setChecked(True)


class CheckList(QtWidgets.QListWidget):
    """Ticks laid out as wrapping chips (MultiChoice / CheckBoxGroup of the web version)."""
    changed = Signal(list)

    def __init__(self, options=(), values=(), max_items=None, labels=None, height=None):
        super().__init__()
        self.setFlow(QtWidgets.QListView.Flow.LeftToRight)
        self.setWrapping(True)
        self.setResizeMode(QtWidgets.QListView.ResizeMode.Adjust)
        self.setSpacing(2)
        self.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.NoSelection)
        self.max_items = max_items
        self._silent = False
        self._height = height
        self.set_options(options, values, labels)
        self.itemChanged.connect(self._item_changed)

    def set_options(self, options, values=(), labels=None):
        self._silent = True
        self.clear()
        values = list(values)
        for o in options:
            it = QtWidgets.QListWidgetItem(str((labels or {}).get(o, o)))
            it.setData(Qt.ItemDataRole.UserRole, o)
            it.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
            it.setCheckState(Qt.CheckState.Checked if o in values else Qt.CheckState.Unchecked)
            self.addItem(it)
        self._silent = False
        self._fit()

    def _fit(self):
        if self._height:
            self.setFixedHeight(self._height)
            return
        n = max(self.count(), 1)
        rows = -(-n // 8)
        self.setFixedHeight(min(28 * rows + 10, 170))

    def options(self):
        return [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count())]

    def value(self):
        return [self.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.count())
                if self.item(i).checkState() == Qt.CheckState.Checked]

    def set_value(self, values, silent=True):
        old, self._silent = self._silent, silent
        values = list(values)
        for i in range(self.count()):
            it = self.item(i)
            it.setCheckState(Qt.CheckState.Checked if it.data(Qt.ItemDataRole.UserRole) in values
                             else Qt.CheckState.Unchecked)
        self._silent = old

    def _item_changed(self, item):
        if self._silent:
            return
        v = self.value()
        if self.max_items and len(v) > self.max_items:
            self._silent = True
            item.setCheckState(Qt.CheckState.Unchecked)
            self._silent = False
            return
        self.changed.emit(v)


class NumEdit(QtWidgets.QLineEdit):
    """A number field; ``committed`` sends the value when editing is finished and it changed."""
    committed = Signal(object)

    def __init__(self, value=None, kind=float, width=None, placeholder=""):
        super().__init__()
        self.kind = kind
        self.setPlaceholderText(placeholder)
        if width:
            self.setFixedWidth(width)
        self.set_value(value)
        self.editingFinished.connect(self._done)

    def set_value(self, value):
        self._last = value
        self.setText("" if value is None else (f"{value:d}" if self.kind is int else f"{value:.10g}"))

    def value(self):
        t = self.text().strip()
        if not t:
            return None
        try:
            return self.kind(float(t)) if self.kind is int else float(t)
        except ValueError:
            return self._last

    def _done(self):
        v = self.value()
        if v != self._last:
            self._last = v
            self.committed.emit(v)


class PathEdit(QtWidgets.QWidget):
    """A path field with Browse (a file, a folder, or a file to save)."""
    committed = Signal(str)

    def __init__(self, text="", placeholder="", mode="file", filters="All files (*)"):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        self.edit = QtWidgets.QLineEdit(str(text or ""))
        self.edit.setPlaceholderText(placeholder)
        self.mode, self.filters = mode, filters
        b = QtWidgets.QPushButton("Browse…")
        b.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(b)
        self._last = self.edit.text()
        self.edit.editingFinished.connect(self._done)

    def text(self):
        return self.edit.text().strip()

    def setText(self, text):
        self.edit.setText(str(text or ""))
        self._last = self.edit.text()

    def _browse(self):
        start = self.text() or str(QtCore.QDir.homePath())
        if self.mode == "dir":
            path = QtWidgets.QFileDialog.getExistingDirectory(self, "Choose a folder", start)
        elif self.mode == "save":
            path = QtWidgets.QFileDialog.getSaveFileName(self, "Save as", start, self.filters)[0]
        else:
            path = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a file", start, self.filters)[0]
        if path:
            self.edit.setText(path)
            self._done()

    def _done(self):
        if self.edit.text() != self._last:
            self._last = self.edit.text()
            self.committed.emit(self.text())


class LabeledSlider(QtWidgets.QWidget):
    """A slider with its value; ``released`` sends the value when the handle is let go (or after keys)."""
    released = Signal(object)

    def __init__(self, start, end, value, step=1, scale=1.0, fmt="{:g}"):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.scale, self.fmt = scale, fmt
        self.slider = QtWidgets.QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(int(round(start / scale)), int(round(end / scale)))
        self.slider.setSingleStep(max(1, int(round(step / scale))))
        self.slider.setPageStep(max(1, int(round(step / scale))) * 5)
        self.slider.setValue(int(round(value / scale)))
        self.text = QtWidgets.QLabel()
        self.text.setMinimumWidth(48)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.text)
        self._show()
        self.slider.valueChanged.connect(self._moved)
        self.slider.sliderReleased.connect(lambda: self.released.emit(self.value()))

    def value(self):
        v = self.slider.value() * self.scale
        return int(round(v)) if self.scale == 1 else round(v, 10)

    def _show(self):
        self.text.setText(self.fmt.format(self.value()))

    def _moved(self, *_):
        self._show()
        if not self.slider.isSliderDown():                       # keys, wheel, clicks on the groove
            self.released.emit(self.value())


# ====================================================================== containers
class Collapsible(QtWidgets.QFrame):
    """A card with a header that folds its body (pn.Card)."""
    toggled = Signal(bool)

    def __init__(self, title, collapsed=True, muted=False):
        super().__init__()
        self.setObjectName("card")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(4, 2, 4, 4)
        lay.setSpacing(2)
        self.header = QtWidgets.QToolButton()
        self.header.setObjectName("cardHeader")
        self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.header.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.header.setCheckable(True)
        self.header.setChecked(not collapsed)
        if muted:
            self.header.setStyleSheet("color: #888;")
        self.body = QtWidgets.QWidget()
        self.layout_ = QtWidgets.QVBoxLayout(self.body)
        self.layout_.setContentsMargins(6, 0, 4, 4)
        self.layout_.setSpacing(5)
        lay.addWidget(self.header)
        lay.addWidget(self.body)
        self.set_title(title)
        self._apply()
        self.header.toggled.connect(lambda on: (self._apply(), self.toggled.emit(on)))

    def set_title(self, title):
        self.title = title
        self.header.setText(title)

    def _apply(self):
        on = self.header.isChecked()
        self.header.setArrowType(Qt.ArrowType.DownArrow if on else Qt.ArrowType.RightArrow)
        self.body.setVisible(on)

    @property
    def collapsed(self):
        return not self.header.isChecked()

    @collapsed.setter
    def collapsed(self, value):
        self.header.setChecked(not value)

    def add(self, *widgets):
        for w in widgets:
            self.layout_.addWidget(w)
        return self


class FlowLayout(QtWidgets.QLayout):
    """Lays widgets out left to right, wrapping to new lines (pn.FlexBox)."""

    def __init__(self, parent=None, spacing=6):
        super().__init__(parent)
        self.items = []
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item):
        self.items.append(item)

    def count(self):
        return len(self.items)

    def itemAt(self, i):
        return self.items[i] if 0 <= i < len(self.items) else None

    def takeAt(self, i):
        return self.items.pop(i) if 0 <= i < len(self.items) else None

    def expandingDirections(self):
        return Qt.Orientation(0)

    def hasHeightForWidth(self):
        return True

    def heightForWidth(self, width):
        return self._layout(QtCore.QRect(0, 0, width, 0), True)

    def setGeometry(self, rect):
        super().setGeometry(rect)
        self._layout(rect, False)

    def sizeHint(self):
        return self.minimumSize()

    def minimumSize(self):
        size = QtCore.QSize()
        for it in self.items:
            size = size.expandedTo(it.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _layout(self, rect, test):
        x, y, line = rect.x(), rect.y(), 0
        sp = self.spacing()
        for it in self.items:
            if it.widget() is not None and not it.widget().isVisible() and not test:
                pass
            hint_ = it.sizeHint()
            nx = x + hint_.width() + sp
            if nx - sp > rect.right() and line > 0:
                x, y = rect.x(), y + line + sp
                nx, line = x + hint_.width() + sp, 0
            if not test:
                it.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint_))
            x, line = nx, max(line, hint_.height())
        return y + line - rect.y()


class Flow(QtWidgets.QWidget):
    def __init__(self, spacing=6):
        super().__init__()
        self.flow = FlowLayout(self, spacing)

    def set_widgets(self, widgets):
        clear_layout(self.flow)
        for w in widgets:
            self.flow.addWidget(w)
        self.updateGeometry()


# ====================================================================== plots
class Plot(QtWidgets.QWidget):
    """A matplotlib figure with the toolbar (zoom, pan, save); ``new()`` gives a cleared figure."""

    def __init__(self, height=380, toolbar=True, figure=None):
        super().__init__()
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
        from matplotlib.figure import Figure
        self.fig = figure if figure is not None else Figure(figsize=(8, height / 100), layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setMinimumHeight(height)
        self.canvas.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed)
        self.canvas.setFixedHeight(height)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        if toolbar:
            self.toolbar = NavigationToolbar2QT(self.canvas, self)
            self.toolbar.setIconSize(QtCore.QSize(18, 18))
            lay.addWidget(self.toolbar)
        lay.addWidget(self.canvas)
        self._hover = None
        self._cid = None

    def set_height(self, height):
        self.canvas.setFixedHeight(int(height))
        self.fig.set_size_inches(self.fig.get_size_inches()[0], height / self.fig.dpi)

    def new(self):
        self.fig.clear()
        self._hover = None
        return self.fig

    def draw(self):
        self.canvas.draw_idle()

    def hover(self, artists_texts):
        """Tooltips: [(artist, text)] shown when the mouse is over the artist (bars, points)."""
        self._hover = artists_texts
        if self._cid is None:
            self._cid = self.canvas.mpl_connect("motion_notify_event", self._on_motion)

    def _on_motion(self, event):
        if not self._hover or event.inaxes is None:
            QtWidgets.QToolTip.hideText()
            return
        for artist, text in self._hover:
            ok, _ = artist.contains(event)
            if ok:
                pos = self.canvas.mapToGlobal(QtCore.QPoint(int(event.x), int(self.canvas.height() - event.y)))
                QtWidgets.QToolTip.showText(pos, text, self.canvas)
                return
        QtWidgets.QToolTip.hideText()


def figure_widget(fig, width=None):
    """Show a finished matplotlib figure (from bobby.plots) at its own aspect ratio."""
    w, h = fig.get_size_inches()
    px = width or 900
    p = Plot(height=int(px * h / w), figure=fig)
    p.canvas.setMinimumWidth(min(px, 500))
    return p


class Image(QtWidgets.QLabel):
    """A PNG scaled to the width of its column."""

    def __init__(self, path, max_width=900):
        super().__init__()
        self._pix = QtGui.QPixmap(str(path))
        self._max = max_width
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self._rescale(self._max)

    def _rescale(self, width):
        if self._pix.isNull():
            self.setText("(no image)")
            return
        w = min(width, self._max, self._pix.width())
        scaled = self._pix.scaledToWidth(max(w, 50), Qt.TransformationMode.SmoothTransformation)
        self.setPixmap(scaled)
        self.setFixedHeight(scaled.height())

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if abs(event.size().width() - event.oldSize().width()) > 20:
            self._rescale(event.size().width())


# ====================================================================== tables
def fill_table(table, rows, columns=None, editable=(), checks=()):
    """Fill a QTableWidget from a list of dicts. ``checks``: boolean columns shown as tick boxes."""
    columns = list(columns or (rows[0].keys() if rows else []))
    table.blockSignals(True)
    table.clear()
    table.setColumnCount(len(columns))
    table.setRowCount(len(rows))
    table.setHorizontalHeaderLabels([str(c) for c in columns])
    for i, r in enumerate(rows):
        for j, c in enumerate(columns):
            v = r.get(c)
            it = QtWidgets.QTableWidgetItem()
            flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            if c in checks:
                flags |= Qt.ItemFlag.ItemIsUserCheckable
                it.setCheckState(Qt.CheckState.Checked if v else Qt.CheckState.Unchecked)
            else:
                it.setText(_fmt(v))
                if c in editable:
                    flags |= Qt.ItemFlag.ItemIsEditable
            it.setFlags(flags)
            table.setItem(i, j, it)
    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)
    table.blockSignals(False)
    return columns


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return "" if not np.isfinite(v) else f"{v:.4g}"
    return str(v)


def table(height=None, rows_label=False):
    t = QtWidgets.QTableWidget()
    t.verticalHeader().setVisible(rows_label)
    t.setAlternatingRowColors(True)
    if height:
        t.setMinimumHeight(height)
        t.setMaximumHeight(height)
    return t


# ====================================================================== notifications and threads
class Toasts:
    """Messages that fade out, stacked in the bottom-right corner of a window."""

    def __init__(self, window):
        self.window = window
        self.live = []

    def show(self, text, kind="info", ms=8000):
        lab = QtWidgets.QLabel(text, self.window)
        lab.setObjectName("toast")
        lab.setWordWrap(True)
        lab.setMaximumWidth(460)
        lab.setStyleSheet(f"background: {TOAST_COLORS.get(kind, ACCENT)};")
        lab.adjustSize()
        lab.mousePressEvent = lambda e: self._drop(lab)
        self.live.append(lab)
        lab.show()
        lab.raise_()
        self.place()
        QtCore.QTimer.singleShot(ms if kind != "error" else max(ms, 12000), lambda: self._drop(lab))

    def _drop(self, lab):
        if lab in self.live:
            self.live.remove(lab)
            lab.hide()
            lab.deleteLater()
            self.place()

    def place(self):
        y = self.window.height() - 16
        for lab in reversed(self.live):
            lab.adjustSize()
            y -= lab.height()
            lab.move(self.window.width() - lab.width() - 18, y)
            y -= 8


class _Relay(QtCore.QObject):
    done = Signal(object, object, object)            # callback, result, error


_RELAY = None


def run_async(fn, done=None, error=None):
    """Run fn() in a thread; done(result) or error(exception) then run in the GUI thread."""
    global _RELAY
    if _RELAY is None:
        _RELAY = _Relay()
        _RELAY.done.connect(lambda cb, res, err: cb(res, err))

    def finish(res, err):
        if err is not None:
            traceback.print_exception(err)
            if error is not None:
                error(err)
        elif done is not None:
            done(res)

    def work():
        try:
            res = fn()
            _RELAY.done.emit(finish, res, None)
        except Exception as e:                           # noqa: BLE001
            _RELAY.done.emit(finish, None, e)
    threading.Thread(target=work, daemon=True).start()
