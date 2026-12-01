"""The sensor map beside the traces: where each sensor is, and a value spread
over the head (phase 5 of the qMRI/MEG plan).

A header like every viewer panel's (GUI_LOOK_AND_FEEL 4.1): the channel
type and what is mapped on the left, hide in the corner. Under it one
PAINTED map (guard 8e: no widget per sensor): the topomap, contour lines,
the head, the sensors (bad ones crossed, the one the traces outline ringed),
a colour bar and a caption. What is mapped:

* the signal at the time cursor, as the traces show it (their filters,
  each channel against its mean over the page), read on the job runner
  once per page and then picked at the cursor, so the map follows the
  cursor at the cost of an index;
* any QC measure the check gave this type (``viz.compute.topomap.MEASURES``).

Planar gradiometers are mapped per location from each pair (the root mean
square of the signal, the mean of a measure). Hover names a sensor and its
value; a click shows its channel on the traces.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (
    QComboBox, QLabel, QPushButton, QStackedWidget, QToolTip, QVBoxLayout, QWidget,
)

from ....viz.compute import colormaps, topomap
from ....viz.theme import parse_colour
from .. import fonts
from ..bridge import connect_while_alive
from ..menus import popup_menu
from .panel_header import PanelHeader, corner_button

#: The colour map of a magnitude (a signed value uses the theme's diverging one).
SEQUENTIAL = "viridis"
#: Contour lines drawn at most (at the colour bar's ticks).
CONTOURS = 6


def _qcolor(value: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(*parse_colour(value))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def paint_colour_bar(p: QPainter, bar: QRectF, lut: np.ndarray, value_range, ticks,
                     unit: str, theme) -> None:
    """A vertical colour bar in ``bar`` with its ticks on the right and its
    unit above: the map's, and the 3-D view's over its render."""
    strip = lut[::-1][:, None, :]
    rgba = np.concatenate([strip, np.full(strip.shape[:2] + (1,), 255, np.uint8)], axis=2)
    data = np.ascontiguousarray(rgba, dtype=np.uint8)
    img = QImage(data.data, 1, len(lut), 4, QImage.Format.Format_RGBA8888)
    p.drawImage(bar, img)
    p.setPen(QPen(_qcolor(theme.plot_foreground, 120)))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(bar)
    p.setFont(fonts.font(fonts.SMALL_PX))
    lo, hi = value_range
    p.setPen(_qcolor(theme.plot_foreground))
    metrics = p.fontMetrics()
    for value, text in ticks:
        if not lo <= value <= hi:
            continue
        y = bar.bottom() - (value - lo) / (hi - lo) * bar.height()
        p.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + fonts.px(4), y))
        p.drawText(QPointF(bar.right() + fonts.px(6), y + metrics.ascent() / 2.0 - 1), text)
    if unit:
        p.drawText(QRectF(bar.left() - fonts.px(20), bar.top() - fonts.px(22),
                          bar.width() + fonts.px(40), fonts.px(18)),
                   Qt.AlignmentFlag.AlignCenter, unit)


class SensorLayouts:
    """Per channel type, where its sensors are drawn and the map's grid:
    worked out once per recording (8 ms for the geometry, 2 ms for the
    layouts, 5 ms a grid, measured on a TRIUX recording)."""

    def __init__(self, src) -> None:
        from ....viz.data.sensors import layout_2d, sensor_geometry

        self.src = src
        self.kinds: list[str] = []
        self.maps: dict[str, dict] = {}
        try:
            geometry = sensor_geometry(src.raw.info)
        except Exception:  # noqa: BLE001 - nothing placed: the map is not offered
            return
        group = {s.name: s.group for s in geometry.sensors}
        for kind in geometry.kinds:
            layout = layout_2d(src.raw.info, kind, geometry)
            if not layout.names:
                continue
            if kind == "grad":
                pairs, xy = topomap.gradiometer_pairs(
                    layout.names, layout.xy, [group.get(n, -1) for n in layout.names])
            else:
                pairs, xy = [(n,) for n in layout.names], layout.xy
            self.kinds.append(kind)
            self.maps[kind] = {"pairs": pairs, "xy": np.asarray(xy, dtype=float),
                               "outline": layout.outline, "source": layout.source,
                               "assumed": bool(geometry.eeg_assumed and kind == "eeg"),
                               "grid": None}

    def grid(self, kind: str) -> topomap.TopoGrid:
        entry = self.maps[kind]
        if entry["grid"] is None:
            entry["grid"] = topomap.build_grid(["/".join(p) for p in entry["pairs"]],
                                               entry["xy"])
        return entry["grid"]


def page_signal(src, indices: list[int], t0: float, t1: float, spec):
    """Worker side: the page ``[t0, t1)`` of ``indices`` as the traces draw
    it (filtered), each channel less its mean over the page."""
    from ....viz.compute.filters import segment

    seg = segment(src, indices, t0, t1, spec)
    if seg is None:
        return None
    data = np.asarray(seg.data, dtype=float)
    with np.errstate(invalid="ignore"):
        data = data - np.nanmean(data, axis=1, keepdims=True)
    return {"times": np.asarray(seg.times, dtype=float), "data": data}


class TopomapCanvas(QWidget):
    """The painted map."""

    #: A sensor was clicked: its channel names (a gradiometer pair: two).
    clicked = pyqtSignal(tuple)

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setMouseTracking(True)
        self.setMinimumSize(fonts.px(120), fonts.px(120))
        self.pairs: list[tuple[str, ...]] = []
        self.xy = np.zeros((0, 2))
        self.outline: dict = {}
        self.grid: Optional[topomap.TopoGrid] = None
        self.values = np.zeros(0)
        self.signed = False
        self.unit = ""
        self.caption = ""
        self.message = ""
        self.bad: set[str] = set()
        self.focus: Optional[str] = None
        self._hover: Optional[int] = None
        self._image: Optional[QImage] = None
        self._image_bytes = None
        self._range: Optional[tuple[float, float]] = None
        self._contours: list[np.ndarray] = []
        self._ticks: tuple = ()
        self._fmt = "{:.3g}"
        #: Where the head square was drawn (for clicks).
        self._square = QRectF()

    # -- content -------------------------------------------------------------

    def set_layout(self, pairs, xy, outline, grid) -> None:
        self.pairs, self.xy, self.outline, self.grid = list(pairs), np.asarray(xy), outline, grid
        self._hover = None

    def set_values(self, values, *, signed: bool, unit: str, caption: str,
                   value_range: Optional[tuple[float, float]] = None) -> None:
        """Map ``values`` (one per location); ``value_range`` fixes the
        colour scale (else from the values)."""
        from ....viz.colorbar import nice_ticks

        self.message = ""
        self.values = np.asarray(values, dtype=float)
        self.signed, self.unit, self.caption = signed, unit, caption
        rng = value_range or (topomap.symmetric_range(self.values) if signed
                              else topomap.value_range(self.values))
        self._range = rng
        self._image, self._contours, self._ticks = None, [], ()
        if rng is not None and self.grid is not None:
            lo, hi = rng
            img = self.grid.image(self.values)
            ticks = nice_ticks(lo, hi, 4)
            # The range's own ends carry every digit ("0.6406"): labelled
            # only when the nice values between them are too few to read.
            inner = tuple(t for t in ticks if lo < t[0] < hi)
            self._ticks = inner if len(inner) >= 2 else ticks
            levels = [v for v, _t in self._ticks if lo < v < hi][:CONTOURS]
            self._contours = topomap.contour_segments(img, levels)
            self._image = self._colour(img, lo, hi)
        self.update()

    def set_message(self, text: str) -> None:
        """No map, a sentence instead (nothing placed, QC not run, ...)."""
        self.message = text
        self._image, self._contours, self._ticks, self._range = None, [], (), None
        self.values = np.full(len(self.pairs), np.nan)
        self.update()

    def lut(self) -> np.ndarray:
        theme = self.ctx.theme
        if self.signed:
            return colormaps.diverging(theme.plot_background)
        return colormaps.lut(SEQUENTIAL)[:, :3]

    def _colour(self, img: np.ndarray, lo: float, hi: float) -> QImage:
        lut = self.lut()
        finite = np.isfinite(img)
        index = np.clip(np.round((np.where(finite, img, lo) - lo) / (hi - lo)
                                 * (len(lut) - 1)), 0, len(lut) - 1).astype(int)
        rgba = np.zeros(img.shape + (4,), dtype=np.uint8)
        rgba[..., :3] = lut[index]
        rgba[..., 3] = np.where(finite, 255, 0)
        self._image_bytes = np.ascontiguousarray(rgba)
        h, w = img.shape
        return QImage(self._image_bytes.data, w, h, 4 * w, QImage.Format.Format_RGBA8888)

    def refresh_theme(self) -> None:
        if self._range is not None and self.grid is not None:
            self.set_values(self.values, signed=self.signed, unit=self.unit,
                            caption=self.caption, value_range=self._range)
        self.update()

    # -- geometry ------------------------------------------------------------

    def _bar_width(self) -> int:
        metrics = self.fontMetrics()
        widest = max((metrics.horizontalAdvance(t) for _v, t in self._ticks), default=0)
        return fonts.px(12) + fonts.px(6) + widest + fonts.px(8)

    def _layout_rects(self) -> tuple[QRectF, QRectF]:
        """The head square and the colour bar."""
        pad = fonts.px(10)
        caption_h = self._caption_height()
        bar_w = self._bar_width() if self._ticks else 0
        w = self.width() - 2 * pad - bar_w
        h = self.height() - 2 * pad - caption_h
        side = max(10.0, float(min(w, h)))
        # The head with its nose and ears is 1.2 head units across.
        left = pad + (w - side) / 2.0
        top = pad + (h - side) / 2.0
        square = QRectF(left, top, side, side)
        bar = QRectF(square.right() + fonts.px(10), top + side * 0.15, fonts.px(12),
                     side * 0.7)
        return square, bar

    def _caption_height(self) -> int:
        """Room for the caption, wrapped onto as many lines as it needs at
        this width (a fact wraps, GUI_LOOK_AND_FEEL 4.44)."""
        from PyQt6.QtGui import QFontMetrics

        metrics = QFontMetrics(fonts.font(fonts.LABEL_PX))
        text = self.caption if not self.message else ""
        width = max(10, self.width() - fonts.px(16))
        box = metrics.boundingRect(0, 0, width, 10_000,
                                   int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                                   text or "x")
        return box.height() + fonts.px(10)

    def _to_px(self, square: QRectF, x, y):
        """Head units (head circle radius 1, +y the nose) to pixels; the
        square holds the head with room for the nose and ears."""
        scale = square.width() / 2.0 / 1.15
        cx, cy = square.center().x(), square.center().y()
        return cx + np.asarray(x) * scale, cy - np.asarray(y) * scale

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        theme = self.ctx.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), _qcolor(theme.plot_background))
        square, bar = self._layout_rects()
        self._square = square
        fg = _qcolor(theme.plot_foreground)
        dim = _qcolor(theme.dim)
        # The map, clipped to the head.
        if self._image is not None:
            x0, y0 = self._to_px(square, -topomap.EXTENT, topomap.EXTENT)
            x1, y1 = self._to_px(square, topomap.EXTENT, -topomap.EXTENT)
            target = QRectF(float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            clip = QPainterPath()
            clip.addEllipse(target)
            p.save()
            p.setClipPath(clip)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(target, self._image)
            if self._contours:
                pen = QPen(_qcolor(theme.plot_foreground, 90))
                pen.setWidthF(1.0)
                p.setPen(pen)
                for segs in self._contours:
                    if not len(segs):
                        continue
                    xs = target.left() + segs[:, [0, 2]] * target.width()
                    ys = target.top() + segs[:, [1, 3]] * target.height()
                    p.drawLines([QLineF(a, b, c, d) for (a, c), (b, d) in zip(xs, ys)])
            p.restore()
        # The head, nose and ears.
        pen = QPen(fg)
        pen.setWidthF(max(1.0, fonts.px(15) / 10.0))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for part in ("head", "nose", "left_ear", "right_ear"):
            pts = self.outline.get(part)
            if pts is None or not len(pts):
                continue
            xs, ys = self._to_px(square, pts[:, 0], pts[:, 1])
            path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
            for x, y in zip(xs[1:], ys[1:]):
                path.lineTo(float(x), float(y))
            p.drawPath(path)
        # The sensors.
        if len(self.xy):
            xs, ys = self._to_px(square, self.xy[:, 0], self.xy[:, 1])
            # The dots follow the map's size: fixed, they crowded a small map.
            r = float(np.clip(square.width() * 0.007, 1.2, fonts.px(25) / 10.0))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qcolor(theme.plot_foreground, 150))
            for x, y in zip(xs, ys):
                p.drawEllipse(QPointF(float(x), float(y)), r, r)
            bad_pen = QPen(_qcolor(theme.token("error", "#f85149")))
            bad_pen.setWidthF(max(1.5, fonts.px(18) / 10.0))
            ring = QPen(_qcolor(theme.accent))
            ring.setWidthF(max(1.5, fonts.px(20) / 10.0))
            for k, pair in enumerate(self.pairs):
                x, y = float(xs[k]), float(ys[k])
                if any(n in self.bad for n in pair):
                    p.setPen(bad_pen)
                    d = r * 1.8
                    p.drawLine(QPointF(x - d, y - d), QPointF(x + d, y + d))
                    p.drawLine(QPointF(x - d, y + d), QPointF(x + d, y - d))
                if k == self._hover or (self.focus is not None and self.focus in pair):
                    p.setPen(ring)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawEllipse(QPointF(x, y), r * 2.6, r * 2.6)
            p.setPen(Qt.PenStyle.NoPen)
        # The colour bar.
        if self._image is not None and self._range is not None:
            paint_colour_bar(p, bar, self.lut(), self._range, self._ticks, self.unit, theme)
        # The caption, or the reason there is no map.
        p.setFont(fonts.font(fonts.LABEL_PX))
        caption_h = self._caption_height()
        caption = QRectF(fonts.px(8), self.height() - caption_h, self.width() - fonts.px(16),
                         caption_h - fonts.px(4))
        p.setPen(dim)
        if self.message:
            p.setPen(fg)
            p.drawText(QRectF(fonts.px(12), square.center().y() - fonts.px(40),
                              self.width() - fonts.px(24), fonts.px(80)),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                       self.message)
        elif self.caption:
            p.drawText(caption, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                       self.caption)
        p.end()

    # -- pointer -------------------------------------------------------------

    def sensor_at(self, x: float, y: float) -> Optional[int]:
        if not len(self.xy) or self._square.isEmpty():
            return None
        xs, ys = self._to_px(self._square, self.xy[:, 0], self.xy[:, 1])
        d = np.hypot(xs - x, ys - y)
        k = int(np.argmin(d))
        return k if d[k] <= fonts.px(10) else None

    def describe(self, k: int) -> str:
        name = " / ".join(self.pairs[k])
        value = self.values[k] if k < self.values.size else np.nan
        if not np.isfinite(value):
            return name
        return f"{name}: {self._fmt.format(value)} {self.unit}".rstrip()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        k = self.sensor_at(pos.x(), pos.y())
        if k != self._hover:
            self._hover = k
            self.update()
        if k is None:
            QToolTip.hideText()
        else:
            QToolTip.showText(event.globalPosition().toPoint(), self.describe(k), self)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover is not None:
            self._hover = None
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = event.position()
            k = self.sensor_at(pos.x(), pos.y())
            if k is not None:
                self.clicked.emit(tuple(self.pairs[k]))
                return
        super().mousePressEvent(event)


class SensorMapPanel(QWidget):
    """The header and the map, beside the traces."""

    def __init__(self, presenter, parent=None) -> None:
        super().__init__(parent)
        self.presenter = presenter
        self.ctx = presenter.ctx
        self.setObjectName("pane-dark")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        header = PanelHeader()
        header.setObjectName("viz-tracks-bar")
        title = QLabel("Sensors")
        title.setObjectName("viewer-meta-section")
        header.controls.addWidget(title)
        self.type_combo = QComboBox()
        self.type_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.type_combo.setToolTip("The channel type mapped: each type on its own, as QC "
                                   "judges them")
        self.type_combo.activated.connect(self._type_chosen)
        header.controls.addWidget(self.type_combo)
        self.value_combo = QComboBox()
        self.value_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.value_combo.setToolTip("What the map shows: the signal at the time cursor, or a "
                                    "QC measure of each channel (once QC has run)")
        self.value_combo.activated.connect(self._value_chosen)
        header.controls.addWidget(self.value_combo)
        self.canvas = TopomapCanvas(self.ctx)
        self.canvas.clicked.connect(self._sensor_clicked)
        self.stack = QStackedWidget()
        self.stack.addWidget(self.canvas)
        # The 3-D view, where a GPU can draw it: created now, with the
        # viewer (a GL widget added to a shown window makes Qt rebuild the
        # native window on Windows and Linux), drawn only when shown.
        from ..canvases.render import gpu_available

        self.view3d = None
        self.three_d_button = None
        self.view_button = QPushButton("View")
        self.view_button.setObjectName("tb-btn")
        self.view_button.setToolTip("Look from the front, a side, the back or the top")
        menu = popup_menu(self.view_button)
        for key, title in (("front", "Front"), ("left", "Left"), ("right", "Right"),
                           ("back", "Back"), ("top", "Top")):
            menu.addAction(title, lambda k=key: self.view3d.view_preset(k))
        menu.addSeparator()
        self.field_action = menu.addAction("Values on the helmet")
        self.field_action.setCheckable(True)
        self.field_action.setToolTip("Paint the mapped values over the helmet (for EEG, the "
                                     "head) between the sensors, as the map spreads them")
        self.field_action.toggled.connect(
            lambda on: self.ctx.run("traces.sensors", field=bool(on)))
        menu.setToolTipsVisible(True)
        self.view_button.setMenu(menu)
        self.view_button.setVisible(False)
        header.controls.addWidget(self.view_button)
        if gpu_available():
            from ..meeg3d import MeegView3D

            self.view3d = MeegView3D(self.ctx)
            self.view3d.clicked.connect(self._sensor_clicked)
            self.view3d.overlay = self._paint_overlay
            self.view3d.describe = self._describe_sensor
            self.stack.addWidget(self.view3d)
            self.three_d_button = header.add_corner(corner_button(
                "layout_3d", "3-D: the sensors around the head with the helmet and the "
                "digitised head; drag to turn, wheel to zoom, double-click to reset",
                checkable=True))
            self.three_d_button.toggled.connect(
                lambda on: self.ctx.run("traces.sensors", three_d=bool(on)))
        self.close_button = header.add_corner(corner_button(
            "close", "Hide the sensor map (M)"))
        self.close_button.clicked.connect(lambda: self.ctx.run("traces.sensors", value=False))
        self.header = header
        v.addWidget(header)
        v.addWidget(self.stack, 1)
        self._scenes: dict = {}
        self._layouts: Optional[SensorLayouts] = None
        self._layouts_of = None
        self._page = None
        self._page_key = None
        self._page_kind = None
        self._wanted_key = None
        self._generation = 0
        self.ctx.jobs.done.connect(self._on_job_done)
        self.ctx.jobs.failed.connect(self._on_job_failed)
        # A theme change recolours both views: the diverging table's middle
        # is the theme's card colour, the head points its dim colour.
        connect_while_alive(self.ctx.theme_hub.changed, self, lambda w, _t: w._retheme())

    def _retheme(self) -> None:
        self.canvas.refresh_theme()
        self.refresh()

    # -- what is placed ------------------------------------------------------

    def layouts(self) -> Optional[SensorLayouts]:
        src = self.presenter.source
        if src is None:
            return None
        if self._layouts_of is not src:
            self._layouts = SensorLayouts(src)
            self._layouts_of = src
            self._page = self._page_key = self._wanted_key = None
            self._page_kind = None
            self._scenes = {}
        return self._layouts

    def has_positions(self) -> bool:
        layouts = self.layouts()
        return bool(layouts is not None and layouts.kinds)

    def kind(self) -> Optional[str]:
        layouts = self.layouts()
        if layouts is None or not layouts.kinds:
            return None
        wanted = self.ctx.scene.traces.sensors_type
        return wanted if wanted in layouts.kinds else layouts.kinds[0]

    # -- the header ----------------------------------------------------------

    def _fill_combos(self, kind: str) -> None:
        from ....viz.compute.meeg_qc import type_label

        layouts = self.layouts()
        kinds = layouts.kinds if layouts is not None else []
        have = [self.type_combo.itemData(i) for i in range(self.type_combo.count())]
        if have != kinds:
            self.type_combo.clear()
            for k in kinds:
                self.type_combo.addItem(type_label(k), k)
        self.type_combo.setCurrentIndex(max(0, self.type_combo.findData(kind)))
        values = [("signal", "Signal at the cursor")]
        res = self.presenter.quality_result()
        if res is not None:
            channels = [c for c in res.get("channels", []) if c.get("type") == kind]
            for key, title, *_rest in topomap.MEASURES:
                if any(c.get(key) is not None for c in channels):
                    values.append((key, title))
        have = [self.value_combo.itemData(i) for i in range(self.value_combo.count())]
        if have != [k for k, _t in values]:
            self.value_combo.clear()
            for key, title in values:
                self.value_combo.addItem(title, key)
        shown = self.ctx.scene.traces.sensors_value
        self.value_combo.setCurrentIndex(max(0, self.value_combo.findData(shown)))

    def _type_chosen(self, _index: int) -> None:
        self.ctx.run("traces.sensors", ch_type=self.type_combo.currentData())

    def _value_chosen(self, _index: int) -> None:
        self.ctx.run("traces.sensors", show=self.value_combo.currentData())

    def _sensor_clicked(self, names: tuple) -> None:
        self.presenter.show_channel(names[0])

    # -- the map -------------------------------------------------------------

    def refresh(self) -> None:
        """Bring the map up to date with the scene (cheap when nothing it
        shows changed: the page is cached, the grid kept)."""
        if not self.isVisible():
            return
        src = self.presenter.source
        kind = self.kind()
        canvas = self.canvas
        if src is None or kind is None:
            canvas.set_layout([], np.zeros((0, 2)), {}, None)
            canvas.set_message("This recording has no sensor positions to map.")
            return
        layouts = self.layouts()
        entry = layouts.maps[kind]
        self._fill_combos(kind)
        canvas.set_layout(entry["pairs"], entry["xy"], entry["outline"], layouts.grid(kind))
        tr = self.ctx.scene.traces
        bads = set(tr.bads if tr.bads is not None else getattr(src, "bads", set()))
        canvas.bad = bads
        canvas.focus = tr.focus.channel if tr.focus is not None else None
        from ....viz.compute.meeg_qc import type_label

        label = type_label(kind) + (" (positions assumed from the names)"
                                    if entry["assumed"] else "")
        shown = tr.sensors_value
        if shown != "signal":
            self._map_measure(kind, entry, shown, label)
        else:
            self._map_signal(src, kind, entry, label)
        self._sync_3d(src, kind, entry, bads, canvas.focus)

    def _sync_3d(self, src, kind: str, entry: dict, bads: set, focus) -> None:
        """The 3-D view, when chosen: the same sensors, coloured by the same
        values with the same colour table."""
        # A view whose OpenGL could not start gives way to the map.
        three_d = bool(self.view3d is not None and self.ctx.scene.traces.sensors_3d
                       and not self.view3d.gl_error)
        if self.three_d_button is not None and self.three_d_button.isChecked() != three_d:
            self.three_d_button.blockSignals(True)
            self.three_d_button.setChecked(three_d)
            self.three_d_button.blockSignals(False)
        self.view_button.setVisible(three_d)
        self.stack.setCurrentWidget(self.view3d if three_d else self.canvas)
        if not three_d:
            return
        from ....viz.data.sensors import sensor_geometry
        from ....viz.meeg3d import build_scene

        if kind not in self._scenes:
            self._scenes[kind] = build_scene(sensor_geometry(src.raw.info), kind)
        scene = self._scenes[kind]
        view = self.view3d
        view.reserve_right = (self.canvas._bar_width() + fonts.px(16)
                              if self.canvas._range is not None else 0)
        view.set_scene(scene)
        view.bad, view.focus = bads, focus
        canvas = self.canvas
        by_name = {}
        for pair, value in zip(entry["pairs"], canvas.values):
            for name in pair:
                by_name[name] = value
        values = np.array([next((by_name[n] for n in name.split("/") if n in by_name), np.nan)
                           for name in scene.sensors.names], dtype=float)
        rgba = np.tile(np.array([*np.asarray(parse_colour(self.ctx.theme.dim)[:3]) / 255.0,
                                 1.0]), (len(values), 1))
        if canvas._range is not None and np.isfinite(values).any():
            lo, hi = canvas._range
            lut = canvas.lut() / 255.0
            finite = np.isfinite(values)
            index = np.clip(np.round((values[finite] - lo) / (hi - lo) * (len(lut) - 1)),
                            0, len(lut) - 1).astype(int)
            rgba[finite, :3] = lut[index]
        view.set_colours(rgba)
        # The values over the surface, in the same colours.
        show_field = bool(self.ctx.scene.traces.sensors_field)
        if self.field_action.isChecked() != show_field:
            self.field_action.blockSignals(True)
            self.field_action.setChecked(show_field)
            self.field_action.blockSignals(False)
        self.field_action.setText("Values on the head" if scene.surface_kind == "head"
                                  else "Values on the helmet")
        surface = None
        if show_field and canvas._range is not None:
            from ....viz.meeg3d import surface_field

            spread = surface_field(scene, values)
            if spread is not None:
                lo, hi = canvas._range
                lut = canvas.lut() / 255.0
                index = np.clip(np.round((spread - lo) / (hi - lo) * (len(lut) - 1)),
                                0, len(lut) - 1).astype(int)
                surface = np.c_[lut[index], np.full(len(spread), 0.85)]
                # The colour is in the field now, as on the map: the
                # sensors become neutral dots, which coloured ones blended
                # into it and vanished.
                neutral = np.asarray(parse_colour(self.ctx.theme.dim)[:3]) / 255.0
                view.set_colours(np.tile(np.r_[neutral, 1.0], (len(values), 1)))
        view.sensor_scale = 0.55 if surface is not None else 1.0
        view.set_surface_colours(surface)

    def _describe_sensor(self, name: str) -> str:
        """A 3-D sensor's name and value, as the map says it."""
        parts = name.split("/")
        for k, pair in enumerate(self.canvas.pairs):
            if parts[0] in pair:
                return self.canvas.describe(k)
        return " / ".join(parts)

    def _paint_overlay(self, p: QPainter, width: int, height: int) -> None:
        """Over the 3-D render: the map's colour bar and caption."""
        canvas, theme = self.canvas, self.ctx.theme
        if canvas._range is not None and canvas._ticks:
            side = min(width, height)
            bar = QRectF(width - canvas._bar_width() - fonts.px(4), height / 2 - side * 0.3,
                         fonts.px(12), side * 0.6)
            paint_colour_bar(p, bar, canvas.lut(), canvas._range, canvas._ticks, canvas.unit,
                             theme)
        text = canvas.message or canvas.caption
        if text:
            p.setFont(fonts.font(fonts.LABEL_PX))
            p.setPen(_qcolor(theme.dim))
            p.drawText(QRectF(fonts.px(8), height - fonts.px(40), width - fonts.px(16),
                              fonts.px(36)),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)

    def _map_measure(self, kind: str, entry: dict, key: str, label: str) -> None:
        res = self.presenter.quality_result()
        meta = {m[0]: m for m in topomap.MEASURES}
        if res is None or key not in meta:
            self.canvas.set_message("Run QC (Q) to map its measures.")
            return
        _key, title, unit, signed, _scale, _explain = meta[key]
        names = [n for pair in entry["pairs"] for n in pair]
        flat = topomap.measure_values(res["channels"], names, key)
        values, i = [], 0
        for pair in entry["pairs"]:
            chunk = flat[i:i + len(pair)]
            i += len(pair)
            finite = chunk[np.isfinite(chunk)]
            values.append(float(finite.mean()) if finite.size else np.nan)
        values = np.asarray(values)
        if not np.isfinite(values).any():
            self.canvas.set_message(f"QC gave no {title.lower()} for {label}.")
            return
        self.canvas.set_values(values, signed=signed, unit=unit, caption=f"{label}: {title}")

    def _map_signal(self, src, kind: str, entry: dict, label: str) -> None:
        from ....viz.compute.filters import FilterSpec

        tr = self.ctx.scene.traces
        t0 = float(tr.t0)
        t1 = min(float(src.duration), t0 + float(tr.width))
        names = [n for pair in entry["pairs"] for n in pair]
        indices = [src.ch_names.index(n) for n in names if n in src.ch_names]
        spec = FilterSpec(tr.hp, tr.lp, tr.notch)
        key = (id(src), kind, round(t0, 6), round(t1, 6), spec.hp, spec.lp, spec.notch)
        if key != self._page_key:
            if key != self._wanted_key:
                self._wanted_key = key
                self._generation += 1
                self.ctx.jobs.start("sensors", self._generation, page_signal, src, indices,
                                    t0, t1, spec)
            # Within one type the last page's map stays until the new one is
            # read (no flicker while scrolling); another type's map under
            # this type's sensors would be wrong, so that says it is reading.
            if self._page is None or self._page_kind != kind:
                self.canvas.set_message("Reading the page...")
            return
        # The cursor when it is on this page, else the page's middle: a
        # cursor elsewhere clamped to the page's edge would name a moment
        # it is not at.
        cursor = self.ctx.scene.cursor.time
        t = (float(cursor) - float(src.start_time)) if cursor is not None else None
        if t is None or not t0 <= t <= t1:
            t = (t0 + t1) / 2.0
        times, data = self._page["times"], self._page["data"]
        if not times.size:
            return
        i = int(np.clip(np.searchsorted(times, t), 0, times.size - 1))
        unit, factor = src.unit_for(kind)
        at = {n: float(data[k, i]) * factor for k, n in enumerate(names)}
        if kind == "grad":
            values = topomap.combine_pairs(at, entry["pairs"])
            signed, how = False, "root mean square of each pair"
        else:
            values = np.array([at.get(p[0], np.nan) for p in entry["pairs"]])
            signed, how = True, "against each channel's mean over the page"
        run_t = times[i] + float(src.start_time)
        self.canvas._fmt = "{:.3g}"
        self.canvas.set_values(values, signed=signed, unit=unit,
                               caption=f"{label} at {run_t:.3f} s, {how}")

    def _on_job_done(self, tag: str, generation: int, result) -> None:
        if tag != "sensors" or generation != self._generation:
            return
        self._page = result
        self._page_key = self._wanted_key
        self._page_kind = self._wanted_key[1] if self._wanted_key else None
        if result is None:
            self.canvas.set_message("Nothing to read on this page.")
            return
        self.refresh()

    def _on_job_failed(self, tag: str, generation: int, message: str) -> None:
        if tag == "sensors" and generation == self._generation:
            self._wanted_key = None
            self.canvas.set_message(f"Could not read the page: {message}")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802
        # A FlowBar gives each child its whole size hint, so a list wider
        # than a narrow panel was cut at its edge: capped, it elides instead.
        corner = self.header.corner.sizeHint().width()
        cap = max(fonts.px(80), self.width() - corner - fonts.px(40))
        for combo in (self.type_combo, self.value_combo):
            combo.setMaximumWidth(cap)
        super().resizeEvent(event)


__all__ = ["SensorLayouts", "SensorMapPanel", "TopomapCanvas", "page_signal",
           "paint_colour_bar"]
