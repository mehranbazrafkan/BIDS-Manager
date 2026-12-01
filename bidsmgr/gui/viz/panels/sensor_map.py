"""The sensor map beside the traces: where each sensor is, and a value spread
over the head (phase 5 of the qMRI/MEG plan; round 2 of the sensor maps).

A header like every viewer panel's (GUI_LOOK_AND_FEEL 4.1): the channel type
and what is mapped on the left; in the corner what the map shows explained,
the display options, the layout and hide. Under it the 2-D map, the 3-D view
or both, the map above (a splitter). The 2-D map is ONE painted widget (guard
8e: no widget per sensor): the topomap, contour lines, the head (or none),
the sensors (bad ones crossed, the one picked ringed, names on request), a
colour bar and a caption. What is mapped (``viz.compute.topomap.MEASURES``,
grouped by purpose):

* the signal at the time cursor, as the traces show it (their filters,
  each channel against its mean over the page), read on the job runner once
  per page and then picked at the cursor, so the map follows the cursor at
  the cost of an index;
* any QC measure the check gave this type: amplitude (STD, peak-to-peak and
  their robust z-scores, deviant segments), correlation, spectrum (line
  noise, aperiodic exponent and its fit, SNR against the empty room),
  physiology (the cardiac artefact) and geometry (distance to the scalp).

Every value uses ONE colour map, the user's (``SensorView.colormap``), in
both views. Planar gradiometers are mapped per location from each pair (the
root mean square of the signal, the mean of a measure); the 3-D view draws
every coil and colours each gradiometer by its own measure. Hover names a
sensor and its value; a click shows its channel on the traces, highlighted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QLabel, QPushButton, QToolTip, QVBoxLayout, QWidget,
)

from ....viz.compute import colormaps, topomap
from ....viz.theme import parse_colour
from .. import fonts
from ..bridge import connect_while_alive
from ..menus import popup_menu, submenu
from .panel_header import PanelHeader, corner_button

#: Contour lines drawn at most (at the colour bar's ticks).
CONTOURS = 6
#: How a 2-D map places the sensors, as the display menu names them.
OUTLINE_TITLES = (
    ("inside", "Sensors inside the head",
     "Every sensor drawn on the head: the system's layout fitted into the head circle."),
    ("around", "Sensors around the head, as placed",
     "Each sensor where it is around the head (a projection about the head's sphere): "
     "the lowest rows of a helmet fall outside the head circle, the map reaching them, as "
     "MNE draws MEG."),
    ("none", "Sensor layout, no head",
     "The system's own sensor layout with no head drawn, the map over the sensors' area. "
     "Seen from above, front at the top."),
)
#: The 3-D view's parts, as the display menu names them.
SHOW_TITLES = (
    ("sensors", "Sensors", "The MEG coils as tiles, the EEG electrodes as spheres."),
    ("all_meg", "Every MEG coil (magnetometer and gradiometers)",
     "At each location the magnetometer (a square) and its two planar gradiometers (bars "
     "along their gradients); the mapped type coloured, the other neutral."),
    ("helmet", "Helmet", "The inner surface of the MEG helmet, as MNE ships it for the "
     "system."),
    ("head", "Head", "A head fitted to the digitised points (for EEG, the surface the "
     "electrodes sit on)."),
    ("head_points", "Digitised head points", "The head shape points of the digitisation."),
    ("fiducials", "Fiducials (NAS, LPA, RPA)", "The nasion and the preauricular points, "
     "which define the head frame."),
    ("coils", "HPI coils", "The head position indicator coils, where they were digitised."),
    ("cube", "Orientation cube", "Right/left, anterior/posterior, superior/inferior, "
     "turning with the view."),
)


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


def swatch_icon(name: str, background: str, reverse: bool = False) -> QIcon:
    """A colour map's strip as a menu icon."""
    table = colormaps.sensor_lut(name, background, reverse)
    w, h = fonts.px(36), fonts.px(10)
    pos = np.linspace(0, len(table) - 1, w).astype(int)
    rgba = np.concatenate([np.repeat(table[pos][None, :, :], h, axis=0),
                           np.full((h, w, 1), 255, np.uint8)], axis=2)
    data = np.ascontiguousarray(rgba)
    img = QImage(data.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
    return QIcon(QPixmap.fromImage(img))


class SensorLayouts:
    """Per channel type, where its sensors are drawn and the map's grid,
    for one outline: worked out once per recording and outline (8 ms for
    the geometry, 2 ms for the layouts, 5 ms a grid, measured on a TRIUX
    recording)."""

    def __init__(self, src, outline: str = "inside") -> None:
        from ....viz.data.sensors import layout_2d, sensor_geometry

        self.src = src
        self.outline = outline
        self.kinds: list[str] = []
        self.maps: dict[str, dict] = {}
        self.geometry = None
        try:
            geometry = sensor_geometry(src.raw.info)
        except Exception:  # noqa: BLE001 - nothing placed: the map is not offered
            return
        self.geometry = geometry
        group = {s.name: s.group for s in geometry.sensors}
        for kind in geometry.kinds:
            layout = layout_2d(src.raw.info, kind, geometry, outline)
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
                               "labels": topomap.compact_names(pairs),
                               "assumed": bool(geometry.eeg_assumed and kind == "eeg"),
                               "grid": None}

    def grid(self, kind: str) -> topomap.TopoGrid:
        entry = self.maps[kind]
        if entry["grid"] is None:
            entry["grid"] = topomap.build_grid(
                ["/".join(p) for p in entry["pairs"]], entry["xy"],
                boundary=topomap.boundary_for(entry["xy"], self.outline))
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
        self.labels: list[str] = []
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
        self.show_names = False
        self.show_contours = True
        self.colormap = "rdbu"
        self.reverse = False
        self._hover: Optional[int] = None
        self._image: Optional[QImage] = None
        self._image_bytes = None
        self._range: Optional[tuple[float, float]] = None
        self._contours: list[np.ndarray] = []
        self._ticks: tuple = ()
        self._fmt = "{:.3g}"
        #: Where the map's square was drawn (for clicks).
        self._square = QRectF()

    # -- content -------------------------------------------------------------

    def set_layout(self, pairs, xy, outline, grid, labels=()) -> None:
        self.pairs, self.xy, self.outline, self.grid = list(pairs), np.asarray(xy), outline, grid
        self.labels = list(labels) if len(labels) == len(self.pairs) else \
            [" / ".join(p) for p in self.pairs]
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
        self._stale = False
        if rng is not None:
            lo, hi = rng
            ticks = nice_ticks(lo, hi, 4)
            # The range's own ends carry every digit ("0.6406"): labelled
            # only when the nice values between them are too few to read.
            inner = tuple(t for t in ticks if lo < t[0] < hi)
            self._ticks = inner if len(inner) >= 2 else ticks
        if rng is not None and self.grid is not None:
            if self.isHidden():
                # Only the 3-D view is shown: it needs the scale, not the
                # picture (6 ms a cursor move); drawn when the map shows.
                self._stale = True
            else:
                self._draw_image()
        self.update()

    def _draw_image(self) -> None:
        lo, hi = self._range
        img = self.grid.image(self.values)
        levels = [v for v, _t in self._ticks if lo < v < hi][:CONTOURS]
        self._contours = topomap.contour_segments(img, levels)
        self._image = self._colour(img, lo, hi)
        self._stale = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if getattr(self, "_stale", False) and self._range is not None and self.grid is not None:
            self._draw_image()

    def set_message(self, text: str) -> None:
        """No map, a sentence instead (nothing placed, QC not run, ...)."""
        self.message = text
        self._image, self._contours, self._ticks, self._range = None, [], (), None
        self.values = np.full(len(self.pairs), np.nan)
        self.update()

    def lut(self) -> np.ndarray:
        """The colour map every value uses (``SensorView.colormap``)."""
        return colormaps.sensor_lut(self.colormap, self.ctx.theme.plot_background,
                                    self.reverse)

    def colour_of(self, values) -> np.ndarray:
        """RGB (0 to 1) of ``values`` on the map's scale; NaN: NaN."""
        v = np.asarray(values, dtype=float)
        out = np.full(v.shape + (3,), np.nan)
        if self._range is None:
            return out
        lo, hi = self._range
        lut = self.lut() / 255.0
        finite = np.isfinite(v)
        index = np.clip(np.round((v[finite] - lo) / (hi - lo) * (len(lut) - 1)),
                        0, len(lut) - 1).astype(int)
        out[finite] = lut[index]
        return out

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

    def view_radius(self) -> float:
        """Head units from the centre to the map's square's edge: the map's
        boundary, or the head with its nose and ears when that is larger."""
        reach = 1.0
        if self.grid is not None and self.grid.boundary is not None and len(self.grid.boundary):
            reach = float(np.max(np.linalg.norm(self.grid.boundary, axis=1)))
        if self.outline:
            reach = max(reach, 1.12)
        return reach * 1.03

    def _layout_rects(self) -> tuple[QRectF, QRectF]:
        """The map's square and the colour bar."""
        pad = fonts.px(10)
        caption_h = self._caption_height()
        bar_w = self._bar_width() if self._ticks else 0
        w = self.width() - 2 * pad - bar_w
        h = self.height() - 2 * pad - caption_h
        side = max(10.0, float(min(w, h)))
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
        """Head units (head circle radius 1, +y the nose) to pixels."""
        scale = square.width() / 2.0 / self.view_radius()
        cx, cy = square.center().x(), square.center().y()
        return cx + np.asarray(x) * scale, cy - np.asarray(y) * scale

    def _polyline(self, square: QRectF, pts: np.ndarray, closed: bool) -> QPainterPath:
        xs, ys = self._to_px(square, pts[:, 0], pts[:, 1])
        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        if closed:
            path.closeSubpath()
        return path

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
        # The map, clipped to its boundary.
        if self._image is not None and self.grid is not None:
            e = float(self.grid.extent)
            x0, y0 = self._to_px(square, -e, e)
            x1, y1 = self._to_px(square, e, -e)
            target = QRectF(float(x0), float(y0), float(x1 - x0), float(y1 - y0))
            clip = self._polyline(square, self.grid.boundary, closed=True) \
                if self.grid.boundary is not None else QPainterPath()
            p.save()
            p.setClipPath(clip)
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            p.drawImage(target, self._image)
            if self._contours and self.show_contours:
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
            if not self.outline:
                # No head: the map's own edge, quietly.
                edge = QPen(_qcolor(theme.plot_foreground, 70))
                edge.setWidthF(1.0)
                p.setPen(edge)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(self._polyline(square, self.grid.boundary, closed=True))
        # The head, nose and ears.
        pen = QPen(fg)
        pen.setWidthF(max(1.0, fonts.px(15) / 10.0))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for part in ("head", "nose", "left_ear", "right_ear"):
            pts = self.outline.get(part)
            if pts is None or not len(pts):
                continue
            p.drawPath(self._polyline(square, pts, closed=False))
        # The sensors.
        if len(self.xy):
            self._paint_sensors(p, square)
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

    def dot_radius(self, square: QRectF) -> float:
        """The dots follow the map's size: fixed, they crowded a small map."""
        return float(np.clip(square.width() * 0.007, 1.2, fonts.px(25) / 10.0))

    def _paint_sensors(self, p: QPainter, square: QRectF) -> None:
        theme = self.ctx.theme
        xs, ys = self._to_px(square, self.xy[:, 0], self.xy[:, 1])
        r = self.dot_radius(square)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qcolor(theme.plot_foreground, 150))
        for x, y in zip(xs, ys):
            p.drawEllipse(QPointF(float(x), float(y)), r, r)
        if self.show_names:
            self._paint_names(p, xs, ys, r)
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

    def _paint_names(self, p: QPainter, xs, ys, r: float) -> None:
        """Each sensor's label under its dot, on a halo of the background so
        it reads over the map; one that would overlap a label already drawn
        is left out (its name stays in the tooltip)."""
        theme = self.ctx.theme
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        taken: list[QRectF] = []
        halo = _qcolor(theme.plot_background, 170)
        ink = _qcolor(theme.plot_foreground)
        self.names_drawn = 0
        for k, text in enumerate(self.labels):
            width = metrics.horizontalAdvance(text)
            rect = QRectF(float(xs[k]) - width / 2.0 - 2, float(ys[k]) + r + 1,
                          width + 4, metrics.height())
            if any(rect.intersects(t) for t in taken):
                continue
            taken.append(rect)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(halo)
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(ink)
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)
            self.names_drawn += 1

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
    """The header and the map (and/or the 3-D view), beside the traces."""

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
        # What is mapped: a button with a menu grouped by purpose (a combo
        # cannot carry headings), each choice explained in its tooltip.
        self.value_button = QPushButton()
        self.value_button.setObjectName("tb-btn")
        self.value_menu = popup_menu(self.value_button)
        self.value_menu.setToolTipsVisible(True)
        self.value_menu.aboutToShow.connect(self._fill_value_menu)
        self.value_button.setMenu(self.value_menu)
        header.controls.addWidget(self.value_button)
        self.info_button = header.add_corner(corner_button(
            "info", "What this map shows, how it is computed and how to read it"))
        self.info_button.clicked.connect(self.explain)
        self.display_button = header.add_corner(corner_button(
            "sensor_display", "Display: how the map places the sensors, names, the colour "
            "map, and what the 3-D view shows"))
        self.display_menu = popup_menu(self.display_button)
        self.display_menu.setToolTipsVisible(True)
        self.display_menu.aboutToShow.connect(self._fill_display_menu)
        self.display_button.setMenu(self.display_menu)
        self.canvas = TopomapCanvas(self.ctx)
        self.canvas.clicked.connect(self._sensor_clicked)
        # The map above the 3-D view in a splitter: one, the other or both.
        from ...widgets.splitter import Splitter

        self.split = Splitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.canvas)
        # The 3-D view, where a GPU can draw it: created now, with the
        # viewer (a GL widget added to a shown window makes Qt rebuild the
        # native window on Windows and Linux), drawn only when shown.
        from ..canvases.render import gpu_available

        self.view3d = None
        self.layout_button = None
        if gpu_available():
            from ..meeg3d import MeegView3D

            self.view3d = MeegView3D(self.ctx)
            self.view3d.clicked.connect(self._sensor_clicked)
            self.view3d.overlay = self._paint_overlay
            self.view3d.describe = self._describe_sensor
            self.split.addWidget(self.view3d)
            self.layout_button = header.add_corner(corner_button(
                "layout_3d", "The 2-D map, the 3-D view (the sensors around the head: drag "
                "to turn, wheel to zoom, double-click to reset), or both"))
            layout_menu = popup_menu(self.layout_button)
            layout_menu.setToolTipsVisible(True)
            self._layout_actions = {}
            for key, text, tip in (("map", "2-D map", "The topographic map"),
                                   ("3d", "3-D view", "The sensors around the head"),
                                   ("both", "Map above the 3-D view", "Both at once")):
                act = layout_menu.addAction(text, lambda k=key: self._set_view(layout=k))
                act.setCheckable(True)
                act.setToolTip(tip)
                self._layout_actions[key] = act
            self.layout_button.setMenu(layout_menu)
        self.close_button = header.add_corner(corner_button(
            "close", "Hide the sensor map (M)"))
        self.close_button.clicked.connect(lambda: self.ctx.run("traces.sensors", value=False))
        self.header = header
        v.addWidget(header)
        v.addWidget(self.split, 1)
        self._scenes: dict = {}
        self._layouts: Optional[SensorLayouts] = None
        self._layouts_key = None
        self._page = None
        self._page_key = None
        self._page_kind = None
        self._wanted_key = None
        self._generation = 0
        self._split_shape = None
        #: The participant's scalp from the T1w, once a coregistration is
        #: recorded: ``{"key", "state": reading|ready|none, "mesh"}``.
        self._mri: dict = {}
        self._mri_generation = 0
        self.ctx.jobs.done.connect(self._on_job_done)
        self.ctx.jobs.failed.connect(self._on_job_failed)
        # A theme change recolours both views: the "theme" colour map's
        # middle is the theme's card colour, the head points its dim colour.
        connect_while_alive(self.ctx.theme_hub.changed, self, lambda w, _t: w._retheme())

    def _retheme(self) -> None:
        self.canvas.refresh_theme()
        self.header.refresh_icons()
        if self.view3d is not None:
            self.view3d.retheme()
        self.refresh()

    @property
    def view(self):
        """The display options (``SensorView``)."""
        return self.ctx.scene.traces.sensor_view

    def _set_view(self, **changes) -> None:
        self.ctx.run("traces.sensor_view", **changes)

    # -- what is placed ------------------------------------------------------

    def layouts(self) -> Optional[SensorLayouts]:
        src = self.presenter.source
        if src is None:
            return None
        key = (id(src), self.view.outline)
        if self._layouts_key != key:
            if self._layouts is None or self._layouts.src is not src:
                self._page = self._page_key = self._wanted_key = None
                self._page_kind = None
                self._scenes = {}
                self._mri = {}
            self._layouts = SensorLayouts(src, self.view.outline)
            self._layouts_key = key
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

    def available_measures(self, kind: str) -> list:
        """The values this map can show for ``kind``: the signal, and every
        QC measure the check gave a channel of the type."""
        out = [topomap.SIGNAL]
        res = self.presenter.quality_result()
        if res is not None:
            channels = [c for c in res.get("channels", []) if c.get("type") == kind]
            for m in topomap.MEASURES[1:]:
                if any(c.get(m.key) is not None for c in channels):
                    out.append(m)
        return out

    def measure(self) -> topomap.Measure:
        """What the map shows now: the chosen value, even before QC has run
        (the map then says to run it), else the signal."""
        return topomap.BY_KEY.get(self.ctx.scene.traces.sensors_value, topomap.SIGNAL)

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
        measure = self.measure()
        self._value_title = measure.title
        self._elide_value()
        from ..panels.explain_popup import hover_text

        self.value_button.setToolTip(hover_text(measure.explain) or measure.title)

    def _fill_value_menu(self) -> None:
        """The values, under a heading per purpose; the current one ticked."""
        from ...combo_popup import menu_section
        from ..panels.explain_popup import hover_text

        menu = self.value_menu
        menu.clear()
        kind = self.kind()
        if kind is None:
            return
        current = self.measure().key
        measures = self.available_measures(kind)
        for group in topomap.GROUPS:
            members = [m for m in measures if m.group == group]
            if not members:
                continue
            menu_section(menu, group)
            for m in members:
                act = menu.addAction(m.title, lambda k=m.key: self.ctx.run("traces.sensors",
                                                                          show=k))
                act.setCheckable(True)
                act.setChecked(m.key == current)
                act.setToolTip(hover_text(m.explain) or m.title)
        if self.presenter.quality_result() is None:
            menu_section(menu, "Quality measures")
            note = menu.addAction("Run QC (Q) to map its measures")
            note.setEnabled(False)

    def _fill_display_menu(self) -> None:
        """How the map places the sensors, names, contours, the colour map;
        then the 3-D view's parts, its look and where it looks from."""
        from ...combo_popup import menu_section

        menu, view = self.display_menu, self.view
        menu.clear()
        menu_section(menu, "2-D map")
        for key, text, tip in OUTLINE_TITLES:
            act = menu.addAction(text, lambda k=key: self._set_view(outline=k))
            act.setCheckable(True)
            act.setChecked(view.outline == key)
            act.setToolTip(tip)
        contours = menu.addAction("Contour lines", lambda: self._set_view(
            contours=not self.view.contours))
        contours.setCheckable(True)
        contours.setChecked(view.contours)
        menu_section(menu, "Map and 3-D")
        names = menu.addAction("Channel names", lambda: self._set_view(names=not self.view.names))
        names.setCheckable(True)
        names.setChecked(view.names)
        names.setToolTip("Each sensor's channel name beside it (the shared prefix left out; "
                         "where names would overlap some are left out, all are in the "
                         "tooltips)")
        colours = submenu(menu, "Colour map")
        colours.setToolTipsVisible(True)
        background = self.ctx.theme.plot_background
        for key, text in colormaps.SENSOR_MAPS:
            act = colours.addAction(swatch_icon(key, background), text,
                                    lambda k=key: self._set_view(colormap=k))
            act.setCheckable(True)
            act.setChecked(view.colormap == key)
            if view.colormap == key:
                # With an icon the style draws no tick: the current map is
                # also in bold, so it reads as chosen.
                bold = act.font()
                bold.setBold(True)
                act.setFont(bold)
        colours.addSeparator()
        rev = colours.addAction("Reverse", lambda: self._set_view(reverse=not self.view.reverse))
        rev.setCheckable(True)
        rev.setChecked(view.reverse)
        if self.view3d is not None:
            self._fill_3d_menu(menu)
        if self.can_coregister():
            menu_section(menu, "Participant's MRI")
            if self.view3d is not None and self._mri.get("state") in ("ready", "reading"):
                scalp = menu.addAction("Scalp from the T1w", lambda: self._set_view(
                    mri=not self.view.mri))
                scalp.setCheckable(True)
                scalp.setChecked(view.mri)
                scalp.setToolTip("The participant's scalp from the T1w, placed by the "
                                 "coregistration recorded in the T1w's sidecar, instead of "
                                 "the head fitted to the digitised points")
            act = menu.addAction("Coregister with the T1w...", self.coregister)
            act.setToolTip("Fit the digitised fiducials and head points to the participant's "
                           "T1w, and save the fit as BIDS records it")

    def _fill_3d_menu(self, menu) -> None:
        from ...combo_popup import menu_section

        view = self.view
        menu_section(menu, "3-D view")
        scene = self._scene_now()
        has_both = bool(scene is not None and self._layouts is not None
                        and {"mag", "grad"} <= set(self._layouts.kinds))
        shown = submenu(menu, "Show")
        shown.setToolTipsVisible(True)
        for key, text, tip in SHOW_TITLES:
            if key == "all_meg" and not has_both:
                continue
            if key == "helmet" and (scene is None or scene.helmet is None):
                continue
            if key == "head" and (scene is None or scene.head is None):
                continue
            act = shown.addAction(text, lambda k=key: self._set_view(
                **{k: not getattr(self.view, k)}))
            act.setCheckable(True)
            act.setChecked(bool(getattr(view, key)))
            act.setToolTip(tip)
        surface = "head" if (scene is not None and scene.kind == "eeg") else "helmet"
        field = menu.addAction(f"Values on the {surface}", lambda: self._set_view(
            field=not self.view.field))
        field.setCheckable(True)
        field.setChecked(view.field)
        field.setToolTip(f"Paint the mapped values over the {surface} between the sensors, "
                         "as the map spreads them")
        opaque = menu.addAction("No transparency", lambda: self._set_view(
            opaque=not self.view.opaque))
        opaque.setCheckable(True)
        opaque.setChecked(view.opaque)
        opaque.setToolTip("The helmet drawn solid: what is behind it is hidden, so the view "
                          "cannot flip in depth while it turns")
        look = submenu(menu, "Look from")
        for key, text in (("front", "Front"), ("left", "Left"), ("right", "Right"),
                          ("back", "Back"), ("top", "Top")):
            look.addAction(text, lambda k=key: self.view3d.view_preset(k))

    def can_coregister(self) -> bool:
        """A recording placed in the head frame with its three fiducials."""
        layouts = self.layouts()
        geometry = layouts.geometry if layouts is not None else None
        return bool(geometry is not None and geometry.frame == "head"
                    and {"NAS", "LPA", "RPA"} <= set(geometry.landmarks))

    def coregister(self) -> None:
        """The coregistration dialog; a saved fit shows at once."""
        from ..coreg_dialog import CoregDialog
        from ...dialog_chrome import run_modal

        dialog = CoregDialog(self.presenter, parent=self.presenter.viewer)
        run_modal(dialog)
        if dialog.saved:
            self._mri = {}
            self.refresh()

    def _type_chosen(self, _index: int) -> None:
        self.ctx.run("traces.sensors", ch_type=self.type_combo.currentData())

    def _sensor_clicked(self, names: tuple) -> None:
        self.presenter.show_channel(names[0])

    def explain(self) -> None:
        """What the map shows, in the explanation popup under the button."""
        from ..panels.explain_popup import show

        measure = self.measure()
        show(self.info_button, measure.explain, title=measure.title,
             here=self.canvas.caption, fallback=measure.title)

    # -- the map -------------------------------------------------------------

    def _apply_layout(self) -> tuple[bool, bool]:
        """The map, the 3-D view or both, as chosen and as possible: returns
        which are shown."""
        layout = self.view.layout
        three_d_ok = bool(self.view3d is not None and not self.view3d.gl_error)
        want_map = layout in ("map", "both") or not three_d_ok
        want_3d = three_d_ok and layout in ("3d", "both")
        if self.canvas.isHidden() == want_map:
            self.canvas.setVisible(want_map)
        if self.view3d is not None and self.view3d.isHidden() == want_3d:
            self.view3d.setVisible(want_3d)
        if want_map and want_3d and self._split_shape != "both":
            half = max(1, self.split.height() // 2)
            self.split.setSizes([half, half])
        self._split_shape = "both" if (want_map and want_3d) else layout
        if self.layout_button is not None:
            shown = layout if three_d_ok else "map"
            icon = {"map": "sensor_map", "3d": "layout_3d", "both": "sensor_both"}[shown]
            if self.layout_button.property("viz_icon") != icon:
                from ... import icons

                self.layout_button.setIcon(icons.icon(icon))
                self.layout_button.setProperty("viz_icon", icon)
            for key, act in self._layout_actions.items():
                act.setChecked(key == shown)
        return want_map, want_3d

    def refresh(self) -> None:
        """Bring the views up to date with the scene (cheap when nothing they
        show changed: the page is cached, the grid kept)."""
        if not self.isVisible():
            return
        src = self.presenter.source
        kind = self.kind()
        canvas = self.canvas
        view = self.view
        canvas.colormap, canvas.reverse = view.colormap, view.reverse
        canvas.show_names, canvas.show_contours = view.names, view.contours
        self._apply_layout()
        if src is None or kind is None:
            canvas.set_layout([], np.zeros((0, 2)), {}, None)
            canvas.set_message("This recording has no sensor positions to map.")
            return
        layouts = self.layouts()
        entry = layouts.maps[kind]
        self._fill_combos(kind)
        canvas.set_layout(entry["pairs"], entry["xy"], entry["outline"], layouts.grid(kind),
                          entry["labels"])
        tr = self.ctx.scene.traces
        bads = set(tr.bads if tr.bads is not None else getattr(src, "bads", set()))
        canvas.bad = bads
        canvas.focus = tr.focus.channel if tr.focus is not None else None
        from ....viz.compute.meeg_qc import type_label

        label = type_label(kind) + (" (positions assumed from the names)"
                                    if entry["assumed"] else "")
        measure = self.measure()
        if measure.key != "signal":
            self._map_measure(src, kind, entry, measure, label)
        else:
            self._map_signal(src, kind, entry, label)
        self._sync_3d(src, kind, entry, bads, canvas.focus)

    def _scene_now(self):
        kind = self.kind()
        src = self.presenter.source
        if kind is None or src is None or self._layouts is None \
                or self._layouts.geometry is None:
            return None
        from ....viz.meeg3d import build_scene

        key = (kind, bool(self.view.all_meg))
        if key not in self._scenes:
            self._scenes[key] = build_scene(self._layouts.geometry, kind,
                                            all_meg=bool(self.view.all_meg))
        return self._scenes[key]

    def channel_values(self, kind: str) -> dict:
        """Each channel's value as the 3-D view colours it: a QC measure the
        channel's own (each gradiometer by itself), the signal per location
        as the map has it (a gradiometer pair: the root mean square)."""
        canvas = self.canvas
        out: dict = {}
        measure = self.measure()
        res = self.presenter.quality_result()
        if measure.key != "signal" and res is not None:
            names = [n for pair in self._layouts.maps[kind]["pairs"] for n in pair]
            _unit, factor = self.presenter.source.unit_for(kind)
            values = topomap.measure_values(res["channels"], names, measure.key, factor)
            return dict(zip(names, values))
        for pair, value in zip(canvas.pairs, canvas.values):
            for name in pair:
                out[name] = value
        return out

    def _sync_3d(self, src, kind: str, entry: dict, bads: set, focus) -> None:
        """The 3-D view, when shown: the same sensors, coloured by the same
        values with the same colour map."""
        if self.view3d is None or self.view3d.isHidden():
            return
        scene = self._scene_now()
        view = self.view3d
        sv = self.view
        # Its own colour bar only when the map (which has one) is not shown.
        view.reserve_right = (self.canvas._bar_width() + fonts.px(16)
                              if self.canvas._range is not None and self.canvas.isHidden()
                              else 0)
        view.set_scene(scene)
        view.bad, view.focus = bads, focus
        view.set_show(sensors=sv.sensors, helmet=sv.helmet, head=sv.head,
                      head_points=sv.head_points, fiducials=sv.fiducials, coils=sv.coils,
                      cube=sv.cube, names=sv.names, opaque=sv.opaque)
        items = scene.items
        by_name = self.channel_values(kind)
        values = np.array([next((by_name[n] for n in name.split("/") if n in by_name), np.nan)
                           for name in items], dtype=float)
        # The mapped type in the map's colours; the other type (every MEG
        # coil shown) and sensors without a value neutral.
        neutral = np.asarray(parse_colour(self.ctx.theme.dim)[:3]) / 255.0
        rgba = np.tile(np.r_[neutral, 1.0], (len(items), 1))
        kinds = ["eeg" if kind == "eeg" else kind] * len(scene.sensors.names) + \
            list(scene.tiles.kinds)
        mapped = np.array([k == kind for k in kinds], dtype=bool)
        colours = self.canvas.colour_of(values)
        ok = mapped & np.isfinite(colours[:, 0])
        rgba[ok, :3] = colours[ok]
        view.labels = self._labels_3d(scene)
        surface = None
        mesh = scene.field_surface
        if sv.field and self.canvas._range is not None and mesh is not None:
            from ....viz.meeg3d import FieldSpread

            # The sensors do not move: their spread over the surface is
            # worked out once per scene, then each cursor move is a sum.
            cache = self.__dict__.setdefault("_spread_cache", {})
            key = (id(scene), mapped.tobytes())
            if cache.get("key") != key or cache.get("scene") is not scene:
                cache.update(key=key, scene=scene,
                             spread=FieldSpread(mesh, scene.item_positions[mapped]))
            spread = cache["spread"].spread(values[mapped])
            if spread is not None:
                surface = np.c_[self.canvas.colour_of(spread),
                                np.full(len(spread), 1.0 if sv.opaque else 0.85)]
                if scene.kind == "eeg":
                    # The colour is in the field on the head now: electrodes
                    # in it vanished, so they become small dots in the ink
                    # colour (the head points are dimmer). MEG coils stand
                    # off the helmet and keep their colours.
                    rgba[:, :3] = np.asarray(parse_colour(
                        self.ctx.theme.plot_foreground)[:3]) / 255.0
        view.sensor_scale = 0.55 if (surface is not None and scene.kind == "eeg") else 1.0
        view.set_colours(rgba)
        view.set_surface_colours(surface)
        self._sync_mri(src, scene)

    def _sync_mri(self, src, scene) -> None:
        """The participant's scalp around the head, when a coregistration
        is recorded (the T1w's landmarks) and asked for: read once on the
        job runner, then placed by the fiducial fit."""
        import json

        from ....viz.bids import dataset_root, sidecar_for
        from ....viz.compute import coreg

        view = self.view3d
        mesh = None
        if self.view.mri and self.can_coregister():
            # Looked up once per recording (and again after a save): never
            # a file read on a cursor move.
            if "key" not in self._mri:
                root = self.presenter.viewer.current_root() or dataset_root(Path(src.path))
                t1w = coreg.t1w_for(Path(src.path), root)
                key = None
                if t1w is not None:
                    try:
                        meta = json.loads(sidecar_for(t1w).read_text(encoding="utf-8-sig"))
                    except (OSError, ValueError):
                        meta = {}
                    if meta.get("AnatomicalLandmarkCoordinates"):
                        key = str(t1w)
                if key is None:
                    self._mri = {"key": None, "state": "none"}
                else:
                    from ..coreg_dialog import read_scalp

                    self._mri_generation += 1
                    self._mri = {"key": key, "state": "reading"}
                    self.ctx.jobs.start("sensors.mri", self._mri_generation, read_scalp,
                                        Path(key))
            if self._mri.get("state") == "ready":
                mesh = self._mri["mesh"]
        if mesh is not None:
            theme = self.ctx.theme
            base = np.asarray(parse_colour(theme.plot_background)[:3], dtype=float)
            ink = np.asarray(parse_colour(theme.plot_foreground)[:3], dtype=float)
            mix = 0.55 if theme.dark else 0.62
            tone = tuple((base * mix + ink * (1 - mix)) / 255.0) + (1.0,)
            view.set_extra([(mesh, tone)])
            view.set_show(head=False)
        else:
            view.set_extra()

    def _mri_ready(self, result) -> None:
        """The T1w's scalp read: carried into the head frame by the fit of
        the digitised fiducials to the T1w's recorded ones."""
        from ....viz.compute import coreg
        from ....viz.meeg3d import Mesh

        geometry = self._layouts.geometry if self._layouts is not None else None
        landmarks = result["landmarks"]
        if geometry is None or len(landmarks) < 3:
            self._mri["state"] = "none"
            return
        trans = coreg.fit_fiducials(geometry.landmarks, landmarks,
                                    {n: 1.0 for n in coreg.FIDUCIALS})
        scalp = result["scalp"].mesh
        to_head = np.linalg.inv(trans)
        self._mri.update(state="ready", mesh=Mesh(coreg.apply(to_head, scalp.vertices),
                                                  scalp.triangles, "scalp"))

    def _labels_3d(self, scene) -> list[str]:
        """Each 3-D item's label, compact as the map's (once per scene)."""
        cache = self.__dict__.setdefault("_label_cache", {})
        if cache.get("scene") is not scene:
            groups = [(n,) for n in scene.items]
            cache.update(scene=scene,
                         labels=topomap.compact_names(groups) if groups else [])
        return cache["labels"]

    def _describe_sensor(self, name: str) -> str:
        """A 3-D sensor's name and value: a QC measure the channel's own, the
        signal as the map says it."""
        parts = name.split("/")
        measure = self.measure()
        kind = self.kind()
        if measure.key != "signal" and kind is not None and self._layouts is not None:
            value = self.channel_values(kind).get(parts[0])
            if value is not None and np.isfinite(value):
                return f"{name}: {self.canvas._fmt.format(value)} {self.canvas.unit}".rstrip()
            return name
        for k, pair in enumerate(self.canvas.pairs):
            if parts[0] in pair:
                return self.canvas.describe(k)
        return name

    def _paint_overlay(self, p: QPainter, width: int, height: int) -> None:
        """Over the 3-D render: the map's colour bar, and the caption when the
        map is not shown above it."""
        canvas, theme = self.canvas, self.ctx.theme
        if canvas._range is not None and canvas._ticks and canvas.isHidden():
            side = min(width, height)
            bar = QRectF(width - canvas._bar_width() - fonts.px(4), height / 2 - side * 0.3,
                         fonts.px(12), side * 0.6)
            paint_colour_bar(p, bar, canvas.lut(), canvas._range, canvas._ticks, canvas.unit,
                             theme)
        text = canvas.message or canvas.caption
        if text and canvas.isHidden():
            p.setFont(fonts.font(fonts.LABEL_PX))
            p.setPen(_qcolor(theme.dim))
            cube = self.view3d.cube_size() + fonts.px(12) if self.view.cube else fonts.px(8)
            p.drawText(QRectF(cube, height - fonts.px(40), width - cube - fonts.px(8),
                              fonts.px(36)),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)

    def _map_measure(self, src, kind: str, entry: dict, measure, label: str) -> None:
        res = self.presenter.quality_result()
        if res is None:
            self.canvas.set_message("Run QC (Q) to map its measures.")
            return
        unit, factor = src.unit_for(kind)
        names = [n for pair in entry["pairs"] for n in pair]
        flat = topomap.measure_values(res["channels"], names, measure.key, factor)
        values, i = [], 0
        for pair in entry["pairs"]:
            chunk = flat[i:i + len(pair)]
            i += len(pair)
            finite = chunk[np.isfinite(chunk)]
            values.append(float(finite.mean()) if finite.size else np.nan)
        values = np.asarray(values)
        if not np.isfinite(values).any():
            self.canvas.set_message(f"QC gave no {measure.title} for {label}.")
            return
        shown_unit = unit if measure.unit == topomap.SIGNAL_UNIT else measure.unit
        how = ", mean of each pair" if kind == "grad" else ""
        self.canvas._fmt = "{:.3g}"
        self.canvas.set_values(values, signed=measure.signed, unit=shown_unit,
                               caption=f"{label}: {measure.title}{how}")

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
                               caption=f"{label}: amplitude at {run_t:.3f} s, {how}")

    def _on_job_done(self, tag: str, generation: int, result) -> None:
        if tag == "sensors.mri" and generation == self._mri_generation:
            self._mri_ready(result)
            self.refresh()
            return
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
        if tag == "sensors.mri" and generation == self._mri_generation:
            self._mri["state"] = "none"
            return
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
        self.type_combo.setMaximumWidth(cap)
        self.value_button.setMaximumWidth(cap)
        self._elide_value()
        super().resizeEvent(event)

    def _elide_value(self) -> None:
        """The value button's title, elided to the room it has (the whole
        title is in its tooltip and its menu)."""
        title = getattr(self, "_value_title", "")
        room = self.value_button.maximumWidth() - fonts.px(34)
        metrics = self.value_button.fontMetrics()
        text = metrics.elidedText(title, Qt.TextElideMode.ElideRight, max(room, fonts.px(40)))
        if self.value_button.text() != text:
            self.value_button.setText(text)


__all__ = ["OUTLINE_TITLES", "SHOW_TITLES", "SensorLayouts", "SensorMapPanel",
           "TopomapCanvas", "page_signal", "paint_colour_bar", "swatch_icon"]
