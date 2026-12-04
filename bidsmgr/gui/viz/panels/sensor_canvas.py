"""The painted 2-D sensor map (rounds 3 and 4 of the sensor maps), one
widget for every sensor (guard 8e). Three ways to show values:

* **field**: one channel type's values spread over the head between the
  sensors (Clough-Tocher, ``viz.compute.topomap``), contour lines, the head
  (or none), the sensors as markers;
* **boxes**: each sensor location a box, one cell per channel (a Neuromag
  location: its two gradiometers side by side above its magnetometer), each
  cell its own channel's value on its type's colour scale;
* **dots**: the same cells as dots, each its channel's value, on any outline
  (how both MEG types are drawn on a head: a field cannot mix two units).

Boxes and dots can lie on their brain regions, drawn as translucent ZONES
(the map divided between the locations, each region's share filled in its
colour), with a legend.

One colour map for every value (``SensorView.colormap``); one colour bar per
type shown. A marker on a colour map is the same in every theme: a light dot
ringed in black, so it reads over any colour. Bad channels are crossed (on a
dark halo), the highlighted one ringed; hover names a sensor and its value, a
click shows its channel on the traces. The wheel zooms about the pointer, a
drag pans once zoomed, a double-click fits; the colour bars and the caption
stay where they are. Names that do not fit their sensors give way to their
location's name, and a corner note says how to read them all.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap, QPolygonF, QTransform,
)
from PyQt6.QtWidgets import QToolTip, QWidget

from ....viz.compute import colormaps, topomap
from ....viz.theme import parse_colour
from .. import fonts

#: Contour lines drawn at most (at the colour bar's ticks).
CONTOURS = 6
#: A sensor's marker over a colour map, the same in every theme: a light dot
#: ringed in black reads over every colour of every map (the theme's ink was
#: white on a dark theme and vanished in a map's pale middle).
MARKER_FILL = "#f2f2f2"
MARKER_EDGE = "#000000"
#: The 2-D map's zoom: at most this many times the fitted view, a wheel
#: notch this factor.
ZOOM_MAX = 12.0
ZOOM_STEP = 1.15
#: A brain region's zone: its colour at this opacity (0 to 255), on a dark
#: and on a light theme, its edge at the second.
ZONE_ALPHA = {True: (72, 160), False: (50, 140)}


def _qcolor(value: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(*parse_colour(value))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


@dataclass(frozen=True)
class Scale:
    """One colour scale: the values of one channel type."""

    kind: str
    #: Its name over the colour bar when several are shown ("mag", "grad").
    title: str
    unit: str
    signed: bool
    lo: float
    hi: float
    ticks: tuple = ()


def make_scale(kind: str, title: str, unit: str, signed: bool, values) -> Optional[Scale]:
    """A scale for ``values`` (symmetric about zero when signed), its ticks
    the nice values inside the range; None without a finite value."""
    from ....viz.colorbar import nice_ticks

    rng = topomap.symmetric_range(values) if signed else topomap.value_range(values)
    if rng is None:
        return None
    lo, hi = rng
    ticks = nice_ticks(lo, hi, 4)
    # The range's own ends carry every digit ("0.6406"): labelled only when
    # the nice values between them are too few to read.
    inner = tuple(t for t in ticks if lo < t[0] < hi)
    return Scale(kind, title, unit, signed, float(lo), float(hi),
                 inner if len(inner) >= 2 else tuple(ticks))


def paint_colour_bar(p: QPainter, bar: QRectF, lut: np.ndarray, scale: Scale, theme,
                     title: str = "") -> None:
    """A vertical colour bar in ``bar`` with its ticks on the right and its
    unit (and ``title``) above: the map's, and the 3-D view's over its render."""
    strip = lut[::-1][:, None, :]
    rgba = np.concatenate([strip, np.full(strip.shape[:2] + (1,), 255, np.uint8)], axis=2)
    data = np.ascontiguousarray(rgba, dtype=np.uint8)
    img = QImage(data.data, 1, len(lut), 4, QImage.Format.Format_RGBA8888)
    p.drawImage(bar, img)
    p.setPen(QPen(_qcolor(theme.plot_foreground, 120)))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(bar)
    p.setFont(fonts.font(fonts.SMALL_PX))
    lo, hi = scale.lo, scale.hi
    p.setPen(_qcolor(theme.plot_foreground))
    metrics = p.fontMetrics()
    for value, text in scale.ticks:
        if not lo <= value <= hi:
            continue
        y = bar.bottom() - (value - lo) / (hi - lo) * bar.height()
        p.drawLine(QPointF(bar.right(), y), QPointF(bar.right() + fonts.px(4), y))
        p.drawText(QPointF(bar.right() + fonts.px(6), y + metrics.ascent() / 2.0 - 1), text)
    head = " ".join(t for t in (title, scale.unit) if t)
    if head:
        p.drawText(QRectF(bar.left() - fonts.px(30), bar.top() - fonts.px(22),
                          bar.width() + fonts.px(60), fonts.px(18)),
                   Qt.AlignmentFlag.AlignCenter, head)


def bar_width(scale: Scale, metrics) -> int:
    """The room one colour bar with its ticks takes."""
    widest = max((metrics.horizontalAdvance(t) for _v, t in scale.ticks), default=0)
    title = metrics.horizontalAdvance(" ".join(t for t in (scale.title, scale.unit) if t))
    return max(fonts.px(12) + fonts.px(6) + widest + fonts.px(8),
               title // 2 + fonts.px(14))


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


def lobe_colour(theme, lobe: str) -> str:
    """A brain region's colour: the plot series, which each theme keeps
    apart (colour-blind readers included)."""
    return theme.series(topomap.LOBES.index(lobe) if lobe in topomap.LOBES else 5)


#: One row of the region legend, and the gap between its entries.
LEGEND_ROW_PX = 18
LEGEND_GAP_PX = 24


def legend_rows(lobes, width: float, metrics) -> list[list[str]]:
    """The legend's entries in rows that fit ``width`` (a narrow panel cut
    the last ones off: round 5)."""
    rows: list[list[str]] = [[]]
    used = 0.0
    room = max(1.0, width - fonts.px(16))
    for lobe in lobes:
        w = fonts.px(16) + metrics.horizontalAdvance(lobe.capitalize())
        if rows[-1] and used + fonts.px(LEGEND_GAP_PX) - fonts.px(8) + w > room:
            rows.append([])
            used = 0.0
        if rows[-1]:
            used += fonts.px(LEGEND_GAP_PX) - fonts.px(8)
        rows[-1].append(lobe)
        used += w
    return rows if rows[0] else []


def legend_height(lobes, width: float) -> int:
    """The height the region legend takes in ``width``."""
    from PyQt6.QtGui import QFontMetrics

    if not lobes:
        return 0
    metrics = QFontMetrics(fonts.font(fonts.SMALL_PX))
    return len(legend_rows(lobes, width, metrics)) * fonts.px(LEGEND_ROW_PX) + fonts.px(4)


def paint_region_legend(p: QPainter, theme, lobes, rect: QRectF,
                        chosen=None) -> list[tuple[QRectF, str]]:
    """The brain regions, rows centred in ``rect`` (wrapped where they do
    not fit), each swatch filled as its zone is; with regions ``chosen``
    (shown alone in the traces), the others dimmed. Returns where each entry
    is (a click on one shows its channels)."""
    fill_alpha, edge_alpha = ZONE_ALPHA[bool(theme.dark)]
    p.setFont(fonts.font(fonts.SMALL_PX))
    metrics = p.fontMetrics()
    gap = fonts.px(LEGEND_GAP_PX)
    chosen = set(chosen or [])
    hits: list[tuple[QRectF, str]] = []
    y = rect.top()
    for row in legend_rows(lobes, rect.width(), metrics):
        total = sum(metrics.horizontalAdvance(lobe.capitalize()) + gap for lobe in row) - \
            fonts.px(8)
        x = max(rect.left() + fonts.px(8), rect.center().x() - total / 2.0)
        for lobe in row:
            dim = bool(chosen) and lobe not in chosen
            colour = lobe_colour(theme, lobe)
            text = lobe.capitalize()
            swatch = QRectF(x, y + fonts.px(2), fonts.px(12), fonts.px(11))
            pen = QPen(_qcolor(colour, edge_alpha // (3 if dim else 1)))
            pen.setWidthF(1.0)
            p.setPen(pen)
            # Twice the zone's opacity: a small swatch reads paler.
            p.setBrush(_qcolor(colour, min(255, fill_alpha * 2) // (3 if dim else 1)))
            p.drawRoundedRect(swatch, 2, 2)
            p.setFont(fonts.font(fonts.SMALL_PX, bold=lobe in chosen))
            p.setPen(_qcolor(theme.dim if lobe not in chosen else theme.plot_foreground,
                             110 if dim else 255))
            p.drawText(QPointF(x + fonts.px(16), y + fonts.px(3) + metrics.ascent() - 1),
                       text)
            width = fonts.px(16) + metrics.horizontalAdvance(text)
            hits.append((QRectF(x - fonts.px(3), y - fonts.px(2), width + fonts.px(6),
                                fonts.px(LEGEND_ROW_PX)), lobe))
            x += metrics.horizontalAdvance(text) + gap
        y += fonts.px(LEGEND_ROW_PX)
    return hits


def paint_cross(p: QPainter, rect: QRectF, theme, width: float) -> None:
    """A bad channel's cross over ``rect``: the error colour on a dark halo,
    so it reads over any value's colour (red on a red cell did not)."""
    halo = QPen(QColor(0, 0, 0, 170))
    halo.setWidthF(width + 2.0)
    halo.setCapStyle(Qt.PenCapStyle.RoundCap)
    ink = QPen(_qcolor(theme.token("error", "#f85149")))
    ink.setWidthF(width)
    ink.setCapStyle(Qt.PenCapStyle.RoundCap)
    for pen in (halo, ink):
        p.setPen(pen)
        p.drawLine(rect.topLeft(), rect.bottomRight())
        p.drawLine(rect.bottomLeft(), rect.topRight())


def paint_note(p: QPainter, at: QPointF, lines: list[str], theme) -> QRectF:
    """Small lines of advice on a halo, from ``at`` (top left): the zoom and
    the names left out, in a corner of the map."""
    p.setFont(fonts.font(fonts.SMALL_PX))
    metrics = p.fontMetrics()
    pad = fonts.px(5)
    width = max(metrics.horizontalAdvance(t) for t in lines) + 2 * pad
    height = metrics.height() * len(lines) + pad
    box = QRectF(at.x(), at.y(), width, height)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(_qcolor(theme.plot_background, 215))
    p.drawRoundedRect(box, fonts.px(5), fonts.px(5))
    p.setPen(_qcolor(theme.dim))
    for k, text in enumerate(lines):
        p.drawText(QPointF(box.left() + pad, box.top() + pad / 2.0 + metrics.ascent()
                           + k * metrics.height()), text)
    return box


class TopomapCanvas(QWidget):
    """The painted map."""

    #: A sensor was clicked: its channel names (a gradiometer pair: two).
    clicked = pyqtSignal(tuple)
    #: A region of the legend was clicked: its lobe (round 5: its channels
    #: alone in the traces).
    region_clicked = pyqtSignal(str)

    def __init__(self, ctx, parent=None) -> None:
        super().__init__(parent)
        self.ctx = ctx
        self.setMouseTracking(True)
        self.setMinimumSize(fonts.px(120), fonts.px(120))
        # The field.
        self.pairs: list[tuple[str, ...]] = []
        self.labels: list[str] = []
        self.xy = np.zeros((0, 2))
        self.outline: dict = {}
        self.grid: Optional[topomap.TopoGrid] = None
        self.values = np.zeros(0)
        # The boxes (or their cells as dots).
        self.boxes: list[topomap.Box] = []
        self.style = "boxes"
        self.box_labels: dict[str, str] = {}
        self.channel_values: dict[str, float] = {}
        self.channel_kind: dict[str, str] = {}
        #: Each channel's sensor in words (``viz.data.sensors.sensor_words``):
        #: said when it is hovered.
        self.sensor_words: dict[str, str] = {}
        self.regions: Optional[dict] = None
        #: The lobes shown alone in the traces (the legend marks them), and
        #: where the legend's entries were painted.
        self.chosen_regions: list[str] = []
        self._legend_hits: list = []
        # Either.
        self.scales: list[Scale] = []
        self.caption = ""
        self.message = ""
        self.bad: set[str] = set()
        self.focus: Optional[str] = None
        self.show_names = False
        self.show_contours = True
        self.colormap = "rdbu"
        self.reverse = False
        #: Names painted, and names that did not fit (their location named
        #: instead, or left out), at the last paint.
        self.names_drawn = 0
        self.names_left_out = 0
        #: The view: zoom (1 = fitted) and the head point at the centre.
        self.zoom = 1.0
        self.pan = np.zeros(2)
        self._hover = None
        self._image: Optional[QImage] = None
        self._image_bytes = None
        self._contours: list[np.ndarray] = []
        self._stale = False
        self._fmt = "{:.3g}"
        self._boxes_source = None
        self._zones: list = []
        self._zones_key = None
        self._radius = 1.0
        self._radius_key = None
        #: Each box's cell rectangles in pixels, worked out once per paint.
        self._cell_px: list[list[QRectF]] = []
        self._press: Optional[QPointF] = None
        self._pan_start = np.zeros(2)
        self._dragging = False
        #: Where the map's square and its area were drawn (for the pointer).
        self._square = QRectF()
        self._area = QRectF()

    # -- content -------------------------------------------------------------

    @property
    def mode(self) -> str:
        """``field``, ``boxes`` or ``dots``."""
        return self.style if self.boxes else "field"

    @property
    def scale(self) -> Optional[Scale]:
        """The single scale of a field (the first of the boxes' scales)."""
        return self.scales[0] if self.scales else None

    @property
    def unit(self) -> str:
        return self.scale.unit if self.scale else ""

    @property
    def signed(self) -> bool:
        return bool(self.scale and self.scale.signed)

    def scale_of(self, kind: Optional[str]) -> Optional[Scale]:
        for s in self.scales:
            if s.kind == kind:
                return s
        return self.scale

    def set_layout(self, pairs, xy, outline, grid, labels=()) -> None:
        """The field's sensors (locations), their head outline and grid."""
        self.pairs, self.xy, self.outline, self.grid = list(pairs), np.asarray(xy), outline, grid
        self.labels = list(labels) if len(labels) == len(self.pairs) else \
            [" / ".join(p) for p in self.pairs]
        self._hover = None

    def set_values(self, values, *, scale: Scale, caption: str) -> None:
        """A field: ``values`` (one per location) spread over the head."""
        self.message = ""
        self.boxes = []
        self._boxes_source = None
        self.values = np.asarray(values, dtype=float)
        self.scales = [scale]
        self.caption = caption
        self._image, self._contours = None, []
        self._stale = False
        if self.grid is not None:
            if self.isHidden():
                # Only the 3-D view is shown: it needs the scale, not the
                # picture (6 ms a cursor move); drawn when the map shows.
                self._stale = True
            else:
                self._draw_image()
        self.update()

    def set_boxes(self, boxes, values: dict, kinds: dict, scales: list[Scale], *,
                  regions: Optional[dict], caption: str, labels: Optional[dict] = None,
                  outline: Optional[dict] = None, style: str = "boxes") -> None:
        """Boxes (or their cells as dots, ``style``): each channel's own
        value on its type's scale. ``boxes`` is kept as given (the layout's
        own list), so its zones are worked out once."""
        self.message = ""
        self._boxes_source = boxes
        self.boxes = list(boxes)
        self.style = style
        self.channel_values = dict(values)
        self.channel_kind = dict(kinds)
        self.scales = [s for s in scales if s is not None]
        self.regions = regions
        self.caption = caption
        self.box_labels = dict(labels or {})
        if outline is not None:
            self.outline = outline
        self._image, self._contours, self._stale = None, [], False
        self.update()

    def set_message(self, text: str) -> None:
        """No map, a sentence instead (nothing placed, QC not run, ...)."""
        self.message = text
        self._image, self._contours, self.scales = None, [], []
        self.values = np.full(len(self.pairs), np.nan)
        self.channel_values = {}
        self.update()

    def fit(self) -> None:
        """The whole map in view again (zoom 1, centred)."""
        if self.zoom != 1.0 or self.pan.any():
            self.zoom = 1.0
            self.pan = np.zeros(2)
            self.update()

    def _draw_image(self) -> None:
        scale = self.scale
        img = self.grid.image(self.values)
        levels = [v for v, _t in scale.ticks if scale.lo < v < scale.hi][:CONTOURS]
        self._contours = topomap.contour_segments(img, levels)
        self._image = self._colour(img, scale.lo, scale.hi)
        self._stale = False

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._stale and self.scale is not None and self.grid is not None and not self.boxes:
            self._draw_image()

    def lut(self) -> np.ndarray:
        """The colour map every value uses (``SensorView.colormap``)."""
        return colormaps.sensor_lut(self.colormap, self.ctx.theme.plot_background,
                                    self.reverse)

    def colour_of(self, values, scale: Optional[Scale] = None) -> np.ndarray:
        """RGB (0 to 1) of ``values`` on ``scale`` (the map's by default);
        NaN where a value is missing."""
        scale = scale or self.scale
        v = np.asarray(values, dtype=float)
        out = np.full(v.shape + (3,), np.nan)
        if scale is None:
            return out
        lut = self.lut() / 255.0
        finite = np.isfinite(v)
        index = np.clip(np.round((v[finite] - scale.lo) / (scale.hi - scale.lo)
                                 * (len(lut) - 1)), 0, len(lut) - 1).astype(int)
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
        if not self.boxes and self.scale is not None and self.grid is not None \
                and not self.isHidden():
            self._draw_image()
        self.update()

    # -- geometry ------------------------------------------------------------

    def bars_width(self) -> int:
        """The room the colour bars take on the right."""
        if not self.scales or self.message:
            return 0
        metrics = self.fontMetrics()
        return sum(bar_width(s, metrics) for s in self.scales) + fonts.px(6) * (
            len(self.scales) - 1)

    def view_radius(self) -> float:
        """Head units from the centre to the fitted square's edge: the map's
        boundary or the boxes, or the head with its nose and ears when that
        is larger. Worked out once per layout: every pixel of a paint asks."""
        key = (id(self._boxes_source), len(self.boxes), id(self.grid), bool(self.outline))
        if self._radius_key == key:
            return self._radius
        self._radius_key = key
        self._radius = self._view_radius()
        return self._radius

    def _view_radius(self) -> float:
        reach = 1.0
        if self.boxes:
            reach = max(max(abs(b.centre[0]), abs(b.centre[1])) + b.side * 0.75
                        for b in self.boxes)
        elif self.grid is not None and self.grid.boundary is not None \
                and len(self.grid.boundary):
            reach = float(np.max(np.linalg.norm(self.grid.boundary, axis=1)))
        if self.outline:
            reach = max(reach, 1.12)
        return reach * 1.03

    def _legend_lobes(self) -> list[str]:
        """The regions the boxes shown lie in, front to back."""
        if not (self.boxes and self.regions):
            return []
        shown = {n for box in self.boxes for n in box.channels}
        present = {lobe for name, (_side, lobe) in self.regions.items() if name in shown}
        return [lobe for lobe in topomap.LOBES if lobe in present]

    def _legend_height(self) -> int:
        lobes = self._legend_lobes()
        return legend_height(lobes, self.width()) + fonts.px(2) if lobes else 0

    def _layout_rects(self) -> tuple[QRectF, QRectF, QRectF]:
        """The map's area (what a zoomed map may fill), its fitted square,
        and the colour bars' area beside the square."""
        pad = fonts.px(10)
        caption_h = self._caption_height() + self._legend_height()
        bars = self.bars_width()
        w = self.width() - 2 * pad - bars - (fonts.px(10) if bars else 0)
        h = self.height() - 2 * pad - caption_h
        side = max(10.0, float(min(w, h)))
        left = pad + (w - side) / 2.0
        top = pad + (h - side) / 2.0
        square = QRectF(left, top, side, side)
        bars_rect = QRectF(square.right() + fonts.px(10), top + side * 0.15, bars, side * 0.7)
        # Zoomed, the map stops short of the colour bars' titles (centred
        # on each bar, they reach 30 px to its left).
        reach = fonts.px(34) if self.zoom > 1.0 + 1e-9 else fonts.px(4)
        right = bars_rect.left() - reach if bars else self.width() - pad
        area = QRectF(pad, pad, max(10.0, right - pad), max(10.0, float(h)))
        return area, square, bars_rect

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

    def _px_per_unit(self, square: QRectF) -> float:
        return square.width() / 2.0 / self.view_radius() * self.zoom

    def _to_px(self, square: QRectF, x, y):
        """Head units (head circle radius 1, +y the nose) to pixels, at the
        zoom and pan."""
        scale = self._px_per_unit(square)
        cx, cy = square.center().x(), square.center().y()
        return (cx + (np.asarray(x) - self.pan[0]) * scale,
                cy - (np.asarray(y) - self.pan[1]) * scale)

    def _to_head(self, square: QRectF, x: float, y: float) -> np.ndarray:
        scale = self._px_per_unit(square)
        c = square.center()
        return np.array([(x - c.x()) / scale + self.pan[0], -(y - c.y()) / scale + self.pan[1]])

    def _transform(self, square: QRectF) -> QTransform:
        """Head units to pixels as a transform (for paths built once)."""
        s = self._px_per_unit(square)
        c = square.center()
        return QTransform(s, 0.0, 0.0, -s, c.x() - s * self.pan[0], c.y() + s * self.pan[1])

    def _rect(self, square: QRectF, cell) -> QRectF:
        x0, y0, x1, y1 = cell
        (ax, bx), (ay, by) = self._to_px(square, [x0, x1], [y1, y0])
        return QRectF(float(ax), float(ay), float(bx - ax), float(by - ay))

    def _box_rect(self, square: QRectF, box) -> QRectF:
        h = box.side / 2.0
        return self._rect(square, (box.centre[0] - h, box.centre[1] - h,
                                   box.centre[0] + h, box.centre[1] + h))

    def _polyline(self, square: QRectF, pts: np.ndarray, closed: bool) -> QPainterPath:
        xs, ys = self._to_px(square, pts[:, 0], pts[:, 1])
        path = QPainterPath(QPointF(float(xs[0]), float(ys[0])))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(float(x), float(y))
        if closed:
            path.closeSubpath()
        return path

    def _clamp_pan(self) -> None:
        reach = self.view_radius()
        self.pan = np.clip(self.pan, -reach, reach)
        if self.zoom <= 1.0 + 1e-9:
            self.zoom, self.pan = 1.0, np.zeros(2)

    # -- painting -----------------------------------------------------------

    def paintEvent(self, event) -> None:  # noqa: N802
        theme = self.ctx.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), _qcolor(theme.plot_background))
        area, square, bars = self._layout_rects()
        self._square, self._area = square, area
        self.names_drawn = self.names_left_out = 0
        fg = _qcolor(theme.plot_foreground)
        # What the zoom enlarges stays in the map's area: never under the
        # colour bars or over the caption.
        p.save()
        p.setClipRect(area)
        if not self.message and self._image is not None and self.grid is not None \
                and not self.boxes:
            self._paint_field(p, square)
        if not self.message and self.boxes and self.regions:
            self._paint_zones(p, square)
        self._paint_outline(p, square)
        if not self.message:
            if self.boxes:
                self._paint_boxes(p, square)
            elif len(self.xy):
                self._paint_dots(p, square)
        p.restore()
        if not self.message and self.scales:
            self._paint_bars(p, bars)
        if self.boxes and self.regions and not self.message:
            self._paint_legend(p)
        self._paint_corner_note(p, area)
        p.setFont(fonts.font(fonts.LABEL_PX))
        caption_h = self._caption_height()
        caption = QRectF(fonts.px(8), self.height() - caption_h, self.width() - fonts.px(16),
                         caption_h - fonts.px(4))
        if self.message:
            p.setPen(fg)
            p.drawText(QRectF(fonts.px(12), square.center().y() - fonts.px(40),
                              self.width() - fonts.px(24), fonts.px(80)),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                       self.message)
        elif self.caption:
            p.setPen(_qcolor(theme.dim))
            p.drawText(caption, int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                       self.caption)
        p.end()

    def _paint_corner_note(self, p: QPainter, area: QRectF) -> None:
        """The zoom, and the names that did not fit, in the map's upper-left
        corner: how to read them is said where they are missing."""
        if self.message:
            return
        lines = []
        if self.zoom > 1.0 + 1e-6:
            lines.append(f"Zoom {self.zoom:.1f}x: double-click to fit")
        if self.show_names and self.names_left_out:
            total = len(self.channel_values) if self.boxes else len(self.pairs)
            lines.append(f"{self.names_left_out} of {total} names do not fit: zoom in "
                         "(wheel) or enlarge the panel")
        if lines:
            paint_note(p, QPointF(area.left() + fonts.px(2), area.top() + fonts.px(2)), lines,
                       self.ctx.theme)

    def _paint_field(self, p: QPainter, square: QRectF) -> None:
        theme = self.ctx.theme
        e = float(self.grid.extent)
        x0, y0 = self._to_px(square, -e, e)
        x1, y1 = self._to_px(square, e, -e)
        target = QRectF(float(x0), float(y0), float(x1 - x0), float(y1 - y0))
        clip = self._polyline(square, self.grid.boundary, closed=True) \
            if self.grid.boundary is not None else QPainterPath()
        p.save()
        p.setClipPath(clip, Qt.ClipOperation.IntersectClip)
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

    def _paint_outline(self, p: QPainter, square: QRectF) -> None:
        pen = QPen(_qcolor(self.ctx.theme.plot_foreground))
        pen.setWidthF(max(1.0, fonts.px(15) / 10.0))
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for part in ("head", "nose", "left_ear", "right_ear"):
            pts = self.outline.get(part)
            if pts is None or not len(pts):
                continue
            p.drawPath(self._polyline(square, pts, closed=False))

    def zone_paths(self) -> list[tuple[tuple[str, str], QPainterPath]]:
        """The brain regions as zones, in head units: the map divided
        between the box locations (Voronoi cells, clipped to a rounded hull
        just beyond the boxes), each region's cells joined. Worked out once
        per layout and regions."""
        key = (self._boxes_source, self.regions)
        if self._zones_key is not None and self._zones_key[0] is key[0] \
                and self._zones_key[1] is key[1]:
            return self._zones
        centres = np.array([b.centre for b in self.boxes], dtype=float).reshape(-1, 2)
        side = float(self.boxes[0].side) if self.boxes else 0.1
        keys = [(self.regions or {}).get(b.channels[0]) for b in self.boxes]
        clip = topomap.hull(centres, margin=side * 0.85)
        zones = topomap.region_zones(centres, keys, clip)
        order = {lobe: k for k, lobe in enumerate(topomap.LOBES)}
        paths = []
        for region in sorted(zones, key=lambda r: (order.get(r[1], 9), r[0])):
            path = QPainterPath()
            for poly in zones[region]:
                path.addPolygon(QPolygonF([QPointF(float(x), float(y)) for x, y in poly]))
                path.closeSubpath()
            paths.append((region, path.simplified()))
        self._zones, self._zones_key = paths, key
        return paths

    def _paint_zones(self, p: QPainter, square: QRectF) -> None:
        """Each brain region's zone, filled translucent in its colour with a
        fine edge in it: told apart at a glance, under the sensors."""
        theme = self.ctx.theme
        fill_alpha, edge_alpha = ZONE_ALPHA[bool(theme.dark)]
        zones = self.zone_paths()
        # Mapped to pixels once per size, zoom and pan, not per cursor move.
        key = (id(zones), square.x(), square.y(), square.width(), self.zoom,
               float(self.pan[0]), float(self.pan[1]))
        if getattr(self, "_mapped_key", None) != key:
            transform = self._transform(square)
            self._mapped = [(region, transform.map(path)) for region, path in zones]
            self._mapped_key = key
        for (_side, lobe), shape in self._mapped:
            colour = lobe_colour(theme, lobe)
            pen = QPen(_qcolor(colour, edge_alpha))
            pen.setWidthF(1.0)
            p.setPen(pen)
            p.setBrush(_qcolor(colour, fill_alpha))
            p.drawPath(shape)

    def marker_radius(self, square: QRectF) -> float:
        """A field's sensor markers follow the map's size (fixed, they
        crowded a small map), and grow a little with the zoom."""
        base = float(np.clip(square.width() * 0.0085, fonts.px(22) / 10.0,
                             fonts.px(34) / 10.0))
        return min(base * self.zoom ** 0.5, fonts.px(6))

    def _marker_pens(self, r: float) -> tuple[QPen, QColor]:
        edge = QPen(QColor(MARKER_EDGE))
        edge.setWidthF(max(1.0, r * 0.42))
        return edge, QColor(MARKER_FILL)

    def _paint_dots(self, p: QPainter, square: QRectF) -> None:
        """A field's sensors: light dots ringed in black, the same in every
        theme; bad ones crossed, the hovered or highlighted one ringed."""
        theme = self.ctx.theme
        xs, ys = self._to_px(square, self.xy[:, 0], self.xy[:, 1])
        r = self.marker_radius(square)
        edge, fill = self._marker_pens(r)
        p.setPen(edge)
        p.setBrush(fill)
        for x, y in zip(xs, ys):
            p.drawEllipse(QPointF(float(x), float(y)), r, r)
        if self.show_names:
            self._paint_names(p, xs, ys, r)
        ring = QPen(_qcolor(theme.accent))
        ring.setWidthF(max(1.5, fonts.px(20) / 10.0))
        width = max(1.5, fonts.px(18) / 10.0)
        for k, pair in enumerate(self.pairs):
            x, y = float(xs[k]), float(ys[k])
            if any(n in self.bad for n in pair):
                d = r * 1.9
                paint_cross(p, QRectF(x - d, y - d, 2 * d, 2 * d), theme, width)
            if k == self._hover or (self.focus is not None and self.focus in pair):
                p.setPen(ring)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawEllipse(QPointF(x, y), r * 2.6, r * 2.6)
        p.setPen(Qt.PenStyle.NoPen)

    def _paint_names(self, p: QPainter, xs, ys, r: float) -> None:
        """Each sensor's label under its marker, on a halo of the background
        so it reads over the map; one that would overlap a label already
        drawn is left out (counted, its name in the tooltip)."""
        theme = self.ctx.theme
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        taken: list[QRectF] = []
        halo = _qcolor(theme.plot_background, 170)
        ink = _qcolor(theme.plot_foreground)
        for k, text in enumerate(self.labels):
            width = metrics.horizontalAdvance(text)
            rect = QRectF(float(xs[k]) - width / 2.0 - 2, float(ys[k]) + r + 1,
                          width + 4, metrics.height())
            if any(rect.intersects(t) for t in taken) or not self._area.contains(rect.center()):
                self.names_left_out += 1
                continue
            taken.append(rect)
            self._label(p, rect, text, halo, ink)
            self.names_drawn += 1

    @staticmethod
    def _label(p: QPainter, rect: QRectF, text: str, halo: QColor, ink: QColor) -> None:
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(halo)
        p.drawRoundedRect(rect, 3, 3)
        p.setPen(ink)
        p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), text)

    def cell_rects(self, square: QRectF) -> list[list[QRectF]]:
        """Every box's cells in pixels at the zoom and pan, all at once (one
        conversion per cell was most of a paint's time on 306 channels)."""
        cells = np.array([c for box in self.boxes for c in box.cells], dtype=float)
        if not len(cells):
            return []
        s = self._px_per_unit(square)
        c = square.center()
        x0 = c.x() + (cells[:, 0] - self.pan[0]) * s
        x1 = c.x() + (cells[:, 2] - self.pan[0]) * s
        top = c.y() - (cells[:, 3] - self.pan[1]) * s
        bottom = c.y() - (cells[:, 1] - self.pan[1]) * s
        flat = [QRectF(float(a), float(t), float(b - a), float(d - t))
                for a, b, t, d in zip(x0, x1, top, bottom)]
        out, k = [], 0
        for box in self.boxes:
            out.append(flat[k:k + len(box.cells)])
            k += len(box.cells)
        return out

    def _channel_colours(self, neutral: QColor) -> dict[str, QColor]:
        """Each channel's colour on its type's scale, one pass per scale."""
        out: dict[str, QColor] = {}
        names = list(self.channel_values)
        values = np.array([self.channel_values[n] for n in names], dtype=float)
        kinds = [self.channel_kind.get(n) for n in names]
        scales = [self.scale_of(k) for k in kinds]
        for scale in {id(sc): sc for sc in scales if sc is not None}.values():
            mine = [i for i, sc in enumerate(scales) if sc is scale]
            rgb = self.colour_of(values[mine], scale)
            for i, colour in zip(mine, rgb):
                if np.isfinite(colour[0]):
                    out[names[i]] = QColor.fromRgbF(*colour)
        return out

    def dot_radius(self, rect: QRectF) -> float:
        """A cell's dot (the dots style): a third of the cell's short side."""
        return max(fonts.px(2), 0.34 * min(rect.width(), rect.height()))

    def _paint_boxes(self, p: QPainter, square: QRectF) -> None:
        """Each location a box of cells, or its cells as dots: filled with
        their channels' values on their types' scales; bad channels
        crossed, the highlighted or hovered one outlined; then the names."""
        theme = self.ctx.theme
        dots = self.style == "dots"
        empty = _qcolor(theme.token("surface", theme.plot_background))
        empty = QColor(empty.red(), empty.green(), empty.blue())
        neutral = _qcolor(theme.plot_foreground, 28) if not dots else QColor(150, 150, 150)
        line = QPen(_qcolor(theme.plot_background))
        line.setWidthF(1.0)
        edge = QPen(_qcolor(theme.plot_foreground, 110))
        edge.setWidthF(1.0)
        mark = QPen(_qcolor(theme.accent))
        mark.setWidthF(max(2.0, fonts.px(22) / 10.0))
        cross = max(1.5, fonts.px(16) / 10.0)
        colours = self._channel_colours(neutral)
        self._cell_px = self.cell_rects(square)
        area = self._area
        for box, cells in zip(self.boxes, self._cell_px):
            if cells and not area.intersects(cells[0].united(cells[-1])):
                continue                               # zoomed out of view
            if dots:
                for name, rect in zip(box.channels, cells):
                    r = self.dot_radius(rect)
                    ring, _fill = self._marker_pens(r * 0.5)
                    p.setPen(ring)
                    p.setBrush(colours.get(name, neutral))
                    p.drawEllipse(rect.center(), r, r)
            else:
                outer = self._box_rect(square, box)
                radius = max(2.0, outer.width() * 0.12)
                frame = QPainterPath()
                frame.addRoundedRect(outer, radius, radius)
                p.save()
                p.setClipPath(frame, Qt.ClipOperation.IntersectClip)
                p.fillRect(outer, empty)
                for name, rect in zip(box.channels, cells):
                    p.fillRect(rect, colours.get(name, neutral))
                    p.setPen(line)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawRect(rect)
                p.restore()
                p.setPen(edge)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawPath(frame)
            for name, rect in zip(box.channels, cells):
                if dots:
                    r = self.dot_radius(rect)
                    c = rect.center()
                    target = QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
                else:
                    target = rect
                if name in self.bad:
                    inset = target.adjusted(target.width() * 0.2, target.height() * 0.2,
                                            -target.width() * 0.2, -target.height() * 0.2)
                    paint_cross(p, inset if not dots else target.adjusted(
                        -2, -2, 2, 2), theme, cross)
                if name == self._hover or name == self.focus:
                    p.setPen(mark)
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    if dots:
                        p.drawEllipse(target.center(), target.width() * 0.8,
                                      target.height() * 0.8)
                    else:
                        p.drawRect(rect.adjusted(1, 1, -1, -1))
        if self.show_names:
            self._paint_box_names(p, square)

    def box_texts(self, square: QRectF, box, metrics,
                  cells: Optional[list[QRectF]] = None) -> tuple[Optional[list[str]], str]:
        """What ``box`` is labelled: ``(cell texts, over)``. Each cell its
        channel's whole short name when every one fits; for a location with
        both MEG types the digits that tell its cells apart with the
        location's number over the box (as the Neuromag layout labels a
        triplet); else no cell texts and the location's name over the box.
        One type's pair never gets bare digits: they say nothing alone."""
        import os

        full = [self.box_labels.get(n, n) for n in box.channels]
        if cells is None:
            cells = [self._rect(square, c) for c in box.cells]
        dots = self.style == "dots"

        def fits(text: str, rect: QRectF) -> bool:
            room = rect.height() - (2 * self.dot_radius(rect) + 2 if dots else 0)
            return (metrics.horizontalAdvance(text) + 4 <= rect.width()
                    and metrics.height() <= room)

        if all(fits(t, r) for t, r in zip(full, cells)):
            return full, ""
        stem = os.path.commonprefix(full) if len(full) > 1 else ""
        both = len({self.channel_kind.get(n) for n in box.channels}) > 1
        if both and stem:
            digits = [t[len(stem):] or t for t in full]
            if all(fits(t, r) for t, r in zip(digits, cells)):
                return digits, stem
        return None, stem or full[0]

    def _paint_box_names(self, p: QPainter, square: QRectF) -> None:
        """The boxes' names: in the cells (or under the dots) when they fit,
        else the location's name over its box, never two overlapping; what
        is not named in full is counted for the corner note."""
        theme = self.ctx.theme
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        halo = _qcolor(theme.plot_background, 165)
        ink = _qcolor(theme.plot_foreground)
        dots = self.style == "dots"
        taken: list[QRectF] = []
        overs: list[tuple[QRectF, str, int]] = []
        for box, cells in zip(self.boxes, self._cell_px):
            outer = self._box_rect(square, box)
            if not self._area.intersects(outer):
                continue
            texts, over = self.box_texts(square, box, metrics, cells)
            if texts is None:
                # A box of one channel over which its whole name stands is
                # named; a location's number names none of its channels.
                whole = len(box.channels) == 1
                overs.append((outer, over, len(box.channels), whole))
                continue
            for text, rect in zip(texts, cells):
                width = metrics.horizontalAdvance(text) + 4
                if dots:
                    r = self.dot_radius(rect)
                    label = QRectF(rect.center().x() - width / 2.0, rect.center().y() + r + 1,
                                   width, metrics.height())
                else:
                    label = QRectF(rect.center().x() - width / 2.0,
                                   rect.center().y() - metrics.height() / 2.0, width,
                                   metrics.height())
                self._label(p, label, text, halo, ink)
                self.names_drawn += 1
            if over:
                overs.append((outer, over, 0, True))
        for outer, text, channels, whole in overs:
            width = metrics.horizontalAdvance(text) + 4
            rect = QRectF(outer.center().x() - width / 2.0,
                          outer.top() - metrics.height() - 1, width, metrics.height())
            if any(rect.intersects(t) for t in taken):
                self.names_left_out += channels
                continue
            taken.append(rect)
            if whole:
                self.names_drawn += channels
            else:
                self.names_left_out += channels
            self._label(p, rect, text, halo, ink if whole else _qcolor(theme.dim))

    def _paint_bars(self, p: QPainter, area: QRectF) -> None:
        theme = self.ctx.theme
        lut = self.lut()
        metrics = self.fontMetrics()
        x = area.left()
        many = len(self.scales) > 1
        for scale in self.scales:
            bar = QRectF(x, area.top(), fonts.px(12), area.height())
            paint_colour_bar(p, bar, lut, scale, theme, scale.title if many else "")
            x += bar_width(scale, metrics) + fonts.px(6)

    def _paint_legend(self, p: QPainter) -> None:
        """The brain regions shown, left to right, each swatch filled as its
        zone is (a click on one shows its channels alone in the traces)."""
        lobes = self._legend_lobes()
        y = self.height() - self._caption_height() - self._legend_height() + fonts.px(4)
        self._legend_hits = paint_region_legend(
            p, self.ctx.theme, lobes, QRectF(0, y, self.width(), self._legend_height()),
            chosen=self.chosen_regions)

    # -- pointer -------------------------------------------------------------

    def sensor_at(self, x: float, y: float):
        """What is under the pointer: a location index (field) or a channel
        name (boxes, dots); None."""
        if self._square.isEmpty() or not self._area.contains(QPointF(x, y)):
            return None
        if self.boxes:
            point = QPointF(x, y)
            cells_px = self.cell_rects(self._square)
            for box, cells in zip(self.boxes, cells_px):
                for name, rect in zip(box.channels, cells):
                    if self.style == "dots":
                        r = max(self.dot_radius(rect) * 1.4, fonts.px(5))
                        c = rect.center()
                        if (c.x() - x) ** 2 + (c.y() - y) ** 2 <= r * r:
                            return name
                    elif rect.contains(point):
                        return name
            return None
        if not len(self.xy):
            return None
        xs, ys = self._to_px(self._square, self.xy[:, 0], self.xy[:, 1])
        d = np.hypot(xs - x, ys - y)
        k = int(np.argmin(d))
        return k if d[k] <= fonts.px(10) else None

    def _named(self, names) -> str:
        """Channels named with what each sensor is (``MEG1012, planar
        gradiometer``; a location's pair once: ``MEG1012 / MEG1013, planar
        gradiometers``) and their region (round 6, request 9c)."""
        names = list(names)
        words = [self.sensor_words.get(n, "") for n in names]
        text = " / ".join(names)
        kinds = list(dict.fromkeys(w for w in words if w))
        if len(kinds) == 1:
            text += f", {kinds[0]}" + ("s" if len(names) > 1 else "")
        elif kinds:
            text = " / ".join(f"{n} ({w})" if w else n for n, w in zip(names, words))
        region = next(((self.regions or {}).get(n) for n in names
                       if (self.regions or {}).get(n)), None)
        if region:
            text += f" ({topomap.region_title(*region)})"
        return text

    def describe_channel(self, name: str) -> str:
        value = self.channel_values.get(name, np.nan)
        scale = self.scale_of(self.channel_kind.get(name))
        text = self._named([name])
        if not np.isfinite(value) or scale is None:
            return text
        return f"{text}: {self._fmt.format(value)} {scale.unit}".rstrip()

    def describe(self, k) -> str:
        if isinstance(k, str):
            return self.describe_channel(k)
        text = self._named(self.pairs[k])
        value = self.values[k] if k < self.values.size else np.nan
        if not np.isfinite(value):
            return text
        return f"{text}: {self._fmt.format(value)} {self.unit}".rstrip()

    def zoom_at(self, x: float, y: float, factor: float) -> None:
        """Zoom by ``factor`` keeping the head point under ``(x, y)`` where
        it is (1x to :data:`ZOOM_MAX`)."""
        square = self._square if not self._square.isEmpty() else self._layout_rects()[1]
        anchor = self._to_head(square, x, y)
        new = float(np.clip(self.zoom * factor, 1.0, ZOOM_MAX))
        if new == self.zoom:
            return
        self.zoom = new
        s = self._px_per_unit(square)
        c = square.center()
        self.pan = np.array([anchor[0] - (x - c.x()) / s, anchor[1] + (y - c.y()) / s])
        self._clamp_pan()
        self.update()

    def wheelEvent(self, event) -> None:  # noqa: N802
        delta = event.angleDelta().y() or event.pixelDelta().y()
        if not delta or self.message:
            event.ignore()
            return
        pos = event.position()
        self.zoom_at(pos.x(), pos.y(), ZOOM_STEP ** (delta / 120.0))
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.fit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = event.position()
        if self._press is not None and event.buttons() & Qt.MouseButton.LeftButton:
            dx, dy = pos.x() - self._press.x(), pos.y() - self._press.y()
            if not self._dragging and self.zoom > 1.0 + 1e-9 \
                    and abs(dx) + abs(dy) > fonts.px(4):
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                QToolTip.hideText()
            if self._dragging:
                s = self._px_per_unit(self._square)
                self.pan = self._pan_start - np.array([dx / s, -dy / s])
                self._clamp_pan()
                self.update()
                return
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
            self._press = event.position()
            self._pan_start = self.pan.copy()
            self._dragging = False
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._press is not None:
            dragged = self._dragging
            self._press, self._dragging = None, False
            if dragged:
                self.unsetCursor()
            else:
                pos = event.position()
                for rect, lobe in self._legend_hits:
                    if rect.contains(pos):
                        self.region_clicked.emit(lobe)
                        event.accept()
                        return
                k = self.sensor_at(pos.x(), pos.y())
                if k is not None:
                    self.clicked.emit((k,) if isinstance(k, str) else tuple(self.pairs[k]))
            event.accept()
            return
        super().mouseReleaseEvent(event)


__all__ = ["CONTOURS", "MARKER_EDGE", "MARKER_FILL", "Scale", "TopomapCanvas", "ZOOM_MAX",
           "bar_width", "lobe_colour", "make_scale", "paint_colour_bar", "paint_cross",
           "legend_height", "legend_rows", "paint_note", "paint_region_legend",
           "swatch_icon"]
