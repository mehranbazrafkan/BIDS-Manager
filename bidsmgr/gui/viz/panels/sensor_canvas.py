"""The painted 2-D sensor map (round 3 of the sensor maps), one widget for
every sensor (guard 8e). Two ways to show values:

* **field**: one channel type's values spread over the head between the
  sensors (Clough-Tocher, ``viz.compute.topomap``), contour lines, the head
  (or none), the sensors as dots;
* **boxes**: each sensor location a box, one cell per channel (a Neuromag
  location: its two gradiometers side by side above its magnetometer), each
  cell its own channel's value on its type's colour scale, the box edged by
  its brain region with a legend. Boxes show two MEG types at once, which a
  field cannot (two units).

One colour map for every value (``SensorView.colormap``); one colour bar per
type shown. Bad channels are crossed, the highlighted one ringed; hover names
a sensor and its value, a click shows its channel on the traces.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLineF, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QToolTip, QWidget

from ....viz.compute import colormaps, topomap
from ....viz.theme import parse_colour
from .. import fonts

#: Contour lines drawn at most (at the colour bar's ticks).
CONTOURS = 6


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
    """The colour a brain region's boxes are edged with: the plot series,
    which each theme keeps apart (colour-blind readers included)."""
    return theme.series(topomap.LOBES.index(lobe) if lobe in topomap.LOBES else 5)


class TopomapCanvas(QWidget):
    """The painted map."""

    #: A sensor was clicked: its channel names (a gradiometer pair: two).
    clicked = pyqtSignal(tuple)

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
        # The boxes.
        self.boxes: list[topomap.Box] = []
        self.box_labels: dict[str, str] = {}
        self.channel_values: dict[str, float] = {}
        self.channel_kind: dict[str, str] = {}
        self.regions: Optional[dict] = None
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
        self.names_drawn = 0
        self._hover = None
        self._image: Optional[QImage] = None
        self._image_bytes = None
        self._contours: list[np.ndarray] = []
        self._stale = False
        self._fmt = "{:.3g}"
        #: Where the map's square was drawn (for clicks).
        self._square = QRectF()

    # -- content -------------------------------------------------------------

    @property
    def mode(self) -> str:
        return "boxes" if self.boxes else "field"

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
                  outline: Optional[dict] = None) -> None:
        """Boxes: each channel's own value on its type's scale."""
        self.message = ""
        self.boxes = list(boxes)
        self.channel_values = dict(values)
        self.channel_kind = dict(kinds)
        self.scales = [s for s in scales if s is not None]
        self.regions = regions
        self.caption = caption
        self.box_labels = dict(labels or {})
        if outline is not None:
            self.outline = outline
        self._image, self._contours, self._stale = None, [], False
        self._hover = None
        self.update()

    def set_message(self, text: str) -> None:
        """No map, a sentence instead (nothing placed, QC not run, ...)."""
        self.message = text
        self._image, self._contours, self.scales = None, [], []
        self.values = np.full(len(self.pairs), np.nan)
        self.channel_values = {}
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
        """Head units from the centre to the map's square's edge: the map's
        boundary or the boxes, or the head with its nose and ears when that
        is larger."""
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

    def _legend_height(self) -> int:
        if not (self.boxes and self.regions):
            return 0
        return fonts.px(22)

    def _layout_rects(self) -> tuple[QRectF, QRectF]:
        """The map's square and the colour bars' area."""
        pad = fonts.px(10)
        caption_h = self._caption_height() + self._legend_height()
        bars = self.bars_width()
        w = self.width() - 2 * pad - bars - (fonts.px(10) if bars else 0)
        h = self.height() - 2 * pad - caption_h
        side = max(10.0, float(min(w, h)))
        left = pad + (w - side) / 2.0
        top = pad + (h - side) / 2.0
        square = QRectF(left, top, side, side)
        area = QRectF(square.right() + fonts.px(10), top + side * 0.15, bars, side * 0.7)
        return square, area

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

    def _rect(self, square: QRectF, cell) -> QRectF:
        x0, y0, x1, y1 = cell
        (ax, bx), (ay, by) = self._to_px(square, [x0, x1], [y1, y0])
        return QRectF(float(ax), float(ay), float(bx - ax), float(by - ay))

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
        square, bars = self._layout_rects()
        self._square = square
        fg = _qcolor(theme.plot_foreground)
        if not self.message and self._image is not None and self.grid is not None:
            self._paint_field(p, square)
        self._paint_outline(p, square)
        if not self.message:
            if self.boxes:
                self._paint_boxes(p, square)
            elif len(self.xy):
                self._paint_dots(p, square)
        if not self.message and self.scales:
            self._paint_bars(p, bars)
        if self.boxes and self.regions and not self.message:
            self._paint_legend(p)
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

    def _paint_field(self, p: QPainter, square: QRectF) -> None:
        theme = self.ctx.theme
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

    def dot_radius(self, square: QRectF) -> float:
        """The dots follow the map's size: fixed, they crowded a small map."""
        return float(np.clip(square.width() * 0.007, 1.2, fonts.px(25) / 10.0))

    def _paint_dots(self, p: QPainter, square: QRectF) -> None:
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

    def _paint_boxes(self, p: QPainter, square: QRectF) -> None:
        """Each location a box: its cells filled with their channels' values
        on their types' scales, edged by brain region; bad channels crossed,
        the highlighted or hovered one outlined; names when asked and room."""
        theme = self.ctx.theme
        empty = _qcolor(theme.token("surface", theme.plot_background))
        empty = QColor(empty.red(), empty.green(), empty.blue())
        neutral = _qcolor(theme.plot_foreground, 28)
        line = QPen(_qcolor(theme.plot_background))
        line.setWidthF(1.0)
        bad_pen = QPen(_qcolor(theme.token("error", "#f85149")))
        bad_pen.setWidthF(max(1.5, fonts.px(16) / 10.0))
        mark = QPen(_qcolor(theme.accent))
        mark.setWidthF(max(2.0, fonts.px(22) / 10.0))
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        self.names_drawn = 0
        stems: list[tuple[QRectF, str]] = []
        for box in self.boxes:
            outer = self._rect(square, (box.centre[0] - box.side / 2, box.centre[1] - box.side / 2,
                                        box.centre[0] + box.side / 2,
                                        box.centre[1] + box.side / 2))
            radius = max(2.0, outer.width() * 0.12)
            frame = QPainterPath()
            frame.addRoundedRect(outer, radius, radius)
            labels = self._cell_texts(square, box, metrics) if self.show_names else None
            p.save()
            p.setClipPath(frame)
            p.fillRect(outer, empty)
            for k, (name, cell) in enumerate(zip(box.channels, box.cells)):
                rect = self._rect(square, cell)
                value = self.channel_values.get(name, np.nan)
                scale = self.scale_of(self.channel_kind.get(name))
                if np.isfinite(value) and scale is not None:
                    rgb = self.colour_of([value], scale)[0]
                    p.fillRect(rect, QColor.fromRgbF(*rgb))
                else:
                    p.fillRect(rect, neutral)
                p.setPen(line)
                p.setBrush(Qt.BrushStyle.NoBrush)
                p.drawRect(rect)
                if labels is not None:
                    self._paint_cell_name(p, rect, labels[0][k], metrics)
            p.restore()
            if labels is not None and labels[1]:
                stems.append((outer, labels[1]))
            # The edge: its brain region's colour, else quiet.
            region = (self.regions or {}).get(box.channels[0]) if self.regions else None
            edge = QPen(_qcolor(lobe_colour(theme, region[1])) if region
                        else _qcolor(theme.plot_foreground, 110))
            edge.setWidthF(max(1.5, fonts.px(18) / 10.0) if region else 1.0)
            p.setPen(edge)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(frame)
            for name, cell in zip(box.channels, box.cells):
                rect = self._rect(square, cell)
                if name in self.bad:
                    p.setPen(bad_pen)
                    inset = rect.adjusted(rect.width() * 0.2, rect.height() * 0.2,
                                          -rect.width() * 0.2, -rect.height() * 0.2)
                    p.drawLine(inset.topLeft(), inset.bottomRight())
                    p.drawLine(inset.bottomLeft(), inset.topRight())
                if name == self._hover or name == self.focus:
                    p.setPen(mark)
                    p.drawRect(rect.adjusted(1, 1, -1, -1))
        # A location's number over its box, when its cells carry only the
        # last digits (as the Neuromag layout labels a triplet).
        p.setPen(_qcolor(theme.dim))
        taken: list[QRectF] = []
        for outer, stem in stems:
            width = metrics.horizontalAdvance(stem)
            rect = QRectF(outer.center().x() - width / 2.0, outer.top() - metrics.height(),
                          width, metrics.height())
            if any(rect.intersects(t) for t in taken):
                continue
            taken.append(rect)
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), stem)

    def _cell_texts(self, square: QRectF, box, metrics) -> tuple[list[str], str]:
        """What each cell of ``box`` is labelled: its channel's short name
        when every one fits its cell, else only what tells the cells apart
        (``0122``, ``0123``, ``0121`` become ``2``, ``3``, ``1``) with the
        location's number (``012``) for over the box."""
        import os

        full = [self.box_labels.get(n, n) for n in box.channels]
        cells = [self._rect(square, c) for c in box.cells]
        if len(full) == 1:
            return full, ""
        stem = os.path.commonprefix(full)
        # Each cell its whole name when it fits (a triplet's wide bottom cell
        # takes "0121"), else what tells it from its neighbours ("2").
        return [t if metrics.horizontalAdvance(t) + 4 <= r.width() else (t[len(stem):] or t)
                for t, r in zip(full, cells)], ""

    def _paint_cell_name(self, p: QPainter, rect: QRectF, text: str, metrics) -> None:
        """A cell's label, when it fits; on a halo so it reads over any
        colour."""
        width = metrics.horizontalAdvance(text)
        if width + 4 > rect.width() or metrics.height() > rect.height():
            return
        theme = self.ctx.theme
        label = QRectF(rect.center().x() - width / 2.0 - 2,
                       rect.center().y() - metrics.height() / 2.0, width + 4, metrics.height())
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(_qcolor(theme.plot_background, 150))
        p.drawRoundedRect(label, 3, 3)
        p.setPen(_qcolor(theme.plot_foreground))
        p.drawText(label, int(Qt.AlignmentFlag.AlignCenter), text)
        self.names_drawn += 1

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
        """The brain regions the boxes are edged by, left to right."""
        theme = self.ctx.theme
        shown = {n for box in self.boxes for n in box.channels}
        present = {lobe for name, (_side, lobe) in (self.regions or {}).items()
                   if name in shown}
        lobes = [lobe for lobe in topomap.LOBES if lobe in present]
        p.setFont(fonts.font(fonts.SMALL_PX))
        metrics = p.fontMetrics()
        y = self.height() - self._caption_height() - self._legend_height() + fonts.px(4)
        total = sum(metrics.horizontalAdvance(lobe.capitalize()) + fonts.px(24)
                    for lobe in lobes)
        x = max(fonts.px(8), (self.width() - total) / 2.0)
        for lobe in lobes:
            swatch = QRectF(x, y + fonts.px(3), fonts.px(10), fonts.px(10))
            pen = QPen(_qcolor(lobe_colour(theme, lobe)))
            pen.setWidthF(2.0)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(swatch, 2, 2)
            p.setPen(_qcolor(theme.dim))
            p.drawText(QPointF(x + fonts.px(14), y + fonts.px(3) + metrics.ascent() - 1),
                       lobe.capitalize())
            x += metrics.horizontalAdvance(lobe.capitalize()) + fonts.px(24)

    # -- pointer -------------------------------------------------------------

    def sensor_at(self, x: float, y: float):
        """What is under the pointer: a location index (field) or a channel
        name (boxes); None."""
        if self._square.isEmpty():
            return None
        if self.boxes:
            for box in self.boxes:
                for name, cell in zip(box.channels, box.cells):
                    if self._rect(self._square, cell).contains(QPointF(x, y)):
                        return name
            return None
        if not len(self.xy):
            return None
        xs, ys = self._to_px(self._square, self.xy[:, 0], self.xy[:, 1])
        d = np.hypot(xs - x, ys - y)
        k = int(np.argmin(d))
        return k if d[k] <= fonts.px(10) else None

    def describe_channel(self, name: str) -> str:
        value = self.channel_values.get(name, np.nan)
        scale = self.scale_of(self.channel_kind.get(name))
        region = (self.regions or {}).get(name)
        where = f" ({topomap.region_title(*region)})" if region else ""
        if not np.isfinite(value) or scale is None:
            return name + where
        return f"{name}{where}: {self._fmt.format(value)} {scale.unit}".rstrip()

    def describe(self, k) -> str:
        if isinstance(k, str):
            return self.describe_channel(k)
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
                self.clicked.emit((k,) if isinstance(k, str) else tuple(self.pairs[k]))
                return
        super().mousePressEvent(event)


__all__ = ["CONTOURS", "Scale", "TopomapCanvas", "bar_width", "lobe_colour", "make_scale",
           "paint_colour_bar", "swatch_icon"]
