"""The pieces every viewer's Layout menu is made of (round 6 of the sensor
maps, requests 1, 3, 4 and 5).

A menu draws its icons at the style's small-icon size, 16 px. Round 5 drew
a whole menu's icons at 26 px so its arrangement diagrams could be read,
and every plain item came out oversized with them. Here a menu keeps its
16 px icons, and the arrangements are a ROW of diagram buttons inside it
(a ``QWidgetAction``), each drawn at its own size with a caption under it:

- :class:`DiagramButton`: one arrangement, drawn as its panels lie (the
  views in the dim ink, the other panels in their plot colours), ticked by
  an accent ring when it is the one in use;
- :func:`diagram_row`, :func:`pill_row`: a labelled row of those, or of
  small text choices in a segmented track (exclusive or not), indented
  under the item they belong to (the levels of the image viewer's menu);
- :func:`legend_row`: what each colour of the diagrams is.

A click in a row runs its choice at once and leaves the menu open; the
menu is rebuilt AFTER the click has been handled (a widget is never
deleted inside its own mouse event).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

from PyQt6.QtCore import QRectF, QSize, Qt, QTimer
from PyQt6.QtGui import QColor, QFontMetrics, QPainter, QPen
from PyQt6.QtWidgets import (
    QAbstractButton,
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QWidget,
    QWidgetAction,
)

from ...viz import dock as dk
from ...viz.theme import parse_colour
from . import fonts

#: A diagram's size inside its button, at scale 1.0.
DIAGRAM_W, DIAGRAM_H = 40, 26
#: The gap between the parts of a diagram, in pixels.
DIAGRAM_GAP = 2.0
#: How far a level sits in under the item it belongs to, at scale 1.0.
INDENT_PX = 30


def _qcolor(colour: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(*parse_colour(colour))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def draw_diagram(p: QPainter, rect: QRectF, tree: dk.DockNode, theme, *,
                 spec: dk.DockSpec, colours: Optional[dict] = None, shown=None,
                 gap: float = DIAGRAM_GAP) -> None:
    """``tree`` drawn into ``rect``: each panel a rounded box where it lies,
    in its colour (``colours``; the rest in the dim ink), the panels not
    ``shown`` left out."""
    tree = dk.normalise(tree, spec)
    if shown is not None:
        tree = dk.only(tree, set(shown)) or tree
    colours = colours or {}
    p.save()
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    for panel, (x, y, w, h) in dk.rects(tree, rect.x(), rect.y(), rect.width(),
                                        rect.height(), gap=gap).items():
        ink = _qcolor(colours.get(panel, theme.dim))
        fill = QColor(ink)
        fill.setAlpha(110 if panel in colours else 60)
        p.setPen(QPen(ink, 1.0))
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(x, y, w, h).adjusted(0.5, 0.5, -0.5, -0.5), 2.0, 2.0)
    p.restore()


@dataclass
class Choice:
    """One choice of a row: its key, the words on it, its diagram (a dock
    tree; None for a text choice), whether it is the one in use, whether it
    can be chosen, its tooltip and what a click does."""

    key: str
    caption: str
    tree: Optional[dk.DockNode] = None
    checked: bool = False
    enabled: bool = True
    tip: str = ""
    run: Optional[Callable[[], None]] = None


class DiagramButton(QAbstractButton):
    """An arrangement: its diagram over its caption. The one in use is ringed
    in the accent and its caption bold; the pointer over it tints it as a
    menu item is tinted."""

    def __init__(self, choice: Choice, theme, *, spec: dk.DockSpec,
                 colours: Optional[dict] = None, shown=None, parent=None) -> None:
        super().__init__(parent)
        self.choice = choice
        self.theme = theme
        self.spec = spec
        self.colours = colours or {}
        self.shown = shown
        self.setCheckable(True)
        self.setChecked(choice.checked)
        self.setEnabled(choice.enabled)
        self.setText(choice.caption)
        self.setToolTip(choice.tip)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def _caption_font(self):
        return fonts.font(fonts.LABEL_PX, bold=self.isChecked())

    #: A width every button of a group shares (0: its own).
    width_px = 0

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        metrics = QFontMetrics(fonts.font(fonts.LABEL_PX, bold=True))
        pad = fonts.px(5)
        h = fonts.px(DIAGRAM_H) + metrics.height() + 3 * pad
        return QSize(self.width_px or button_width([self.text()]), h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt naming
        return self.sizeHint()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        theme = self.theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.isEnabled():
            p.setOpacity(0.4)
        box = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        radius = fonts.px(5)
        if self.isChecked():
            p.setPen(QPen(_qcolor(theme.token("accent_border", theme.accent)), 1.2))
            p.setBrush(_qcolor(theme.token("accent_bg", theme.accent), None))
            p.drawRoundedRect(box, radius, radius)
        elif self.isEnabled() and self.underMouse():
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qcolor(theme.token("accent_bg", theme.accent)))
            p.drawRoundedRect(box, radius, radius)
        pad = fonts.px(5)
        dw, dh = fonts.px(DIAGRAM_W), fonts.px(DIAGRAM_H)
        diagram = QRectF((self.width() - dw) / 2.0, pad, dw, dh)
        if self.choice.tree is not None:
            draw_diagram(p, diagram, self.choice.tree, theme, spec=self.spec,
                         colours=self.colours, shown=self.shown)
        p.setFont(self._caption_font())
        p.setPen(_qcolor(theme.text if self.isChecked() or self.underMouse() else theme.dim))
        text_rect = QRectF(0, diagram.bottom() + pad, self.width(),
                           self.height() - diagram.bottom() - pad)
        p.drawText(text_rect, int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                   self.text())
        p.end()


def button_width(captions: Sequence[str]) -> int:
    """The width a :class:`DiagramButton` needs for the longest of
    ``captions`` (a group given one width lines up in columns)."""
    metrics = QFontMetrics(fonts.font(fonts.LABEL_PX, bold=True))
    widest = max((metrics.horizontalAdvance(c) for c in captions), default=0)
    return max(fonts.px(DIAGRAM_W), widest) + 2 * fonts.px(5)


def _later(after: Optional[Callable[[], None]]) -> None:
    """Run ``after`` once the click being handled is over (it may rebuild
    the menu, deleting the widget that was clicked)."""
    if after is not None:
        QTimer.singleShot(0, after)


def _row(label: str, indent: int, label_width: int) -> tuple[QWidget, QHBoxLayout]:
    """A row of a menu: in by ``indent`` px, its label (dim, fixed width so
    the rows of a level line up), then what the caller adds."""
    row = QWidget()
    row.setObjectName("layout-menu-row")
    lay = QHBoxLayout(row)
    lay.setContentsMargins(fonts.px(12) + fonts.px(indent), fonts.px(3), fonts.px(12),
                           fonts.px(3))
    lay.setSpacing(fonts.px(4))
    if label:
        text = QLabel(label)
        text.setObjectName("tb-mini-label")
        text.setMinimumWidth(label_width)
        text.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        lay.addWidget(text)
    return row, lay


def label_width(labels: Sequence[str]) -> int:
    """The width the longest of ``labels`` needs, so a level's rows line up."""
    metrics = QFontMetrics(fonts.font(11))
    return max((metrics.horizontalAdvance(t) for t in labels if t), default=0) + fonts.px(8)


def add_widget_row(menu: QMenu, widget: QWidget) -> QWidgetAction:
    """``widget`` as a row of ``menu`` (owned by the menu: ``clear()``
    deletes it)."""
    action = QWidgetAction(menu)
    action.setDefaultWidget(widget)
    menu.addAction(action)
    return action


def diagram_row(menu: QMenu, label: str, choices: Sequence[Choice], theme, *,
                spec: dk.DockSpec, colours: Optional[dict] = None, shown=None,
                indent: int = INDENT_PX, label_px: int = 0, width: int = -1,
                after: Optional[Callable[[], None]] = None) -> QWidgetAction:
    """A row of arrangements, each a :class:`DiagramButton` (all ``width``
    px wide; -1: as wide as the row's longest caption, 0: each its own); a
    click runs its choice, then ``after`` (once the click is over)."""
    row, lay = _row(label, indent, label_px)
    row.buttons = {}
    if width < 0:
        width = button_width([c.caption for c in choices])
    for choice in choices:
        btn = DiagramButton(choice, theme, spec=spec, colours=colours, shown=shown)
        btn.width_px = width

        def clicked(_on=False, c=choice, b=btn) -> None:
            b.setChecked(True)
            if c.run is not None:
                c.run()
            _later(after)

        btn.clicked.connect(clicked)
        lay.addWidget(btn)
        row.buttons[choice.key] = btn
    lay.addStretch(1)
    return add_widget_row(menu, row)


def pill_row(menu: QMenu, label: str, choices: Sequence[Choice], *, exclusive: bool = True,
             indent: int = INDENT_PX, label_px: int = 0,
             after: Optional[Callable[[], None]] = None) -> QWidgetAction:
    """A row of small text choices in a segmented track (``seg-track``,
    ``seg-pill``): one of them (``exclusive``) or any of them."""
    row, lay = _row(label, indent, label_px)
    track = QFrame()
    track.setObjectName("seg-track")
    inner = QHBoxLayout(track)
    inner.setContentsMargins(2, 2, 2, 2)
    inner.setSpacing(2)
    group = QButtonGroup(track)
    group.setExclusive(exclusive)
    row.buttons = {}
    for choice in choices:
        btn = QPushButton(choice.caption, track)
        btn.setObjectName("seg-pill")
        btn.setCheckable(True)
        btn.setChecked(choice.checked)
        btn.setEnabled(choice.enabled)
        btn.setToolTip(choice.tip)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        group.addButton(btn)

        def clicked(_on=False, c=choice) -> None:
            if c.run is not None:
                c.run()
            _later(after)

        btn.clicked.connect(clicked)
        inner.addWidget(btn)
        row.buttons[choice.key] = btn
    lay.addWidget(track)
    lay.addStretch(1)
    return add_widget_row(menu, row)


class _Swatch(QWidget):
    """A legend's colour: a small box drawn as the diagrams draw a panel."""

    def __init__(self, colour: str) -> None:
        super().__init__()
        self.colour = colour
        side = fonts.px(11)
        self.setFixedSize(side, side)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt naming
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        ink = _qcolor(self.colour)
        fill = QColor(ink)
        fill.setAlpha(110)
        p.setPen(QPen(ink, 1.0))
        p.setBrush(fill)
        p.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 2.0, 2.0)
        p.end()


def legend_row(menu: QMenu, entries: Sequence[tuple[str, str]]) -> QWidgetAction:
    """What each colour of the diagrams is: ``(name, colour)`` pairs, each a
    swatch and its name, in one row at the foot of the menu."""
    row, lay = _row("", 0, 0)
    lay.setSpacing(fonts.px(6))
    for k, (name, colour) in enumerate(entries):
        if k:
            lay.addSpacing(fonts.px(8))
        lay.addWidget(_Swatch(colour))
        text = QLabel(name)
        text.setObjectName("tb-mini-label")
        lay.addWidget(text)
    lay.addStretch(1)
    row.setToolTip("The colours of the arrangements drawn in this menu")
    return add_widget_row(menu, row)


__all__ = ["DIAGRAM_H", "DIAGRAM_W", "INDENT_PX", "Choice", "DiagramButton",
           "add_widget_row", "button_width", "diagram_row", "draw_diagram", "label_width", "legend_row",
           "pill_row"]
