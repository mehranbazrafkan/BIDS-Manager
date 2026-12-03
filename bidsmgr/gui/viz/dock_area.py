"""A viewer's panels, arranged as the user likes: the signal viewer's
traces, QC plots and sensor map (round 4 of the sensor maps), the image
viewer's planes, 3-D view, mosaic, time course and quality panel (round 5).
Which panels, their names and where a missing one goes are the viewer's
``viz.dock.DockSpec``.

Where each panel goes is DATA (``viz.dock``, ``TracesState.dock``): rows and
columns of parts, each with its share. This widget only places the panels
where the tree says, BY HAND, with painted handles between them (the look of
every splitter, ``widgets/splitter``): nested ``QSplitter``\\ s would have to
re-parent a panel on every change, and the sensor panel holds a
``QOpenGLWidget``, which a new parent can make Qt recreate (CROSS_PLATFORM
5.x). No ``QLayout`` subclass either (CLAUDE.md: PyQt layout ownership).

What a panel offers in its header (``decorate``):

* a GRIP before its title: drag the panel (by the grip or the title) onto a
  side of another panel, or of the whole viewer; while dragging, the place
  it would take is drawn (GUI_LOOK_AND_FEEL 4.50);
* FOLD: the panel becomes a bar with its name (across a column) or a strip
  with its name down it (in a row), like the controls column's tab; a click
  opens it again;
* MAXIMISE: the panel takes the whole area; again to give it back.

A panel the spec keeps FIXED (the signal viewer's traces) has no grip and
never folds: the others are put around it.
"""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QObject, QPointF, QRect, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPainterPath, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from ...viz import dock as dk
from ...viz.scene import DockNode
from ...viz.theme import parse_colour
from . import fonts

#: A handle's thickness and a folded panel's (at scale 1.0); the smallest a
#: panel is made is the viewer's (``DockSpec.min_px``).
HANDLE_PX = 6
FOLD_PX = 26
#: How near the viewer's edge a drop means "along the whole edge".
EDGE_PX = 28
#: How a drop is said while dragging.
SIDE_WORDS = {"left": "left of", "right": "right of", "top": "above", "bottom": "below"}


def _qcolor(value: str, alpha: Optional[int] = None) -> QColor:
    c = QColor(*parse_colour(value))
    if alpha is not None:
        c.setAlpha(alpha)
    return c


def _theme():
    from .bridge import ThemeHub

    return ThemeHub.instance().theme


class DockHandle(QWidget):
    """The divider between two parts, painted as every splitter's handle:
    a hairline broken by three dots, the accent wash under the mouse and
    while dragged. Drag it to share the room differently."""

    def __init__(self, area: "DockArea") -> None:
        super().__init__(area)
        self.area = area
        self.across = True          # parts side by side (a vertical line)
        self.path: tuple[int, ...] = ()
        self.index = 0
        self.enabled = True
        self._drag: Optional[tuple] = None
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)

    def configure(self, rect: QRect, across: bool, path: tuple, index: int,
                  enabled: bool) -> None:
        self.setGeometry(rect)
        self.across, self.path, self.index, self.enabled = across, path, index, enabled
        self.setCursor(Qt.CursorShape.SplitHCursor if across and enabled else
                       Qt.CursorShape.SplitVCursor if enabled else Qt.CursorShape.ArrowCursor)
        self.setVisible(True)
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self.enabled:
            self._drag = (event.globalPosition(), self.area.handle_start(self))
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag is not None:
            start, state = self._drag
            d = event.globalPosition() - start
            self.area.handle_moved(state, d.x() if self.across else d.y())

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._drag is not None:
            self._drag = None
            self.area.handle_released()
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        from ..theme_manager import CUR
        from ..widgets.primitives import qcolor

        pal = CUR()
        rect = QRectF(self.rect())
        if rect.width() < 1 or rect.height() < 1:
            return
        active = self.enabled and (self.underMouse() or self._drag is not None)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if active:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(pal["accent_bg"]))
            radius = min(rect.width(), rect.height()) / 2
            p.drawRoundedRect(rect.adjusted(0.5, 0.5, -0.5, -0.5), radius, radius)
        centre = rect.center()
        dot = max(2.0, fonts.px(3) * 1.0)
        step = max(dot + 2, fonts.px(6) * 1.0)
        line = QPen(qcolor(pal["accent"] if active else pal["subtle"]))
        line.setWidthF(1.0)
        p.setPen(line)
        gap = (step + dot) if self.enabled else 0.0
        if self.across:
            x = centre.x()
            p.drawLine(QPointF(x, rect.top()), QPointF(x, centre.y() - gap))
            p.drawLine(QPointF(x, centre.y() + gap), QPointF(x, rect.bottom()))
        else:
            y = centre.y()
            p.drawLine(QPointF(rect.left(), y), QPointF(centre.x() - gap, y))
            p.drawLine(QPointF(centre.x() + gap, y), QPointF(rect.right(), y))
        if self.enabled:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(qcolor(pal["accent"] if active else pal["muted"]))
            for k in (-1, 0, 1):
                c = QPointF(centre.x(), centre.y() + k * step) if self.across else \
                    QPointF(centre.x() + k * step, centre.y())
                p.drawEllipse(c, dot / 2, dot / 2)
        p.end()


class FoldTab(QWidget):
    """A folded panel: its name on a bar (across a column) or down a strip
    (in a row), painted as the controls column's tab; a click opens it."""

    def __init__(self, area: "DockArea", key: str) -> None:
        super().__init__(area)
        self.area, self.key = area, key
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setToolTip(f"Open the {area.spec.titles.get(key, key)} panel again")
        self.setVisible(False)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.area.set_folded(self.key, False)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        from .. import icons

        theme = _theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        hover = self.underMouse()
        r = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)
        path = QPainterPath()
        path.addRoundedRect(r, 6.0, 6.0)
        p.fillPath(path, _qcolor(theme.token("surface3" if hover else "surface2", "#161b22")))
        p.setPen(_qcolor(theme.token("border", "#21262d")))
        p.drawPath(path)
        ink = _qcolor(theme.text, 255 if hover else 215)
        font = fonts.font(11, bold=True)
        font.setCapitalization(QFont.Capitalization.AllUppercase)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        text = self.area.spec.titles.get(self.key, self.key)
        length = QFontMetricsF(font).horizontalAdvance(text.upper())
        pix = icons.icon(self.area.spec.icons.get(self.key, "plots"),
                         theme.accent).pixmap(16, 16)
        across = r.width() >= r.height()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(ink)
        if across:
            # Arrow, icon, name from the left, as a title bar reads.
            # Pointing right, as a folded section's does (GUI_LOOK 4.31).
            x, cy = r.left() + 10.0, r.center().y()
            p.drawPolygon(QPolygonF([QPointF(x + 1, cy - 4), QPointF(x + 1, cy + 4),
                                     QPointF(x + 7, cy)]))
            p.drawPixmap(int(x + 16), int(cy - 8), pix)
            p.setFont(font)
            p.setPen(ink)
            p.drawText(QRectF(x + 38, r.top(), length + 8, r.height()),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
        else:
            cx = r.center().x()
            group = 10.0 + 12.0 + 16.0 + 10.0 + length
            top = max(r.top() + 6.0, r.center().y() - group / 2.0)
            y = top + 5.0
            p.drawPolygon(QPolygonF([QPointF(cx - 3, y - 4), QPointF(cx + 3, y - 4),
                                     QPointF(cx, y + 2)]))
            p.drawPixmap(int(cx - 8), int(y + 12), pix)
            p.setFont(font)
            p.setPen(ink)
            p.save()
            p.translate(cx, y + 5.0 + 12.0 + 16.0 + 10.0)
            p.rotate(90)
            p.drawText(QRectF(0, -9, length + 4.0, 18),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, text)
            p.restore()
        p.end()


class DropPreview(QWidget):
    """While a panel is dragged: where it would go, as an accent wash with
    a sentence ("QC: below the traces")."""

    def __init__(self, area: "DockArea") -> None:
        super().__init__(area)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.target = QRectF()
        self.text = ""
        self.setVisible(False)

    def show_target(self, rect: QRectF, text: str) -> None:
        self.target, self.text = rect, text
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        theme = _theme()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self.target.isEmpty():
            r = self.target.adjusted(3, 3, -3, -3)
            pen = QPen(_qcolor(theme.accent))
            pen.setWidthF(2.0)
            p.setPen(pen)
            p.setBrush(_qcolor(theme.accent, 46))
            p.drawRoundedRect(r, 8, 8)
        if self.text:
            p.setFont(fonts.font(fonts.LABEL_PX, bold=True))
            metrics = p.fontMetrics()
            width = metrics.horizontalAdvance(self.text) + fonts.px(20)
            centre = self.target.center() if not self.target.isEmpty() else \
                QRectF(self.rect()).center()
            box = QRectF(centre.x() - width / 2, centre.y() - fonts.px(14), width,
                         fonts.px(28))
            box.moveLeft(max(4.0, min(box.left(), self.width() - box.width() - 4.0)))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(_qcolor(theme.plot_background, 235))
            p.drawRoundedRect(box, box.height() / 2, box.height() / 2)
            p.setPen(_qcolor(theme.accent))
            p.drawText(box, int(Qt.AlignmentFlag.AlignCenter), self.text)
        p.end()


class _Dragger(QObject):
    """Starts a panel's drag from its grip or its title: press, then move a
    few pixels; the area follows the pointer until the release."""

    def __init__(self, area: "DockArea", key: str, parent: QObject) -> None:
        super().__init__(parent)
        self.area, self.key = area, key
        self._press = None
        self._dragging = False

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        kind = event.type()
        if kind == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
            self._press = event.globalPosition()
            self._dragging = False
            return True
        if kind == QEvent.Type.MouseMove and self._press is not None:
            d = event.globalPosition() - self._press
            if not self._dragging and abs(d.x()) + abs(d.y()) > fonts.px(5):
                self._dragging = True
                self.area.begin_drag(self.key)
            if self._dragging:
                self.area.drag_to(event.globalPosition())
            return True
        if kind == QEvent.Type.MouseButtonRelease and self._press is not None:
            if self._dragging:
                self.area.end_drag(event.globalPosition())
            self._press, self._dragging = None, False
            return True
        return False


class DockGrip(QWidget):
    """Six dots before a panel's title: what to drag to move the panel."""

    def __init__(self, key: str, name: str, parent=None) -> None:
        super().__init__(parent)
        self.key = key
        side = fonts.px(14)
        self.setFixedSize(side, fonts.px(22))
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self.setToolTip(f"Drag to move the {name} panel (or drag its title): drop it on a "
                        "side of another panel, or along an edge of the viewer")

    def enterEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        from ..theme_manager import CUR
        from ..widgets.primitives import qcolor

        pal = CUR()
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(qcolor(pal["accent"] if self.underMouse() else pal["muted"]))
        dot = max(2.0, fonts.px(3) * 1.0)
        step = dot + max(2.0, fonts.px(3) * 1.0)
        c = QRectF(self.rect()).center()
        for i in (-0.5, 0.5):
            for j in (-1, 0, 1):
                p.drawEllipse(QPointF(c.x() + i * step, c.y() + j * step), dot / 2, dot / 2)
        p.end()


class DockArea(QWidget):
    """The panels, placed where the tree says."""

    #: A panel dropped: (panel, target panel or "" for the viewer's edge,
    #: side).
    moved = pyqtSignal(str, str, str)
    #: A handle released: the tree with its new sizes.
    resized = pyqtSignal(object)
    #: The panels folded, after a fold or an unfold.
    folded_changed = pyqtSignal(list)

    def __init__(self, parent=None, spec: Optional[dk.DockSpec] = None) -> None:
        super().__init__(parent)
        self.setObjectName("pane-dark")
        #: The viewer's panels: names, the arrangement it opens in, ...
        self.spec = spec or dk.SIGNAL
        self.panels: dict[str, QWidget] = {}
        self.tree: DockNode = self.spec.default()
        self.folded: set[str] = set()
        self.maximised = ""
        self.shown: dict[str, bool] = {}
        self._tabs: dict[str, FoldTab] = {}
        self._handles: list[DockHandle] = []
        self._rects: dict[str, QRect] = {}
        self._drag_key = ""
        self._live: Optional[DockNode] = None
        self._buttons: dict[str, dict] = {}
        self.preview = DropPreview(self)
        self._relayout_queued = False
        #: Called when a panel is maximised or given back (the presenter
        #: keeps the QC plots aligned).
        self.on_change: Optional[Callable[[], None]] = None
        #: Called when the area changes size, before the panels are placed
        #: (an arrangement made for the window is made again).
        self.on_resize: Optional[Callable[[], None]] = None

    # -- panels ----------------------------------------------------------------

    def add_panel(self, key: str, widget: QWidget, *, shown: bool = True) -> None:
        widget.setParent(self)
        self.panels[key] = widget
        self.shown[key] = shown
        widget.setVisible(False)
        self._tabs[key] = FoldTab(self, key)
        # A panel whose minimum changes (its header wraps once it has its
        # width) asks for a layout: placed again, as a splitter would.
        widget.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:  # noqa: N802
        if event.type() == QEvent.Type.LayoutRequest and obj in self.panels.values():
            if not self._relayout_queued:
                self._relayout_queued = True
                from PyQt6.QtCore import QTimer

                QTimer.singleShot(0, self._queued_relayout)
        return False

    def _queued_relayout(self) -> None:
        self._relayout_queued = False
        if self._live is None:
            self.relayout()

    def decorate(self, key: str, header, title, *, before=None,
                 buttons: tuple[str, ...] = ("fold", "max")) -> None:
        """Give ``key``'s panel header a grip (before ``title``, which drags
        too) and fold and maximise icons in its corner (before ``before``,
        else last); ``buttons`` leaves out one a panel has of its own (the
        time course's maximise is an action with a key)."""
        from .panels.panel_header import corner_button

        name = self.spec.titles.get(key, key)
        grip = DockGrip(key, name, header)
        header.controls.insertWidget(max(0, header.controls.indexOf(title)), grip)
        for widget in (grip, title):
            widget.installEventFilter(_Dragger(self, key, widget))
        title.setCursor(Qt.CursorShape.OpenHandCursor)
        made = {"grip": grip}
        if "fold" in buttons:
            fold = corner_button("panel_fold", f"Fold the {name} panel to a bar with its "
                                               "name (a click on the bar opens it)")
            fold.clicked.connect(lambda: self.set_folded(key, True))
            made["fold"] = fold
        if "max" in buttons:
            big = corner_button("maximize", f"Maximise: the {name} panel takes the whole "
                                            "viewer; again to give the room back",
                                checkable=True)
            big.toggled.connect(lambda on: self.set_maximised(key if on else ""))
            made["max"] = big
        index = header.corner.indexOf(before) if before is not None else -1
        index = header.corner.count() if index < 0 else index
        for k, name_ in enumerate(n for n in ("fold", "max") if n in made):
            header.corner.insertWidget(index + k, made[name_])
        self._buttons[key] = made

    def set_state(self, tree: DockNode, folded) -> None:
        """The arrangement and the folded panels (from the scene)."""
        tree = dk.normalise(tree, self.spec)
        folded = {f for f in folded if f in self.panels and f not in self.spec.fixed}
        if self._live is None and (not dk.same(tree, self.tree) or folded != self.folded):
            self.tree, self.folded = tree, folded
            self.relayout()

    def set_shown(self, key: str, on: bool) -> None:
        if self.shown.get(key) != bool(on):
            self.shown[key] = bool(on)
            if not on and self.maximised == key:
                self.set_maximised("")
            self.relayout()

    def is_shown(self, key: str) -> bool:
        return bool(self.shown.get(key))

    def set_folded(self, key: str, on: bool) -> None:
        if key in self.spec.fixed:
            return
        if on and self.maximised:
            self.set_maximised("")
        folded = set(self.folded)
        folded.add(key) if on else folded.discard(key)
        if folded != self.folded:
            self.folded = folded
            self.relayout()
            self.folded_changed.emit(sorted(folded))

    def set_maximised(self, key: str) -> None:
        if key == self.maximised:
            return
        self.maximised = key
        for k, buttons in self._buttons.items():
            big = buttons.get("max")
            if big is None:
                continue
            on = k == key
            if big.isChecked() != on:
                big.blockSignals(True)
                big.setChecked(on)
                big.blockSignals(False)
            from .. import icons

            name = "unmaximize" if on else "maximize"
            big.setIcon(icons.icon(name))
            big.setProperty("viz_icon", name)
        self.relayout()

    # -- placing ---------------------------------------------------------------

    def _visible(self, node: DockNode) -> bool:
        if not node.split:
            return bool(self.shown.get(node.panel)) and node.panel in self.panels
        return any(self._visible(c) for c in node.items)

    def _folded(self, node: DockNode) -> bool:
        """Whether every visible panel in ``node`` is folded."""
        if not node.split:
            return node.panel in self.folded
        return all(self._folded(c) for c in node.items if self._visible(c))

    def _minimum(self, node: DockNode, across: bool) -> int:
        """The smallest length along a row (``across``) or a column."""
        if self._folded(node):
            return fonts.px(FOLD_PX)
        if not node.split:
            hint = self.panels[node.panel].minimumSizeHint()
            own = hint.width() if across else hint.height()
            return max(fonts.px(self.spec.min_px), own if own > 0 else 0)
        kids = [c for c in node.items if self._visible(c)]
        mins = [self._minimum(c, across) for c in kids]
        if (node.split == "row") == across:
            return sum(mins) + fonts.px(HANDLE_PX) * (len(kids) - 1)
        return max(mins, default=0)

    def minimumSizeHint(self):  # noqa: N802
        from PyQt6.QtCore import QSize

        tree = self._live or self.tree
        if self.maximised or not self._visible(tree):
            return QSize(fonts.px(self.spec.min_px), fonts.px(self.spec.min_px))
        return QSize(self._minimum(tree, True), self._minimum(tree, False))

    def relayout(self) -> None:
        tree = self._live or self.tree
        self._rects = {}
        used = 0
        rect = self.rect()
        if self.maximised and self.shown.get(self.maximised):
            self._place_leaf(self.maximised, rect)
        elif self._visible(tree):
            used = self._place(tree, rect, (), 0)
        for k, widget in self.panels.items():
            folded = k in self.folded and not self.maximised
            if (k not in self._rects or folded) and not widget.isHidden():
                widget.setVisible(False)
            tab = self._tabs[k]
            if (k not in self._rects or not folded) and not tab.isHidden():
                tab.setVisible(False)
        for handle in self._handles[used:]:
            handle.setVisible(False)
        self.preview.raise_()
        self.updateGeometry()
        if self.on_change is not None:
            self.on_change()

    def _place_leaf(self, key: str, rect: QRect) -> None:
        self._rects[key] = rect
        if key in self.folded and not self.maximised:
            tab = self._tabs[key]
            tab.setGeometry(rect)
            tab.setVisible(True)
            tab.raise_()
            self.panels[key].setVisible(False)
            return
        widget = self.panels[key]
        widget.setGeometry(rect)
        if widget.isHidden():
            widget.setVisible(True)

    def _place(self, node: DockNode, rect: QRect, path: tuple, used: int) -> int:
        if not node.split:
            self._place_leaf(node.panel, rect)
            return used
        across = node.split == "row"
        kids = [(k, c) for k, c in enumerate(node.items) if self._visible(c)]
        if len(kids) == 1:
            return self._place(kids[0][1], rect, path + (kids[0][0],), used)
        lengths = self._lengths(node, [c for _k, c in kids], across,
                                rect.width() if across else rect.height())
        handle = fonts.px(HANDLE_PX)
        pos = rect.left() if across else rect.top()
        for n, ((k, child), length) in enumerate(zip(kids, lengths)):
            part = (QRect(pos, rect.top(), length, rect.height()) if across
                    else QRect(rect.left(), pos, rect.width(), length))
            used = self._place(child, part, path + (k,), used)
            pos += length
            if n < len(kids) - 1:
                bar = (QRect(pos, rect.top(), handle, rect.height()) if across
                       else QRect(rect.left(), pos, rect.width(), handle))
                if used >= len(self._handles):
                    self._handles.append(DockHandle(self))
                nxt = kids[n + 1][1]
                enabled = not self._folded(child) and not self._folded(nxt)
                self._handles[used].configure(bar, across, path, n, enabled)
                used += 1
                pos += handle
        return used

    def _lengths(self, node: DockNode, kids: list, across: bool, total: int) -> list[int]:
        """Each visible child's length along the split: a folded one its
        bar, the rest shared by size, each at least its minimum when the
        room allows."""
        handle = fonts.px(HANDLE_PX)
        free = max(0, total - handle * (len(kids) - 1))
        folded = [self._folded(c) for c in kids]
        if all(folded):
            return self._round([free / len(kids)] * len(kids), free)
        fold = fonts.px(FOLD_PX)
        room = max(0, free - fold * sum(folded))
        open_kids = [c for c, f in zip(kids, folded) if not f]
        mins = [self._minimum(c, across) for c in open_kids]
        weights = [max(c.size, 1e-6) for c in open_kids]
        sizes = [room * w / sum(weights) for w in weights]
        if sum(mins) <= room:
            # Each below its minimum is raised to it (and stays there), the
            # room left shared by the others in proportion; a few rounds
            # settle it.
            pinned: set[int] = set()
            for _ in range(len(sizes)):
                short = [k for k in range(len(sizes)) if k not in pinned and sizes[k] < mins[k]]
                if not short:
                    break
                pinned.update(short)
                rest = [k for k in range(len(sizes)) if k not in pinned]
                left = room - sum(mins[k] for k in pinned)
                total_w = sum(weights[k] for k in rest) or 1.0
                for k in pinned:
                    sizes[k] = mins[k]
                for k in rest:
                    sizes[k] = left * weights[k] / total_w
        out, it = [], iter(sizes)
        for f in folded:
            out.append(fold if f else next(it))
        return self._round(out, free)

    @staticmethod
    def _round(values: list[float], total: int) -> list[int]:
        """Whole pixels summing to ``total`` (the boundaries rounded, so no
        gap or overlap creeps in)."""
        out, acc, prev = [], 0.0, 0
        for v in values:
            acc += v
            edge = int(round(acc))
            out.append(max(0, edge - prev))
            prev = edge
        if out:
            out[-1] += total - sum(out)
        return out

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.preview.setGeometry(self.rect())
        if self.on_resize is not None:
            self.on_resize()
        self.relayout()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.relayout()

    # -- handles -----------------------------------------------------------------

    def handle_start(self, handle: DockHandle) -> tuple:
        tree = self.tree.model_copy(deep=True)
        part = tree
        for k in handle.path:
            part = part.items[k]
        kids = [k for k, c in enumerate(part.items) if self._visible(c)]
        a, b = kids[handle.index], kids[handle.index + 1]
        across = part.split == "row"
        ra, rb = self._extent(part.items[a], across), self._extent(part.items[b], across)
        self._live = tree
        return (handle.path, a, b, ra, rb, part.items[a].size, part.items[b].size, across,
                self._minimum(part.items[a], across), self._minimum(part.items[b], across))

    def _extent(self, node: DockNode, across: bool) -> int:
        """The length ``node`` has on screen now."""
        rects = [self._rects[p] for p in dk.leaves(node) if p in self._rects]
        if not rects:
            return 1
        if across:
            return max(r.right() for r in rects) - min(r.left() for r in rects) + 1
        return max(r.bottom() for r in rects) - min(r.top() for r in rects) + 1

    def handle_moved(self, state: tuple, delta: float) -> None:
        path, a, b, ra, rb, sa, sb, _across, ma, mb = state
        la = min(max(ra + delta, ma), ra + rb - mb)
        lb = ra + rb - la
        part = self._live
        for k in path:
            part = part.items[k]
        total = sa + sb
        part.items[a].size = max(1e-6, total * la / max(1.0, ra + rb))
        part.items[b].size = max(1e-6, total * lb / max(1.0, ra + rb))
        self.relayout()

    def handle_released(self) -> None:
        tree, self._live = self._live, None
        if tree is not None:
            self.tree = tree
            self.relayout()
            self.resized.emit(tree)

    # -- drag and drop -------------------------------------------------------------

    def begin_drag(self, key: str) -> None:
        self._drag_key = key
        self.preview.setGeometry(self.rect())
        self.preview.show_target(QRectF(), f"Move {self.spec.titles.get(key, key)}: drop it "
                                           "on a side of a panel, or along an edge")
        self.preview.setVisible(True)
        self.preview.raise_()

    def drop_target(self, pos: QPointF) -> Optional[tuple[str, str, QRectF]]:
        """Where a drop at ``pos`` (area coordinates) puts the dragged panel:
        ``(target, side, preview rect)``; None over the panel itself or
        outside."""
        key = self._drag_key
        r = QRectF(self.rect())
        if not r.contains(pos):
            return None
        edge = fonts.px(EDGE_PX)
        share = self.spec.drop_share.get(key, 0.4)
        near = {"left": pos.x() - r.left(), "right": r.right() - pos.x(),
                "top": pos.y() - r.top(), "bottom": r.bottom() - pos.y()}
        side = min(near, key=near.get)
        if near[side] <= edge:
            return "", side, self._part(r, side, share)
        for panel, rect in self._rects.items():
            rect = QRectF(rect)
            if not rect.contains(pos) or panel == key:
                continue
            rel = {"left": (pos.x() - rect.left()) / max(1.0, rect.width()),
                   "right": (rect.right() - pos.x()) / max(1.0, rect.width()),
                   "top": (pos.y() - rect.top()) / max(1.0, rect.height()),
                   "bottom": (rect.bottom() - pos.y()) / max(1.0, rect.height())}
            side = min(rel, key=rel.get)
            return panel, side, self._part(rect, side, share)
        return None

    @staticmethod
    def _part(rect: QRectF, side: str, share: float) -> QRectF:
        if side == "left":
            return QRectF(rect.left(), rect.top(), rect.width() * share, rect.height())
        if side == "right":
            return QRectF(rect.right() - rect.width() * share, rect.top(),
                          rect.width() * share, rect.height())
        if side == "top":
            return QRectF(rect.left(), rect.top(), rect.width(), rect.height() * share)
        return QRectF(rect.left(), rect.bottom() - rect.height() * share, rect.width(),
                      rect.height() * share)

    def drop_words(self, target: str, side: str) -> str:
        name = self.spec.titles.get(self._drag_key, self._drag_key)
        if not target:
            return f"{name}: along the {side} edge"
        return f"{name}: {SIDE_WORDS[side]} {self.spec.nouns.get(target, target)}"

    def drag_to(self, global_pos: QPointF) -> None:
        if not self._drag_key:
            return
        pos = QPointF(self.mapFromGlobal(global_pos.toPoint()))
        found = self.drop_target(pos)
        if found is None:
            self.preview.show_target(QRectF(), "Drop it on a side of another panel, or along "
                                               "an edge")
            return
        target, side, rect = found
        self.preview.show_target(rect, self.drop_words(target, side))

    def end_drag(self, global_pos: QPointF) -> None:
        key, self._drag_key = self._drag_key, ""
        self.preview.setVisible(False)
        if not key:
            return
        found = self.drop_target(QPointF(self.mapFromGlobal(global_pos.toPoint())))
        if found is None:
            return
        target, side, _rect = found
        if self.maximised:
            self.set_maximised("")
        self.moved.emit(key, target, side)

    def cancel_drag(self) -> None:
        self._drag_key = ""
        self.preview.setVisible(False)


def layout_icon(tree, theme, *, spec: Optional[dk.DockSpec] = None,
                colours: Optional[dict] = None, shown=None, size=(34, 22)):
    """An arrangement as a small diagram icon (``size`` px at scale 1.0):
    each panel a rounded box where it lies, in its colour (``colours``; the
    rest in the dim ink), the panels not ``shown`` left out."""
    from PyQt6.QtGui import QIcon, QPixmap

    from .layout_menu import draw_diagram

    w, h = fonts.px(size[0]), fonts.px(size[1])
    ratio = 2.0
    pix = QPixmap(int(w * ratio), int(h * ratio))
    pix.setDevicePixelRatio(ratio)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    draw_diagram(p, QRectF(1.0, 1.0, w - 2.0, h - 2.0), tree, theme, spec=spec or dk.SIGNAL,
                 colours=colours, shown=shown)
    p.end()
    return QIcon(pix)


__all__ = ["DockArea", "DockGrip", "DockHandle", "DropPreview", "EDGE_PX",
           "FOLD_PX", "FoldTab", "HANDLE_PX", "layout_icon"]
