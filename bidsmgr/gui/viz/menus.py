"""Right-click menus of the canvases, built from the action table."""

from __future__ import annotations

from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QObject, QPoint, Qt
from PyQt6.QtWidgets import QMenu, QWidget

#: What a right click on a slice offers, in order; "" is a separator.
SLICE_MENU = (
    "view.axial", "view.coronal", "view.sagittal", "", "view.multi", "view.3d",
    "view.combo", "view.graph", "", "window.robust", "window.full",
    "window.invert", "view.nearest", "", "view.labels", "view.radiological", "view.world",
    "view.colorbar", "view.crosshair", "view.reset", "", "export.screenshot",
    "help.shortcuts",
)


def popup_menu(parent: QWidget, *, transient: bool = False) -> QMenu:
    """A rounded popup menu (the app's recipe). Every menu the viewer opens
    is built here, and every submenu through :func:`submenu`, so none can
    come out with square corners. ``transient``: built for one right-click,
    deleted once it goes away (``combo_popup.delete_when_hidden``)."""
    from ..combo_popup import delete_when_hidden, round_menu

    menu = QMenu(parent)
    round_menu(menu)
    return delete_when_hidden(menu) if transient else menu


def submenu(menu: QMenu, title: str) -> QMenu:
    """A rounded submenu of ``menu``."""
    from ..combo_popup import add_submenu

    return add_submenu(menu, title)


class _StayOpen(QObject):
    """The event filter of :func:`keep_open`."""

    def __init__(self, menu: QMenu, after: Optional[Callable[[], None]]) -> None:
        super().__init__(menu)
        self._after = after
        #: The item a press inside the menu started on (None: no press yet).
        self._pressed = None

    def eventFilter(self, menu, event) -> bool:  # noqa: N802 - Qt naming
        kind = event.type()
        if kind in (QEvent.Type.Show, QEvent.Type.Hide):
            self._pressed = None
            return False
        if kind == QEvent.Type.MouseButtonPress:
            # A click is a press AND a release on the same item, both in the
            # menu. The release of the click that OPENED the menu lands on
            # whatever item is under the pointer, with no press here: it
            # used to trigger that item (round 6: the layout menu put a
            # three-plane view back to axial, the display menu the map back
            # inside the head, just by being opened).
            self._pressed = (menu.actionAt(event.position().toPoint())
                             if event.button() == Qt.MouseButton.LeftButton else None)
            return False
        if kind == QEvent.Type.MouseButtonRelease:
            if event.button() != Qt.MouseButton.LeftButton:
                return False
            action = menu.actionAt(event.position().toPoint())
            pressed, self._pressed = self._pressed, None
            if action is None or action is not pressed:
                # Not a click on it: swallowed when the item would have
                # stayed open, so Qt does not trigger it either.
                return stays_open(action)
        elif kind == QEvent.Type.KeyPress and event.key() in (
                Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            action = menu.activeAction()
        else:
            return False
        if not stays_open(action):
            return False
        action.trigger()
        if self._after is not None:
            self._after()
        return True


def stays_open(action) -> bool:
    """Whether a click on ``action`` leaves its menu open: a setting (a
    checkable item, or one marked ``keep_open``), enabled, not a submenu."""
    if action is None or not action.isEnabled() or action.menu() is not None \
            or action.isSeparator():
        return False
    mark = action.property("keep_open")
    return bool(mark) if mark is not None else action.isCheckable()


def keep_open(menu: QMenu, after: Optional[Callable[[], None]] = None) -> QMenu:
    """``menu`` stays open when one of its settings is clicked (a checkable
    item, or an action whose ``keep_open`` property is true), so several are
    chosen in one visit; a click outside, Esc or the button that opened it
    closes it, and an item that opens something else (a dialog) still does.
    ``after`` runs after each such click, to bring the open menu's ticks and
    enabled items up to date. Apply it to each submenu too."""
    menu.installEventFilter(_StayOpen(menu, after))
    return menu


def viewer_context_menu(ctx, parent: QWidget, at: QPoint) -> None:
    viewer = parent
    while viewer is not None and not getattr(viewer, "_is_viz_viewer", False):
        viewer = viewer.parentWidget()
    if viewer is None:
        return
    manager = viewer.action_manager
    menu = popup_menu(parent, transient=True)
    for action_id in SLICE_MENU:
        if not action_id:
            menu.addSeparator()
            continue
        act = manager.actions.get(action_id)
        if act is not None and act.isEnabled():
            menu.addAction(act)
    menu.exec(at)


__all__ = ["SLICE_MENU", "keep_open", "popup_menu", "stays_open", "submenu",
           "viewer_context_menu"]
