"""A menu built for one right-click, and a dialog built for one use, are deleted
once they close.

A widget given a parent belongs to that parent, so letting the Python name go
does not free it. Every right-click menu and every Tools dialog of a session
stayed alive, hidden, until its panel closed (phase 1b, 2026-11-30). Qt hides
a menu when an item is chosen and never closes it, so ``WA_DeleteOnClose``
does nothing for a menu; ``aboutToHide`` is the signal that always comes.
The deletion is deferred, so the action ``exec`` returns and the slot it
triggers still work.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6 import sip  # noqa: E402
from PyQt6.QtCore import QPoint, Qt, QTimer  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QDialog, QMenu, QMessageBox, QWidget  # noqa: E402

from bidsmgr.gui.combo_popup import delete_when_hidden  # noqa: E402
from bidsmgr.gui.dialog_chrome import run_modal  # noqa: E402
from bidsmgr.gui.viz.menus import popup_menu  # noqa: E402

pytestmark = pytest.mark.gui


@pytest.fixture
def parent(qtbot) -> QWidget:
    widget = QWidget()
    qtbot.addWidget(widget)
    widget.resize(200, 120)
    widget.show()
    return widget


def _menu(parent: QWidget, ran: list) -> QMenu:
    menu = delete_when_hidden(QMenu(parent))
    menu.addAction("First", lambda: ran.append("first"))
    menu.addAction("Second", lambda: ran.append("second"))
    return menu


def test_a_menu_closed_with_escape_is_deleted(qtbot, parent) -> None:
    menu = _menu(parent, [])
    QTimer.singleShot(0, lambda: QTest.keyClick(menu, Qt.Key.Key_Escape))
    assert menu.exec(parent.mapToGlobal(QPoint(5, 5))) is None
    qtbot.waitUntil(lambda: sip.isdeleted(menu), timeout=2000)
    assert parent.findChildren(QMenu) == []


def test_the_chosen_action_runs_and_can_be_read_after_exec(qtbot, parent) -> None:
    ran: list[str] = []
    menu = _menu(parent, ran)

    def choose() -> None:
        QTest.keyClick(menu, Qt.Key.Key_Down)
        QTest.keyClick(menu, Qt.Key.Key_Return)

    QTimer.singleShot(0, choose)
    chosen = menu.exec(parent.mapToGlobal(QPoint(5, 5)))
    assert ran == ["first"], "the slot ran"
    assert chosen is not None and chosen.text() == "First", "still readable after exec"
    qtbot.waitUntil(lambda: sip.isdeleted(menu), timeout=2000)


def test_a_menu_shown_with_popup_is_deleted_when_hidden(qtbot, parent) -> None:
    menu = _menu(parent, [])
    menu.popup(parent.mapToGlobal(QPoint(5, 5)))
    qtbot.waitUntil(menu.isVisible, timeout=2000)
    menu.close()
    qtbot.waitUntil(lambda: sip.isdeleted(menu), timeout=2000)


def test_a_viewer_menu_asks_for_it_and_a_kept_menu_is_not_deleted(qtbot, parent) -> None:
    once = popup_menu(parent, transient=True)
    kept = popup_menu(parent)
    for menu in (once, kept):
        menu.addAction("Item")
        menu.popup(parent.mapToGlobal(QPoint(5, 5)))
        menu.hide()
    qtbot.waitUntil(lambda: sip.isdeleted(once), timeout=2000)
    qtbot.wait(50)
    assert not sip.isdeleted(kept), "a menu kept for reuse must survive being hidden"


def test_the_bids_tree_right_click_leaves_no_menu_behind(qtbot, tmp_path: Path,
                                                         monkeypatch) -> None:
    from bidsmgr.gui.widgets.bids_tree_pane import BidsTreePane

    root = tmp_path / "ds"
    anat = root / "sub-01" / "anat"
    anat.mkdir(parents=True)
    (anat / "sub-01_T1w.nii.gz").write_bytes(b"\0" * 64)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "d", "BIDSVersion": "1.10.0"}))
    pane = BidsTreePane()
    qtbot.addWidget(pane)
    pane.set_root(root)
    pane.show()
    item = pane._tree.topLevelItem(0)
    monkeypatch.setattr(pane._tree, "itemAt", lambda _pos: item)
    shown: list[QMenu] = []

    def _exec(self, *args, **kwargs):
        shown.append(self)
        self.popup(QPoint(0, 0))
        self.hide()
        return None

    monkeypatch.setattr(QMenu, "exec", _exec)
    before = len(pane.findChildren(QMenu))
    for _ in range(3):
        pane._on_show_context_menu(QPoint(1, 1))
    assert len(shown) == 3
    qtbot.waitUntil(lambda: all(sip.isdeleted(m) for m in shown), timeout=2000)
    assert len(pane.findChildren(QMenu)) == before


def test_run_modal_returns_the_result_and_deletes_the_dialog_after(qtbot, parent) -> None:
    dialog = QDialog(parent)
    dialog.setProperty("answer", 42)
    QTimer.singleShot(0, dialog.accept)
    assert run_modal(dialog) == QDialog.DialogCode.Accepted
    assert dialog.property("answer") == 42, "results readable once exec returns"
    qtbot.waitUntil(lambda: sip.isdeleted(dialog), timeout=2000)
    assert parent.findChildren(QDialog) == []


def test_a_message_box_shown_after_does_not_delete_the_dialog_early(qtbot, parent) -> None:
    """A nested loop (a message box) must not run the deferred deletion of a
    dialog the caller is still reading. Run as the app runs it: from a slot
    of an event loop, the message box's loop one level deeper."""
    from PyQt6.QtCore import QEventLoop

    seen: dict[str, bool] = {}
    loop = QEventLoop()

    def slot() -> None:
        dialog = QDialog(parent)
        QTimer.singleShot(0, dialog.reject)
        run_modal(dialog)
        box = QMessageBox(parent)
        QTimer.singleShot(0, box.accept)
        run_modal(box)
        seen["alive_after_the_box"] = not sip.isdeleted(dialog)
        seen["dialog"] = dialog
        loop.quit()

    QTimer.singleShot(0, slot)
    loop.exec()
    assert seen["alive_after_the_box"]
    qtbot.waitUntil(lambda: sip.isdeleted(seen["dialog"]), timeout=2000)
    assert parent.findChildren(QDialog) == []


def test_a_one_use_picker_from_the_app_is_deleted(qtbot, parent, tmp_path: Path,
                                                  monkeypatch) -> None:
    from bidsmgr.gui.widgets.nifti_picker import NiftiPickerDialog, ask_for_image

    monkeypatch.setattr(NiftiPickerDialog, "exec",
                        lambda self: QDialog.DialogCode.Rejected)
    for _ in range(3):
        assert ask_for_image(parent, tmp_path) is None
    qtbot.waitUntil(lambda: parent.findChildren(NiftiPickerDialog) == [], timeout=2000)
