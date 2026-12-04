"""Round 6 of the sensor maps, requests 2 and 9d: opening a menu never
changes anything. The release of the click that opened a menu lands on the
item under the pointer; ``menus.keep_open`` used to treat it as a click on
that item (the image viewer's Layout menu put three planes back to axial,
the sensor map's display menu put the sensors back inside the head)."""

from __future__ import annotations

import pytest
from PyQt6.QtCore import QPoint, Qt
from PyQt6.QtTest import QTest

from bidsmgr.gui.viz.menus import keep_open, popup_menu


@pytest.fixture
def menu(qtbot):
    host = popup_menu(None)
    qtbot.addWidget(host)
    first = host.addAction("First")
    first.setCheckable(True)
    second = host.addAction("Second")
    second.setCheckable(True)
    plain = host.addAction("Opens a dialog")
    fired = []
    first.triggered.connect(lambda: fired.append("first"))
    second.triggered.connect(lambda: fired.append("second"))
    plain.triggered.connect(lambda: fired.append("plain"))
    after = []
    keep_open(host, after=lambda: after.append(1))
    host.popup(QPoint(40, 40))
    qtbot.waitUntil(host.isVisible, timeout=2000)
    return host, (first, second, plain), fired, after


def _at(menu, action):
    return menu.actionGeometry(action).center()


def test_the_release_that_opened_a_menu_does_nothing(menu):
    host, (first, second, plain), fired, after = menu
    for action in (first, second, plain):
        QTest.mouseRelease(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                           _at(host, action))
    assert fired == [] and after == []
    assert not first.isChecked() and not second.isChecked()
    assert host.isVisible()


def test_a_click_on_a_setting_applies_it_and_keeps_the_menu_open(menu):
    host, (first, _second, _plain), fired, after = menu
    QTest.mouseClick(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _at(host, first))
    assert fired == ["first"] and first.isChecked() and after == [1]
    assert host.isVisible()


def test_a_press_on_one_item_and_a_release_on_another_does_nothing(menu):
    host, (first, second, _plain), fired, _after = menu
    QTest.mousePress(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _at(host, first))
    QTest.mouseRelease(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       _at(host, second))
    assert fired == [] and not first.isChecked() and not second.isChecked()


def test_reopened_menu_forgets_a_press_from_before(qtbot, menu):
    host, (first, _second, _plain), fired, _after = menu
    QTest.mousePress(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _at(host, first))
    host.hide()
    host.popup(QPoint(40, 40))
    qtbot.waitUntil(host.isVisible, timeout=2000)
    QTest.mouseRelease(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                       _at(host, first))
    assert fired == []


def test_an_item_that_is_not_a_setting_still_closes_the_menu(qtbot, menu):
    host, (_first, _second, plain), fired, _after = menu
    QTest.mouseClick(host, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                     _at(host, plain))
    qtbot.waitUntil(lambda: not host.isVisible(), timeout=2000)
    assert fired == ["plain"]


def test_return_applies_the_active_setting(menu):
    host, (first, _second, _plain), fired, _after = menu
    host.setActiveAction(first)
    QTest.keyClick(host, Qt.Key.Key_Return)
    assert fired == ["first"] and host.isVisible()
