"""Shared fixtures for the GUI test suite.

Defines :func:`isolated_settings` — sandbox ``QSettings`` per-test so
the GUI's persistence layer doesn't leak the real user's
preferences into tests (or vice versa).
"""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Iterator

import pytest
from PyQt6.QtCore import QCoreApplication, QSettings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path: Path) -> Iterator[None]:
    """Redirect ``QSettings`` into a per-test INI file.

    Forces the IniFormat default (macOS otherwise uses native plist
    and ignores ``setPath``) and points it at ``tmp_path``. The
    org/app names also get swapped so a leaked value from outside
    the sandbox cannot poison the test.

    ``autouse`` because opting in is a decision every test author has to
    remember and 17 of 37 files did not, so those wrote to the developer's
    REAL settings store. Two consequences, both seen: a test could pass or fail
    depending on what an earlier run had left behind, which made a genuine
    regression indistinguishable from noise, and running the suite quietly
    rewrote the preferences of whoever ran it.
    """
    orig_org = QCoreApplication.organizationName()
    orig_app = QCoreApplication.applicationName()
    orig_default = QSettings.defaultFormat()

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(
        QSettings.Format.IniFormat,
        QSettings.Scope.UserScope,
        str(tmp_path),
    )
    QCoreApplication.setOrganizationName("bidsmgr-tests")
    QCoreApplication.setApplicationName("bidsmgr-tests")
    # Ensure an empty starting state.
    QSettings().clear()
    QSettings().sync()
    try:
        yield
    finally:
        QSettings().clear()
        QSettings().sync()
        QCoreApplication.setOrganizationName(orig_org)
        QCoreApplication.setApplicationName(orig_app)
        QSettings.setDefaultFormat(orig_default)


def open_every_folder(tree) -> None:
    """Draw every row in a lazy tree, then put the folds back as they were.

    Both file trees draw a folder's contents when the folder is OPENED, so a
    test that wants to see a deep row has to open its way down, as a user
    does. ``QTreeWidget.expandAll`` is not enough on its own: it expands the
    rows that exist when it is called, and the rows it creates by doing so
    are left folded.

    The fold state is restored because several tests assert that what the
    user had open survived a refresh, and a helper that left the tree
    expanded would be answering its own question.
    """
    was_open: list = []

    def visit(item) -> None:
        if item.childCount():
            if not item.isExpanded():
                was_open.append(item)
            item.setExpanded(True)
        for i in range(item.childCount()):
            visit(item.child(i))

    for i in range(tree.topLevelItemCount()):
        visit(tree.topLevelItem(i))
    for item in was_open:
        item.setExpanded(False)


def every_item(tree):
    """Every row of a ``QTreeWidget``, depth first, folded or not.

    Not ``QTreeWidgetItemIterator``: its destructor unregisters it from the
    tree's model, so one that outlives its tree writes into freed memory. A
    local outlives its function whenever a reference cycle holds the frame
    (the schema library's lookups leave a caught exception's traceback in one,
    and a traceback holds every frame below it), and the iterator of a test
    helper was then freed by the session's last collection, after its tree:
    the Linux crash at the end of ``test_sidecars_dialog`` (2026-11-30)."""
    def visit(item):
        yield item
        for i in range(item.childCount()):
            yield from visit(item.child(i))

    for i in range(tree.topLevelItemCount()):
        yield from visit(tree.topLevelItem(i))


@pytest.fixture(autouse=True)
def fresh_viewer_settings(isolated_settings) -> Iterator[None]:
    """The viewer library caches its settings per process (one hub, so every
    viewer follows a change at once). Each test has its own QSettings file,
    so the cache has to be forgotten around each test, or a preference set by
    one test would be read by the next."""
    from bidsmgr.gui.viz.bridge import SettingsHub

    SettingsHub.reset_instance()
    try:
        yield
    finally:
        SettingsHub.reset_instance()


@pytest.fixture(scope="session", autouse=True)
def collect_on_the_gui_thread(qapp) -> Iterator[None]:
    """Garbage collected on the GUI thread only, as the app does
    (``gui/collector``, installed by ``create_application``, which the tests
    do not call). A collection run by a worker thread can destroy a Qt object
    of the GUI thread, which crashed at random points of the suite."""
    from bidsmgr.gui.collector import GuiThreadCollector

    collector = GuiThreadCollector(qapp)
    # Everything imported so far lives for the session: out of every later
    # collection, so the one after each test reads only what tests made.
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()
        gc.collect()
        collector.stop()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    """What a test left in cycles is collected when its body ends: on the main
    thread, with the application and every widget the test made still alive,
    before pytest-qt closes them. Not in one heap at the end of the session,
    in an order Qt does not survive (phase 1b: 10 of 20 runs of
    ``test_sidecars_dialog`` crashed at the end on Linux), and not after the
    teardown either, where a wrapper kept by a cycle outlives the window it
    wraps and pytest-qt's teardown closes a deleted widget."""
    yield
    gc.collect()
