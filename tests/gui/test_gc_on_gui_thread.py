"""Garbage is collected on the GUI thread only (``gui/collector``).

CPython collects cycles on whichever thread allocates past a threshold, so a
worker thread could destroy a Qt object of the GUI thread (phase 1b,
2026-11-30). The first test shows that it does, with nothing installed; the
rest, that the collector moves every collection to the GUI thread, still
frees the garbage, survives a library switching collection back on, and is
installed by the application's bootstrap.
"""

from __future__ import annotations

import gc
import threading
import weakref

import pytest

pytest.importorskip("PyQt6")

from bidsmgr.gui.collector import GuiThreadCollector  # noqa: E402

pytestmark = pytest.mark.gui


class _Node:
    def __init__(self) -> None:
        self.me = self          # a cycle: only the collector frees it


def _make_garbage(refs: list, n: int = 60_000) -> None:
    for i in range(n):
        node = _Node()
        if i % 1000 == 0:
            refs.append(weakref.ref(node))


@pytest.fixture
def threads_collecting():
    """The thread of every collection that starts while the test runs."""
    seen: list[int] = []

    def record(phase, _info) -> None:
        if phase == "start":
            seen.append(threading.get_ident())

    gc.callbacks.append(record)
    try:
        yield seen
    finally:
        gc.callbacks.remove(record)


@pytest.fixture
def automatic_collection():
    enabled = gc.isenabled()
    gc.enable()
    try:
        yield
    finally:
        if not enabled:
            gc.disable()


def _on_a_worker(refs: list) -> int:
    worker = threading.Thread(target=_make_garbage, args=(refs,))
    worker.start()
    ident = worker.ident
    worker.join()
    return ident


def test_without_it_a_worker_collects(threads_collecting, automatic_collection) -> None:
    """The problem: Python's own collector runs on the worker that allocates."""
    worker = _on_a_worker([])
    assert worker in threads_collecting


def test_with_it_every_collection_runs_on_the_gui_thread(qtbot, threads_collecting,
                                                         automatic_collection) -> None:
    collector = GuiThreadCollector(interval_ms=20)
    try:
        refs: list = []
        worker = _on_a_worker(refs)
        assert worker not in threads_collecting, "nothing collected on the worker"
        assert refs and any(r() is not None for r in refs), "the cycles are waiting"
        qtbot.waitUntil(lambda: all(r() is None for r in refs), timeout=3000)
        gui = threading.get_ident()
        assert threads_collecting and set(threads_collecting) == {gui}
    finally:
        collector.stop()
    assert gc.isenabled(), "stop gives collection back as it was"


def test_a_library_switching_collection_on_is_switched_off_again(automatic_collection) -> None:
    collector = GuiThreadCollector(interval_ms=60_000)
    try:
        assert not gc.isenabled()
        gc.enable()
        collector.check()
        assert not gc.isenabled()
    finally:
        collector.stop()


def test_a_quiet_tick_costs_nothing(automatic_collection) -> None:
    collector = GuiThreadCollector(interval_ms=60_000)
    try:
        gc.collect()
        collector.check()
        assert collector.longest_ms == 0.0, "below the threshold nothing is collected"
    finally:
        collector.stop()


def test_the_application_installs_it(qapp, automatic_collection, monkeypatch, tmp_path) -> None:
    """``create_application`` (the app and ``bidsmgr-view``) turns it on."""
    from bidsmgr.gui import collector as module
    from bidsmgr.gui.bootstrap import create_application

    monkeypatch.setattr(module, "_installed", None)
    app, _manager = create_application("dark")
    try:
        assert app is qapp
        assert isinstance(module._installed, GuiThreadCollector)
        assert not gc.isenabled()
        assert module.collect_on_gui_thread(app) is module._installed, "installed once"
    finally:
        module._installed.stop()
        module._installed.deleteLater()
