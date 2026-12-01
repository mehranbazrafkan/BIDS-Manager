"""Python's garbage collector, run on the GUI thread only.

CPython collects reference cycles on whichever thread happens to allocate
when a generation passes its threshold. In BIDS Manager that is often a
worker thread (a scan, a conversion, a viewer reading a recording), and a
cycle it frees can hold a Qt object that lives on the GUI thread. Qt objects
must be destroyed on their own thread; destroyed on another, they crash with
no Python traceback, at a moment that depends on how much the worker
allocated (phase 1b, 2026-11-30: a Mac crash in the filter and preview tests,
crashes at teardown on Linux and Windows).

So automatic collection is turned off and a timer on the GUI thread collects
instead, generation by generation, when that generation has passed the
threshold CPython itself would have used: pyqtgraph's ``GarbageCollector``,
written here so the policy is ours. Reference counting is untouched: only
objects in cycles wait, and at most one tick.

A library may switch collection back on (``gc.enable()``); each tick switches
it off again.
"""

from __future__ import annotations

import gc
import logging
import time
from typing import Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, QTimer

log = logging.getLogger(__name__)

#: How often the GUI thread looks, in milliseconds.
INTERVAL_MS = 1000


class GuiThreadCollector(QObject):
    """Collects cycles on the GUI thread, on a timer (see the module)."""

    def __init__(self, parent: Optional[QObject] = None, *,
                 interval_ms: int = INTERVAL_MS) -> None:
        super().__init__(parent)
        self.threshold = gc.get_threshold()
        self.was_enabled = gc.isenabled()
        #: The longest collection so far, in milliseconds (what a tick costs
        #: the GUI at worst).
        self.longest_ms = 0.0
        gc.disable()
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self.check)
        self._timer.start()

    def check(self) -> None:
        """Collect each generation that has passed its threshold, oldest
        last, as CPython's own collector would."""
        if gc.isenabled():
            gc.disable()
        t0, t1, t2 = self.threshold
        n0, n1, n2 = gc.get_count()
        if n0 <= t0:
            return
        start = time.perf_counter()
        generation = 2 if (n1 > t1 and n2 > t2) else 1 if n1 > t1 else 0
        gc.collect(generation)
        took = (time.perf_counter() - start) * 1000
        if took > self.longest_ms:
            self.longest_ms = took
            if took > 50:
                log.debug("garbage collection of generation %d took %.0f ms",
                          generation, took)

    def stop(self) -> None:
        """Stop collecting on the timer and give collection back to Python
        as it was."""
        self._timer.stop()
        if self.was_enabled:
            gc.enable()


_installed: Optional[GuiThreadCollector] = None


def collect_on_gui_thread(app: QObject, *,
                          interval_ms: int = INTERVAL_MS) -> GuiThreadCollector:
    """Install the collector once for ``app`` (the QApplication) and return
    it; called on the GUI thread, before any worker starts."""
    global _installed
    if _installed is None or sip.isdeleted(_installed):
        _installed = GuiThreadCollector(app, interval_ms=interval_ms)
    return _installed


__all__ = ["INTERVAL_MS", "GuiThreadCollector", "collect_on_gui_thread"]
