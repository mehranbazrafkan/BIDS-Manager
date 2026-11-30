"""Fixtures every test gets.

Operation logs (``util/oplog``) go to the dataset's ``.bidsmgr/logs``, or,
for a run with no dataset, to ``~/.bidsmgr/logs``. A test is such a run, so
without this every scan and conversion in the suite left a file in the
home folder of whoever ran it.
"""

from __future__ import annotations

from pathlib import Path

import pytest


def _inside(root, base: Path) -> bool:
    try:
        Path(root).resolve().relative_to(base)
        return True
    except (ValueError, OSError):
        return False


#: The redirect, installed by the first test and never undone, and the folder
#: of the test running now (or that ran last).
_LOGS: dict = {}


def _redirected_log_dir(root):
    if root is not None and _inside(root, _LOGS["base"]):
        return _LOGS["real"](root)
    return _LOGS["tmp"] / "home_logs"


@pytest.fixture(autouse=True)
def _logs_stay_in_the_test(tmp_path: Path, tmp_path_factory) -> None:
    """A run with no dataset, and a run whose dataset lies outside pytest's
    temporary folders (a real dataset a test only reads, a folder above
    them), log into the test's folder.

    The redirect is installed once and never undone, so a worker thread that
    outlives its test (a post-convert chain a GUI test started and did not
    wait for) still logs inside pytest's folders: it wrote into the user's real
    ``~/.bidsmgr/logs`` when the patch was undone at each teardown (seen
    2026-11-30 from ``test_output_fs_pane``). It is installed by the first test,
    not by a session fixture: importing BIDS Manager at session start, before
    pytest-qt's application, made ``test_converter_panel`` crash on Windows
    4 runs in 5 (``active/CROSS_PLATFORM_TESTBENCH.md``, round 3).
    CLI runs in a SUBPROCESS are not reached by this: they get a scratch home
    (``tests/fixtures/scratch_home.py``)."""
    from bidsmgr.util import oplog

    if "real" not in _LOGS:
        _LOGS["real"] = oplog.log_dir
        _LOGS["base"] = tmp_path_factory.getbasetemp().resolve()
        oplog.log_dir = _redirected_log_dir
    _LOGS["tmp"] = tmp_path
