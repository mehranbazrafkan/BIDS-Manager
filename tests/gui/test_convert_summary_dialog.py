"""The convert window says when recordings failed, not only subjects.

A subject commits even when one of its recordings fails to convert; the
window used to say "Conversion complete" over a dataset with a recording
missing. The command line already exits 1 in that case (``ConvertSummary``).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PyQt6.QtWidgets import QMessageBox, QWidget

from bidsmgr.cli.convert import ConvertSummary
from bidsmgr.gui.converter_panel import ConverterPanel


@pytest.fixture
def shown(monkeypatch):
    seen: dict = {}

    def exec_(box):
        seen["text"] = box.text()
        seen["icon"] = box.icon()
        seen["more"] = box.informativeText()
        return 0

    # The window title is not read: Qt ignores it for a message box on macOS.
    monkeypatch.setattr(QMessageBox, "exec", exec_)
    return seen


def _show(qtbot, rc: int, summary) -> None:
    host = QWidget()
    qtbot.addWidget(host)
    host._convert_summary = summary
    ConverterPanel._show_convert_dialog(host, rc, Path("/data/out"))


def test_a_clean_conversion_says_complete(qtbot, shown) -> None:
    _show(qtbot, 0, ConvertSummary())
    assert shown["text"] == "Output written to: " + str(Path("/data/out"))
    assert shown["icon"] == QMessageBox.Icon.Information


def test_failed_recordings_are_said_even_when_every_subject_committed(qtbot, shown) -> None:
    _show(qtbot, 0, ConvertSummary(failed_recordings=2))
    assert "2 recording(s) could not be converted" in shown["text"]
    assert shown["icon"] == QMessageBox.Icon.Warning


def test_failed_subjects_and_recordings_are_both_said(qtbot, shown) -> None:
    _show(qtbot, 1, ConvertSummary(failed_subjects=1, failed_recordings=3))
    assert shown["icon"] == QMessageBox.Icon.Warning
    assert "1 subject(s) failed" in shown["text"]
    assert "3 recording(s)" in shown["text"]


def test_no_summary_is_read_as_nothing_failed(qtbot, shown) -> None:
    _show(qtbot, 0, None)
    assert shown["icon"] == QMessageBox.Icon.Information


def test_recordings_the_scan_left_out_are_said_under_the_result(qtbot, shown) -> None:
    """Not a failure (the icon stays), but said, with where the source is."""
    _show(qtbot, 0, ConvertSummary(left_out={"suspected_abort": 2, "uncorrected": 1}))
    assert shown["icon"] == QMessageBox.Icon.Information
    assert shown["more"].startswith("The scan left out 2 stopped runs and 1 uncorrected")
    assert "Keep in sourcedata/" in shown["more"]


def test_kept_in_sourcedata_says_so(qtbot, shown) -> None:
    _show(qtbot, 0, ConvertSummary(left_out={"trivial": 1}, left_out_kept=1))
    assert shown["more"].endswith("kept in sourcedata/.")


def test_nothing_left_out_adds_nothing(qtbot, shown) -> None:
    _show(qtbot, 0, ConvertSummary())
    assert shown["more"] == ""
