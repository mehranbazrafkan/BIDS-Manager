"""The QC report: which channels and which stretches to doubt.

A table of channels (the flagged ones first, with why) and a table of the
flagged segments (double-click one to go there), the summary and how to
read it, and the two things a reviewer does next: mark the suggested
channels bad, mark the flagged segments bad. Both are ordinary undoable
changes of the review, saved to the dataset only with "Save to dataset".
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView, QDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from ....qc.explain import lookup
from ....viz.compute.meeg_qc import HELP

_VERDICT = {"noisy": "Noisy", "flat": "Flat", "uncorrelated": "Uncorrelated",
            "line noise": "Line noise"}
#: The explanation (``qc.explain``) each row of "The recording" carries.
_RECORDING_HELP = {"Heart rate": "plot.meeg.heart", "Blinks": "plot.meeg.blinks",
                   "Sensor-to-scalp distance": "meeg.head",
                   "MaxFilter's bad channels": "meeg.maxfilter",
                   "SNR against the empty room": "meeg.snr"}
#: How a channel type is named in a value.
_LABEL = {"mag": "magnetometers", "grad": "gradiometers"}


def _hover(key: str) -> str:
    entry = lookup(key)
    return entry.short if entry is not None else ""


def _item(text: str, sort_value=None) -> QTableWidgetItem:
    item = QTableWidgetItem(text)
    item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    if sort_value is not None:
        item.setData(Qt.ItemDataRole.UserRole, sort_value)
    return item


class QualityReport(QDialog):
    """The quality check of one recording, as tables and actions."""

    #: Go to a time (seconds of run time).
    go_to = pyqtSignal(float)
    #: Mark these channels bad.
    mark_channels = pyqtSignal(list)
    #: Mark the flagged segments bad.
    mark_segments = pyqtSignal()

    def __init__(self, result: dict, recording: str, parent=None) -> None:
        super().__init__(parent)
        self.result = result
        self.setWindowTitle(f"QC of {recording}")
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        summary = QLabel(result["summary"])
        summary.setObjectName("dialog-title")
        summary.setWordWrap(True)
        lay.addWidget(summary)
        notes = []
        if not result.get("line_freq"):
            notes.append("Line noise was not checked: the recording states no line "
                         "frequency (PowerLineFrequency).")
        if result.get("projected"):
            notes.append("The recording's SSP projectors were applied first.")
        if result.get("slope_method") == "specparam":
            notes.append("Aperiodic exponents from specparam's aperiodic fit.")
        if result.get("slope_note"):
            notes.append(result["slope_note"][0].upper() + result["slope_note"][1:] + ".")
        how = QLabel(" ".join([HELP["channels"], HELP["reading"], *notes]))
        how.setObjectName("dialog-subtitle")
        how.setWordWrap(True)
        lay.addWidget(how)
        self.tabs = QTabWidget()
        self.channels = self._channel_table(result)
        self.segments = self._segment_table(result)
        self.tabs.addTab(self.channels, f"Channels ({len(result['suggested_bads'])} suggested)")
        flagged = int(sum(bool(v) for v in result["flagged"]))
        # Overlapping (Gaussian) windows are named as windows; marked bad they
        # merge into stretches.
        unit = "windows" if result.get("window") == "gaussian" else "segments"
        self.tabs.addTab(self.segments, f"{unit.capitalize()} ({flagged} flagged)")
        self.recording = self._recording_table(result)
        if self.recording.rowCount():
            self.tabs.addTab(self.recording, "The recording")
        lay.addWidget(self.tabs, 1)
        row = QHBoxLayout()
        self.mark_selected = QPushButton("Mark selected channels bad")
        self.mark_selected.setObjectName("tb-btn")
        self.mark_selected.clicked.connect(self._mark_selected)
        row.addWidget(self.mark_selected)
        self.mark_suggested = QPushButton(
            f"Mark the {len(result['suggested_bads'])} suggested channels bad")
        self.mark_suggested.setObjectName("tb-btn")
        self.mark_suggested.setToolTip("The noisy, flat and uncorrelated ones; line noise "
                                       "alone is better filtered than dropped.")
        self.mark_suggested.setEnabled(bool(result["suggested_bads"]))
        self.mark_suggested.clicked.connect(
            lambda: self.mark_channels.emit(list(result["suggested_bads"])))
        row.addWidget(self.mark_suggested)
        self.mark_flagged = QPushButton(f"Mark the {flagged} flagged {unit} bad")
        self.mark_flagged.setObjectName("tb-btn")
        self.mark_flagged.setEnabled(flagged > 0)
        self.mark_flagged.clicked.connect(self.mark_segments.emit)
        row.addWidget(self.mark_flagged)
        row.addStretch(1)
        close = QPushButton("Close")
        close.setObjectName("tb-btn-primary")
        close.clicked.connect(self.accept)
        row.addWidget(close)
        lay.addLayout(row)

    def _table(self, headers: list[str]) -> QTableWidget:
        table = QTableWidget(0, len(headers), self)
        table.setHorizontalHeaderLabels(headers)
        table.verticalHeader().setVisible(False)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.horizontalHeader().setStretchLastSection(True)
        return table

    def _channel_table(self, result: dict) -> QTableWidget:
        from ....viz.data.signal import SignalSource

        def number(fmt: str):
            return lambda v: "" if v is None else fmt.format(v)

        def amplitude(key: str):
            # In the channel's own unit (fT, fT/cm, uV): types differ.
            def show(c):
                unit, factor = SignalSource.UNITS.get(c["type"], ("a.u.", 1.0))
                value = c.get(key)
                return "" if value is None else f"{value * factor:.3g} {unit}"
            return show

        # (header, value of a channel, its explanation, shown only when the
        # recording gives it a value): the verdict beside the name, then the
        # measures.
        columns = [
            ("Channel", lambda c: c["name"], "", False),
            ("Type", lambda c: c["label"], "", False),
            ("Verdict", lambda c: ", ".join(_VERDICT.get(x, x) for x in c["reasons"])
             or "Within range", "", False),
            ("STD", amplitude("std"), "meeg.std", False),
            ("PtP", amplitude("ptp"), "meeg.ptp", False),
            ("STD robust z", lambda c: f"{c['std_z']:+.1f}", "meeg.level", False),
            ("PtP robust z", lambda c: f"{c['ptp_z']:+.1f}", "meeg.ptp_z", False),
            ("Correlation (PREP)", lambda c: number("{:.2f}")(c.get("follows")),
             "meeg.follows", False),
            ("Line noise (dB over type median)", lambda c: number("{:+.1f}")(c["line_db"]),
             "meeg.line_noise", False),
            ("Deviant segments", lambda c: f"{100.0 * c['off_share']:.0f} %",
             "plot.meeg.off", False),
            ("Aperiodic exponent", lambda c: number("{:.2f}")(c.get("slope")), "meeg.slope",
             True),
            ("Cardiac artefact (SD)", lambda c: number("{:.2f}")(c.get("cardiac")),
             "meeg.cardiac", True),
            ("Sensor-to-scalp (mm)", lambda c: number("{:.0f}")(c.get("head_mm")),
             "meeg.head", True),
            ("SNR vs empty room (dB)", lambda c: number("{:+.1f}")(c.get("snr_db")),
             "meeg.snr", True),
            ("MaxFilter", lambda c: "bad" if c.get("maxfilter_bad") else "", "meeg.maxfilter",
             True),
        ]
        table = self._table([column[0] for column in columns])
        # The flagged first, then each type together: a channel is only ever
        # compared with its own type, so they read best side by side.
        rows = sorted(result["channels"],
                      key=lambda c: (not c["reasons"], c["type"], -max(c["std_z"], c["ptp_z"])))
        table.setRowCount(len(rows))
        for r, c in enumerate(rows):
            for k, column in enumerate(columns):
                table.setItem(r, k, _item(column[1](c)))
        # The measures this recording gives no value for are not shown: an
        # EEG file has no head distance, a recording without MaxFilter's log
        # no MaxFilter column.
        for k, (_header, _value, key, optional) in enumerate(columns):
            if key:
                table.horizontalHeaderItem(k).setToolTip(_hover(key))
            if optional:
                table.setColumnHidden(k, not any(table.item(r, k).text()
                                                 for r in range(table.rowCount())))
        table.resizeColumnsToContents()
        return table

    def _segment_table(self, result: dict) -> QTableWidget:
        table = self._table(["Start (s)", "End (s)", "Why"])
        step = float(result["segment_s"])
        rows = [(float(t), reasons) for t, bad, reasons in
                zip(result["times"], result["flagged"], result["segment_reasons"]) if bad]
        table.setRowCount(len(rows))
        for r, (t, reasons) in enumerate(rows):
            table.setItem(r, 0, _item(f"{t:.1f}", t))
            table.setItem(r, 1, _item(f"{t + step:.1f}"))
            table.setItem(r, 2, _item(", ".join(reasons)))
        table.setToolTip("Double-click a segment to go there.")
        table.cellDoubleClicked.connect(
            lambda row, _col: self.go_to.emit(float(table.item(row, 0).data(
                Qt.ItemDataRole.UserRole))))
        return table

    def _recording_table(self, result: dict) -> QTableWidget:
        """What QC says about the recording as a whole: heart, blinks, how far
        the head is from the sensors, MaxFilter's bad channels beside QC's."""
        table = self._table(["Measure", "Value", "How"])
        rows = []
        heart = result.get("heart")
        if heart:
            value = (f"{heart['rate_bpm']:.0f} bpm ({heart['low_bpm']:.0f} to "
                     f"{heart['high_bpm']:.0f})" if heart.get("believed") else "no clear heartbeat")
            how = heart["note"]
            if heart.get("agreement") is not None:
                how += (f"; {100.0 * heart['agreement']:.0f} % of the ECG's beats have a "
                        "magnetometer beat within 50 ms")
            rows.append(("Heart rate", value, how))
        blinks = result.get("blinks")
        if blinks:
            rows.append(("Blinks", f"{blinks['per_minute']:.1f} per minute",
                         "from " + ", ".join(blinks["channels"])))
        head = result.get("head")
        if head:
            value = (f"{head['mean_mm']:.0f} mm on average ({head['closest_mm']:.0f} to "
                     f"{head['furthest_mm']:.0f})")
            how = "each magnetometer to the nearest digitised head point"
            if head.get("below_helmet_top_mm") is not None:
                how += f"; the head top {head['below_helmet_top_mm']:.0f} mm below the helmet's"
            if head.get("far"):
                value += ", far from the sensors"
            rows.append(("Sensor-to-scalp distance", value, how))
        room = result.get("empty_room")
        if room:
            if room.get("median_db"):
                low, high = room["band"]
                value = ", ".join(f"{_LABEL.get(t, t)} {v:+.0f} dB"
                                  for t, v in room["median_db"].items())
                how = (f"against {room['name']} ({room['how']}), median per type, "
                       f"{low:g} to {high:g} Hz")
                if room.get("note"):
                    how += f"; {room['note']}"
            else:
                value, how = "not compared", room.get("note", "")
            rows.append(("SNR against the empty room", value, how))
        bads = result.get("maxfilter_bads")
        if bads is not None:
            both = sorted(set(bads) & set(result.get("suggested_bads") or ()))
            rows.append(("MaxFilter's bad channels", ", ".join(bads) or "none",
                         f"from MaxFilter's log; QC agrees on {len(both)}"
                         + (f" ({', '.join(both)})" if both else "")))
        table.setRowCount(len(rows))
        for r, (key, value, how) in enumerate(rows):
            for column, text in enumerate((key, value, how)):
                item = _item(text)
                item.setToolTip(_hover(_RECORDING_HELP[key]))
                table.setItem(r, column, item)
        # The explanation wraps in the stretched last column; each row
        # follows its contents whenever the width changes (sized once, while
        # the tab was hidden and the column narrow, they stayed tall).
        table.setWordWrap(True)
        table.resizeColumnToContents(0)
        table.resizeColumnToContents(1)
        table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        return table

    def _mark_selected(self) -> None:
        rows = sorted({i.row() for i in self.channels.selectedIndexes()})
        names = [self.channels.item(r, 0).text() for r in rows]
        if names:
            self.mark_channels.emit(names)


__all__ = ["QualityReport"]
