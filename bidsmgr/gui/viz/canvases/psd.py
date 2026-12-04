"""The power spectral density window, for every signal.

Two tabs, as before:

* **Per channel**: every channel of the chosen type overlaid (thin) with the
  type mean (bold), and a Highlight picker to isolate one channel;
* **Average (per type)**: each type's mean with a +/- 1 standard-deviation
  band and a legend;
* **Aperiodic (1/f)** (MEG/EEG): the spectrum in log-log with the fitted
  aperiodic line over the fit range (``compute.aperiodic``: the QC's own
  method and range), specparam's whole model and peaks when it is installed,
  the line frequencies the fit leaves out marked, and every channel's
  exponent and R squared in a list (click one to show it).

Interactive (drag to pan, wheel or right-drag to zoom) with a crosshair and
a frequency / power readout, dB or linear. Colours come from the viewer
theme and the user's channel-type colours, so a recording's traces and its
spectrum agree; the window follows a theme swap like every other canvas.

It draws the result of :func:`bidsmgr.viz.compute.spectral.psd` and says
what it is: the raw signal, or the signal after the named filter.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QDialog, QHBoxLayout, QHeaderView, QLabel,
    QTableWidget, QTableWidgetItem, QTabWidget, QVBoxLayout, QWidget,
)

from ....viz.compute.spectral import to_db
from .. import fonts
from ..bridge import SettingsHub, ThemeHub, connect_while_alive


class _NumberItem(QTableWidgetItem):
    """A table cell showing a number with a decimal point whatever the
    system locale ("1,099" read as a thousand), sorted by its value."""

    def __init__(self, value: float, digits: int = 3) -> None:
        finite = bool(np.isfinite(value))
        super().__init__(f"{value:.{digits}f}" if finite else "")
        self.value = float(value) if finite else float("inf")
        self.setTextAlignment(int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter))

    def __lt__(self, other) -> bool:  # noqa: D105 - Qt's sort
        if isinstance(other, _NumberItem):
            return self.value < other.value
        return super().__lt__(other)


class PsdWindow(QDialog):
    """Show one :func:`~bidsmgr.viz.compute.spectral.psd` result."""

    def __init__(self, result: dict, *, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(result.get("title") or "Power spectral density")
        self.setObjectName("pane-dark")
        self.resize(900, 560)
        import pyqtgraph as pg

        self._pg = pg
        self._freqs = np.asarray(result["freqs"])
        self._data = np.atleast_2d(np.asarray(result["data"]))
        self._names = list(result["ch_names"])
        self._types = list(result["ch_types"])
        n = min(self._data.shape[0], len(self._names), len(self._types))
        self._by_type: dict[str, list[int]] = {}
        for i in range(n):
            self._by_type.setdefault(self._types[i], []).append(i)
        self._db = True
        self._drawn: dict[int, list] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)
        top = QHBoxLayout()
        self.db_box = QCheckBox("dB (10 log10)")
        self.db_box.setChecked(True)
        self.db_box.toggled.connect(self._on_db)
        top.addWidget(self.db_box)
        what = (f"Filtered: {result['filter']}" if result.get("filtered")
                else "The raw signal, unfiltered")
        self.what = QLabel(what)
        self.what.setObjectName("sidecar-footer-summary")
        self.what.setToolTip("Which signal the spectrum was computed from.")
        top.addWidget(self.what)
        top.addStretch(1)
        hint = QLabel("Drag to pan, wheel or right-drag to zoom")
        hint.setObjectName("sidecar-footer-summary")
        top.addWidget(hint)
        outer.addLayout(top)

        self.tabs = QTabWidget()
        outer.addWidget(self.tabs, 1)
        self._build_channel_tab()
        self._build_average_tab()
        self._fit = result.get("aperiodic")
        self.aperiodic_plot = None
        if self._fit is not None:
            self._build_aperiodic_tab()
        connect_while_alive(ThemeHub.instance().changed, self, lambda w, _t: w.redraw())
        connect_while_alive(SettingsHub.instance().changed, self, lambda w, _s: w.redraw())
        self.redraw()

    # ------------------------------------------------------------------
    def _colour(self, ch_type: str) -> QColor:
        theme = ThemeHub.instance().theme
        return QColor(theme.type_colour(ch_type, SettingsHub.instance().settings.traces.type_colors))

    def _plot(self):
        pg = self._pg
        plot = pg.PlotWidget()
        plot.showGrid(x=True, y=True, alpha=0.15)
        plot.getPlotItem().getAxis("bottom").enableAutoSIPrefix(False)
        return plot

    def _build_channel_tab(self) -> None:
        page = QWidget()
        page.setObjectName("pane-dark")
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        row.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.setObjectName("ent-input")
        for t in sorted(self._by_type):
            self.type_combo.addItem(f"{t}  ({len(self._by_type[t])})", t)
        self.type_combo.currentIndexChanged.connect(self._on_type)
        row.addWidget(self.type_combo)
        row.addWidget(QLabel("Highlight:"))
        self.highlight = QComboBox()
        self.highlight.setObjectName("ent-input")
        self.highlight.currentIndexChanged.connect(lambda _i: self._redraw_channels())
        row.addWidget(self.highlight, 1)
        v.addLayout(row)
        self.channel_plot = self._plot()
        v.addWidget(self.channel_plot, 1)
        self.channel_readout = QLabel("")
        self.channel_readout.setObjectName("sidecar-footer-summary")
        v.addWidget(self.channel_readout)
        self._channel_cross = self._crosshair(self.channel_plot, self.channel_readout)
        self.tabs.addTab(page, "Per channel")
        self._fill_highlight()

    def _build_average_tab(self) -> None:
        page = QWidget()
        page.setObjectName("pane-dark")
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        self.average_plot = self._plot()
        self.average_plot.addLegend(offset=(-10, 10))
        v.addWidget(self.average_plot, 1)
        self.average_readout = QLabel("")
        self.average_readout.setObjectName("sidecar-footer-summary")
        v.addWidget(self.average_readout)
        self._average_cross = self._crosshair(self.average_plot, self.average_readout)
        self.tabs.addTab(page, "Average (per type)")

    def _build_aperiodic_tab(self) -> None:
        """The aperiodic fit, on the spectrum it is measured from."""
        fit = self._fit
        page = QWidget()
        page.setObjectName("pane-dark")
        v = QVBoxLayout(page)
        v.setContentsMargins(4, 4, 4, 4)
        row = QHBoxLayout()
        row.addWidget(QLabel("Type:"))
        self.ap_type = QComboBox()
        self.ap_type.setObjectName("ent-input")
        from ....viz.compute.meeg_qc import DATA_TYPES, type_label

        # The brain's channels: a trigger or an EOG channel has no 1/f to read.
        for t in [t for t in dict.fromkeys(fit.types) if t in DATA_TYPES]:
            n = sum(1 for x in fit.types if x == t)
            self.ap_type.addItem(f"{type_label(t)}  ({n})", t)
        self.ap_type.currentIndexChanged.connect(lambda _i: self._on_ap_type())
        row.addWidget(self.ap_type)
        row.addWidget(QLabel("Show:"))
        self.ap_channel = QComboBox()
        self.ap_channel.setObjectName("ent-input")
        self.ap_channel.currentIndexChanged.connect(lambda _i: self._redraw_aperiodic())
        row.addWidget(self.ap_channel, 1)
        v.addLayout(row)
        how = ("specparam's aperiodic fit (peaks modelled apart)" if fit.method == "specparam"
               else "a straight line through log power against log frequency")
        lines = (", the line frequency " + ", ".join(f"{f:g}" for f in fit.left_out)
                 + " Hz left out" if fit.left_out else "")
        words = f"Fitted from {fit.low:g} to {fit.high:g} Hz with {how}{lines}."
        if fit.note:
            words += " " + fit.note[0].upper() + fit.note[1:] + "."
        words += " Range and method: Settings > Quality control > Aperiodic slope."
        self.ap_how = QLabel(words)
        self.ap_how.setObjectName("sidecar-footer-summary")
        self.ap_how.setWordWrap(True)
        v.addWidget(self.ap_how)
        from ...widgets.splitter import Splitter

        split = Splitter(Qt.Orientation.Horizontal)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.setContentsMargins(0, 0, 0, 0)
        self.aperiodic_plot = self._plot()
        self.aperiodic_plot.setLogMode(x=True, y=True)
        item = self.aperiodic_plot.getPlotItem()
        # Power in its own unit (no "x1e-24"), frequency at 1-2-5 steps (the
        # automatic log ticks crowded "4.10^1 5.10^1 6.10^1 ...").
        item.getAxis("left").enableAutoSIPrefix(False)
        steps = [v * d for d in (0.1, 1.0, 10.0, 100.0, 1000.0) for v in (1.0, 2.0, 5.0)]
        item.getAxis("bottom").setTicks([[(np.log10(v), f"{v:g}") for v in steps], []])
        self.aperiodic_plot.addLegend(offset=(-10, 10))
        lv.addWidget(self.aperiodic_plot, 1)
        self.ap_readout = QLabel("")
        self.ap_readout.setObjectName("sidecar-footer-summary")
        lv.addWidget(self.ap_readout)
        split.addWidget(left)
        self.ap_table = QTableWidget(0, 3)
        self.ap_table.setHorizontalHeaderLabels(["Channel", "Exponent", "R\u00b2"])
        self.ap_table.verticalHeader().setVisible(False)
        self.ap_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.ap_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.ap_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        header = self.ap_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.ap_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.ap_table.setToolTip("Every channel's aperiodic exponent and the fit's R squared; "
                                 "click a channel to show its spectrum, click a header to "
                                 "sort")
        self.ap_table.itemSelectionChanged.connect(self._ap_row_chosen)
        # Wide enough for its three columns: narrower, Exponent and R squared
        # were cut off behind the channel names.
        self.ap_table.setMinimumWidth(fonts.px(270))
        split.addWidget(self.ap_table)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 1)
        v.addWidget(split, 1)
        self.ap_summary = QLabel("")
        self.ap_summary.setObjectName("sidecar-footer-summary")
        self.ap_summary.setWordWrap(True)
        v.addWidget(self.ap_summary)
        # Pooled, never removed (guard 8d): the fit range's edges and the
        # line frequencies left out.
        self._ap_lines: list = []
        self._ap_cross = self._crosshair(self.aperiodic_plot, self.ap_readout, log=True)
        self.tabs.addTab(page, "Aperiodic (1/f)")
        self._on_ap_type()

    def _on_ap_type(self) -> None:
        fit = self._fit
        t = self.ap_type.currentData()
        rows = [k for k, x in enumerate(fit.types) if x == t]
        self.ap_channel.blockSignals(True)
        self.ap_channel.clear()
        self.ap_channel.addItem("Geometric mean of the type", -1)
        for k in rows:
            self.ap_channel.addItem(fit.names[k], k)
        self.ap_channel.blockSignals(False)
        self.ap_table.blockSignals(True)
        self.ap_table.setSortingEnabled(False)
        self.ap_table.setRowCount(len(rows))
        for r, k in enumerate(rows):
            name = QTableWidgetItem(fit.names[k])
            name.setData(Qt.ItemDataRole.UserRole, k)
            self.ap_table.setItem(r, 0, name)
            self.ap_table.setItem(r, 1, _NumberItem(fit.exponent[k], 3))
            self.ap_table.setItem(r, 2, _NumberItem(fit.r2[k], 2))
        self.ap_table.setSortingEnabled(True)
        self.ap_table.blockSignals(False)
        stats = fit.summary(t)
        if stats:
            self.ap_summary.setText(
                f"{self.ap_type.currentText().split('  (')[0]}: exponent median {stats['median']:.2f} (interquartile "
                f"{stats['q1']:.2f} to {stats['q3']:.2f}) over {stats['n']} channels, fit "
                f"R\u00b2 median {stats['r2']:.2f}.")
        else:
            self.ap_summary.setText(f"{t}: no channel could be fitted.")
        self._redraw_aperiodic()

    def _ap_row_chosen(self) -> None:
        items = self.ap_table.selectedItems()
        if not items:
            return
        k = self.ap_table.item(items[0].row(), 0).data(Qt.ItemDataRole.UserRole)
        i = self.ap_channel.findData(k)
        if i >= 0:
            self.ap_channel.setCurrentIndex(i)

    def _ap_line(self, i: int):
        """The ``i``-th pooled vertical line (made once, then reused)."""
        while len(self._ap_lines) <= i:
            line = self._pg.InfiniteLine(angle=90, movable=False)
            line.setZValue(5)
            self.aperiodic_plot.addItem(line, ignoreBounds=True)
            self._ap_lines.append(line)
        return self._ap_lines[i]

    def _redraw_aperiodic(self) -> None:
        """The chosen channel's (or the type mean's) spectrum, log-log, with
        its fit."""
        if self.aperiodic_plot is None:
            return
        pg = self._pg
        fit = self._fit
        plot = self.aperiodic_plot
        theme = ThemeHub.instance().theme
        self._forget(plot)
        legend = plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        t = self.ap_type.currentData()
        k = self.ap_channel.currentData()
        rows = [i for i, x in enumerate(fit.types) if x == t]
        names = list(self._names)
        keep = self._freqs > 0
        f = self._freqs[keep]
        colour = self._colour(t)
        if k is None or k < 0:
            idx = [names.index(fit.names[i]) for i in rows if fit.names[i] in names]
            # The geometric mean (the mean of log power): what the mean of
            # the channels' log-log fits describes. The plain mean is the
            # loudest channels' and sat above the fit.
            spectrum = (10.0 ** np.mean(np.log10(np.maximum(self._data[idx], 1e-300)),
                                        axis=0)[keep] if idx else None)
            # The type mean's fit: the mean of the channels' fits (log10).
            curve = np.nanmean(fit.aperiodic[rows], axis=0) if rows else None
            model = (np.nanmean(fit.model[rows], axis=0)
                     if fit.model is not None and rows else None)
            exponent = float(np.nanmedian(fit.exponent[rows])) if rows else np.nan
            label = "geometric mean of the type"
            peaks = []
        else:
            j = names.index(fit.names[k]) if fit.names[k] in names else None
            spectrum = self._data[j][keep] if j is not None else None
            curve = fit.aperiodic[k]
            model = fit.model[k] if fit.model is not None else None
            exponent = float(fit.exponent[k])
            label = fit.names[k]
            peaks = fit.peaks[k] if fit.peaks and k < len(fit.peaks) else []
        if spectrum is not None:
            item = plot.plot(f, np.maximum(spectrum, 1e-300), pen=pg.mkPen(color=colour, width=2),
                             name=f"Spectrum, {label}")
            self._drawn.setdefault(id(plot), []).append(item)
        accent = QColor(theme.accent)
        if model is not None and np.isfinite(model).any():
            item = plot.plot(fit.freqs, 10.0 ** model,
                             pen=pg.mkPen(color=QColor(theme.token("warning", "#d29922")),
                                          width=2), name="Model (aperiodic and peaks)")
            self._drawn.setdefault(id(plot), []).append(item)
        if curve is not None and np.isfinite(curve).any():
            item = plot.plot(fit.freqs, 10.0 ** curve,
                             pen=pg.mkPen(color=accent, width=2, style=Qt.PenStyle.DashLine),
                             name=f"Aperiodic fit, exponent {exponent:.2f}")
            self._drawn.setdefault(id(plot), []).append(item)
        if peaks and model is not None:
            xs = np.array([c for c, _h, _w in peaks])
            ys = np.interp(xs, fit.freqs, 10.0 ** model)
            item = plot.plot(xs, ys, pen=None, symbol="o", symbolSize=fonts.px(8),
                             symbolBrush=QColor(theme.token("warning", "#d29922")),
                             name="Peaks")
            self._drawn.setdefault(id(plot), []).append(item)
        # The fit range's edges (solid, faint) and the line frequencies left
        # out (dashed): pooled lines, repositioned, extras hidden.
        marks = [(fit.low, False), (fit.high, False)] + [(lf, True) for lf in fit.left_out]
        for i, (freq, dashed) in enumerate(marks):
            line = self._ap_line(i)
            line.setPos(np.log10(max(freq, 1e-6)))
            line.setPen(pg.mkPen(color=theme.dim, width=1,
                                 style=Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine))
            line.setVisible(True)
        for line in self._ap_lines[len(marks):]:
            line.setVisible(False)
        if spectrum is not None and np.isfinite(np.log10(np.maximum(spectrum, 1e-300))).any():
            # Decades only on the power axis: every 2..9 labelled crowded it.
            logs = np.log10(np.maximum(spectrum, 1e-300))
            lo, hi = int(np.floor(logs.min())), int(np.ceil(logs.max()))
            plot.getPlotItem().getAxis("left").setTicks(
                [[(float(d), f"1e{d}") for d in range(lo, hi + 1)], []])
        fonts.axis_title(plot.getPlotItem(), "left", "Power (log)", theme.plot_foreground)
        fonts.axis_title(plot.getPlotItem(), "bottom", "Frequency (log)", theme.plot_foreground,
                         units="Hz")

    def _crosshair(self, plot, readout: QLabel, log: bool = False) -> dict:
        pg = self._pg
        vline = pg.InfiniteLine(angle=90, movable=False)
        hline = pg.InfiniteLine(angle=0, movable=False)
        for line in (vline, hline):
            line.setZValue(10)
            # Shown once the pointer is over the plot: idle, the lines sat
            # at zero (1 Hz on a log axis) and read as a mark.
            line.setVisible(False)
            plot.addItem(line, ignoreBounds=True)

        def moved(evt):
            pos = evt[0]
            if not plot.sceneBoundingRect().contains(pos):
                return
            pt = plot.getPlotItem().vb.mapSceneToView(pos)
            vline.setPos(pt.x())
            hline.setPos(pt.y())
            vline.setVisible(True)
            hline.setVisible(True)
            if log:
                readout.setText(f"{10.0 ** pt.x():.2f} Hz   {10.0 ** pt.y():.3g}")
            else:
                readout.setText(f"{pt.x():.2f} Hz   {pt.y():.3g} {self._ylabel()}")

        proxy = pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=30, slot=moved)
        return {"v": vline, "h": hline, "proxy": proxy}

    def _forget(self, plot) -> None:
        """Remove the curves this window drew, and nothing else.

        Not ``plot.clear()``: that takes the crosshair lines out too, and
        pyqtgraph removes an item from the scene before detaching it from its
        view, a window in which Qt can ask a line for bounds it cannot have.
        """
        for item in self._drawn.pop(id(plot), []):
            plot.removeItem(item)

    def _plot_curve(self, plot, values, **kwargs):
        item = plot.plot(self._freqs, values, **kwargs)
        self._drawn.setdefault(id(plot), []).append(item)
        return item

    def _ylabel(self) -> str:
        return "dB" if self._db else ""

    def _scale(self, arr):
        return to_db(arr) if self._db else arr

    def _fill_highlight(self) -> None:
        t = self.type_combo.currentData()
        self.highlight.blockSignals(True)
        self.highlight.clear()
        self.highlight.addItem("(none)", -1)
        for idx in self._by_type.get(t, []):
            self.highlight.addItem(self._names[idx], idx)
        self.highlight.blockSignals(False)

    def _on_db(self, on: bool) -> None:
        self._db = bool(on)
        self.redraw()

    def _on_type(self) -> None:
        self._fill_highlight()
        self._redraw_channels()

    # ------------------------------------------------------------------
    def redraw(self) -> None:
        theme = ThemeHub.instance().theme
        for plot in (self.channel_plot, self.average_plot):
            plot.setBackground(theme.plot_background)
            for name in ("left", "bottom"):
                plot.getPlotItem().getAxis(name).setPen(
                    self._pg.mkPen(color=theme.plot_foreground))
            fonts.style_axes(plot.getPlotItem(), theme.plot_foreground)
            fonts.axis_title(plot.getPlotItem(), "bottom", "Frequency",
                             theme.plot_foreground, units="Hz")
        pen = self._pg.mkPen(color=theme.dim, width=1, style=Qt.PenStyle.DashLine)
        crosses = [self._channel_cross, self._average_cross]
        if getattr(self, "aperiodic_plot", None) is not None:
            plot = self.aperiodic_plot
            plot.setBackground(theme.plot_background)
            for name in ("left", "bottom"):
                plot.getPlotItem().getAxis(name).setPen(
                    self._pg.mkPen(color=theme.plot_foreground))
            fonts.style_axes(plot.getPlotItem(), theme.plot_foreground)
            crosses.append(self._ap_cross)
        for cross in crosses:
            cross["v"].setPen(pen)
            cross["h"].setPen(pen)
        self._redraw_channels()
        self._redraw_average()
        if getattr(self, "aperiodic_plot", None) is not None:
            self._redraw_aperiodic()

    def _redraw_channels(self) -> None:
        pg = self._pg
        plot = self.channel_plot
        self._forget(plot)
        t = self.type_combo.currentData()
        idxs = self._by_type.get(t, [])
        if not idxs:
            return
        base = self._colour(t)
        thin = QColor(base)
        thin.setAlpha(60)
        for i in idxs:
            self._plot_curve(plot, self._scale(self._data[i]), pen=pg.mkPen(color=thin, width=1))
        self._plot_curve(plot, self._scale(np.mean(self._data[idxs], axis=0)),
                         pen=pg.mkPen(color=base, width=2))
        hi = self.highlight.currentData()
        if hi is not None and hi >= 0:
            self._plot_curve(plot, self._scale(self._data[hi]),
                             pen=pg.mkPen(color=ThemeHub.instance().theme.text, width=2))
        fonts.axis_title(plot.getPlotItem(), "left", "Power (dB)" if self._db else "Power",
                         ThemeHub.instance().theme.plot_foreground)

    def _redraw_average(self) -> None:
        pg = self._pg
        plot = self.average_plot
        self._forget(plot)
        legend = plot.getPlotItem().legend
        if legend is not None:
            legend.clear()
        for t in sorted(self._by_type):
            arr = self._data[self._by_type[t]]
            mean = self._scale(np.mean(arr, axis=0))
            colour = self._colour(t)
            if arr.shape[0] > 1:
                std = np.std(self._scale(arr), axis=0)
                band = QColor(colour)
                band.setAlpha(40)
                top = self._plot_curve(plot, mean + std, pen=pg.mkPen(color=band, width=1))
                bottom = self._plot_curve(plot, mean - std, pen=pg.mkPen(color=band, width=1))
                fill = pg.FillBetweenItem(top, bottom, brush=pg.mkBrush(band))
                plot.addItem(fill)
                self._drawn.setdefault(id(plot), []).append(fill)
            self._plot_curve(plot, mean, pen=pg.mkPen(color=colour, width=2), name=t)
        fonts.axis_title(plot.getPlotItem(), "left", "Power (dB)" if self._db else "Power",
                         ThemeHub.instance().theme.plot_foreground)


__all__ = ["PsdWindow"]
