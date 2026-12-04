"""Signals (MEG, EEG, iEEG, physio) in the viewer shell.

**MEG and EEG open on their metadata.** Channels, rate, duration, types,
filters, bad channels, read with ``preload=False`` on a worker; "Load signal"
then reads the recording and shows the traces, and Close drops it again.
A recording can be gigabytes, and most visits only need the card.

**Physio opens straight into the traces**, decided by its sidecar, with Fit
all (a channel or four fits whole, which three hundred MEG channels do not)
and, when the run has several physio files, "All of this run" on one clock.

Every control runs a command (``viz.commands.signal``), so a key, a button,
the palette and a linked viewer all do the same thing. Reading, resampling
and the spectrum run as jobs (QThread, never a pool: they end in scipy).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from PyQt6 import sip
from PyQt6.QtCore import QSize, Qt
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel,
    QLineEdit, QListWidget, QListWidgetItem, QMenu, QMessageBox, QPushButton,
    QScrollArea, QStackedWidget, QVBoxLayout, QWidget,
)

from ...dialog_chrome import run_modal
from ....viz.bids import full_ext, suffix_of
from ....viz.commands import signal as sigcmd
from ....viz.compute.filters import PRESETS, preset_of
from ....viz.data import formats
from ....viz.data.signal import SignalSource
from ....viz.scene import Scene, SignalLayer, SourceRef, TracesState
from ...widgets.primitives import ElidedLabel
from ..context import ViewerContext
from ..controls import NumberControl
from ..menus import keep_open, popup_menu

log = logging.getLogger(__name__)

#: Decimals on every frequency field: three, because 0.01 Hz is where a
#: respiratory drift lives ("impossible to put a filter of 0.01").
_DECIMALS = 3

#: ONE row of what is reached for all the time, by purpose: how much of the
#: signal is on screen (amplitude, time span), what is done to it (the
#: filter band), checking and marking it (QC, annotation, saving), and the
#: spectrum; then leaving it. Everything else is in the controls column
#: (``panels.signal_controls``), grouped the same way.
TOOLBAR_ROWS = (
    ("widget:count", "widget:regions", "widget:scale", "traces.reset", "|", "widget:preset",
     "|",
     "traces.quality", "traces.sensors", "annotate.toggle", "review.save", "|", "widget:psd",
     "widget:layout", "widget:save", "stretch",
     "help.shortcuts", "signal.close"),
)

#: The width of a slider in the toolbar: enough to aim, not so much that
#: three of them push the toggles onto another line.
_TOOLBAR_SLIDER_PX = 84


def _read_meta(path) -> dict:
    """Worker side: the metadata card, never the samples."""
    from ....viz.data.signal import read_recording, summarize

    return summarize(read_recording(path, preload=False), path)


def _open(path, root, kind: str, together: bool) -> SignalSource:
    from ....viz.data.signal import open_meeg, open_physio

    if kind == "physio":
        return open_physio(path, root, together=together)
    return open_meeg(path, root)


class _SizedLabel(QLabel):
    """A label whose size is that of ``widest``, whatever it shows: a
    wrapping bar places its children once, at the size they ask for."""

    def __init__(self, widest: str) -> None:
        super().__init__("")
        self._widest = widest

    def sizeHint(self):  # noqa: N802 - Qt naming
        hint = super().sizeHint()
        hint.setWidth(max(hint.width(), self.fontMetrics().horizontalAdvance(self._widest) + 4))
        return hint


class SignalPresenter:
    """Signal content for a :class:`~bidsmgr.gui.viz.viewer.Viewer`."""

    kind = "signal"
    title = "Recording"
    empty_hint = "Select an EEG or MEG recording, or a physio file, in the BIDS tree."

    def __init__(self, viewer, ctx: ViewerContext) -> None:
        self.viewer = viewer
        self.ctx = ctx
        self.source: Optional[SignalSource] = None
        self.meta: Optional[dict] = None
        self._generation = 0
        self._path: Optional[Path] = None
        self._root: Optional[Path] = None
        self._file_kind = "meeg"
        #: Physio: every physio file of the run together (the default: the
        #: cardiac, breathing and trigger files of one run belong together).
        self.together = True
        #: An EEG/MEG recording opens on its metadata card and waits for
        #: "Load signal" (a recording can be gigabytes, and the Editor is
        #: browsed). A host whose user already asked to SEE it (the
        #: Converter's preview) sets this: the signal follows the card.
        self.load_on_open = False
        #: A saved scene being opened: applied once its recording is read.
        self._pending_scene: Optional[dict] = None
        from PyQt6.QtCore import QTimer

        self._memory_timer = QTimer(viewer)
        self._memory_timer.setSingleShot(True)
        self._memory_timer.setInterval(400)
        self._memory_timer.timeout.connect(self._remember)
        #: Zen mode: the traces alone, no toolbar and no overview.
        self.zen = False
        self._relatives: list[Path] = []
        self._traces = None
        self.content = self._build_content()
        ctx.jobs.done.connect(self._on_job_done)
        ctx.jobs.failed.connect(self._on_job_failed)
        ctx.qstore.changed.connect(self._on_changed)
        ctx.status.connect(viewer.status_message)
        from ..bridge import connect_while_alive

        self._qc_params = ctx.settings.meeg_qc.model_dump_json()
        connect_while_alive(ctx.settings_hub.changed, viewer,
                            lambda v, _s: v.presenter.on_settings_changed())

    # ------------------------------------------------------------------
    # Content
    # ------------------------------------------------------------------

    def _build_content(self) -> QWidget:
        self.pages = QStackedWidget()
        self.pages.setObjectName("pane-dark")
        self.meta_page = self._build_meta_page()
        self.pages.addWidget(self.meta_page)
        traces = QWidget()
        traces.setObjectName("pane-dark")
        v = QVBoxLayout(traces)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.annotation_bar = self._build_annotation_bar()
        v.addWidget(self.annotation_bar)
        # The traces, the QC plots and the sensor map, arranged as the scene
        # says (``viz.dock``): rows and columns the user changes by dragging
        # a panel by its header, from the Layout menu, or by its handles.
        from ..dock_area import DockArea
        from ..panels.sensor_map import SensorMapPanel

        self.dock = DockArea()
        holder = QWidget()
        holder.setObjectName("pane-dark")
        self._traces_slot = QVBoxLayout(holder)
        self._traces_slot.setContentsMargins(0, 0, 0, 0)
        self._traces_slot.setSpacing(0)
        self._traces_holder = holder
        self.dock.add_panel("traces", holder)
        # The sensor map holds the 3-D view's QOpenGLWidget: parented here,
        # once, before the window is shown, and never moved again (the
        # dock area places it by hand).
        self.sensor_panel = SensorMapPanel(self)
        self.dock.add_panel("sensors", self.sensor_panel, shown=False)
        self.quality_row = self._build_quality_row()
        self.dock.add_panel("qc", self.quality_row, shown=False)
        self.dock.decorate("qc", self.qc_header, self.qc_title, before=self.qc_close_button)
        self.dock.decorate("sensors", self.sensor_panel.header, self.sensor_panel.title,
                           before=self.sensor_panel.close_button)
        self.dock.set_state(self.ctx.scene.traces.dock, self.ctx.scene.traces.folded)
        self.dock.moved.connect(
            lambda key, target, side: self._run_ui("traces.dock", move=key, target=target,
                                                   side=side))
        self.dock.resized.connect(
            lambda tree: self._run_ui("traces.dock", layout=tree.model_dump()))
        self.dock.folded_changed.connect(
            lambda folded: self._run_ui("traces.dock", folded=list(folded)))
        self.dock.on_change = lambda: self.qc_tracks.request_align()
        v.addWidget(self.dock, 1)
        self.navigation = self._build_navigation()
        v.addWidget(self.navigation)
        self.traces_page = self._beside_controls(traces)
        self.pages.addWidget(self.traces_page)
        return self.pages

    def _beside_controls(self, traces: QWidget) -> QWidget:
        """The traces with the controls column on their right."""
        from ..panels.side_column import SideColumn
        from ..panels.signal_controls import SignalControls

        self.controls = SignalControls(self)

        def remember(on: bool) -> None:
            if self.ctx.settings.traces.controls_open != on:
                self.ctx.settings_hub.update(lambda s: setattr(s.traces, "controls_open", on))

        self.column = SideColumn(traces, self.controls, remember=remember,
                                 changed=self.viewer.refresh_actions)
        self.side_tab = self.column.tab
        self.side = self.column.scroll
        return self.column.widget

    # -- the controls column ---------------------------------------------------

    def inspector_open(self) -> bool:
        return self.column.is_open()

    def set_inspector(self, on: bool, *, remember: bool = True) -> None:
        self.column.set_open(on, remember=remember)

    def open_section(self, key: str) -> None:
        """Open the controls column at one section (QC's Settings button)."""
        section = self.controls.section(key)
        section.set_open(True)
        self.column.show_section(section)

    def _ensure_traces(self):
        """The pyqtgraph canvas is built when a signal first arrives: an
        Editor session that only browses tables never builds a plot."""
        if self._traces is None:
            from ..canvases.traces import TracesCanvas

            self._traces = TracesCanvas(self.ctx)
            # Under the annotation bar, above the QC and the navigation.
            self._traces_slot.addWidget(self._traces, 1)
            self.qc_tracks.follow(self._traces.plot)
        return self._traces

    @property
    def traces(self):
        return self._traces

    def _build_meta_page(self) -> QWidget:
        page = QWidget()
        page.setObjectName("pane-dark")
        outer = QVBoxLayout(page)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setObjectName("viewer-meta-scroll")
        body = QWidget()
        body.setObjectName("pane-dark")
        self._meta_layout = QVBoxLayout(body)
        self._meta_layout.setContentsMargins(18, 16, 18, 16)
        self._meta_layout.setSpacing(6)
        self._meta_layout.addStretch(1)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        bar = QFrame()
        bar.setObjectName("toolbar")
        bl = QHBoxLayout(bar)
        bl.setContentsMargins(14, 8, 14, 8)
        bl.addStretch(1)
        self.load_button = QPushButton("Load signal")
        self.load_button.setObjectName("load-signal-btn")
        self.load_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_button.clicked.connect(self.load_signal)
        bl.addWidget(self.load_button)
        bl.addStretch(1)
        outer.addWidget(bar)
        return page

    def _build_annotation_bar(self) -> QWidget:
        """What annotation mode adds: how to use it, the label of the next
        segment, delete, what is marked, save, and the way out."""
        from ...widgets.flow_layout import FlowBar
        from ....viz.commands.signal import BAD_LABELS

        bar = FlowBar(h_spacing=8, v_spacing=4)
        bar.setObjectName("toolbar")
        bar.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        bar.setContentsMargins(10, 4, 10, 4)
        title = QLabel("Annotation mode")
        title.setObjectName("viewer-meta-section")
        bar.addWidget(title)
        self.label_combo = QComboBox()
        self.label_combo.setEditable(True)
        self.label_combo.addItems(BAD_LABELS)
        self.label_combo.setToolTip(
            "The label of the next segment: BAD_ and a reason. mne-bids reads BAD_ "
            "rows of _events.tsv back as annotations, which MNE leaves out of epochs "
            "and spectra.")
        self.label_combo.activated.connect(
            lambda _i: self._run_ui("annotate.label", label=self.label_combo.currentText()))
        self.label_combo.lineEdit().editingFinished.connect(
            lambda: self._run_ui("annotate.label", label=self.label_combo.currentText()))
        bar.addWidget(self._group(self._label("Label"), self.label_combo))
        manager = self.viewer.action_manager
        bar.addWidget(manager.button("annotate.delete"))
        # Sized for its longest text: a wrapping bar places a child at the
        # size it had when placed, and a count that grew was cut to "1".
        self.review_summary = _SizedLabel("999 bad channels · 999 bad segments (9999.9 s)")
        self.review_summary.setObjectName("sidecar-footer-summary")
        bar.addWidget(self.review_summary)
        bar.addWidget(manager.button("review.save"))
        done = QPushButton("Done")
        done.setObjectName("tb-btn")
        done.setToolTip("Leave annotation mode (A); what is marked stays marked.")
        done.clicked.connect(lambda: self.viewer.trigger("annotate.toggle"))
        bar.addWidget(done)
        hint = QLabel("Drag across the traces to mark a bad segment · drag its edges to "
                      "adjust it · right-click it to relabel or delete it · click a channel "
                      "name to mark the channel bad")
        hint.setObjectName("sidecar-footer-summary")
        bar.addWidget(hint)
        bar.setVisible(False)
        return bar

    def _build_quality_row(self) -> QWidget:
        """QC under the traces: a bar (what to plot, for which channel types,
        how tall, and what to do with what QC found) over its plots, one per
        measure and channel type (``canvases.tracks``)."""
        from ... import icons
        from ..canvases.tracks import TracksPanel
        from ..menus import keep_open, popup_menu

        from ..panels.panel_header import PanelHeader, corner_button

        row = QWidget()
        row.setObjectName("viz-tracks")
        row.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        v = QVBoxLayout(row)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        # The same header as the image viewer's time course: what to plot and
        # what to do with what QC found on the left, the panel as a panel
        # (expand its plots, beside, maximise) in the upper-right corner.
        header = PanelHeader()
        header.setObjectName("viz-tracks-bar")
        bar = header.controls
        title = QLabel("QC")
        title.setObjectName("viewer-meta-section")
        bar.addWidget(title)
        self.qc_title = title

        def menu_button(text: str, icon: str, tip: str):
            btn = QPushButton(text)
            btn.setObjectName("tb-btn")
            btn.setIcon(icons.icon(icon))
            btn.setProperty("viz_icon", icon)   # re-coloured by the header
            btn.setToolTip(tip)
            menu = popup_menu(btn)
            menu.setToolTipsVisible(True)
            btn.setMenu(menu)
            bar.addWidget(btn)
            return btn, menu

        from ....viz.compute.meeg_qc import METRICS

        self.qc_plots_button, plots = menu_button(
            "Plots", "plots", "Which QC plots are drawn, one per measure and channel type; "
            "each can also be moved and hidden from its own header")
        self._qc_metric_actions = {}
        for mid, name, _unit, note in METRICS:
            act = plots.addAction(name[:1].upper() + name[1:])
            act.setCheckable(True)
            act.setToolTip(note)
            act.toggled.connect(lambda on, m=mid: self._toggle_qc_metric(m, on))
            self._qc_metric_actions[mid] = act
        plots.addSeparator()
        # The same choice, worded the same, as at the end of the image
        # viewer's Plots menu.
        self._qc_on_open = plots.addAction("Run QC when a file opens")
        self._qc_on_open.setCheckable(True)
        self._qc_on_open.setToolTip(
            "On: QC stays on from one file to the next and is computed as soon as a file "
            "opens. Off: every file opens with QC off.")
        self._qc_on_open.toggled.connect(self._set_qc_on_open)
        plots.aboutToShow.connect(
            lambda: self._qc_on_open.setChecked(self.ctx.settings.qc.on_open))
        # Several plots are chosen in one visit: the menu stays open.
        keep_open(plots)
        self.qc_types_button, self._qc_types_menu = menu_button(
            "Types", "channel_types",
            "Which channel types are plotted (QC never mixes types: each has its own plots)")
        self._qc_types_menu.aboutToShow.connect(self._fill_qc_types_menu)
        keep_open(self._qc_types_menu, after=self._sync_qc_types_menu)
        self.qc_mark_button, self._qc_mark_menu = menu_button(
            "Mark / unmark", "mark_bad",
            "Mark what QC found as bad, or unmark it again: channels (all it suggests, or by "
            "reason) and segments (all it flagged, or by why). Undoable; saved only with "
            "Save to dataset.")
        self._qc_mark_menu.aboutToShow.connect(self._fill_qc_mark_menu)
        self.qc_runs_button, self._qc_runs_menu = menu_button(
            "Runs", "history",
            "Every QC run of this recording, kept with the dataset: open one again (its "
            "parameters, what it found, what was marked from it) or delete runs. A new run "
            "first takes back what the previous one marked.")
        self._qc_runs_menu.aboutToShow.connect(self._fill_qc_runs_menu)
        report = QPushButton("Report...")
        report.setObjectName("tb-btn")
        report.setToolTip("Every channel and every flagged segment, with the reasons, and "
                          "how to read them")
        report.clicked.connect(self.show_quality_report)
        bar.addWidget(report)
        settings = QPushButton("Settings...")
        settings.setObjectName("tb-btn")
        settings.setToolTip("The check's parameters (channel types, segment length, "
                            "thresholds, measures), in the advanced controls")
        settings.clicked.connect(lambda: self.open_section("signal.qc"))
        bar.addWidget(settings)

        self.qc_expand_button = header.add_corner(corner_button(
            "tracks_scroll", "Expand plots: each QC plot at a readable height, in a "
            "scrolling column (off: they share the room)", checkable=True))
        self.qc_expand_button.toggled.connect(
            lambda on: self._run_ui("traces.qc_view", scroll=bool(on)))
        # Fold, maximise and the grip come from the dock area (decorate);
        # close switches QC off, as the toolbar's QC button does.
        self.qc_close_button = header.add_corner(corner_button(
            "close", "Hide the QC plots: switch QC off (Q)"))
        self.qc_close_button.clicked.connect(
            lambda: self._run_ui("traces.quality", value=False))
        self.qc_header = header
        v.addWidget(header)
        self.qc_tracks = TracksPanel(self.ctx, left_axis_px=56)
        self.qc_tracks.describe_x = self._describe_qc_x
        self.qc_tracks.clicked.connect(self._qc_go_to)
        self.qc_tracks.row_clicked.connect(self._qc_go_to_cell)
        self.qc_tracks.order_changed.connect(
            lambda order: self._run_ui("traces.qc_view", order=order))
        self.qc_tracks.hide_requested.connect(self._hide_qc_track)
        self.qc_tracks.align_source = self._qc_area
        v.addWidget(self.qc_tracks, 1)
        row.setVisible(False)
        self._qc_tracks_key = None
        self._quality: Optional[dict] = None
        #: (recording, parameters) the QC on screen was computed for.
        self._quality_of: Optional[tuple] = None
        #: The QC run on screen (an id in the recording's runs), runs kept in
        #: memory where the dataset cannot be written (view only), and the
        #: marks of a run being opened again, put back once it is computed.
        self._qc_run_id: Optional[str] = None
        self._qc_runs_memory: dict[str, list] = {}
        #: Results of runs that could not be kept in a dataset, this session.
        self._qc_results_memory: dict[tuple, dict] = {}
        self._qc_inputs: dict = {}
        self._pending_run_marks: Optional[dict] = None
        return row

    # -- the QC plots ----------------------------------------------------------

    def _qc_track_list(self) -> list[dict]:
        """The plots to show, in the user's order, without the hidden ones."""
        from ....viz.compute.meeg_qc import tracks as qc_tracks

        res = self.quality_result()
        if res is None:
            return []
        tr = self.ctx.scene.traces
        made = qc_tracks(res, tr.qc_metrics, tr.qc_types or None)
        made = [t for t in made if t["id"] not in tr.qc_hidden]
        rank = {tid: k for k, tid in enumerate(tr.qc_order)}
        # Tracks the user never moved keep their default place, after those
        # the user did.
        return sorted(made, key=lambda t: (rank.get(t["id"], len(rank)),
                                           [m["id"] for m in made].index(t["id"])))

    def _sync_qc_tracks(self) -> None:
        tr = self.ctx.scene.traces
        # Rebuilt only when what they show changes; moving through the
        # recording only moves the window drawn on them.
        key = (id(self._quality), tuple(tr.qc_metrics), tuple(tr.qc_types),
               tuple(tr.qc_order), tuple(tr.qc_hidden), tr.qc_scroll)
        tracks = self._qc_track_list() if key != self._qc_tracks_key else None
        if tracks is not None:
            self._qc_tracks_key = key
            self.qc_tracks.set_mode("scroll" if tr.qc_scroll else "fit")
            self.qc_tracks.set_tracks(tracks, x_label="Time (s)")
        if self.qc_tracks.cards():
            src = self.source
            if src is not None:
                self.qc_tracks.set_x_range(0.0, float(src.duration))
                from ....viz.compute.meeg_qc import flagged_segments

                res = self.quality_result()
                start = float(res.get("start_time", 0.0))
                # Merged: overlapping (Gaussian) windows shade once.
                spans = [(t - start, t - start + d) for t, d in flagged_segments(res)]
                self.qc_tracks.set_regions(spans)
                self.qc_tracks.set_window((tr.t0, min(tr.t0 + tr.width, src.duration)))
                cursor = self.ctx.scene.cursor.time
                self.qc_tracks.set_marker(None if cursor is None
                                          else float(cursor) - float(src.start_time))
        for mid, act in self._qc_metric_actions.items():
            if act.isChecked() != (mid in tr.qc_metrics):
                act.blockSignals(True)
                act.setChecked(mid in tr.qc_metrics)
                act.blockSignals(False)
        if self.qc_expand_button.isChecked() != tr.qc_scroll:
            self.qc_expand_button.blockSignals(True)
            self.qc_expand_button.setChecked(tr.qc_scroll)
            self.qc_expand_button.blockSignals(False)

    def _sync_dock(self) -> None:
        """The panels where the scene arranges them."""
        tr = self.ctx.scene.traces
        self.dock.set_state(tr.dock, tr.folded)
        self.qc_tracks.request_align()

    def _set_qc_on_open(self, on: bool) -> None:
        if self.ctx.settings.qc.on_open != bool(on):
            self.ctx.settings_hub.update(lambda st: setattr(st.qc, "on_open", bool(on)))

    def _toggle_qc_metric(self, metric: str, on: bool) -> None:
        tr = self.ctx.scene.traces
        metrics = list(tr.qc_metrics)
        if on and metric not in metrics:
            metrics.append(metric)
        elif not on and metric in metrics:
            metrics.remove(metric)
        # Asking for a measure again shows every type of it again.
        hidden = [h for h in tr.qc_hidden if not (on and h.startswith(f"{metric}:"))]
        self._run_ui("traces.qc_view", metrics=metrics, hidden=hidden)

    def _fill_qc_types_menu(self) -> None:
        menu = self._qc_types_menu
        menu.clear()
        res = self.quality_result()
        present = list((res or {}).get("types", {}).items())
        every = menu.addAction("All types")
        every.setCheckable(True)
        every.setData("")
        every.triggered.connect(lambda: self._run_ui("traces.qc_view", types=[]))
        menu.addSeparator()
        for t, info in present:
            act = menu.addAction(info["label"])
            act.setCheckable(True)
            act.setData(t)
            act.triggered.connect(lambda on, ty=t: self._toggle_qc_type(ty, on))
        if not present:
            menu.addAction("Switch QC on to list the types").setEnabled(False)
        self._sync_qc_types_menu()

    def _sync_qc_types_menu(self) -> None:
        """The types menu's ticks as the scene says (it stays open while
        types are switched)."""
        tr = self.ctx.scene.traces
        for act in self._qc_types_menu.actions():
            t = act.data()
            if not act.isCheckable() or t is None:
                continue
            act.setChecked(not tr.qc_types if t == "" else (not tr.qc_types
                                                            or t in tr.qc_types))

    def _toggle_qc_type(self, ch_type: str, on: bool) -> None:
        res = self.quality_result() or {}
        every = list(res.get("types", {}))
        tr = self.ctx.scene.traces
        shown = list(tr.qc_types or every)
        if on and ch_type not in shown:
            shown.append(ch_type)
        elif not on and ch_type in shown:
            shown.remove(ch_type)
        if not shown:
            return    # at least one type: an empty panel helps nobody
        self._run_ui("traces.qc_view", types=[] if set(shown) == set(every) else shown)

    def _hide_qc_track(self, track_id: str) -> None:
        tr = self.ctx.scene.traces
        self._run_ui("traces.qc_view", hidden=list(tr.qc_hidden) + [track_id])

    # -- the sensor map ----------------------------------------------------------

    def _sync_sensor_map(self, paths=()) -> None:
        """Show or hide the map with the scene, and bring it up to date when
        something it shows changed."""
        tr = self.ctx.scene.traces
        panel = self.sensor_panel
        want = bool(tr.sensors and self.source is not None and panel.has_positions())
        if want != self.dock.is_shown("sensors"):
            # Shown: its showEvent draws it (unless it is folded).
            self.dock.set_shown("sensors", want)
            return
        if want and (not paths or any(
                p in ("traces.sensors", "traces.time", "cursor.time", "traces.filter",
                      "traces.look", "traces.quality", "traces.channels", "scene")
                or p.startswith("sources")
                for p in paths)):
            panel.refresh()

    def show_channel(self, name: str) -> None:
        """A sensor clicked on the map: its channel on the traces, outlined at
        the time cursor (the page's middle without one)."""
        src = self.source
        if src is None or name not in src.ch_names:
            return
        tr = self.ctx.scene.traces
        cursor = self.ctx.scene.cursor.time
        onset = (float(cursor) if cursor is not None
                 else float(src.start_time) + float(tr.t0) + float(tr.width) / 2.0)
        self._run_ui("traces.go_to", channel=name, onset=onset)
        self.viewer.status_message.emit(f"{name} (outlined on the traces)")

    def _describe_qc_x(self, x: float) -> str:
        from ....viz.compute.meeg_qc import window_at

        res = self.quality_result()
        if res is None:
            return f"{x:.1f} s"
        lo, hi = window_at(res, x)
        return f"{lo:.1f} to {hi:.1f} s"

    def _qc_go_to(self, x: float) -> None:
        tr = self.ctx.scene.traces
        self._run_ui("time.set", t0=max(0.0, float(x) - 0.4 * tr.width))

    def _qc_go_to_cell(self, x: float, channel: str) -> None:
        """A cell of a channel map: that channel, over that segment, on the
        traces, outlined, with the time cursor at its start."""
        res = self.quality_result()
        src = self.source
        if res is None or src is None:
            return
        from ....viz.compute.meeg_qc import window_at

        start, end = window_at(res, x)
        self._run_ui("traces.go_to", channel=channel, onset=float(src.start_time) + start,
                     duration=end - start)
        self.viewer.status_message.emit(
            f"{channel}, {start:.1f} to {end:.1f} s (outlined on the traces)")

    def qc_lined_up(self) -> bool:
        """Whether the QC plots sit right under (or over) the traces, as
        wide as them: then their axes line up with the traces' as one
        figure. Anywhere else (beside them, across the whole width under
        the traces and the sensor map) the plots keep their own axes and use
        all their width: nothing is cut under another panel."""
        rects = self.dock._rects
        t, q = rects.get("traces"), rects.get("qc")
        if t is None or q is None or self.dock.maximised or "qc" in self.dock.folded:
            return False
        from .. import fonts

        tol = fonts.px(24)
        return abs(t.left() - q.left()) <= tol and abs(t.right() - q.right()) <= tol

    def _qc_area(self) -> Optional[tuple[int, int]]:
        """The QC plots' left and right edges: the traces' plot area, its
        right edge pulled in to where the plots can reach."""
        traces = self._traces
        reach = self.qc_tracks.reach()
        lined_up = self.qc_lined_up()
        if (traces is None or reach is None or not traces.plot.isVisible()
                or not lined_up):
            # Not under the traces, there is no edge to share: the plots
            # keep their own axes.
            if traces is not None and getattr(self, "_traces_right_margin", 0):
                self._traces_right_margin = 0
                pi = traces.plot.getPlotItem()
                m = pi.layout.getContentsMargins()
                pi.layout.setContentsMargins(m[0], m[1], 0, m[3])
            if not lined_up:
                for card in self.qc_tracks.cards():
                    card.align(card.plot.mapToGlobal(card.plot.rect().topLeft()).x() + 56,
                               card.plot.mapToGlobal(card.plot.rect().topRight()).x() - 6)
            return None
        plot = traces.plot
        pi = plot.getPlotItem()
        r = pi.getViewBox().sceneBoundingRect()
        left = plot.mapToGlobal(plot.mapFromScene(r.topLeft())).x()
        right = plot.mapToGlobal(plot.mapFromScene(r.topRight())).x()
        # The traces' right edge pulled in to where the QC plots can reach.
        current = getattr(self, "_traces_right_margin", 0)
        full_right = right + current
        margin = int(max(0, full_right - reach[1]))
        if margin != current:
            self._traces_right_margin = margin
            m = pi.layout.getContentsMargins()
            pi.layout.setContentsMargins(m[0], m[1], margin, m[3])
        return int(max(left, reach[0])), int(min(full_right - margin, reach[1]))

    def _sync_quality(self) -> None:
        """Start QC the first time it is switched on for a recording (or
        when its parameters change); show or hide its plots and flags."""
        tr = self.ctx.scene.traces
        src = self.source
        on = bool(tr.quality and src is not None and self._file_kind == "meeg")
        settings = self.ctx.settings.meeg_qc
        # Checked again when the recording OR the user's parameters change.
        key = (id(src), settings.model_dump_json())
        if on and self._quality_of != key:
            from ....viz.commands.signal import bad_channels
            from ....viz.compute.meeg_qc import quality
            from ....viz.data.signal import line_frequency

            # Every run is its own: what the previous run marked is taken
            # back first (one undoable step), so a channel it marked is
            # checked again and can be unmarked (round 5: it stayed grey,
            # left out of the new check and out of reach of Unmark).
            self._quality_of = key
            self._quality = None
            self._qc_run_id = None
            marks = tr.qc_marks
            if marks.channels or marks.segments:
                # Directly, not through _run_ui: a sync must not skip it.
                self.ctx.run("qc.unmark")
            line_freq = line_frequency(src)
            exclude = bad_channels(self.ctx.store)
            self._qc_inputs = self._quality_inputs(src, line_freq, exclude)
            # Kept from an earlier run with these parameters on this
            # recording: read back, not computed again (round 6, request 7).
            kept = self._kept_quality(settings)
            if kept is not None:
                run, result = kept
                if not self._pending_run_marks:
                    self._pending_run_marks = dict(run.get("marks") or {})
                self._quality_ready(result, kept=True)
                return
            self.viewer.loading_changed.emit(True, "Running QC on the recording")
            self.ctx.jobs.start("quality", self._generation, quality, src,
                                settings=settings, line_freq=line_freq, exclude=exclude)
        shown = on and self._quality is not None and self._quality_of == key
        if self.dock.is_shown("qc") != shown:
            self.dock.set_shown("qc", shown)
        if shown:
            self._sync_qc_tracks()
            self.qc_tracks.request_align()
        if self._traces is not None:
            flags = self._quality_flags() if shown else {}
            if flags != getattr(self._traces, "quality_flags", {}):
                self._traces.set_quality_flags(flags)

    @staticmethod
    def _quality_inputs(src, line_freq, exclude) -> dict:
        """What a QC result depends on besides its parameters and the file
        (``qc_cache`` checks the file): the sampling rate and length (a
        resampled recording is another), the channels left out, the mains
        frequency."""
        return {"sfreq": float(src.sfreq), "n_times": int(src.n_times),
                "exclude": sorted(exclude),
                "line_freq": None if line_freq is None else float(line_freq)}

    def _kept_quality(self, settings) -> Optional[tuple[dict, dict]]:
        """The run with ``settings`` on this recording's inputs and its kept
        result, when both are there and still hold; else None."""
        from ....viz import qc_runs

        src = self.source
        if src is None:
            return None
        run = qc_runs.find_run(self.qc_runs(), settings.model_dump(mode="json"),
                               self._qc_inputs)
        if run is None:
            return None
        root = self._qc_runs_root()
        if root is None:
            result = self._qc_results_memory.get((str(src.path), run.get("id")))
        else:
            result = qc_runs.kept_result(root, src.path, run)
        return (run, result) if result is not None else None

    def _quality_ready(self, result: dict, *, kept: bool = False) -> None:
        """A QC result on screen: computed now, or (``kept``) read back."""
        self.viewer.loading_changed.emit(False, "")
        self._quality = result
        if self.source is not None:
            from ....viz.compute.meeg_qc import qc_events

            # The beats and blinks become an event source (Events menu,
            # and Show events for a recording with none of its own).
            self.source.events_qc = qc_events(result)
            self.sync_widgets()
            self.viewer.refresh_actions()
        self._record_qc_run(result, kept=kept)
        self._sync_quality()
        self._sync_sensor_map(("traces.quality",))
        self.controls.sync()
        how = "read back from the last run with these parameters" if kept else ""
        self.viewer.status_message.emit(f"QC: {result['summary']}"
                                        + (f" ({how})" if how else ""))

    def _quality_flags(self) -> dict:
        tokens = {"noisy": "warning", "flat": "accent", "uncorrelated": "warning",
                  "line noise": "purple"}
        out = {}
        for c in (self._quality or {}).get("channels", []):
            if c["reasons"]:
                follows = ("" if c.get("follows") is None
                           else f", follows its type at {c['follows']:.2f}")
                text = (", ".join(c["reasons"]) + f" (against the other {c['label']} "
                        f"channels: STD {c['std_z']:+.1f} z, peak-to-peak "
                        f"{c['ptp_z']:+.1f} z{follows})")
                out[c["name"]] = (tokens[c["reasons"][0]], text)
        return out

    def quality_result(self) -> Optional[dict]:
        """What the QC found for the recording on screen, or None."""
        src = self.source
        if self._quality is None or src is None or not self._quality_of:
            return None
        return self._quality if self._quality_of[0] == id(src) else None

    def on_settings_changed(self) -> None:
        """The QC parameters changed (here or on the Settings page): show
        them, and check again when QC is on. Other settings (a section
        folded) leave a half-edited form alone."""
        params = self.ctx.settings.meeg_qc.model_dump_json()
        if params == self._qc_params:
            return
        self._qc_params = params
        self.controls.put_qc_settings(self.ctx.settings.meeg_qc)
        self._sync_quality()
        self.controls.sync()

    def recheck_quality(self) -> None:
        """Run the QC again (new parameters, or bad channels marked since)."""
        self._quality_of = None
        if self.ctx.scene.traces.quality:
            self._sync_quality()
        else:
            self._run_ui("traces.quality", value=True)

    #: Why QC suggests a channel is bad. Line noise alone is not among them:
    #: it is usually the room, which a notch filter removes, not the channel.
    SUGGESTED_REASONS = ("flat", "noisy", "uncorrelated")
    #: What a flagged segment is labelled, by why it was flagged.
    SEGMENT_LABELS = (("BAD_muscle", "Muscle"), ("BAD_jump", "Jumps"),
                      ("BAD_noise", "Noise"))

    def _qc_channels(self, reasons=None, *, marked: bool = False) -> list[str]:
        """The channels QC found with any of ``reasons`` (default: the
        suggested ones): not marked bad yet, or (``marked``) marked bad now."""
        from ....viz.commands.signal import bad_channels

        res = self.quality_result()
        if not res:
            return []
        wanted = set(reasons or self.SUGGESTED_REASONS)
        bads = bad_channels(self.ctx.store)
        return [c["name"] for c in res["channels"]
                if wanted & set(c["reasons"]) and (c["name"] in bads) == marked]

    def _qc_segments(self, label=None) -> dict[str, list]:
        """The flagged segments, ``(onset, duration)`` by the label each gets
        (only ``label``'s when given)."""
        from ....viz.compute.meeg_qc import bad_label

        res = self.quality_result()
        if res is None:
            return {}
        step = float(res["segment_s"])
        by_label: dict[str, list] = {}
        for t, bad, kinds in zip(res["times"], res["flagged"], res["segment_kinds"]):
            if not bad:
                continue
            name = bad_label(kinds)
            if label is None or name == label:
                by_label.setdefault(name, []).append((float(t), step))
        return by_label

    def mark_channels(self, reasons=None, names=None) -> int:
        """The channels QC found marked bad: the suggested ones (flat, noisy,
        uncorrelated), or those with any of ``reasons`` (or ``names`` from
        the report). One undoable step; QC's own marks, so a new run or
        Unmark takes them back."""
        names = list(names) if names is not None else self._qc_channels(reasons)
        if not names:
            return 0
        self._run_ui("qc.mark", channels=names)
        self.viewer.status_message.emit(
            f"{len(names)} channel{'s' if len(names) != 1 else ''} marked bad; Save to "
            "dataset writes them into the run's _channels.tsv")
        return len(names)

    def qc_marked_channels(self, reasons=None) -> list[str]:
        """The channels QC marked that are bad now: all of them, or those the
        run on screen found with any of ``reasons``."""
        from ....viz.commands.signal import bad_channels

        marked = set(self.ctx.scene.traces.qc_marks.channels) & bad_channels(self.ctx.store)
        if reasons is None:
            return sorted(marked)
        found = set(self._qc_channels(reasons, marked=True))
        return sorted(marked & found)

    def qc_marked_segments(self, label=None) -> list:
        """The bad segments QC added that are there now (all, or ``label``'s)."""
        from ....viz.commands.signal import bad_spans

        spans = bad_spans(self.ctx.store)
        return [sp for sp in self.ctx.scene.traces.qc_marks.segments
                if sp in spans and (label is None or sp.label == label)]

    def unmark_channels(self, reasons=None) -> int:
        """The channels QC marked (all of them, or those the run on screen
        found with any of ``reasons``) marked good again; one marked by hand
        stays bad. One undoable step."""
        names = self.qc_marked_channels(reasons)
        if not names:
            return 0
        self._run_ui("qc.unmark", channels=names, segments=False)
        self.viewer.status_message.emit(
            f"{len(names)} channel{'s' if len(names) != 1 else ''} no longer marked bad")
        return len(names)

    def unmark_segments(self, label=None) -> int:
        """The bad segments QC added (all, or ``label``'s) deleted; a segment
        drawn by hand stays."""
        n = len(self.qc_marked_segments(label))
        if not n:
            return 0
        self._run_ui("qc.unmark", channels=[], labels=[label] if label else None)
        self.viewer.status_message.emit(
            f"{n} flagged segment{'s' if n != 1 else ''} no longer marked bad")
        return n

    def unmark_all(self) -> int:
        """Everything QC marked, taken back in one undoable step."""
        n = len(self.qc_marked_channels()) + len(self.qc_marked_segments())
        if n:
            self._run_ui("qc.unmark")
            self.viewer.status_message.emit(
                f"Everything QC marked is no longer marked bad ({n})")
        return n

    def mark_segments(self, label=None) -> int:
        """The flagged segments as bad segments, labelled by why
        (``BAD_muscle``, ``BAD_jump``, ``BAD_noise``), or only ``label``'s;
        QC's own marks, one undoable step."""
        found = self._qc_segments(label)
        segments = [(t, d, name) for name, pairs in found.items() for t, d in pairs]
        n = len(segments)
        if n:
            self._run_ui("qc.mark", segments=segments)
        if n:
            self.viewer.status_message.emit(
                f"{n} flagged segment{'s' if n != 1 else ''} marked bad; Save to dataset "
                "writes them into the run's events.tsv")
        return n

    #: The reasons QC gives a channel, as the menus name them.
    CHANNEL_REASONS = (
        ("flat", "Flat", "No signal: disconnected, or saturated"),
        ("noisy", "Noisy", "Far louder than the others of its type, and not following them"),
        ("uncorrelated", "Uncorrelated", "At a normal level but not following the others of "
                                         "its type"),
        ("line noise", "Line noise", "Strong power at the mains frequency. Not suggested: it "
                                     "is usually the room, which a notch filter removes"))

    def _fill_qc_mark_menu(self) -> None:
        """Mark what QC found as bad, or unmark what it marked: the same
        items in both halves, counted for the QC on screen (a count of zero
        is shown, disabled, so the menu never changes shape)."""
        from ...combo_popup import menu_section
        from ..menus import submenu

        menu = self._qc_mark_menu
        menu.clear()

        def item(target, text: str, n: int, tip: str, run, after: str = "") -> None:
            act = target.addAction(f"{text} ({n}){after}")
            act.setToolTip(tip)
            act.setEnabled(n > 0)
            act.triggered.connect(lambda _c=False: run())

        menu_section(menu, "Mark as bad")
        item(menu, "Suggested channels", len(self._qc_channels()),
             "Every channel QC found flat, noisy or uncorrelated with the others of "
             "its type, not marked bad yet", self.mark_channels)
        by_reason = submenu(menu, "Channels by reason")
        by_reason.setToolTipsVisible(True)
        for reason, text, tip in self.CHANNEL_REASONS:
            item(by_reason, text, len(self._qc_channels((reason,))), tip,
                 lambda r=reason: self.mark_channels((r,)))
        segments = self._qc_segments()
        item(menu, "Flagged segments", sum(len(v) for v in segments.values()),
             "Every segment QC flagged, each labelled by why", self.mark_segments)
        by_why = submenu(menu, "Segments by why")
        by_why.setToolTipsVisible(True)
        for label, text in self.SEGMENT_LABELS:
            item(by_why, text, len(segments.get(label, [])),
                 f"The segments flagged for {text.lower()}, labelled {label}",
                 lambda lab=label: self.mark_segments(lab), after=f", as {label}")
        menu_section(menu, "Unmark what QC marked")
        everything = len(self.qc_marked_channels()) + len(self.qc_marked_segments())
        item(menu, "Everything QC marked", everything,
             "Every channel and segment marked from QC, marked good again (whatever "
             "run marked them; those marked by hand stay)", self.unmark_all)
        item(menu, "Channels", len(self.qc_marked_channels()),
             "The channels marked from QC, marked good again", self.unmark_channels)
        by_reason = submenu(menu, "Channels by reason")
        by_reason.setToolTipsVisible(True)
        for reason, text, tip in self.CHANNEL_REASONS:
            item(by_reason, text, len(self.qc_marked_channels((reason,))),
                 tip + " (as the QC on screen found them)",
                 lambda r=reason: self.unmark_channels((r,)))
        item(menu, "Segments", len(self.qc_marked_segments()),
             "The bad segments QC added, deleted (one drawn by hand stays)",
             self.unmark_segments)
        by_why = submenu(menu, "Segments by why")
        by_why.setToolTipsVisible(True)
        for label, text in self.SEGMENT_LABELS:
            item(by_why, text, len(self.qc_marked_segments(label)),
                 f"The segments QC marked {label}", lambda lab=label: self.unmark_segments(lab))
        menu_section(menu, "When QC finishes")
        auto = menu.addAction("Mark what it finds at once")
        auto.setCheckable(True)
        auto.setChecked(bool(self.ctx.settings.qc.mark_found))
        auto.setToolTip(type(self.ctx.settings.qc).model_fields["mark_found"].description)
        auto.triggered.connect(lambda on: self.ctx.settings_hub.update(
            lambda st: setattr(st.qc, "mark_found", bool(on))))

    # -- QC runs ---------------------------------------------------------------

    def _qc_runs_root(self) -> Optional[Path]:
        """The dataset the recording's runs are kept in, or None (a folder
        open view only, or a recording outside a dataset: kept in memory)."""
        return self.dataset_root()

    def dataset_root(self) -> Optional[Path]:
        """The BIDS dataset holding the recording, when it can be written
        (QC runs and scenes are kept there), else None."""
        from ....viz.bids import dataset_root

        if self.source is None or getattr(self.viewer, "read_only", False):
            return None
        # Only into a BIDS dataset (the one holding the recording): a raw
        # folder previewed from the Converter is never written into.
        for root in (dataset_root(self.source.path), self.viewer.current_root()):
            if root is not None and (Path(root) / "dataset_description.json").is_file():
                return Path(root)
        return None

    def qc_runs(self) -> list[dict]:
        """This recording's QC runs, the newest first."""
        from ....viz import qc_runs

        if self.source is None:
            return []
        root = self._qc_runs_root()
        if root is None:
            return list(self._qc_runs_memory.get(str(self.source.path), []))
        return qc_runs.load_runs(root, self.source.path)

    def _write_qc_runs(self, runs: list[dict]) -> None:
        from ....viz import qc_runs

        root = self._qc_runs_root()
        if root is not None:
            try:
                qc_runs.save_runs(root, self.source.path, runs)
                return
            except OSError as exc:
                self.viewer.status_message.emit(
                    f"The QC runs could not be kept in the dataset ({exc}): kept for this "
                    "session")
        self._qc_runs_memory[str(self.source.path)] = list(runs)

    def _record_qc_run(self, result: dict, *, kept: bool = False) -> None:
        """Keep the run on screen: a run with the same parameters on the same
        recording is the same run (its marks kept), its whole result kept
        with it (unless it was just read back, ``kept``). Then its marks:
        a run opened again gets them back; a run computed afresh marks what
        it found when Settings say so (round 6, request 8)."""
        from ....viz import qc_runs

        if self.source is None:
            return
        settings = self.ctx.settings.meeg_qc.model_dump(mode="json")
        inputs = dict(getattr(self, "_qc_inputs", None) or {})
        runs = self.qc_runs()
        same = qc_runs.find_run(runs, settings, inputs)
        if same is not None:
            run = dict(same)
            run["found"] = qc_runs.summarise(result)
            runs = [run] + [r for r in runs if r.get("id") != same.get("id")]
        else:
            run = qc_runs.make_run(settings, result, inputs=inputs)
            runs = qc_runs.add_run(runs, run)
        self._qc_run_id = run["id"]
        pending, self._pending_run_marks = self._pending_run_marks, None
        if not pending and not kept:
            # A run computed afresh starts with nothing marked from it.
            runs = qc_runs.with_marks(runs, run["id"], {})
        self._write_qc_runs(runs)
        if not kept:
            self._keep_quality_result(run, result)
        if pending:
            channels = list(pending.get("channels") or [])
            segments = [tuple(sp) for sp in pending.get("segments") or [] if len(sp) == 3]
            if channels or segments:
                self.ctx.run("qc.mark", channels=channels, segments=segments)
        elif not kept and self.ctx.settings.qc.mark_found:
            self._mark_found()

    def _keep_quality_result(self, run: dict, result: dict) -> None:
        from ....viz import qc_runs

        root = self._qc_runs_root()
        if root is None or qc_runs.keep_result(root, self.source.path, run, result) is None:
            # A folder open view only (or a dataset that cannot be written):
            # kept for the session.
            self._qc_results_memory[(str(self.source.path), run["id"])] = result

    def _mark_found(self) -> int:
        """What QC found, marked bad at once as its own marks (one undoable
        step): the suggested channels and the flagged segments."""
        channels = self._qc_channels()
        segments = [(t, d, name) for name, pairs in self._qc_segments().items()
                    for t, d in pairs]
        if not channels and not segments:
            return 0
        self.ctx.run("qc.mark", channels=channels, segments=segments)
        n_c, n_s = len(channels), len(segments)
        self.viewer.status_message.emit(
            f"QC marked {n_c} channel{'s' if n_c != 1 else ''} and {n_s} segment"
            f"{'s' if n_s != 1 else ''} bad (Unmark in the QC menu, or Undo)")
        return n_c + n_s

    def _remember_run_marks(self) -> None:
        """The run on screen keeps what is marked from it now."""
        from ....viz import qc_runs

        if self._qc_run_id is None or self.source is None:
            return
        marks = self.ctx.scene.traces.qc_marks
        wanted = {"channels": list(marks.channels),
                  "segments": [[sp.onset, sp.duration, sp.label] for sp in marks.segments]}
        runs = self.qc_runs()
        run = next((r for r in runs if r.get("id") == self._qc_run_id), None)
        if run is None or (run.get("marks") or {}) == wanted:
            return
        self._write_qc_runs(qc_runs.with_marks(runs, self._qc_run_id, wanted))

    def open_qc_run(self, run_id: str) -> bool:
        """Open a run again: its parameters become the check's, its result
        is read back (computed again only when the recording changed since;
        what the run on screen marked is taken back first) and what was
        marked from it is marked again."""
        from ....viz.settings import MeegQcSettings

        run = next((r for r in self.qc_runs() if r.get("id") == run_id), None)
        if run is None:
            return False
        try:
            settings = MeegQcSettings.model_validate(run.get("settings") or {})
        except ValueError as exc:
            self.viewer.status_message.emit(f"That run cannot be opened again: {exc}")
            return False
        self._pending_run_marks = dict(run.get("marks") or {})
        if settings != self.ctx.settings.meeg_qc:
            self.ctx.settings_hub.update(lambda s: setattr(s, "meeg_qc", settings))
        self.recheck_quality()
        return True

    def delete_qc_runs(self, run_id: Optional[str] = None) -> int:
        """Delete one run (``run_id``) or every run of this recording. What
        is on screen and what is marked stay: only the record goes."""
        from ....viz import qc_runs

        runs = self.qc_runs()
        left = qc_runs.without(runs, run_id)
        if len(left) == len(runs):
            return 0
        self._write_qc_runs(left)
        if run_id is None or run_id == self._qc_run_id:
            self._qc_run_id = None
        return len(runs) - len(left)

    def _fill_qc_runs_menu(self) -> None:
        """Every run of this recording: open one again, delete runs."""
        from PyQt6.QtGui import QFont

        from ....viz import qc_runs
        from ...combo_popup import menu_section
        from ..menus import submenu

        menu = self._qc_runs_menu
        menu.clear()
        runs = self.qc_runs()
        menu_section(menu, "QC runs of this recording")
        if not runs:
            none = menu.addAction("None yet: each run is kept when it finishes")
            none.setEnabled(False)
        for run in runs:
            title, detail = qc_runs.describe(run)
            act = menu.addAction(title)
            act.setCheckable(True)
            current = run.get("id") == self._qc_run_id
            act.setChecked(current)
            act.setToolTip(detail + ("\n(On screen.)" if current else
                                     "\nOpen it again: its result read back (computed "
                                     "again only if the recording changed), with what "
                                     "was marked from it."))
            if current:
                font = QFont(act.font())
                font.setBold(True)
                act.setFont(font)
            act.triggered.connect(lambda _c=False, rid=run.get("id"), on=current:
                                  None if on else self.open_qc_run(rid))
        if runs:
            menu.addSeparator()
            delete = submenu(menu, "Delete a run")
            for run in runs:
                title, _detail = qc_runs.describe(run)
                d = delete.addAction(title)
                d.triggered.connect(lambda _c=False, rid=run.get("id"):
                                    self.delete_qc_runs(rid))
            every = menu.addAction(f"Delete every run ({len(runs)})")
            every.triggered.connect(lambda _c=False: self._confirm_delete_qc_runs())
        menu.addSeparator()
        where = (f"Kept in the dataset, {qc_runs.RUNS.as_posix()}"
                 if self._qc_runs_root() is not None
                 else "Kept for this session (not in a dataset that can be written)")
        note = menu.addAction(where)
        note.setEnabled(False)

    def _confirm_delete_qc_runs(self) -> None:
        n = len(self.qc_runs())
        answer = QMessageBox.question(
            self.viewer, "Delete every QC run",
            f"Delete the {n} QC run{'s' if n != 1 else ''} kept for this recording? What is "
            "on screen and what is marked bad stay.")
        if answer == QMessageBox.StandardButton.Yes:
            self.delete_qc_runs()

    # -- saving (round 5, request 11) -------------------------------------------

    def _widget_save(self) -> QWidget:
        """What can be KEPT, as the image viewer's Save menu: a picture of
        the whole arrangement or of one panel, the look as a preset, a scene
        of this recording in the dataset, the command line of the view."""
        from ... import icons

        btn = QPushButton("Save")
        btn.setObjectName("tb-btn-toggle")
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setIcon(icons.icon("save"))
        btn.setIconSize(QSize(16, 16))
        self.viewer.action_manager.track_icon(btn, "save")
        btn.setToolTip("Save a picture (the whole view or one panel), a preset of how the "
                       "viewer looks, a scene of this recording in the dataset, or the "
                       "command line of this view")
        menu = popup_menu(btn)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda m=menu: self._fill_save_menu(m))
        self._fill_save_menu(menu)
        btn.setMenu(menu)
        self.save_button = btn
        return btn

    #: The panels a figure is made of: key, title.
    FIGURES = (("traces", "The traces"), ("qc", "The QC plots"),
               ("map", "The sensor map (2-D)"), ("3d", "The sensor map (3-D)"))

    def figure_panel(self, key: str) -> Optional[QWidget]:
        """The widget a panel figure is made of, when it is on screen."""
        panel = self.sensor_panel
        widget = {"traces": self._traces, "qc": self.qc_tracks, "map": panel.canvas,
                  "3d": panel.view3d}.get(key)
        return widget if widget is not None and widget.isVisible() else None

    def _fill_save_menu(self, menu: QMenu) -> None:
        from ....viz import scenes
        from ...combo_popup import menu_section
        from ..menus import submenu

        menu.clear()
        loaded = self.source is not None and self._traces is not None
        menu_section(menu, "Pictures")
        menu.addAction(self.viewer.action("export.screenshot"))
        figures = submenu(menu, "Save a figure of a panel")
        figures.setToolTipsVisible(True)
        for key, title in self.FIGURES:
            act = figures.addAction(f"{title}...",
                                    lambda k=key: self.save_panel_figure(k))
            act.setEnabled(loaded and self.figure_panel(key) is not None)
            act.setToolTip("At screen, print or poster resolution" if key != "3d" else
                           "As drawn on screen (a GL view is not drawn again larger)")
        menu_section(menu, "The look")
        look = menu.addAction("Save the look as a preset...", self._ask_look_name)
        look.setToolTip("How the viewer shows a recording (channels on screen, scale, "
                        "filters, QC plots, the sensor map, the arrangement) under a name, "
                        "to apply to any recording. Without saving, the viewer already "
                        "keeps the look you leave it in")
        look.setEnabled(loaded)
        names = sorted(self.ctx.settings.signal_presets, key=str.lower)
        if names:
            apply = submenu(menu, "Apply a preset")
            for name in names:
                act = apply.addAction(name, lambda n=name: self.apply_look(n))
                act.setEnabled(loaded)
            delete = submenu(menu, "Delete a preset")
            for name in names:
                delete.addAction(name, lambda n=name: self.delete_look(n))
        menu_section(menu, "This dataset")
        root = self.dataset_root()
        scene = menu.addAction("Save a scene in this dataset...", self._ask_scene_name)
        scene.setToolTip("This recording, its look, the stretch shown and the channels or "
                         "regions chosen, saved in the dataset (.bidsmgr/viz/scenes) to "
                         "open again or share with someone who has the dataset")
        scene.setEnabled(loaded and root is not None)
        found = scenes.list_scenes(root, kind="signal")
        if found:
            sub = submenu(menu, "Open a scene of this dataset")
            for name, path in found:
                sub.addAction(name, lambda p=path: self.open_scene(p))
        menu.addSeparator()
        line = menu.addAction("Show the command line...", self.show_command_line)
        line.setToolTip("The bidsmgr-view call that opens this recording as it is shown "
                        "(or writes it to a PNG)")
        line.setEnabled(loaded)
        menu.addSeparator()
        menu.addAction(self.viewer.action("view.restore_defaults"))

    def save_panel_figure(self, key: str, path: Optional[Path] = None, *,
                          scale: Optional[float] = None,
                          transparent: Optional[bool] = None) -> Optional[Path]:
        """One panel as a PNG (asked where, and at what resolution)."""
        widget = self.figure_panel(key)
        if widget is None:
            return None
        if scale is None or transparent is None:
            from ..panels.figure_dialog import FigureDialog

            title = dict(self.FIGURES)[key]
            dlg = FigureDialog(f"Save {title[0].lower()}{title[1:]}", parent=self.viewer)
            if run_modal(dlg) != QDialog.DialogCode.Accepted:
                return None
            scale, transparent = dlg.values()
        if path is None:
            from PyQt6.QtWidgets import QFileDialog

            base = self.source.path.name.split(".")[0] if self.source is not None else "signal"
            chosen, _ = QFileDialog.getSaveFileName(self.viewer, "Save the figure",
                                                    f"{base}_{key}.png", "PNG image (*.png)")
            if not chosen:
                return None
            path = Path(chosen)
        image = self.viewer.render_widget(widget, scale=scale, transparent=transparent)
        image.save(str(path), "PNG")
        self.viewer.status_message.emit(f"Saved {Path(path).name}")
        return Path(path)

    def _ask_look_name(self) -> None:
        from PyQt6.QtWidgets import QInputDialog

        name, ok = QInputDialog.getText(self.viewer, "Save the look as a preset",
                                        "Name for this look:")
        if not ok or not name.strip():
            return
        if name.strip() in self.ctx.settings.signal_presets:
            answer = QMessageBox.question(
                self.viewer, "Replace the preset",
                f"A preset called {name.strip()!r} exists. Replace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.save_look(name)

    def save_look(self, name: str) -> None:
        from ....viz.commands.signal import LOOK_KEYS

        name = name.strip()
        if not name:
            return
        state = self.ctx.scene.traces.model_dump(mode="json", include=set(LOOK_KEYS))
        # The QC parameters too (round 6, 9g): QC on opens the same check,
        # read back when it was kept.
        state["qc_settings"] = self.ctx.settings.meeg_qc.model_dump(mode="json")
        self.ctx.settings_hub.update(lambda st: st.signal_presets.__setitem__(name, state))
        self.viewer.status_message.emit(f"Saved the look {name!r}")

    def apply_look(self, name: str) -> bool:
        state = self.ctx.settings.signal_presets.get(name)
        if state is None or self.source is None:
            return False
        state = dict(state)
        self._apply_qc_settings(state.pop("qc_settings", None))
        self._run_ui("traces.look_apply", state=state)
        self.ctx.qstore.flush()
        self.viewer.status_message.emit(f"Applied the look {name!r}")
        return True

    def _apply_qc_settings(self, values) -> None:
        """A look's or scene's QC parameters made the check's (only when they
        differ)."""
        from ....viz.settings import MeegQcSettings

        if not isinstance(values, dict):
            return
        try:
            wanted = MeegQcSettings.model_validate(values)
        except ValueError:
            return
        if wanted != self.ctx.settings.meeg_qc:
            self.ctx.settings_hub.update(lambda st: setattr(st, "meeg_qc", wanted))

    def delete_look(self, name: str) -> None:
        if name in self.ctx.settings.signal_presets:
            self.ctx.settings_hub.update(lambda st: st.signal_presets.pop(name, None))

    def _ask_scene_name(self) -> None:
        from PyQt6.QtWidgets import QInputDialog

        from ....viz import scenes

        root = self.dataset_root()
        if root is None or self.source is None:
            self.viewer.status_message.emit(
                "A scene is saved in a dataset: open a recording from one first.")
            return
        name, ok = QInputDialog.getText(self.viewer, "Save as a scene of this dataset",
                                        "Name for this scene:")
        if not ok or not name.strip():
            return
        if scenes.scene_path(root, name.strip()).is_file():
            answer = QMessageBox.question(
                self.viewer, "Replace the scene",
                f"This dataset has a scene called {name.strip()!r}. Replace it?")
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.save_scene(name)

    def save_scene(self, name: str) -> Optional[Path]:
        """What is on screen, as a scene of the dataset."""
        from ....viz import scenes

        name = name.strip()
        root = self.dataset_root()
        if not name or root is None or self.source is None:
            return None
        data = scenes.signal_snapshot(self.ctx.scene, self.source.path, root, name)
        data["qc_settings"] = self.ctx.settings.meeg_qc.model_dump(mode="json")
        path = scenes.save(root, data)
        self.viewer.status_message.emit(
            f"Saved the scene {name!r} in the dataset ({scenes.SCENES.as_posix()})")
        return path

    def open_scene(self, path: Path) -> bool:
        """Open a saved scene: its recording, read at once, in its look,
        at its stretch, with its channels or regions."""
        from ....viz import scenes
        from ....viz.bids import dataset_root

        try:
            data = scenes.load(Path(path))
        except (OSError, ValueError) as exc:
            self.viewer.status_message.emit(f"Could not open the scene: {exc}")
            return False
        root = self.dataset_root() or dataset_root(Path(path)) or Path(path).parents[3]
        base = scenes.from_rel(root, data["base"])
        if not base.exists():
            self.viewer.status_message.emit(f"The scene's recording is gone: {data['base']}")
            return False
        if self.source is not None and Path(self.source.path).resolve() == base.resolve():
            self._apply_scene(data)
            self.ctx.qstore.flush()
            return True
        self.viewer.navigate(base, root)
        # Set AFTER navigating: opening a file clears what was pending.
        self._pending_scene = data
        return True

    def _apply_scene(self, data: dict) -> None:
        self._apply_qc_settings(data.get("qc_settings"))
        self._run_ui("traces.look_apply", state=dict(data.get("look") or {}))
        if data.get("t0"):
            self._run_ui("time.set", t0=float(data["t0"]))
        if data.get("regions"):
            self._run_ui("traces.regions", regions=list(data["regions"]))
        elif data.get("picks") is not None:
            self._run_ui("traces.pick", names=list(data["picks"]))
        if data.get("cursor") is not None:
            self._run_ui("cursor.time", t=float(data["cursor"]))
        self.viewer.status_message.emit(f"Opened the scene {data.get('name', '')!r}")

    def show_command_line(self):
        """The view on screen as a command line (``viz.reproduce``)."""
        from ....viz import reproduce
        from ..panels.command_line import CommandLineDialog

        if self.source is None:
            return None
        texts = {"Open": reproduce.signal_shell(self.ctx.store),
                 "Screenshot": reproduce.signal_shell(self.ctx.store, screenshot="figure.png")}
        note = ("The same recording, look, stretch and channels, from a terminal. "
                "Screenshot writes the view to a PNG and quits.")
        dlg = CommandLineDialog(self.ctx.store, parent=self.viewer, texts=texts, note=note)
        self.command_line_dialog = dlg
        dlg.show()
        return dlg

    def show_quality_report(self):
        from ..panels.quality_report import QualityReport

        if self._quality is None or self.source is None:
            return None
        dlg = QualityReport(self._quality, self.source.path.name, parent=self.viewer)
        dlg.go_to.connect(lambda t: self._run_ui(
            "time.set", t0=max(0.0, t - self.source.start_time
                               - 0.4 * self.ctx.scene.traces.width)))
        dlg.mark_channels.connect(lambda names: self.mark_channels(names=names))
        dlg.mark_segments.connect(self.mark_segments)
        self.quality_report = dlg
        dlg.show()
        return dlg

    def _build_navigation(self) -> QWidget:
        """|<  <  [the whole recording]  >  >|  and where the window is."""
        from ..canvases.overview import OverviewBar

        nav = QFrame()
        nav.setObjectName("toolbar")
        lay = QHBoxLayout(nav)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(4)
        manager = self.viewer.action_manager
        lay.addWidget(manager.button("time.start"))
        prev = QPushButton("<")
        prev.setObjectName("tb-btn")
        prev.setToolTip(manager.actions["time.prev"].toolTip())
        prev.clicked.connect(lambda: self.viewer.trigger("time.prev"))
        lay.addWidget(prev)
        self.overview = OverviewBar(self.ctx)
        self.overview.setToolTip("The whole recording: activity, events, bad spans and "
                                 "gaps. Click to go there, drag the window, wheel to page.")
        lay.addWidget(self.overview, 1)
        nxt = QPushButton(">")
        nxt.setObjectName("tb-btn")
        nxt.setToolTip(manager.actions["time.next"].toolTip())
        nxt.clicked.connect(lambda: self.viewer.trigger("time.next"))
        lay.addWidget(nxt)
        end = manager.button("time.end")
        lay.addWidget(end)
        # Sized to their text: a push button's default floor is 80 px, and
        # four of them made this row a 540 px floor under the whole pane.
        for btn in (nav.findChildren(QPushButton)):
            fm = btn.fontMetrics()
            btn.setFixedWidth(max(28, fm.horizontalAdvance(btn.text()) + 22))
        self.time_label = ElidedLabel("")
        self.time_label.setObjectName("sidecar-footer-summary")
        lay.addWidget(self.time_label)
        return nav

    # ------------------------------------------------------------------
    # Toolbar widgets
    # ------------------------------------------------------------------

    def toolbar_rows(self):
        return TOOLBAR_ROWS

    def make_widget(self, name: str):
        return {
            "preset": self._widget_preset, "psd": self._widget_psd,
            "layout": self._widget_layout,
            "scale": self._widget_scale, "count": self._widget_count,
            "regions": self._widget_regions, "save": self._widget_save,
        }.get(name, lambda: None)()

    # -- brain regions (round 5, request 7) --------------------------------------

    def _widget_regions(self) -> QWidget:
        """Show only the channels of chosen brain regions: lobes and a side,
        in a menu that stays open while several are ticked."""
        from ... import icons

        btn = QPushButton("Regions")
        btn.setObjectName("tb-btn")
        btn.setIcon(icons.icon("brain_regions"))
        btn.setProperty("viz_icon", "brain_regions")
        btn.setToolTip("Show only the channels of chosen brain regions (frontal, central, "
                       "temporal, parietal, occipital; left, right or both), as the sensor "
                       "map divides them. A click on a region in the map's legend does the "
                       "same.")
        menu = popup_menu(btn)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(lambda m=menu: self._fill_regions_menu(m))
        keep_open(menu, after=lambda m=menu: self._fill_regions_menu(m))
        btn.setMenu(menu)
        self._region_buttons = getattr(self, "_region_buttons", []) + [btn]
        return btn

    def region_counts(self) -> dict[str, dict[str, int]]:
        """Per lobe, per side, how many channels of the type on screen."""
        from ....viz.commands.signal import region_map

        src = self.source
        if src is None:
            return {}
        tr = self.ctx.scene.traces
        shown = {src.ch_names[i] for i in src.picks_for(tr.ch_type)}
        out: dict[str, dict[str, int]] = {}
        for name, (side, lobe) in region_map(src).items():
            if name in shown:
                out.setdefault(lobe, {}).setdefault(side, 0)
                out[lobe][side] += 1
        return out

    def region_side(self) -> str:
        """``both``, ``left`` or ``right``: the side the chosen regions are on."""
        sides = {r.split(" ")[0] for r in self.ctx.scene.traces.regions}
        if sides == {"left"}:
            return "left"
        if sides == {"right"}:
            return "right"
        return "both"

    def region_lobes(self) -> list[str]:
        from ....viz.compute.topomap import LOBES

        chosen = {r.split(" ", 1)[1] for r in self.ctx.scene.traces.regions}
        return [lobe for lobe in LOBES if lobe in chosen]

    def show_regions(self, lobes, side: Optional[str] = None) -> None:
        """Show the channels of ``lobes`` on ``side`` (both by default)."""
        side = side or self.region_side()
        counts = self.region_counts()
        sides = ("left", "midline", "right") if side == "both" else (side,)
        regions = [f"{s} {lobe}" for lobe in lobes for s in sides
                   if counts.get(lobe, {}).get(s)]
        self._run_ui("traces.regions", regions=regions)

    def toggle_region_lobe(self, lobe: str) -> None:
        """A lobe in or out of the regions shown (the legend's click)."""
        lobes = self.region_lobes()
        lobes = [x for x in lobes if x != lobe] if lobe in lobes else lobes + [lobe]
        self.show_regions(lobes)

    def _fill_regions_menu(self, menu: QMenu) -> None:
        from ....viz.compute.topomap import LOBES
        from ...combo_popup import menu_section

        menu.clear()
        counts = self.region_counts()
        lobes = self.region_lobes()
        side = self.region_side()
        menu_section(menu, "Show the channels of")
        every = menu.addAction("Every region (no filter)",
                               lambda: self._run_ui("traces.regions", regions=[]))
        every.setCheckable(True)
        every.setChecked(not lobes)
        every.setProperty("keep_open", True)
        if not counts:
            none = menu.addAction("No sensor positions: no regions")
            none.setEnabled(False)
            return
        for lobe in LOBES:
            n = sum(counts.get(lobe, {}).values())
            act = menu.addAction(f"{lobe.capitalize()} ({n})")
            act.setCheckable(True)
            act.setChecked(lobe in lobes)
            act.setEnabled(n > 0)
            act.setToolTip(f"The {lobe} channels of the type on screen, on the side chosen "
                           "below")
            act.triggered.connect(lambda _c=False, lb=lobe: self.toggle_region_lobe(lb))
        menu_section(menu, "Side")
        for key, text in (("both", "Both sides and the midline"), ("left", "Left"),
                          ("right", "Right")):
            act = menu.addAction(text)
            act.setCheckable(True)
            act.setChecked(key == side)
            act.setEnabled(bool(lobes))
            act.triggered.connect(lambda _c=False, k=key: self.show_regions(
                self.region_lobes(), k))
        self._sync_region_buttons()

    def _sync_region_buttons(self) -> None:
        """The Regions buttons say which regions are shown."""
        lobes = self.region_lobes()
        if not lobes:
            text = "Regions"
        elif len(lobes) <= 2:
            text = "Regions: " + ", ".join(x.capitalize() for x in lobes)
        else:
            text = f"Regions: {len(lobes)}"
        side = self.region_side()
        if lobes and side != "both":
            text += f" ({side})"
        for btn in getattr(self, "_region_buttons", []):
            if btn.text() != text:
                btn.setText(text)

    def _label(self, text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setObjectName("sidecar-footer-summary")
        return lbl

    def _group(self, *widgets) -> QWidget:
        box = QWidget()
        h = QHBoxLayout(box)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        for w in widgets:
            h.addWidget(w)
        return box

    @staticmethod
    def _fit(spin: QDoubleSpinBox, widest: str) -> None:
        """As wide as its widest text in ITS font, whatever the platform,
        DPI or app font scale: a fixed pixel width cut "3600.0 s" off on a
        larger font."""
        spin.ensurePolished()
        spin.setFixedWidth(spin.fontMetrics().horizontalAdvance(widest) + 22)

    def _number(self, lo: float, hi: float, *, step: float, unit: str = "",
                default: Optional[float] = None, log: bool = False,
                decimals: Optional[int] = None, tip: str = "",
                widest: str = "0000.00") -> NumberControl:
        ctl = NumberControl(lo, hi, step=step, unit=unit, default=default, log=log,
                            decimals=decimals)
        ctl.slider.setMinimumWidth(_TOOLBAR_SLIDER_PX)
        ctl.slider.setFixedWidth(_TOOLBAR_SLIDER_PX)
        self._fit(ctl.spin, widest)
        if tip:
            ctl.setToolTip(tip + (f" Double-click the slider for {default:g}."
                                  if default is not None else ""))
        return ctl

    def _widget_channels(self) -> list[QWidget]:
        self.type_combo = QComboBox()
        self.type_combo.setToolTip("Which channel type to show")
        self.type_combo.currentIndexChanged.connect(
            lambda _i: self._run_ui("traces.type", ch_type=self.type_combo.currentData()))
        self.channels_button = QPushButton("Channels...")
        self.channels_button.setObjectName("tb-btn")
        self.channels_button.setToolTip("Pick the channels to show")
        self.channels_button.clicked.connect(self.open_channel_picker)
        self._multi_channel_widgets = [self.type_combo, self.channels_button]
        return list(self._multi_channel_widgets)

    def _widget_count(self) -> QWidget:
        """How many channels are on screen: in the toolbar, beside the
        scaling, since it is changed as often."""
        self.count_control = self._number(
            1, 500, step=1, decimals=0, default=sigcmd.DEFAULT_COUNT, widest="500",
            tip="How many channels are displayed at once (PgUp and PgDown page through "
                "the rest; the wheel scrolls one at a time).")
        self.count_control.value_changed.connect(
            lambda v: self._run_ui("traces.count", n=int(round(v))))
        group = self._group(self._label("Displayed channels"), self.count_control)
        # Shown for MEG and EEG with more than one channel (physio shows them all).
        self._count_group = group
        return group

    def _widget_scale(self) -> list[QWidget]:
        # Logarithmic, every step the same ratio, so the slider is as fine at
        # 0.1 as at 10.
        self.scale_control = self._number(
            0.01, 1000.0, step=0.1, decimals=2, default=1.0, log=True,
            tip="How large the traces are drawn, as a factor of their automatic scale "
                "([ and ] change it from the keyboard).")
        self.scale_control.value_changed.connect(
            lambda v: self._run_ui("traces.scale", value=float(v)))
        self.width_control = self._number(
            0.1, 3600.0, step=0.5, unit="s", decimals=1, default=sigcmd.DEFAULT_WIDTH_S,
            log=True, widest="3600.0 s", tip="Seconds on screen (= and - change it).")
        self.width_control.value_changed.connect(
            lambda v: self._run_ui("time.width", seconds=float(v)))
        return [self._group(self._label("Scaling"), self.scale_control),
                self._group(self._label("Time span"), self.width_control)]

    def _widget_events(self) -> QWidget:
        self.event_source = QComboBox()
        self.event_source.setToolTip("Where the events come from: the run's events.tsv, "
                                     "the trigger channel, or the recording's annotations")
        self.event_source.currentIndexChanged.connect(
            lambda _i: self._run_ui("events.source", which=self.event_source.currentData()))
        return self.event_source

    def _widget_preset(self) -> QWidget:
        self.preset_combo = QComboBox()
        self.preset_combo.setToolTip("A common band, applied at once (the notch is kept); "
                                     "the exact cut-offs and a notch are in the controls "
                                     "column, under Filters")
        self.preset_combo.activated.connect(self._on_preset)
        return self._group(self._label("Filter"), self.preset_combo)

    def _widget_filter_fields(self) -> None:
        """The three cut-offs and their Apply (the controls column)."""
        self.hp_spin, self.lp_spin, self.notch_spin = (QDoubleSpinBox() for _ in range(3))
        for spin, hi, tip in ((self.hp_spin, 500.0, "High-pass (Hz)"),
                              (self.lp_spin, 5000.0, "Low-pass (Hz)"),
                              (self.notch_spin, 1000.0, "Notch (Hz)")):
            spin.setRange(0.0, hi)
            spin.setDecimals(_DECIMALS)
            spin.setSingleStep(0.1)
            spin.setSpecialValueText("Off")
            self._compact(spin)
            spin.setToolTip(f"{tip}. Zero-phase. A cut-off at or above the Nyquist "
                            "frequency is refused, with the reason. Enter applies.")
            spin.lineEdit().returnPressed.connect(self.apply_filters)
        self.filter_apply_button = QPushButton("Apply")
        self.filter_apply_button.setObjectName("tb-btn")
        self.filter_apply_button.setToolTip("Apply the three cut-offs")
        self.filter_apply_button.clicked.connect(self.apply_filters)

    def _compact(self, spin: QDoubleSpinBox, widest: str = "5000.000") -> None:
        """A number field like the sliders' own: no arrows, a decimal point
        whatever the system locale, as wide as its numbers."""
        spin.setObjectName("viz-number")
        spin.setButtonSymbols(QDoubleSpinBox.ButtonSymbols.NoButtons)
        spin.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        spin.setLocale(self._c_locale())
        self._fit(spin, widest)

    @staticmethod
    def _c_locale():
        # A decimal point whatever the system says: "0,010" reads as ten to
        # an English reader (the same reason every number field here is C).
        from PyQt6.QtCore import QLocale

        loc = QLocale(QLocale.Language.C)
        loc.setNumberOptions(QLocale.NumberOption.OmitGroupSeparator)
        return loc

    def _presets(self) -> tuple:
        return PRESETS.get("physio" if self._file_kind == "physio" else "meeg", ())

    def _on_preset(self, index: int) -> None:
        data = self.preset_combo.itemData(index)
        if data is None or data == "custom":
            return
        hp, lp = data
        tr = self.ctx.scene.traces
        try:
            self.ctx.run("traces.filter", hp=hp, lp=lp, notch=tr.notch)
        except ValueError as exc:
            self.viewer.status_message.emit(str(exc))
            QMessageBox.information(self.viewer, "Filter not applied", str(exc))
            self.sync_widgets()
            return
        from ....viz.compute.filters import FilterSpec

        tr = self.ctx.scene.traces
        self.viewer.status_message.emit(
            f"Filter: {FilterSpec(tr.hp, tr.lp, tr.notch).describe()}")

    def _widget_resample(self) -> list[QWidget]:
        self.resample_spin = QDoubleSpinBox()
        self.resample_spin.setRange(0.0, 10000.0)
        self.resample_spin.setDecimals(0)
        self.resample_spin.setSpecialValueText("Off")
        self.resample_spin.setSuffix(" Hz")
        self.resample_spin.setToolTip("A new sampling rate: the recording is resampled "
                                      "on a worker, and the view kept where it is")
        self._compact(self.resample_spin, "10000 Hz")
        self.resample_button = QPushButton("Resample")
        self.resample_button.setObjectName("tb-btn")
        self.resample_button.clicked.connect(self.resample)
        return [self.resample_spin, self.resample_button]

    def _widget_psd(self) -> QWidget:
        btn = QPushButton("PSD")
        btn.setObjectName("tb-btn")
        btn.setToolTip("Welch power spectrum of the channels shown")
        menu = popup_menu(btn)
        self._psd_raw = menu.addAction("Spectrum of the raw signal")
        self._psd_raw.triggered.connect(lambda: self.show_psd(filtered=False))
        self._psd_filtered = menu.addAction("Spectrum of the filtered signal")
        self._psd_filtered.triggered.connect(lambda: self.show_psd(filtered=True))
        menu.aboutToShow.connect(
            lambda: self._psd_filtered.setEnabled(self._filter_active()))
        btn.setMenu(menu)
        self.psd_button = btn
        return btn

    def _widget_layout(self) -> QWidget:
        """Where the traces, the QC plots and the sensor map go: the
        presets, each drawn as its arrangement in a row of diagrams; the
        user's own arrangement, kept; dragging a panel by its grip does the
        rest."""
        from ... import icons

        btn = QPushButton("Layout")
        btn.setObjectName("tb-btn")
        btn.setIcon(icons.icon("dock_layout"))
        btn.setProperty("viz_icon", "dock_layout")
        btn.setToolTip("Where the traces, the QC plots and the sensor map go: an "
                       "arrangement from this menu, or drag a panel by the grip before its "
                       "title onto a side of another panel or along an edge of the viewer")
        menu = popup_menu(btn)
        menu.setToolTipsVisible(True)
        menu.aboutToShow.connect(self._fill_layout_menu)
        keep_open(menu, after=self._fill_layout_menu)
        btn.setMenu(menu)
        self.layout_button = btn
        self._layout_menu = menu
        return btn

    def _dock_colours(self) -> dict:
        """The panels in a layout diagram: the traces in the dim ink, the QC
        plots and the sensor map in two plot colours."""
        theme = self.ctx.theme
        return {"qc": theme.series(1), "sensors": theme.series(3)}

    def _fill_layout_menu(self) -> None:
        """The presets as rows of diagrams (the one in use ringed), the
        user's own arrangement, the folded panels to open, a legend of the
        diagrams' colours."""
        from ....viz import dock
        from ...combo_popup import menu_section
        from .. import layout_menu as lm

        menu = self._layout_menu
        if menu is None or sip.isdeleted(menu):
            return
        menu.clear()
        tr = self.ctx.scene.traces
        theme = self.ctx.theme
        colours = self._dock_colours()
        current = dock.preset_of(tr.dock)

        def refill() -> None:
            if not sip.isdeleted(menu) and menu.isVisible():
                self._fill_layout_menu()

        menu_section(menu, "Arrangements")
        choices = [lm.Choice(key, dock.PRESET_CAPTIONS.get(key, title), tree,
                             key == current, tip=f"{title}: {tip}",
                             run=lambda k=key: self._run_ui("traces.dock", preset=k))
                   for key, title, tip, tree in dock.PRESETS]
        width = lm.button_width([c.caption for c in choices])
        for first in range(0, len(choices), 3):
            lm.diagram_row(menu, "", choices[first:first + 3], theme, spec=dock.SIGNAL,
                           colours=colours, indent=0, width=width, after=refill)
        menu_section(menu, "Your arrangement")
        if tr.dock_custom is not None:
            lm.diagram_row(menu, "", [lm.Choice(
                "own", "As you dragged", tr.dock_custom, not current,
                tip="The panels where you dragged them (kept for the next recording); a "
                    "preset above replaces it on screen, not here",
                run=lambda: self._run_ui("traces.dock", own=True))],
                theme, spec=dock.SIGNAL, colours=colours, indent=0, after=refill)
            forget = menu.addAction("Forget your arrangement",
                                    lambda: self._run_ui("traces.dock", forget=True))
            forget.setProperty("keep_open", True)
            forget.setToolTip("Drop the arrangement you made by dragging; drag a panel to "
                              "make another")
        else:
            hint = menu.addAction("Drag a panel by the grip before its title")
            hint.setEnabled(False)
        if tr.folded:
            menu_section(menu, "Folded")
            for key in tr.folded:
                menu.addAction(f"Open {dock.TITLES.get(key, key)}",
                               lambda k=key: self.dock.set_folded(k, False))
        menu.addSeparator()
        lm.legend_row(menu, [("Traces", theme.dim), ("QC plots", colours["qc"]),
                             ("Sensor map", colours["sensors"])])

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def load(self, path: Path, root: Optional[Path]) -> None:
        if self._memory_timer.isActive():
            self._memory_timer.stop()
            self._remember()
        self._generation += 1
        self._release()
        self._path = Path(path)
        self._root = root
        self._file_kind = "meeg" if formats.is_recording_path(path) else "physio"
        self._relatives = []
        if self._file_kind == "physio":
            from ....viz.data.physio import related_recordings

            try:
                self._relatives = related_recordings(self._path)
            except OSError:
                self._relatives = []
            self.load_signal()
        else:
            self.ctx.jobs.start("meta", self._generation, _read_meta, self._path)

    def load_signal(self) -> None:
        if self._path is None:
            return
        self.viewer.show_loading(f"Loading signal: {self._path.name}")
        self.ctx.jobs.start("signal", self._generation, _open, self._path, self._root,
                            self._file_kind, self.together and len(self._relatives) > 1)

    def _release(self) -> None:
        for tag in ("meta", "signal", "resample", "psd", "overview", "quality"):
            self.ctx.jobs.cancel(tag)
        self._quality = None
        self._quality_of = None
        self.source = None
        self.meta = None
        store = self.ctx.store
        store.sources.clear()

    def clear(self) -> None:
        self._generation += 1
        self._release()
        self._path = None
        self.ctx.store.replace_scene(Scene())
        self.ctx.qstore.flush()

    def stop(self) -> None:
        if self._memory_timer.isActive():
            self._memory_timer.stop()
            self._remember()

    def _remember(self) -> None:
        """The trace options and filters, for the next recording of this
        kind, in any window (``viz.memory``)."""
        from ....viz import memory

        if self.source is None:
            return
        prefs = memory.trace_prefs(self.ctx.scene.traces)
        kind = self._file_kind
        self.ctx.settings_hub.update(lambda s: s.traces_state.__setitem__(kind, prefs))

    def _on_job_done(self, tag: str, generation: int, result) -> None:
        if generation != self._generation:
            return
        if tag == "meta":
            self.meta = result
            self._fill_meta(result)
            self.pages.setCurrentWidget(self.meta_page)
            self.viewer.on_first_frame()
            self.viewer.on_loaded(self._path)
            self.viewer.status_message.emit(
                f"{result.get('name', '')}: {result.get('n_channels', 0)} ch, "
                f"{result.get('sfreq', 0):.0f} Hz, {result.get('duration', 0):.1f} s")
            if self.load_on_open or self._pending_scene is not None:
                self.load_signal()
        elif tag == "signal":
            self._adopt(result)
        elif tag == "resample":
            self._adopt(result, keep_view=True)
            self.viewer.loading_changed.emit(False, "")
            self.resample_button.setEnabled(True)
            self.viewer.status_message.emit(
                f"Resampled to {result.sfreq:.0f} Hz ({result.n_times:,} samples)")
        elif tag == "quality":
            self._quality_ready(result)
        elif tag == "psd":
            self.viewer.loading_changed.emit(False, "")
            self.psd_button.setEnabled(True)
            from ..canvases.psd import PsdWindow

            win = PsdWindow(result, parent=self.viewer)
            win.show()
            self.psd_window = win
            for message in result.get("messages", []):
                self.viewer.status_message.emit(message)

    def _on_job_failed(self, tag: str, generation: int, message: str) -> None:
        if generation != self._generation:
            return
        if tag in ("meta",):
            self.viewer.on_load_failed(self._path, message)
        elif tag == "signal":
            if self._file_kind == "meeg" and self.meta is not None:
                self.pages.setCurrentWidget(self.meta_page)
                self.viewer.show_content()
                QMessageBox.warning(self.viewer, "Load error",
                                    f"Could not load {self._path.name}:\n{message}")
            else:
                self.viewer.on_load_failed(self._path, message)
        elif tag == "quality":
            self.viewer.loading_changed.emit(False, "")
            self._quality_of = None
            self._run_ui("traces.quality", value=False)
            QMessageBox.information(self.viewer, "QC", message)
        elif tag in ("resample", "psd"):
            self.viewer.loading_changed.emit(False, "")
            for btn in (getattr(self, "resample_button", None), getattr(self, "psd_button", None)):
                if btn is not None:
                    btn.setEnabled(True)
            QMessageBox.warning(self.viewer, "Signal", message)

    def _adopt(self, src: SignalSource, *, keep_view: bool = False) -> None:
        """Put a read recording on screen. Everything measured in its own
        terms resets; standing preferences (dark plot, event colour) stay."""
        self.source = src
        store = self.ctx.store
        sid = "sig0"
        store.sources = {sid: src}
        if keep_view:
            scene = store.scene
            scene.traces.t0 = min(scene.traces.t0, max(0.0, src.duration - scene.traces.width))
            store.changed({"sources:sig0", "traces.time"})
        else:
            from ....viz import memory

            scene = Scene()
            scene.sources = {sid: SourceRef(id=sid, path=str(src.path), kind="signal")}
            scene.layers = [SignalLayer(id="sig", source=sid, name=src.path.name)]
            # Its own defaults, with the options left on the last recording
            # of this kind that suit it (``viz.memory``).
            state = memory.restore_traces(
                sigcmd.opening_state(src), self.ctx.settings.traces_state.get(self._file_kind),
                src, qc_on_open=self.ctx.settings.qc.on_open)
            if self._file_kind == "physio":
                # A run's physio is a handful of channels: all of them, always,
                # never a count to set.
                state["count"] = max(1, len(src.ch_names))
                state["offset"] = 0
            scene.traces = TracesState(**state)
            store.replace_scene(scene)
        self._ensure_traces()
        self.pages.setCurrentWidget(self.traces_page)
        self.viewer.on_first_frame()
        self.viewer.on_loaded(src.path)
        if src.note:
            self.viewer.status_message.emit(src.note)
        if not keep_view:
            types = ", ".join(src.type_label(t) for t in src.available_types)
            self.viewer.status_message.emit(
                f"Loaded {len(src.ch_names)} channels, {src.duration:.1f} s at "
                f"{src.sfreq:.0f} Hz | Types: {types}")
        if self._pending_scene is not None and not keep_view:
            data, self._pending_scene = self._pending_scene, None
            self._apply_scene(data)
        self.ctx.qstore.flush()

    # ------------------------------------------------------------------
    # The metadata card
    # ------------------------------------------------------------------

    def _meta_clear(self) -> None:
        while self._meta_layout.count() > 1:
            item = self._meta_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

    def _meta_add(self, widget: QWidget) -> None:
        self._meta_layout.insertWidget(self._meta_layout.count() - 1, widget)

    def _meta_section(self, title: str) -> None:
        lbl = QLabel(title)
        lbl.setObjectName("viewer-meta-section")
        self._meta_add(lbl)

    def _meta_row(self, key: str, value: str) -> None:
        row = QWidget()
        row.setObjectName("viewer-meta-row")
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(10)
        k = QLabel(key)
        k.setObjectName("viewer-meta-key")
        k.setMinimumWidth(96)
        k.setMaximumWidth(140)
        v = QLabel(value)
        v.setObjectName("viewer-meta-val")
        v.setWordWrap(True)
        v.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        h.addWidget(k)
        h.addWidget(v, 1)
        self._meta_add(row)

    def _fill_meta(self, meta: dict) -> None:
        self._meta_clear()
        title = QLabel(meta.get("name", ""))
        title.setObjectName("viewer-meta-title")
        title.setWordWrap(True)
        self._meta_add(title)
        self._meta_section("Recording")
        self._meta_row("Channels", str(meta.get("n_channels", 0)))
        self._meta_row("Sampling rate", f"{meta.get('sfreq', 0):.1f} Hz")
        dur = meta.get("duration", 0.0)
        self._meta_row("Duration", f"{dur:.1f} s ({dur / 60:.1f} min)")
        self._meta_row("Time points", str(meta.get("n_times", 0)))
        if meta.get("meas_date"):
            self._meta_row("Measurement date", str(meta["meas_date"]))
        self._meta_section("Filters")
        for key, label in (("highpass", "High-pass"), ("lowpass", "Low-pass"),
                           ("line_freq", "Line frequency")):
            value = meta.get(key)
            self._meta_row(label, f"{value:g} Hz" if value not in (None, "") else "n/a")
        self._meta_section("Channel types")
        for ct, n in sorted(meta.get("ch_type_counts", {}).items()):
            label = "mag (axial grad)" if meta.get("is_ctf") and ct == "mag" else ct
            self._meta_row(label, str(n))
        if meta.get("is_ctf"):
            note = QLabel("CTF dataset: MEG sensors are axial gradiometers "
                          "(MNE labels them “mag”).")
            note.setObjectName("viewer-meta-note")
            note.setWordWrap(True)
            self._meta_add(note)
        bads = meta.get("bads") or []
        if bads:
            self._meta_section(f"Bad channels ({len(bads)})")
            self._meta_row("", ", ".join(bads))

    # ------------------------------------------------------------------
    # Controls
    # ------------------------------------------------------------------

    _syncing = False

    def _run_ui(self, command_id: str, **params) -> None:
        if self._syncing:
            return
        try:
            self.ctx.run(command_id, **params)
        except ValueError as exc:
            self.viewer.status_message.emit(str(exc))

    def _filter_active(self) -> bool:
        tr = self.ctx.scene.traces
        return bool(tr.hp or tr.lp or tr.notch)

    def apply_filters(self) -> None:
        """Apply the three fields at once; a refused cut-off is said, and
        nothing changes."""
        try:
            changed = self.ctx.run("traces.filter", hp=self.hp_spin.value() or None,
                                   lp=self.lp_spin.value() or None,
                                   notch=self.notch_spin.value() or None)
        except ValueError as exc:
            self.viewer.status_message.emit(str(exc))
            QMessageBox.information(self.viewer, "Filter not applied", str(exc))
            return
        from ....viz.compute.filters import FilterSpec

        tr = self.ctx.scene.traces
        if changed:
            self.viewer.status_message.emit(
                f"Filter: {FilterSpec(tr.hp, tr.lp, tr.notch).describe()}")

    def resample(self) -> None:
        freq = self.resample_spin.value()
        if freq <= 0 or self.source is None:
            return
        from ....viz.data.signal import resampled

        self.viewer.loading_changed.emit(True, f"Resampling to {freq:.0f} Hz")
        self.resample_button.setEnabled(False)
        self.ctx.jobs.start("resample", self._generation, resampled, self.source, freq)

    def show_psd(self, *, filtered: bool = False) -> None:
        """The spectrum of the channels SHOWN, raw or filtered by choice."""
        src = self.source
        if src is None:
            return
        from ....viz.compute.filters import FilterSpec
        from ....viz.compute.spectral import psd

        tr = self.ctx.scene.traces
        indices = src.picks_for(tr.ch_type, tr.picks) or list(range(len(src.ch_names)))
        spec = FilterSpec(tr.hp, tr.lp, tr.notch) if filtered else None
        aperiodic = None
        if self._file_kind == "meeg":
            from ....viz.data.signal import line_frequency

            # The QC's own fit range and method, so the spectrum shows what
            # its "Aperiodic exponent" measures.
            s = self.ctx.settings.meeg_qc
            aperiodic = {"low": float(s.slope_low_hz), "high": float(s.slope_high_hz),
                         "line_freq": line_frequency(src), "method": s.slope_method}
        self.viewer.loading_changed.emit(True, "Computing the spectrum")
        self.psd_button.setEnabled(False)
        self.ctx.jobs.start("psd", self._generation, psd, src, indices, spec=spec,
                            aperiodic=aperiodic)

    def open_channel_picker(self) -> None:
        src = self.source
        if src is None:
            return
        dlg = ChannelPicker(src, self.ctx.scene.traces.picks, parent=self.viewer)
        if run_modal(dlg) == QDialog.DialogCode.Accepted:
            self._run_ui("traces.pick", names=dlg.selected())
            n = len(src.picks_for("all", self.ctx.scene.traces.picks))
            self.viewer.status_message.emit(f"Showing {n} channels")

    # ------------------------------------------------------------------
    # Scene -> widgets
    # ------------------------------------------------------------------

    def _on_changed(self, paths) -> None:
        if self.source is not None and any(
                p.startswith("traces") and p not in ("traces.annotations",) for p in paths):
            self._memory_timer.start()
        if any(p in ("traces.dock", "scene") or p == "traces" for p in paths):
            self._sync_dock()
        self._sync_quality()
        if any(p in ("traces.qc_marks", "scene") for p in paths):
            self._remember_run_marks()
        self._sync_sensor_map(paths)
        self.sync_widgets()
        self.viewer.update_footer()

    def sync_widgets(self) -> None:
        src = self.source
        tr = self.ctx.scene.traces
        self._sync_region_buttons()
        self._syncing = True
        try:
            if not hasattr(self, "type_combo"):
                return
            if src is not None:
                wanted = [("all", "all")]
                if "mag" in src.available_types and "grad" in src.available_types:
                    wanted.append(("mag+grad", "mag+grad"))
                wanted += [(t, src.type_label(t)) for t in src.available_types]
                have = [(self.type_combo.itemData(i), self.type_combo.itemText(i))
                        for i in range(self.type_combo.count())]
                if have != wanted:
                    self.type_combo.clear()
                    for data, text in wanted:
                        self.type_combo.addItem(text, data)
                i = self.type_combo.findData(tr.ch_type)
                self.type_combo.setCurrentIndex(max(0, i))
                multi = len(src.ch_names) > 1
                # A type filter, a picker and a count can only say the same
                # thing about one channel: noise in a full toolbar.
                for w in self._multi_channel_widgets:
                    w.setVisible(multi)
                # Physio shows every channel: no count to set.
                count_group = getattr(self, "_count_group", None)
                if count_group is not None:
                    count_group.setVisible(multi and self._file_kind == "meeg")
                pool = len(src.picks_for(tr.ch_type, tr.picks)) or 1
                self.count_control.set_range(1, max(1, min(500, pool)))
                self.width_control.set_range(0.1, max(0.2, src.duration))
            self.count_control.set_value(tr.count)
            self.scale_control.set_value(tr.scale)
            self.width_control.set_value(tr.width)
            for spin, value in ((self.hp_spin, tr.hp), (self.lp_spin, tr.lp),
                                (self.notch_spin, tr.notch)):
                spin.setValue(value or 0.0)
            self._sync_presets(tr)
            if src is not None:
                sources = [("auto", "Events: auto")] + [(x, x) for x in src.event_sources()]
                have = [self.event_source.itemData(i) for i in range(self.event_source.count())]
                if have != [d for d, _t in sources]:
                    self.event_source.clear()
                    for data, text in sources:
                        self.event_source.addItem(text, data)
                self.event_source.setCurrentIndex(
                    max(0, self.event_source.findData(tr.event_source)))
                self.event_source.setVisible(bool(src.event_sources()))
                self._sync_annotation_bar(src, tr)
                t1 = min(tr.t0 + tr.width, src.duration)
                self.time_label.setText(f"{tr.t0 + src.start_time:.1f} - "
                                        f"{t1 + src.start_time:.1f} / "
                                        f"{src.duration:.1f} s")
            self.controls.sync()
        finally:
            self._syncing = False

    def _sync_annotation_bar(self, src, tr) -> None:
        from ....viz.commands.signal import bad_channels, bad_spans

        self.annotation_bar.setVisible(bool(tr.annotate) and self._file_kind == "meeg")
        if not tr.annotate:
            return
        if self.label_combo.currentText() != tr.annotate_label:
            self.label_combo.setCurrentText(tr.annotate_label)
        spans = bad_spans(self.ctx.store)
        seconds = sum(sp.duration for sp in spans)
        n_bad = len(bad_channels(self.ctx.store))
        self.review_summary.setText(
            f"{n_bad} bad channel{'s' if n_bad != 1 else ''} · {len(spans)} bad "
            f"segment{'s' if len(spans) != 1 else ''} ({seconds:.1f} s)")
        from ....viz.data.signal import channels_sibling

        self.review_summary.setToolTip(
            "" if channels_sibling(src.path) is not None else
            "This recording has no _channels.tsv beside it: its bad channels are kept "
            "for this session but cannot be saved to the dataset.")

    def _sync_presets(self, tr) -> None:
        presets = self._presets()
        wanted = [("No filter", (None, None))] + [(label, (hp, lp)) for label, hp, lp in presets]
        have = [self.preset_combo.itemText(i) for i in range(self.preset_combo.count())]
        if have != [t for t, _d in wanted] + ["Custom"]:
            self.preset_combo.clear()
            for text, data in wanted:
                self.preset_combo.addItem(text, data)
            self.preset_combo.addItem("Custom", "custom")
        kind = "physio" if self._file_kind == "physio" else "meeg"
        label = "No filter" if tr.hp is None and tr.lp is None else preset_of(kind, tr.hp, tr.lp)
        index = self.preset_combo.findText(label) if label else -1
        self.preset_combo.setCurrentIndex(index if index >= 0 else self.preset_combo.count() - 1)

    def action_context(self) -> dict[str, Any]:
        src = self.source
        showing = src is not None and self.pages.currentWidget() is self.traces_page
        tr = self.ctx.scene.traces
        return {
            "traces": showing,
            "meeg": self._file_kind == "meeg",
            "physio": self._file_kind == "physio",
            "fit": showing and self._file_kind == "physio",
            "filtered": bool(tr.hp or tr.lp or tr.notch),
            "events": bool(src and src.event_sources()),
            "sensors": tr.sensors,
            "sensors.placed": bool(src is not None and self.sensor_panel.has_positions()),
            "events.on": tr.events,
            "normalize": tr.normalize,
            "relatives": len(self._relatives) > 1,
            "together": self.together,
            "traces.butterfly": tr.butterfly,
            "traces.clip": tr.clip,
            "traces.remove_dc": tr.remove_dc,
            "traces.page_scale": tr.page_scale,
            "zen": self.zen,
            # Something to write: the session's review differs from the files.
            "review.changed": self._review_changed(),
            "annotate": bool(tr.annotate),
            "span.selected": tr.selected_span is not None,
            "quality": bool(tr.quality),
            "panel.inspector": self.inspector_open(),
        }

    def toolbar_wanted(self) -> bool:
        """The controls act on traces; the metadata card has its own button.
        Zen mode hides them."""
        return (self.source is not None and self.pages.currentWidget() is self.traces_page
                and not self.zen)

    #: Which mouse tables the help shows.
    mouse_canvases = ("traces",)

    def apply_mode(self) -> None:
        pass

    def apply_graph(self) -> None:
        pass

    def restore_panels(self) -> None:
        if self.ctx.settings.traces.controls_open and not self.inspector_open():
            self.set_inspector(True, remember=False)

    def canvases(self, kind: str) -> list:
        if kind == "traces" and self._traces is not None and self._traces.isVisible():
            return [self._traces]
        return []

    def figure_widget(self) -> QWidget:
        """What a screenshot shows: the traces with the QC plots and the
        sensor map, as they are arranged (round 5: the traces alone)."""
        if self._traces is not None and self.pages.currentWidget() is self.traces_page:
            return self.dock
        return self.pages

    # ------------------------------------------------------------------
    # GUI actions
    # ------------------------------------------------------------------

    def gui_action(self, name: str, params) -> bool:
        if name == "inspector":
            self.set_inspector(not self.inspector_open())
            return True
        if name == "psd":
            self.show_psd(filtered=False)
            return True
        if name == "line":
            self.open_line_style()
            return True
        if name == "together":
            self.together = not self.together
            self.load_signal()
            return True
        if name == "close_signal":
            self.close_signal()
            return True
        if name == "save_review":
            self.save_review()
            return True
        if name == "zen":
            self.set_zen(not self.zen)
            return True
        return False

    def set_zen(self, on: bool) -> None:
        """The traces alone: no toolbar, no overview. Z again, or closing
        the signal, brings them back."""
        self.zen = bool(on)
        self.navigation.setVisible(not self.zen)
        self.viewer._sync_toolbar()
        self.viewer.refresh_actions()
        if self.zen:
            key = ", ".join(self.viewer.action_manager.key_labels("view.zen")) or "Z"
            self.viewer.status_message.emit(f"Zen mode: {key} brings the controls back")

    def _bads_changed(self) -> bool:
        src = self.source
        tr = self.ctx.scene.traces
        return bool(src is not None and tr.bads is not None and set(tr.bads) != set(src.bads))

    def _review_changed(self) -> bool:
        """Whether there is something the dataset can take: bad channels
        when the recording has a _channels.tsv, bad segments always (a run
        without an events table gets one)."""
        from ....viz.commands.signal import spans_changed
        from ....viz.data.signal import channels_sibling

        src = self.source
        if src is None:
            return False
        bads = self._bads_changed() and channels_sibling(src.path) is not None
        return bool(bads or spans_changed(self.ctx.store))

    def save_review(self) -> bool:
        """The bad channels into the recording's ``_channels.tsv`` and the
        bad segments into the run's ``_events.tsv``, as ONE undoable
        operation of the dataset. A failure is shown, not only said in the
        status line (where it went unnoticed)."""
        from ....editor.annotations import save_review
        from ....viz.bids import dataset_root
        from ....viz.commands.signal import bad_channels, bad_spans, spans_changed
        from ....viz.data.events import Event, events_sibling, read_events_tsv, run_base
        from ....viz.data.signal import channels_sibling

        src = self.source
        if src is None or self.viewer.read_only:
            return False
        tr = self.ctx.scene.traces
        root = self.viewer.current_root() or dataset_root(src.path) or src.path.parent
        bads = bad_channels(self.ctx.store)
        spans = bad_spans(self.ctx.store)
        channels_tsv = channels_sibling(src.path)
        events_tsv = events_sibling(src.path) or src.path.parent / f"{run_base(src.path)}_events.tsv"
        write_bads = tr.bads is not None and set(tr.bads) != set(src.bads)
        write_spans = spans_changed(self.ctx.store)
        problems = []
        if write_bads and channels_tsv is None:
            problems.append(f"{src.path.name} has no _channels.tsv beside it, so the bad "
                            "channels cannot be written.")
            write_bads = False
        try:
            result = save_review(
                root, recording=src.path.name,
                channels_tsv=channels_tsv if write_bads else None,
                bads=bads if write_bads else None,
                events_tsv=events_tsv if write_spans else None,
                spans=spans if write_spans else None, sfreq=src.sfreq)
        except Exception as exc:  # noqa: BLE001 - said, never swallowed
            log.exception("could not save the review of %s", src.path)
            QMessageBox.warning(self.viewer, "Not saved",
                                f"The review of {src.path.name} was not written:\n{exc}")
            return False
        if write_bads:
            src.bads = set(bads)
            src.bads_from = channels_tsv.name
        if write_spans:
            src.events_tsv = read_events_tsv(events_tsv)
            src.bad_spans = [Event(sp.onset, sp.duration, sp.label, "bad") for sp in spans]
        self.ctx.store.changed({"traces.look", "traces.annotations"})
        self.viewer.refresh_actions()
        done = []
        if result["channels"]:
            done.append(f"{len(bads)} bad channel{'s' if len(bads) != 1 else ''} in "
                        f"{channels_tsv.name}")
        if result["segments"]:
            done.append(f"{len(spans)} bad segment{'s' if len(spans) != 1 else ''} in "
                        f"{events_tsv.name}")
        message = ("Saved " + " and ".join(done) + "; undo it from the Editor's history"
                   if done else "The dataset already says so")
        if problems:
            QMessageBox.information(self.viewer, "Saved in part", "\n".join(problems))
        self.viewer.status_message.emit(message)
        return bool(done)

    def close_signal(self) -> None:
        """Drop the samples, back to the metadata card (MEG/EEG) or out."""
        self._generation += 1
        for tag in ("signal", "resample", "psd", "quality"):
            self.ctx.jobs.cancel(tag)
        self._quality = None
        self._quality_of = None
        self.source = None
        self.ctx.store.sources.clear()
        if self.zen:
            self.set_zen(False)
        if self._file_kind == "meeg" and self.meta is not None:
            self.pages.setCurrentWidget(self.meta_page)
            self.viewer.refresh_actions()
            self.viewer._sync_toolbar()
            self.viewer.status_message.emit("Signal closed")
        self.viewer.close_requested.emit()

    def open_line_style(self) -> None:
        from ..panels.line_style import MAX_WIDTH, LineStyleDialog

        src = self.source
        traces = self._traces
        shown = len(traces.shown_channels()) if traces is not None else 1
        cap = MAX_WIDTH if (traces is None or traces.max_pen_width(shown) > 1) else 1
        ts = self.ctx.settings.traces
        types = list(dict.fromkeys(src.ch_types)) if src is not None else []
        dlg = LineStyleDialog(ts.line_width, ts.line_color or None, channel_types=types,
                              max_width=cap, traces_shown=shown, parent=self.viewer)
        self.line_dialog = dlg
        run_modal(dlg)

    # ------------------------------------------------------------------
    # Footer
    # ------------------------------------------------------------------

    def summary(self) -> str:
        src = self.source
        if src is not None:
            # A table names its BIDS suffix (physio, stim, motion); a
            # recording its format.
            kind = (suffix_of(src.path.name) or "physio") if self._file_kind == "physio" \
                else full_ext(src.path).lstrip(".")
            return (f"{len(src.ch_names)} ch · {src.sfreq:g} Hz · "
                    f"{src.duration:.1f} s · {kind}")
        if self.meta:
            m = self.meta
            return f"{m.get('n_channels', 0)} ch · {m.get('sfreq', 0):g} Hz"
        return ""

    def readout(self) -> str:
        tr = self.ctx.scene.traces
        src = self.source
        if src is None:
            return ""
        from ....viz.compute.filters import FilterSpec

        spec = FilterSpec(tr.hp, tr.lp, tr.notch)
        return spec.describe() if spec.active else ""


class ChannelPicker(QDialog):
    """Pick channels: a searchable list, filterable by type."""

    def __init__(self, src: SignalSource, picks: Optional[list[str]], parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Select channels")
        self.resize(380, 540)
        self._src = src
        lay = QVBoxLayout(self)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search channels")
        lay.addWidget(self.search)
        row = QHBoxLayout()
        row.addWidget(QLabel("Type:"))
        self.type_combo = QComboBox()
        self.type_combo.setObjectName("ent-input")
        self.type_combo.addItem("all", "all")
        for t in src.available_types:
            self.type_combo.addItem(src.type_label(t), t)
        row.addWidget(self.type_combo, 1)
        lay.addLayout(row)
        self.list = QListWidget()
        self.list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        chosen = set(picks) if picks is not None else None
        for name, kind in zip(src.ch_names, src.ch_types):
            item = QListWidgetItem(f"{name}  [{src.type_label(kind)}]")
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setData(Qt.ItemDataRole.UserRole + 1, kind)
            self.list.addItem(item)
            item.setSelected(chosen is None or name in chosen)
        lay.addWidget(self.list, 1)
        quick = QHBoxLayout()
        all_btn = QPushButton("Select all")
        none_btn = QPushButton("Select none")
        all_btn.clicked.connect(self.list.selectAll)
        none_btn.clicked.connect(self.list.clearSelection)
        quick.addWidget(all_btn)
        quick.addWidget(none_btn)
        lay.addLayout(quick)
        self.search.textChanged.connect(self._filter)
        self.type_combo.currentIndexChanged.connect(lambda _i: self._filter())
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _filter(self) -> None:
        text = self.search.text().lower()
        kind = self.type_combo.currentData()
        for i in range(self.list.count()):
            item = self.list.item(i)
            name = item.data(Qt.ItemDataRole.UserRole)
            ch_kind = item.data(Qt.ItemDataRole.UserRole + 1)
            item.setHidden(bool(text and text not in name.lower())
                           or (kind != "all" and ch_kind != kind))

    def selected(self) -> Optional[list[str]]:
        names = [self.list.item(i).data(Qt.ItemDataRole.UserRole)
                 for i in range(self.list.count()) if self.list.item(i).isSelected()]
        return None if len(names) == len(self._src.ch_names) else names


__all__ = ["ChannelPicker", "SignalPresenter"]
