"""The sensor map beside the traces: where each sensor is, and a value over
the head (phase 5 of the qMRI/MEG plan; rounds 2 and 3 of the sensor maps).

A header like every viewer panel's (GUI_LOOK_AND_FEEL 4.1): the channel
type and what is mapped on the left; in the corner what the map shows
explained, the display options, the layout and hide. Under it the 2-D map
(``sensor_canvas.TopomapCanvas``), the 3-D view, or both, the map above.

ONE choice decides what is shown, the type: magnetometers, gradiometers,
EEG, or (a system with both at shared locations) magnetometers and
gradiometers together. The map then shows it one of two ways:

* a **field**: one type's values spread over the head (a gradiometer pair
  per location: the root mean square of the signal, the mean of a measure);
* **boxes**: each location a box, one cell per channel, each its own value
  on its type's scale. Both MEG types at once are always boxes (a field
  cannot mix two units); with no head boxes are the default, on a head a
  choice; boxes are edged by brain region.

The 3-D view colours exactly what the map shows, with the same values and
the same scales, in the chosen coil style (tiles, squares, dots). Every value
uses ONE colour map (``SensorView.colormap``).

What is mapped (``viz.compute.topomap.MEASURES``, grouped by purpose): the
signal at the time cursor, as the traces show it (read on the job runner
once per page, then picked at the cursor), or any QC measure the check gave
the type.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QPainter
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ....viz.compute import colormaps, topomap
from ....viz.theme import parse_colour
from .. import fonts
from ..bridge import connect_while_alive
from ..menus import keep_open, popup_menu, submenu
from .panel_header import PanelHeader, corner_button
from .sensor_canvas import (
    Scale, TopomapCanvas, _qcolor, bar_width, make_scale, paint_colour_bar, swatch_icon,
)

#: The type that shows both MEG types at once.
BOTH = "meg"
#: How a 2-D map places the sensors, as the display menu names them.
OUTLINE_TITLES = (
    ("inside", "Sensors inside the head",
     "Every sensor drawn on the head: the system's layout fitted into the head circle."),
    ("around", "Sensors around the head, as placed",
     "Each sensor where it is around the head (a projection about the head's sphere): "
     "the lowest rows of a helmet fall outside the head circle, the map reaching them, as "
     "MNE draws MEG."),
    ("none", "Sensor layout, no head",
     "The system's own sensor layout with no head drawn, seen from above, front at the "
     "top."),
)
#: The 3-D coil styles, as the display menu names them.
STYLE_TITLES = (
    ("tiles", "Coil tiles",
     "Each coil in its own shape: a magnetometer a square, a planar gradiometer a bar "
     "along its gradient, crossed over its location's magnetometer (as MNE draws the "
     "coils)."),
    ("squares", "Separate squares",
     "Each coil its own square: a location's two gradiometers side by side above its "
     "magnetometer, as the Neuromag layout draws them."),
    ("dots", "Dots", "Each coil a dot (as Brainstorm draws sensors)."),
)
#: The 3-D view's parts, as the display menu names them.
SHOW_TITLES = (
    ("sensors", "Sensors", "The MEG coils, the EEG electrodes."),
    ("helmet", "Helmet", "The inner surface of the MEG helmet, as MNE ships it for the "
     "system."),
    ("head", "Head", "A head fitted to the digitised points (for EEG, the surface the "
     "electrodes sit on)."),
    ("head_points", "Digitised head points", "The head shape points of the digitisation."),
    ("fiducials", "Fiducials (NAS, LPA, RPA)", "The nasion and the preauricular points, "
     "which define the head frame."),
    ("coils", "HPI coils", "The head position indicator coils, where they were digitised."),
    ("cube", "Orientation cube", "Right/left, anterior/posterior, superior/inferior, "
     "turning with the view."),
)
#: The participant's T1w in the 3-D view, as the display menu names it.
MRI_TITLES = (
    ("skin", "Skin",
     "The T1w's own surface, ray cast on the graphics card: the participant's real face "
     "and ears, placed by the coregistration recorded in the T1w's sidecar."),
    ("surface", "Fitted scalp",
     "The smoothed scalp of the T1w that the coregistration fits the head points to, "
     "drawn as a surface (the field is painted on the helmet, as with any head)."),
    ("brain", "Brain",
     "The T1w inside its brain, found by brainchop's mindgrab (the skull stripping "
     "tool; up to a minute the first time, then kept with the dataset)."),
    ("slices", "Three slices",
     "Three planes of the T1w through the head's centre, along the head frame's axes."),
)
#: Which half of the T1w is cut away, as the display menu names it.
CUT_TITLES = (("none", "Nothing"), ("left", "Left half"), ("right", "Right half"),
              ("front", "Front half"), ("top", "Top half"))
#: Each cut as the half-space it removes, in the head frame.
CUT_NORMALS = {"left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0),
               "front": (0.0, 1.0, 0.0), "top": (0.0, 0.0, 1.0)}
#: How a type is named over its colour bar when two are shown.
SHORT = {"mag": "mag", "grad": "grad", "eeg": "EEG"}


def type_title(kind: str) -> str:
    from ....viz.compute.meeg_qc import type_label

    return "MEG mag and grad" if kind == BOTH else type_label(kind)


class SensorLayouts:
    """Per type, where its sensors are drawn and the map's grid, for one
    outline: worked out once per recording and outline (8 ms for the
    geometry, 2 ms for the layouts, 5 ms a grid, measured on a TRIUX
    recording). Each type also has its boxes: groups of channels per
    location (a magnetometer alone, a gradiometer pair, an electrode; with
    both MEG types a location's two gradiometers and its magnetometer)."""

    def __init__(self, src, outline: str = "inside") -> None:
        from ....viz.data.sensors import layout_2d, sensor_geometry

        self.src = src
        self.outline = outline
        self.kinds: list[str] = []
        self.maps: dict[str, dict] = {}
        self.geometry = None
        self.regions: dict = {}
        self.kind_of: dict[str, str] = {}
        self.cell_labels: dict[str, str] = {}
        try:
            geometry = sensor_geometry(src.raw.info)
        except Exception:  # noqa: BLE001 - nothing placed: the map is not offered
            return
        self.geometry = geometry
        group = {s.name: s.group for s in geometry.sensors}
        self.kind_of = {s.name: s.kind for s in geometry.sensors}
        all_names, all_xy = [], []
        for kind in geometry.kinds:
            layout = layout_2d(src.raw.info, kind, geometry, outline)
            if not layout.names:
                continue
            if kind == "grad":
                pairs, xy = topomap.gradiometer_pairs(
                    layout.names, layout.xy, [group.get(n, -1) for n in layout.names])
            else:
                pairs, xy = [(n,) for n in layout.names], layout.xy
            self.kinds.append(kind)
            self.maps[kind] = {"pairs": pairs, "xy": np.asarray(xy, dtype=float),
                               "outline": layout.outline, "source": layout.source,
                               "labels": topomap.compact_names(pairs),
                               "assumed": bool(geometry.eeg_assumed and kind == "eeg"),
                               "groups": pairs, "group_xy": np.asarray(xy, dtype=float),
                               "grid": None, "boxes": None}
            all_names += list(layout.names)
            all_xy += list(np.asarray(layout.xy, dtype=float))
        if {"mag", "grad"} <= set(self.kinds):
            self._both(group)
        self.regions = topomap.brain_regions(all_names, all_xy, src.raw.info)
        # Short names per type: MEG and EEG share no prefix, so together
        # none would be dropped.
        for kind in ("mag", "grad", "eeg"):
            mine = [n for n in all_names if self.kind_of.get(n) == kind]
            if mine:
                self.cell_labels.update(zip(mine, topomap.compact_names([(n,) for n in mine])))

    def _both(self, group: dict) -> None:
        """Both MEG types: each location's coils, gradiometers first, placed
        where its magnetometer is (only when gradiometers share locations
        with magnetometers, as on a Neuromag/TRIUX system)."""
        mags = self.maps["mag"]
        grads = self.maps["grad"]
        by_location: dict[int, list[str]] = {}
        for pair in grads["pairs"]:
            for name in pair:
                by_location.setdefault(group.get(name, -1), []).append(name)
        groups, xy = [], []
        for (name,), where in zip(mags["pairs"], mags["xy"]):
            location = group.get(name, -1)
            partners = sorted(by_location.get(location, [])) if location >= 0 else []
            if not partners:
                continue
            groups.append(tuple(partners) + (name,))
            xy.append(where)
        if len(groups) < max(1, len(mags["pairs"]) // 2):
            return                                 # not a triplet system
        self.kinds.insert(self.kinds.index("grad") + 1, BOTH)
        self.maps[BOTH] = {"pairs": [], "xy": np.zeros((0, 2)), "outline": mags["outline"],
                           "source": mags["source"], "labels": [], "assumed": False,
                           "groups": groups, "group_xy": np.asarray(xy, dtype=float),
                           "grid": None, "boxes": None}

    def grid(self, kind: str) -> Optional[topomap.TopoGrid]:
        entry = self.maps[kind]
        if kind == BOTH:
            return None
        if entry["grid"] is None:
            entry["grid"] = topomap.build_grid(
                ["/".join(p) for p in entry["pairs"]], entry["xy"],
                boundary=topomap.boundary_for(entry["xy"], self.outline))
        return entry["grid"]

    def boxes(self, kind: str) -> list[topomap.Box]:
        entry = self.maps[kind]
        if entry["boxes"] is None:
            entry["boxes"] = topomap.box_layout(entry["groups"], entry["group_xy"])
        return entry["boxes"]

    def names(self, kind: str) -> list[str]:
        """Every channel of ``kind`` (both MEG types for :data:`BOTH`)."""
        return [n for g in self.maps[kind]["groups"] for n in g]


def page_signal(src, indices: list[int], t0: float, t1: float, spec):
    """Worker side: the page ``[t0, t1)`` of ``indices`` as the traces draw
    it (filtered), each channel less its mean over the page."""
    from ....viz.compute.filters import segment

    seg = segment(src, indices, t0, t1, spec)
    if seg is None:
        return None
    data = np.asarray(seg.data, dtype=float)
    with np.errstate(invalid="ignore"):
        data = data - np.nanmean(data, axis=1, keepdims=True)
    return {"times": np.asarray(seg.times, dtype=float), "data": data}


class BusyNote(QWidget):
    """A spinner and its words on a rounded halo, over a corner of a view
    (the 3-D view's, while the T1w is read or its brain found):
    GUI_LOOK_AND_FEEL 4.14, something being computed shows where it will
    appear."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        from ...widgets.spinner import BusySpinner

        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        row = QHBoxLayout(self)
        row.setContentsMargins(fonts.px(8), fonts.px(3), fonts.px(10), fonts.px(3))
        self.spinner = BusySpinner(self)
        row.addWidget(self.spinner)
        self.text = ""
        self.setVisible(False)

    def set_text(self, text: str) -> None:
        if text == self.text:
            return
        self.text = text
        if text:
            self.spinner.set_busy(True, message=text)
            metrics = self.spinner._message.fontMetrics()      # the words' own font
            margins = self.layout().contentsMargins()
            width = (margins.left() + margins.right() + 44 + 8
                     + metrics.horizontalAdvance(text) + fonts.px(6))
            self.setFixedSize(width, max(fonts.px(26), metrics.height() + fonts.px(10)))
            self.setVisible(True)
            self.raise_()
        else:
            self.spinner.set_busy(False)
            self.setVisible(False)

    def paintEvent(self, _event) -> None:  # noqa: N802
        from ..bridge import ThemeHub

        theme = ThemeHub.instance().theme
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(_qcolor(theme.token("border", theme.dim), 200))
        p.setBrush(_qcolor(theme.plot_background, 230))
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.drawRoundedRect(r, r.height() / 2.0, r.height() / 2.0)
        p.end()


class SensorMapPanel(QWidget):
    """The header and the map (and/or the 3-D view), beside the traces."""

    def __init__(self, presenter, parent=None) -> None:
        super().__init__(parent)
        self.presenter = presenter
        self.ctx = presenter.ctx
        self.setObjectName("pane-dark")
        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        header = PanelHeader()
        header.setObjectName("viz-tracks-bar")
        title = QLabel("Sensors")
        title.setObjectName("viewer-meta-section")
        header.controls.addWidget(title)
        self.title = title
        self.type_combo = QComboBox()
        self.type_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.type_combo.setToolTip("The channel type shown: each type on its own, as QC "
                                   "judges them, or both MEG types at once (as boxes)")
        self.type_combo.activated.connect(self._type_chosen)
        header.controls.addWidget(self.type_combo)
        # What is mapped: a button with a menu grouped by purpose (a combo
        # cannot carry headings), each choice explained in its tooltip.
        self.value_button = QPushButton()
        self.value_button.setObjectName("tb-btn")
        self.value_menu = popup_menu(self.value_button)
        self.value_menu.setToolTipsVisible(True)
        self.value_menu.aboutToShow.connect(self._fill_value_menu)
        self.value_button.setMenu(self.value_menu)
        header.controls.addWidget(self.value_button)
        self.info_button = header.add_corner(corner_button(
            "info", "What this map shows, how it is computed and how to read it"))
        self.info_button.clicked.connect(self.explain)
        self.display_button = header.add_corner(corner_button(
            "sensor_display", "Display: how the map places the sensors, boxes and brain "
            "regions, names, the colour map, and what the 3-D view shows"))
        self.display_menu = popup_menu(self.display_button)
        self.display_menu.setToolTipsVisible(True)
        self.display_menu.aboutToShow.connect(self._fill_display_menu)
        keep_open(self.display_menu, after=self._resync_display)
        self._display_syncs: list = []
        self.display_button.setMenu(self.display_menu)
        self.restore_button = header.add_corner(corner_button(
            "restore", "Restore defaults: every display setting of the map and the 3-D view, "
            "the map's zoom and the 3-D view's turn, zoom and pan (the channel type and what "
            "is mapped stay)"))
        self.restore_button.clicked.connect(self.restore_defaults)
        self.canvas = TopomapCanvas(self.ctx)
        self.canvas.clicked.connect(self._sensor_clicked)
        self.canvas.region_clicked.connect(self.presenter.toggle_region_lobe)
        # The map above the 3-D view in a splitter: one, the other or both.
        from ...widgets.splitter import Splitter

        self.split = Splitter(Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        self.split.addWidget(self.canvas)
        self.split.splitterMoved.connect(lambda *_a: self._place_busy())
        # The 3-D view, where a GPU can draw it: created now, with the
        # viewer (a GL widget added to a shown window makes Qt rebuild the
        # native window on Windows and Linux), drawn only when shown.
        from ..canvases.render import gpu_available

        self.view3d = None
        self.layout_button = None
        if gpu_available():
            from ..meeg3d import MeegView3D

            self.view3d = MeegView3D(self.ctx)
            self.view3d.clicked.connect(self._sensor_clicked)
            self.view3d.overlay = self._paint_overlay
            self.view3d.overlay_click = self._overlay_clicked
            self.view3d.describe = self._describe_sensor
            self.view3d.setToolTip("")
            self._legend_3d: list = []
            self.split.addWidget(self.view3d)
            self.layout_button = header.add_corner(corner_button(
                "layout_3d", "The 2-D map, the 3-D view (the sensors around the head: drag "
                "to turn, Shift+drag or the right button to pan, wheel to zoom, "
                "double-click to reset), or both"))
            self.layout_button.setMenu(self._build_layout_menu())
        self.busy = BusyNote(self)
        self.close_button = header.add_corner(corner_button(
            "close", "Hide the sensor map (M)"))
        self.close_button.clicked.connect(lambda: self.ctx.run("traces.sensors", value=False))
        self.header = header
        v.addWidget(header)
        v.addWidget(self.split, 1)
        self._scenes: dict = {}
        self._layouts: Optional[SensorLayouts] = None
        self._layouts_key = None
        self._page = None
        self._page_key = None
        self._page_kind = None
        self._page_names: list[str] = []
        self._wanted_key = None
        self._generation = 0
        self._split_shape = None
        self._fit_key = None
        self._layout_syncs = getattr(self, "_layout_syncs", [])
        #: The participant's T1w, once a coregistration is recorded:
        #: ``{"key": path or None, "state": found|reading|ready|none,
        #: "how": landmarks|space, "space": head-to-T1w transform or None,
        #: "volume", "to_scanner", "centre", "threshold", "brain",
        #: "brain_state": None|reading|ready}``.
        self._mri: dict = {}
        self._mri_generation = 0
        self.ctx.jobs.done.connect(self._on_job_done)
        self.ctx.jobs.failed.connect(self._on_job_failed)
        # A theme change recolours both views: the "theme" colour map's
        # middle is the theme's card colour, the head points its dim colour.
        connect_while_alive(self.ctx.theme_hub.changed, self, lambda w, _t: w._retheme())

    def _build_layout_menu(self):
        """The 2-D map, the 3-D view or both, and how both are arranged;
        it stays open while they are tried."""
        from ...combo_popup import menu_section

        menu = popup_menu(self.layout_button)
        menu.setToolTipsVisible(True)
        self._layout_syncs: list = []

        def item(text: str, tip: str, on, slot, enabled=lambda: True) -> None:
            act = menu.addAction(text, slot)
            act.setCheckable(True)
            act.setToolTip(tip)

            def sync() -> None:
                act.setChecked(bool(on()))
                act.setEnabled(bool(enabled()))

            self._layout_syncs.append(sync)

        menu_section(menu, "Show")
        for key, text, tip in (("map", "2-D map", "The topographic map"),
                               ("3d", "3-D view", "The sensors around the head"),
                               ("both", "Both", "The map and the 3-D view at once")):
            item(text, tip, lambda k=key: self.view.layout == k,
                 lambda k=key: self._set_view(layout=k))
        menu_section(menu, "Both, arranged")
        for key, text, tip in (
                ("auto", "As the panel's shape suits",
                 "Side by side when the panel is clearly wider than tall, else the map above "
                 "the 3-D view: follows the panel wherever it is docked"),
                ("stacked", "Map above the 3-D view", "Always above each other"),
                ("side", "Side by side", "Always side by side, the map on the left")):
            item(text, tip, lambda k=key: self.view.arrange == k,
                 lambda k=key: self._set_view(arrange=k),
                 enabled=lambda: self.view.layout == "both")
        keep_open(menu, after=lambda: [sync() for sync in self._layout_syncs])
        menu.aboutToShow.connect(lambda: [sync() for sync in self._layout_syncs])
        return menu

    def _retheme(self) -> None:
        self.canvas.refresh_theme()
        self.header.refresh_icons()
        if self.view3d is not None:
            self.view3d.retheme()
        self.refresh()

    @property
    def view(self):
        """The display options (``SensorView``)."""
        return self.ctx.scene.traces.sensor_view

    def _set_view(self, **changes) -> None:
        self.ctx.run("traces.sensor_view", **changes)

    # -- what is placed ------------------------------------------------------

    def layouts(self) -> Optional[SensorLayouts]:
        src = self.presenter.source
        if src is None:
            return None
        key = (id(src), self.view.outline)
        if self._layouts_key != key:
            if self._layouts is None or self._layouts.src is not src:
                self._page = self._page_key = self._wanted_key = None
                self._page_kind = None
                self._scenes = {}
                self._mri = {}
                from ....viz.data.sensors import sensor_words

                try:
                    self.canvas.sensor_words = sensor_words(src.raw.info)
                except (AttributeError, KeyError, ValueError):
                    self.canvas.sensor_words = {}
            self._layouts = SensorLayouts(src, self.view.outline)
            self._layouts_key = key
        return self._layouts

    def has_positions(self) -> bool:
        layouts = self.layouts()
        return bool(layouts is not None and layouts.kinds)

    def kind(self) -> Optional[str]:
        layouts = self.layouts()
        if layouts is None or not layouts.kinds:
            return None
        wanted = self.ctx.scene.traces.sensors_type
        return wanted if wanted in layouts.kinds else layouts.kinds[0]

    def kinds_of(self, kind: str) -> tuple[str, ...]:
        """The channel types a choice shows."""
        return ("mag", "grad") if kind == BOTH else (kind,)

    def style_2d(self, kind: Optional[str]) -> str:
        """How the map shows ``kind``: ``boxes`` (asked for: by default with
        no head), else ``dots`` for both MEG types (a field cannot mix two
        units: each channel a dot in its own value's colour), else
        ``field``."""
        view = self.view
        if view.boxes_bare if view.outline == "none" else view.boxes_head:
            return "boxes"
        return "dots" if kind == BOTH else "field"

    def _toggle_boxes(self) -> None:
        """Boxes on or off for the outline shown now (read when clicked: the
        display menu stays open while the outline changes)."""
        field = "boxes_bare" if self.view.outline == "none" else "boxes_head"
        self._set_view(**{field: not getattr(self.view, field)})

    # -- the header ----------------------------------------------------------

    def available_measures(self, kind: str) -> list:
        """The values this map can show for ``kind``: the signal, and every
        QC measure the check gave a channel of the type(s)."""
        out = [topomap.SIGNAL]
        res = self.presenter.quality_result()
        if res is not None:
            types = self.kinds_of(kind)
            channels = [c for c in res.get("channels", []) if c.get("type") in types]
            for m in topomap.MEASURES[1:]:
                if any(c.get(m.key) is not None for c in channels):
                    out.append(m)
        return out

    def measure(self) -> topomap.Measure:
        """What the map shows now: the chosen value, or the amplitude at the
        cursor while the chosen QC measure has no QC result to come from (a
        map ready to use, never an empty panel saying to run QC)."""
        chosen = topomap.BY_KEY.get(self.ctx.scene.traces.sensors_value, topomap.SIGNAL)
        if chosen.key != "signal" and self.presenter.quality_result() is None:
            return topomap.SIGNAL
        return chosen

    def _fill_combos(self, kind: str) -> None:
        layouts = self.layouts()
        kinds = layouts.kinds if layouts is not None else []
        have = [self.type_combo.itemData(i) for i in range(self.type_combo.count())]
        if have != kinds:
            self.type_combo.clear()
            for k in kinds:
                self.type_combo.addItem(type_title(k), k)
        self.type_combo.setCurrentIndex(max(0, self.type_combo.findData(kind)))
        measure = self.measure()
        self._value_title = measure.title
        self._elide_value()
        from ..panels.explain_popup import hover_text

        self.value_button.setToolTip(hover_text(measure.explain) or measure.title)

    def _fill_value_menu(self) -> None:
        """The values, under a heading per purpose; the current one ticked."""
        from ...combo_popup import menu_section
        from ..panels.explain_popup import hover_text

        menu = self.value_menu
        menu.clear()
        kind = self.kind()
        if kind is None:
            return
        current = self.measure().key
        measures = self.available_measures(kind)
        for group in topomap.GROUPS:
            members = [m for m in measures if m.group == group]
            if not members:
                continue
            menu_section(menu, group)
            for m in members:
                act = menu.addAction(m.title, lambda k=m.key: self.ctx.run("traces.sensors",
                                                                          show=k))
                act.setCheckable(True)
                act.setChecked(m.key == current)
                act.setToolTip(hover_text(m.explain) or m.title)
        if self.presenter.quality_result() is None:
            menu_section(menu, "Quality measures")
            run = menu.addAction("Run QC to map its measures (Q)",
                                 lambda: self.ctx.run("traces.quality", value=True))
            run.setToolTip("Check every channel and segment; its measures (noise, "
                           "correlation, line noise, ...) can then be mapped here")

    def _check(self, menu, text: str, on, slot, tip: str = "", enabled=True):
        """A checkable item whose tick (``on``) and availability
        (``enabled``) are read from the view, now and again after every
        click while the menu stays open (callables; a plain value is
        fixed)."""
        act = menu.addAction(text, slot)
        act.setCheckable(True)
        if tip:
            act.setToolTip(tip)
        on_fn = on if callable(on) else (lambda v=bool(on): v)
        enabled_fn = enabled if callable(enabled) else (lambda v=bool(enabled): v)

        def sync() -> None:
            act.setChecked(bool(on_fn()))
            act.setEnabled(bool(enabled_fn()))

        sync()
        self._display_syncs.append(sync)
        return act

    def _sub(self, menu, title: str, enabled=None):
        """A rounded submenu that stays open too; ``enabled`` (callable)
        follows the view."""
        sub = submenu(menu, title)
        sub.setToolTipsVisible(True)
        keep_open(sub, after=self._resync_display)
        if enabled is not None:
            def sync() -> None:
                sub.menuAction().setEnabled(bool(enabled()))

            sync()
            self._display_syncs.append(sync)
        return sub

    def _resync_display(self) -> None:
        """The open display menu's ticks and enabled items, as the view is
        now (it stays open while several are chosen)."""
        for sync in list(self._display_syncs):
            try:
                sync()
            except RuntimeError:     # an item of a menu since rebuilt
                pass

    def _fill_display_menu(self) -> None:
        """How the map places the sensors, boxes, regions, names, contours,
        the colour map; then the 3-D view's style, parts, look and where it
        looks from; then the participant's MRI. Every item is read from the
        view when clicked and ticked from it after, so the menu stays open
        while several are chosen (GUI_LOOK_AND_FEEL 4.50)."""
        from ...combo_popup import menu_section

        menu = self.display_menu
        menu.clear()
        self._display_syncs = []
        kind = self.kind()
        both = kind == BOTH
        style = lambda: self.style_2d(self.kind())  # noqa: E731 - read when synced
        menu_section(menu, "2-D map")
        for key, text, tip in OUTLINE_TITLES:
            self._check(menu, text, lambda k=key: self.view.outline == k,
                        lambda k=key: self._set_view(outline=k), tip)
        self._check(menu, "Sensors as boxes", lambda: style() == "boxes", self._toggle_boxes,
                    "Each sensor location a box, one cell per channel, each its own value "
                    "(on by default with no head). Off: " + (
                        "each channel a dot in its own value's colour (both MEG types cannot "
                        "share one field)" if both else "the values spread over the head"))
        self._check(menu, "Brain regions", lambda: self.view.regions,
                    lambda: self._set_view(regions=not self.view.regions),
                    "The map divided into brain regions (frontal, central, temporal, "
                    "parietal, occipital), each a translucent zone in its colour: Neuromag "
                    "by MNE's Vectorview selections, CTF by its channel names, EEG by the "
                    "10-20 names, else by position",
                    enabled=lambda: style() != "field")
        self._check(menu, "Contour lines", lambda: self.view.contours,
                    lambda: self._set_view(contours=not self.view.contours),
                    enabled=lambda: style() == "field")
        menu_section(menu, "Map and 3-D")
        self._check(menu, "Channel names", lambda: self.view.names,
                    lambda: self._set_view(names=not self.view.names),
                    "Each sensor's channel name (the shared prefix left out). Where a name "
                    "does not fit its sensor, its location is named instead and the map's "
                    "corner says how many: zoom in (wheel) to read them all; every name is "
                    "in the tooltips")
        colours = self._sub(menu, "Colour map")
        background = self.ctx.theme.plot_background
        for key, text in colormaps.SENSOR_MAPS:
            act = colours.addAction(swatch_icon(key, background), text,
                                    lambda k=key: self._set_view(colormap=k))
            act.setCheckable(True)

            def sync(a=act, k=key) -> None:
                # With an icon the style draws no tick: the current map is
                # also in bold, so it reads as chosen.
                on = self.view.colormap == k
                a.setChecked(on)
                bold = a.font()
                bold.setBold(on)
                a.setFont(bold)

            sync()
            self._display_syncs.append(sync)
        colours.addSeparator()
        self._check(colours, "Reverse", lambda: self.view.reverse,
                    lambda: self._set_view(reverse=not self.view.reverse))
        if self.view3d is not None:
            self._fill_3d_menu(menu, kind, style)
        if self.can_coregister():
            menu_section(menu, "Participant's MRI")
            if self.view3d is not None and self._mri_lookup() is not None:
                self._fill_mri_menu(menu)
            act = menu.addAction("Coregister with the T1w...", self.coregister)
            act.setToolTip("Fit the digitised fiducials and head points to the participant's "
                           "T1w, and save the fit as BIDS records it")
        # The menu stays open while options are ticked: said, and closed here
        # (or by a click outside, Esc, or the eye again).
        menu.addSeparator()
        done = menu.addAction("Done", menu.close)
        done.setToolTip("Close this menu. It stays open while options are ticked, so several "
                        "can be chosen in one visit; a click outside or Esc closes it too")

    def _fill_3d_menu(self, menu, kind: Optional[str], style) -> None:
        from ...combo_popup import menu_section

        menu_section(menu, "3-D view")
        scene = self._scene_now()
        meg = kind in ("mag", "grad", BOTH)
        coils = self._sub(menu, "Coil style")
        for key, text, tip in STYLE_TITLES:
            self._check(coils, text, lambda k=key: self.view.style == k,
                        lambda k=key: self._set_view(style=k), tip, enabled=meg)
        shown = self._sub(menu, "Show")
        placed = self.t1w_placed()
        for key, text, tip in SHOW_TITLES:
            if key == "helmet" and (scene is None or scene.helmet is None):
                continue
            if key == "head" and placed:
                text, tip = "Head (the T1w)", ("The participant's T1w, placed by its "
                                               "coregistration and drawn as chosen under "
                                               "Participant's MRI")
            elif key == "head" and (scene is None or scene.head is None):
                continue
            self._check(shown, text, lambda k=key: getattr(self.view, k),
                        lambda k=key: self._set_view(**{k: not getattr(self.view, k)}), tip)
        surface = "head" if kind == "eeg" else "helmet"
        self._check(menu, f"Values on the {surface}", lambda: self.view.field,
                    lambda: self._set_view(field=not self.view.field),
                    f"Paint the mapped values over the {surface} between the sensors, as the "
                    "map spreads them (for one type's field: boxes and dots show each "
                    "channel's own value)",
                    enabled=lambda: style() == "field" and not self.view.regions_3d)
        self._check(menu, f"Brain regions on the {surface}", lambda: self.view.regions_3d,
                    lambda: self._set_view(regions_3d=not self.view.regions_3d),
                    f"The {surface} divided into brain regions, each translucent in its "
                    "colour as on the 2-D map (each point takes its nearest sensor's region), "
                    "in place of the values; the sensors keep theirs. A click on a region in "
                    "the legend shows only its channels in the traces")
        self._check(menu, "No transparency", lambda: self.view.opaque,
                    lambda: self._set_view(opaque=not self.view.opaque),
                    "The helmet drawn solid: what is behind it is hidden, so the view cannot "
                    "flip in depth while it turns")
        look = self._sub(menu, "Look from")
        for key, text in (("front", "Front"), ("left", "Left"), ("right", "Right"),
                          ("back", "Back"), ("top", "Top")):
            act = look.addAction(text, lambda k=key: self.view3d.view_preset(k))
            act.setProperty("keep_open", True)
        look.addSeparator()
        reset = look.addAction("Reset turn, zoom and pan", self.view3d.reset_camera)
        reset.setToolTip("Where the 3-D view starts (a double-click on it does the same); "
                         "Shift+drag or the right button pans")
        reset.setProperty("keep_open", True)

    def _fill_mri_menu(self, menu) -> None:
        """The T1w's display: off, skin, brain or slices, and a cut."""
        why = _brain_unavailable()
        for key, text, tip in MRI_TITLES:
            enabled = True
            if key == "brain" and why:
                enabled = False
                tip = f"{tip} Not available here: {why}."
            self._check(menu, text, lambda k=key: self.view.mri == k,
                        lambda k=key: self._set_view(mri=k), tip, enabled=enabled)
        cut = self._sub(menu, "Cut away", enabled=lambda: self.view.mri in ("skin", "brain"))
        for key, text in CUT_TITLES:
            self._check(cut, text, lambda k=key: self.view.mri_cut == k,
                        lambda k=key: self._set_view(mri_cut=k),
                        "Half of the T1w removed through the head's centre, to see inside "
                        "it", enabled=lambda: self.view.mri in ("skin", "brain"))

    def can_coregister(self) -> bool:
        """A recording placed in the head frame, with the fiducials its file
        states (what a saved coregistration is written against)."""
        layouts = self.layouts()
        geometry = layouts.geometry if layouts is not None else None
        src = self.presenter.source
        reader = getattr(src, "reader_landmarks", None) or (
            geometry.landmarks if geometry is not None else {})
        return bool(geometry is not None and geometry.frame == "head"
                    and {"NAS", "LPA", "RPA"} <= set(reader))

    def coregister(self) -> None:
        """The coregistration dialog; a saved fit shows at once."""
        from ..coreg_dialog import CoregDialog
        from ...dialog_chrome import run_modal

        dialog = CoregDialog(self.presenter, parent=self.presenter.viewer)
        run_modal(dialog)
        if dialog.saved:
            self._mri = {}
            self.refresh()

    def _type_chosen(self, _index: int) -> None:
        self.ctx.run("traces.sensors", ch_type=self.type_combo.currentData())

    def _sensor_clicked(self, names: tuple) -> None:
        self.presenter.show_channel(names[0])

    def explain(self) -> None:
        """What the map shows, in the explanation popup under the button."""
        from ..panels.explain_popup import show

        measure = self.measure()
        show(self.info_button, measure.explain, title=measure.title,
             here=self.canvas.caption, fallback=measure.title)

    # -- the map -------------------------------------------------------------

    def both_side_by_side(self) -> bool:
        """With both views shown, whether they sit side by side: as chosen,
        or (automatic) when the panel is clearly wider than it is tall."""
        arrange = self.view.arrange
        if arrange != "auto":
            return arrange == "side"
        return self.split.width() > 1.3 * max(1, self.split.height())

    def _apply_layout(self) -> tuple[bool, bool]:
        """The map, the 3-D view or both, as chosen and as possible, the two
        above each other or side by side: returns which are shown."""
        layout = self.view.layout
        three_d_ok = bool(self.view3d is not None and not self.view3d.gl_error)
        want_map = layout in ("map", "both") or not three_d_ok
        want_3d = three_d_ok and layout in ("3d", "both")
        if self.canvas.isHidden() == want_map:
            self.canvas.setVisible(want_map)
        if self.view3d is not None and self.view3d.isHidden() == want_3d:
            self.view3d.setVisible(want_3d)
        shape = layout
        if want_map and want_3d:
            side = self.both_side_by_side()
            shape = "side" if side else "stacked"
            want = Qt.Orientation.Horizontal if side else Qt.Orientation.Vertical
            if self.split.orientation() != want:
                self.split.setOrientation(want)
            if self._split_shape != shape:
                total = self.split.width() if side else self.split.height()
                half = max(1, total // 2)
                self.split.setSizes([half, half])
        self._split_shape = shape
        if self.layout_button is not None:
            shown = layout if three_d_ok else "map"
            icon = {"map": "sensor_map", "3d": "layout_3d", "both": "sensor_both"}[shown]
            if self.layout_button.property("viz_icon") != icon:
                from ... import icons

                self.layout_button.setIcon(icons.icon(icon))
                self.layout_button.setProperty("viz_icon", icon)
            for sync in self._layout_syncs:
                sync()
        return want_map, want_3d

    def refresh(self) -> None:
        """Bring the views up to date with the scene (cheap when nothing they
        show changed: the page is cached, the grid kept)."""
        if not self.isVisible():
            return
        src = self.presenter.source
        kind = self.kind()
        canvas = self.canvas
        view = self.view
        canvas.colormap, canvas.reverse = view.colormap, view.reverse
        canvas.show_names, canvas.show_contours = view.names, view.contours
        self._apply_layout()
        if src is None or kind is None:
            canvas.set_layout([], np.zeros((0, 2)), {}, None)
            canvas.set_message("This recording has no sensor positions to map.")
            return
        layouts = self.layouts()
        entry = layouts.maps[kind]
        if self._fit_key != (id(layouts), kind):
            # Another recording, outline or type: the whole map again.
            self._fit_key = (id(layouts), kind)
            canvas.fit()
        self._fill_combos(kind)
        tr = self.ctx.scene.traces
        bads = set(tr.bads if tr.bads is not None else getattr(src, "bads", set()))
        canvas.bad = bads
        canvas.focus = tr.focus.channel if tr.focus is not None else None
        canvas.chosen_regions = self.presenter.region_lobes()
        if kind != BOTH:
            canvas.set_layout(entry["pairs"], entry["xy"], entry["outline"],
                              layouts.grid(kind), entry["labels"])
        else:
            canvas.set_layout([], np.zeros((0, 2)), entry["outline"], None)
        values, words, missing = self._channel_values(src, kind)
        if values is None:
            canvas.set_message(missing)
        else:
            self._show(kind, entry, values, words)
        self._sync_3d(src, kind, bads, canvas.focus)

    def _unit(self, kind: str, measure) -> str:
        if measure.unit == topomap.SIGNAL_UNIT:
            return self.presenter.source.unit_for(kind)[0]
        return measure.unit

    def _channel_values(self, src, kind: str):
        """Each channel's value for ``kind`` (``{name: value}`` in its type's
        display unit), the words that say what it is, or ``(None, "", why)``
        while it cannot be shown (the page being read, QC not run)."""
        layouts = self._layouts
        names = layouts.names(kind)
        measure = self.measure()
        if measure.key != "signal":
            res = self.presenter.quality_result()
            if res is None:
                return None, "", "Run QC (Q) to map its measures."
            out = {}
            for t in self.kinds_of(kind):
                mine = [n for n in names if layouts.kind_of.get(n) == t]
                _unit, factor = src.unit_for(t)
                out.update(zip(mine, topomap.measure_values(res["channels"], mine,
                                                            measure.key, factor)))
            if not any(np.isfinite(v) for v in out.values()):
                return None, "", f"QC gave no {measure.title} for {type_title(kind)}."
            return out, measure.title, ""
        # The signal at the cursor: the page as the traces draw it, read on
        # the job runner once, then picked at the cursor.
        from ....viz.compute.filters import FilterSpec

        tr = self.ctx.scene.traces
        t0 = float(tr.t0)
        t1 = min(float(src.duration), t0 + float(tr.width))
        present = [n for n in names if n in src.ch_names]
        indices = [src.ch_names.index(n) for n in present]
        spec = FilterSpec(tr.hp, tr.lp, tr.notch)
        key = (id(src), kind, round(t0, 6), round(t1, 6), spec.hp, spec.lp, spec.notch)
        if key != self._page_key:
            if key != self._wanted_key:
                self._wanted_key = key
                self._generation += 1
                self.ctx.jobs.start("sensors", self._generation, page_signal, src, indices,
                                    t0, t1, spec)
            # Within one type the last page's map stays until the new one is
            # read (no flicker while scrolling); another type's map under
            # this type's sensors would be wrong, so that says it is reading.
            if self._page is None or self._page_kind != kind:
                return None, "", "Reading the page..."
        page, page_names = self._page, self._page_names
        # The cursor when it is on this page, else the page's middle: a
        # cursor elsewhere clamped to the page's edge would name a moment
        # it is not at.
        cursor = self.ctx.scene.cursor.time
        t = (float(cursor) - float(src.start_time)) if cursor is not None else None
        times, data = page["times"], page["data"]
        if not times.size:
            return None, "", "Nothing to read on this page."
        if t is None or not times[0] <= t <= times[-1]:
            t = (times[0] + times[-1]) / 2.0
        i = int(np.clip(np.searchsorted(times, t), 0, times.size - 1))
        out = {}
        for k, n in enumerate(page_names):
            _unit, factor = src.unit_for(layouts.kind_of.get(n, kind))
            out[n] = float(data[k, i]) * factor
        run_t = times[i] + float(src.start_time)
        return out, f"amplitude at {run_t:.3f} s", ""

    def _show(self, kind: str, entry: dict, values: dict, words: str) -> None:
        """The values as a field or as boxes, on per-type scales."""
        canvas = self.canvas
        measure = self.measure()
        signal = measure.key == "signal"
        assumed = " (positions assumed from the names)" if entry["assumed"] else ""
        label = type_title(kind) + assumed
        posed = self._pose_note(kind)
        canvas._fmt = "{:.3g}"
        style = self.style_2d(kind)
        if style != "field":
            scales = []
            for t in self.kinds_of(kind):
                mine = [v for n, v in values.items() if self._layouts.kind_of.get(n) == t]
                scales.append(make_scale(t, SHORT.get(t, t), self._unit(t, measure),
                                         True if signal else measure.signed, mine))
            kinds = {n: self._layouts.kind_of.get(n, kind) for n in values}
            how = ("each channel against its mean over the page" if signal
                   else "each channel")
            regions = self._layouts.regions if self.view.regions else None
            outline = {} if self.view.outline == "none" else entry["outline"]
            canvas.set_boxes(self._layouts.boxes(kind), values, kinds, scales,
                             regions=regions, labels=self._layouts.cell_labels,
                             outline=outline, caption=f"{label}: {words}, {how}{posed}",
                             style=style)
            return
        # A field: one value per location.
        location = []
        for pair in entry["pairs"]:
            v = np.array([values.get(n, np.nan) for n in pair], dtype=float)
            v = v[np.isfinite(v)]
            if not v.size:
                location.append(np.nan)
            elif signal and kind == "grad":
                location.append(float(np.sqrt(np.mean(v * v))))
            else:
                location.append(float(v.mean()))
        location = np.asarray(location)
        if signal:
            signed = kind != "grad"
            how = ("root mean square of each pair" if kind == "grad"
                   else "against each channel's mean over the page")
        else:
            signed = measure.signed
            how = "mean of each pair" if kind == "grad" else ""
        scale = make_scale(kind, SHORT.get(kind, kind), self._unit(kind, measure), signed,
                           location)
        if scale is None:
            canvas.set_message(f"Nothing to map for {label}.")
            return
        caption = f"{label}: {words}" + (f", {how}" if how else "") + posed
        canvas.set_values(location, scale=scale, caption=caption)

    def _pose_note(self, kind: str) -> str:
        """Drawn around the head, a sentence on how the head sat in the
        helmet when it sat turned (the helmet then looks turned the other
        way: it is where the sensors were around this head)."""
        if self.view.outline != "around" or kind not in ("mag", "grad", BOTH):
            return ""
        src = self.presenter.source
        cache = self.__dict__.setdefault("_pose_cache", {})
        if cache.get("src") is not src:
            from ....viz.data.sensors import head_pose, pose_words

            try:
                words = pose_words(head_pose(src.raw.info))
            except (AttributeError, KeyError, ValueError):
                words = ""
            cache.update(src=src, words=words)
        words = cache["words"]
        return f". The head sat {words} in the helmet" if words else ""

    # -- the 3-D view ----------------------------------------------------------

    def _scene_now(self):
        kind = self.kind()
        src = self.presenter.source
        if kind is None or src is None or self._layouts is None \
                or self._layouts.geometry is None:
            return None
        from ....viz.meeg3d import build_scene

        key = (kind, self.view.style)
        if key not in self._scenes:
            self._scenes[key] = build_scene(self._layouts.geometry, kind,
                                            style=self.view.style)
        return self._scenes[key]

    def item_colours(self, scene) -> tuple[np.ndarray, np.ndarray]:
        """Each 3-D item's value and RGBA, as the map shows it: boxes each
        channel's own value on its type's scale, a field the value of the
        channel's location on the field's scale. A sensor with no value is
        neutral."""
        canvas = self.canvas
        items = scene.items
        if canvas.boxes:
            values = np.array([canvas.channel_values.get(n, np.nan) for n in items], float)
            scales = [canvas.scale_of(k) for k in scene.item_kinds]
        else:
            by_name = {}
            for pair, value in zip(canvas.pairs, canvas.values):
                for name in pair:
                    by_name[name] = value
            values = np.array([by_name.get(n, np.nan) for n in items], float)
            scales = [canvas.scale] * len(items)
        neutral = np.asarray(parse_colour(self.ctx.theme.dim)[:3]) / 255.0
        rgba = np.tile(np.r_[neutral, 1.0], (len(items), 1))
        for scale in {id(s): s for s in scales if s is not None}.values():
            mine = np.array([s is scale for s in scales], dtype=bool)
            rgb = canvas.colour_of(values[mine], scale)
            ok = np.isfinite(rgb[:, 0])
            rows = np.flatnonzero(mine)[ok]
            rgba[rows, :3] = rgb[ok]
        return values, rgba

    def _sync_3d(self, src, kind: str, bads: set, focus) -> None:
        """The 3-D view, when shown: the same sensors, coloured by the same
        values with the same colour map and scales."""
        if self.view3d is None or self.view3d.isHidden():
            self.busy.set_text("")
            return
        scene = self._scene_now()
        view = self.view3d
        sv = self.view
        # Its own colour bars only when the map (which has them) is hidden.
        view.reserve_right = (self.canvas.bars_width() + fonts.px(16)
                              if self.canvas.scales and self.canvas.isHidden() else 0)
        view.set_scene(scene)
        view.bad, view.focus = bads, focus
        view.set_show(sensors=sv.sensors, helmet=sv.helmet, head=sv.head,
                      head_points=sv.head_points, fiducials=sv.fiducials, coils=sv.coils,
                      cube=sv.cube, names=sv.names, opaque=sv.opaque)
        values, rgba = self.item_colours(scene)
        view.labels = self._labels_3d(scene)
        surface = None
        mesh = scene.field_surface
        if sv.field and self.canvas.mode == "field" and self.canvas.scale is not None \
                and mesh is not None:
            from ....viz.meeg3d import FieldSpread

            # The sensors do not move: their spread over the surface is
            # worked out once per scene, then each cursor move is a sum.
            cache = self.__dict__.setdefault("_spread_cache", {})
            if cache.get("scene") is not scene:
                cache.update(scene=scene, spread=FieldSpread(mesh, scene.item_positions))
            spread = cache["spread"].spread(values)
            if spread is not None:
                surface = np.c_[self.canvas.colour_of(spread),
                                np.full(len(spread), 1.0 if sv.opaque else 0.85)]
                if scene.kind == "eeg":
                    # The colour is in the field on the head now: electrodes
                    # in it vanished, so they become small dots in the ink
                    # colour (the head points are dimmer). MEG coils stand
                    # off the helmet and keep their colours.
                    rgba[:, :3] = np.asarray(parse_colour(
                        self.ctx.theme.plot_foreground)[:3]) / 255.0
        if sv.regions_3d and mesh is not None:
            surface = self._region_surface(scene, mesh, sv.opaque)
        view.sensor_scale = 0.55 if (surface is not None and scene.kind == "eeg"
                                     and not sv.regions_3d) else 1.0
        view.set_colours(rgba)
        view.set_surface_colours(surface)
        self._sync_mri(src, scene)
        self._sync_busy()

    def _region_of(self, item: str) -> Optional[tuple[str, str]]:
        regions = self._layouts.regions if self._layouts is not None else {}
        for name in item.split("/"):
            if name in regions:
                return regions[name]
        return None

    def _region_surface(self, scene, mesh, opaque: bool) -> Optional[np.ndarray]:
        """Each vertex of ``mesh`` in its nearest sensor's region colour
        (worked out once per scene and theme)."""
        from scipy.spatial import cKDTree

        from .sensor_canvas import lobe_colour

        theme = self.ctx.theme
        key = (id(scene), id(mesh), theme.name if hasattr(theme, "name") else id(theme),
               bool(opaque), id(self._layouts))
        cache = self.__dict__.setdefault("_region_cache", {})
        if cache.get("key") == key:
            return cache["colours"]
        positions = scene.item_positions
        if not len(positions):
            return None
        lobes = [(self._region_of(n) or ("", ""))[1] for n in scene.items]
        _d, nearest = cKDTree(positions).query(mesh.vertices)
        # The glass shader thins a surface's alpha again where it faces the
        # viewer: regions as strong as the 2-D zones need more.
        alpha = 1.0 if opaque else 0.92
        table = {}
        for lobe in set(lobes):
            if lobe:
                r, g, b, _a = parse_colour(lobe_colour(theme, lobe))
                table[lobe] = (r / 255.0, g / 255.0, b / 255.0, alpha)
            else:
                r, g, b, _a = parse_colour(theme.dim)
                table[lobe] = (r / 255.0, g / 255.0, b / 255.0, alpha * 0.4)
        colours = np.asarray([table[lobes[k]] for k in nearest], dtype=np.float32)
        cache.update(key=key, colours=colours, lobes=sorted(
            {x for x in lobes if x}, key=lambda x: topomap.LOBES.index(x)))
        return colours

    def restore_defaults(self) -> None:
        """Every display setting back to its default (the type and what is
        mapped stay), the map fitted, the 3-D view where it starts."""
        from ....viz.scene import SensorView

        self.ctx.run("traces.sensor_view", **SensorView().model_dump())
        self.canvas.fit()
        if self.view3d is not None:
            self.view3d.reset_camera()
        self.presenter.viewer.status_message.emit(
            "The sensor map's display is back to its defaults")

    def _overlay_clicked(self, x: float, y: float) -> bool:
        """A click on the 3-D legend: that region's channels in the traces."""
        for rect, lobe in getattr(self, "_legend_3d", []):
            if rect.contains(QPointF(x, y)):
                self.presenter.toggle_region_lobe(lobe)
                return True
        return False

    def _mri_lookup(self) -> Optional[str]:
        """The coregistered T1w of this recording (its path), or None: its
        sidecar holds its fiducials, or it is already in the recording's
        coordinate system (``space-CTF``). Found once per recording (and
        again after a save), sidecar reads, never on a cursor move."""
        from ....viz.bids import dataset_root
        from ....viz.compute import coreg

        src = self.presenter.source
        if src is None or not self.can_coregister():
            return None
        if "key" not in self._mri:
            root = self.presenter.viewer.current_root() or dataset_root(Path(src.path))
            t1w, how, trans = coreg.recorded_placement(Path(src.path), root, src.raw.info)
            key = str(t1w) if how else None
            self._mri = {"key": key, "state": "found" if key else "none", "how": how,
                         "space": trans}
        return self._mri["key"]

    def t1w_placed(self) -> bool:
        """Whether this recording has a coregistered T1w (then the head is
        the T1w's, never one fitted to the points)."""
        return self._mri_lookup() is not None

    def _sync_mri(self, src, scene) -> None:
        """The participant's T1w as the head, when a coregistration is
        recorded: read once on the job runner, placed by the fit of the
        digitised fiducials to the T1w's, then ray cast (skin, brain),
        sliced on the graphics card, or drawn as its fitted scalp. The head
        fitted to the digitised points is drawn only while no T1w is
        placed (round 6, 9d: it read as the participant's own)."""
        view = self.view3d
        mode = self.view.mri
        key = self._mri_lookup()
        if key is None:
            view.set_volume(None)
            view.set_head_mesh(None)
            return
        # A T1w is placed: the fitted head never shows, even while it is read.
        if self.view.head and self._mri["state"] == "found":
            from ..coreg_dialog import read_scalp

            self._mri_generation += 1
            self._mri["state"] = "reading"
            self.ctx.jobs.start("sensors.mri", self._mri_generation, read_scalp, Path(key))
        if not self.view.head or self._mri["state"] != "ready":
            view.set_volume(None)
            view.set_head_mesh(None)
            view.set_show(head=False)
            return
        mri = self._mri
        if mode == "surface":
            view.set_volume(None)
            view.set_head_mesh(mri["scalp_head"])
            view.set_show(head=True)
            return
        view.set_head_mesh(None)
        volume, draw = mri["volume"], mode
        if mode == "brain":
            if mri.get("brain") is not None:
                volume = mri["brain"]
            else:
                # The skin while the brain is found (or when it cannot be).
                draw = "skin"
                if mri.get("brain_state") is None and not _brain_unavailable():
                    from ..coreg_dialog import read_brain

                    mri["brain_state"] = "reading"
                    from ....viz.bids import dataset_root

                    root = (self.presenter.viewer.current_root()
                            or dataset_root(Path(mri["key"])))
                    self.ctx.jobs.start("sensors.brain", self._mri_generation, read_brain,
                                        Path(mri["key"]), mri["threshold"],
                                        self.ctx.cache_root(root))
        cut = None
        if draw != "slices" and self.view.mri_cut != "none":
            normal = np.asarray(CUT_NORMALS[self.view.mri_cut])
            cut = (normal, float(normal @ mri["centre"]))
        view.set_volume(volume, mri["to_scanner"], mode=draw, cut=cut,
                        slice_point=mri["centre"])
        view.set_show(head=False)

    def _sync_busy(self) -> None:
        """The busy note over the 3-D view: the T1w being read, its brain
        being found (up to a minute the first time), else nothing."""
        mri, text = self._mri, ""
        shown = self.view3d is not None and not self.view3d.isHidden() and self.isVisible()
        if shown and self.view.head:
            if mri.get("state") == "reading":
                text = "Reading the T1w..."
            elif self.view.mri == "brain" and mri.get("brain_state") == "reading":
                text = "Finding the brain: up to a minute the first time..."
        self.busy.set_text(text)
        if text:
            self._place_busy()

    def _place_busy(self) -> None:
        if self.view3d is None or not self.busy.isVisible():
            return
        at = self.view3d.mapTo(self, self.view3d.rect().topLeft())
        self.busy.move(at.x() + fonts.px(8), at.y() + fonts.px(8))
        self.busy.raise_()

    def _mri_ready(self, result) -> None:
        """The T1w read: placed in the head frame by the fit of the
        digitised fiducials to the T1w's recorded ones, or by the
        recording's own transform when the T1w is in its space."""
        from ....viz.compute import coreg

        geometry = self._layouts.geometry if self._layouts is not None else None
        trans = self._mri.get("space")
        if trans is None and geometry is not None:
            # Paired with the points MNE reads as the fiducials (a CTF
            # system's coils), as mne-bids pairs them: the transform any
            # tool reading the dataset finds.
            src = self.presenter.source
            pairs = (getattr(src, "reader_landmarks", None) or geometry.landmarks)
            trans = coreg.fit_fiducials(pairs, result["landmarks"],
                                        {n: 1.0 for n in coreg.FIDUCIALS})
        if trans is None or result.get("volume") is None:
            self._mri["state"] = "none"
            return
        scalp = result["scalp"]
        to_head = np.linalg.inv(trans)
        centre = coreg.apply(to_head, np.asarray(scalp.centre)[None, :])[0]
        from ....viz.meeg3d import Mesh

        scalp_head = Mesh(coreg.apply(to_head, np.asarray(scalp.mesh.vertices, dtype=float)),
                          np.asarray(scalp.mesh.triangles), kind="scalp")
        self._mri.update(state="ready", volume=result["volume"], to_scanner=trans,
                         centre=centre, threshold=scalp.threshold, scalp_head=scalp_head)

    def _labels_3d(self, scene) -> list[str]:
        """Each 3-D item's label, compact as the map's (once per scene).
        Both MEG types: each location named once, by its number on its
        magnetometer (three names on one spot would hide each other)."""
        import os

        cache = self.__dict__.setdefault("_label_cache", {})
        if cache.get("scene") is not scene:
            if scene.kind == BOTH and self._layouts is not None and BOTH in self._layouts.maps:
                short = self._layouts.cell_labels
                stems = {}
                for group in self._layouts.maps[BOTH]["groups"]:
                    texts = [short.get(n, n) for n in group]
                    stems[group[-1]] = os.path.commonprefix(texts) or texts[-1]
                labels = [stems.get(n, "") for n in scene.items]
            else:
                groups = [(n,) for n in scene.items]
                labels = topomap.compact_names(groups) if groups else []
            cache.update(scene=scene, labels=labels)
        return cache["labels"]

    def _describe_sensor(self, name: str) -> str:
        """A 3-D sensor's name and value, as the map says it."""
        canvas = self.canvas
        if canvas.boxes:
            return canvas.describe_channel(name)
        for k, pair in enumerate(canvas.pairs):
            if name in pair:
                return canvas.describe(k)
        return name

    def _paint_overlay(self, p: QPainter, width: int, height: int) -> None:
        """Over the 3-D render: the regions' legend when they are shown on the
        surface; the map's colour bars and caption, when the map is not shown
        above it."""
        canvas, theme = self.canvas, self.ctx.theme
        self._legend_3d = []
        if self.view.regions_3d and self.view3d is not None:
            lobes = self.__dict__.get("_region_cache", {}).get("lobes") or []
            if lobes:
                from .sensor_canvas import paint_region_legend

                from .sensor_canvas import legend_height

                top = fonts.px(10) if not self.busy.isVisible() else fonts.px(44)
                self._legend_3d = paint_region_legend(
                    p, theme, lobes, QRectF(0, top, width, legend_height(lobes, width)),
                    chosen=self.presenter.region_lobes())
        if not canvas.isHidden():
            return
        if canvas.scales and not canvas.message:
            side = min(width, height)
            lut = canvas.lut()
            metrics = p.fontMetrics()
            many = len(canvas.scales) > 1
            x = width - canvas.bars_width() - fonts.px(4)
            for scale in canvas.scales:
                bar = QRectF(x, height / 2 - side * 0.3, fonts.px(12), side * 0.6)
                paint_colour_bar(p, bar, lut, scale, theme, scale.title if many else "")
                x += bar_width(scale, metrics) + fonts.px(6)
        text = canvas.message or canvas.caption
        if text:
            p.setFont(fonts.font(fonts.LABEL_PX))
            p.setPen(_qcolor(theme.dim))
            cube = self.view3d.cube_size() + fonts.px(12) if self.view.cube else fonts.px(8)
            p.drawText(QRectF(cube, height - fonts.px(40), width - cube - fonts.px(8),
                              fonts.px(36)),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)

    # -- jobs ------------------------------------------------------------------

    def _on_job_done(self, tag: str, generation: int, result) -> None:
        if tag == "sensors.mri" and generation == self._mri_generation:
            self._mri_ready(result)
            self.refresh()
            return
        if tag == "sensors.brain" and generation == self._mri_generation:
            self._mri.update(brain=result, brain_state="ready")
            self.refresh()
            return
        if tag != "sensors" or generation != self._generation:
            return
        self._page = result
        self._page_key = self._wanted_key
        self._page_kind = self._wanted_key[1] if self._wanted_key else None
        kind = self._page_kind
        src = self.presenter.source
        if self._layouts is not None and kind in self._layouts.maps and src is not None:
            self._page_names = [n for n in self._layouts.names(kind) if n in src.ch_names]
        if result is None:
            self.canvas.set_message("Nothing to read on this page.")
            return
        self.refresh()

    def _on_job_failed(self, tag: str, generation: int, message: str) -> None:
        if tag == "sensors.mri" and generation == self._mri_generation:
            self._mri["state"] = "none"
            self._sync_busy()
            self.presenter.viewer.status_message.emit(f"The T1w could not be read: {message}")
            return
        if tag == "sensors.brain" and generation == self._mri_generation:
            # Back to the skin, said in the status line; choosing the
            # brain again tries again.
            self._mri.update(brain_state=None)
            self.presenter.viewer.status_message.emit(f"The brain could not be shown: {message}")
            if self.view.mri == "brain":
                self._set_view(mri="skin")
            self._sync_busy()
            return
        if tag == "sensors" and generation == self._generation:
            self._wanted_key = None
            self.canvas.set_message(f"Could not read the page: {message}")

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.refresh()

    def resizeEvent(self, event) -> None:  # noqa: N802
        # A FlowBar gives each child its whole size hint, so a list wider
        # than a narrow panel was cut at its edge: capped, it elides instead.
        corner = self.header.corner.sizeHint().width()
        cap = max(fonts.px(80), self.width() - corner - fonts.px(40))
        self.type_combo.setMaximumWidth(cap)
        self.value_button.setMaximumWidth(cap)
        self._elide_value()
        super().resizeEvent(event)
        if self.view.layout == "both" and self.view.arrange == "auto":
            self._apply_layout()
        self._place_busy()

    def _elide_value(self) -> None:
        """The value button's title, elided to the room it has (the whole
        title is in its tooltip and its menu)."""
        title = getattr(self, "_value_title", "")
        room = self.value_button.maximumWidth() - fonts.px(34)
        metrics = self.value_button.fontMetrics()
        text = metrics.elidedText(title, Qt.TextElideMode.ElideRight, max(room, fonts.px(40)))
        if self.value_button.text() != text:
            self.value_button.setText(text)



_BRAIN_WHY: list = []


def _brain_unavailable() -> str:
    """Why the brain cannot be found here ("" when it can): asked once a
    session (a file lookup and an import check)."""
    if not _BRAIN_WHY:
        from ....qc import tools

        _BRAIN_WHY.append(tools.unavailable_reason() or "")
    return _BRAIN_WHY[0]

__all__ = ["BOTH", "OUTLINE_TITLES", "SHOW_TITLES", "STYLE_TITLES", "SensorLayouts",
           "SensorMapPanel", "Scale", "TopomapCanvas", "page_signal", "type_title"]
