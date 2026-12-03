"""Coregistration of a MEG or EEG recording with the participant's T1w (round
2 of the sensor maps; rebuilt in round 5, request 9), over Qt-free
``viz/compute/coreg.py``.

The window wears the house frame (``dialog_chrome``). Left, a 3-D view in
the T1w's scanner space, a row of display controls above it: the T1w (its
skin ray cast, its brain, three slices, or the fitted surface), the T1w's
landmarks (accent, named; the one being edited ringed), the recording's
digitised landmarks and head points carried in by the current transform,
each head point coloured by its distance to the scalp. Right, four steps,
each said in a sentence:

1. **T1w**: which image, where it was found, another can be chosen.
2. **Landmarks**: the nasion and the preauricular points ON THE T1W, paired
   with the recording's own: recorded in the T1w's sidecar, estimated, or
   placed by the user (a click on the skin, a drag along it, or millimetre
   by millimetre in the T1w's frame); each can go back to where it came
   from.
3. **Head points**: the digitised head shape the fit lays on the scalp;
   points that cannot lie on it are left out: beyond a distance, on the face
   (a defaced T1w has none), or picked one by one in the view.
4. **Fit**: to the landmarks, refined with the head points (ICP, MNE's
   method), or estimated from the head shape; then adjusted by hand
   (millimetres and degrees, about the head's centre) if it needs it.

The fit's quality stays in sight under the steps (a verdict in words, the
distances, the landmark gaps). **Save to the dataset** writes the T1w's
landmarks and the coordinate system's ``IntendedFor`` (one undoable
operation; never into a view-only folder). The landmarks are saved against
the points MNE reads as the recording's fiducials (a CTF system's head
coils), as mne-bids pairs them, so another tool finds the same transform.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLocale, Qt
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFrame,
    QGridLayout, QHBoxLayout, QLabel, QPushButton, QStackedWidget, QVBoxLayout, QWidget,
)

from ...viz.bids import parse_entities
from ...viz.compute import coreg
from ...viz.meeg3d import Points, Scene3D, Tiles
from ...viz.theme import parse_colour
from .. import dialog_chrome
from . import fonts

log = logging.getLogger(__name__)

#: Distances (mm) a head point is coloured by: close, near, far.
CLOSE_MM = 2.5
NEAR_MM = 5.0
#: The words for each fiducial.
NAMES = {"NAS": "Nasion", "LPA": "Left preauricular", "RPA": "Right preauricular"}
#: Where a T1w landmark came from, in words.
ORIGINS = {"recorded": "recorded in the T1w's sidecar", "space": "the recording's own, "
           "carried in", "estimated": "estimated from the head shape", "placed": "placed by you",
           "": "not placed"}
#: The same, as the revert button says it ("Back to the estimate").
BACK_TO = {"recorded": "the recorded one", "space": "the recording's", "estimated":
           "the estimate", "placed": "where it was placed"}
#: The steps, in order.
STEPS = (("t1w", "1  T1w", "Which T1w the head is placed in"),
         ("landmarks", "2  Landmarks", "The nasion and the preauricular points on the T1w"),
         ("points", "3  Head points", "Which digitised head points the fit uses"),
         ("fit", "4  Fit", "The transform: fitted, refined, adjusted by hand"))


def _rgba(value: str, alpha: float = 1.0) -> tuple:
    r, g, b, _a = parse_colour(value)
    return (r / 255.0, g / 255.0, b / 255.0, alpha)


def read_scalp(path: Path) -> dict:
    """Worker side: the T1w's scalp and its recorded fiducials."""
    import json

    from ...viz.bids import sidecar_for

    data, affine = coreg.read_image(path)
    scalp = coreg.scalp_surface(data, affine)
    try:
        meta = json.loads(sidecar_for(Path(path)).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        meta = {}
    return {"scalp": scalp, "landmarks": coreg.landmarks_from_sidecar(meta, affine),
            "volume": coreg.prepare_volume(data, affine, scalp.threshold)}


#: The kept brain mask of a T1w is ``viz.qc_cache``'s entry of this name.
KEPT_BRAIN = "brain-mask"


def read_brain(path: Path, threshold: float, cache_root: Optional[Path] = None
               ) -> "coreg.Volume":
    """Worker side: the T1w inside its brain, found by brainchop's mindgrab
    (in a subprocess, as the quality check runs it), or read back when kept
    in the dataset at ``cache_root`` (round 6 of the sensor maps: it was
    found again, up to a minute, every time). Raises when the tool cannot
    run here (no niimath, no brainchop, Python 3.14) and none is kept."""
    import numpy as np

    from ...qc import tools
    from ...viz import qc_cache

    data, affine = coreg.read_image(path)
    key = {"model": tools.BRAIN_MODEL}
    mask = qc_cache.fetch(cache_root, Path(path), KEPT_BRAIN, key)
    if not isinstance(mask, np.ndarray) or mask.shape != data.shape[:3]:
        why = tools.unavailable_reason()
        if why:
            raise RuntimeError(f"the brain cannot be found here: {why}")
        masks = tools.run_models(Path(path), data.shape, affine, [tools.BRAIN_MODEL])
        mask = np.asarray(masks[tools.BRAIN_MODEL])
        qc_cache.store(cache_root, Path(path), KEPT_BRAIN, key,
                       mask.astype(np.uint8) if mask.dtype == bool else mask)
    return coreg.prepare_volume(data, affine, threshold, brain=mask)


def _section_title(text: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName("dlg-section-title")
    return label


def _small(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setObjectName("sidecar-footer-summary")
    label.setWordWrap(True)
    return label


class CoregDialog(QDialog):
    """Fit a recording's head frame to its T1w, and save the fit as BIDS
    records it."""

    def __init__(self, presenter, parent=None) -> None:
        super().__init__(parent)
        from ...viz.bids import dataset_root
        from ...viz.data.sensors import sensor_geometry

        self.presenter = presenter
        self.ctx = presenter.ctx
        src = presenter.source
        self.recording = Path(src.path)
        viewer = presenter.viewer
        self.root = viewer.current_root() or dataset_root(self.recording)
        self.read_only = bool(getattr(viewer, "read_only", False))
        geometry = sensor_geometry(src.raw.info)
        self.head_points = np.asarray(geometry.head_points, dtype=float).reshape(-1, 3)
        #: The recording's anatomical landmarks (what the fit pairs with the
        #: T1w's), and where they came from.
        self.head_fids = {k: np.asarray(v, dtype=float) for k, v in geometry.landmarks.items()}
        positions = getattr(src, "positions_from", {}) or {}
        self.head_fids_from = positions.get("landmarks", "")
        self.head_points_from = positions.get("head_points", "")
        #: What the saved landmarks are written against: the fiducials MNE
        #: reads from the file (a CTF system's coils), as mne-bids pairs them.
        self.save_fids = {k: np.asarray(v, dtype=float) for k, v in
                          (getattr(src, "reader_landmarks", None) or self.head_fids).items()}
        self.coils = np.asarray(geometry.head_coils, dtype=float).reshape(-1, 3)
        self.t1w, how, trans = coreg.recorded_placement(self.recording, self.root, src.raw.info)
        self.t1w_found = "the recording's coordinate system (IntendedFor) or the subject's anat"
        #: The head frame to the T1w when the T1w is already in the
        #: recording's coordinate system (``space-CTF``), else None.
        self.space_trans: Optional[np.ndarray] = trans if how == "space" else None
        self.scalp: Optional[coreg.Scalp] = None
        self.mri_fids: dict = {}
        self.fid_origin: dict = {}
        self._fid_first: dict = {}
        #: The fitted transform and the hand adjustment on top of it.
        self.base: Optional[np.ndarray] = None
        self.adjust = [0.0] * 6
        self.fit: Optional[coreg.Fit] = None
        self.how = ""
        self._generation = 0
        self._placing: Optional[str] = None
        self.selected = "NAS"
        self.picking = False
        self.excluded: set[int] = set()
        self.saved = False
        self.volume: Optional[coreg.Volume] = None
        self.brain: Optional[coreg.Volume] = None
        self.show_mode = "skin"
        self.cut = "none"
        self._syncing = False
        #: Every transform the head was placed by, in order (round 6, request
        #: 10): ``{"what", "trans", "median"}``; the last is in use unless one
        #: was taken up again (``in_use``). ``saved_trans``: what the dataset
        #: holds now (the recorded placement, or what was saved here).
        self.history: list[dict] = []
        self.in_use = -1
        self.saved_trans: Optional[np.ndarray] = None
        self._history_shown = None
        #: What a drag on a handle started from.
        self._drag_start = None

        self.setWindowTitle("Coregistration with the T1w")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(dialog_chrome.build_header(
            "Coregistration with the T1w",
            f"Where the head of <b>{self.recording.name}</b> sits in the participant's T1w: "
            "the recording's landmarks and head points laid on the T1w's scalp."))
        from ..widgets.splitter import Splitter

        split = Splitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        split.addWidget(self._build_view_side())
        split.addWidget(self._build_steps_side())
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        outer.addWidget(split, 1)
        buttons = QDialogButtonBox()
        self.save_button = buttons.addButton("Save to the dataset",
                                             QDialogButtonBox.ButtonRole.AcceptRole)
        self.save_button.setObjectName("tb-btn-primary")
        self.save_button.clicked.connect(self.save)
        close = buttons.addButton("Close", QDialogButtonBox.ButtonRole.RejectRole)
        close.clicked.connect(self.reject)
        self.status = dialog_chrome.hint("")
        outer.addWidget(dialog_chrome.build_footer_with(self.status, buttons))
        self.resize(fonts.px(1180), fonts.px(780))
        self.ctx.jobs.done.connect(self._on_job_done)
        self.ctx.jobs.failed.connect(self._on_job_failed)
        self.show_step("t1w" if self.t1w is None else "landmarks")
        self._sync()
        if self.t1w is not None:
            self.load(self.t1w)

    # -- the view side ---------------------------------------------------------

    def _build_view_side(self) -> QWidget:
        from ..widgets.flow_layout import FlowBar
        from ..widgets.primitives import Segmented
        from .canvases.render import gpu_available

        side = QWidget()
        lay = QVBoxLayout(side)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        bar = FlowBar(h_spacing=8, v_spacing=6)
        bar.setObjectName("viz-tracks-bar")
        bar.setContentsMargins(fonts.px(10), fonts.px(6), fonts.px(10), fonts.px(6))
        self.mode_switch = Segmented([
            ("skin", "Skin", "The T1w's own skin, ray cast: the true face and ears"),
            ("brain", "Brain", "The T1w inside its brain, found by brainchop's mindgrab"),
            ("slices", "Slices", "Three planes through the T1w, moved with the sliders"),
            ("surface", "Fitted", "The smoothed surface the fit measures distances to")])
        self.mode_switch.changed.connect(self._mode_chosen)
        bar.addWidget(self.mode_switch)
        self.cut_combo = QComboBox()
        for key, text in (("none", "Cut away nothing"), ("left", "Cut away the left half"),
                          ("right", "Cut away the right half"),
                          ("front", "Cut away the front half"),
                          ("top", "Cut away the top half")):
            self.cut_combo.addItem(text, key)
        self.cut_combo.setToolTip("Cut the head open: the cut face shows the anatomy on it")
        self.cut_combo.activated.connect(lambda _i: self._cut_chosen())
        bar.addWidget(self.cut_combo)
        self.see_through = QCheckBox("See through")
        self.see_through.setToolTip("The fitted surface as glass: head points inside it show")
        self.see_through.toggled.connect(lambda _on: self._refresh_view())
        bar.addWidget(self.see_through)
        self.look_buttons = []
        for key, text in (("front", "Front"), ("left", "Left"), ("right", "Right"),
                          ("top", "Top")):
            b = QPushButton(text)
            b.setObjectName("tb-btn")
            b.setToolTip(f"Look at the head from the {key}")
            b.clicked.connect(lambda _c=False, k=key: self.view and self.view.view_preset(k))
            bar.addWidget(b)
            self.look_buttons.append(b)
        reset = QPushButton("Reset view")
        reset.setObjectName("tb-btn")
        reset.setToolTip("Turn, zoom and pan back (a double-click on the view does the same). "
                         "Drag turns, Shift+drag or the right button pans, the wheel zooms.")
        reset.clicked.connect(lambda: self.view and self.view.reset_camera())
        bar.addWidget(reset)
        self.look_buttons.append(reset)
        lay.addWidget(bar)
        self.slice_row = QWidget()
        grid = QGridLayout(self.slice_row)
        grid.setContentsMargins(fonts.px(10), 0, fonts.px(10), fonts.px(6))
        from .controls import NumberControl

        self.slice_sliders = []
        for c, axis in enumerate(("Left to right", "Back to front", "Bottom to top")):
            slider = NumberControl(0.0, 100.0, step=1.0, unit="%", default=50.0, decimals=0)
            slider.setToolTip(f"Where the slice across {axis.lower()} cuts the head")
            slider.value_changed.connect(lambda _v: self._refresh_view())
            grid.addWidget(_small(axis), 0, c)
            grid.addWidget(slider, 1, c)
            self.slice_sliders.append(slider)
        lay.addWidget(self.slice_row)
        # The 3-D view now, before the window is shown (GUI_LOOK_AND_FEEL
        # 4.22), where a GPU can draw it; without one the fit still works.
        self.view = None
        if gpu_available():
            from .meeg3d import MeegView3D

            self.view = MeegView3D(self.ctx)
            self.view.set_show(sensors=False, helmet=False, head_points=False, coils=False,
                               cube=True, names=False)
            self.view.surface_clicked.connect(self._placed)
            self.view.gizmo_dragged.connect(self._gizmo_dragged)
            self.view.overlay = self._paint_overlay
            self.view.overlay_click = self._view_clicked
            self.view.setMinimumSize(fonts.px(360), fonts.px(360))
            lay.addWidget(self.view, 1)
        else:
            note = dialog_chrome.hint("The 3-D view needs OpenGL 3.3, which this computer "
                                      "does not offer. Fitting still works: from the T1w's "
                                      "recorded landmarks, the head shape, and by hand.")
            note.setAlignment(Qt.AlignmentFlag.AlignCenter)
            note.setMinimumWidth(fonts.px(300))
            lay.addWidget(note, 1)
        return side

    # -- the steps side ----------------------------------------------------------

    def _build_steps_side(self) -> QWidget:
        from ..widgets.primitives import Segmented

        side = QWidget()
        # Wide enough for the widest row (three number fields side by side):
        # the pages never scroll sideways, so less would cut their words off.
        side.setMinimumWidth(fonts.px(400))
        lay = QVBoxLayout(side)
        lay.setContentsMargins(fonts.px(12), fonts.px(10), fonts.px(12), fonts.px(10))
        lay.setSpacing(fonts.px(8))
        self.step_bar = Segmented([(k, t, tip) for k, t, tip in STEPS])
        self.step_bar.changed.connect(self.show_step)
        lay.addWidget(self.step_bar)
        self.pages = QStackedWidget()
        self._pages: dict[str, QWidget] = {}
        for key, build in (("t1w", self._page_t1w), ("landmarks", self._page_landmarks),
                           ("points", self._page_points), ("fit", self._page_fit)):
            scroll, body = dialog_chrome.scrollable_body()
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            build(body)
            body.addStretch(1)
            self.pages.addWidget(scroll)
            self._pages[key] = scroll
        lay.addWidget(self.pages, 1)
        lay.addWidget(self._quality_card())
        return side

    def _next_button(self, text: str, step: str) -> QPushButton:
        b = QPushButton(text)
        b.setObjectName("tb-btn")
        b.clicked.connect(lambda: self.show_step(step))
        return b

    def show_step(self, key: str) -> None:
        if key not in self._pages:
            return
        self.step_bar.set_current(key)
        self.pages.setCurrentWidget(self._pages[key])
        if key != "landmarks" and self._placing is not None:
            self.place_button.setChecked(False)
        if key != "points" and self.picking:
            self.pick_button.setChecked(False)
        self._refresh_view()

    def _page_t1w(self, body: QVBoxLayout) -> None:
        frame, lay = dialog_chrome.card("The participant's T1w")
        lay.addWidget(dialog_chrome.hint(
            "The T1-weighted image the head is placed in: the one the recording's coordinate "
            "system names (IntendedFor), else the subject's own in its anat folder."))
        self.t1_label = QLabel("")
        self.t1_label.setWordWrap(True)
        lay.addWidget(self.t1_label)
        self.t1_facts = _small()
        lay.addWidget(self.t1_facts)
        row = QHBoxLayout()
        self.choose_button = QPushButton("Choose another T1w...")
        self.choose_button.setObjectName("tb-btn")
        self.choose_button.setToolTip("Any T1-weighted NIfTI or MGZ image of this participant")
        self.choose_button.clicked.connect(self.choose)
        row.addWidget(self.choose_button)
        row.addStretch(1)
        row.addWidget(self._next_button("Next: landmarks", "landmarks"))
        lay.addLayout(row)
        body.addWidget(frame)
        frame, lay = dialog_chrome.card("The recording")
        self.recording_facts = _small()
        lay.addWidget(self.recording_facts)
        body.addWidget(frame)

    def _page_landmarks(self, body: QVBoxLayout) -> None:
        frame, lay = dialog_chrome.card("Landmarks on the T1w")
        lay.addWidget(dialog_chrome.hint(
            "The nasion and the left and right preauricular points, on the T1w. The fit pairs "
            "them with the recording's own landmarks. Pick one (or click it in the view), then "
            "drag its arrows to move it along an axis, click on the skin where it is, or type "
            "its position."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(fonts.px(10))
        grid.setVerticalSpacing(fonts.px(2))
        self.fid_buttons: dict[str, QPushButton] = {}
        self.fid_where: dict[str, QLabel] = {}
        self.fid_origin_labels: dict[str, QLabel] = {}
        for r, name in enumerate(coreg.FIDUCIALS):
            b = QPushButton(name)
            b.setObjectName("tb-btn-toggle")
            b.setCheckable(True)
            b.setToolTip(f"Edit the {NAMES[name].lower()}")
            b.clicked.connect(lambda _c=False, n=name: self.select_landmark(n))
            where = QLabel("not placed")
            where.setObjectName("dlg-hint")
            origin = _small()
            grid.addWidget(b, 2 * r, 0, 2, 1, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(where, 2 * r, 1)
            grid.addWidget(origin, 2 * r + 1, 1)
            self.fid_buttons[name] = b
            self.fid_where[name] = where
            self.fid_origin_labels[name] = origin
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        body.addWidget(frame)
        frame, lay = dialog_chrome.card("")
        self.edit_title = _section_title("")
        lay.addWidget(self.edit_title)
        row = QHBoxLayout()
        self.place_button = QPushButton("Place on the skin")
        self.place_button.setObjectName("tb-btn-toggle")
        self.place_button.setCheckable(True)
        self.place_button.setToolTip("On: a click on the skin puts the landmark there, a drag "
                                     "moves it along the skin (Shift+drag still pans)")
        self.place_button.toggled.connect(self._place_toggled)
        row.addWidget(self.place_button)
        self.revert_button = QPushButton("Back to where it came from")
        self.revert_button.setObjectName("tb-btn")
        self.revert_button.clicked.connect(self.revert_landmark)
        row.addWidget(self.revert_button)
        row.addStretch(1)
        lay.addLayout(row)
        nudge = QGridLayout()
        nudge.setHorizontalSpacing(fonts.px(8))
        self.fid_spins: list[QDoubleSpinBox] = []
        for c, axis in enumerate(("Right", "Front", "Up")):
            spin = self._spin(0.0, -500.0, 500.0, 0.5, " mm",
                              f"The landmark's position to the {axis.lower()} in the T1w's "
                              "scanner space (the arrows move it half a millimetre)")
            # Hundredths: typing in one field must not round the others.
            spin.setDecimals(2)
            spin.valueChanged.connect(lambda _v: self._fid_typed())
            nudge.addWidget(_small(axis), 0, c)
            nudge.addWidget(spin, 1, c)
            self.fid_spins.append(spin)
        lay.addLayout(nudge)
        self.recording_marks = _small()
        lay.addWidget(self.recording_marks)
        body.addWidget(frame)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self._next_button("Next: head points", "points"))
        body.addLayout(row)

    def _page_points(self, body: QVBoxLayout) -> None:
        frame, lay = dialog_chrome.card("Head points")
        lay.addWidget(dialog_chrome.hint(
            "The digitised head shape the fit lays on the T1w's scalp. Points that cannot lie "
            "on it are better left out: a digitiser slip, the nose of a T1w whose face was "
            "removed, hair."))
        self.points_count = QLabel("")
        self.points_count.setWordWrap(True)
        lay.addWidget(self.points_count)
        row = QHBoxLayout()
        self.far_check = QCheckBox("Leave out points further than")
        self.far_check.setChecked(True)
        self.far_check.toggled.connect(lambda _on: self._measure())
        row.addWidget(self.far_check)
        self.outlier = self._spin(coreg.OUTLIER_DISTANCE * 1000, 2.0, 30.0, 1.0, " mm",
                                  "Head points further than this from the scalp are left out "
                                  "of the fit (and grey in the view)")
        self.outlier.valueChanged.connect(lambda _v: self._measure())
        row.addWidget(self.outlier)
        row.addStretch(1)
        lay.addLayout(row)
        self.face_check = QCheckBox("Leave out the points on the face")
        self.face_check.setToolTip(
            "Points in front of the ears and below the nasion's level: a defaced T1w has no "
            "face for them, and pulled towards where it was they tip the head forwards")
        self.face_check.toggled.connect(lambda _on: self._measure())
        lay.addWidget(self.face_check)
        row = QHBoxLayout()
        self.pick_button = QPushButton("Pick points to leave out")
        self.pick_button.setObjectName("tb-btn-toggle")
        self.pick_button.setCheckable(True)
        self.pick_button.setToolTip("On: a click on a point in the view leaves it out, a "
                                    "click again takes it back")
        self.pick_button.toggled.connect(self._pick_toggled)
        row.addWidget(self.pick_button)
        self.restore_points = QPushButton("Take every point back")
        self.restore_points.setObjectName("tb-btn")
        self.restore_points.clicked.connect(self.take_points_back)
        row.addWidget(self.restore_points)
        row.addStretch(1)
        lay.addLayout(row)
        self.points_legend = _small()
        lay.addWidget(self.points_legend)
        body.addWidget(frame)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self._next_button("Next: fit", "fit"))
        body.addLayout(row)

    #: What each fit does, said under its button.
    FIT_WORDS = {
        "landmarks": "Moves the head so the recording's nasion and ear points lie on the "
                     "T1w's. Quick, and only as good as the landmarks are placed.",
        "refine": "Starts from the placement in use and slides the head shape onto the "
                  "T1w's scalp (ICP), keeping the landmarks close. Usually the last step.",
        "estimate": "Starts over from the head shape alone: for a T1w with no landmarks. A "
                    "starting point; check the landmarks after it.",
    }

    def _page_fit(self, body: QVBoxLayout) -> None:
        frame, lay = dialog_chrome.card("Fit")
        lay.addWidget(dialog_chrome.hint(
            "Three ways to place the recording's head in the T1w. Each new placement is "
            "listed below, and the one in use is what is drawn, measured and saved."))
        self.fit_fids_button = QPushButton("Fit to the landmarks")
        self.fit_fids_button.setObjectName("tb-btn")
        self.fit_fids_button.setToolTip("The rigid transform putting the recording's landmarks "
                                        "on the T1w's (least squares, the nasion weighted)")
        self.fit_fids_button.clicked.connect(self.fit_fiducials)
        self.refine_button = QPushButton("Refine with the head points")
        self.refine_button.setObjectName("tb-btn-primary")
        self.refine_button.setToolTip("Move the head points onto the scalp (ICP, point to "
                                      "plane), the landmark pairs pulled together with their "
                                      "weights; points left out in step 3 take no part")
        self.refine_button.clicked.connect(self.refine)
        self.estimate_button = QPushButton("Estimate from the head shape")
        self.estimate_button.setObjectName("tb-btn")
        self.estimate_button.setToolTip("Start over from the head shape alone: a starting "
                                        "point; check the landmarks after it")
        self.estimate_button.clicked.connect(self.estimate)
        for b, key in ((self.fit_fids_button, "landmarks"), (self.refine_button, "refine"),
                       (self.estimate_button, "estimate")):
            row = QHBoxLayout()
            row.addWidget(b)
            row.addStretch(1)
            lay.addLayout(row)
            lay.addWidget(_small(self.FIT_WORDS[key]))
        row = QHBoxLayout()
        row.addWidget(_small("Nasion weight"))
        self.nas_weight = self._spin(coreg.FIDUCIAL_WEIGHTS["NAS"], 0.0, 50.0, 1.0, "",
                                     "How many head points' worth the nasion pair pulls "
                                     "(MNE's default 10; the preauricular points 1 each)")
        row.addWidget(self.nas_weight)
        row.addStretch(1)
        lay.addLayout(row)
        body.addWidget(frame)
        frame, lay = dialog_chrome.card("Placements")
        lay.addWidget(dialog_chrome.hint(
            "Every placement of the head, the newest last. The one in use is drawn and "
            "measured, and is what Save writes; take up an earlier one with Use."))
        self.history_box = QVBoxLayout()
        self.history_box.setSpacing(fonts.px(4))
        lay.addLayout(self.history_box)
        body.addWidget(frame)
        frame, lay = dialog_chrome.card("Adjust by hand")
        lay.addWidget(dialog_chrome.hint(
            "Drag the arrows on the head in the view to move it along an axis, its rings to "
            "turn it about its centre, or type the numbers. On top of the placement in use; "
            "a new fit starts again from zero."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(fonts.px(8))
        self.adjust_spins: list[QDoubleSpinBox] = []
        for c, axis in enumerate(("Right", "Front", "Up")):
            spin = self._spin(0.0, -100.0, 100.0, 1.0, " mm", f"Move the head to the "
                              f"{axis.lower()} (millimetres)")
            spin.valueChanged.connect(lambda _v: self._adjusted())
            grid.addWidget(_small(f"Move {axis.lower()}"), 0, c)
            grid.addWidget(spin, 1, c)
            self.adjust_spins.append(spin)
        for c, (axis, what) in enumerate((("Right", "nod"), ("Front", "tilt"), ("Up", "turn"))):
            spin = self._spin(0.0, -45.0, 45.0, 1.0, "°", f"Turn the head about the "
                              f"{axis.lower()} axis ({what}), degrees")
            spin.valueChanged.connect(lambda _v: self._adjusted())
            grid.addWidget(_small(what.capitalize()), 2, c)
            grid.addWidget(spin, 3, c)
            self.adjust_spins.append(spin)
        lay.addLayout(grid)
        row = QHBoxLayout()
        zero = QPushButton("Zero the adjustment")
        zero.setObjectName("tb-btn")
        zero.clicked.connect(lambda: self.zero_adjustment())
        row.addWidget(zero)
        row.addStretch(1)
        lay.addLayout(row)
        body.addWidget(frame)

    def _quality_card(self) -> QFrame:
        from ..widgets.primitives import Chip

        frame, lay = dialog_chrome.card("How well it fits")
        head = QHBoxLayout()
        self.verdict_chip = Chip("not fitted", "default")
        head.addWidget(self.verdict_chip)
        self.saved_chip = Chip("not saved", "default")
        self.saved_chip.setToolTip("Whether the placement in use is the one the dataset holds")
        head.addWidget(self.saved_chip)
        head.addStretch(1)
        lay.addLayout(head)
        self.in_use_text = _small()
        lay.addWidget(self.in_use_text)
        self.verdict_text = _small()
        lay.addWidget(self.verdict_text)
        stats = QGridLayout()
        stats.setHorizontalSpacing(fonts.px(18))
        self.stats = {key: dialog_chrome.stat(text, "-") for key, text in
                      (("median", "median, mm"), ("mean", "mean, mm"),
                       ("max", "largest, mm"), ("out", "left out"))}
        for k, widget in enumerate(self.stats.values()):
            stats.addWidget(widget, 0, k)
        stats.setColumnStretch(4, 1)
        lay.addLayout(stats)
        self.result_note = _small()
        lay.addWidget(self.result_note)
        return frame

    def _spin(self, value: float, low: float, high: float, step: float, suffix: str,
              tip: str) -> QDoubleSpinBox:
        box = QDoubleSpinBox()
        box.setLocale(QLocale(QLocale.Language.C))
        box.setRange(low, high)
        box.setSingleStep(step)
        box.setDecimals(1)
        box.setValue(value)
        box.setSuffix(suffix)
        box.setToolTip(tip)
        box.setKeyboardTracking(False)
        # Three in a row: each asks for room for its whole range (-500.0 mm)
        # and together they were wider than the column, cutting every
        # sentence above them off at its edge.
        box.setMinimumWidth(fonts.px(72))
        return box

    # -- loading -------------------------------------------------------------

    def choose(self) -> None:
        start = str(self.t1w.parent if self.t1w else (self.root or self.recording.parent))
        path, _ = QFileDialog.getOpenFileName(self, "Choose a T1w", start,
                                              "Images (*.nii *.nii.gz *.mgz)")
        if path:
            import json

            self.t1w = Path(path)
            self.t1w_found = "your choice"
            # A chosen T1w in the recording's own space is placed as such.
            found = coreg.coordsystem_for(self.recording)
            try:
                system = json.loads(found.read_text(encoding="utf-8-sig")) if found else None
            except (OSError, ValueError):
                system = None
            self.space_trans = coreg.space_transform(self.t1w, system,
                                                     self.presenter.source.raw.info)
            self.load(self.t1w)

    def load(self, path: Path) -> None:
        """Read the T1w's scalp on the job runner's thread."""
        self._generation += 1
        self.scalp = None
        self.volume = self.brain = None
        self.mri_fids, self.fid_origin, self._fid_first = {}, {}, {}
        self.base, self.fit = None, None
        self.how = "Reading the T1w..."
        self.ctx.jobs.start("coreg", self._generation, read_scalp, Path(path))
        self._sync()

    def _on_job_done(self, tag: str, generation: int, result) -> None:
        if tag == "coreg.brain" and generation == self._generation:
            self.brain = result
            self.how = "The brain, found by brainchop's mindgrab."
            self._sync()
            return
        if tag != "coreg" or generation != self._generation:
            return
        self.scalp = result["scalp"]
        self.volume = result.get("volume")
        recorded = result["landmarks"]
        if len(recorded) == 3 and len(self.save_fids) == 3:
            # Recorded against the fiducials MNE reads (see the module's
            # docstring): the transform is the one any tool finds.
            self.base = coreg.fit_fiducials(self.save_fids, dict(recorded),
                                            {n: 1.0 for n in coreg.FIDUCIALS})
            self._set_fids(self._from_saved(recorded), "recorded")
            self.how = "Placed by the landmarks recorded in the T1w's sidecar."
            self.saved_trans = None if self.base is None else self.base.copy()
            self._record("Placed by the landmarks recorded in the T1w's sidecar")
        elif self.space_trans is not None:
            # The T1w is in the recording's own frame.
            self.base = self.space_trans
            self._set_fids({n: coreg.apply(self.base, self.head_fids[n][None])[0]
                            for n in coreg.FIDUCIALS if n in self.head_fids}, "space")
            space = parse_entities(self.t1w.name).get("space", "")
            self.how = (f"The T1w is in the recording's coordinate system (space-{space}): "
                        "placed as recorded.")
            self._record(f"Placed as recorded: the T1w is in space-{space}")
        else:
            self.estimate(note=(
                "Estimated from the head shape (the T1w records no landmarks): check each "
                "landmark (step 2), place it again where it is off, then refine (step 4)."))
            return
        self._measure()

    def _from_saved(self, recorded: dict) -> dict:
        """The T1w's ANATOMICAL landmarks for a fit recorded against MNE's
        fiducials: where the fiducials are the landmarks, the recorded ones;
        where they are a CTF system's coils, the recording's anatomical
        landmarks carried in by the fit."""
        same = bool(self.head_fids) and all(
            n in self.head_fids and n in self.save_fids
            and np.allclose(self.head_fids[n], self.save_fids[n]) for n in coreg.FIDUCIALS)
        if same or self.base is None or len(self.head_fids) < 3:
            return dict(recorded)
        return {n: coreg.apply(self.base, self.head_fids[n][None])[0]
                for n in coreg.FIDUCIALS if n in self.head_fids}

    def _on_job_failed(self, tag: str, generation: int, message: str) -> None:
        if tag == "coreg.brain" and generation == self._generation:
            self.how = f"The brain could not be shown: {message}"
            self.mode_switch.set_current("skin")
            self.show_mode = "skin"
            self._sync()
            return
        if tag == "coreg" and generation == self._generation:
            self.how = f"The T1w could not be read: {message}"
            self._sync()

    def _mode_chosen(self, mode: str) -> None:
        self.show_mode = mode
        if mode == "brain" and self.brain is None and self.t1w is not None \
                and self.scalp is not None:
            self.how = "Finding the brain (brainchop's mindgrab; up to a minute)..."
            self.ctx.jobs.start("coreg.brain", self._generation, read_brain, Path(self.t1w),
                                self.scalp.threshold, self.ctx.cache_root(self.root))
        self._sync()

    def _cut_chosen(self) -> None:
        self.cut = self.cut_combo.currentData()
        self._refresh_view()

    def cut_plane(self):
        """The cut-away half-space through the head's centre (scanner)."""
        if self.cut == "none" or self.scalp is None:
            return None
        normal = {"left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0),
                  "front": (0.0, 1.0, 0.0), "top": (0.0, 0.0, 1.0)}[self.cut]
        n = np.asarray(normal)
        return n, float(n @ self.scalp.centre)

    # -- landmarks -----------------------------------------------------------

    def _set_fids(self, fids: dict, origin: str) -> None:
        for name, point in fids.items():
            self.mri_fids[name] = np.asarray(point, dtype=float)
            self.fid_origin[name] = origin
            self._fid_first.setdefault(name, (np.asarray(point, dtype=float), origin))

    def select_landmark(self, name: str) -> None:
        self.selected = name
        if self._placing is not None:
            self._placing = name
        self._sync()

    def _place_toggled(self, on: bool) -> None:
        self._placing = self.selected if on else None
        if on and self.picking:
            self.pick_button.setChecked(False)
        if self.view is not None:
            self.view.placing = self._placing is not None
            self.view.setCursor(Qt.CursorShape.CrossCursor if self.view.placing
                                else Qt.CursorShape.ArrowCursor)
        self._sync()

    def _placed(self, point) -> None:
        name = self._placing
        if name is None:
            return
        self.mri_fids[name] = np.asarray(point, dtype=float)
        self.fid_origin[name] = "placed"
        self.how = f"{NAMES[name]} placed: fit to the landmarks, then refine (step 4)."
        self._sync()

    def _fid_typed(self) -> None:
        if self._syncing or self.selected not in self.mri_fids:
            return
        point = np.array([s.value() for s in self.fid_spins], dtype=float) / 1000.0
        if np.allclose(point, self.mri_fids[self.selected], atol=1e-6):
            return
        self.mri_fids[self.selected] = point
        self.fid_origin[self.selected] = "placed"
        self._sync()

    def revert_landmark(self) -> None:
        first = self._fid_first.get(self.selected)
        if first is None:
            return
        self.mri_fids[self.selected] = first[0].copy()
        self.fid_origin[self.selected] = first[1]
        self._sync()

    # -- head points -----------------------------------------------------------

    def _pick_toggled(self, on: bool) -> None:
        self.picking = bool(on)
        if on and self._placing is not None:
            self.place_button.setChecked(False)
        if self.view is not None:
            self.view.setCursor(Qt.CursorShape.PointingHandCursor if on
                                else Qt.CursorShape.ArrowCursor)
        self._sync()

    def _view_clicked(self, x: float, y: float) -> bool:
        """A click on the view: in step 2 on a landmark, it is picked (as an
        object is selected in a 3-D program); while picking points, the
        nearest head point left out, or taken back."""
        from ...viz.meeg3d import pick

        if self.view is not None and self.step_bar.current() == "landmarks" \
                and self._placing is None and self.mri_fids:
            names = [n for n in coreg.FIDUCIALS if n in self.mri_fids]
            view, proj = self.view.matrices()
            k = pick(np.asarray([self.mri_fids[n] for n in names]), view, proj,
                     self.view.render_width(), self.view.height(), x, y, fonts.px(12))
            if k is not None:
                self.select_landmark(names[int(k)])
                return True
        if not self.picking or self.view is None or self.trans is None \
                or not len(self.head_points):
            return False

        view, proj = self.view.matrices()
        k = pick(coreg.apply(self.trans, self.head_points), view, proj,
                 self.view.render_width(), self.view.height(), x, y, fonts.px(10))
        if k is not None:
            self.toggle_point(int(k))
        return True

    def toggle_point(self, k: int) -> None:
        """Head point ``k`` left out of the fit, or taken back."""
        self.excluded ^= {int(k)}
        self._measure()

    def take_points_back(self) -> None:
        self.excluded = set()
        self.face_check.setChecked(False)
        self._measure()

    def used(self) -> np.ndarray:
        """Which head points the fit uses (by hand and on the face; points
        too far are left out by the fit itself)."""
        n = len(self.head_points)
        mask = np.ones(n, dtype=bool)
        if self.excluded:
            mask[[k for k in self.excluded if k < n]] = False
        if self.face_check.isChecked() and n:
            mask &= ~coreg.face_points(self.head_points, self.head_fids)
        return mask

    def _outlier_m(self) -> float:
        return self.outlier.value() / 1000.0 if self.far_check.isChecked() else 1.0

    # -- fitting ---------------------------------------------------------------

    @property
    def trans(self) -> Optional[np.ndarray]:
        """The fit with the hand adjustment on top (head frame to the T1w)."""
        if self.base is None:
            return None
        if not any(self.adjust):
            return self.base
        centre = self.scalp.centre if self.scalp is not None else np.zeros(3)
        return coreg.rigid(self.adjust[:3], self.adjust[3:], centre) @ self.base

    def _weights(self) -> dict:
        return {"NAS": float(self.nas_weight.value()), "LPA": 1.0, "RPA": 1.0}

    def _new_base(self, trans: np.ndarray) -> None:
        self.base = trans
        self.zero_adjustment(measure=False)

    def fit_fiducials(self) -> None:
        trans = coreg.fit_fiducials(self.head_fids, self.mri_fids, self._weights())
        if trans is None:
            self.how = ("Place all three landmarks on the T1w first (step 2)."
                        if len(self.head_fids) == 3 else
                        "The recording states no landmarks: refine with the head points.")
            self._sync()
            return
        self._new_base(trans)
        self.how = "Fitted to the landmarks."
        self._measure()
        self._record("Fitted to the landmarks")

    def refine(self) -> None:
        points = self.head_points[self.used()] if len(self.head_points) else self.head_points
        if self.scalp is None or not len(points):
            return
        start = self.trans
        if start is None:
            start = coreg.fit_fiducials(self.head_fids, self.mri_fids, self._weights())
        if start is None:
            self.estimate()
            return
        pairs = (self.head_fids, self.mri_fids) if (len(self.mri_fids) == 3
                                                    and len(self.head_fids) == 3) else None
        fit = coreg.icp(self.scalp, points, start, fiducials=pairs, weights=self._weights(),
                        outlier=self._outlier_m())
        self._new_base(fit.trans)
        self.how = (f"Refined with {len(points)} head points"
                    + (" and the landmarks." if pairs else "."))
        self._measure()
        self._record(self.how.rstrip("."))

    def estimate(self, note: str = "") -> None:
        if self.scalp is None:
            return
        points = self.head_points[self.used()] if len(self.head_points) else self.head_points
        if not len(points):
            # Nothing to estimate from: the T1w is shown all the same, and
            # its landmarks are placed by hand (round 5, request 13: it
            # returned here without drawing).
            self.how = ("The recording has no digitised head points: place the three "
                        "landmarks on the T1w (step 2), then fit to them (step 4).")
            self._measure()
            return
        fit = coreg.estimate(self.scalp, points, self.head_fids)
        self._new_base(fit.trans)
        # The T1w's landmarks where the estimate puts the recording's: each
        # then checked and placed again where it is off.
        self.mri_fids, self.fid_origin, self._fid_first = {}, {}, {}
        self._set_fids(coreg.anatomical_landmarks(self.base, self.head_fids), "estimated")
        self.how = note or ("Estimated from the head shape: a starting point. Check each "
                            "landmark (step 2), place it again where it is off, then refine.")
        self._measure()
        self._record(f"Estimated from {len(points)} head points")

    def _adjusted(self) -> None:
        if self._syncing:
            return
        self.adjust = [s.value() for s in self.adjust_spins]
        self._measure()
        self._record_adjustment()

    def _record_adjustment(self) -> None:
        """A hand adjustment is a placement of its own: the last entry when
        the last entry is one (a drag or a typed number refines it)."""
        if self.base is None:
            return
        words = self._adjust_words()
        if not words:
            return
        what = f"Moved by hand: {words}"
        if self.history and self.history[-1].get("hand") and self.in_use == \
                len(self.history) - 1:
            entry = self.history[-1]
            entry.update(what=what, trans=self.trans.copy(), median=self._median())
            self._history_shown = None
            self._sync()
        else:
            self._record(what, hand=True)

    def _adjust_words(self) -> str:
        moves = [f"{abs(v):.1f} mm {w if v > 0 else o}" for v, w, o in
                 zip(self.adjust[:3], ("right", "front", "up"), ("left", "back", "down"))
                 if abs(v) >= 0.05]
        turns = [f"{w} {v:+.1f}\N{DEGREE SIGN}" for v, w in
                 zip(self.adjust[3:], ("nod", "tilt", "turn")) if abs(v) >= 0.05]
        return ", ".join(moves + turns)

    def _median(self) -> Optional[float]:
        return None if self.fit is None else float(self.fit.median_mm)

    def _record(self, what: str, *, hand: bool = False) -> None:
        """A new placement, in use from now (later ones taken up again are
        dropped: as an undo history is)."""
        if self.trans is None:
            return
        if 0 <= self.in_use < len(self.history) - 1:
            del self.history[self.in_use + 1:]
        self.history.append({"what": what, "trans": self.trans.copy(),
                             "median": self._median(), "hand": hand})
        del self.history[:-12]
        self.in_use = len(self.history) - 1
        self._history_shown = None
        self._sync()

    def use_placement(self, index: int) -> None:
        """Take up placement ``index`` again: it is drawn, measured and
        saved from now."""
        if not 0 <= index < len(self.history):
            return
        self.in_use = index
        self.base = self.history[index]["trans"].copy()
        self.zero_adjustment(measure=False)
        self.how = f"In use again: {self.history[index]['what'].lower()}."
        self._history_shown = None
        self._measure()

    # -- the handles -------------------------------------------------------------

    #: The handles' length: on a landmark, on the head (m).
    LANDMARK_GIZMO_M = 0.03
    HEAD_GIZMO_M = 0.07

    def _sync_gizmo(self) -> None:
        """Handles on what this step moves: the landmark picked (step 2,
        move only), the head (step 4, move and turn about its centre)."""
        if self.view is None:
            return
        from ...viz.gizmo import Gizmo

        step = self.step_bar.current()
        gizmo = None
        if step == "landmarks" and self.selected in self.mri_fids and self.scalp is not None:
            gizmo = Gizmo(self.mri_fids[self.selected].copy(), self.LANDMARK_GIZMO_M, False)
        elif step == "fit" and self.base is not None and self.scalp is not None:
            centre = np.asarray(self.scalp.centre, dtype=float) + \
                np.asarray(self.adjust[:3], dtype=float) / 1000.0
            gizmo = Gizmo(centre, self.HEAD_GIZMO_M, True)
        self.view.set_gizmo(gizmo)

    def _gizmo_dragged(self, kind: str, axis: int, amount: float, done: bool) -> None:
        """A handle dragged: the landmark moved along an axis, or the head
        moved or turned (on top of the placement in use)."""
        from ...viz.gizmo import AXES

        step = self.step_bar.current()
        if step == "landmarks" and self.selected in self.mri_fids:
            if self._drag_start is None:
                self._drag_start = self.mri_fids[self.selected].copy()
            if kind == "move":
                self.mri_fids[self.selected] = self._drag_start + AXES[axis] * amount
                self.fid_origin[self.selected] = "placed"
            if done:
                self._drag_start = None
                self.how = (f"{NAMES[self.selected]} moved: fit to the landmarks, then "
                            "refine (step 4).")
            self._sync()
            return
        if step == "fit" and self.base is not None:
            if self._drag_start is None:
                self._drag_start = list(self.adjust)
            start = self._drag_start
            if kind == "move":
                adjust = list(start)
                adjust[axis] = start[axis] + amount * 1000.0
            else:
                moved, turned = coreg.rigid_turned(start[:3], start[3:], axis, amount)
                adjust = moved + turned
            self.adjust = [float(v) for v in adjust]
            self._syncing = True
            try:
                for spin, value in zip(self.adjust_spins, self.adjust):
                    spin.setValue(value)
            finally:
                self._syncing = False
            self._measure()
            if done:
                self._drag_start = None
                self._record_adjustment()

    def zero_adjustment(self, measure: bool = True) -> None:
        self.adjust = [0.0] * 6
        self._syncing = True
        try:
            for spin in self.adjust_spins:
                spin.setValue(0.0)
        finally:
            self._syncing = False
        if measure:
            self._measure()

    def _measure(self) -> None:
        trans = self.trans
        if self.scalp is not None and trans is not None and len(self.head_points):
            d = coreg.distances(self.scalp, self.head_points, trans)
            out = (np.abs(d) > self._outlier_m()) | ~self.used()
            self.fit = coreg.Fit(trans, d, out)
        else:
            self.fit = None
        self._sync()

    def landmark_gaps(self) -> dict[str, float]:
        """Per landmark, how far the recording's lies from the T1w's (mm)."""
        trans = self.trans
        if trans is None:
            return {}
        return {n: float(np.linalg.norm(coreg.apply(trans, self.head_fids[n])[0]
                                        - self.mri_fids[n]) * 1000.0)
                for n in coreg.FIDUCIALS if n in self.mri_fids and n in self.head_fids}

    # -- saving ----------------------------------------------------------------

    def can_save(self) -> tuple[bool, str]:
        if self.read_only:
            return False, "This folder is open view only: nothing is written into it."
        if self.root is None:
            return False, "The recording is not in a BIDS dataset."
        if self.trans is None or self.t1w is None:
            return False, "Fit first."
        try:
            Path(self.t1w).resolve().relative_to(Path(self.root).resolve())
        except ValueError:
            return False, "The T1w is outside the dataset: its sidecar cannot be written."
        if len(self.save_fids) < 3:
            return False, "The recording states no fiducials to write the landmarks against."
        return True, ("Writes the T1w's landmarks (AnatomicalLandmarkCoordinates) and names "
                      "the T1w in the coordinate system (IntendedFor): one undoable step.")

    def save(self) -> None:
        from ...project.operations import begin_operation

        ok, why = self.can_save()
        if not ok:
            self.status.setText(why)
            return
        plan = coreg.save_plan(self.root, self.recording, self.t1w, self.trans,
                               self.save_fids, self.scalp.affine)
        try:
            with begin_operation(Path(self.root), f"Coregistration of {self.recording.name} "
                                 f"with {self.t1w.name}") as op:
                for path, data in plan:
                    op.write_json(path, data)
        except Exception as exc:  # noqa: BLE001 - said, never swallowed
            log.exception("could not save the coregistration")
            self.status.setText(f"Not saved: {exc}")
            return
        self.saved = True
        self.saved_trans = self.trans.copy()
        self._history_shown = None
        self._sync()
        names = " and ".join(path.name for path, _d in plan)
        self.status.setText(f"Saved in {names}; undo it from the Editor's history.")

    # -- the view and the words -------------------------------------------------

    def _scene(self) -> Optional[Scene3D]:
        if self.scalp is None:
            return None
        mesh = self.scalp.mesh
        names = tuple(n for n in coreg.FIDUCIALS if n in self.mri_fids)
        positions = np.asarray([self.mri_fids[n] for n in names], dtype=float).reshape(-1, 3)
        z = np.zeros((0, 3))
        none = Points(z)
        vertices = mesh.vertices
        centre = (vertices.min(axis=0) + vertices.max(axis=0)) / 2.0
        extent = float(np.max(np.linalg.norm(vertices - centre, axis=1)))
        surface = self.show_mode == "surface" or self.volume is None
        head = mesh if (surface and not self.see_through.isChecked()) else None
        return Scene3D(frame="mri", kind="mri", sensors=Points(z), tiles=Tiles(z, z, z, z),
                       head_points=none, landmarks=Points(positions, names, radius=0.004),
                       coils=none, head=head, centre=centre, extent=extent)

    def point_colours(self) -> np.ndarray:
        """Each head point by its distance to the scalp: close, near, far;
        left out grey."""
        theme = self.ctx.theme
        close = _rgba(theme.token("success", "#3fb950"))
        near = _rgba(theme.token("warning", "#d29922"))
        far = _rgba(theme.token("error", "#f85149"))
        dim = _rgba(theme.dim)
        if self.fit is None:
            return np.tile(dim, (len(self.head_points), 1))
        d = np.abs(self.fit.distances) * 1000.0
        out = np.empty((len(d), 4))
        out[:] = far
        out[d <= NEAR_MM] = near
        out[d <= CLOSE_MM] = close
        out[self.fit.outliers] = dim
        return out

    def _refresh_view(self) -> None:
        if self.view is None:
            return
        scene = self._scene()
        self.view.set_scene(scene)
        if scene is None:
            self.view.set_extra()
            return
        meshes = []
        surface = self.show_mode == "surface" or self.volume is None
        if surface and self.see_through.isChecked():
            meshes.append((self.scalp.mesh, _rgba(self.ctx.theme.plot_foreground, 0.30)))
        volume = None
        if not surface:
            volume = self.brain if self.show_mode == "brain" else self.volume
            if self.show_mode == "brain" and volume is None:
                volume = self.volume                 # the skin while the brain is found
        point = None
        if self.show_mode == "slices" and self.volume is not None:
            from ...viz.compute.coreg import volume_corners

            corners = volume_corners(self.volume, np.eye(4))
            lo, hi = corners.min(axis=0), corners.max(axis=0)
            fractions = np.array([s_.value() for s_ in self.slice_sliders]) / 100.0
            point = lo + fractions * (hi - lo)
        self.view.set_volume(volume, np.eye(4),
                             mode=("skin" if self.show_mode == "brain" and self.brain is None
                                   else self.show_mode) if volume is not None else None,
                             cut=self.cut_plane(), slice_point=point)
        points = []
        trans = self.trans
        if trans is not None:
            if len(self.head_points):
                points.append((Points(coreg.apply(trans, self.head_points), radius=0.0022),
                               self.point_colours()))
            names = [n for n in coreg.FIDUCIALS if n in self.head_fids]
            if names:
                points.append((Points(coreg.apply(trans, [self.head_fids[n] for n in names]),
                                      radius=0.003),
                               _rgba(self.ctx.theme.token("warning", "#d29922"))))
        if self.selected in self.mri_fids and self.step_bar.current() == "landmarks":
            # The landmark being edited, ringed larger in the accent.
            points.append((Points(self.mri_fids[self.selected][None], radius=0.0065),
                           _rgba(self.ctx.theme.accent, 0.45)))
        self.view.set_extra(meshes, points)
        self._sync_gizmo()

    def _paint_overlay(self, p, width: int, height: int) -> None:
        from PyQt6.QtCore import QRectF
        from PyQt6.QtGui import QColor

        p.setFont(fonts.font(fonts.LABEL_PX))
        p.setPen(QColor(*parse_colour(self.ctx.theme.plot_foreground)))
        if self.scalp is None:
            text = self.how if self.t1w is not None else (
                "No T1w found for this participant: choose one (step 1).")
            p.drawText(QRectF(fonts.px(16), 0, width - fonts.px(32), height),
                       int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)
            return
        hint = ""
        if self._placing is not None:
            hint = (f"Click on the skin where the {NAMES[self._placing].lower()} is, or drag "
                    "along it")
        elif self.picking:
            hint = "Click a head point to leave it out; again to take it back"
        elif self.view is not None and self.view.gizmo is not None:
            hint = ("Drag an arrow to move the "
                    + (NAMES[self.selected].lower() if self.step_bar.current() == "landmarks"
                       else "head, a ring to turn it")
                    + "; drag elsewhere to look around")
        if hint:
            p.setPen(QColor(*parse_colour(self.ctx.theme.accent)))
            p.drawText(QRectF(fonts.px(12), fonts.px(8), width - fonts.px(24), fonts.px(24)),
                       int(Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextWordWrap), hint)

    def _sync(self) -> None:
        """Every word and switch from the state."""
        self._syncing = True
        try:
            self._sync_words()
        finally:
            self._syncing = False
        self._refresh_view()

    def is_saved(self) -> bool:
        """Whether the placement in use is the one the dataset holds."""
        trans = self.trans
        return bool(trans is not None and self.saved_trans is not None
                    and np.allclose(trans, self.saved_trans, atol=1e-7))

    def _sync_history(self) -> None:
        """The placements card (rebuilt only when it changed) and the in-use
        and saved words under the verdict."""
        from ..widgets.primitives import Chip

        saved = self.is_saved()
        current = self.history[self.in_use] if 0 <= self.in_use < len(self.history) else None
        if self.base is None:
            self.in_use_text.setText("Nothing placed yet.")
        elif current is not None:
            hand = any(self.adjust) and not current.get("hand")
            self.in_use_text.setText(
                f"In use: {current['what'].lower()}" + (", moved by hand" if hand else "")
                + (". The dataset holds it." if saved else ". Not saved yet: Save writes it."))
        self.saved_chip.setText("saved" if saved else "not saved")
        self.saved_chip.set_kind("success" if saved else "default")
        key = (len(self.history), self.in_use,
               tuple(e["what"] for e in self.history),
               tuple(None if e["median"] is None else round(e["median"], 1)
                     for e in self.history),
               None if self.saved_trans is None else tuple(self.saved_trans.round(7).ravel()))
        if key == self._history_shown:
            return
        self._history_shown = key
        while self.history_box.count():
            item = self.history_box.takeAt(0)
            w = item.widget()
            if w is not None:
                # Hidden at once: deleted later, it would be drawn under the
                # new rows until then.
                w.hide()
                w.deleteLater()
        if not self.history:
            self.history_box.addWidget(_small("None yet: fit, estimate, or open a T1w whose "
                                              "sidecar records landmarks."))
            return
        for i, entry in enumerate(self.history):
            row = QWidget()
            lay = QHBoxLayout(row)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(fonts.px(6))
            text = entry["what"]
            if entry["median"] is not None:
                text += f" (median {entry['median']:.1f} mm)"
            label = QLabel(f"{i + 1}. {text}")
            label.setWordWrap(True)
            label.setObjectName("dlg-hint" if i != self.in_use else "")
            lay.addWidget(label, 1)
            if self.saved_trans is not None and np.allclose(entry["trans"], self.saved_trans,
                                                            atol=1e-7):
                lay.addWidget(Chip("saved", "success"))
            if i == self.in_use:
                lay.addWidget(Chip("in use", "accent"))
            else:
                use = QPushButton("Use")
                use.setObjectName("tb-btn")
                use.setToolTip("Take this placement up again: drawn, measured and saved from "
                               "now")
                use.clicked.connect(lambda _c=False, k=i: self.use_placement(k))
                lay.addWidget(use)
            self.history_box.addWidget(row)

    def _sync_words(self) -> None:
        ready = self.scalp is not None
        theme = self.ctx.theme
        # Step 1.
        if self.t1w is None:
            self.t1_label.setText("No T1w found in the participant's anat folder.")
            self.t1_facts.setText("Choose one: any T1-weighted image of this participant.")
        else:
            self.t1_label.setText(f"<b>{self.t1w.name}</b>")
            facts = [f"Found from {self.t1w_found}."]
            if ready:
                facts.append(f"Scalp: {len(self.scalp.mesh.vertices):,} points, head above "
                             f"intensity {self.scalp.threshold:.4g}.")
            if self.space_trans is not None:
                facts.append("It is in the recording's coordinate system: placed as recorded.")
            self.t1_facts.setText(" ".join(facts))
        marks = (f"Landmarks: {self.head_fids_from}." if self.head_fids
                 else "Landmarks: none stated by the recording or the dataset.")
        points = (f"Head points: {self.head_points_from}." if len(self.head_points)
                  else "Head points: none digitised.")
        self.recording_facts.setText(f"{marks} {points}")
        # Step 2.
        gaps = self.landmark_gaps()
        for name in coreg.FIDUCIALS:
            self.fid_buttons[name].setChecked(name == self.selected)
            self.fid_buttons[name].setEnabled(ready)
            if name in self.mri_fids:
                x, y, z = (self.mri_fids[name] * 1000.0).round(1)
                self.fid_where[name].setText(f"{NAMES[name]}: {x:+.1f}, {y:+.1f}, {z:+.1f} mm")
            else:
                self.fid_where[name].setText(f"{NAMES[name]}: not placed")
            origin = ORIGINS.get(self.fid_origin.get(name, ""), "")
            gap = gaps.get(name)
            extra = f"; {gap:.1f} mm from the recording's after the fit" if gap is not None \
                else ""
            self.fid_origin_labels[name].setText(origin[:1].upper() + origin[1:] + extra)
        self.edit_title.setText(f"Editing the {NAMES[self.selected].lower()}")
        have = self.selected in self.mri_fids
        for spin, value in zip(self.fid_spins, (self.mri_fids[self.selected] * 1000.0
                                                if have else np.zeros(3))):
            spin.setEnabled(have)
            spin.setValue(float(value))
        self.place_button.setEnabled(ready and self.view is not None)
        first = self._fid_first.get(self.selected)
        self.revert_button.setEnabled(bool(have and first is not None and not np.allclose(
            first[0], self.mri_fids[self.selected])))
        self.revert_button.setText(f"Back to {BACK_TO.get(first[1], 'where it was')}"
                                   if first is not None else "Back to where it came from")
        self.revert_button.setToolTip(
            f"The {NAMES[self.selected].lower()} back to "
            f"{ORIGINS.get(first[1], 'where it was')}" if first is not None else "")
        self.recording_marks.setText(
            f"The recording's landmarks ({self.head_fids_from or 'none'}) are drawn amber "
            "where the fit puts them; the T1w's in the accent, named." if self.head_fids else
            "The recording states no landmarks: the fit uses the head points alone.")
        # Step 3.
        n = len(self.head_points)
        used = self.used()
        on_face = coreg.face_points(self.head_points, self.head_fids) if n \
            else np.zeros(0, dtype=bool)
        if n:
            fitted = int((~self.fit.outliers).sum()) if self.fit is not None \
                else int(used.sum())
            parts = [f"{fitted} used"]
            far = int((self.fit.outliers & used).sum()) if self.fit is not None else 0
            if far:
                parts.append(f"{far} too far")
            if self.face_check.isChecked():
                parts.append(f"{int(on_face.sum())} on the face")
            if self.excluded:
                parts.append(f"{len(self.excluded)} picked")
            self.points_count.setText(f"<b>{n} head points</b> ({self.head_points_from}): "
                                      + ", ".join(parts) + ".")
            self.face_check.setText(f"Leave out the {int(on_face.sum())} points on the face")
        else:
            self.points_count.setText("The recording has no digitised head points.")
        for w in (self.far_check, self.outlier, self.face_check):
            w.setEnabled(bool(n) and ready)
        self.pick_button.setEnabled(bool(n) and ready and self.view is not None)
        self.restore_points.setEnabled(bool(n) and (bool(self.excluded)
                                                    or self.face_check.isChecked()))
        accent = theme.accent
        amber = theme.token("warning", "#d29922")
        green = theme.token("success", "#3fb950")
        red = theme.token("error", "#f85149")
        dim = theme.dim
        self.points_legend.setText(
            f'<span style="color:{green}">●</span> within {CLOSE_MM:g} mm of the scalp, '
            f'<span style="color:{amber}">●</span> within {NEAR_MM:g} mm, '
            f'<span style="color:{red}">●</span> further, '
            f'<span style="color:{dim}">●</span> left out. '
            f'<span style="color:{accent}">●</span> the T1w\'s landmarks, '
            f'<span style="color:{amber}">●</span> the recording\'s.')
        # Step 4.
        has_points = bool(n) and bool(used.any())
        self.fit_fids_button.setEnabled(ready and len(self.mri_fids) == 3
                                        and len(self.head_fids) == 3)
        self.refine_button.setEnabled(ready and has_points)
        self.estimate_button.setEnabled(ready and has_points)
        for spin in self.adjust_spins:
            spin.setEnabled(self.base is not None)
        # The display.
        self.slice_row.setVisible(self.show_mode == "slices")
        self.cut_combo.setEnabled(self.show_mode in ("skin", "brain"))
        self.see_through.setVisible(self.show_mode == "surface")
        self.mode_switch.setEnabled(ready and self.view is not None)
        for b in self.look_buttons:
            b.setEnabled(self.view is not None)
        # How well it fits.
        self._sync_history()
        level, words = coreg.verdict(self.fit, gaps)
        text, kind = {"good": ("good", "success"), "fair": ("worth a look", "warn"),
                      "poor": ("poor", "err"), "": ("not fitted", "default")}[level]
        self.verdict_chip.setText(text)
        self.verdict_chip.set_kind(kind)
        self.verdict_text.setText(words)
        if self.fit is not None:
            self.stats["median"].number.setText(f"{self.fit.median_mm:.1f}")
            self.stats["mean"].number.setText(f"{self.fit.mean_mm:.1f}")
            self.stats["max"].number.setText(f"{self.fit.max_mm:.1f}")
            self.stats["out"].number.setText(f"{int(self.fit.outliers.sum())}")
        else:
            for widget in self.stats.values():
                widget.number.setText("-")
        note = [self.how] if self.how else []
        if any(self.adjust):
            note.append("Adjusted by hand on top of the fit.")
        self.result_note.setText(" ".join(note))
        ok, why = self.can_save()
        self.save_button.setEnabled(ok)
        self.save_button.setToolTip(why)
        if not self.saved:
            self.status.setText("" if ok else why)


__all__ = ["CLOSE_MM", "CoregDialog", "NAMES", "NEAR_MM", "read_brain", "read_scalp"]
