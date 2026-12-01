"""Coregistration of a MEG or EEG recording with the participant's T1w (round
2 of the sensor maps, request 11), over Qt-free ``viz/compute/coreg.py``.

The dialog wears the house frame (``dialog_chrome``: a header, cards, a
footer with the decision). Left, a 3-D view in the T1w's scanner space: the
scalp (solid, or seen through), the T1w's fiducials (accent, named), the
digitised fiducials and head points carried in by the current transform, each
head point coloured by its distance to the scalp. Right, what to do in order:

1. **The T1w** (found from the recording's coordinate system or the subject's
   ``anat`` folder; another can be chosen). Its scalp is read on the job
   runner's thread (0.3 s for a 1 mm scan).
2. **Fiducials on the T1w**: from its sidecar when they are recorded, else
   estimated from the head shape; each placed again by picking it and
   clicking on the scalp.
3. **Fit**: to the fiducials, refined with the head shape (ICP, the nasion
   weighted), or estimated from the head shape alone.
4. **The result** in millimetres, and **Save to the dataset**: the T1w's
   landmarks and the coordinate system's ``IntendedFor``, one undoable
   operation (never in a view-only folder).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
from PyQt6.QtCore import QLocale, Qt
from PyQt6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
    QFileDialog, QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout,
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


def read_brain(path: Path, threshold: float) -> "coreg.Volume":
    """Worker side: the T1w inside its brain, found by brainchop's mindgrab
    (in a subprocess, as the quality check runs it). Raises when the tool
    cannot run here (no niimath, no brainchop, Python 3.14)."""
    from ...qc import tools

    why = tools.unavailable_reason()
    if why:
        raise RuntimeError(f"the brain cannot be found here: {why}")
    data, affine = coreg.read_image(path)
    masks = tools.run_models(Path(path), data.shape, affine, [tools.BRAIN_MODEL])
    return coreg.prepare_volume(data, affine, threshold, brain=masks[tools.BRAIN_MODEL])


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
        self.head_fids = {k: np.asarray(v, dtype=float) for k, v in geometry.landmarks.items()}
        self.coils = np.asarray(geometry.head_coils, dtype=float).reshape(-1, 3)
        self.t1w, how, trans = coreg.recorded_placement(self.recording, self.root, src.raw.info)
        #: The head frame to the T1w when the T1w is already in the
        #: recording's coordinate system (``space-CTF``), else None.
        self.space_trans: Optional[np.ndarray] = trans if how == "space" else None
        self.scalp: Optional[coreg.Scalp] = None
        self.mri_fids: dict = {}
        self.trans: Optional[np.ndarray] = None
        self.fit: Optional[coreg.Fit] = None
        self.how = ""
        self._generation = 0
        self._placing: Optional[str] = None
        self.saved = False
        #: The T1w as a volume (its skin drawn, picked), and its brain once
        #: found.
        self.volume: Optional[coreg.Volume] = None
        self.brain: Optional[coreg.Volume] = None
        self.show_mode = "skin"
        self.cut = "none"

        self.setWindowTitle("Coregistration with the T1w")
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        outer.addWidget(dialog_chrome.build_header(
            "Coregistration with the T1w",
            f"Where the head of <b>{self.recording.name}</b> sits in the participant's T1w: "
            "the digitised fiducials and head points fitted to the scalp."))
        from ..widgets.splitter import Splitter

        split = Splitter(Qt.Orientation.Horizontal)
        split.setChildrenCollapsible(False)
        # The 3-D view now, before the window is shown (GUI_LOOK_AND_FEEL
        # 4.22), where a GPU can draw it; without one the fit still works
        # (from recorded fiducials, the head shape), only placing by a click
        # does not.
        from .canvases.render import gpu_available

        self.view = None
        if gpu_available():
            from .meeg3d import MeegView3D

            self.view = MeegView3D(self.ctx)
            self.view.set_show(sensors=False, helmet=False, head_points=False, coils=False,
                               cube=True, names=False)
            self.view.surface_clicked.connect(self._placed)
            self.view.overlay = self._paint_overlay
            self.view.setMinimumSize(fonts.px(360), fonts.px(360))
            split.addWidget(self.view)
        else:
            note = dialog_chrome.hint("The 3-D view needs OpenGL 3.3, which this computer "
                                      "does not offer. The fit works without it; fiducials "
                                      "are placed by clicking on the scalp in the view.")
            note.setAlignment(Qt.AlignmentFlag.AlignCenter)
            note.setMinimumWidth(fonts.px(300))
            split.addWidget(note)
        scroll, body = dialog_chrome.scrollable_body()
        scroll.setMinimumWidth(fonts.px(320))
        # Everything in the column wraps: it never scrolls sideways.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._build_controls(body)
        split.addWidget(scroll)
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
        self.resize(fonts.px(1080), fonts.px(720))
        self.ctx.jobs.done.connect(self._on_job_done)
        self.ctx.jobs.failed.connect(self._on_job_failed)
        self._sync()
        if self.t1w is not None:
            self.load(self.t1w)

    # -- controls ------------------------------------------------------------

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
        return box

    def _build_controls(self, body: QVBoxLayout) -> None:
        # 1. The T1w.
        frame, lay = dialog_chrome.card("T1w image")
        self.t1_label = dialog_chrome.hint("")
        lay.addWidget(self.t1_label)
        row = QHBoxLayout()
        self.choose_button = QPushButton("Choose another T1w...")
        self.choose_button.setObjectName("tb-btn")
        self.choose_button.setToolTip("Any T1-weighted NIfTI or MGZ image of this participant")
        self.choose_button.clicked.connect(self.choose)
        row.addWidget(self.choose_button)
        row.addStretch(1)
        lay.addLayout(row)
        body.addWidget(frame)
        # 2. Fiducials.
        frame, lay = dialog_chrome.card("Fiducials on the T1w")
        lay.addWidget(dialog_chrome.hint(
            "Pick a fiducial, then click where it is on the scalp; drag turns the head, "
            "the wheel zooms."))
        grid = QGridLayout()
        grid.setHorizontalSpacing(fonts.px(10))
        self.place_group = QButtonGroup(self)
        self.place_group.setExclusive(False)
        self.fid_labels: dict[str, QLabel] = {}
        self.place_buttons: dict[str, QPushButton] = {}
        for row_i, name in enumerate(coreg.FIDUCIALS):
            title = QLabel(f"{name}")
            title.setObjectName("dlg-section-title")
            title.setToolTip(NAMES[name])
            where = QLabel("not placed")
            where.setObjectName("dlg-hint")
            button = QPushButton("Place")
            button.setObjectName("tb-btn")
            button.setCheckable(True)
            button.setToolTip(f"Click on the scalp where the {NAMES[name].lower()} is")
            button.toggled.connect(lambda on, n=name: self._place(n, on))
            grid.addWidget(title, row_i, 0)
            grid.addWidget(where, row_i, 1)
            grid.addWidget(button, row_i, 2)
            self.fid_labels[name] = where
            self.place_buttons[name] = button
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        self.legend = dialog_chrome.hint("")
        lay.addWidget(self.legend)
        body.addWidget(frame)
        # 3. Fit.
        frame, lay = dialog_chrome.card("Fit")
        self.fit_fids_button = QPushButton("Fit to the fiducials")
        self.fit_fids_button.setObjectName("tb-btn")
        self.fit_fids_button.setToolTip("The rigid transform putting the digitised fiducials "
                                        "on the T1w's (least squares, the nasion weighted)")
        self.fit_fids_button.clicked.connect(self.fit_fiducials)
        self.refine_button = QPushButton("Refine with the head shape")
        self.refine_button.setObjectName("tb-btn-primary")
        self.refine_button.setToolTip("Move the digitised head points onto the scalp (ICP, "
                                      "point to plane), the fiducial pairs pulled together "
                                      "with their weights")
        self.refine_button.clicked.connect(self.refine)
        self.estimate_button = QPushButton("Estimate from the head shape")
        self.estimate_button.setObjectName("tb-btn")
        self.estimate_button.setToolTip("Start over from the head shape alone (no T1w "
                                        "fiducials): a starting point; check the fiducials "
                                        "after it")
        self.estimate_button.clicked.connect(self.estimate)
        for b in (self.fit_fids_button, self.refine_button, self.estimate_button):
            lay.addWidget(b)
        options = QGridLayout()
        self.nas_weight = self._spin(coreg.FIDUCIAL_WEIGHTS["NAS"], 0.0, 50.0, 1.0, "",
                                     "How many head points' worth the nasion pair pulls "
                                     "(MNE's default 10; the preauricular points 1 each)")
        self.outlier = self._spin(coreg.OUTLIER_DISTANCE * 1000, 2.0, 30.0, 1.0, " mm",
                                  "Head points further than this from the scalp are left out "
                                  "of the fit (a digitiser slip, a nose a defaced T1w lacks)")
        for r, (text, box) in enumerate((("Nasion weight", self.nas_weight),
                                         ("Leave out points beyond", self.outlier))):
            label = QLabel(text)
            label.setObjectName("sidecar-footer-summary")
            label.setToolTip(box.toolTip())
            options.addWidget(label, r, 0)
            options.addWidget(box, r, 1)
        options.setColumnStretch(0, 1)
        lay.addLayout(options)
        body.addWidget(frame)
        # 4. The result.
        frame, lay = dialog_chrome.card("Head points to the scalp")
        # Two by two: four in a row were wider than the column.
        stats = QGridLayout()
        stats.setHorizontalSpacing(fonts.px(18))
        self.stats = {key: dialog_chrome.stat(text, "-") for key, text in
                      (("median", "median, mm"), ("mean", "mean, mm"),
                       ("max", "largest, mm"), ("out", "left out"))}
        for k, widget in enumerate(self.stats.values()):
            stats.addWidget(widget, k // 2, k % 2)
        stats.setColumnStretch(2, 1)
        lay.addLayout(stats)
        self.result_note = dialog_chrome.hint("")
        lay.addWidget(self.result_note)
        body.addWidget(frame)
        # 5. Display.
        frame, lay = dialog_chrome.card("Display")
        from ..widgets.primitives import Segmented

        self.mode_switch = Segmented([
            ("skin", "Skin", "The T1w's own skin, ray cast: the true face and ears"),
            ("brain", "Brain", "The T1w inside its brain, found by brainchop's mindgrab"),
            ("slices", "Slices", "Three planes through the T1w, moved with the sliders"),
            ("surface", "Fitted", "The smoothed surface the fit measures distances to")])
        self.mode_switch.changed.connect(self._mode_chosen)
        lay.addWidget(self.mode_switch)
        cut_row = QHBoxLayout()
        cut_label = QLabel("Cut away")
        cut_label.setObjectName("sidecar-footer-summary")
        cut_row.addWidget(cut_label)
        self.cut_combo = QComboBox()
        for key, text in (("none", "Nothing"), ("left", "The left half"),
                          ("right", "The right half"), ("front", "The front half"),
                          ("top", "The top half")):
            self.cut_combo.addItem(text, key)
        self.cut_combo.setToolTip("Cut the head open: the cut face shows the anatomy on it")
        self.cut_combo.activated.connect(lambda _i: self._cut_chosen())
        cut_row.addWidget(self.cut_combo, 1)
        lay.addLayout(cut_row)
        self.slice_sliders = []
        grid = QGridLayout()
        from .controls import NumberControl

        for r, axis in enumerate(("Left to right", "Back to front", "Bottom to top")):
            slider = NumberControl(0.0, 100.0, step=1.0, unit="%", default=50.0, decimals=0)
            slider.setToolTip(f"Where the slice across {axis.lower()} cuts the head")
            slider.value_changed.connect(lambda _v: self._refresh_view())
            label = QLabel(axis)
            label.setObjectName("sidecar-footer-summary")
            grid.addWidget(label, r, 0)
            grid.addWidget(slider, r, 1)
            self.slice_sliders.append((label, slider))
        lay.addLayout(grid)
        self.see_through = QCheckBox("See through the scalp")
        self.see_through.setToolTip("The fitted surface as glass: head points inside it show")
        self.see_through.toggled.connect(lambda _on: self._refresh_view())
        self.see_through.setEnabled(self.view is not None)
        lay.addWidget(self.see_through)
        looks = QHBoxLayout()
        for key, text in (("front", "Front"), ("left", "Left"), ("right", "Right"),
                          ("top", "Top")):
            b = QPushButton(text)
            b.setObjectName("tb-btn")
            b.clicked.connect(lambda _c=False, k=key: self.view and self.view.view_preset(k))
            b.setEnabled(self.view is not None)
            looks.addWidget(b)
        looks.addStretch(1)
        lay.addLayout(looks)
        body.addWidget(frame)
        body.addStretch(1)

    # -- loading -------------------------------------------------------------

    def choose(self) -> None:
        start = str(self.t1w.parent if self.t1w else (self.root or self.recording.parent))
        path, _ = QFileDialog.getOpenFileName(self, "Choose a T1w", start,
                                              "Images (*.nii *.nii.gz *.mgz)")
        if path:
            import json

            self.t1w = Path(path)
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
        if len(recorded) == 3 and len(self.head_fids) == 3:
            self.mri_fids = dict(recorded)
            self.trans = coreg.fit_fiducials(self.head_fids, self.mri_fids,
                                             {n: 1.0 for n in coreg.FIDUCIALS})
            self.how = "From the fiducials recorded in the T1w's sidecar."
        elif self.space_trans is not None and len(self.head_fids) == 3:
            # The T1w is in the recording's own frame: its fiducials are
            # where the recording's are, carried into it.
            self.trans = self.space_trans
            self.mri_fids = {n: coreg.apply(self.trans, self.head_fids[n][None])[0]
                             for n in coreg.FIDUCIALS}
            space = parse_entities(self.t1w.name).get("space", "")
            self.how = (f"The T1w is in the recording's coordinate system (space-{space}): "
                        "placed as recorded.")
        else:
            self.estimate(note=(
                "Estimated from the head shape (the T1w's sidecar records no fiducials): "
                "check each fiducial, place it again where it is off, then refine."))
            return
        self._measure()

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
                                self.scalp.threshold)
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

    # -- fiducials -----------------------------------------------------------

    def _place(self, name: str, on: bool) -> None:
        if on:
            for other, button in self.place_buttons.items():
                if other != name and button.isChecked():
                    button.blockSignals(True)
                    button.setChecked(False)
                    button.blockSignals(False)
            self._placing = name
        elif self._placing == name:
            self._placing = None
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
        self.place_buttons[name].setChecked(False)
        self.how = f"{NAMES[name]} placed: fit to the fiducials, then refine."
        self._sync()

    # -- fitting ---------------------------------------------------------------

    def _weights(self) -> dict:
        return {"NAS": float(self.nas_weight.value()), "LPA": 1.0, "RPA": 1.0}

    def fit_fiducials(self) -> None:
        trans = coreg.fit_fiducials(self.head_fids, self.mri_fids, self._weights())
        if trans is None:
            self.how = "Place all three fiducials on the T1w first."
            self._sync()
            return
        self.trans = trans
        self.how = "Fitted to the fiducials."
        self._measure()

    def refine(self) -> None:
        if self.scalp is None or not len(self.head_points):
            return
        start = self.trans
        if start is None:
            start = coreg.fit_fiducials(self.head_fids, self.mri_fids, self._weights())
        if start is None:
            self.estimate()
            return
        pairs = (self.head_fids, self.mri_fids) if len(self.mri_fids) == 3 else None
        fit = coreg.icp(self.scalp, self.head_points, start, fiducials=pairs,
                        weights=self._weights(), outlier=self.outlier.value() / 1000.0)
        self.trans = fit.trans
        self.how = (f"Refined with {len(self.head_points)} head points"
                    + (" and the fiducials." if pairs else "."))
        self._measure()

    def estimate(self, note: str = "") -> None:
        if self.scalp is None or not len(self.head_points):
            return
        fit = coreg.estimate(self.scalp, self.head_points, self.head_fids)
        self.trans = fit.trans
        # The T1w's fiducials where the estimate puts the digitised ones:
        # each then checked and placed again where it is off.
        self.mri_fids = coreg.anatomical_landmarks(self.trans, self.head_fids)
        self.how = note or ("Estimated from the head shape: a starting point. Check each "
                            "fiducial, place it again where it is off, then refine.")
        self._measure()

    def _measure(self) -> None:
        if self.scalp is not None and self.trans is not None and len(self.head_points):
            d = coreg.distances(self.scalp, self.head_points, self.trans)
            out = np.abs(d) > self.outlier.value() / 1000.0
            self.fit = coreg.Fit(self.trans, d, out)
        else:
            self.fit = None
        self._sync()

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
        if len(self.head_fids) < 3:
            return False, "The recording has no digitised fiducials."
        return True, ("Writes the T1w's landmarks (AnatomicalLandmarkCoordinates) and names "
                      "the T1w in the coordinate system (IntendedFor): one undoable step.")

    def save(self) -> None:
        from ...project.operations import begin_operation

        ok, why = self.can_save()
        if not ok:
            self.status.setText(why)
            return
        plan = coreg.save_plan(self.root, self.recording, self.t1w, self.trans,
                               self.head_fids, self.scalp.affine)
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
        left out points dim."""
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
        # The T1w itself: its skin, its brain, or three slices.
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
            fractions = np.array([s_.value() for _l, s_ in self.slice_sliders]) / 100.0
            point = lo + fractions * (hi - lo)
        self.view.set_volume(volume, np.eye(4),
                             mode=("skin" if self.show_mode == "brain" and self.brain is None
                                   else self.show_mode) if volume is not None else None,
                             cut=self.cut_plane(), slice_point=point)
        points = []
        if self.trans is not None:
            if len(self.head_points):
                points.append((Points(coreg.apply(self.trans, self.head_points), radius=0.0022),
                               self.point_colours()))
            names = [n for n in coreg.FIDUCIALS if n in self.head_fids]
            if names:
                points.append((Points(coreg.apply(self.trans, [self.head_fids[n] for n in names]),
                                      radius=0.003),
                               _rgba(self.ctx.theme.token("warning", "#d29922"))))
        self.view.set_extra(meshes, points)

    def _paint_overlay(self, p, width: int, height: int) -> None:
        from PyQt6.QtCore import QRectF
        from PyQt6.QtGui import QColor

        if self.scalp is not None:
            return
        p.setFont(fonts.font(fonts.LABEL_PX))
        p.setPen(QColor(*parse_colour(self.ctx.theme.plot_foreground)))
        text = self.how if self.t1w is not None else (
            "No T1w found for this participant: choose one.")
        p.drawText(QRectF(fonts.px(16), 0, width - fonts.px(32), height),
                   int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap), text)

    def _sync(self) -> None:
        """Every word and switch from the state."""
        if self.t1w is None:
            self.t1_label.setText("No T1w found in the participant's anat folder.")
        else:
            detail = ""
            if self.scalp is not None:
                detail = (f"<br>Scalp: {len(self.scalp.mesh.vertices):,} points, head above "
                          f"intensity {self.scalp.threshold:.4g}.")
            self.t1_label.setText(f"<b>{self.t1w.name}</b>{detail}")
        for name in coreg.FIDUCIALS:
            if name in self.mri_fids:
                x, y, z = (self.mri_fids[name] * 1000.0).round(1)
                self.fid_labels[name].setText(f"{x:+.1f}, {y:+.1f}, {z:+.1f} mm")
            else:
                self.fid_labels[name].setText("not placed")
            self.place_buttons[name].setEnabled(self.scalp is not None and self.view is not None)
        accent = self.ctx.theme.accent
        amber = self.ctx.theme.token("warning", "#d29922")
        self.legend.setText(
            f'<span style="color:{accent}">●</span> the T1w\'s fiducials, '
            f'<span style="color:{amber}">●</span> the digitised ones after the fit. Head '
            f"points within {CLOSE_MM:g} mm of the scalp green, within {NEAR_MM:g} mm amber, "
            "further red, left out grey.")
        ready = self.scalp is not None
        has_points = bool(len(self.head_points))
        slices = self.show_mode == "slices"
        for label, slider in self.slice_sliders:
            label.setVisible(slices)
            slider.setVisible(slices)
        self.cut_combo.setEnabled(self.show_mode in ("skin", "brain"))
        self.see_through.setVisible(self.show_mode == "surface")
        self.mode_switch.setEnabled(ready and self.view is not None)
        self.fit_fids_button.setEnabled(ready and len(self.mri_fids) == 3)
        self.refine_button.setEnabled(ready and has_points)
        self.estimate_button.setEnabled(ready and has_points)
        if self.fit is not None:
            self.stats["median"].number.setText(f"{self.fit.median_mm:.1f}")
            self.stats["mean"].number.setText(f"{self.fit.mean_mm:.1f}")
            self.stats["max"].number.setText(f"{self.fit.max_mm:.1f}")
            self.stats["out"].number.setText(f"{int(self.fit.outliers.sum())}")
        else:
            for widget in self.stats.values():
                widget.number.setText("-")
        parts = [self.how] if self.how else []
        if self.trans is not None and len(self.mri_fids):
            gaps = []
            for name in coreg.FIDUCIALS:
                if name in self.mri_fids and name in self.head_fids:
                    gap = np.linalg.norm(coreg.apply(self.trans, self.head_fids[name])[0]
                                         - self.mri_fids[name]) * 1000.0
                    gaps.append(f"{name} {gap:.1f} mm")
            if gaps:
                parts.append("Digitised to T1w fiducials: " + ", ".join(gaps) + ".")
        if not has_points:
            parts.append("The recording has no digitised head points: only the fiducials "
                         "can be fitted.")
        self.result_note.setText(" ".join(parts))
        ok, why = self.can_save()
        self.save_button.setEnabled(ok)
        self.save_button.setToolTip(why)
        if not self.saved:
            self.status.setText("" if ok else why)
        if self._placing is not None:
            self.status.setText(f"Click on the scalp where the {NAMES[self._placing].lower()} "
                                "is.")
        self._refresh_view()


__all__ = ["CoregDialog", "read_scalp"]
