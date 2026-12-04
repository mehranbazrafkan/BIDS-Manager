"""The Settings dialog: every knob the GUI uses, one page each.

Reads / writes :class:`bidsmgr.gui.app_settings.AppSettings` via
``QSettings`` and the viewer settings (``SettingsHub``). All changes are
applied on **Save** (no live binding) so the user can experiment with
values and cancel without commit.

The pages are listed down the left (``#settings-nav``), each with its
title and a line saying what it is for; a narrow dialog shows the list as
icons only. Every page scrolls on its own and its form rows wrap, so the
dialog shrinks from the sides without cutting anything off. The Convert
page lays the post-convert chain out as an indented hierarchy (parent step
+ its sub-options), and "Restore defaults" resets every widget to the
:class:`AppSettings` field defaults.
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from typing import Optional

from PyQt6.QtCore import QSize, Qt, QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QAbstractScrollArea,
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import agent_installer
from .. import agent_service
from .. import schema
from ..ai_chat_log import logs_dir
from ..classifier import sequence_dict
from ..deface import engines as deface_engines
from ..deface import run as deface_run
from ..classifier import user_rules
from ..util.system_info import SystemInfo, get_system_info
from .ai_install_panel import AiInstallPanel
from .app_settings import AI_DEVICE_MAPS, AppSettings
from .metadata_help import schema_summary
from .typefaces import code


class _ScrollSafeComboBox(QComboBox):
    """A dropdown that does not change value when the page is scrolled.

    Settings is a long form, and the wheel is how a user moves down it.
    QComboBox otherwise treats a wheel event over the closed control as a
    value change, so merely passing over a dropdown while scrolling picks
    a different model or device. Once the popup is open the wheel belongs
    to the list again.

    Used by the AI Agent page only; the other tabs keep their existing
    behaviour.
    """

    def _scroll_area(self):
        """The enclosing scrolling page, if this dropdown sits in one."""
        parent = self.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                return parent
            parent = parent.parentWidget()
        return None

    def wheelEvent(self, event):
        if self.view().isVisible():
            super().wheelEvent(event)
            return

        area = self._scroll_area()
        if area is None:
            event.ignore()
            return

        # Forward the wheel to the page ourselves instead of relying on
        # Qt's ignored-event propagation. That keeps the page scrolling
        # even when the closed combo has keyboard focus, and ``accept``
        # prevents a second scroll from the propagated event.
        bar = area.verticalScrollBar()
        pixel = event.pixelDelta().y()
        if pixel:
            bar.setValue(bar.value() - pixel)
        else:
            angle = event.angleDelta().y()
            if angle:
                lines = QApplication.wheelScrollLines()
                if lines < 0:
                    lines = 3
                if lines:
                    bar.setValue(
                        bar.value()
                        - round(angle / 120.0 * lines * bar.singleStep())
                    )
        event.accept()


def _installed_prompt_constant(name: str) -> str:
    """Read one built-in prompt constant from the installed agent source.

    The Settings page shows the built-in wording rather than an empty box,
    but it must not keep a second copy of that wording: a stale copy would
    survive an agent update and quietly become the prompt. The installed
    module is read without executing it, so this stays a plain source read.
    """
    path = agent_installer.install_dir() / "system_prompt.py"
    try:
        source = path.read_text(encoding="utf-8")
        module = ast.parse(source, filename=str(path))
    except (OSError, SyntaxError, ValueError):
        return ""
    for node in module.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
            value = node.value
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
            value = node.value
        else:
            continue
        if value is None:
            continue
        if not any(
            isinstance(target, ast.Name) and target.id == name
            for target in targets
        ):
            continue
        try:
            text = ast.literal_eval(value)
        except (TypeError, ValueError, SyntaxError):
            return ""
        return text.strip() if isinstance(text, str) else ""
    return ""


def _installed_system_prompt() -> str:
    """The built-in answer-writing prompt shipped with the installed agent."""
    return _installed_prompt_constant("BIDS_SYSTEM_PROMPT")


def _installed_summarization_prompt() -> str:
    """The built-in Stage A prompt shipped with the installed agent."""
    return _installed_prompt_constant("BIDS_SUMMARIZATION_PROMPT")


def _indented(child: QWidget, *, indent: int = 22) -> QWidget:
    """Wrap ``child`` in a left-indented container so it reads as a
    sub-option nested under the checkbox above it (the post-convert
    hierarchy tree)."""
    box = QWidget()
    lay = QHBoxLayout(box)
    lay.setContentsMargins(indent, 0, 0, 0)
    lay.setSpacing(6)
    lay.addWidget(child)
    lay.addStretch(1)
    return box


def _bind_children(parent_cb: QCheckBox, *children: QWidget) -> None:
    """Enable ``children`` only while ``parent_cb`` is checked, and sync
    immediately so the initial state is correct."""
    def _sync(checked: bool) -> None:
        for c in children:
            c.setEnabled(checked)
    parent_cb.toggled.connect(_sync)
    _sync(parent_cb.isChecked())


# Human wording for the agent's constrained vocabularies. The combo's data
# role always carries the machine value; only the text is friendly, and
# app_settings is what decides which values are legal at all.
_DEVICE_LABELS = {
    "auto": "Automatic (let PyTorch decide)",
    "cpu": "CPU only",
    "cuda": "NVIDIA GPU (CUDA)",
    "mps": "Apple GPU (MPS)",
}

#: Flags appended to a model's name in the Model dropdown. The icon goes
#: at the end of the row: a leading glyph reads as part of the repo id,
#: and the name is what the row is for. ``✔`` is downloaded and ready to
#: use offline; ``⬇`` is a download that was started and not finished.
_MODEL_READY_MARK = "  ✔"
_MODEL_PARTIAL_MARK = "  ⬇"


def _human_bytes(n: int) -> str:
    """Bytes as a person reads them: KB, MB, GB."""
    value = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} {unit}"
            return f"{value:.1f} {unit}"
        value /= 1024.0
    return f"{n} B"


class SettingsDialog(QDialog):
    """Settings, one page per subject, listed down the left.

    Theme + post-convert chain live under their natural homes. The
    inspector column visibility is NOT here: it's controlled via the
    table header's right-click menu, and that menu writes through to
    the same QSettings namespace.
    """

    #: Narrower than this (at font scale 1.0), the page list shows icons only.
    COMPACT_BELOW_PX = 640

    def __init__(self, settings: AppSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("BIDS Manager settings")
        self.setObjectName("settings-dialog")
        self._settings = settings
        # Detected once: the worker-count spinboxes are capped at the host's
        # logical thread count so the user can never ask for more workers
        # than the machine has threads.
        self._sys: SystemInfo = get_system_info()
        from .viz import fonts

        self.resize(fonts.px(860), fonts.px(660))

        v = QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, fonts.px(10))
        v.setSpacing(fonts.px(8))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self._nav = QListWidget()
        self._nav.setObjectName("settings-nav")
        self._nav.setIconSize(QSize(fonts.px(18), fonts.px(18)))
        self._nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._nav.setUniformItemSizes(True)
        self._stack = QStackedWidget()
        self._stack.setObjectName("settings-pages")
        row.addWidget(self._nav)
        row.addWidget(self._stack, 1)
        v.addLayout(row, 1)
        self._page_titles: list[str] = []
        self._nav_compact: Optional[bool] = None

        self._add_page("BIDS version", "settings_bids",
                       "The version of the standard datasets are written and validated "
                       "against.", self._build_bids_version_tab())
        self._add_page("Display", "settings_display",
                       "Theme, text size and how the Editor shows the dataset.",
                       self._build_display_tab())
        self._add_page("System", "settings_system",
                       "What this computer offers the parallel steps.",
                       self._build_system_tab())
        self._add_page("Scan", "scan", "How a scan reads raw data and proposes names.",
                       self._build_scan_tab())
        self._add_page("Scan rules", "settings_rules",
                       "Your own hints for naming series, and series to leave out.",
                       self._build_scan_rules_tab())
        from ..classifier.acquisition.config import ClassifierConfig

        from .classifier_rules import ClassifierSettingsPage

        self._classifier_page = ClassifierSettingsPage(
            ("general", "weights", "anatomy", "gradient_echo", "echoes", "series", "contrast",
             "runs", "quantitative"),
            root=ClassifierConfig,
            hint="An MRI series is named from how it was acquired (echo, repetition and "
                 "inversion times, readout, volumes, diffusion weighting) and from the "
                 "series beside it, with dcm2niix's guess and the series name as second "
                 "opinions. Every name keeps its confidence and its evidence: the "
                 "Properties panel's Why this name. bidsmgr-scan and bidsmgr-classify "
                 "read the same settings from a JSON file (--print-classifier-config "
                 "writes one).")
        self._add_page("Classification", "settings_classify",
                       "How MRI series are named from their acquisition parameters.",
                       self._classifier_page, scroll=False)
        self._add_page("Convert", "settings_convert",
                       "How a conversion writes the dataset, and what runs after it.",
                       self._build_convert_tab())
        from ..recording_meta.meg_config import MegConfig
        from .viz.settings_pages import GeneratedSettingsPage

        self._meg_page = GeneratedSettingsPage(
            ("dewar", "head_coils", "empty_room"), root=MegConfig,
            hint="What a scan and a conversion read from a MEG recording: the dewar "
                 "position from the gantry angle, whether the head coils ran, MaxFilter's "
                 "parameters, the system. Each value decided keeps the recorded one beside "
                 "it (RecordedValues). bidsmgr-scan and bidsmgr-convert read the same "
                 "settings from a JSON file (--print-meg-config writes one).")
        self._add_page("MEG recordings", "settings_meg",
                       "What is read from a MEG recording, and where an empty room goes.",
                       self._meg_page, scroll=False)
        self._add_page("Validation", "file_check",
                       "What validation checks and what it shows.",
                       self._build_validation_tab())
        # The viewer's own pages, generated from its settings model. They edit
        # a copy; Save hands it to the hub, which every open viewer follows.
        from .viz.bridge import SettingsHub
        from .viz.settings_pages import QualitySettingsPage, ShortcutsPage, ViewerSettingsPage

        self._viz_settings = SettingsHub.instance().settings.model_copy(deep=True)
        self._qc_page = QualitySettingsPage()
        self._viewer_page = ViewerSettingsPage()
        self._shortcuts_page = ShortcutsPage()
        self._add_page("Quality control", "qc",
                       "When the quality checks run, with which methods, and every "
                       "threshold.", self._qc_page, scroll=False)
        self._add_page("Viewer", "settings_viewer",
                       "How images and signals open and look in every viewer.",
                       self._viewer_page, scroll=False)
        # Its tables' choice boxes are wide: scrolled sideways rather than
        # setting a floor under the whole dialog.
        self._add_page("Viewer shortcuts", "shortcuts",
                       "Keys and mouse gestures in the viewers.", self._shortcuts_page)
        # The bundled AI agent. Its page asks the agent for its model list the
        # first time it is shown, so the connection is made once, after every
        # page exists (an earlier one would fire for the initial selection).
        self._add_page("AI Agent", "settings_ai",
                       "The bundled agent that explains a finding when you ask it to.",
                       self._build_ai_tab())
        self._nav.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._nav.currentRowChanged.connect(self._on_tab_changed)
        self._nav.setCurrentRow(0)
        # A row too wide for a narrow page puts its field under its label.
        for form in self.findChildren(QFormLayout):
            form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        # Save / Cancel / Restore defaults.
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.RestoreDefaults,
        )
        buttons.accepted.connect(self._on_save)
        buttons.rejected.connect(self.reject)
        buttons.button(
            QDialogButtonBox.StandardButton.RestoreDefaults
        ).clicked.connect(self._on_restore_defaults)
        self._save_btn = buttons.button(QDialogButtonBox.StandardButton.Save)
        # In the dialogs' footer strip, with room around it (the buttons sat
        # flush against the window's edge).
        from .viz import fonts

        footer = QFrame()
        footer.setObjectName("issue-dialog-footer")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(fonts.px(14), fonts.px(10), fonts.px(14), fonts.px(10))
        fl.addWidget(buttons)
        v.addWidget(footer)

        # Populate every widget from the current settings.
        self._load_into_widgets(self._settings)
        self._classifier_page.load(self._settings.classifier())
        self._meg_page.load(self._settings.meg())
        self._viewer_page.load(self._viz_settings)
        self._qc_page.load(self._viz_settings)
        self._shortcuts_page.load(self._viz_settings)
        self._fit_nav()

    # ------------------------------------------------------------------
    # Pages
    # ------------------------------------------------------------------

    def _add_page(self, title: str, icon: str, description: str, content: QWidget, *,
                  scroll: bool = True) -> None:
        """A page: its title, what it is for, and ``content`` (in a scroll
        area of its own unless it brings one)."""
        from . import icons
        from .viz import fonts

        page = QWidget()
        page.setObjectName("settings-page")
        lay = QVBoxLayout(page)
        lay.setContentsMargins(fonts.px(18), fonts.px(14), fonts.px(14), 0)
        lay.setSpacing(fonts.px(4))
        head = QLabel(title)
        head.setObjectName("settings-page-title")
        lay.addWidget(head)
        if description:
            what = QLabel(description)
            what.setObjectName("dlg-hint")
            what.setWordWrap(True)
            lay.addWidget(what)
            lay.addSpacing(fonts.px(6))
        if scroll:
            area = QScrollArea()
            area.setObjectName("settings-scroll")
            area.setWidgetResizable(True)
            area.setFrameShape(QScrollArea.Shape.NoFrame)
            area.setWidget(content)
            lay.addWidget(area, 1)
        else:
            lay.addWidget(content, 1)
        self._stack.addWidget(page)
        # Every page's icon in the text colour: some of these glyphs are
        # accent-tinted elsewhere (Scan, Validation, QC), and a list where a
        # few icons are blue reads as if those pages were selected.
        item = QListWidgetItem(icons.icon(icon, color=icons.CUR().get("text")), title)
        item.setData(Qt.ItemDataRole.UserRole, title)
        item.setData(Qt.ItemDataRole.UserRole + 1, description)
        item.setToolTip(description)
        self._nav.addItem(item)
        self._page_titles.append(title)

    def page_titles(self) -> list[str]:
        """The pages, in order."""
        return list(self._page_titles)

    def show_page(self, title: str) -> None:
        """Open the page called ``title``."""
        self._nav.setCurrentRow(self._page_titles.index(title))

    def current_page(self) -> str:
        return self._page_titles[self._nav.currentRow()]

    def _fit_nav(self) -> None:
        """The page list as wide as its longest title (icons only when the
        dialog is narrow), measured in the list's own scaled font."""
        from .viz import fonts

        compact = self.width() < fonts.px(self.COMPACT_BELOW_PX)
        if compact == self._nav_compact:
            return
        self._nav_compact = compact
        nav = self._nav
        nav.ensurePolished()
        for i in range(nav.count()):
            item = nav.item(i)
            title = item.data(Qt.ItemDataRole.UserRole)
            item.setText("" if compact else title)
            item.setToolTip(title if compact
                            else str(item.data(Qt.ItemDataRole.UserRole + 1) or ""))
        icon = nav.iconSize().width()
        if compact:
            width = icon + fonts.px(34)
        else:
            metrics = nav.fontMetrics()
            longest = max(metrics.horizontalAdvance(t) for t in self._page_titles)
            width = longest + icon + fonts.px(56)
        nav.setFixedWidth(width)

    def showEvent(self, event) -> None:  # noqa: N802 - Qt signature
        # Save is the default button (the accent, and what Enter presses).
        # Set on show: a dialog settles its default button when it appears.
        super().showEvent(event)
        self._save_btn.setDefault(True)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt signature
        super().resizeEvent(event)
        if self._nav_compact is not None:
            self._fit_nav()

    # ------------------------------------------------------------------
    # Tabs
    # ------------------------------------------------------------------

    # Font scale presets shown in the Display tab. The combo stores the
    # human-readable label; the float multiplier is the second element.
    _FONT_SCALE_PRESETS: list[tuple[str, float]] = [
        ("Compact (0.85x)",        0.85),
        ("Normal (1.00x)",         1.00),
        ("Comfortable (1.15x)",    1.15),
        ("Large (1.30x)",          1.30),
        ("Extra large (1.50x)",    1.50),
    ]

    # Combo presets for the header brand mark.
    _HEADER_LOGO_PRESETS: list[tuple[str, str]] = [
        ("App icon (full colour)", "app_icon"),
        ("Monochrome mark",        "mark"),
    ]

    def _build_display_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        from .theme_manager import THEMES
        from .theme_menu import theme_swatch
        from .viz import fonts

        self._theme_combo = QComboBox()
        group = None
        for t in THEMES:
            if group is not None and t.group != group:
                self._theme_combo.insertSeparator(self._theme_combo.count())
            group = t.group
            self._theme_combo.addItem(theme_swatch(t.id, fonts.px(16)), t.label, t.id)
            self._theme_combo.setItemData(self._theme_combo.count() - 1, t.description,
                                          Qt.ItemDataRole.ToolTipRole)
        form.addRow("Theme:", self._theme_combo)

        # The user's touches on any theme: accent, tint, icon colours and
        # the file trees' colours (gui/appearance.py).
        from .appearance_editor import AppearanceEditor

        look = QGroupBox("Appearance")
        look_lay = QVBoxLayout(look)
        self._appearance_editor = AppearanceEditor()
        look_lay.addWidget(self._appearance_editor)
        self._theme_combo.currentIndexChanged.connect(
            lambda _i: self._appearance_editor.set_theme(self._theme_combo.currentData() or "dark"))
        form.addRow(look)

        # Font scale: multiplies every font-size (QSS + delegate paints +
        # inline stylesheets + icon sizes) so the user can comfortably
        # nudge the whole UI up or down. Persisted under ``ui/font_scale``.
        self._font_scale_combo = QComboBox()
        for label, _value in self._FONT_SCALE_PRESETS:
            self._font_scale_combo.addItem(label)
        form.addRow("Font scale:", self._font_scale_combo)

        self._log_clear_on_run = QCheckBox("Start each scan and conversion with an empty Log")
        self._log_clear_on_run.setToolTip(
            "The Converter's Log shows one run at a time. Every run is also kept as a "
            "file: the Log's history icon lists them.")
        form.addRow("Log:", self._log_clear_on_run)

        # Header brand artwork.
        self._header_logo_combo = QComboBox()
        for label, _value in self._HEADER_LOGO_PRESETS:
            self._header_logo_combo.addItem(label)
        form.addRow("Header logo:", self._header_logo_combo)

        # Editor tree: dotfiles and the machinery folders. Off by default,
        # because a dataset carries .bidsmgr/, .git/ and .bidsignore and none
        # of them are the data. On, they are shown dimmed.
        self._editor_show_hidden = QCheckBox("Show hidden files and folders")
        self._editor_show_hidden.setToolTip(
            "Dotfiles and dot-folders (.bidsignore, .bidsmgr, .git) are "
            "hidden by default. Shown, they are dimmed so they do not "
            "compete with the dataset. Needed to open .bidsignore."
        )
        form.addRow("Editor tree:", self._editor_show_hidden)

        # Save as you go. Safe because every editor write goes through the
        # operation log, so an edit made without being asked for can still be
        # undone after the pane has moved on.
        self._editor_autosave = QCheckBox("Save sidecar edits as you go")
        self._editor_autosave.setToolTip(
            "Off by default: edits wait for the Save button, and the toolbar "
            "says there are unsaved changes from the first keystroke either "
            "way.\n\nOn, a field commits when it loses focus or you press "
            "Enter and is written after a short pause, so a burst of typing "
            "is one write. Every write is reversible, so this cannot lose "
            "what was there before."
        )
        form.addRow("Editor saving:", self._editor_autosave)

        # A request for a star on GitHub (gui/star_request.py).
        self._ask_for_star = QCheckBox("Ask for a star on GitHub")
        self._ask_for_star.setToolTip(
            "BIDS Manager collects no usage data, so a star is how its authors know "
            "it is useful. It asks at most once a day, on the first launch of the day, "
            "and stops once you have opened the project's page from it. Home's Help us "
            "button opens the request at any time.")
        form.addRow("GitHub star:", self._ask_for_star)

        hint = QLabel(
            "The header's sun or moon button lists every theme and switches at once. "
            "Everything on this page applies on Save."
        )
        hint.setObjectName("dlg-hint")
        hint.setWordWrap(True)
        form.addRow("", hint)

        return w

    def _build_system_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        info = QGroupBox("System info (detected)")
        form = QFormLayout(info)

        threads = self._sys.logical_threads
        cores = self._sys.physical_cores
        cpu_txt = f"{threads} logical threads"
        if cores:
            cpu_txt += f"  /  {cores} physical cores"
        form.addRow("CPU:", QLabel(cpu_txt))

        ram_gib = self._sys.total_ram_gib
        form.addRow(
            "Memory:",
            QLabel(f"{ram_gib:.1f} GiB total" if ram_gib is not None else "unknown"),
        )

        v.addWidget(info)

        note = QLabel(
            "Parallel-worker counts (Scan and Convert) are capped at the "
            f"detected thread count ({threads}). Asking for more workers than "
            "the machine has threads only adds scheduling overhead, so the "
            "spinboxes will not go higher."
        )
        note.setObjectName("dlg-hint")
        note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch(1)
        return w

    def _build_scan_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        defaults = QGroupBox("Scan defaults")
        form = QFormLayout(defaults)

        self._scan_jobs = QSpinBox()
        self._scan_jobs.setRange(1, self._sys.logical_threads)
        self._scan_jobs.setToolTip(
            f"Capped at the detected thread count ({self._sys.logical_threads})."
        )
        form.addRow("Parallel workers (-j):", self._scan_jobs)

        # EEG/MEG line frequency + montage are no longer scan settings: they
        # are recording metadata, edited as dropdowns per recording in the
        # inspection table (montage / line_freq columns) and dataset-wide in
        # the "Recording metadata" editor. Free-text fields here would have
        # been a second, inconsistent way to set the same values.

        self._scan_probe = QCheckBox("Probe each series with dcm2niix")
        self._scan_probe.setToolTip(
            "Runs dcm2niix on each series during the scan (--probe-convert), so the "
            "proposed names know the real number of files and their extensions."
        )
        form.addRow("Probe:", self._scan_probe)

        self._scan_preview = QCheckBox(
            "Record what the conversion fills in by itself"
        )
        self._scan_preview.setToolTip(
            "Note, per kind of file, the values dcm2niix and mne-bids produce, "
            "so the metadata form can show them instead of asking for a field "
            "nobody has to answer.\n\nCosts nothing extra: it reads what the "
            "scan, and any probe conversion, already produced. With Probe on "
            "it covers MRI and PET as well as EEG and MEG."
        )
        form.addRow("Converter fields:", self._scan_preview)

        self._scan_skip_bids_guess = QCheckBox("Skip dcm2niix's BidsGuess classifier")
        self._scan_skip_bids_guess.setToolTip(
            "Propose datatypes and suffixes from the series names alone (the older "
            "pattern-matching layer), without dcm2niix's BidsGuess."
        )
        form.addRow("Classifier:", self._scan_skip_bids_guess)

        from ..inventory.subject_label import SOURCES as subject_sources

        self._scan_subject_from = QComboBox()
        self._scan_subject_from.setObjectName("ent-input")
        for key, text in subject_sources.items():
            self._scan_subject_from.addItem(text, key)
        self._scan_subject_from.setToolTip(
            "What each DICOM subject is called. Numbers (sub-001, sub-002, ...) by "
            "default; or the patient ID, given name or family name from the DICOM "
            "header, curated into a BIDS label: letters and digits only, accents and "
            "spaces removed (OL_0001 becomes sub-OL0001).\n\nA subject whose field is "
            "empty or anonymised (ANONYMOUS, DE-IDENTIFIED) is numbered; two subjects "
            "whose values become the same label are kept apart with a number. Which "
            "series belong to one subject is decided as before.")
        form.addRow("Subject labels:", self._scan_subject_from)

        # Index widths.
        #
        # A group rather than a row of spin boxes: the first version was six
        # unlabelled numbers after the words "Index width", which says what
        # the control IS and nothing about what it does or why anyone would
        # touch it. The entities come from the schema, so a BIDS version that
        # adds one is offered it without an edit here.
        from ..editor.values import index_entities

        widths_box = QGroupBox("Index width in proposed names")
        widths_outer = QVBoxLayout(widths_box)
        widths_outer.setContentsMargins(12, 10, 12, 10)
        widths_outer.setSpacing(8)

        explain = QLabel(
            "An <b>index</b> entity is one whose value is a number: run, "
            "echo, and the others below. BIDS accepts " + code("run-1") + " and "
            + code("run-01") + " equally, so this is a house style rather "
            "than a correction.<br><br>"
            "Setting a width here makes the inspection table propose that "
            "width from the moment a scan finishes, so you never have to go "
            "and repad the dataset afterwards. <b>As found</b> keeps whatever "
            "the source gives, which is what every earlier version did and "
            "what stays out of your way."
        )
        explain.setWordWrap(True)
        explain.setObjectName("dlg-hint")
        widths_outer.addWidget(explain)

        self._index_widths: dict[str, QSpinBox] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)
        for i, entity in enumerate(index_entities()):
            try:
                info = schema.entity_key_info(entity)
                display, why = info.display_name, info.description.strip()
            except KeyError:
                display, why = entity, ""

            box = QSpinBox()
            box.setObjectName("ent-input")
            box.setRange(0, 6)
            box.setSpecialValueText("as found")
            box.setSuffix(" digits")
            box.setToolTip(schema_summary(why) if why else f"The {entity} entity.")
            self._index_widths[entity] = box

            name = QLabel(code(f"{entity}-"))
            name.setToolTip(display)
            sample = QLabel("")
            sample.setObjectName("dlg-hint")
            # Live example, because "2 digits" is abstract and
            # "run-1 becomes run-01" is not.
            def _sync(value, entity=entity, sample=sample):
                sample.setText(
                    f"{entity}-7 stays {entity}-7" if not value
                    else f"{entity}-7 becomes {entity}-{str(7).zfill(value)}"
                )
            box.valueChanged.connect(_sync)
            _sync(box.value())

            row, col = divmod(i, 2)
            grid.addWidget(name, row, col * 3)
            grid.addWidget(box, row, col * 3 + 1)
            grid.addWidget(sample, row, col * 3 + 2)
        grid.setColumnStretch(2, 1)
        grid.setColumnStretch(5, 1)
        widths_outer.addLayout(grid)

        # The two groups about names stand beside "Scan defaults", not
        # inside its form: as a form row they sat in the field column,
        # indented by the width of the longest label.
        v.addWidget(defaults)
        v.addWidget(widths_box)
        v.addWidget(self._build_leave_out_box())
        v.addWidget(self._build_name_entities_box())
        v.addStretch(1)
        return w

    def _build_name_entities_box(self) -> QGroupBox:
        """Entities the sequence name decides over the scan's estimate.

        Same shape as the leave-out box: the readable name on the checkbox,
        the key beside it; offered from the schema
        (``inventory.name_entities.offered``).
        """
        from ..inventory.name_entities import offered

        box = QGroupBox("Entities the sequence name decides")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)
        explain = QLabel(
            "When the operator wrote one of these into the series description or the "
            "protocol name, as in " + code("func_task-nback_acq-mb4_run-02") + ", its "
            "value wins over the one BIDS Manager estimates. Only a value valid for the "
            "entity is taken, and only where the standard allows the entity for the "
            "recording; an entity the name does not mention keeps the estimate.<br><br>"
            "Applies from the next scan.")
        explain.setWordWrap(True)
        explain.setObjectName("dlg-hint")
        outer.addWidget(explain)

        self._name_entities: dict[str, QCheckBox] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        keys = offered()
        columns = 2
        per_column = -(-len(keys) // columns)
        for i, key in enumerate(keys):
            try:
                info = schema.entity_key_info(key)
                display, why = info.display_name, info.description.strip()
            except KeyError:
                display, why = key, ""
            check = QCheckBox(display)
            check.setToolTip(
                f"{display} ({key}-): the sequence name's value wins.\n\n{schema_summary(why)}"
                if why else f"The {key} entity: the sequence name's value wins.")
            tag = QLabel(code(f"{key}-"))
            tag.setObjectName("dlg-hint")
            self._name_entities[key] = check
            col, row = divmod(i, per_column)
            grid.addWidget(check, row, col * 3)
            grid.addWidget(tag, row, col * 3 + 1)
            if col < columns - 1:
                grid.setColumnMinimumWidth(col * 3 + 2, 14)
        for col in range(columns):
            grid.setColumnStretch(col * 3 + 1, 1)
        outer.addLayout(grid)
        return box

    def _build_leave_out_box(self) -> QGroupBox:
        """Entities left out of the names a scan proposes.

        The readable name is the checkbox's text, so it is what a click
        lands on; the key follows as code for those who think in filenames.
        Offered from the schema (``inventory.leave_out.offered``).
        """
        from ..inventory.leave_out import offered

        box = QGroupBox("Leave out of proposed names")
        outer = QVBoxLayout(box)
        outer.setContentsMargins(12, 10, 12, 10)
        outer.setSpacing(8)

        explain = QLabel(
            "Entities you never want in a name, such as " + code("acq-") + ". "
            "Each one is still kept where the standard requires it, and where "
            "it is what tells two recordings apart, so no recording overwrites "
            "another. Ticking " + code("run-") + " keeps runs only where there "
            "really are two.<br><br>Applies from the next scan; a scan table "
            "already open is offered the change, as one Undo."
        )
        explain.setWordWrap(True)
        explain.setObjectName("dlg-hint")
        outer.addWidget(explain)

        self._drop_entities: dict[str, QCheckBox] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(6)
        # Two columns, read downwards in filename order: three did not fit
        # the longer names ("Phase-Encoding Direction") beside their keys.
        keys = offered()
        columns = 2
        per_column = -(-len(keys) // columns)
        for i, key in enumerate(keys):
            try:
                info = schema.entity_key_info(key)
                display, why = info.display_name, info.description.strip()
            except KeyError:
                display, why = key, ""
            check = QCheckBox(display)
            check.setToolTip(
                f"{display} ({key}-)\n\n{schema_summary(why)}" if why else f"The {key} entity.")
            tag = QLabel(code(f"{key}-"))
            tag.setObjectName("dlg-hint")
            self._drop_entities[key] = check
            col, row = divmod(i, per_column)
            grid.addWidget(check, row, col * 3)
            grid.addWidget(tag, row, col * 3 + 1)
            if col < columns - 1:
                grid.setColumnMinimumWidth(col * 3 + 2, 14)
        for col in range(columns):
            grid.setColumnStretch(col * 3 + 1, 1)
        outer.addLayout(grid)
        return box

    # ------------------------------------------------------------------
    # Scan rules tab (exclusions + user hints + read-only built-ins)
    # ------------------------------------------------------------------

    def _build_scan_rules_tab(self) -> QWidget:
        # Valid BIDS datatypes for the hint dropdowns (derivatives excluded -
        # user hints route to raw datatypes only).
        self._valid_datatypes = sorted(
            d for d in schema.list_datatypes() if d != "derivatives"
        )

        content = QWidget()
        v = QVBoxLayout(content)

        intro = QLabel(
            "These rules apply to MRI / DICOM series, which are classified "
            "from their SeriesDescription. EEG / MEG recordings are classified "
            "by a different built-in method (mne channel types) and are NOT "
            "affected by custom sequence hints. Path-based exclusions can still "
            "skip any modality."
        )
        intro.setWordWrap(True)
        intro.setObjectName("dlg-hint")
        v.addWidget(intro)

        # Exclusions.
        excl_box = QGroupBox("Scan exclusions (skip matching series)")
        ebl = QVBoxLayout(excl_box)
        self._excl_table = QTableWidget(0, 3)
        self._excl_table.setHorizontalHeaderLabels(["Pattern", "Match against", "Mode"])
        self._excl_table.verticalHeader().setVisible(False)
        self._excl_table.setMinimumHeight(130)
        self._excl_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        ebl.addWidget(self._excl_table)
        ebl.addLayout(self._rule_row_buttons(self._add_exclusion_row, self._excl_table))
        v.addWidget(excl_box)

        # User hints (MRI / DICOM only).
        hint_box = QGroupBox("Custom sequence hints (MRI / DICOM only)")
        hbl = QVBoxLayout(hint_box)
        self._hint_table = QTableWidget(0, 6)
        self._hint_table.setHorizontalHeaderLabels(
            ["Patterns (comma-separated)", "Datatype", "Suffix", "Task", "Mode", "Force"]
        )
        self._hint_table.verticalHeader().setVisible(False)
        self._hint_table.setMinimumHeight(150)
        self._hint_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
        hbl.addWidget(self._hint_table)
        force_hint = QLabel(
            "Datatype + suffix are chosen from the BIDS schema (no free text). "
            "'Force' overrides even the dcm2niix classifier; otherwise a hint "
            "only beats the built-in regex layer. 'Task' is the optional "
            "task-<label> for func rows."
        )
        force_hint.setWordWrap(True)
        force_hint.setObjectName("dlg-hint")
        hbl.addWidget(force_hint)
        hbl.addLayout(self._rule_row_buttons(self._add_hint_row, self._hint_table))
        v.addWidget(hint_box)

        # Read-only built-in criteria.
        builtin_box = QGroupBox("Built-in MRI classifier criteria (read-only)")
        bbl = QVBoxLayout(builtin_box)
        builtin_note = QLabel(
            "What the MRI classifier already matches. EEG / MEG do not use this "
            "table - their datatype comes from mne channel types."
        )
        builtin_note.setWordWrap(True)
        builtin_note.setObjectName("dlg-hint")
        bbl.addWidget(builtin_note)
        builtin = QTableWidget(0, 4)
        builtin.setHorizontalHeaderLabels(
            ["Label / group", "Datatype", "Suffix", "Match patterns"]
        )
        builtin.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        builtin.verticalHeader().setVisible(False)
        builtin.setMinimumHeight(240)
        # The first three columns as wide as their longest value or title:
        # at Qt's default width the capitalised title "Label / group" was
        # cut at both ends ("ABEL / GROUI").
        for col in range(3):
            builtin.horizontalHeader().setSectionResizeMode(
                col, QHeaderView.ResizeMode.ResizeToContents
            )
        builtin.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.ResizeMode.Stretch
        )
        self._populate_builtin_criteria(builtin)
        bbl.addWidget(builtin)
        v.addWidget(builtin_box)
        v.addStretch(1)

        # Whole tab scrolls (not just the built-in table).
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll.setWidget(content)
        return scroll

    def _rule_row_buttons(self, add_cb, table: QTableWidget) -> QHBoxLayout:
        bar = QHBoxLayout()
        add = QPushButton("Add row")
        add.clicked.connect(lambda: add_cb())
        rem = QPushButton("Delete selected")
        rem.clicked.connect(lambda: self._delete_selected_rows(table))
        bar.addStretch(1)
        bar.addWidget(add)
        bar.addWidget(rem)
        return bar

    @staticmethod
    def _delete_selected_rows(table: QTableWidget) -> None:
        for r in sorted({i.row() for i in table.selectedIndexes()}, reverse=True):
            table.removeRow(r)

    def _add_exclusion_row(self, pattern: str = "", target: str = "sequence",
                           mode: str = "substring") -> None:
        t = self._excl_table
        r = t.rowCount()
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(pattern))
        target_cb = QComboBox()
        target_cb.addItems(list(user_rules.EXCLUSION_TARGETS))
        target_cb.setCurrentText(target if target in user_rules.EXCLUSION_TARGETS else "sequence")
        t.setCellWidget(r, 1, target_cb)
        mode_cb = QComboBox()
        mode_cb.addItems(list(user_rules.MATCH_MODES))
        mode_cb.setCurrentText(mode if mode in user_rules.MATCH_MODES else "substring")
        t.setCellWidget(r, 2, mode_cb)

    def _add_hint_row(self, patterns: str = "", datatype: str = "", suffix: str = "",
                      task: str = "", mode: str = "substring", force: bool = False) -> None:
        t = self._hint_table
        r = t.rowCount()
        t.insertRow(r)
        t.setItem(r, 0, QTableWidgetItem(patterns))

        # Datatype + suffix are constrained dropdowns (no hand-typed labels).
        # The suffix list depends on the chosen datatype, so it re-fills
        # whenever the datatype changes.
        dt_cb = QComboBox()
        dt_cb.addItems(self._valid_datatypes)
        suffix_cb = QComboBox()

        def _refill_suffixes(dt: str) -> None:
            suffix_cb.blockSignals(True)
            suffix_cb.clear()
            try:
                suffix_cb.addItems(sorted(schema.list_suffixes(dt)))
            except Exception:
                pass
            suffix_cb.blockSignals(False)

        dt_cb.currentTextChanged.connect(_refill_suffixes)
        if datatype in self._valid_datatypes:
            dt_cb.setCurrentText(datatype)
        _refill_suffixes(dt_cb.currentText())   # seed for the initial datatype
        if suffix:
            idx = suffix_cb.findText(suffix)
            if idx >= 0:
                suffix_cb.setCurrentIndex(idx)
        t.setCellWidget(r, 1, dt_cb)
        t.setCellWidget(r, 2, suffix_cb)

        t.setItem(r, 3, QTableWidgetItem(task))
        mode_cb = QComboBox()
        mode_cb.addItems(list(user_rules.MATCH_MODES))
        mode_cb.setCurrentText(mode if mode in user_rules.MATCH_MODES else "substring")
        t.setCellWidget(r, 4, mode_cb)
        force_item = QTableWidgetItem()
        force_item.setFlags(
            Qt.ItemFlag.ItemIsUserCheckable
            | Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
        )
        force_item.setCheckState(Qt.CheckState.Checked if force else Qt.CheckState.Unchecked)
        t.setItem(r, 5, force_item)

    @staticmethod
    def _populate_builtin_criteria(table: QTableWidget) -> None:
        rows: list[tuple[str, str, str, str]] = []
        for label, hint in sequence_dict.SEQUENCE_HINTS.items():
            dt = hint.container_override or (hint.datatype or "")
            rows.append((label, dt, hint.suffix or "", ", ".join(hint.patterns)))
        for rgx, suffix, dt in sequence_dict._DWI_DERIVATIVE_PATTERNS:
            rows.append(("dwi-derivative", dt, suffix, rgx))
        for task_label, pats in sequence_dict.TASK_HINT_PATTERNS.items():
            rows.append((f"task:{task_label}", "func", "(task entity)", ", ".join(pats)))
        table.setRowCount(len(rows))
        for r, cells in enumerate(rows):
            for col, val in enumerate(cells):
                it = QTableWidgetItem(val)
                it.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                table.setItem(r, col, it)

    def _read_scan_rules(self) -> tuple[list[dict], list[dict], Optional[str]]:
        """Read both editable tables into list[dict]. Returns
        ``(hints, exclusions, error)`` - ``error`` non-None means a hint /
        regex was invalid and the dialog must not save."""
        # Exclusions.
        exclusions: list[dict] = []
        for r in range(self._excl_table.rowCount()):
            item = self._excl_table.item(r, 0)
            pattern = item.text().strip() if item else ""
            if not pattern:
                continue
            mode = self._excl_table.cellWidget(r, 2).currentText()
            if mode == "regex":
                err = user_rules.validate_regex(pattern)
                if err:
                    return [], [], f"Exclusion regex {pattern!r} is invalid: {err}"
            exclusions.append({
                "pattern": pattern,
                "target": self._excl_table.cellWidget(r, 1).currentText(),
                "match_mode": mode,
            })

        # Hints.
        hints: list[dict] = []
        valid_datatypes = schema.list_datatypes()
        for r in range(self._hint_table.rowCount()):
            pat_item = self._hint_table.item(r, 0)
            patterns = [p.strip() for p in (pat_item.text() if pat_item else "").split(",") if p.strip()]
            if not patterns:
                continue
            # Datatype + suffix come from constrained dropdowns.
            datatype = self._hint_table.cellWidget(r, 1).currentText().strip()
            suffix = self._hint_table.cellWidget(r, 2).currentText().strip()
            task = (self._hint_table.item(r, 3).text().strip() if self._hint_table.item(r, 3) else "")
            mode = self._hint_table.cellWidget(r, 4).currentText()
            force_item = self._hint_table.item(r, 5)
            force = bool(force_item and force_item.checkState() == Qt.CheckState.Checked)

            if not datatype or not suffix:
                return [], [], f"Hint for {patterns!r} needs both a datatype and a suffix."
            if datatype == "derivatives" or datatype not in valid_datatypes:
                return [], [], (
                    f"Hint datatype {datatype!r} is not a valid BIDS datatype. "
                    f"Choose one of: {', '.join(sorted(valid_datatypes))}."
                )
            if suffix not in schema.list_suffixes(datatype):
                return [], [], (
                    f"Suffix {suffix!r} is not valid for datatype {datatype!r}."
                )
            if mode == "regex":
                for p in patterns:
                    err = user_rules.validate_regex(p)
                    if err:
                        return [], [], f"Hint regex {p!r} is invalid: {err}"
            hints.append({
                "patterns": patterns,
                "datatype": datatype,
                "suffix": suffix,
                "task": task,
                "entities": {},
                "match_mode": mode,
                "force": force,
            })
        return hints, exclusions, None

    def _build_sourcedata_group(self) -> QWidget:
        """Keep the source data in sourcedata/: how, and for which
        modalities (``converter/sourcedata``)."""
        from ..converter import sourcedata as sd
        from .widgets.flow_layout import FlowBar

        group = QGroupBox("Source data")
        form = QFormLayout(group)
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        self._convert_sourcedata = QComboBox()
        for value, label in (("none", "No (default)"),
                             ("copy", "Copy the files as they are"),
                             ("archive", "One archive per series (.tar.gz)")):
            self._convert_sourcedata.addItem(label, value)
        self._convert_sourcedata.setToolTip(
            "Keep each subject's source data in the dataset's sourcedata/ folder, the "
            "place BIDS reserves for data before conversion: "
            "sourcedata/sub-<label>/[ses-<label>/]<modality>/<series>/. A manifest.tsv "
            "per subject lists every file with its checksum. The recordings the scan "
            "left out (stopped runs, by-products, uncorrected reconstructions) are kept "
            "too, so nothing is lost on its judgement.\n\nArchives are fewer "
            "files, compress DICOM well and keep paths short on Windows. The "
            "conversion is refused before it starts when the disk cannot hold them.")
        form.addRow("Keep in sourcedata/:", self._convert_sourcedata)
        self._sourcedata_boxes: dict[str, QCheckBox] = {}
        boxes = FlowBar(h_spacing=12, v_spacing=4)
        for m in sd.MODALITIES:
            box = QCheckBox(sd.LABELS[m])
            box.setToolTip(f"Keep the {sd.LABELS[m]} source data")
            boxes.addWidget(box)
            self._sourcedata_boxes[m] = box
        form.addRow("Modalities:", boxes)
        note = QLabel(sd.IDENTIFIERS_NOTE)
        note.setObjectName("sourcedata-note")
        note.setWordWrap(True)
        form.addRow("", note)

        def follow() -> None:
            on = self._convert_sourcedata.currentData() != "none"
            for box in self._sourcedata_boxes.values():
                box.setEnabled(on)
            note.setEnabled(on)

        self._convert_sourcedata.currentIndexChanged.connect(lambda _i: follow())
        self._sourcedata_follow = follow
        return group

    def _build_convert_tab(self) -> QWidget:
        w = QWidget()
        v = QVBoxLayout(w)

        convert = QGroupBox("Convert defaults")
        form = QFormLayout(convert)

        self._convert_jobs = QSpinBox()
        self._convert_jobs.setRange(1, self._sys.logical_threads)
        self._convert_jobs.setToolTip(
            f"Capped at the detected thread count ({self._sys.logical_threads})."
        )
        form.addRow("Parallel workers (-j):", self._convert_jobs)

        # Policy for a subject that already exists in the dataset (incremental
        # conversion). New sessions/datatypes always merge in; this governs
        # files that collide with existing ones. Replaces the old overwrite
        # checkbox (which mapped only to "replace").
        self._convert_on_existing = QComboBox()
        for value, label in (
            ("skip",    "Skip: keep existing files, add only new (safe default)"),
            ("update",  "Update: replace only files whose content changed"),
            ("replace", "Replace: back up and replace colliding files"),
            ("error",   "Error: abort a subject if any file would be overwritten"),
        ):
            self._convert_on_existing.addItem(label, userData=value)
        self._convert_on_existing.setToolTip(
            "What to do when a subject already exists in the dataset. Adding a "
            "new session or datatype always merges in; this only governs files "
            "that collide with existing ones. Existing data is never lost on the "
            "default (Skip)."
        )
        form.addRow("Existing subjects:", self._convert_on_existing)

        # Somebody curates a sidecar in the Editor, then re-converts that
        # subject. Deciding at file level throws the curation away; deciding at
        # field level keeps what a person stated and still takes what the fresh
        # pass newly knows.
        self._convert_preserve_curation = QCheckBox("Keep curated metadata")
        self._convert_preserve_curation.setToolTip(
            "Merge sidecars field by field instead of overwriting them.\n\n"
            "When a subject you already curated in the Editor is converted "
            "again, merge its JSON sidecars and _scans.tsv field by field: a "
            "value you stated is kept, a TODO placeholder is replaced, and "
            "anything the fresh conversion newly knows is added. Turn it off "
            "to let the fresh conversion win outright. Only has an effect "
            "with Update or Replace above. Recommended: on."
        )
        form.addRow("Curated metadata:", self._convert_preserve_curation)

        self._convert_skip_residuals = QCheckBox("Skip residual volumes")
        self._convert_skip_residuals.setToolTip(
            "Drop the secondary duplicates dcm2niix writes (..._bolda, _Eq_, _ROI), "
            "which are not real images.\n\n"
            "dcm2niix splits a single input series into the real image plus "
            "derived single-volume duplicates it names ..._bolda, ..._Eq_1, "
            "etc. These have no valid BIDS suffix. Recommended: on."
        )
        form.addRow("Residuals:", self._convert_skip_residuals)

        self._convert_compress_nifti = QComboBox()
        self._convert_compress_nifti.addItem("Compressed (.nii.gz), smaller on disk", True)
        self._convert_compress_nifti.addItem("Uncompressed (.nii), faster to open", False)
        self._convert_compress_nifti.setToolTip(
            "How the conversion writes NIfTI images. Both are valid BIDS and hold the same "
            "image: .nii.gz is gzip-compressed, often less than half the size; .nii opens "
            "faster and is what some tools (SPM, older pipelines) read.\n\nImages already "
            "in a dataset keep their form: change them in the Editor with Tools > Compress "
            "or decompress images..., which updates every file that names them.")
        form.addRow("NIfTI images:", self._convert_compress_nifti)

        # How a fieldmap is linked to the runs it corrects. Measured with
        # sdcflows (what fMRIPrep uses): URIs are ignored by fMRIPrep 24.1 and
        # earlier, B0FieldIdentifier is read by every version.
        self._convert_intended_for = QComboBox()
        self._convert_intended_for.addItem("BIDS URIs (bids::sub-01/...), the current form",
                                           "uri")
        self._convert_intended_for.addItem("Paths from the subject (ses-1/func/...)",
                                           "relative")
        self._convert_intended_for.setToolTip(
            "How a fieldmap's IntendedFor names the runs it corrects. BIDS URIs are the "
            "current form; fMRIPrep 24.1 and earlier ignore them silently. Paths from the "
            "subject are the older form every version reads.")
        form.addRow("Fieldmap links:", self._convert_intended_for)
        self._convert_b0_field = QCheckBox("Also write B0FieldIdentifier and B0FieldSource")
        self._convert_b0_field.setToolTip(
            "The newer pairing of a fieldmap and its runs, read by every fMRIPrep "
            "version and preferred to IntendedFor. Recommended: on.")
        form.addRow("", self._convert_b0_field)

        self._convert_force_edf = QCheckBox("Re-encode EEG to EDF")
        self._convert_force_edf.setToolTip(
            "Re-encode EEG recordings to EDF instead of keeping the "
            "source format. Harmonises a study to one BIDS-native format, and "
            "makes a non-BIDS-native but mne-readable source (GDF, EGI, ...) "
            "convertible. MEG / NIRS are unaffected."
        )
        form.addRow("Force EDF:", self._convert_force_edf)

        self._convert_drop_volumes = QSpinBox()
        self._convert_drop_volumes.setRange(0, 100)
        self._convert_drop_volumes.setSpecialValueText("None")
        self._convert_drop_volumes.setSuffix(" volumes")
        self._convert_drop_volumes.setToolTip(
            "Remove the first volumes (dummy scans, before the signal is steady) of every "
            "functional run, at conversion. The run's sidecar records it "
            "(NumberOfVolumesDiscardedByUser), its events move with the new first volume "
            "and its physiology starts there too.\n\nA number in a run's 'drop volumes' "
            "cell in the scan table wins for that run, 0 included.")
        form.addRow("Dummy volumes:", self._convert_drop_volumes)

        self._convert_physio_layout = QComboBox()
        self._convert_physio_layout.setObjectName("ent-input")
        self._convert_physio_layout.addItem(
            "One table per sampling rate, as recorded", "by_rate")
        self._convert_physio_layout.addItem(
            "One table for the run, slower channels interpolated", "one_interpolated")
        self._convert_physio_layout.addItem(
            "One table for the run, every sample as recorded", "one_as_recorded")
        self._convert_physio_layout.setToolTip(
            "How a Siemens physiological log is written. BIDS asks one sampling frequency "
            "per table, and the channels are recorded at different rates (ECG 400 Hz, "
            "pulse 200 Hz, respiration 50 Hz). So: a table per rate, exactly as measured; "
            "or one table at the fastest rate, the slower channels either interpolated "
            "between their samples, or kept as recorded, each sample in the row of its "
            "own time and n/a in the rows between (nothing computed). The sidecar says "
            "which. All are valid BIDS; every ECG lead is its own column and the scanner "
            "trigger is the last column of every table.")
        form.addRow("Physiology:", self._convert_physio_layout)
        self._convert_physio_align = QCheckBox("Crop to the run (start at its first volume)")
        self._convert_physio_align.setToolTip(
            "Keep only the samples recorded while the run was acquired: from its first "
            "volume (after any dummy volumes removed) to the end of its last, so the "
            "tables start with the run (StartTime 0). Off: the whole recording, with "
            "StartTime saying where the run starts.")
        form.addRow("", self._convert_physio_align)

        # Defacing, with its engine beside it. Off by default: it is
        # destructive, so it has to be chosen rather than discovered.
        self._convert_deface = QCheckBox(
            "Remove faces from anatomical and PET images"
        )
        self._convert_deface.setToolTip(
            "Blank the face before the subject is committed, so the "
            "identifiable image never enters the dataset at all. Off by "
            "default because it cannot be undone from the conversion: the "
            "original stays in your raw data, not in the BIDS tree. Needs "
            "niimath, which ships with BIDS Manager."
        )
        form.addRow("Deface:", self._convert_deface)

        self._convert_deface_engine = QComboBox()
        self._convert_deface_engine.setObjectName("ent-input")
        for eng in deface_engines.ENGINES:
            self._convert_deface_engine.addItem(eng.label, eng.id)
        self._convert_deface_engine.setToolTip(
            "\n\n".join(f"{e.label}: {e.description}" for e in deface_engines.ENGINES)
        )
        form.addRow("Deface engine:", self._convert_deface_engine)

        reason = deface_run.unavailable_reason()
        if reason:
            self._convert_deface.setEnabled(False)
            self._convert_deface.setChecked(False)
            self._convert_deface_engine.setEnabled(False)
            # Shown, not hidden: a missing row reads as "this tool cannot do
            # that", which is how somebody ships a dataset with faces in it.
            self._convert_deface.setToolTip(reason)
        else:
            self._convert_deface.toggled.connect(
                self._convert_deface_engine.setEnabled
            )
            self._convert_deface_engine.setEnabled(
                self._convert_deface.isChecked()
            )

        v.addWidget(convert)
        v.addWidget(self._build_sourcedata_group())

        # Post-convert chain laid out as an indented hierarchy: each step is
        # a parent checkbox; its sub-options sit indented beneath and are
        # enabled only while the parent is on.
        post = QGroupBox("Post-convert chain (run after every conversion)")
        pv = QVBoxLayout(post)
        pv.setSpacing(4)

        self._post_run_metadata = QCheckBox("Generate metadata")
        self._post_run_metadata.setToolTip(
            "dataset_description.json, participants.tsv, the *_scans.tsv tables, "
            "what your metadata templates and per-file answers state, and an "
            "audit of every sidecar."
        )
        pv.addWidget(self._post_run_metadata)
        self._post_metadata_tables = QCheckBox("Write scans and sessions tables")
        self._post_metadata_tables.setToolTip(
            "A *_scans.tsv per session listing every recording with its "
            "acquisition time, and a *_sessions.tsv per subject with sessions. "
            "Every datatype the standard defines is listed, converted here or "
            "not. Tables already there are kept: their rows, columns and "
            "values; rows are only added, and blanks become n/a.\n\n"
            "The same as the Editor's Tools, Scans and sessions tables."
        )
        pv.addWidget(_indented(self._post_metadata_tables))
        self._post_metadata_fill_todos = QCheckBox("Write TODO into missing fields")
        self._post_metadata_fill_todos.setToolTip(
            "Only placeholders, nothing else. Every field the standard declares "
            "for a file that nothing filled (not the converter, not the scanner "
            "header, not your templates) gets the literal TODO, or n/a where the "
            "field accepts it, so the gap is visible in the file and reported "
            "by validation instead of being an absence nobody notices. No value "
            "is invented and an existing value is never overwritten.\n\n"
            "The TODOs follow this setting on every run: a narrower choice "
            "below takes back the ones a wider one wrote, and turning this off "
            "takes them all back."
        )
        pv.addWidget(_indented(self._post_metadata_fill_todos))

        # How much to mark. Separate from whether, because "mark the required
        # fields" and "mark everything the standard declares" are different
        # amounts of work and different amounts of noise.
        scope_row = QHBoxLayout()
        scope_row.setSpacing(8)
        scope_label = QLabel("In which fields:")
        self._metadata_fill_scope = QComboBox()
        for value, label in (
            ("required", "Required fields only"),
            ("recommended", "Required and recommended fields (default)"),
            ("optional", "Every declared field, including optional"),
        ):
            self._metadata_fill_scope.addItem(label, userData=value)
        self._metadata_fill_scope.setToolTip(
            "The levels are the ones the Editor's sidecar form shows, read for "
            "each file: a T1w without a task is not asked for a TaskName. The "
            "choices nest.\n\n"
            "Some fields never get a TODO, because a placeholder there would "
            "itself be an error: numbers, booleans and controlled vocabularies, "
            "fields that name another file (IntendedFor, AssociatedEmptyRoom) "
            "and fields that link files (B0FieldIdentifier). They stay absent "
            "and are listed in the metadata report.\n\n"
            "Used by the post-convert chain and by the Editor's Fix ups, so "
            "both do the same thing."
        )
        scope_row.addWidget(scope_label)
        scope_row.addWidget(self._metadata_fill_scope, 1)
        scope_holder = QWidget()
        scope_holder.setLayout(scope_row)
        pv.addWidget(_indented(scope_holder, indent=40))
        self._post_metadata_fill_todos.toggled.connect(
            self._metadata_fill_scope.setEnabled
        )

        # Dataset repairs. They run between metadata and validation, and they
        # are the same code the Editor's Fix ups button runs, so a dataset
        # gets the same result whichever moment the user chooses. Both are off
        # by default: one adds files and the other moves fields between them.
        self._post_fixup_companions = QCheckBox("Generate missing companion files")
        self._post_fixup_companions.setToolTip(
            "events.tsv, channels.tsv and JSON sidecars a recording should have.\n\n"
            "What can be read from a recording is read from it, so a "
            "channels table is real content. The rest is a stub carrying "
            "TODO rows.\n\nA generated events table is deliberately INVALID "
            "until you fill it in: TODO is not a valid onset, so validation "
            "reports an error for each one. That is the point. An empty but "
            "valid events table would be indistinguishable from a recording "
            "that genuinely had no events, and would pass quietly forever."
        )
        pv.addWidget(_indented(self._post_fixup_companions))
        self._post_fixup_citation = QCheckBox(
            "Write CITATION.cff from the dataset description"
        )
        self._post_fixup_citation.setToolTip(
            "Writes CITATION.cff from what dataset_description.json already "
            "says. This runs without asking, so here is exactly what it "
            "changes.\n\n"
            "MOVED: Authors. It is taken OUT of dataset_description.json, "
            "because stating authorship in both files is an error "
            "(AUTHORS_AND_CITATION_FILE_MUTUALLY_EXCLUSIVE).\n\n"
            "COPIED and KEPT: License, HowToAcknowledge and "
            "ReferencesAndLinks. They are written into the citation file and "
            "left where they are, so a value you typed does not disappear "
            "from the file you typed it into. The validator would rather "
            "each lived in one place only and says so as a warning "
            "(SINGLE_SOURCE_CITATION_FIELDS). That warning is the cost of "
            "not deleting your answer.\n\n"
            "An existing CITATION.cff is never overwritten."
        )
        # Said on the face of the setting too, not only on hover. This one
        # runs unattended at the end of a conversion, and a fix up that
        # removes a field a user typed cannot announce itself in a tooltip.
        pv.addWidget(_indented(self._post_fixup_citation))
        citation_note = QLabel(
            "Moves <b>Authors</b> out of dataset_description.json (stating it "
            "in both is an error). License, HowToAcknowledge and "
            "ReferencesAndLinks are copied and kept."
        )
        citation_note.setObjectName("dlg-hint")
        citation_note.setWordWrap(True)
        # Indented by margin rather than by ``_indented``, whose trailing
        # stretch would stop a wrapping label from using the width.
        citation_note.setContentsMargins(44, 0, 0, 4)
        pv.addWidget(citation_note)

        # Anonymisation, LAST in the metadata step: run before the
        # participants file and the tables are written, what it removed would
        # be written again.
        from ..anonymise import PRESET_LABELS, PRESETS

        anon_row = QHBoxLayout()
        anon_row.setContentsMargins(0, 0, 0, 0)     # its left edge on its siblings'
        anon_row.setSpacing(8)
        anon_label = QLabel("Anonymise the metadata, last:")
        self._post_anonymise = QComboBox()
        for value, label in PRESET_LABELS.items():
            self._post_anonymise.addItem(label, userData=value)
        tips = ["Off: nothing is anonymised (the default; patient names and IDs are "
                "still never written into sidecars)."]
        for value, policy in PRESETS.items():
            tips.append(f"{PRESET_LABELS[value]}:\n" + "\n".join(
                f"  - {line}" for line in policy.describe()))
        tips.append("Recordings' data are never changed. What a format does not let "
                    "BIDS Manager rewrite (EEGLAB, SNIRF, CTF...) is listed in the log. "
                    "The same as the Editor's Tools, Anonymise metadata.")
        self._post_anonymise.setToolTip("\n\n".join(tips))
        anon_row.addWidget(anon_label)
        anon_row.addWidget(self._post_anonymise, 1)
        anon_holder = QWidget()
        anon_holder.setLayout(anon_row)
        pv.addWidget(_indented(anon_holder))

        self._post_run_validate = QCheckBox("Validate the dataset")
        self._post_run_validate.setToolTip(
            "Schema-driven validation (bidsval), the same as the Editor's Validate "
            "dataset."
        )
        pv.addWidget(self._post_run_validate)
        self._post_validate_strict = QCheckBox("Deep checks (slower)")
        self._post_validate_strict.setToolTip(
            "When on, validation reads NIfTI headers and file contents in "
            "addition to the structural checks. More thorough, slower on "
            "large trees. Maps to the validator's read-headers mode."
        )
        self._post_validate_html = QCheckBox("Write an HTML validation report")
        self._post_validate_html.setToolTip(
            "A self-contained validation_report.html beside the dataset (--html)."
        )
        pv.addWidget(_indented(self._post_validate_strict))
        pv.addWidget(_indented(self._post_validate_html))

        self._post_run_quality = QCheckBox("Check image quality")
        self._post_run_quality.setToolTip(
            "Anatomical and diffusion images, a few seconds each, with the methods "
            "and thresholds of the Quality control page.\n\n"
            "Last: the fast quality check of every anatomical and diffusion image "
            "not checked yet, into derivatives/bidsmgr-qc/ (read it in the Editor, "
            "Tools, Quality check). The air is measured only in images that are not "
            "defaced."
        )
        pv.addWidget(self._post_run_quality)

        _bind_children(
            self._post_run_metadata,
            self._post_metadata_tables,
            self._post_metadata_fill_todos,
            self._post_fixup_companions,
            self._post_fixup_citation,
            anon_holder,
        )
        _bind_children(
            self._post_run_validate,
            self._post_validate_strict,
            self._post_validate_html,
        )

        v.addWidget(post)
        v.addStretch(1)
        return w

    def _build_bids_version_tab(self) -> QWidget:
        """Which version of the standard this session works to.

        Its own tab, and the first one, because it is not a validation
        preference. It decides which fields every metadata form asks for, which
        entities a filename may carry, what gets stamped into
        dataset_description.json and what validation reports. It used to sit
        under Validation, which is where it reached when validation was the only
        thing that read it.
        """
        w = QWidget()
        v = QVBoxLayout(w)

        box = QGroupBox("BIDS version")
        form = QFormLayout(box)

        self._validate_schema = QComboBox()
        self._validate_schema.addItem("Newest available (recommended)", userData="")
        for ver in schema.available_versions():
            self._validate_schema.addItem(f"BIDS {ver}", userData=ver)
        self._validate_schema.setToolTip(
            "The version of BIDS this session works to. Several ship with "
            "BIDS Manager.\n\nChoose an older one to work to a dataset that "
            "was built against it, so the forms ask for that version's fields "
            "and validation judges it by that version's rules."
        )
        self._validate_schema.currentIndexChanged.connect(self._describe_bids_version)
        form.addRow("Work to:", self._validate_schema)

        self._version_summary = QLabel()
        self._version_summary.setWordWrap(True)
        self._version_summary.setObjectName("dlg-hint")
        form.addRow("", self._version_summary)
        v.addWidget(box)

        note = QLabel(
            "Applies to the whole pipeline: what the metadata forms ask for, "
            "which entities a filename may carry, the BIDSVersion written into "
            "dataset_description.json, and what validation reports.\n\n"
            "The command line takes the same choice per run, as --schema."
        )
        note.setWordWrap(True)
        note.setObjectName("dlg-hint")
        v.addWidget(note)
        v.addStretch(1)
        return w

    def _describe_bids_version(self) -> None:
        """Say what the highlighted version actually is, in its own terms.

        A version number alone does not tell anyone what changes. The counts do,
        and they come from the schema rather than from a note that would go
        stale.
        """
        chosen = self._validate_schema.currentData() or None
        try:
            namespace = schema.get_schema(chosen)
            self._version_summary.setText(
                f"BIDS {namespace.bids_version}: "
                f"{len(namespace.objects.datatypes)} datatypes, "
                f"{len(namespace.rules.entities)} entities, "
                f"{len(namespace.objects.metadata)} metadata fields."
            )
        except Exception:
            self._version_summary.setText("")

    def _build_validation_tab(self) -> QWidget:
        """Validation-engine (bidsval) knobs.

        The Editor's "Deep checks" toggle (read NIfTI headers / file contents)
        lives in the Editor toolbar, not here, because it is a per-run choice.
        These two are dataset-wide preferences worth persisting.
        """
        w = QWidget()
        v = QVBoxLayout(w)

        box = QGroupBox("Validation engine (bidsval)")
        form = QFormLayout(box)

        self._validate_max_rows = QSpinBox()
        self._validate_max_rows.setRange(1, 10_000_000)
        self._validate_max_rows.setSingleStep(1000)
        self._validate_max_rows.setToolTip(
            "Maximum number of rows scanned per TSV during column / value "
            "validation. Large tables are bounded to keep validation fast; "
            "raise this to scan more of very long tables."
        )
        form.addRow("Max TSV rows scanned:", self._validate_max_rows)

        # Which severities the Editor's Validation pane lists. The tree badges
        # and chips always reflect the full picture; this only filters the
        # findings list so you can focus on errors (or warnings).
        self._validate_show = QComboBox()
        for label, value in (
            ("Errors and warnings", "error_warning"),
            ("Errors only",         "error"),
            ("Warnings only",       "warning"),
        ):
            self._validate_show.addItem(label, userData=value)
        self._validate_show.setToolTip(
            "Filter which findings the Editor's Validation pane lists. The "
            "tree badges and the error / warning counters always show the "
            "full picture; this only narrows the list so you can focus."
        )
        form.addRow("Show findings:", self._validate_show)

        self._validate_flag_todos = QCheckBox(
            "Flag 'TODO' placeholder values as warnings"
        )
        self._validate_flag_todos.setToolTip(
            "A BIDS Manager convention: the metadata engine writes the literal "
            "string 'TODO' into missing recommended fields so you can find and "
            "fill them. On by default. Turn it off for exact parity with the "
            "standalone bidsval engine (which does not know this convention)."
        )
        form.addRow("TODO placeholders:", self._validate_flag_todos)

        v.addWidget(box)

        note = QLabel(
            "The Editor's \"Deep checks\" toggle (read NIfTI headers and file "
            "contents) lives in the Editor toolbar, since it is a per-run "
            "choice. Validation results are written into the project's "
            "<bids_root>/.bidsmgr/ folder, never into the BIDS tree."
        )
        note.setObjectName("dlg-hint")
        note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch(1)
        return w

    def _build_ai_tab(self) -> QWidget:
        """Whether to offer the AI agent, and what it should run with.

        The agent is BIDS-Manager's to start, so there is no URL here:
        whichever process spawns a service already knows its address, and
        a field that only disagrees when something else grabs port 8000
        is worse than no field at all. What is left is the state of the
        service, the interpreter to run it with, and the model knobs a
        normal user can act on.

        The agent's code is not shipped inside the app: when it is
        missing, the page asks whether to install it (the panel clones
        the agent's repository and sets up its dependencies) and the
        knobs below wait until it is there.
        """
        w = QWidget()
        v = QVBoxLayout(w)

        # The first-run ask, shown instead of the knobs while the
        # module is missing. Built either way and shown/hidden, so a
        # finished install can swap straight to the normal page.
        self._ai_install_panel = AiInstallPanel()
        self._ai_install_panel.installed.connect(self._on_agent_installed)
        v.addWidget(self._ai_install_panel)

        box = QGroupBox("AI Agent")
        form = QFormLayout(box)
        self._ai_form = form
        # The page holds the widest rows in the dialog: a model dropdown
        # with a Download button beside it, and two folder paths each with
        # Browse and Open. Wrapping a row that does not fit is what keeps
        # the page readable in a narrow window instead of cutting the
        # rightmost button off.
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._ai_enabled = QCheckBox(
            "Show an “Ask AI” button on errors and warnings"
        )
        self._ai_enabled.setToolTip(
            "Adds a small button beside every error and warning the app "
            "shows. Clicking it sends that finding to the AI agent and "
            "opens a plain-language explanation of what is wrong, why, "
            "and how to fix it.\n\n"
            "On by default. While it is on, BIDS-Manager starts the AI "
            "agent itself when the app opens, and stops it when you turn "
            "this off."
        )
        form.addRow("", self._ai_enabled)

        # -- is it up? ------------------------------------------------
        status_row = QHBoxLayout()
        status_row.setSpacing(8)
        self._ai_status = QLabel("")
        self._ai_status.setWordWrap(True)
        self._ai_start_btn = QPushButton("Start")
        self._ai_start_btn.setToolTip(
            "Bring the AI agent up now, or stop the one BIDS-Manager "
            "started.\n\n"
            "It is a separate process: importing torch and friends takes "
            "a few seconds, and the first answer also has to load a model."
        )
        self._ai_start_btn.clicked.connect(self._on_agent_start_stop)
        status_row.addWidget(self._ai_status, 1)
        status_row.addWidget(self._ai_start_btn, 0)
        form.addRow("Agent:", status_row)

        # -- how to run it --------------------------------------------
        python_row = QHBoxLayout()
        python_row.setSpacing(8)
        self._ai_python = QLineEdit()
        self._ai_python.setPlaceholderText("Automatic")
        self._ai_python.setToolTip(
            "Which Python launches the AI agent.\n\n"
            "Leave this empty to detect it: BIDS-Manager asks each "
            "candidate whether it can see flask, torch, transformers and "
            "laya, and takes the first one that can. The interpreter "
            "BIDS-Manager itself runs from usually cannot, because it "
            "does not carry a model runtime.\n\n"
            "Set it only if detection picks the wrong one."
        )
        python_btn = QPushButton("...")
        python_btn.setFixedWidth(28)
        python_btn.setToolTip("Browse for a Python interpreter.")
        python_btn.clicked.connect(self._browse_agent_python)
        python_row.addWidget(self._ai_python, 1)
        python_row.addWidget(python_btn, 0)
        form.addRow("Python:", python_row)

        # -- which backend writes the answers -------------------------
        self._ai_provider = _ScrollSafeComboBox()
        self._ai_provider.addItem(
            "Local model (runs on this machine)", "local",
        )
        self._ai_provider.addItem(
            "OpenAI-compatible API", "openai",
        )
        self._ai_provider.setToolTip(
            "Where the answer is generated.\n\n"
            "Local runs the selected Hugging Face checkpoint inside the "
            "AI agent, so nothing leaves your machine.\n\n"
            "OpenAI-compatible sends both the evidence summary and the "
            "final answer to an API that implements the standard "
            "/chat/completions route: OpenAI itself, Ollama, LM Studio, "
            "vLLM, llama.cpp's server and similar services."
        )
        self._ai_provider.currentIndexChanged.connect(
            self._on_ai_provider_changed
        )
        form.addRow("Provider:", self._ai_provider)

        # API settings are rows of the same form and shown only for a
        # remote provider. A nested QFormLayout would put its labels inside
        # the outer field column, making these three line edits start
        # farther left and grow wider than every other field on the page.
        self._ai_api_rows: list[int] = []
        self._ai_api_base = QLineEdit()
        self._ai_api_base.setPlaceholderText("https://api.openai.com/v1")
        self._ai_api_base.setToolTip(
            "The root URL of the OpenAI-compatible API, normally ending "
            "in /v1; a trailing slash is fine.\n\n"
            "Academic Cloud (GWDG): https://chat-ai.academiccloud.de/v1\n"
            "Ollama: http://127.0.0.1:11434/v1\n"
            "LM Studio: http://127.0.0.1:1234/v1"
        )
        self._ai_api_rows.append(form.rowCount())
        form.addRow("Base URL:", self._ai_api_base)
        self._ai_api_key = QLineEdit()
        self._ai_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self._ai_api_key.setPlaceholderText("Not needed by a local server")
        self._ai_api_key.setToolTip(
            "Bearer token sent with every request.\n\n"
            "Leave empty for a local server that does not require one. "
            "The key is stored by the agent in its own config.json and is "
            "never shown back in this window."
        )
        self._ai_api_rows.append(form.rowCount())
        form.addRow("API key:", self._ai_api_key)
        self._ai_api_model = QLineEdit()
        self._ai_api_model.setPlaceholderText("gpt-4o-mini")
        self._ai_api_model.setToolTip(
            "The model id the endpoint expects, for example gpt-4o-mini "
            "at OpenAI or qwen2.5:7b at a local Ollama server.\n\n"
            "The same model writes the evidence summary and the final "
            "answer."
        )
        self._ai_api_rows.append(form.rowCount())
        form.addRow("API model:", self._ai_api_model)
        for row in self._ai_api_rows:
            form.setRowVisible(row, False)

        # -- which model ----------------------------------------------
        model_row = QHBoxLayout()
        model_row.setSpacing(8)
        self._ai_model = _ScrollSafeComboBox()
        self._ai_model.setEditable(False)
        # The rows are names only: a description, a parameter count and a
        # VRAM figure on one line made the list unreadable (and wider
        # than the dialog). Everything else is the item's tooltip.
        self._ai_model_hint = (
            "The local model that writes the answers.\n\n"
            "Models labelled 4-bit are pre-quantized checkpoints: they load "
            "at that size directly, with no separate memory setting. "
            "Qwen3-1.7B 4-bit is the recommended default for a 4 GB GPU.\n\n"
            "Hover a model for its description, size and memory use.\n\n"
            "A ✔ at the end of a name marks a model that is downloaded "
            "and ready to use offline; a ⬇ marks one whose download was "
            "started but not finished — press Download to resume it. "
            "Unmarked models download on first use, with a progress bar."
        )
        self._ai_model.setToolTip(self._ai_model_hint)
        self._ai_model.setPlaceholderText(
            "No models yet — start the agent to list them"
        )
        # ``activated`` is the user choosing a row, not the programmatic
        # selection done when the agent's current model is read back. The
        # distinction matters on Save: an untouched dropdown must not turn
        # the agent's own model into this app's stored choice.
        self._ai_model_picked = False
        self._ai_model.activated.connect(self._on_ai_model_picked)
        self._ai_model.currentIndexChanged.connect(self._show_model_tooltip)
        model_row.addWidget(self._ai_model, 1)
        self._ai_download_btn = QPushButton("Download")
        self._ai_download_btn.setToolTip(
            "Download the selected model now, into the models folder "
            "below, with a progress bar. A model downloaded here is "
            "ready to use; one that is not downloaded yet is fetched "
            "automatically the first time you ask the agent something."
        )
        self._ai_download_btn.clicked.connect(self._download_selected_model)
        model_row.addWidget(self._ai_download_btn, 0)
        form.addRow("Model:", model_row)

        # Progress of a model download started here: hidden until one
        # runs, then bytes out of bytes, polled from the agent.
        self._ai_download_bar = QProgressBar()
        self._ai_download_bar.setVisible(False)
        self._ai_download_bar.setRange(0, 100)
        # The model the running download is for: the dropdown may change
        # while bytes arrive, and the poll has to keep reporting this one.
        self._ai_download_name = ""
        self._ai_download_info = QLabel("")
        self._ai_download_info.setWordWrap(True)
        self._ai_download_info.setStyleSheet("color: #8b949e;")
        self._ai_download_info.setVisible(False)
        download_row = QHBoxLayout()
        download_row.setSpacing(8)
        download_row.addWidget(self._ai_download_bar, 0)
        download_row.addWidget(self._ai_download_info, 1)
        self._ai_download_cancel = QPushButton("Cancel")
        self._ai_download_cancel.setToolTip(
            "Stop fetching the model. Bytes already downloaded are kept, "
            "so Download resumes from them."
        )
        self._ai_download_cancel.setVisible(False)
        self._ai_download_cancel.clicked.connect(
            self._cancel_selected_model_download
        )
        download_row.addWidget(self._ai_download_cancel, 0)
        form.addRow("", download_row)

        # -- where models and chat logs live --------------------------
        # The effective path is filled into the box rather than kept in a
        # placeholder: "where will the download go?" is answered by the
        # first thing the user sees, and the same box is where a different
        # location is typed. Clearing it restores the default.
        models_dir_row = QHBoxLayout()
        models_dir_row.setSpacing(8)
        self._ai_models_dir = QLineEdit()
        self._ai_models_dir.setPlaceholderText(str(agent_service.models_dir()))
        self._ai_models_dir.setToolTip(
            "Where downloaded models are saved, one folder per model in "
            "the standard Hugging Face layout. The box starts with the "
            "folder currently in use.\n\n"
            "Clear it for the default: your per-user application data "
            "folder, which is where multi-gigabyte files belong — "
            "surviving updates, per user, without admin rights.\n\n"
            "A model copied into this folder by hand (or fetched by any "
            "Hugging Face tool) is a model this app can use, and "
            "everything downloaded through the GUI lands here too.\n\n"
            "Changing it takes effect the next time the agent starts."
        )
        models_browse_btn = QPushButton("Browse…")
        models_browse_btn.setToolTip("Choose another folder for models.")
        models_browse_btn.clicked.connect(
            lambda: self._browse_folder(
                self._ai_models_dir, "Choose where models are saved",
            )
        )
        models_dir_btn = QPushButton("Open folder")
        models_dir_btn.setToolTip(
            "Open the models folder in your file manager, so a model can "
            "be copied in by hand or its folder inspected."
        )
        models_dir_btn.clicked.connect(self._open_models_folder)
        models_dir_row.addWidget(self._ai_models_dir, 1)
        models_dir_row.addWidget(models_browse_btn, 0)
        models_dir_row.addWidget(models_dir_btn, 0)
        form.addRow("Models saved in:", models_dir_row)

        # -- where the conversations are written down ------------------
        chat_log_row = QHBoxLayout()
        chat_log_row.setSpacing(8)
        self._ai_chat_log_dir = QLineEdit()
        self._ai_chat_log_dir.setPlaceholderText(str(logs_dir("")))
        self._ai_chat_log_dir.setToolTip(
            "Where the AI window's conversations are saved: one JSONL "
            "file per finding, holding each question, each answer and how "
            "that answer was produced (model, seconds, tokens, intent and "
            "the full prompt). The box starts with the folder currently "
            "in use.\n\n"
            "Clear it for the default: a chat-logs folder beside the "
            "models, in your per-user application data folder.\n\n"
            "A change takes effect with the next question. Nothing is "
            "sent anywhere; these are local files.\n\n"
            "The agent's own process log — startup messages and request "
            "errors, never the conversation — is a separate file, "
            "bidsmgr-ai-agent.log, in your temporary folder."
        )
        chat_log_browse_btn = QPushButton("Browse…")
        chat_log_browse_btn.setToolTip("Choose another folder for chat logs.")
        chat_log_browse_btn.clicked.connect(
            lambda: self._browse_folder(
                self._ai_chat_log_dir, "Choose where chat logs are saved",
            )
        )
        chat_log_open_btn = QPushButton("Open folder")
        chat_log_open_btn.setToolTip(
            "Open the chat-log folder in your file manager, so the "
            "conversations can be read, searched or copied."
        )
        chat_log_open_btn.clicked.connect(self._open_chat_logs_folder)
        chat_log_row.addWidget(self._ai_chat_log_dir, 1)
        chat_log_row.addWidget(chat_log_browse_btn, 0)
        chat_log_row.addWidget(chat_log_open_btn, 0)
        form.addRow("Chat logs saved in:", chat_log_row)

        # -- what every request says before the finding ----------------
        # The box shows the prompt in force, including the built-in wording;
        # an empty box is not a useful answer to "what does the agent see?".
        # Saving the text unchanged still leaves the stored override empty,
        # so a future built-in wording can reach users who did not edit it.
        prompt_row = QVBoxLayout()
        prompt_row.setSpacing(4)
        self._ai_system_prompt = QPlainTextEdit()
        self._ai_system_prompt.setMinimumHeight(130)
        self._ai_system_prompt.setPlaceholderText(
            "The built-in prompt is not available. Start or update the AI "
            "agent to load it."
        )
        self._ai_system_prompt.setToolTip(
            "The instructions the agent follows for every question in this "
            "project.\n\n"
            "The built-in BIDS prompt is shown here. Edit it and save to use "
            "your own wording; the agent receives it on the next question. "
            "If you leave the built-in text unchanged, the agent keeps using "
            "its built-in prompt, so later updates still apply.\n\n"
            "This controls the agent's role and rules. The finding, the "
            "file evidence and the dataset structure are added separately "
            "for each request."
        )
        self._ai_system_prompt_builtin = ""
        reset_prompt_btn = QPushButton("Reset to built-in")
        reset_prompt_btn.setToolTip(
            "Replace the editor contents with the latest built-in BIDS "
            "instructions."
        )
        reset_prompt_btn.clicked.connect(self._reset_ai_system_prompt)
        prompt_actions = QHBoxLayout()
        prompt_actions.addStretch(1)
        prompt_actions.addWidget(reset_prompt_btn, 0)
        prompt_row.addWidget(self._ai_system_prompt)
        prompt_row.addLayout(prompt_actions)
        form.addRow("System prompt:", prompt_row)

        summarization_row = QVBoxLayout()
        summarization_row.setSpacing(4)
        self._ai_summarization_prompt = QPlainTextEdit()
        self._ai_summarization_prompt.setMinimumHeight(150)
        self._ai_summarization_prompt.setPlaceholderText(
            "The built-in summarization prompt is not available. Start or "
            "update the AI agent to load it."
        )
        self._ai_summarization_prompt.setToolTip(
            "The instructions for Stage A, which condenses the finding, file "
            "digest, dataset structure and retrieved knowledge before the "
            "final answer is written.\n\n"
            "The built-in summarization prompt is shown here. Edit it and "
            "save to use your own wording; the agent receives it on the next "
            "question. If you leave the built-in text unchanged, the agent "
            "keeps using its built-in prompt, so later updates still apply."
        )
        self._ai_summarization_prompt_builtin = ""
        reset_summarization_btn = QPushButton("Reset to built-in")
        reset_summarization_btn.setToolTip(
            "Replace the editor contents with the latest built-in "
            "summarization instructions."
        )
        reset_summarization_btn.clicked.connect(
            self._reset_ai_summarization_prompt
        )
        summarization_actions = QHBoxLayout()
        summarization_actions.addStretch(1)
        summarization_actions.addWidget(reset_summarization_btn, 0)
        summarization_row.addWidget(self._ai_summarization_prompt)
        summarization_row.addLayout(summarization_actions)
        form.addRow("Summarization prompt:", summarization_row)

        self._ai_use_knowledge = QCheckBox(
            "Use the BIDS knowledge base when explaining findings"
        )
        self._ai_use_knowledge.setToolTip(
            "Lets the agent look up relevant BIDS documentation for the "
            "finding before it answers: rule definitions, field meanings and "
            "context from the bundled knowledge base.\n\n"
            "Uncheck it to answer only from the finding, the optional "
            "dataset structure and the optional file content. With it off, "
            "the agent does not open the knowledge-base file and does not "
            "load the embedding model, so answers are faster and need less "
            "memory but are less grounded."
        )
        form.addRow("", self._ai_use_knowledge)

        self._ai_dataset_structure = QCheckBox(
            "Send the dataset structure (condensed tree) to the agent"
        )
        self._ai_dataset_structure.setToolTip(
            "Adds a condensed tree of the project to the agent's evidence: "
            "folders, subjects, sessions and files around the finding.\n\n"
            "It helps with path, naming and “where does this belong?” "
            "questions. Uncheck it to save prompt space and make answers "
            "faster when the project layout is not relevant. The separate "
            "file-content switch below controls the finding's own digest."
        )
        form.addRow("", self._ai_dataset_structure)

        self._ai_file_content = QCheckBox(
            "Send the file content (compiled digest) to the agent"
        )
        self._ai_file_content.setToolTip(
            "Adds the “[File Content — compiled digest]” section: what is "
            "in the file the finding is on, compiled rather than copied "
            "whole (format, keys or columns, representative values).\n\n"
            "It grounds answers about file contents. Uncheck it to save "
            "prompt space when the finding and the dataset layout are "
            "enough."
        )
        form.addRow("", self._ai_file_content)

        # -- the request side of every finding --------------------------
        # One click writes what a question would send for every error and
        # warning, without generating: the files are a dataset for review
        # and fine-tuning, and they land inside the chat-log path because
        # that is where the user already looks. Each run gets its own
        # timestamped folder, so an annotated run is never overwritten.
        export_row = QHBoxLayout()
        export_row.setSpacing(8)
        self._ai_full_data_btn = QPushButton(
            "Save prompt logs for all warnings and errors"
        )
        self._ai_full_data_btn.setToolTip(
            "Write one complete prompt log for every error and warning in "
            "the current validation report — one UTF-8 .log file per "
            "finding, in a full-data folder inside the chat-log path.\n\n"
            "Each file holds the full system prompt (instructions, issue, "
            "file digest, dataset structure and retrieved BIDS knowledge) "
            "and the user prompt. No answer is generated: the agent runs "
            "retrieval and assembles the request side only. The local model "
            "is not loaded, so this is quick and costs no GPU time.\n\n"
            "Open the dataset in the Editor and run “Validate dataset” "
            "first. Each run gets its own timestamped folder, so files "
            "you annotate are never overwritten. Mirrored duplicates are "
            "left out; accepted findings are included."
        )
        self._ai_full_data_btn.clicked.connect(self._export_full_data)
        self._ai_issues_btn = QPushButton(
            "Save all warnings and errors"
        )
        self._ai_issues_btn.setToolTip(
            "Write every error and warning in the current validation report "
            "as one JSON object per file — no prompt, no retrieval, no AI "
            "answer.\n\n"
            "The JSON is the finding payload the agent would receive: "
            "severity, rule id, message, file or folder, datatype, suffix, "
            "field and the other finding details. Files land in an "
            "“errors and warnings” folder inside the chat-log path.\n\n"
            "Open the dataset in the Editor and run “Validate dataset” "
            "first. Each run gets its own timestamped folder. Mirrored "
            "duplicates are left out; accepted findings are included."
        )
        self._ai_issues_btn.clicked.connect(self._export_issue_json)
        self._ai_full_data_open = QPushButton("Open folder")
        self._ai_full_data_open.setEnabled(False)
        self._ai_full_data_open.setToolTip(
            "Open the last complete export in your file manager."
        )
        self._ai_full_data_open.clicked.connect(self._open_full_data_folder)
        export_row.addWidget(self._ai_full_data_btn, 0)
        export_row.addWidget(self._ai_issues_btn, 0)
        export_row.addWidget(self._ai_full_data_open, 0)
        export_row.addStretch(1)
        form.addRow("Dataset export:", export_row)

        self._ai_full_data_info = QLabel(
            "Prompt logs or raw finding JSON, one file per error and warning."
        )
        self._ai_full_data_info.setWordWrap(True)
        self._ai_full_data_info.setStyleSheet("color: #8b949e;")
        self._ai_full_data_info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        form.addRow("", self._ai_full_data_info)

        self._ai_full_data_bar = QProgressBar()
        self._ai_full_data_bar.setVisible(False)
        self._ai_full_data_bar.setRange(0, 1)
        form.addRow("", self._ai_full_data_bar)
        self._ai_full_data_worker = None
        self._ai_issue_worker = None
        self._ai_full_data_dir = Path()

        # -- how much it is allowed to write ---------------------------
        self._ai_tokens = QSpinBox()
        self._ai_tokens.setRange(16, 8192)
        self._ai_tokens.setSingleStep(32)
        self._ai_tokens.setToolTip(
            "The longest answer, in tokens.\n\n"
            "A token is roughly 3/4 of an English word, so 512 is about "
            "380 words and the default 250 about 190. It is a ceiling, "
            "not a target — a short answer stops as soon as it is "
            "finished.\n\n"
            "Higher is slower, and on CPU the difference is very "
            "noticeable; a follow-up question may need more room than "
            "the first.\n\n"
            "With an online provider, a model that stops at this ceiling "
            "is retried with a larger budget. The prompt log's Generated "
            "tokens figure is the summarization and final answer combined."
        )
        form.addRow("Answer length:", self._ai_tokens)

        self._ai_device = _ScrollSafeComboBox()
        for value in AI_DEVICE_MAPS:
            self._ai_device.addItem(_DEVICE_LABELS[value], value)
        self._ai_device.setToolTip(
            "Where the model runs.\n\n"
            "Automatic lets PyTorch pick — the <b>Hardware</b> row below "
            "says what that resolves to on this machine. CPU only is "
            "the safe choice on a machine with no supported GPU, and "
            "CUDA is an NVIDIA card.\n\n"
            "Changing this forces the model to be reloaded on the next "
            "answer."
        )
        form.addRow("Device:", self._ai_device)

        # What the answers will actually be generated with. Filled from
        # the agent's own report — the process doing the work is the
        # only one that knows which devices it can open — and reworded
        # when Device changes, so a choice this machine cannot honour is
        # visible before it is saved rather than after it fails to load.
        self._ai_hardware_data: dict = {}
        self._ai_hardware = QLabel("")
        self._ai_hardware.setWordWrap(True)
        self._ai_hardware.setStyleSheet("color: #8b949e;")
        self._ai_hardware.setText("Not reported yet.")
        self._ai_hardware.setToolTip(
            "The agent reports this once it is running. Detection loads "
            "no model, so it costs nothing."
        )
        self._ai_device.currentIndexChanged.connect(
            self._update_hardware_row
        )
        form.addRow("Hardware:", self._ai_hardware)

        self._ai_think = QCheckBox(
            "Think step by step before answering"
        )
        self._ai_think.setToolTip(
            "Ask the model to reason through the finding first when the "
            "model supports it (Qwen3 does; older ones ignore it).\n\n"
            "Better answers on involved problems, noticeably slower ones "
            "on simple ones."
        )
        form.addRow("", self._ai_think)

        self._ai_temperature = QDoubleSpinBox()
        self._ai_temperature.setRange(0.0, 2.0)
        self._ai_temperature.setSingleStep(0.05)
        self._ai_temperature.setDecimals(2)
        self._ai_temperature.setToolTip(
            "How varied the answers are.\n\n"
            "Lower is focused and the same every time; higher is more "
            "wide-ranging and occasionally less reliable. 0 means always "
            "give the single most likely answer.\n\n"
            "This is applied immediately — the agent re-reads it on the "
            "next question."
        )
        form.addRow("Answer variety:", self._ai_temperature)

        self._ai_timeout = QSpinBox()
        self._ai_timeout.setRange(5, 3600)
        self._ai_timeout.setSingleStep(15)
        self._ai_timeout.setSuffix(" s")
        self._ai_timeout.setToolTip(
            "How long to wait for an answer before giving up.\n\n"
            "The FIRST request loads the local model, which can take a "
            "minute or two on CPU. Raise this if answers time out and "
            "the agent's own console shows it is still working."
        )
        form.addRow("Request timeout:", self._ai_timeout)

        test_row = QHBoxLayout()
        test_row.setSpacing(8)
        test_btn = QPushButton("Test connection")
        test_btn.setToolTip(
            "Ask the agent for its model list and current configuration. "
            "Neither call loads the model, so this is quick even while "
            "the LLM is still cold."
        )
        test_btn.clicked.connect(self._test_agent_connection)
        self._ai_test_result = QLabel("")
        self._ai_test_result.setWordWrap(True)
        self._ai_test_result.setStyleSheet("color: #8b949e;")
        test_row.addWidget(test_btn)
        test_row.addWidget(self._ai_test_result, 1)
        form.addRow("Connection:", test_row)

        v.addWidget(box)

        note = QLabel(
            "BIDS-Manager starts the agent for you when it opens, on the "
            "Python detected above (or the one you chose). It is a "
            "separate local process: it loads a small model onto your "
            "machine, so the first answer of a session takes a moment.\n\n"
            "Asking sends the finding &mdash; rule id, field, message and "
            "file path &mdash; to that service; nothing leaves your "
            "machine. The module is installed from its own GitHub "
            "repository the first time you use this page, and downloaded "
            "models live in the models folder above. Conversations are "
            "written to the chat-log folder above, one file per finding."
        )
        note.setStyleSheet("color: #8b949e;")
        note.setTextFormat(Qt.TextFormat.RichText)
        note.setWordWrap(True)
        v.addWidget(note)
        v.addStretch(1)

        # The service lives on after this dialog is built, so its state
        # is polled rather than pushed: a status that only refreshed on
        # an event would go stale the moment a background start finished.
        self._ai_models_fetched = False
        # Set when an install started from this dialog is waiting for the
        # agent: the model list is fetched once more when the service
        # reports it is up (asking at install time is too early).
        self._ai_waiting_for_agent = False
        # What the last poll saw, so the list is fetched on the moment the
        # agent comes up — opening the tab while torch is still importing
        # used to leave the dropdown empty until the page was left and
        # entered again.
        self._ai_last_state = ""
        # What the models folder holds, kept for the moment the agent is
        # not reachable: the dropdown still lists (and flags) what is on
        # disk then.
        self._ai_ready_models: set[str] = set()
        self._ai_partial_models: set[str] = set()
        self._ai_timer = QTimer(self)
        self._ai_timer.setInterval(400)
        self._ai_timer.timeout.connect(self._update_agent_status)
        self._ai_timer.start()
        self.finished.connect(self._ai_timer.stop)

        # Progress of a download started from the Download button: one
        # poll of the agent's status endpoint, stopped once a poll says
        # the fetch is over.
        self._ai_download_timer = QTimer(self)
        self._ai_download_timer.setInterval(700)
        self._ai_download_timer.timeout.connect(self._poll_model_download)
        self.finished.connect(self._ai_download_timer.stop)

        # The ask replaces the knobs while the module is missing, which
        # on a first run is exactly the state of this page.
        if agent_installer.installed():
            self._ai_install_panel.hide()
        else:
            box.hide()
            note.hide()
        self._ai_box = box
        self._ai_note = note
        self._update_agent_status()
        return w

    # -- the agent process -------------------------------------------

    def _on_tab_changed(self, index: int) -> None:
        """Ask the agent for its model list the first time it is shown.

        Deliberately not done in ``__init__``: building Settings must
        cost nothing when the tab is never opened, and by the time it
        *is* opened the agent has usually had a few more seconds to come
        up than it had when the dialog was constructed.
        """
        if not (0 <= index < len(self._page_titles)):
            return
        if self._page_titles[index] != "AI Agent":
            return
        # The ask is the page's whole content while the module is
        # missing; there is nothing to fetch from an agent that cannot
        # start, so the knobs wait until it is installed.
        if not agent_installer.installed():
            return
        # Retried until it works: opening the tab while the agent is
        # still importing torch is the likeliest moment for this to
        # fail, and a one-shot flag would leave the user staring at a
        # dropdown with nothing in it for the rest of the session.
        if self._ai_models_fetched:
            return
        self._refresh_agent_models()

    def _update_agent_status(self) -> None:
        """One poll of ``bidsmgr.agent_service`` into label + button."""
        svc = agent_service.service()
        state = svc.state
        previous = self._ai_last_state
        self._ai_last_state = state
        if state == "running":
            owned = svc.owned
            self._ai_status.setText(
                "Running (started by BIDS-Manager)."
                if owned else "Running (started outside BIDS-Manager)."
            )
            self._ai_status.setStyleSheet("color: #3fb950;")
            self._ai_start_btn.setText("Stop")
            self._ai_start_btn.setEnabled(owned)
        elif state == "starting":
            self._ai_status.setText("Starting...")
            self._ai_status.setStyleSheet("color: #d29922;")
            self._ai_start_btn.setText("Start")
            self._ai_start_btn.setEnabled(False)
        elif state == "failed":
            # The first line only: the full message ends in a log tail
            # that belongs in the tooltip, not in a form row.
            first = (svc.detail or "Did not start.").splitlines()[0]
            self._ai_status.setText(first)
            self._ai_status.setStyleSheet("color: #f85149;")
            self._ai_start_btn.setText("Start")
            self._ai_start_btn.setEnabled(True)
        else:
            self._ai_status.setText("Not running.")
            self._ai_status.setStyleSheet("color: #8b949e;")
            self._ai_start_btn.setText("Start")
            self._ai_start_btn.setEnabled(True)
        self._ai_status.setToolTip(svc.detail)
        # An install from this dialog starts the agent and then asks for
        # the model list far too early to get an answer. The same is true
        # of opening the page while torch is still importing: the first
        # moment the service says it is serving, the list is fetched once
        # more, so the dropdown (and its ✔ marks) fill without the user
        # leaving and re-entering the page.
        if state == "running" and (
            self._ai_waiting_for_agent
            or (previous != "running" and not self._ai_models_fetched)
        ):
            self._ai_waiting_for_agent = False
            self._refresh_agent_models()

    def _on_agent_start_stop(self) -> None:
        svc = agent_service.service()
        if svc.state == "running":
            svc.stop()
            self._update_agent_status()
            return
        # Read the interpreter straight from the box rather than from
        # settings: the user may have typed it two seconds ago and not
        # saved yet, and this is the button that acts on what they see.
        svc.start(
            python=self._ai_python.text().strip(),
            models_dir=self._ai_models_dir.text().strip(),
        )
        self._update_agent_status()

    def _browse_agent_python(self) -> None:
        start = str(self._ai_python.text().strip() or os.path.expanduser("~"))
        filters = (
            "Python interpreter (*.exe);;All files (*)"
            if os.name == "nt"
            else "All files (*)"
        )
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose the Python that runs the AI agent",
            start if os.path.isfile(start) else "", filters,
        )
        if path:
            self._ai_python.setText(path)

    def _on_agent_installed(self, python: str) -> None:
        """The installer finished: swap to the normal page and start it.

        The interpreter the installer built is put straight into the
        Python box (and saved with the next Save), so the service starts
        on the environment that was just prepared rather than hoping the
        auto-detect would find it.
        """
        self._ai_install_panel.hide()
        self._ai_box.show()
        self._ai_note.show()
        self._ai_system_prompt_builtin = _installed_system_prompt()
        if not self._ai_system_prompt.toPlainText().strip():
            self._reset_ai_system_prompt()
        self._ai_summarization_prompt_builtin = (
            _installed_summarization_prompt()
        )
        if not self._ai_summarization_prompt.toPlainText().strip():
            self._reset_ai_summarization_prompt()
        self._ai_python.setText(python)
        # Only the interpreter is written: the rest of the page has not
        # been saved yet, and a full save here would persist the copy
        # the dialog loaded at open time over anything changed since.
        type(self._settings).remember_ai_python(python)
        # Ready means serving: bring it up now on the interpreter that
        # was just built, and fetch the model list once it answers.
        svc = agent_service.service()
        if svc.state in ("stopped", "failed"):
            # The list below cannot answer yet on a just-started agent;
            # the 400 ms status poll fetches it once it is serving.
            self._ai_waiting_for_agent = True
            svc.start(
                python=python,
                models_dir=self._ai_models_dir.text().strip(),
            )
        self._refresh_agent_models()

    def _browse_folder(self, field: QLineEdit, title: str) -> None:
        """Ask for a folder and put it in *field*; cancel changes nothing."""
        start = field.text().strip()
        if not os.path.isdir(start):
            start = os.path.expanduser("~")
        chosen = QFileDialog.getExistingDirectory(self, title, start)
        if chosen:
            field.setText(chosen)
            # Paths read from the start: the drive and the folders that
            # identify them are there, the leaf is not.
            field.setCursorPosition(0)

    @staticmethod
    def _stored_folder(field: QLineEdit, default: Path) -> str:
        """What to save for a folder box: "" when it still holds the
        default, so a machine's own path is not baked into the settings
        and a later change of default is followed."""
        text = field.text().strip()
        if not text:
            return ""
        same = (
            os.path.normcase(os.path.normpath(os.path.expanduser(text)))
            == os.path.normcase(os.path.normpath(str(default)))
        )
        return "" if same else text

    def _open_models_folder(self) -> None:
        """Open the models folder in the file manager.

        The folder is created on demand: a user who has never downloaded
        a model gets an empty folder to copy one into, which is the
        point of the button.
        """
        from .ai_models import models_dir

        path = models_dir(self._ai_models_dir.text().strip())
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _open_chat_logs_folder(self) -> None:
        """Open the chat-log folder in the file manager.

        Created on demand like the models folder: on a fresh install the
        first conversation has not been written yet, and a button that
        lands nowhere is a button that looks broken.
        """
        path = logs_dir(self._ai_chat_log_dir.text().strip())
        path.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _current_dataset(self):
        """The Editor's dataset and validation report, if one is open."""
        win = self.parent()
        editor = getattr(win, "editor", None)
        if editor is None:
            return None, None
        try:
            return editor.current_root(), editor.current_report()
        except Exception:                              # pragma: no cover
            return None, None

    def _export_full_data(self) -> None:
        """Write one prompt log for every error and warning.

        The prompts are built by the agent — retrieval and rendering only,
        no generation — so each file is exactly what a question would send,
        with no answer. It runs in a thread: a report can hold thousands of
        findings and each one retrieves.
        """
        from .ai_full_data import ExportWorker, collect_requests, start_export

        if self._export_running():
            return
        if not agent_service.service().is_running():
            self._full_data_message(
                "Start the AI agent above first: the prompts are built by "
                "the agent, which is where retrieval runs.",
                warning=True,
            )
            return
        root, report = self._current_dataset()
        if root is None or report is None:
            self._full_data_message(
                "Open a dataset in the Editor and run “Validate dataset” "
                "first: there is no validation report to export.",
                warning=True,
            )
            return
        requests = collect_requests(report)
        if not requests:
            self._full_data_message(
                "The current validation report has no errors or warnings."
            )
            return
        self._set_export_buttons_enabled(False)
        self._ai_full_data_bar.setRange(0, len(requests))
        self._ai_full_data_bar.setValue(0)
        self._ai_full_data_bar.setVisible(True)
        self._full_data_message(
            f"Building {len(requests)} prompt logs — no model is being run…"
        )
        worker = ExportWorker(
            requests, root, self._ai_chat_log_dir.text().strip(),
            include_dataset_structure=(
                self._ai_dataset_structure.isChecked()
            ),
            include_file_content=self._ai_file_content.isChecked(),
        )
        worker.progress.connect(self._full_data_progress)
        worker.finished_with.connect(self._full_data_finished)
        self._ai_full_data_worker = start_export(worker)

    def _export_issue_json(self) -> None:
        """Write every error and warning as one raw JSON object per file."""
        from .ai_full_data import IssueJsonWorker, collect_requests, start_export

        if self._export_running():
            return
        root, report = self._current_dataset()
        if root is None or report is None:
            self._full_data_message(
                "Open a dataset in the Editor and run “Validate dataset” "
                "first: there is no validation report to export.",
                warning=True,
            )
            return
        requests = collect_requests(report)
        if not requests:
            self._full_data_message(
                "The current validation report has no errors or warnings."
            )
            return
        self._set_export_buttons_enabled(False)
        self._ai_full_data_bar.setRange(0, len(requests))
        self._ai_full_data_bar.setValue(0)
        self._ai_full_data_bar.setVisible(True)
        self._full_data_message(
            f"Saving {len(requests)} warnings and errors as JSON…"
        )
        worker = IssueJsonWorker(
            requests, root, self._ai_chat_log_dir.text().strip(),
        )
        worker.progress.connect(self._issue_progress)
        worker.finished_with.connect(self._issue_finished)
        self._ai_issue_worker = start_export(worker)

    def _export_running(self) -> bool:
        return any(
            worker is not None and worker.isRunning()
            for worker in (self._ai_full_data_worker, self._ai_issue_worker)
        )

    def _set_export_buttons_enabled(self, enabled: bool) -> None:
        self._ai_full_data_btn.setEnabled(enabled)
        self._ai_issues_btn.setEnabled(enabled)

    def _full_data_progress(self, done: int, total: int) -> None:
        self._ai_full_data_bar.setValue(done)
        self._full_data_message(f"Writing {done} of {total} prompt logs…")

    def _issue_progress(self, done: int, total: int) -> None:
        self._ai_full_data_bar.setValue(done)
        self._full_data_message(
            f"Writing {done} of {total} warning/error JSON files…"
        )

    def _full_data_finished(self, result: dict) -> None:
        self._ai_full_data_worker = None
        self._set_export_buttons_enabled(True)
        self._ai_full_data_bar.setVisible(False)
        folder = str(result.get("folder") or "")
        if folder:
            self._ai_full_data_dir = Path(folder)
        self._ai_full_data_open.setEnabled(
            bool(folder) and Path(folder).is_dir()
        )
        saved = int(result.get("saved") or 0)
        failed = result.get("failed") or []
        aborted = str(result.get("aborted") or "")
        where = folder or "the export folder"
        if aborted:
            self._full_data_message(
                f"Saved {saved} of the prompt logs to {where}, then "
                f"stopped: {aborted}",
                warning=True,
            )
            return
        text = f"Saved {saved} prompt logs to {where}."
        if failed:
            text += (
                f" {len(failed)} could not be built; the manifest lists "
                "which and why."
            )
        self._full_data_message(text)

    def _issue_finished(self, result: dict) -> None:
        self._ai_issue_worker = None
        self._set_export_buttons_enabled(True)
        self._ai_full_data_bar.setVisible(False)
        folder = str(result.get("folder") or "")
        if folder:
            self._ai_full_data_dir = Path(folder)
        self._ai_full_data_open.setEnabled(
            bool(folder) and Path(folder).is_dir()
        )
        saved = int(result.get("saved") or 0)
        failed = result.get("failed") or []
        aborted = str(result.get("aborted") or "")
        where = folder or "the export folder"
        if aborted:
            self._full_data_message(
                f"Saved {saved} warning/error JSON files to {where}, then "
                f"stopped: {aborted}",
                warning=True,
            )
            return
        text = f"Saved {saved} warning/error JSON files to {where}."
        if failed:
            text += f" {len(failed)} could not be written."
        self._full_data_message(text)

    def _full_data_message(self, text: str, *, warning: bool = False) -> None:
        self._ai_full_data_info.setStyleSheet(
            "color: #d29922;" if warning else "color: #8b949e;"
        )
        self._ai_full_data_info.setText(text)

    def _open_full_data_folder(self) -> None:
        """Open the last complete export in the file manager."""
        folder = self._ai_full_data_dir
        if folder and folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _download_selected_model(self) -> None:
        """Start downloading the selected model, then show its progress.

        The agent does the fetching (it is the process with the model
        libraries); this only starts it and polls the status endpoint,
        which answers in bytes — the same progress the Ask AI dialog
        shows when a question reaches a model that is not there yet.
        """
        from .ai_explainer import AgentClient, AgentError, agent_base_url

        name = self._ai_model.currentData() or ""
        if not name:
            self._ai_download_info.setStyleSheet("color: #d29922;")
            self._ai_download_info.setVisible(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setText(
                "Choose a model from the list first."
            )
            return
        svc = agent_service.service()
        if not svc.is_running():
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setVisible(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setText(
                "Start the agent first - the download runs in its process."
            )
            return
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            client = AgentClient(base_url=agent_base_url(), timeout=15.0)
            client.download_model(name)
        except AgentError as exc:
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setVisible(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setText(str(exc).splitlines()[0])
            self._ai_download_info.setToolTip(str(exc))
            return
        except Exception as exc:                        # pragma: no cover
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setVisible(True)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setText(str(exc))
            return
        finally:
            self.unsetCursor()
        self._ai_download_btn.setEnabled(False)
        self._ai_download_name = name
        self._ai_download_info.setStyleSheet("color: #8b949e;")
        self._ai_download_info.setVisible(True)
        self._ai_download_bar.setVisible(True)
        self._ai_download_bar.setRange(0, 0)   # indeterminate until the
        self._ai_download_info.setText(        # total size is known
            f"Downloading {name} - the size is being looked up ..."
        )
        self._ai_download_cancel.setText("Cancel")
        self._ai_download_cancel.setEnabled(True)
        self._ai_download_cancel.setVisible(True)
        self._ai_download_timer.start()

    def _cancel_selected_model_download(self) -> None:
        """Stop the download started from this page.

        The agent aborts at the next chunk, so the poll keeps running to
        show ``cancelling`` and then the final ``cancelled`` state.
        """
        from .ai_explainer import AgentClient, AgentError, agent_base_url

        self._ai_download_cancel.setEnabled(False)
        self._ai_download_cancel.setText("Cancelling ...")
        self._ai_download_info.setStyleSheet("color: #d29922;")
        self._ai_download_info.setText("Cancelling the download ...")
        try:
            client = AgentClient(base_url=agent_base_url(), timeout=8.0)
            client.cancel_download()
        except AgentError as exc:
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setText(str(exc).splitlines()[0])
        except Exception as exc:                        # pragma: no cover
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setText(str(exc))

    def _poll_model_download(self) -> None:
        """One poll of the agent's download status into bar + info line."""
        from .ai_explainer import AgentClient, AgentError, agent_base_url

        # The name the download was started for, not whatever the dropdown
        # shows now: the user may change it while bytes are arriving.
        name = self._ai_download_name or (self._ai_model.currentData() or "")
        try:
            client = AgentClient(base_url=agent_base_url(), timeout=8.0)
            status = client.download_status()
        except AgentError as exc:
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setText(str(exc).splitlines()[0])
            return
        except Exception as exc:                        # pragma: no cover
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setText(str(exc))
            return

        state = str(status.get("status") or "")
        downloaded = int(status.get("downloaded_bytes") or 0)
        total = status.get("total_bytes")
        label = name or str(status.get("name") or "the model")
        if state == "cancelled":
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #d29922;")
            self._ai_download_info.setText(
                f"Downloading {label} cancelled. Bytes already fetched "
                "are kept - press Download to resume."
            )
            self._refresh_agent_models()
            return
        if state == "cancelling":
            self._ai_download_info.setStyleSheet("color: #d29922;")
            self._ai_download_info.setText(
                f"Cancelling the download of {label} ..."
            )
            return
        if state == "error":
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #f85149;")
            self._ai_download_info.setText(
                f"Downloading {label} failed: {status.get('error') or 'unknown error'}"
            )
            return
        if state == "done":
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #3fb950;")
            self._ai_download_info.setText(
                f"{label} is downloaded and ready to use."
            )
            self._refresh_agent_models()
            return
        if state == "idle" or (
            status.get("name") and str(status["name"]) != name
        ):
            # The job lives in the agent's process: an empty or other
            # job's slot means it restarted (or another model took over),
            # so polling would show a bar at zero forever.
            self._ai_download_timer.stop()
            self._ai_download_btn.setEnabled(True)
            self._ai_download_bar.setVisible(False)
            self._ai_download_cancel.setVisible(False)
            self._ai_download_info.setStyleSheet("color: #d29922;")
            self._ai_download_info.setText(
                f"Downloading {label} stopped — the AI agent restarted or "
                "another download replaced it. Press Download to start "
                "again; bytes already fetched are kept."
            )
            return
        if total:
            total = int(total)
            # A percentage bar, not bytes: QProgressBar is an int32, and
            # a multi-GB model would overflow it. The bytes still read in
            # the info line, where a person can act on them.
            pct = min(100, int(100 * downloaded / total)) if total else 0
            self._ai_download_bar.setRange(0, 100)
            self._ai_download_bar.setValue(pct)
            self._ai_download_info.setText(
                f"Downloading {label} — {_human_bytes(downloaded)} of "
                f"{_human_bytes(total)} ({pct}%) ..."
            )
        else:
            self._ai_download_bar.setRange(0, 0)
            self._ai_download_info.setText(
                f"Downloading {label} — {_human_bytes(downloaded)} so far ..."
            )

    def _refresh_agent_models(self) -> None:
        """Fill the Model dropdown from the agent, and say where it is.

        Blocking and local-only: ``/models`` and ``/config`` load no
        model, and a refused connection on loopback is instant. Runs when
        the tab is opened and again after Test connection, so the list
        cannot drift away from what the agent actually offers.

        When the agent cannot be reached the models folder is listed on
        its own: what is on disk does not depend on a running agent, and
        an empty dropdown would hide the ✔ marks the page exists to show.
        """
        from .ai_explainer import AgentClient, AgentError, agent_base_url
        from .ai_models import (
            downloaded_model_ids,
            models_dir,
            partial_model_ids,
        )

        # The folder on screen, not the saved one: the marks should
        # follow the field the user is editing.
        folder = models_dir(self._ai_models_dir.text().strip())
        try:
            ready_on_disk = downloaded_model_ids(folder)
            partial_on_disk = partial_model_ids(folder)
        except Exception:                            # pragma: no cover
            ready_on_disk, partial_on_disk = set(), set()
        self._ai_ready_models = ready_on_disk
        self._ai_partial_models = partial_on_disk

        url = agent_base_url()
        self.setCursor(Qt.CursorShape.WaitCursor)
        try:
            client = AgentClient(base_url=url, timeout=8.0)
            info = client.ping()
        except AgentError as exc:
            self._ai_models_fetched = False
            self._ai_test_result.setStyleSheet("color: #f85149;")
            self._ai_test_result.setText(
                str(exc).splitlines()[0] or "Connection failed."
            )
            self._ai_test_result.setToolTip(str(exc))
            self._list_models_on_disk()
            return
        except Exception as exc:                        # pragma: no cover
            self._ai_models_fetched = False
            self._ai_test_result.setStyleSheet("color: #f85149;")
            self._ai_test_result.setText(str(exc))
            self._ai_test_result.setToolTip(repr(exc))
            self._list_models_on_disk()
            return
        finally:
            self.unsetCursor()

        self._ai_models_fetched = True
        models = info.get("models") if isinstance(info, dict) else None
        models = [m for m in (models or []) if isinstance(m, dict) and m.get("name")]

        # Which models are downloaded. The agent lists its own cache and
        # the folder on screen is scanned as well: an older agent sends
        # no flags at all, and one started outside BIDS-Manager may be
        # reading a different cache from the folder this app gives it.
        downloaded = ready_on_disk | {
            str(m["name"]) for m in models if m.get("downloaded") is True
        }
        self._ai_ready_models = downloaded

        # What the agent is actually running, which is also what we
        # should have selected when the user never chose anything.
        current = ""
        llm: dict = {}
        cfg: dict = {}
        try:
            got = client.config()
            if isinstance(got, dict):
                cfg = got
            llm = cfg.get("llm") if isinstance(cfg, dict) else {}
            if not isinstance(llm, dict):
                llm = {}
            current = str(
                llm.get("active_model")
                or (
                    llm.get("api_model")
                    if str(llm.get("provider") or "") == "openai"
                    else llm.get("model_name")
                )
                or ""
            ).strip()
        except (AgentError, AttributeError, TypeError):
            current = ""

        hardware = cfg.get("hardware")
        self._ai_hardware_data = hardware if isinstance(hardware, dict) else {}
        self._update_hardware_row()

        # Show the knobs as they are rather than as they were stored. In
        # the ordinary flow this changes nothing — BIDS-Manager pushed
        # these values when it started the agent — but it keeps the tab
        # honest if somebody edited the agent's own config meanwhile,
        # instead of letting a save overwrite it with a guess.
        if llm:
            self._sync_agent_knobs(llm)

        chosen = self._ai_model.currentData() or ""
        listed = {str(entry["name"]) for entry in models}
        self._ai_model.clear()
        for entry in models:
            name = str(entry["name"])
            self._add_model_item(
                name,
                label=str(entry.get("label") or name),
                description=str(entry.get("description") or ""),
                size=str(entry.get("size") or ""),
                vram=str(entry.get("vram_gb") or ""),
                ready=name in downloaded,
                partial=name in partial_on_disk,
            )
        self._ai_model.setPlaceholderText(
            "The agent listed no models"
            if not models else
            "No models yet — start the agent to list them"
        )
        # The old dropdown may have been filled from disk while the agent
        # was down. A model that is not in the agent's catalogue is not the
        # one it is running, so prefer the agent's current model; a real
        # custom choice survives only when the agent has no current model.
        self._set_agent_model(
            chosen if chosen in listed else (current or chosen)
        )

        ready_count = sum(1 for m in models if str(m["name"]) in downloaded)
        unfinished = [n for n in partial_on_disk if n not in downloaded]
        self._ai_test_result.setStyleSheet("color: #3fb950;")
        self._ai_test_result.setText(
            f"Connected to {client.base_url}"
            + (f"  ·  {len(models)} models" if models else "")
            + (f"  ·  {ready_count} ready" if ready_count else "")
            + (f"  ·  {len(unfinished)} unfinished" if unfinished else "")
            + (f"  ·  {current}" if current else "")
            + "."
        )
        self._ai_test_result.setToolTip(
            f"Model running on the agent: {current}" if current else ""
        )

    def _add_model_item(
        self,
        name: str,
        *,
        label: str = "",
        description: str = "",
        size: str = "",
        vram: str = "",
        ready: bool = False,
        partial: bool = False,
        note: str = "",
    ) -> None:
        """One dropdown row: the friendly label or model id, with details on hover.

        The flag has to sit in the row — a combo cannot show a tooltip
        while it is closed — and at the *end* of the name. ``✔`` is
        downloaded and ready to use offline; ``⬇`` is a download that was
        started but not finished, which the Download button resumes from
        the bytes already on disk.

        ``name`` is always the repository id stored in the combo's data
        role; ``label`` is only the visible text. The 4-bit entries use a
        label so the dropdown says what they are without hiding the id.
        """
        mark = (
            _MODEL_READY_MARK if ready
            else (_MODEL_PARTIAL_MARK if partial else "")
        )
        row = (label or name) + mark
        self._ai_model.addItem(row, name)
        details = [
            f"Repository: {name}" if label and label != name else "",
            description.strip(),
            f"Size: {size}" if size else "",
            f"VRAM: {vram}" if vram else "",
            note,
        ]
        if ready:
            details.append("✔ Downloaded — ready to use offline.")
        elif partial:
            details.append(
                "⬇ Download started but not finished — press Download to "
                "resume it; the bytes already fetched are kept."
            )
        else:
            details.append(
                "Not downloaded yet — fetched on first use, or now with "
                "Download."
            )
        tip = "\n".join(part for part in details if part)
        self._ai_model.setItemData(
            self._ai_model.count() - 1, tip, Qt.ItemDataRole.ToolTipRole,
        )

    def _list_models_on_disk(self) -> None:
        """List what the models folder holds when the agent is silent.

        The agent's catalogue is what describes the models, but its
        absence must not leave the dropdown empty: a user whose agent is
        stopped still has models on disk, and the ✔ marks are exactly
        what this page exists to show.
        """
        chosen = self._ai_model.currentData() or ""
        self._ai_model.clear()
        for name in sorted(self._ai_ready_models | self._ai_partial_models):
            self._add_model_item(
                name,
                ready=name in self._ai_ready_models,
                partial=name in self._ai_partial_models,
            )
        self._ai_model.setPlaceholderText(
            "No models yet — start the agent to list them"
        )
        self._set_agent_model(chosen)

    def _update_hardware_row(self) -> None:
        """Say what will generate the answers — and flag a Device that can't.

        Reworded on every Device change rather than only when the
        hardware arrives, because the row's whole job is to be read
        *while* the combo above it is being chosen: discovering that
        "NVIDIA GPU (CUDA)" is not available here only after saving is
        exactly the round trip this removes.
        """
        from .ai_explainer import hardware_text

        text, tip = hardware_text(self._ai_hardware_data)
        backend = str(self._ai_hardware_data.get("backend") or "").lower()
        device = self._ai_device.currentData() or "auto"
        style = "color: #8b949e;"

        if backend and backend != "unknown" and device in ("cuda", "mps"):
            if backend != device:
                wanted = _DEVICE_LABELS.get(device, device)
                text += (
                    f"  — but Device is set to “{wanted}”, which this "
                    "machine does not have. Choose Automatic or CPU only, "
                    "or the agent will fail to load the model."
                )
                tip += (
                    f"\n\n<b>Device is set to “{wanted}”</b> and nothing "
                    "here can supply it. Saving that combination makes "
                    "the next answer fail while loading the model."
                )
                style = "color: #d29922;"
            elif device == "cpu":
                tip += (
                    "\n\nDevice is pinned to the CPU, so any GPU above "
                    "will sit idle. That is a deliberate choice and it "
                    "is the slower one."
                )

        self._ai_hardware.setText(text)
        self._ai_hardware.setToolTip(tip)
        self._ai_hardware.setStyleSheet(style)

    def _sync_agent_knobs(self, llm: dict) -> None:
        """Show the knobs the way the agent has them, not the way we stored them.

        In the ordinary flow this changes nothing — BIDS-Manager pushes
        these same values when it starts the agent, so store and reality
        have just converged. It matters only when they have drifted: a
        hand-edited ``config.json``, or a value somebody else set while
        the app was open. Without this, opening Settings, pressing Save
        and never looking would quietly overwrite somebody else's edit
        with a guess.

        Silently tolerant: one malformed field out of five should leave
        the other four right, and a missing one should leave the widget
        as the user set it.
        """
        provider = str(llm.get("provider") or "").strip().lower()
        if provider in ("local", "openai", "openai-compatible"):
            index = self._ai_provider.findData(
                "openai" if provider in ("openai", "openai-compatible")
                else "local"
            )
            if index >= 0:
                self._ai_provider.setCurrentIndex(index)
                self._on_ai_provider_changed()

        api_base = str(llm.get("api_base_url") or "").strip()
        if api_base:
            self._ai_api_base.setText(api_base)
        api_model = str(llm.get("api_model") or "").strip()
        if api_model:
            self._ai_api_model.setText(api_model)

        try:
            tokens = int(llm["max_new_tokens"])
        except (KeyError, TypeError, ValueError):
            tokens = -1
        if 16 <= tokens <= 8192:
            self._ai_tokens.setValue(tokens)

        try:
            temperature = float(llm["temperature"])
        except (KeyError, TypeError, ValueError):
            temperature = -1.0
        if 0.0 <= temperature <= 2.0:
            self._ai_temperature.setValue(temperature)

        value = str(llm.get("device_map") or "").strip().lower()
        if value in AI_DEVICE_MAPS:
            index = self._ai_device.findData(value)
            if index >= 0:
                self._ai_device.setCurrentIndex(index)

        if isinstance(llm.get("enable_thinking"), bool):
            self._ai_think.setChecked(llm["enable_thinking"])

    def _show_model_tooltip(self, index: int) -> None:
        """Put the selected model's details on the closed combo too.

        The dropdown rows are names only; their tooltips hold the
        description, size and memory use. Qt shows an item tooltip while
        the popup is open, but the closed combo keeps its own, so the
        current item's text is copied over whenever the choice changes.
        """
        tip = ""
        if 0 <= index < self._ai_model.count():
            tip = str(
                self._ai_model.itemData(index, Qt.ItemDataRole.ToolTipRole)
                or ""
            )
        self._ai_model.setToolTip(tip or self._ai_model_hint)

    def _on_ai_model_picked(self, _index: int) -> None:
        """Remember that the model choice came from the user."""
        self._ai_model_picked = True

    def _on_ai_provider_changed(self, _index: int = -1) -> None:
        """Show the fields the selected provider actually uses.

        The local controls stay in place but are disabled for a remote
        provider: the download button, model list, device and thinking
        switch describe a checkpoint that will not be loaded.  The API
        rows are hidden in the other direction, so a local user is not
        asked to fill in a URL.
        """
        remote = (self._ai_provider.currentData() or "local") == "openai"
        for row in getattr(self, "_ai_api_rows", ()):
            self._ai_form.setRowVisible(row, remote)
        for name in (
            "_ai_model", "_ai_download_btn", "_ai_models_dir",
            "_ai_device", "_ai_hardware", "_ai_think",
        ):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.setEnabled(not remote)

    def _reset_ai_system_prompt(self) -> None:
        """Put the latest built-in prompt back in the editor."""
        latest = _installed_system_prompt()
        if latest:
            self._ai_system_prompt_builtin = latest
        self._ai_system_prompt.setPlainText(self._ai_system_prompt_builtin)
        self._ai_system_prompt.document().setModified(False)

    def _reset_ai_summarization_prompt(self) -> None:
        """Put the latest built-in Stage A prompt back in the editor."""
        latest = _installed_summarization_prompt()
        if latest:
            self._ai_summarization_prompt_builtin = latest
        self._ai_summarization_prompt.setPlainText(
            self._ai_summarization_prompt_builtin
        )
        self._ai_summarization_prompt.document().setModified(False)

    def _set_agent_model(self, name: str) -> None:
        """Select ``name``, adding it if the agent's list omits it."""
        name = (name or "").strip()
        index = self._ai_model.findData(name)
        if index < 0 and name:
            self._add_model_item(
                name,
                ready=name in self._ai_ready_models,
                partial=name in self._ai_partial_models,
                note="Not in the agent's model list — a custom model id.",
            )
            index = self._ai_model.findData(name)
        self._ai_model.setCurrentIndex(index if index >= 0 else 0)

    def _test_agent_connection(self) -> None:
        """Ping the agent and reload the model list from it.

        Blocking, and capped at eight seconds: a refused connection on
        localhost is instant, and a wrong address is the case the cap
        exists for. A spinner for one button press would cost more code
        than the wait costs patience.
        """
        self._refresh_agent_models()

    # ------------------------------------------------------------------
    # Widget <-> settings
    # ------------------------------------------------------------------

    @classmethod
    def _header_logo_index(cls, value: str) -> int:
        for i, (_label, key) in enumerate(cls._HEADER_LOGO_PRESETS):
            if key == value:
                return i
        return 0

    @classmethod
    def _closest_font_scale_index(cls, value: float) -> int:
        """Return the preset index whose multiplier is nearest *value*."""
        try:
            return min(
                range(len(cls._FONT_SCALE_PRESETS)),
                key=lambda i: abs(cls._FONT_SCALE_PRESETS[i][1] - value),
            )
        except Exception:
            return 1  # "Normal"

    def _load_into_widgets(self, s: AppSettings) -> None:
        """Push every value from ``s`` into the dialog's widgets.

        Used both on open (with the live settings) and by "Restore
        defaults" (with a fresh ``AppSettings()``), so the two paths can
        never drift. Worker counts are clamped to the detected thread cap.
        """
        cap = self._sys.logical_threads

        self._theme_combo.setCurrentIndex(max(0, self._theme_combo.findData(s.theme)))
        self._appearance_editor.set_theme(s.theme)
        self._appearance_editor.load(s.appearance())
        self._editor_show_hidden.setChecked(s.editor_show_hidden)
        self._editor_autosave.setChecked(s.editor_autosave)
        self._log_clear_on_run.setChecked(s.log_clear_on_run)
        self._ask_for_star.setChecked(s.ask_for_star)
        self._font_scale_combo.setCurrentIndex(
            self._closest_font_scale_index(s.font_scale)
        )
        self._header_logo_combo.setCurrentIndex(
            self._header_logo_index(s.header_logo)
        )

        self._scan_jobs.setValue(max(1, min(s.scan_n_jobs, cap)))
        self._scan_probe.setChecked(s.scan_probe_convert)
        self._scan_preview.setChecked(s.scan_converter_preview)
        self._scan_skip_bids_guess.setChecked(s.scan_skip_bids_guess)
        for entity, box in self._index_widths.items():
            box.setValue(int(s.scan_index_widths.get(entity, 0) or 0))
        for key, check in self._drop_entities.items():
            check.setChecked(key in s.scan_drop_entities)
        for key, check in self._name_entities.items():
            check.setChecked(key in s.scan_name_entities)
        self._scan_subject_from.setCurrentIndex(
            max(0, self._scan_subject_from.findData(s.scan_subject_from)))

        self._convert_jobs.setValue(max(1, min(s.convert_n_jobs, cap)))
        idx = self._convert_on_existing.findData(s.convert_on_existing)
        self._convert_on_existing.setCurrentIndex(idx if idx >= 0 else 0)
        self._convert_skip_residuals.setChecked(s.convert_skip_residuals)
        self._convert_compress_nifti.setCurrentIndex(0 if s.convert_compress_nifti else 1)
        self._convert_intended_for.setCurrentIndex(
            max(0, self._convert_intended_for.findData(s.convert_intended_for)))
        self._convert_b0_field.setChecked(s.convert_b0_field)
        self._convert_sourcedata.setCurrentIndex(
            max(0, self._convert_sourcedata.findData(s.convert_sourcedata)))
        chosen = {m.strip() for m in s.convert_sourcedata_modalities.split(",")}
        for m, box in self._sourcedata_boxes.items():
            box.setChecked(m in chosen)
        self._sourcedata_follow()
        self._convert_preserve_curation.setChecked(
            s.convert_preserve_curation
        )
        self._convert_force_edf.setChecked(s.convert_force_edf)
        self._convert_drop_volumes.setValue(int(s.convert_drop_volumes))
        self._convert_physio_layout.setCurrentIndex(
            max(0, self._convert_physio_layout.findData(s.convert_physio_layout)))
        self._convert_physio_align.setChecked(s.convert_physio_align)
        if self._convert_deface.isEnabled():
            self._convert_deface.setChecked(s.convert_deface)
        idx = self._convert_deface_engine.findData(s.convert_deface_engine)
        if idx >= 0:
            self._convert_deface_engine.setCurrentIndex(idx)
        self._convert_deface_engine.setEnabled(
            self._convert_deface.isChecked()
            and self._convert_deface.isEnabled()
        )

        self._post_run_metadata.setChecked(s.post_run_metadata)
        self._post_metadata_fill_todos.setChecked(s.post_metadata_fill_todos)
        idx = self._metadata_fill_scope.findData(s.metadata_fill_scope)
        self._metadata_fill_scope.setCurrentIndex(idx if idx >= 0 else 1)
        self._metadata_fill_scope.setEnabled(s.post_metadata_fill_todos)
        self._post_fixup_companions.setChecked(s.post_fixup_companions)
        self._post_fixup_citation.setChecked(s.post_fixup_citation)
        self._post_metadata_tables.setChecked(s.post_metadata_tables)
        self._post_anonymise.setCurrentIndex(
            max(0, self._post_anonymise.findData(s.post_anonymise)))
        self._post_run_validate.setChecked(s.post_run_validate)
        self._post_validate_strict.setChecked(s.post_validate_strict)
        self._post_validate_html.setChecked(s.post_validate_html)
        self._post_run_quality.setChecked(s.post_run_quality)

        # BIDS version, then the validation engine's own knobs.
        sidx = self._validate_schema.findData(s.validate_schema_version)
        self._validate_schema.setCurrentIndex(sidx if sidx >= 0 else 0)
        self._describe_bids_version()
        self._validate_max_rows.setValue(max(1, int(s.validate_max_rows)))
        shidx = self._validate_show.findData(s.validate_show)
        self._validate_show.setCurrentIndex(shidx if shidx >= 0 else 0)
        self._validate_flag_todos.setChecked(s.validate_flag_todos)

        # AI agent. The result label is cleared rather than reloaded:
        # a "Connected" from the last open says nothing about now.
        self._ai_enabled.setChecked(s.ai_enabled)
        self._ai_timeout.setValue(max(5, int(s.ai_timeout)))
        self._ai_python.setText(s.ai_python)
        self._ai_provider.setCurrentIndex(
            max(0, self._ai_provider.findData(s.ai_provider))
        )
        self._ai_api_base.setText(s.ai_api_base_url)
        self._ai_api_key.setText(s.ai_api_key)
        self._ai_api_model.setText(s.ai_api_model)
        self._on_ai_provider_changed()
        self._set_agent_model(s.ai_model)
        self._ai_model_picked = False
        # The boxes show the folder in force, not an empty box with the
        # answer in a placeholder: "where do the models go?" is answered
        # without hovering, and clearing a box puts the default back.
        self._ai_models_dir.setText(
            str(agent_service.models_dir(s.ai_models_dir))
        )
        self._ai_models_dir.setCursorPosition(0)
        self._ai_chat_log_dir.setText(
            str(logs_dir(s.ai_chat_log_dir))
        )
        self._ai_chat_log_dir.setCursorPosition(0)
        self._ai_tokens.setValue(max(16, int(s.ai_max_new_tokens)))
        self._ai_device.setCurrentIndex(
            max(0, self._ai_device.findData(s.ai_device_map))
        )
        self._ai_think.setChecked(s.ai_enable_thinking)
        self._ai_temperature.setValue(float(s.ai_temperature))
        stored_prompt = str(s.ai_system_prompt or "").strip()
        self._ai_system_prompt_builtin = _installed_system_prompt()
        self._ai_system_prompt.setPlainText(
            stored_prompt or self._ai_system_prompt_builtin
        )
        self._ai_system_prompt.document().setModified(False)
        stored_summarization = str(s.ai_summarization_prompt or "").strip()
        self._ai_summarization_prompt_builtin = (
            _installed_summarization_prompt()
        )
        self._ai_summarization_prompt.setPlainText(
            stored_summarization or self._ai_summarization_prompt_builtin
        )
        self._ai_summarization_prompt.document().setModified(False)
        self._ai_use_knowledge.setChecked(bool(s.ai_use_knowledge_base))
        self._ai_dataset_structure.setChecked(
            bool(s.ai_include_dataset_structure)
        )
        self._ai_file_content.setChecked(bool(s.ai_include_file_content))
        self._ai_test_result.setText("")
        self._ai_test_result.setStyleSheet("color: #8b949e;")
        self._ai_test_result.setToolTip("")

        # Scan rules: rebuild both editable tables from the persisted lists
        # (clear first so Restore-defaults empties them).
        self._excl_table.setRowCount(0)
        for e in s.scan_exclusions:
            self._add_exclusion_row(
                pattern=str(e.get("pattern", "")),
                target=str(e.get("target", "sequence")),
                mode=str(e.get("match_mode", "substring")),
            )
        self._hint_table.setRowCount(0)
        for h in s.user_hints:
            pats = h.get("patterns", [])
            if isinstance(pats, str):
                pats = [pats]
            self._add_hint_row(
                patterns=", ".join(str(p) for p in pats),
                datatype=str(h.get("datatype", "")),
                suffix=str(h.get("suffix", "")),
                task=str(h.get("task", "") or ""),
                mode=str(h.get("match_mode", "substring")),
                force=bool(h.get("force", False)),
            )

    def _on_restore_defaults(self) -> None:
        """Reset all widgets to the AppSettings field defaults (not saved
        until the user clicks Save)."""
        self._load_into_widgets(AppSettings())
        from ..classifier.acquisition.config import ClassifierConfig
        from ..viz.settings import VizSettings

        self._classifier_page.load(ClassifierConfig())
        from ..recording_meta.meg_config import MegConfig

        self._meg_page.load(MegConfig())

        self._viewer_page.load(VizSettings())
        self._qc_page.load(VizSettings())
        self._shortcuts_page.load(VizSettings())

    def _on_save(self) -> None:
        # Validate the scan rules first so an invalid hint blocks the save
        # without losing the user's other edits.
        hints, exclusions, error = self._read_scan_rules()
        if error:
            QMessageBox.warning(self, "Invalid scan rule", error)
            return

        s = self._settings
        s.user_hints = hints
        s.scan_exclusions = exclusions
        s.theme = self._theme_combo.currentData() or "dark"
        look = self._appearance_editor.appearance()
        s.accent, s.custom_accent, s.tint, s.icon_style, s.tree_colours = (
            look.accent, dict(look.custom_accent), look.tint, look.icons,
            {k: dict(v) for k, v in look.tree.items()})
        s.editor_show_hidden = self._editor_show_hidden.isChecked()
        s.editor_autosave = self._editor_autosave.isChecked()
        s.log_clear_on_run = self._log_clear_on_run.isChecked()
        s.ask_for_star = self._ask_for_star.isChecked()
        s.font_scale = self._FONT_SCALE_PRESETS[
            self._font_scale_combo.currentIndex()
        ][1]
        s.header_logo = self._HEADER_LOGO_PRESETS[
            self._header_logo_combo.currentIndex()
        ][1]

        s.scan_n_jobs = self._scan_jobs.value()
        s.scan_probe_convert = self._scan_probe.isChecked()
        s.scan_converter_preview = self._scan_preview.isChecked()
        s.scan_skip_bids_guess = self._scan_skip_bids_guess.isChecked()
        # Zero means "as found", so it is absent rather than stored as 0:
        # the scan pass treats an empty map as nothing to do.
        s.scan_index_widths = {
            entity: box.value()
            for entity, box in self._index_widths.items() if box.value()
        }
        s.scan_drop_entities = [
            key for key, check in self._drop_entities.items() if check.isChecked()]
        s.scan_name_entities = [
            key for key, check in self._name_entities.items() if check.isChecked()]
        s.scan_subject_from = self._scan_subject_from.currentData() or "number"

        s.convert_n_jobs = self._convert_jobs.value()
        s.convert_on_existing = self._convert_on_existing.currentData() or "skip"
        # Keep the legacy flag in sync for any old reader.
        s.convert_overwrite = (s.convert_on_existing == "replace")
        s.convert_skip_residuals = self._convert_skip_residuals.isChecked()
        s.convert_compress_nifti = self._convert_compress_nifti.currentIndex() == 0
        s.convert_intended_for = self._convert_intended_for.currentData() or "uri"
        s.convert_b0_field = self._convert_b0_field.isChecked()
        s.convert_sourcedata = self._convert_sourcedata.currentData() or "none"
        s.convert_sourcedata_modalities = ",".join(
            m for m, box in self._sourcedata_boxes.items() if box.isChecked())
        s.convert_preserve_curation = (
            self._convert_preserve_curation.isChecked()
        )
        s.convert_force_edf = self._convert_force_edf.isChecked()
        s.convert_drop_volumes = int(self._convert_drop_volumes.value())
        s.convert_physio_layout = self._convert_physio_layout.currentData() or "by_rate"
        s.convert_physio_align = self._convert_physio_align.isChecked()
        s.convert_deface = self._convert_deface.isChecked()
        s.convert_deface_engine = (
            self._convert_deface_engine.currentData()
            or s.convert_deface_engine
        )

        s.post_run_metadata = self._post_run_metadata.isChecked()
        s.post_metadata_fill_todos = self._post_metadata_fill_todos.isChecked()
        s.metadata_fill_scope = (
            self._metadata_fill_scope.currentData() or "recommended"
        )
        s.post_fixup_companions = self._post_fixup_companions.isChecked()
        s.post_fixup_citation = self._post_fixup_citation.isChecked()
        s.post_metadata_tables = self._post_metadata_tables.isChecked()
        s.post_anonymise = self._post_anonymise.currentData() or "off"
        s.post_run_validate = self._post_run_validate.isChecked()
        s.post_validate_strict = self._post_validate_strict.isChecked()
        s.post_validate_html = self._post_validate_html.isChecked()
        s.post_run_quality = self._post_run_quality.isChecked()

        s.validate_schema_version = self._validate_schema.currentData() or ""
        s.validate_max_rows = self._validate_max_rows.value()
        s.validate_show = self._validate_show.currentData() or "error_warning"
        s.validate_flag_todos = self._validate_flag_todos.isChecked()
        classifier = s.classifier()
        self._classifier_page.apply_to(classifier)
        s.classifier_config = classifier.model_dump_json()
        meg = s.meg()
        self._meg_page.apply_to(meg)
        s.meg_config = meg.model_dump_json()

        s.ai_enabled = self._ai_enabled.isChecked()
        s.ai_timeout = self._ai_timeout.value()
        # ai_base_url deliberately has no widget: BIDS-Manager starts the
        # agent itself, so the only address worth trusting is the one it
        # just bound, and a saved URL is a stale one by construction.
        s.ai_python = self._ai_python.text().strip()
        s.ai_provider = self._ai_provider.currentData() or "local"
        s.ai_api_base_url = (
            self._ai_api_base.text().strip()
            or "https://api.openai.com/v1"
        )
        s.ai_api_key = self._ai_api_key.text().strip()
        s.ai_api_model = self._ai_api_model.text().strip()
        if self._ai_model_picked:
            s.ai_model = (self._ai_model.currentData() or "").strip()
        s.ai_models_dir = self._stored_folder(
            self._ai_models_dir, agent_service.models_dir(""),
        )
        s.ai_chat_log_dir = self._stored_folder(
            self._ai_chat_log_dir, logs_dir(""),
        )
        s.ai_max_new_tokens = int(self._ai_tokens.value())
        s.ai_device_map = self._ai_device.currentData() or "auto"
        # Quantization is carried by the selected model now. Clear the old
        # runtime knob so saving Settings cannot make the agent quantize a
        # pre-quantized checkpoint a second time.
        s.ai_quantization = "none"
        s.ai_enable_thinking = self._ai_think.isChecked()
        s.ai_temperature = float(self._ai_temperature.value())
        # Empty is meaningful: it selects the agent's built-in prompt. Leaving
        # the built-in text untouched must therefore store empty, or simply
        # opening Settings would pin a copy and stop future wording updates.
        prompt_text = self._ai_system_prompt.toPlainText().strip()
        builtin_text = self._ai_system_prompt_builtin.strip()
        s.ai_system_prompt = "" if prompt_text == builtin_text else prompt_text
        summarization_text = (
            self._ai_summarization_prompt.toPlainText().strip()
        )
        summarization_builtin = (
            self._ai_summarization_prompt_builtin.strip()
        )
        s.ai_summarization_prompt = (
            "" if summarization_text == summarization_builtin
            else summarization_text
        )
        s.ai_use_knowledge_base = self._ai_use_knowledge.isChecked()
        s.ai_include_dataset_structure = (
            self._ai_dataset_structure.isChecked()
        )
        s.ai_include_file_content = self._ai_file_content.isChecked()

        s.save()
        self._save_viewer_settings()
        # Bring the service in line with what was just saved. Both calls
        # are quick and local: start() returns immediately, and the push
        # is skipped unless an agent is actually up to receive it (if it
        # is down, main.py pushes the same payload when it next starts).
        svc = agent_service.service()
        if s.ai_enabled and svc.state in ("stopped", "failed"):
            # A models-folder change only reaches the agent through its
            # environment at spawn, so it is passed here too; a restart
            # is what makes it take effect.
            svc.start(python=s.ai_python, models_dir=s.ai_models_dir)
        elif not s.ai_enabled and svc.owned:
            svc.stop()
        if svc.state == "running":
            from .ai_explainer import push_llm_config
            push_llm_config(s)

        # Adopt the chosen version now rather than at the next launch: every
        # schema answer in the process is memoised, so this also drops the
        # answers about the old one.
        schema.set_active_version(s.validate_schema_version)
        self.accept()


    def _save_viewer_settings(self) -> None:
        """Hand the edited copy to the hub: stored once, and every open
        viewer (the Editor's, a comparison's, a defacing preview's) follows
        at once."""
        from .viz.bridge import SettingsHub

        new = self._viz_settings.model_copy(deep=True)
        self._viewer_page.apply_to(new)
        self._qc_page.apply_to(new)
        self._shortcuts_page.apply_to(new)
        # Layout memory, sizes and saved views are not edited here: they
        # survive a Save untouched, unless the page was asked to forget the
        # first two.
        from ..viz import memory

        current = SettingsHub.instance().settings
        new.view_presets = dict(current.view_presets)
        # Every memory (layouts, sizes, the 3-D look, trace and spectrum
        # options) as it is NOW: a view changed while this dialog was open
        # must not roll back. Forgotten as one when asked.
        memory.carry_memory(new, current)
        if self._viewer_page.forget_layouts:
            memory.forget(new)
        SettingsHub.instance().replace(new)


__all__ = ["SettingsDialog"]
