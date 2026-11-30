"""What a MEG recording says, in Properties, and the MEG settings page.

The header is read on the job runner the first time a MEG row is shown
(``recording_meta.meg_header``), kept by path, and shown as facts that wrap;
an empty room can be moved to a shared ``sub-emptyroom`` and back as one
undoable edit (D5). Phase 2 of the qMRI/MEG plan.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("PyQt6")

from bidsmgr.gui.models import InventoryTableModel  # noqa: E402
from bidsmgr.gui.properties_panel import PropertiesPanel  # noqa: E402
from bidsmgr.inventory.sources import ScanSources  # noqa: E402
from bidsmgr.recording_meta.meg_header import MaxFilterStep, MegHeader  # noqa: E402

pytestmark = pytest.mark.gui

PERSON = dict(system="TRIUX", model="NM23900N", serial="3127", format="fif",
              gantry_angle=68.0, gantry_source="FIF gantry_angle",
              gantry_limits=(("Upright", 68.0),), highpass_hz=0.1, lowpass_hz=330.0,
              coil_freqs=(261.3, 278.0), coils_accepted=(1, 2), coils_running=False,
              coil_peak_ratios=(1.2, 0.9), n_landmarks=3, n_hpi_points=5, n_head_points=220,
              has_device_to_head=True, identifiers=("first_name", "birthday"))


def _row(name: str, source: str, *, subject="001", session="", when="2026-11-25T15:17:56"):
    entities = {"subject": subject, "task": name.split("task-")[1].split("_")[0]}
    if session:
        entities["session"] = session
    return {"participant_id": f"sub-{subject}", "session": f"ses-{session}" if session else "",
            "include": 1, "modality": "meg", "datatype": "meg", "bids_name": name,
            "bids_path": name, "bids_guess_suffix": "meg", "bids_guess_confidence": "1.00",
            "bids_guess_skip": False, "issues": "",
            "entities": json.dumps(entities, sort_keys=True), "task": entities["task"],
            "run": "", "source_file": source, "source_folder": "261125", "series_uid": "",
            "recording_time": when}


@pytest.fixture
def panel(qtbot, tmp_path: Path, monkeypatch):
    for name in ("task_click.fif", "task_click_tsss.fif", "task_empty.fif"):
        (tmp_path / "261125").mkdir(exist_ok=True)
        (tmp_path / "261125" / name).write_bytes(b"x")
    headers = {
        "task_click.fif": MegHeader(**PERSON),
        "task_click_tsss.fif": MegHeader(**{**PERSON, "coils_running": None,
                                            "coil_peak_ratios": ()},
                                         maxfilter=(MaxFilterStep(tsss=True, buffer_s=10.0,
                                                                  correlation_limit=0.98,
                                                                  version="maxfilter 2.2"),)),
        "task_empty.fif": MegHeader(system="TRIUX", gantry_angle=25.0,
                                    gantry_limits=(("Liquefaction", 25.0),)),
    }
    reads: list[str] = []

    def read(path, config):
        reads.append(Path(path).name)
        return headers[Path(path).name]

    monkeypatch.setattr("bidsmgr.gui.properties_panel._read_meg_header", read)
    widget = PropertiesPanel()
    qtbot.addWidget(widget)
    widget.resize(420, 900)
    model = InventoryTableModel(pd.DataFrame([
        _row("sub-001_task-click_meg", "261125/task_click.fif"),
        _row("sub-001_task-click_proc-tsss_meg", "261125/task_click_tsss.fif"),
        _row("sub-001_task-noise_meg", "261125/task_empty.fif", when="2026-11-25T14:52:59"),
    ]), parent=widget)
    widget.bind_model(model)
    widget.set_sources(ScanSources(tmp_path, tmp_path))
    widget.reads = reads
    return widget


def _facts(qtbot, panel, row: int) -> dict[str, str]:
    from PyQt6.QtWidgets import QGridLayout, QLabel

    panel.set_selected_row(row)
    qtbot.waitUntil(lambda: panel._meg_reading is None and panel.meg_facts_box is not None
                    and bool(panel.meg_facts_box.findChildren(QGridLayout)), timeout=5000)
    grid = panel.meg_facts_box.findChildren(QGridLayout)[0]
    out: dict[str, str] = {}
    for r in range(grid.rowCount()):
        key = grid.itemAtPosition(r, 0)
        value = grid.itemAtPosition(r, 1)
        if key is not None and value is not None:
            out[key.widget().text()] = value.widget().text()
            assert isinstance(value.widget(), QLabel) and value.widget().wordWrap(), \
                "facts wrap, they are not elided"
    return out


def test_the_facts_of_a_recording(qtbot, panel) -> None:
    facts = _facts(qtbot, panel, 0)
    assert facts["System"] == "MEGIN TRIUX NM23900N, serial 3127"
    assert facts["Dewar"] == "upright"
    assert facts["Head coils"] == "2 coils, 2 accepted (1, 2); off during the recording"
    assert facts["Digitised"] == "3 landmarks, 5 coils, 220 head points"
    assert facts["Identity"] == "the header names the participant"
    from PyQt6.QtWidgets import QLabel

    assert panel.meg_facts_box._badge == "1 to look at", "the badge counts what needs the user"
    texts = [w.text() for w in panel.meg_facts_box.findChildren(QLabel)]
    assert any("Anonymise metadata" in t for t in texts), "what to do, under it"


def test_read_once_per_recording(qtbot, panel) -> None:
    _facts(qtbot, panel, 0)
    _facts(qtbot, panel, 1)
    _facts(qtbot, panel, 0)
    assert panel.reads == ["task_click.fif", "task_click_tsss.fif"], "kept by path"


def test_a_maxfilter_output(qtbot, panel) -> None:
    facts = _facts(qtbot, panel, 1)
    assert facts["MaxFilter"] == "tSSS, buffer 10 s, correlation 0.98"
    assert facts["Head coils"].endswith("not judged")


def test_an_undecided_dewar_needs_the_user(qtbot, panel) -> None:
    from PyQt6.QtWidgets import QLabel

    facts = _facts(qtbot, panel, 2)
    assert facts["Dewar"] == "not decided"
    assert facts["Empty room"] == "no participant in the room"
    hints = [w.text() for w in panel.meg_facts_box.findChildren(QLabel)]
    assert any("Liquefaction" in t for t in hints), "how it was decided, shown under it"


def test_the_empty_room_is_shared_and_brought_back_as_one_edit(qtbot, panel) -> None:
    _facts(qtbot, panel, 2)
    model = panel._model
    panel.empty_room_button.click()
    assert model.entities(2)["subject"] == "emptyroom"
    assert model.entities(2)["session"] == "20261125"
    assert model.dataframe().at[2, "bids_name"] == "sub-emptyroom_ses-20261125_task-noise_meg"
    _facts(qtbot, panel, 2)
    assert panel.empty_room_button.text().strip() == "Move back to sub-001"
    panel.empty_room_button.click()
    assert model.entities(2)["subject"] == "001" and "session" not in model.entities(2)
    assert model.dataframe().at[2, "bids_name"] == "sub-001_task-noise_meg"


def test_a_missing_recording_is_said(qtbot, panel, tmp_path) -> None:
    from PyQt6.QtWidgets import QLabel

    (tmp_path / "261125" / "task_click.fif").unlink()
    panel.set_selected_row(0)
    texts = [w.text() for w in panel.meg_facts_box.findChildren(QLabel)]
    assert any("not where the scan found it" in t for t in texts)
    assert panel.reads == []


def test_the_settings_page_reads_and_writes_the_meg_settings(qtbot) -> None:
    from bidsmgr.gui.app_settings import AppSettings
    from bidsmgr.gui.settings_dialog import SettingsDialog

    settings = AppSettings.load()
    settings.meg_config = json.dumps({"dewar": {"upright_min_deg": 40}})
    settings.save()
    dialog = SettingsDialog(AppSettings.load(), None)
    qtbot.addWidget(dialog)
    dialog.show_page("MEG recordings")
    page = dialog._meg_page
    config = AppSettings.load().meg()
    page.apply_to(config)
    assert config.dewar.upright_min_deg == 40, "loaded into the page"
    dialog._on_save()
    assert AppSettings.load().meg().dewar.upright_min_deg == 40
    dialog._on_restore_defaults()
    dialog._on_save()
    assert AppSettings.load().meg().dewar.upright_min_deg == 31
