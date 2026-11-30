"""Direct tests for the merge-aware commit policy (Phase F).

``_merge_commit`` is the per-subject commit used by convert: a new subject moves
in wholesale; an existing subject is merged file-by-file per ``on_existing``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
import pytest

from bidsmgr.cli.convert import (
    CollisionAbort,
    _log_existing_subject_summary,
    _merge_commit,
)


def _staging(tmp_path: Path, files: dict[str, str]) -> Path:
    s = tmp_path / "staging" / "sub-001"
    for rel, content in files.items():
        p = s / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return s


def _target(tmp_path: Path, files: dict[str, str]) -> Path:
    t = tmp_path / "out" / "sub-001"
    for rel, content in files.items():
        p = t / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content)
    return t


def _backups(target: Path) -> list[Path]:
    return list((target.parent / ".bidsmgr" / "backup").glob("sub-001_*"))


def test_new_subject_moves_in_wholesale(tmp_path: Path):
    s = _staging(tmp_path, {"anat/sub-001_T1w.nii.gz": "T1"})
    target = tmp_path / "out" / "sub-001"  # absent
    added, replaced, kept = _merge_commit(s, target, on_existing="skip")
    assert (added, replaced, kept) == (1, 0, 0)
    assert (target / "anat" / "sub-001_T1w.nii.gz").read_text() == "T1"


def test_skip_adds_new_keeps_colliding(tmp_path: Path):
    s = _staging(tmp_path, {
        "ses-post/anat/sub-001_ses-post_T1w.nii.gz": "new",   # new session
        "ses-pre/anat/sub-001_ses-pre_T1w.nii.gz": "STAGED",  # collides
    })
    target = _target(tmp_path, {"ses-pre/anat/sub-001_ses-pre_T1w.nii.gz": "EXISTING"})
    added, replaced, kept = _merge_commit(s, target, on_existing="skip")
    assert (added, replaced, kept) == (1, 0, 1)
    assert (target / "ses-post/anat/sub-001_ses-post_T1w.nii.gz").read_text() == "new"
    assert (target / "ses-pre/anat/sub-001_ses-pre_T1w.nii.gz").read_text() == "EXISTING"
    assert _backups(target) == []


def test_replace_backs_up_and_replaces_colliding(tmp_path: Path):
    s = _staging(tmp_path, {"anat/sub-001_T1w.nii.gz": "NEW"})
    target = _target(tmp_path, {"anat/sub-001_T1w.nii.gz": "OLD"})
    added, replaced, kept = _merge_commit(s, target, on_existing="replace")
    assert (added, replaced, kept) == (0, 1, 0)
    assert (target / "anat/sub-001_T1w.nii.gz").read_text() == "NEW"
    backups = _backups(target)
    assert len(backups) == 1
    assert (backups[0] / "anat/sub-001_T1w.nii.gz").read_text() == "OLD"


def test_update_keeps_identical_replaces_changed(tmp_path: Path):
    s = _staging(tmp_path, {
        "anat/same.nii.gz": "SAME",
        "anat/diff.nii.gz": "NEW",
    })
    target = _target(tmp_path, {
        "anat/same.nii.gz": "SAME",   # identical -> kept
        "anat/diff.nii.gz": "OLD",    # different -> replaced
    })
    added, replaced, kept = _merge_commit(s, target, on_existing="update")
    assert (added, replaced, kept) == (0, 1, 1)
    assert (target / "anat/diff.nii.gz").read_text() == "NEW"
    assert (target / "anat/same.nii.gz").read_text() == "SAME"
    # Only the changed file is backed up.
    backups = _backups(target)
    assert len(backups) == 1
    assert (backups[0] / "anat/diff.nii.gz").read_text() == "OLD"
    assert not (backups[0] / "anat/same.nii.gz").exists()


def test_error_aborts_without_moving_anything(tmp_path: Path):
    s = _staging(tmp_path, {
        "ses-post/new.nii.gz": "new",        # would be a safe add
        "ses-pre/clash.nii.gz": "STAGED",    # collides
    })
    target = _target(tmp_path, {"ses-pre/clash.nii.gz": "EXISTING"})
    with pytest.raises(CollisionAbort):
        _merge_commit(s, target, on_existing="error")
    # Nothing moved: existing untouched, the safe-add NOT committed.
    assert (target / "ses-pre/clash.nii.gz").read_text() == "EXISTING"
    assert not (target / "ses-post/new.nii.gz").exists()


def test_error_proceeds_when_no_collision(tmp_path: Path):
    s = _staging(tmp_path, {"ses-post/new.nii.gz": "new"})
    target = _target(tmp_path, {"ses-pre/old.nii.gz": "old"})
    added, replaced, kept = _merge_commit(s, target, on_existing="error")
    assert (added, replaced, kept) == (1, 0, 0)
    assert (target / "ses-post/new.nii.gz").read_text() == "new"
    assert (target / "ses-pre/old.nii.gz").read_text() == "old"


def test_preflight_summary_flags_existing_subjects(tmp_path: Path, caplog):
    bids_root = tmp_path / "ds"
    (bids_root / "sub-001").mkdir(parents=True)  # already present
    df = pd.DataFrame({"participant_id": ["sub-001", "sub-002"]})
    with caplog.at_level(logging.INFO, logger="bidsmgr.cli.convert"):
        _log_existing_subject_summary(bids_root, df, "skip")
    msg = " ".join(r.getMessage() for r in caplog.records)
    assert "already present" in msg and "sub-001" in msg
    assert "1 new" in msg  # sub-002 is new


# ---------------------------------------------------------------------------
# A series already converted under another name is not written again
# ---------------------------------------------------------------------------

def _sidecar(uid: str) -> str:
    import json

    return json.dumps({"SeriesInstanceUID": uid, "EchoTime": 0.03})


def test_a_renamed_series_is_not_written_a_second_time(tmp_path: Path, caplog):
    """A re-scan named the same series run-2 instead of run-1 (or a new
    default renamed it): the name-by-name merge would add a second copy."""
    target = _target(tmp_path, {
        "func/sub-001_task-a_run-1_bold.nii.gz": "OLD",
        "func/sub-001_task-a_run-1_bold.json": _sidecar("1.2.3"),
    })
    s = _staging(tmp_path, {
        "func/sub-001_task-a_run-2_bold.nii.gz": "SAME DATA",
        "func/sub-001_task-a_run-2_bold.json": _sidecar("1.2.3"),
        "anat/sub-001_T1w.nii.gz": "T1",
        "anat/sub-001_T1w.json": _sidecar("9.9.9"),
    })
    with caplog.at_level(logging.WARNING):
        added, replaced, kept = _merge_commit(s, target, on_existing="skip")
    assert (added, replaced, kept) == (2, 0, 2)
    assert not (target / "func/sub-001_task-a_run-2_bold.nii.gz").exists()
    assert (target / "anat/sub-001_T1w.nii.gz").exists()
    assert "func/sub-001_task-a_run-1_bold" in caplog.text
    assert "Rename them in the Editor" in caplog.text


def test_the_same_name_is_an_ordinary_collision(tmp_path: Path):
    target = _target(tmp_path, {"func/sub-001_task-a_bold.json": _sidecar("1.2.3")})
    s = _staging(tmp_path, {"func/sub-001_task-a_bold.json": _sidecar("1.2.3")})
    assert _merge_commit(s, target, on_existing="skip") == (0, 0, 1)


def test_replace_writes_it_anyway_and_says_so(tmp_path: Path, caplog):
    target = _target(tmp_path, {"func/sub-001_task-a_run-1_bold.json": _sidecar("1.2.3")})
    s = _staging(tmp_path, {"func/sub-001_task-a_run-2_bold.json": _sidecar("1.2.3")})
    with caplog.at_level(logging.WARNING):
        assert _merge_commit(s, target, on_existing="replace") == (1, 0, 0)
    assert (target / "func/sub-001_task-a_run-2_bold.json").exists()
    assert "written under a new name" in caplog.text


def test_error_refuses_a_renamed_series(tmp_path: Path):
    target = _target(tmp_path, {"func/sub-001_task-a_run-1_bold.json": _sidecar("1.2.3")})
    s = _staging(tmp_path, {"func/sub-001_task-a_run-2_bold.json": _sidecar("1.2.3")})
    with pytest.raises(CollisionAbort, match="already in the dataset under another name"):
        _merge_commit(s, target, on_existing="error")


def test_an_anonymised_dataset_is_recognised_through_its_pseudonyms(tmp_path: Path):
    from bidsmgr.anonymise import state as anon_state

    root = tmp_path / "out"
    st = anon_state.State()
    (root / anon_state.STATE_FILE).parent.mkdir(parents=True)
    (root / anon_state.STATE_FILE).write_text(st.to_json())
    target = _target(tmp_path, {"func/sub-001_task-a_run-1_bold.json": _sidecar(st.uid("1.2.3"))})
    s = _staging(tmp_path, {"func/sub-001_task-a_run-2_bold.json": _sidecar("1.2.3")})
    assert _merge_commit(s, target, on_existing="skip") == (0, 0, 1)
    assert not (target / "func/sub-001_task-a_run-2_bold.json").exists()


def test_one_series_split_into_several_files_keeps_each_of_its_names(tmp_path: Path):
    """Echoes of one series share its UID; the same names are collisions,
    not renamed copies."""
    target = _target(tmp_path, {f"anat/sub-001_echo-{e}_MEGRE.json": _sidecar("1.2.3")
                                for e in (1, 2)})
    s = _staging(tmp_path, {f"anat/sub-001_echo-{e}_MEGRE.json": _sidecar("1.2.3")
                            for e in (1, 2)})
    assert _merge_commit(s, target, on_existing="skip") == (0, 0, 2)
