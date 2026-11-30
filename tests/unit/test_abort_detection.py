"""Unit tests for ``cli.scan._detect_aborts`` and ``_has_design_marker``.

Heuristic (architecture.md §4.1, abort detection):

* ``isolated`` — singleton group.
* ``trivial`` — n_files ≤ 2 AND a same-name companion in the group has
  at least 10× more files (likely Phoenix mosaic / MoCo summary /
  derivative output).
* ``planned`` — intentional repeat (default for non-trivial members of a
  multi-row group).
* ``suspected_abort`` — stopped: fewer volumes than the protocol planned,
  or (same SeriesDescription AND image_type, started again within the redo
  window, no design marker) fewer volumes or files than the redo. Left out.
* ``repeated`` — the same redo, but the earlier attempt is complete: kept
  and flagged (the setting ``complete_redo`` can leave it out instead).
* ``duplicate`` — one series (UID and image type) twice in one kind.

Changed 2026-11-30 (best practice agreed with the user): a COMPLETE attempt
redone soon after used to be excluded as ``suspected_abort`` (tested here
as "the user's primary case"); it is now kept and flagged, because only the
person who ran the study knows whether it was repeated for a reason.
"""

from __future__ import annotations

from pathlib import Path

from bidsmgr.classifier.acquisition.config import ClassifierConfig
from bidsmgr.classifier.acquisition.features import SeriesFeatures
from bidsmgr.classifier.types import Classification
from bidsmgr.cli.scan import _detect_aborts, _has_design_marker, _normalize_runs
from bidsmgr.inventory.types import InventoryRow


def _row(
    *,
    n_files=100,
    acq_time="120000",
    subject="001",
    session="pre",
    series_description="task-foo_bold",
    image_type="M",
    uid=None,
    folder="",
    index=0,
) -> InventoryRow:
    return InventoryRow(
        modality="mri",
        source=Path("/tmp/x"),
        subject_hint=subject,
        session_hint=session,
        n_files=n_files,
        acq_time=acq_time,
        series_description=series_description,
        image_type=image_type,
        series_uid=uid,
        raw_metadata={"source_folder": folder, "df_index": index},
    )


def _cls(row: InventoryRow, **entities) -> Classification:
    return Classification(
        row_id=row.row_id, classifier="test",
        datatype="func", suffix="bold",
        candidate_entities={"task": "foo", **entities},
        confidence=0.5,
    )


# ---------------------------------------------------------------------------
# Design-marker detector
# ---------------------------------------------------------------------------


def test_design_marker_detects_run():
    assert _has_design_marker("task-foo_run-01_bold")
    assert _has_design_marker("task-foo_run-1_bold")
    assert _has_design_marker("task-foo_run01_bold")


def test_design_marker_detects_split_part():
    assert _has_design_marker("task-foo_split-1_bold")
    assert _has_design_marker("task-foo_part-2_bold")


def test_design_marker_no_match_on_name_without_index():
    assert not _has_design_marker("cmrr_mbep2d_1p25_fMRI_PA")
    assert not _has_design_marker("nc_epi3d_v3u_1seg_96part_AP")
    assert not _has_design_marker("MPRAGE")


# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------


def test_singleton_is_isolated():
    r = _row()
    chosen = {r.row_id.hex: _cls(r)}
    verdicts = _detect_aborts([r], chosen)
    assert verdicts[r.row_id.hex] == "isolated"


def test_design_marker_in_name_skips_abort_detection():
    """Operator-encoded ``run-N`` is intent — never flag as abort."""
    r1 = _row(series_description="task-foo_run-01_bold", n_files=200, acq_time="120000")
    r2 = _row(series_description="task-foo_run-02_bold", n_files=200, acq_time="120030")
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    verdicts = _detect_aborts([r1, r2], chosen)
    assert verdicts[r1.row_id.hex] == "planned"
    assert verdicts[r2.row_id.hex] == "planned"


def test_a_complete_attempt_started_again_soon_is_kept_and_flagged():
    """Both attempts complete: kept and numbered, the earlier flagged."""
    r1 = _row(n_files=200, acq_time="120000", image_type="M")
    r2 = _row(n_files=200, acq_time="120030", image_type="M")  # 30s later, same name+type
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    reasons: dict = {}
    verdicts = _detect_aborts([r1, r2], chosen, reasons=reasons)
    assert verdicts[r1.row_id.hex] == "repeated"
    assert verdicts[r2.row_id.hex] == "planned"
    assert "complete (200 files against 200 in the redo)" in reasons[r1.row_id.hex]
    assert "30 s later" in reasons[r1.row_id.hex]


def test_the_setting_can_leave_a_complete_earlier_attempt_out():
    r1 = _row(n_files=200, acq_time="120000")
    r2 = _row(n_files=200, acq_time="120030")
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    cfg = ClassifierConfig.model_validate({"runs": {"complete_redo": "leave_out"}})
    verdicts = _detect_aborts([r1, r2], chosen, cfg=cfg)
    assert verdicts[r1.row_id.hex] == "suspected_abort"


def test_a_stopped_attempt_started_again_soon_is_left_out():
    """The technician stopped the first attempt: fewer files than the redo."""
    r1 = _row(n_files=120, acq_time="120000")  # 60 %, below the 90 % tolerance
    r2 = _row(n_files=200, acq_time="120200")
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    reasons: dict = {}
    verdicts = _detect_aborts([r1, r2], chosen, reasons=reasons)
    assert verdicts[r1.row_id.hex] == "suspected_abort"
    assert "stopped (120 files against 200 in the redo)" in reasons[r1.row_id.hex]


def test_two_series_started_at_the_same_moment_are_not_a_redo():
    """One acquisition reconstructed twice (XA30: two series, one start)."""
    r1 = _row(n_files=1, acq_time="120517.0425", uid="1.1")
    r2 = _row(n_files=1, acq_time="120517.0425", uid="1.2")
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    verdicts = _detect_aborts([r1, r2], chosen)
    assert verdicts[r1.row_id.hex] == verdicts[r2.row_id.hex] == "planned"


def test_the_window_is_a_setting():
    r1 = _row(n_files=120, acq_time="120000")
    r2 = _row(n_files=200, acq_time="120200")      # 120 s later
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    cfg = ClassifierConfig.model_validate({"runs": {"redo_window_s": 60}})
    assert _detect_aborts([r1, r2], chosen, cfg=cfg)[r1.row_id.hex] == "planned"


def test_volumes_against_the_plan_decide_where_files_cannot():
    """Enhanced DICOM: one file per series, so the files say nothing."""
    r1 = _row(n_files=1, acq_time="120000", uid="1.1")
    r2 = _row(n_files=1, acq_time="120100", uid="1.2")
    feats = {"1.1": SeriesFeatures(n_volumes=88, planned_volumes=300),
             "1.2": SeriesFeatures(n_volumes=300, planned_volumes=300)}
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    reasons: dict = {}
    verdicts = _detect_aborts([r1, r2], chosen, features=feats, reasons=reasons)
    assert verdicts[r1.row_id.hex] == "suspected_abort"
    assert "88 volumes against 300 in the redo" in reasons[r1.row_id.hex]
    assert verdicts[r2.row_id.hex] == "planned"


def test_a_run_shorter_than_planned_with_no_redo_is_kept():
    """Sina's runs: 2000 measurements planned, the scanner stopped by hand
    when the task ended at about 1100. Every one is a real run."""
    r = _row(n_files=1, uid="1.1")
    feats = {"1.1": SeriesFeatures(n_volumes=1130, planned_volumes=2000)}
    assert _detect_aborts([r], {r.row_id.hex: _cls(r)}, features=feats)[r.row_id.hex] \
        == "isolated"


def test_two_attempts_stopped_by_hand_a_few_volumes_apart_are_both_complete():
    r1 = _row(n_files=1, acq_time="120000", uid="1.1")
    r2 = _row(n_files=1, acq_time="120200", uid="1.2")
    feats = {"1.1": SeriesFeatures(n_volumes=1130, planned_volumes=2000),
             "1.2": SeriesFeatures(n_volumes=1135, planned_volumes=2000)}
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    assert _detect_aborts([r1, r2], chosen, features=feats)[r1.row_id.hex] == "repeated"


def test_the_plan_decides_when_the_redo_has_no_volume_count():
    r1 = _row(n_files=1, acq_time="120000", uid="1.1")
    r2 = _row(n_files=1, acq_time="120100", uid="1.2")
    feats = {"1.1": SeriesFeatures(n_volumes=88, planned_volumes=300)}
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    reasons: dict = {}
    assert _detect_aborts([r1, r2], chosen, features=feats, reasons=reasons)[r1.row_id.hex] \
        == "suspected_abort"
    assert "88 of 300 planned volumes" in reasons[r1.row_id.hex]


def test_the_plan_is_trusted_only_for_bold():
    """Diffusion protocols count repeats of a whole set of directions."""
    r1 = _row(n_files=1, acq_time="120000", uid="1.1", series_description="dwi")
    r2 = _row(n_files=1, acq_time="120100", uid="1.2", series_description="dwi")
    # Read as a BOLD plan, 65 of 130 would be "stopped"; for diffusion it is
    # not a plan of volumes, and the redo's count is unknown, so the files
    # decide (equal here): complete.
    feats = {"1.1": SeriesFeatures(n_volumes=65, planned_volumes=130)}
    chosen = {r.row_id.hex: Classification(row_id=r.row_id, classifier="t", datatype="dwi",
                                           suffix="dwi", candidate_entities={}, confidence=0.5)
              for r in (r1, r2)}
    assert _detect_aborts([r1, r2], chosen, features=feats)[r1.row_id.hex] == "repeated"


def test_one_series_twice_is_a_duplicate_and_the_first_folder_is_kept():
    """sub-024 of the vendor sets: a Philips study exported twice."""
    classic = _row(uid="1.2.3", folder="b_classic", index=1)
    enhanced = _row(uid="1.2.3", folder="a_enhanced", index=2)
    chosen = {classic.row_id.hex: _cls(classic), enhanced.row_id.hex: _cls(enhanced)}
    reasons: dict = {}
    verdicts = _detect_aborts([classic, enhanced], chosen, reasons=reasons)
    assert verdicts[enhanced.row_id.hex] == "planned"
    assert verdicts[classic.row_id.hex] == "duplicate"
    assert "a_enhanced" in reasons[classic.row_id.hex]
    chosen = _normalize_runs([classic, enhanced], chosen, verdicts)
    assert "run" not in chosen[classic.row_id.hex].candidate_entities
    assert "run" not in chosen[enhanced.row_id.hex].candidate_entities


def _sbref(row: InventoryRow) -> Classification:
    return Classification(row_id=row.row_id, classifier="test", datatype="func",
                          suffix="sbref", candidate_entities={"task": "foo"}, confidence=0.5)


def test_an_sbref_goes_with_its_run():
    """The reference of a stopped attempt is left out with it, and the kept
    reference takes its run's number."""
    ref1 = _row(n_files=1, acq_time="120000", series_description="task-foo_sbref")
    run1 = _row(n_files=120, acq_time="120005")
    ref2 = _row(n_files=1, acq_time="120200", series_description="task-foo_sbref")
    run2 = _row(n_files=200, acq_time="120205")
    ref3 = _row(n_files=1, acq_time="121500", series_description="task-foo_sbref")
    run3 = _row(n_files=200, acq_time="121505")
    rows = [ref1, run1, ref2, run2, ref3, run3]
    chosen = {r.row_id.hex: (_sbref(r) if "sbref" in r.series_description else _cls(r))
              for r in rows}
    reasons: dict = {}
    verdicts = _detect_aborts(rows, chosen, reasons=reasons)
    assert verdicts[run1.row_id.hex] == "suspected_abort"
    assert verdicts[ref1.row_id.hex] == "suspected_abort"
    assert "reference of a run left out" in reasons[ref1.row_id.hex]
    chosen = _normalize_runs(rows, chosen, verdicts)
    runs = {k: chosen[r.row_id.hex].candidate_entities.get("run")
            for k, r in (("run2", run2), ("ref2", ref2), ("run3", run3), ("ref3", ref3))}
    assert runs == {"run2": "1", "ref2": "1", "run3": "2", "ref3": "2"}


def test_rows_nothing_else_tells_apart_are_numbered_by_where_they_were_read():
    """The last tie-break used to be the row id, new at every scan."""
    for _ in range(5):
        late = _row(acq_time="120000", folder="b", index=2)
        early = _row(acq_time="120000", folder="a", index=1)
        rows = [late, early]
        chosen = {r.row_id.hex: _cls(r) for r in rows}
        chosen = _normalize_runs(rows, chosen, {})
        assert chosen[early.row_id.hex].candidate_entities["run"] == "1"
        assert chosen[late.row_id.hex].candidate_entities["run"] == "2"


def test_magnitude_phase_pair_is_NOT_abort():
    """One acquisition outputting M and P should not be flagged as redo of itself.

    This was the false-positive reported by the user — different image_type
    means different physical sub-output of the same acquisition.
    """
    mag = _row(n_files=200, acq_time="120000", image_type="M")
    phase = _row(n_files=200, acq_time="120030", image_type="P")
    chosen = {mag.row_id.hex: _cls(mag), phase.row_id.hex: _cls(phase)}
    verdicts = _detect_aborts([mag, phase], chosen)
    assert verdicts[mag.row_id.hex] == "planned"
    assert verdicts[phase.row_id.hex] == "planned"


def test_trivial_one_file_with_large_same_name_companion():
    """1-file Phoenix mosaic next to 132-file actual run → trivial."""
    derivative = _row(n_files=1, acq_time="120000", image_type="M")
    actual = _row(n_files=132, acq_time="120020", image_type="M")
    chosen = {derivative.row_id.hex: _cls(derivative), actual.row_id.hex: _cls(actual)}
    verdicts = _detect_aborts([derivative, actual], chosen)
    assert verdicts[derivative.row_id.hex] == "trivial"
    assert verdicts[actual.row_id.hex] == "planned"
    # And the trivial row never triggers an abort flag on the longer companion.
    assert verdicts[actual.row_id.hex] != "suspected_abort"


def test_two_file_sbref_alone_is_NOT_trivial():
    """SBRef genuinely has 1-2 files; without a much larger same-name companion
    it must stay ``planned`` (not ``trivial``) so the GUI keeps it convertible.
    """
    sbref1 = _row(n_files=2, acq_time="120000", image_type="M",
                  series_description="task-foo_sbref")
    sbref2 = _row(n_files=2, acq_time="121000", image_type="M",
                  series_description="task-foo_sbref")
    chosen = {
        sbref1.row_id.hex: Classification(
            row_id=sbref1.row_id, classifier="test", datatype="func", suffix="sbref",
            candidate_entities={"task": "foo"}, confidence=0.5,
        ),
        sbref2.row_id.hex: Classification(
            row_id=sbref2.row_id, classifier="test", datatype="func", suffix="sbref",
            candidate_entities={"task": "foo"}, confidence=0.5,
        ),
    }
    verdicts = _detect_aborts([sbref1, sbref2], chosen)
    assert verdicts[sbref1.row_id.hex] != "trivial"
    assert verdicts[sbref2.row_id.hex] != "trivial"


def test_short_acquisition_far_in_time_is_planned_not_abort():
    """5 minutes is outside the redo window — different planned attempts."""
    r1 = _row(n_files=200, acq_time="120000", image_type="M")
    r2 = _row(n_files=200, acq_time="121000", image_type="M")  # 10 min later
    chosen = {r1.row_id.hex: _cls(r1), r2.row_id.hex: _cls(r2)}
    verdicts = _detect_aborts([r1, r2], chosen)
    assert verdicts[r1.row_id.hex] == "planned"
    assert verdicts[r2.row_id.hex] == "planned"


def test_normalize_runs_excludes_aborts_and_trivials():
    """Stopped attempts and by-products must not consume a ``run-N`` number."""
    abort = _row(n_files=150, acq_time="120000", image_type="M")
    redo = _row(n_files=200, acq_time="120030", image_type="M")
    derivative = _row(n_files=1, acq_time="120000", image_type="M")
    rows = [abort, redo, derivative]
    chosen = {r.row_id.hex: _cls(r) for r in rows}
    verdicts = _detect_aborts(rows, chosen)
    assert verdicts[abort.row_id.hex] == "suspected_abort"
    assert verdicts[derivative.row_id.hex] == "trivial"

    chosen = _normalize_runs(rows, chosen, verdicts)
    # redo stands alone in run-numbering → no run entity.
    assert "run" not in chosen[abort.row_id.hex].candidate_entities
    assert "run" not in chosen[derivative.row_id.hex].candidate_entities
    assert "run" not in chosen[redo.row_id.hex].candidate_entities


def test_repeated_runs_are_numbered():
    first = _row(n_files=200, acq_time="120000")
    again = _row(n_files=200, acq_time="120030")
    rows = [first, again]
    chosen = {r.row_id.hex: _cls(r) for r in rows}
    verdicts = _detect_aborts(rows, chosen)
    chosen = _normalize_runs(rows, chosen, verdicts)
    assert chosen[first.row_id.hex].candidate_entities["run"] == "1"
    assert chosen[again.row_id.hex].candidate_entities["run"] == "2"


def test_three_attempts_two_stopped_only_the_last_is_kept():
    """Operator stops twice within the window, the third runs through."""
    a1 = _row(n_files=80, acq_time="120000", image_type="M")
    a2 = _row(n_files=140, acq_time="120100", image_type="M")
    a3 = _row(n_files=200, acq_time="120200", image_type="M")
    chosen = {r.row_id.hex: _cls(r) for r in [a1, a2, a3]}
    verdicts = _detect_aborts([a1, a2, a3], chosen)
    assert verdicts[a1.row_id.hex] == "suspected_abort"
    assert verdicts[a2.row_id.hex] == "suspected_abort"
    assert verdicts[a3.row_id.hex] == "planned"


def test_short_first_attempt_is_NOT_abort_only_complete_redos_count():
    """If the earlier attempt is a 1-file derivative, it's trivial — not an abort.

    A by-product is judged before the redos, so it is never compared with
    the series it came from.
    """
    derivative = _row(n_files=1, acq_time="120000", image_type="M")
    actual = _row(n_files=200, acq_time="120030", image_type="M")
    chosen = {derivative.row_id.hex: _cls(derivative), actual.row_id.hex: _cls(actual)}
    verdicts = _detect_aborts([derivative, actual], chosen)
    assert verdicts[derivative.row_id.hex] == "trivial"
    assert verdicts[actual.row_id.hex] != "suspected_abort"
