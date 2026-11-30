"""Recordings the scan left out are said, and kept in sourcedata/ when asked.

A stopped run, a short by-product of a run and an uncorrected reconstruction
are left out by the scan's judgement, not the user's (plan 2c.2 point 5,
phase 1b). The conversion says how many and of what kind, and where their
source files are; with ``--sourcedata`` they are kept there with the rest,
so nothing is lost on a guess. A row the user unticked, and a duplicate (a
second copy of a series that IS converted), are not counted.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from bidsmgr.cli.convert import (
    ConvertSummary,
    describe_left_out,
    left_out_kind,
    run_convert,
)
from bidsmgr.inventory.types import UNCORRECTED_ISSUE_TOKEN
from tests.fixtures.dicoms import write_mr_series


@pytest.mark.parametrize("row, kind", [
    ({"include": "1", "repetition_type": "suspected_abort"}, ""),
    ({"include": "0", "repetition_type": "suspected_abort"}, "suspected_abort"),
    ({"include": "0", "repetition_type": "trivial"}, "trivial"),
    ({"include": "0", "repetition_type": "duplicate"}, ""),
    ({"include": "0", "repetition_type": "repeated"}, ""),
    ({"include": "0", "repetition_type": "",
      "issues": f"x | {UNCORRECTED_ISSUE_TOKEN} of dwi; left out"}, "uncorrected"),
    ({"include": "0", "repetition_type": "", "issues": ""}, ""),
    ({"include": "1", "issues": UNCORRECTED_ISSUE_TOKEN}, ""),
])
def test_why_the_scan_left_a_row_out(row, kind) -> None:
    assert left_out_kind(pd.Series(row)) == kind


def test_the_kinds_are_counted_in_words() -> None:
    assert describe_left_out({"suspected_abort": 1}) == "1 stopped run"
    assert describe_left_out({"uncorrected": 2, "suspected_abort": 3}) == (
        "3 stopped runs and 2 uncorrected reconstructions")
    assert describe_left_out({"trivial": 1, "suspected_abort": 1, "uncorrected": 1}) == (
        "1 stopped run, 1 short by-product of a run and 1 uncorrected reconstruction")
    assert describe_left_out({}) == ""


def test_the_note_says_where_the_source_is() -> None:
    assert ConvertSummary().left_out_note() == ""
    none = ConvertSummary(left_out={"suspected_abort": 2}).left_out_note()
    assert "2 stopped runs" in none and "stay where they were scanned" in none
    assert none.endswith("choose Settings > Convert > Keep in sourcedata/.")
    cli = ConvertSummary(left_out={"suspected_abort": 2}).left_out_note("convert with --sourcedata")
    assert cli.endswith("to keep a copy in the dataset, convert with --sourcedata.")
    some = ConvertSummary(left_out={"suspected_abort": 2}, left_out_kept=1).left_out_note()
    assert "1 of them kept in sourcedata/" in some
    every = ConvertSummary(left_out={"suspected_abort": 2}, left_out_kept=2).left_out_note()
    assert every.endswith("kept in sourcedata/.") and "Settings" not in every


def _inventory(tmp_path: Path) -> tuple[Path, dict[str, list[Path]]]:
    """Three series scanned; the scan's verdict on one and the user's on
    another written into the table, as the scan and the GUI would."""
    from bidsmgr.cli.scan import run_scan

    raw = tmp_path / "raw"
    files = {
        "t1": write_mr_series(raw / "t1", "1.2.3.1", description="t1_mprage", n_slices=3),
        "t2": write_mr_series(raw / "t2", "1.2.3.2", description="t2_spc", n_slices=3),
        "flair": write_mr_series(raw / "flair", "1.2.3.3", description="flair", n_slices=3),
    }
    inv = tmp_path / "inventory.tsv"
    run_scan(raw, inv, n_jobs=1, dataset="ds")
    df = pd.read_csv(inv, sep="\t", dtype=str, keep_default_na=False)
    by = {d: df.index[df["sequence"] == d][0] for d in ("t2_spc", "flair")}
    df.loc[by["t2_spc"], ["include", "repetition_type"]] = ["0", "suspected_abort"]
    df.loc[by["flair"], "include"] = "0"
    assert all(df.loc[i, "bids_name"] for i in by.values()), "named, only left out"
    df.to_csv(inv, sep="\t", index=False)
    return inv, files


def test_without_a_source_copy_the_summary_says_where_they_are(tmp_path, caplog) -> None:
    pytest.importorskip("dcm2niix")
    inv, _files = _inventory(tmp_path)
    summary = ConvertSummary()
    with caplog.at_level("INFO", logger="bidsmgr.cli.convert"):
        assert run_convert(inv, tmp_path / "bids", summary=summary) == 0
    assert any("The scan left out 1 stopped run" in r.getMessage()
               and "--sourcedata copy" in r.getMessage() for r in caplog.records), "the log says it"
    assert summary.left_out == {"suspected_abort": 1}, "the user's untick is not counted"
    assert summary.left_out_kept == 0
    assert "Keep in sourcedata/" in summary.left_out_note()
    assert not (tmp_path / "bids" / "ds" / "sourcedata").exists()


def test_with_a_source_copy_they_are_kept_there(tmp_path) -> None:
    pytest.importorskip("dcm2niix")
    from bidsmgr.converter import sourcedata as sd

    inv, files = _inventory(tmp_path)
    summary = ConvertSummary()
    out = tmp_path / "bids" / "ds"
    assert run_convert(inv, tmp_path / "bids", sourcedata="copy", summary=summary) == 0
    assert summary.left_out == {"suspected_abort": 1} and summary.left_out_kept == 1
    images = sorted(p.name for p in out.rglob("*.nii.gz") if "sourcedata" not in p.parts)
    assert len(images) == 1, f"only the T1w converted: {images}"
    subject = next((out / "sourcedata").iterdir())
    kept = {Path(k.source).name for k in sd.read_manifest(subject / sd.MANIFEST).values()}
    assert kept == {f.name for f in files["t1"] + files["t2"]}, (
        "the stopped run is kept, the series the user unticked is not")
    assert summary.left_out_note().endswith("kept in sourcedata/.")
