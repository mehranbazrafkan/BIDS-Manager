"""``bidsmgr-convert`` exits 1 when a recording failed.

A recording that fails inside a subject (here: its source file is gone) used
to leave the exit code 0, because only a subject that raised was counted: a
MEG folder converted without ``--raw-root`` failed every recording and the
command still reported success (found 2026-11-24 and 2026-11-30). The GUI's
meaning of ``run_convert``'s return code is unchanged: it still runs its
post-convert steps on what was written.
"""

from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from bidsmgr.cli import convert as cli_convert
from bidsmgr.cli import scan as cli_scan


def _meg_inventory(tmp_path: Path) -> tuple[Path, Path]:
    raw_root = tmp_path / "raw"
    raw_root.mkdir()
    info = mne.create_info(["MEG0111", "MEG0112", "STI101"], 250.0, ["mag", "grad", "stim"])
    raw = mne.io.RawArray(np.zeros((3, 500)), info, verbose="ERROR")
    raw.save(raw_root / "rest_raw.fif", verbose="ERROR")
    tsv = tmp_path / "inv.tsv"
    assert cli_scan.main([str(raw_root), str(tsv), "--no-log-file"]) == 0
    return tsv, raw_root


def test_a_failed_recording_makes_the_command_fail(tmp_path: Path) -> None:
    tsv, raw_root = _meg_inventory(tmp_path)
    df = pd.read_csv(tsv, sep="\t", dtype=str, keep_default_na=False)
    assert (df["datatype"] == "meg").any()
    # The source is gone: the recording fails, the subject still commits.
    (raw_root / "rest_raw.fif").unlink()
    rc = cli_convert.main([str(tsv), str(tmp_path / "out"), "--raw-root", str(raw_root),
                           "--no-log-file"])
    assert rc == 1


def test_run_convert_keeps_the_guis_meaning_and_counts_the_recording(tmp_path: Path) -> None:
    tsv, raw_root = _meg_inventory(tmp_path)
    (raw_root / "rest_raw.fif").unlink()
    summary = cli_convert.ConvertSummary()
    rc = cli_convert.run_convert(tsv, tmp_path / "out", raw_root=raw_root, summary=summary,
                                 write_log=False)
    assert rc == 0
    assert summary.failed_recordings == 1 and summary.failed_subjects == 0


def test_a_clean_conversion_still_exits_0(tmp_path: Path) -> None:
    tsv, raw_root = _meg_inventory(tmp_path)
    rc = cli_convert.main([str(tsv), str(tmp_path / "out"), "--raw-root", str(raw_root),
                           "--no-log-file"])
    assert rc == 0
