"""The dataset history names files with ``/`` on every system.

On Windows ``relative()`` used to write ``str(path)``, so every record held
backslashes (``sub-01\\anat\\new.txt``): the Undo menu showed them, and a history
written on Windows could not be undone on macOS or Linux, where a backslash is
part of a file name (CROSS_PLATFORM 1.1: a path written into data is POSIX).
Found on the Windows laptop, 2026-11-24 (``active/CROSS_PLATFORM_TESTBENCH.md``).
"""

from __future__ import annotations

import json
from pathlib import Path

from bidsmgr.project.operations import (
    OPERATIONS_LOG,
    begin_operation,
    peek_undo,
    read_log,
    record_path,
    relative,
    undo_last,
)


def _dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    (root / "sub-01" / "anat").mkdir(parents=True)
    (root / "sub-01" / "anat" / "old.txt").write_text("moving\n")
    (root / "sub-01" / "anat" / "a.json").write_text('{"x": 1}\n')
    return root


def _rename_and_edit(root: Path) -> None:
    with begin_operation(root, "Rename and edit") as op:
        op.rename(root / "sub-01" / "anat" / "old.txt", root / "sub-01" / "anat" / "new.txt")
        op.write_json(root / "sub-01" / "anat" / "a.json", {"x": 2})


def test_a_recorded_path_uses_forward_slashes(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    assert relative(root, root / "sub-01" / "anat" / "a.json") == "sub-01/anat/a.json"
    _rename_and_edit(root)
    record = read_log(root)[-1]
    paths = [c["path"] for c in record["children"]] + [c["origin"] for c in record["children"]
                                                       if c.get("origin")]
    assert paths and all("\\" not in p for p in paths)
    assert all("\\" not in key for key in record.get("after", {}))


def test_a_history_written_on_windows_is_undone_here(tmp_path: Path) -> None:
    root = _dataset(tmp_path)
    _rename_and_edit(root)
    log_path = root / OPERATIONS_LOG
    record = json.loads(log_path.read_text().splitlines()[-1])
    # What a Windows machine wrote before the fix: every separator a backslash.
    for child in record["children"]:
        for key in ("path", "origin"):
            if child.get(key):
                child[key] = child[key].replace("/", "\\")
    record["after"] = {k.replace("/", "\\"): v for k, v in record.get("after", {}).items()}
    log_path.write_text(json.dumps(record) + "\n")

    step = peek_undo(root, check=True)
    assert set(step.files) == {"sub-01/anat/new.txt", "sub-01/anat/old.txt", "sub-01/anat/a.json"}
    assert step.changed_since == ()
    undo_last(root)
    assert (root / "sub-01" / "anat" / "old.txt").read_text() == "moving\n"
    assert not (root / "sub-01" / "anat" / "new.txt").exists()
    assert json.loads((root / "sub-01" / "anat" / "a.json").read_text()) == {"x": 1}


def test_record_path_leaves_a_posix_record_alone() -> None:
    assert record_path("sub-01/anat/a.json") == "sub-01/anat/a.json"
    assert record_path("sub-01\\anat\\a.json") == "sub-01/anat/a.json"
    assert record_path("a.json") == "a.json"
    assert record_path("") == ""
