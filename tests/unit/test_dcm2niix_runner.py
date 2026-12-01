"""Running dcm2niix, and naming the exit codes it dies with.

dcm2niix writes nothing to stderr when Windows kills it, so the exit code is
all a log has to go on. Releases before v1.0.20261029 died this way on MR
spectroscopy (``0xC00000FD``, a stack overflow), and BIDS Manager carried its
own Windows build to retry with. The pinned release reserves enough stack and
converts the same series, so there is no retry and no bundled build: one run,
whose result is reported as itself.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest

from bidsmgr.classifier import dcm2niix_bidsguess as bg
from bidsmgr.classifier.dcm2niix_bidsguess import (
    STACK_OVERFLOW_RC,
    find_dcm2niix,
    run_dcm2niix,
)

_REPO = Path(bg.__file__).resolve().parents[2]


class _Result:
    def __init__(self, returncode: int) -> None:
        self.returncode = returncode
        self.stdout = ""
        self.stderr = ""


def _recorder(codes):
    """A subprocess.run stand-in returning ``codes`` in order, recording argv."""
    calls: list[list[str]] = []
    seq = iter(codes)

    def fake(cmd, **kwargs):
        calls.append(list(cmd))
        return _Result(next(seq))

    return fake, calls


@pytest.mark.parametrize("code", [0, 1, 2, STACK_OVERFLOW_RC, STACK_OVERFLOW_RC - (1 << 32), -11])
def test_dcm2niix_runs_once_and_its_result_is_returned(monkeypatch, code) -> None:
    fake, calls = _recorder([code])
    monkeypatch.setattr(bg.subprocess, "run", fake)
    assert run_dcm2niix(["dcm2niix", "-o", "out", "in"]).returncode == code
    assert calls == [["dcm2niix", "-o", "out", "in"]]


def test_no_dcm2niix_of_our_own_is_shipped() -> None:
    assert not (_REPO / "bidsmgr" / "vendor" / "dcm2niix_win").exists()
    pyproject = (_REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "dcm2niix_win" not in pyproject
    assert not hasattr(bg, "vendored_dcm2niix")


@pytest.mark.skipif(os.name != "nt", reason="the stack reserve is a Windows PE header field")
def test_the_pinned_windows_build_reserves_enough_stack() -> None:
    """16,388,608 bytes overflowed on Siemens spectroscopy; 16,777,216 was
    measured to convert it. Releases from v1.0.20261029 reserve more."""
    data = find_dcm2niix().read_bytes()
    pe = struct.unpack_from("<I", data, 0x3C)[0]
    assert data[pe:pe + 4] == b"PE\0\0"
    reserve = struct.unpack_from("<Q", data, pe + 24 + 72)[0]
    assert reserve >= 16_777_216, f"dcm2niix reserves only {reserve:,} bytes of stack"


class TestTheExitCodeIsNamed:
    @pytest.mark.parametrize("rc", [0xC00000FD, 0xC00000FD - (1 << 32)])
    def test_a_stack_overflow_is_recognised(self, rc) -> None:
        """Whichever sign it arrives in."""
        assert "0xC00000FD" in bg._exit_hint(rc)
        assert "stack overflow" in bg._exit_hint(rc)
        assert "1.0.20261029" in bg._exit_hint(rc)

    def test_the_path_failure_is_a_different_code(self) -> None:
        assert "MAX_PATH" in bg._exit_hint(0xC0000409)
        assert "MAX_PATH" not in bg._exit_hint(0xC00000FD)

    def test_a_missing_dll_is_named(self) -> None:
        assert "DLL" in bg._exit_hint(0xC0000135)

    @pytest.mark.parametrize("rc,word", [(-11, "SIGSEGV"), (-6, "SIGABRT")])
    def test_posix_signals_survive_the_mask(self, rc, word) -> None:
        """Masking to 32 bits first would turn -11 into 4294967285."""
        assert word in bg._exit_hint(rc)

    @pytest.mark.parametrize("rc", [0, 1, 2])
    def test_an_ordinary_code_gets_no_note(self, rc) -> None:
        assert bg._exit_hint(rc) == ""
