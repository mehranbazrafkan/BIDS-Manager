"""Opening an EEG/MEG recording with MNE, the same way everywhere.

``mne.io.read_raw`` refuses a MEGIN recording made with active shielding
(MaxShield / IAS): such a file is meant for MaxFilter, and MNE opens it only
when asked (``allow_maxshield``). The scan listed one as an unreadable format
and left it out (2026-11-30, MNE's ``test_move_anon_raw.fif``), although it is
raw data a dataset keeps, and MaxFilter's output beside it was converted. The
anonymiser already opened FIFs this way; now every reader does. Qt-free.
"""

from __future__ import annotations

from pathlib import Path


def is_fif(path) -> bool:
    return str(path).lower().endswith((".fif", ".fif.gz"))


def open_recording(path, *, preload=False, verbose="ERROR"):
    """``path`` as an MNE Raw, a MaxShield FIF included."""
    import mne

    if is_fif(path):
        return mne.io.read_raw_fif(str(Path(path)), preload=preload, allow_maxshield=True,
                                   verbose=verbose)
    return mne.io.read_raw(str(Path(path)), preload=preload, verbose=verbose)


__all__ = ["is_fif", "open_recording"]
