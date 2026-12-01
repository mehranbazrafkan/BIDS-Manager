"""Pure-data types emitted by inventory scanners.

Reference: architecture.md §2.1.

``InventoryRow`` is the modality-agnostic record produced by every
per-modality scanner. The classifier consumes it; the planner consumes
classifications produced from it.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["mri", "eeg", "meg", "ieeg", "pet", "physio", "nirs", "unknown"]


class InventoryRow(BaseModel):
    """One row per discovered recording, regardless of modality.

    ``raw_metadata`` is whatever the scanner extracted (DICOM headers, mne
    raw.info, EDF header, …). It is the evidence pool for downstream
    classification and identity inference (architecture.md §4).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    row_id: UUID = Field(default_factory=uuid4)
    modality: Modality = "unknown"
    source: Path
    raw_metadata: dict[str, Any] = Field(default_factory=dict)
    n_files: int = 0
    discovered_at: datetime = Field(default_factory=datetime.utcnow)

    # Identity hints filled by inventory scanners. The planner / GUI may
    # override these; the originals stay in ``raw_metadata``.
    subject_hint: Optional[str] = None
    session_hint: Optional[str] = None
    task_hint: Optional[str] = None
    series_uid: Optional[str] = None  # MRI-specific but cheap to keep here.
    series_description: Optional[str] = None
    acq_time: Optional[str] = None  # for cross-row run ordering
    sequence_kind: Optional[str] = None  # legacy regex label (T1w, bold, …)
    image_type: Optional[str] = None  # third DICOM ImageType element (M / P / ND / …)


#: Repetition verdicts (``cli.scan._detect_aborts``) that leave their row out
#: of the conversion: a stopped attempt, a second copy of one series, a
#: by-product. Here, not in the scan command, for the same reason as below.
EXCLUDING_REPEATS = frozenset({"suspected_abort", "trivial", "duplicate"})
#: The verdicts worth a look, highlighted together in the table ("Highlight
#: repeats"): stopped, copied, and complete-but-redone (kept).
FLAGGED_REPEATS = frozenset({"suspected_abort", "repeated", "duplicate"})

#: How the note of an uncorrected reconstruction left out by the setting
#: begins (``classifier.qmri.name_uncorrected``); the conversion counts the
#: rows that carry it among the recordings the scan left out.
UNCORRECTED_ISSUE_TOKEN = "uncorrected: a reconstruction without distortion correction"

#: The note a series with no pixel data carries (``cli.scan`` writes it,
#: the GUI keys its "not an image" state on the token). Here, not in the
#: scan command, so reading it costs the GUI no import of the scanner.
NONIMAGE_ISSUE_TOKEN = "non-image series"
NONIMAGE_ISSUE = (
    "non-image series: the DICOM headers carry no pixel data "
    "(Rows/Columns absent), so dcm2niix cannot convert it to NIfTI. "
    "This is typically a scanner-derived object such as a Siemens "
    "diffusion TENSOR map. Excluded from conversion."
)

__all__ = ["EXCLUDING_REPEATS", "FLAGGED_REPEATS", "InventoryRow", "Modality", "NONIMAGE_ISSUE",
           "NONIMAGE_ISSUE_TOKEN", "UNCORRECTED_ISSUE_TOKEN"]
