"""An ASL reference scan named by what it is, without a forbidden count.

Siemens dcm_qa_asl (pCASL_loft): series ``fmap-epi_acq-asl_dir-pa`` is a
two-volume reference with the opposite phase encoding, every post-labeling
delay 0. dcm2niix 1.0.20261029 guesses it ``perf/asl`` and writes
``TotalAcquiredPairs: 0``, which BIDS forbids; BIDS Manager followed the
guess, because the ``acq-asl`` label in its ReproIn name read as "the name
says ASL". A ReproIn name's ``<datatype>-<suffix>`` head is the operator
stating the answer (2026-11-30, phase 1b).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from bidsmgr.classifier.acquisition.engine import rulebook, score
from bidsmgr.classifier.acquisition.features import SeriesFeatures


def _best(f: SeriesFeatures) -> str:
    verdict = score(f)
    return max(verdict.scores, key=verdict.scores.get)


def test_every_name_in_the_rulebook_has_its_reproin_head() -> None:
    book = rulebook()
    for name, candidate in book["candidates"].items():
        if name.startswith("exclude/"):
            continue
        datatype, suffix = name.split("/", 1)
        assert any(e.get("pattern") == f"^ {datatype} {suffix.lower()} "
                   for e in candidate["evidence"]), name


def test_a_reproin_reference_is_an_epi_fieldmap_even_with_asl_in_a_label() -> None:
    f = SeriesFeatures(description="fmap-epi_acq-asl_dir-pa", protocol="fmap-epi_acq-asl_dir-pa",
                       dicom_modality="MR", n_volumes=2, acquisition_type="3D",
                       image_type=["ORIGINAL", "PRIMARY", "M", "NONE"], pe_axis="COL")
    assert _best(f) == "fmap/epi"


def test_the_asl_run_beside_it_stays_asl() -> None:
    f = SeriesFeatures(description="perf-asl_acq-loft5pld", protocol="perf-asl_acq-loft5pld",
                       dicom_modality="MR", n_volumes=26, acquisition_type="3D",
                       image_type=["ORIGINAL", "PRIMARY", "M", "NONE"], pe_axis="COL")
    assert _best(f) == "perf/asl"


@pytest.mark.parametrize("value, kept", [(0, False), (12, True)])
def test_a_count_the_standard_forbids_is_left_out(tmp_path: Path, value, kept) -> None:
    from bidsmgr.converter.backends.dcm2niix_direct import _drop_forbidden_counts

    side = tmp_path / "sub-01_dir-PA_epi.json"
    side.write_text(json.dumps({"TotalAcquiredPairs": value, "EchoTime": 0.01}))
    _drop_forbidden_counts([side])
    data = json.loads(side.read_text())
    assert ("TotalAcquiredPairs" in data) is kept and data["EchoTime"] == 0.01
