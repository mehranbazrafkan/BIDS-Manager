"""Names decided by a whole session: quantitative MRI and uncorrected copies.

One series cannot tell whether it is a multi-parameter mapping image (MPM) or
an ordinary multi-echo gradient echo (MEGRE): the images look the same. The
SET decides: several multi-echo GRE protocols in a session, one with the MT
pulse on or named as MPM, are an MPM set (BIDS ``anat/*_MPM``), named the way
the hMRI toolbox and the qMRI-BIDS example expect. A QSM session with two
flip angles and no MT stays MEGRE.

The same goes for the receive-field correction pairs (``fmap/*_RB1COR``: one
image with the head coil, one with the body coil, otherwise identical), for
Siemens ``rf_map`` (``fmap/*_TB1RFM``: an image and a flip-angle map in one
series), and for reconstructions without distortion correction (Siemens
``_ND``), which are named ``rec-nd`` when their corrected twin is there.

Pure functions over the scan's rows, their classifications and the series
features (``classifier.acquisition.features``); Qt-free; called by
``cli.scan.run_scan`` after the classifiers and before the runs are numbered.
Plan: ``QMRI_MEG_TOPOGRAPHY_QC_PLAN.md`` section 3.
"""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Optional

from .. import schema
from ..inventory.types import InventoryRow
from .types import Classification

#: A contrast an MPM set is made of, as named in protocols and in BIDS.
_CONTRASTS = {"pdw": "PDw", "t1w": "T1w", "mtw": "MTw"}
_CONTRAST_RE = re.compile(r"(?:^|[_\-\s])(pdw|t1w|mtw)(?=$|[_\-\s])", re.IGNORECASE)
_MPM_NAME_RE = re.compile(r"(?:^|[_\-\s])mpm(?=$|[_\-\s])", re.IGNORECASE)
_RB1COR_NAME_RE = re.compile(r"rb1cor|b1cor|recv(?:ive)?[_\-\s]?(?:field|bias)", re.IGNORECASE)
_RF_MAP_NAME_RE = re.compile(r"(?:^|[_\-\s])rf[_\-]?map(?=$|[_\-\s])|tb1rfm", re.IGNORECASE)
_BODY_COIL_RE = re.compile(r"\bbody\b|^bc$|^bc[_\-]", re.IGNORECASE)
_ND_NAME_RE = re.compile(r"[_\-\s]ND$", re.IGNORECASE)
#: Siemens' distortion-correction markers: ``ND`` is the image as acquired,
#: ``DIS2D``/``DIS3D`` the same acquisition reconstructed with the gradient
#: non-linearity corrected (``features._distortion_marker``).
_CORRECTED = {"DIS2D", "DIS3D"}


def _features(row: InventoryRow, features: dict):
    for uid in (row.series_uid or "").split("|"):
        if uid in features:
            return features[uid]
    return None


def _names(row: InventoryRow, feats) -> str:
    return " ".join(filter(None, [row.series_description or "",
                                  getattr(feats, "protocol", "") or ""]))


def _session(row: InventoryRow) -> tuple[str, str]:
    return row.subject_hint or "", row.session_hint or ""


def _forced(c: Classification) -> bool:
    """A scan rule the user forced: never renamed here."""
    return c.classifier.startswith("user_hint") and c.confidence >= 0.95


def _note(c: Classification, text: str) -> Classification:
    return c.model_copy(update={"rationale": f"{c.rationale}; {text}" if c.rationale else text})


def _contrast_in(name: str) -> Optional[str]:
    m = _CONTRAST_RE.search(name)
    return _CONTRASTS[m.group(1).lower()] if m else None


def _angle(value) -> Optional[float]:
    try:
        return round(float(value), 1)
    except (TypeError, ValueError):
        return None


def _keep(entities: dict, datatype: str, suffix: str) -> dict:
    """Only the entities the standard allows on this datatype and suffix."""
    allowed = set(schema.allowed_entities(datatype, suffix))
    return {k: v for k, v in entities.items() if k in allowed}


# ---------------------------------------------------------------------------
# MPM
# ---------------------------------------------------------------------------


def _is_multi_echo_gre(feats) -> bool:
    return bool(feats is not None and feats.is_gre and not feats.is_epi
                and len(feats.echo_times or []) >= 2)


def name_mpm_sets(rows: list[InventoryRow], chosen: dict[str, Classification],
                  features: dict) -> dict[str, Classification]:
    """Name the images of each session's MPM set ``anat/..._MPM``.

    A set: the multi-echo GRE series of one session, when one of them has the
    MT pulse on or a name says MPM (without either it is MEGRE, e.g. QSM at
    two flip angles). Each image gets:

    * ``acq-<PDw|T1w|MTw>``: from its name, else from the physics (MT on is
      MTw; of the MT-off angles, the smallest is PDw and the largest T1w);
    * ``flip-<index>``: the set's flip angles in ascending order (an INDEX,
      as BIDS defines it; the angle stays in ``FlipAngle``);
    * ``mt-on`` / ``mt-off``: the MT pulse;
    * no ``part`` unless the set has phase images too (the qMRI example and
      the hMRI toolbox name magnitude images without it).

    ``echo`` is added at conversion, one file per echo.
    """
    rows_by_id = {r.row_id.hex: r for r in rows}
    sets: dict[tuple, list[str]] = defaultdict(list)
    for key, c in chosen.items():
        row = rows_by_id.get(key)
        if row is None or c.skip or _forced(c):
            continue
        if _is_multi_echo_gre(_features(row, features)):
            sets[_session(row)].append(key)
    for members in sets.values():
        feats = {k: _features(rows_by_id[k], features) for k in members}
        names = {k: _names(rows_by_id[k], feats[k]) for k in members}
        if not (any(f.mt for f in feats.values())
                or any(_MPM_NAME_RE.search(n) for n in names.values())):
            continue
        angles = sorted({a for a in (_angle(f.flip_angle) for f in feats.values())
                         if a is not None})
        index = {a: str(i) for i, a in enumerate(angles, start=1)}
        off = sorted({_angle(f.flip_angle) for f in feats.values()
                      if not f.mt and _angle(f.flip_angle) is not None})
        phase = any((f.part or "") == "phase" for f in feats.values())
        shown = ", ".join(f"{a:g}" for a in angles)
        for key in members:
            f, c = feats[key], chosen[key]
            contrast = _contrast_in(names[key])
            if contrast is None:
                if f.mt:
                    contrast = "MTw"
                elif len(off) >= 2 and _angle(f.flip_angle) == off[0]:
                    contrast = "PDw"
                elif len(off) >= 2 and _angle(f.flip_angle) == off[-1]:
                    contrast = "T1w"
            entities = {k: v for k, v in c.candidate_entities.items()
                        if k not in ("acquisition", "part", "run")}
            if phase and c.candidate_entities.get("part"):
                entities["part"] = c.candidate_entities["part"]
            if contrast:
                entities["acquisition"] = contrast
            angle = _angle(f.flip_angle)
            if angle in index:
                entities["flip"] = index[angle]
            entities["mtransfer"] = "on" if f.mt else "off"
            entities = _keep(entities, "anat", "MPM")
            chosen[key] = _note(c.model_copy(update={
                "datatype": "anat", "suffix": "MPM", "candidate_entities": entities,
                "classifier": c.classifier if "+mpm" in c.classifier else c.classifier + "+mpm",
            }), f"MPM: one of a multi-parameter mapping set (flip angles {shown} degrees "
                f"are flip-1..{len(angles)}; MT {'on' if f.mt else 'off'} from the header)")
    return chosen


# ---------------------------------------------------------------------------
# RB1COR
# ---------------------------------------------------------------------------


def _pair_key(row: InventoryRow, feats) -> tuple:
    spacing = getattr(feats, "pixel_spacing", None)
    return (_session(row), _angle(feats.flip_angle), _angle((feats.repetition_time or 0) * 1000),
            tuple(_angle(t) for t in feats.echo_times or []), feats.n_slices,
            _angle(spacing) if spacing is not None else None)


def name_rb1cor_pairs(rows: list[InventoryRow], chosen: dict[str, Classification],
                      features: dict) -> dict[str, Classification]:
    """Name receive-field correction images ``fmap/..._acq-<head|body><contrast>_RB1COR``.

    Single-echo GRE images with identical parameters, some received with the
    body coil and some with the head coil, form the pairs; they belong to a
    session that has an MPM set (named before this) or say RB1COR in their
    name. The contrast is the one in the name, else that of the MPM image
    acquired next.
    """
    rows_by_id = {r.row_id.hex: r for r in rows}
    mpm = [(k, rows_by_id[k]) for k, c in chosen.items()
           if c.suffix == "MPM" and k in rows_by_id]
    has_mpm = {_session(r) for _k, r in mpm}
    groups: dict[tuple, list[str]] = defaultdict(list)
    for key, c in chosen.items():
        row = rows_by_id.get(key)
        if row is None or _forced(c) or c.suffix == "MPM":
            continue
        f = _features(row, features)
        if f is None or not f.is_gre or f.is_epi or len(f.echo_times or []) > 1 \
                or not f.receive_coil:
            continue
        groups[_pair_key(row, f)].append(key)
    from ..inventory._time import parse_time_seconds

    for members in groups.values():
        coils = {k: _features(rows_by_id[k], features).receive_coil for k in members}
        body = [k for k, coil in coils.items() if _BODY_COIL_RE.search(coil)]
        if not body or len(body) == len(members):
            continue
        named = any(_RB1COR_NAME_RE.search(_names(rows_by_id[k], None)) for k in members)
        if not named and _session(rows_by_id[members[0]]) not in has_mpm:
            continue
        for key in members:
            row, c = rows_by_id[key], chosen[key]
            contrast = _contrast_in(row.series_description or "")
            if contrast is None:
                when = parse_time_seconds(row.acq_time)
                later = sorted(
                    (parse_time_seconds(r.acq_time), chosen[k].candidate_entities.get("acquisition"))
                    for k, r in mpm if _session(r) == _session(row)
                    and when is not None and (parse_time_seconds(r.acq_time) or -1) >= when)
                contrast = later[0][1] if later else None
            label = ("body" if key in body else "head") + (contrast or "")
            entities = {k: v for k, v in c.candidate_entities.items()
                        if k in ("subject", "session", "reconstruction")}
            entities["acquisition"] = label
            chosen[key] = _note(c.model_copy(update={
                "datatype": "fmap", "suffix": "RB1COR", "skip": False,
                "candidate_entities": _keep(entities, "fmap", "RB1COR"),
                "classifier": c.classifier if "+rb1cor" in c.classifier
                else c.classifier + "+rb1cor",
            }), f"RB1COR: received with the {'body' if key in body else 'head'} coil "
                f"({coils[key]}), its pair identical but for the coil")
    return chosen


# ---------------------------------------------------------------------------
# Siemens rf_map
# ---------------------------------------------------------------------------


def name_rf_maps(rows: list[InventoryRow], chosen: dict[str, Classification],
                 features: dict, rf_map_as: str = "TB1RFM") -> dict[str, Classification]:
    """Name Siemens ``rf_map`` (an image and a flip-angle map in one series).

    Recognised by its name together with its frames: magnitude (M) and
    phase-type (P) frames in one file. The conversion splits the two; the
    row is named after the first (``fmap/..._TB1RFM``, written as
    ``acq-anat`` and ``acq-famp``) or, with ``rf_map_as="magnitude"``,
    ``magnitude1`` (written as ``magnitude1`` and ``magnitude2``).
    """
    rows_by_id = {r.row_id.hex: r for r in rows}
    suffix = "TB1RFM" if rf_map_as == "TB1RFM" else "magnitude1"
    for key, c in chosen.items():
        row = rows_by_id.get(key)
        if row is None or _forced(c):
            continue
        f = _features(row, features)
        if f is None or not _RF_MAP_NAME_RE.search(_names(row, f)):
            continue
        if not {"M", "P"} <= set(f.frame_types or []):
            continue
        entities = {k: v for k, v in c.candidate_entities.items()
                    if k in ("subject", "session", "run")}
        chosen[key] = _note(c.model_copy(update={
            "datatype": "fmap", "suffix": suffix, "skip": False,
            "candidate_entities": _keep(entities, "fmap", suffix),
            "classifier": c.classifier if "+rf_map" in c.classifier else c.classifier + "+rf_map",
        }), "rf_map: Siemens B1 map, its anatomical image and flip-angle map in one "
            "series; written as two files (" + (
                "acq-anat and acq-famp" if suffix == "TB1RFM" else "magnitude1 and magnitude2")
            + ")")
    return chosen


# ---------------------------------------------------------------------------
# Uncorrected reconstructions
# ---------------------------------------------------------------------------


def name_uncorrected(rows: list[InventoryRow], chosen: dict[str, Classification],
                     features: dict, *, leave_out: bool = True,
                     left_out: Optional[dict[str, str]] = None) -> dict[str, Classification]:
    """Name a reconstruction without distortion correction ``rec-nd`` when its
    corrected twin is in the session, whatever it is (MPM, RB1COR, MEGRE,
    T1w); with ``leave_out`` it is also left out (``left_out`` gets the
    reason), the row staying in the table to be ticked back in.

    Twins: the same protocol, image type and kind, one marked ``ND`` in the
    header (or ``_ND`` at the end of its description when the header has no
    marker), the other corrected.
    """
    rows_by_id = {r.row_id.hex: r for r in rows}
    left_out = left_out if left_out is not None else {}
    groups: dict[tuple, list[str]] = defaultdict(list)
    for key, c in chosen.items():
        row = rows_by_id.get(key)
        if row is None or c.skip or c.datatype in ("", "discard", "derivatives"):
            continue
        f = _features(row, features)
        protocol = (getattr(f, "protocol", "") or "") if f is not None else ""
        base = _ND_NAME_RE.sub("", (row.series_description or "").strip()).lower()
        groups[(_session(row), protocol.lower() or base, (row.image_type or ""), c.datatype,
                c.suffix)].append(key)
    for members in groups.values():
        if len(members) < 2:
            continue
        marks = {k: str(getattr(_features(rows_by_id[k], features), "distortion", "") or "")
                 .upper() for k in members}
        if any(marks.values()):
            uncorrected = [k for k, m in marks.items() if m == "ND"]
            corrected = [k for k, m in marks.items() if m in _CORRECTED]
        else:
            names = {k: (rows_by_id[k].series_description or "").strip() for k in members}
            uncorrected = [k for k, n in names.items() if _ND_NAME_RE.search(n)]
            corrected = [k for k in members if k not in uncorrected]
        if not uncorrected or not corrected:
            continue
        twin = rows_by_id[corrected[0]].series_description or "the corrected reconstruction"
        for key in uncorrected:
            c = chosen[key]
            if "reconstruction" in schema.allowed_entities(c.datatype, c.suffix):
                entities = dict(c.candidate_entities)
                entities["reconstruction"] = "nd"
                c = c.model_copy(update={"candidate_entities": entities})
            chosen[key] = _note(c, "rec-nd: reconstructed without distortion correction "
                                   f"(the corrected reconstruction is {twin})")
            if leave_out:
                left_out[key] = (
                    f"uncorrected: a reconstruction without distortion correction of {twin}; "
                    "left out by the setting for uncorrected reconstructions (tick it to "
                    "convert it as rec-nd)")
    return chosen


__all__ = ["name_mpm_sets", "name_rb1cor_pairs", "name_rf_maps", "name_uncorrected"]
