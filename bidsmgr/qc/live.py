"""The check of the image on screen: from the viewer's own copy, computed
once and shared.

The viewer asks twice for a diffusion series: its report (Check quality) and
the plots under the series (QC plots). Both run on workers and may start
together; the first computes, the second waits for it and gets the same
result. A result is kept per file, number of volumes read and
configuration: changing a setting in Settings > Quality control computes
it again.

Qt-free.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from . import anat, report
from .config import DEFAULT, QcConfig
from .config import key as config_key
from .types import QCResult

_LOCK = threading.Lock()
_KEY_LOCKS: dict[tuple, threading.Lock] = {}
_RESULTS: dict[tuple, QCResult] = {}
#: Results kept (the last few files looked at).
KEEP = 8


def kind_of(src, bids_ctx=None) -> Optional[str]:
    """"anat", "dwi" or None for the image on screen."""
    from ..viz import bids as VB

    if src is None or getattr(src, "is_rgb", False):
        return None
    name = Path(str(src.path)).name
    suffix = VB.suffix_of(name)
    bvals = getattr(src, "bvals", None)
    if suffix == "dwi" or (bvals is not None and getattr(src, "is_4d", False)):
        return "dwi"
    if suffix in anat.SUFFIXES and not getattr(src, "is_4d", False):
        return "anat"
    return None


def _key(src, config: Optional[QcConfig]) -> tuple:
    return (str(src.path), int(getattr(src, "loaded_frames", 1)),
            config_key(config or DEFAULT))


def cached(src, config: Optional[QcConfig] = None) -> Optional[QCResult]:
    with _LOCK:
        return _RESULTS.get(_key(src, config))


def forget(src=None) -> None:
    """Drop the cached results of ``src``, whatever their configuration
    (all of them when None)."""
    with _LOCK:
        if src is None:
            _RESULTS.clear()
        else:
            for k in [k for k in _RESULTS if k[0] == str(src.path)]:
                _RESULTS.pop(k, None)


#: The kept check of an image is ``viz.qc_cache``'s entry of this name.
KEPT = "check"


def _kept_key(config: Optional[QcConfig]) -> dict:
    return {"config": config_key(config or DEFAULT)}


def keep(root: Optional[Path], image: Path, result: QCResult,
         config: Optional[QcConfig] = None) -> Optional[Path]:
    """Keep ``result`` with its maps in the dataset (``viz.qc_cache``), so
    the viewer reads it back instead of checking again (round 6 of the
    sensor maps, request 7). The batch check, and so a conversion's "Check
    image quality", keeps it too."""
    from dataclasses import asdict

    from ..viz import qc_cache

    value = {"json": report.to_json(result),
             "maps": [asdict(m) for m in result.maps.values()]}
    return qc_cache.store(root, image, KEPT, _kept_key(config), value)


def kept(root: Optional[Path], image: Path,
         config: Optional[QcConfig] = None) -> Optional[QCResult]:
    """The check of ``image`` as kept, when it was made from this file with
    ``config``; else None."""
    from ..viz import qc_cache
    from .types import QCMap

    value = qc_cache.fetch(root, image, KEPT, _kept_key(config))
    if not isinstance(value, dict) or "json" not in value:
        return None
    try:
        res = report.from_json(value["json"])
        res.maps = {m["key"]: QCMap(**m) for m in value.get("maps") or []}
    except (KeyError, TypeError, ValueError):
        return None
    res.path = str(image)
    return res


def has_kept(root: Optional[Path], image: Path, config: Optional[QcConfig] = None) -> bool:
    """Whether a kept check of ``image`` with ``config`` is there (cheap)."""
    from ..viz import qc_cache

    return qc_cache.has(root, image, KEPT, _kept_key(config))


def result_for(src, sidecar: Optional[dict] = None, *, config: Optional[QcConfig] = None,
               root: Optional[Path] = None,
               cancel: Optional[Callable[[], bool]] = None,
               progress: Optional[Callable[[int, int], None]] = None) -> QCResult:
    """The check of ``src`` (a ``VolumeSource`` read whole) with ``config``,
    computed once: kept in the dataset at ``root`` (None: nowhere) and read
    back from it while the file and the configuration are the same."""
    key = _key(src, config)
    with _LOCK:
        if key in _RESULTS:
            return _RESULTS[key]
        lock = _KEY_LOCKS.setdefault(key, threading.Lock())
    with lock:
        with _LOCK:
            if key in _RESULTS:
                return _RESULTS[key]
        got = kept(root, Path(str(src.path)), config) if root is not None else None
        if got is not None:
            with _LOCK:
                _RESULTS[key] = got
            return got
        kind = kind_of(src)
        if kind == "dwi":
            from . import dwi
            from .series import from_source

            series, problems = from_source(src, sidecar)
            res = dwi.check(series, problems=problems, cancel=cancel, progress=progress,
                            config=config)
        elif kind == "anat":
            import numpy as np

            from ..viz import bids as VB

            data = np.asarray(src.scale(np.asarray(src.raw_frame(0))), dtype=np.float32)
            header = None
            try:
                import nibabel as nib

                header = nib.load(str(src.path)).header
            except Exception:  # noqa: BLE001 - the header checks are optional
                header = None
            res = anat.check(data, src.affine, suffix=VB.suffix_of(Path(str(src.path)).name),
                             sidecar=sidecar or {}, path=str(src.path), header=header,
                             cancel=cancel, progress=progress, config=config)
        else:
            raise ValueError("no quality check for this image")
        if root is not None:
            keep(root, Path(str(src.path)), res, config)
        with _LOCK:
            _RESULTS[key] = res
            while len(_RESULTS) > KEEP:
                _RESULTS.pop(next(iter(_RESULTS)))
        return res


def dataset_context(result: QCResult, root: Optional[Path]) -> dict:
    """Where the image's measures sit among the dataset's saved results:
    ``{metric: robust z}``, empty when fewer than three comparable images
    have been checked."""
    if root is None or not result.path:
        return {}
    rows = report.load_all(root)
    mine = report.to_json(result, root=root)
    rows = [r for r in rows if r.get("path") != mine["path"]] + [mine]
    return report.group_z(rows).get(mine["path"], {})


__all__ = ["KEEP", "KEPT", "cached", "dataset_context", "forget", "has_kept", "keep", "kept", "kind_of",
           "result_for"]
