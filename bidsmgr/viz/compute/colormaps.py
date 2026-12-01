"""Colour maps: names, and 256-entry lookup tables.

The tables come from NiiVue's colour-map files (BSD-2, vendored as data in
``bidsmgr/vendor/niivue_colormaps``). Each file holds a few control points;
:func:`lut` interpolates them to 256 RGBA entries once and caches the result,
so colouring a slice is a single array index.

A few maps (``ct_*``) carry a suggested window in Hounsfield units, which
:func:`suggested_window` exposes so picking "CT bones" can also pick a
sensible window.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from typing import Optional

import numpy as np

_PACKAGE = "bidsmgr.vendor.niivue_colormaps"

#: Shown first in pickers: the maps people reach for.
FAVOURITES = (
    "gray", "hot", "warm", "winter", "cool", "red", "green", "blue",
    "viridis", "plasma", "inferno", "magma", "jet", "bone", "copper",
)


@lru_cache(maxsize=1)
def _files() -> dict[str, object]:
    root = resources.files(_PACKAGE)
    out = {}
    for entry in root.iterdir():
        name = entry.name
        if name.endswith(".json") and not name.startswith("_"):
            out[name[:-5]] = entry
    return out


@lru_cache(maxsize=None)
def _spec(name: str) -> dict:
    entry = _files().get(name)
    if entry is None:
        raise KeyError(name)
    return json.loads(entry.read_text(encoding="utf-8"))


def names() -> list[str]:
    """Every colour map, favourites first, the rest alphabetically."""
    available = set(_files())
    first = [n for n in FAVOURITES if n in available]
    rest = sorted(available - set(first))
    return first + rest


def exists(name: str) -> bool:
    return name in _files()


@lru_cache(maxsize=128)
def lut(name: str, invert: bool = False) -> np.ndarray:
    """A (256, 4) uint8 RGBA table for ``name``.

    Unknown names fall back to gray rather than raising: a scene saved with a
    colour map a later version renamed should still open.
    """
    try:
        spec = _spec(name)
    except KeyError:
        spec = _spec("gray")
    n = min(len(spec["R"]), len(spec["G"]), len(spec["B"]))
    idx = np.asarray(spec.get("I") or np.linspace(0, 255, n), dtype=float)
    # Two upstream files (bcgwhw, bcgwhw_dark) list more positions than
    # colours; use the positions that have one.
    n = min(n, len(idx))
    idx = idx[:n]
    out = np.empty((256, 4), dtype=np.uint8)
    x = np.arange(256, dtype=float)
    for c, key in enumerate(("R", "G", "B")):
        out[:, c] = np.clip(np.round(np.interp(x, idx, spec[key][:n])), 0, 255)
    out[:, 3] = 255
    if invert:
        out[:, :3] = out[::-1, :3]
    out.setflags(write=False)
    return out


def suggested_window(name: str) -> Optional[tuple[float, float]]:
    """A colour map's own window (CT maps carry one in Hounsfield units)."""
    try:
        spec = _spec(name)
    except KeyError:
        return None
    if "min" in spec and "max" in spec:
        lo, hi = float(spec["min"]), float(spec["max"])
        # Some maps carry a placeholder (0, 0); a zero-width window is not a
        # suggestion.
        return (lo, hi) if hi > lo else None
    return None


def swatch(name: str, width: int = 128) -> np.ndarray:
    """A (1, width, 4) strip, for pickers and colour bars."""
    table = lut(name)
    pos = np.linspace(0, 255, width).astype(int)
    return table[pos][None, :, :]


def diverging(middle: str, size: int = 256) -> np.ndarray:
    """A ``(size, 3)`` uint8 table for a signed value: blue, ``middle`` (the
    plot's own background), red. What is normal (0) fades into the card in
    either theme and only what departs from it shows (GUI_LOOK_AND_FEEL
    4.9). A named map with a coloured middle painted the whole card loud."""
    from ..theme import parse_colour

    mid = np.asarray(parse_colour(middle)[:3], dtype=float)
    blue = np.array([59.0, 130.0, 246.0])
    red = np.array([239.0, 68.0, 68.0])
    half = size // 2
    t = np.linspace(0.0, 1.0, half)[:, None]
    low = blue + (mid - blue) * t
    high = mid + (red - mid) * np.linspace(0.0, 1.0, size - half)[:, None]
    return np.clip(np.rint(np.vstack([low, high])), 0, 255).astype(np.uint8)


#: ColorBrewer's RdBu as matplotlib defines it (11 points, interpolated
#: linearly), low to high reversed (``RdBu_r``): blue, near white, red. MNE's
#: default for a topographic map.
_RDBU_R = (
    "#053061", "#2166ac", "#4393c3", "#92c5de", "#d1e5f0", "#f7f7f7", "#fddbc7",
    "#f4a582", "#d6604d", "#b2182b", "#67001f",
)


def rdbu(size: int = 256) -> np.ndarray:
    """A ``(size, 3)`` uint8 table: matplotlib's ``RdBu_r``."""
    from ..theme import parse_colour

    points = np.asarray([parse_colour(c)[:3] for c in _RDBU_R], dtype=float)
    at = np.linspace(0.0, 1.0, len(points))
    t = np.linspace(0.0, 1.0, size)
    table = np.column_stack([np.interp(t, at, points[:, k]) for k in range(3)])
    return np.clip(np.rint(table), 0, 255).astype(np.uint8)


#: The colour maps a sensor map offers (id, label), one used for every
#: value shown (GUI_LOOK_AND_FEEL 4.47): the first is the default.
SENSOR_MAPS = (
    ("rdbu", "Red-blue (MNE)"),
    ("theme", "Blue, background, red"),
    ("viridis", "Viridis"),
    ("cividis", "Cividis"),
    ("plasma", "Plasma"),
    ("inferno", "Inferno"),
    ("magma", "Magma"),
    ("turbo", "Turbo"),
    ("jet", "Jet"),
    ("gray", "Grey"),
)


def sensor_lut(name: str, background: str, reverse: bool = False) -> np.ndarray:
    """The ``(256, 3)`` uint8 table of a sensor map's colour map ``name``
    (:data:`SENSOR_MAPS`; ``theme`` fades to ``background`` in the middle);
    an unknown name gives the default."""
    if name == "theme":
        table = diverging(background)
    elif name != "rdbu" and exists(name):
        table = lut(name)[:, :3]
    else:
        table = rdbu()
    return np.ascontiguousarray(table[::-1] if reverse else table)


__all__ = ["FAVOURITES", "SENSOR_MAPS", "diverging", "exists", "lut", "names", "rdbu",
           "sensor_lut", "suggested_window", "swatch"]
