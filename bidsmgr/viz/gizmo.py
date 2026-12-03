"""A move-and-turn handle for an object in a 3-D view, as 3-D programs draw
one (round 6 of the sensor maps, request 10: the coregistration window's
landmarks and head were moved by typing millimetres into boxes).

Three arrows from the object's centre along the frame's axes move it along
one axis; three rings about the axes turn it (only when it can turn: a
landmark is a point, the head turns about its centre). A drag on a handle
is measured in the view the way the user sees it: along an arrow, the
pointer's travel projected on the arrow as drawn; on a ring, the angle the
pointer swept about the centre as drawn, its sign by which way the axis
faces the camera.

Pure geometry over the view's matrices (``viz.meeg3d.project``); the GUI
draws the handles and turns a drag into the object's move.

Qt-free.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .meeg3d import project

#: The frame's axes, and their names in words (the head frame and the T1w's
#: scanner space alike: x to the right, y to the front, z up).
AXES = np.eye(3)
AXIS_WORDS = ("right", "front", "up")
#: How each turn is named (about x, y, z).
TURN_WORDS = ("nod", "tilt", "turn")
#: The handles' colours, the 3-D convention (x red, y green, z blue): the
#: same in every theme, as a colour map's marker is (they sit over the
#: render, not over the theme).
AXIS_COLOURS = ("#e5484d", "#30a46c", "#3e7bfa")
#: Ring points per turn when measured and drawn.
RING_STEPS = 72


@dataclass(frozen=True)
class Handle:
    """One handle: ``move`` along, or ``turn`` about, axis 0, 1 or 2."""

    kind: str
    axis: int

    def describe(self) -> str:
        if self.kind == "move":
            return f"Drag to move it {AXIS_WORDS[self.axis]} or back"
        return f"Drag to {TURN_WORDS[self.axis]} it (about the {AXIS_WORDS[self.axis]} axis)"


@dataclass
class Gizmo:
    """Handles at ``centre`` (the frame drawn), ``size`` m long arrows,
    rings when ``turns``."""

    centre: np.ndarray
    size: float = 0.05
    turns: bool = False

    def arrow_ends(self) -> np.ndarray:
        """(3, 3): each arrow's tip."""
        return np.asarray(self.centre, dtype=float)[None, :] + AXES * self.size

    def ring(self, axis: int, steps: int = RING_STEPS) -> np.ndarray:
        """(steps, 3): the ring about ``axis``."""
        a = np.linspace(0.0, 2.0 * np.pi, steps, endpoint=False)
        u, v = AXES[(axis + 1) % 3], AXES[(axis + 2) % 3]
        r = 0.78 * self.size
        return (np.asarray(self.centre, dtype=float)[None, :]
                + r * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v))

    def screen(self, view, proj, width: int, height: int) -> dict:
        """Where each part is drawn: ``centre`` (2,), ``tips`` (3, 2),
        ``rings`` [3 x (steps, 2)] (empty when it cannot turn), and the
        depth of each tip (nearer first when drawing back to front)."""
        pts = np.vstack([np.asarray(self.centre, dtype=float)[None, :], self.arrow_ends()])
        px, depth = project(pts, view, proj, width, height)
        rings = [project(self.ring(k), view, proj, width, height)[0] for k in range(3)] \
            if self.turns else []
        return {"centre": px[0], "tips": px[1:], "tip_depth": depth[1:], "rings": rings}

    def handle_at(self, view, proj, width: int, height: int, x: float, y: float,
                  tolerance: float) -> Optional[Handle]:
        """The handle under pixel ``(x, y)`` within ``tolerance`` px (an
        arrow before a ring), or None."""
        s = self.screen(view, proj, width, height)
        best, best_d = None, float(tolerance)
        for k in range(3):
            d = _to_segment(np.array([x, y]), s["centre"], s["tips"][k])
            # An arrow seen end on is a dot: the centre belongs to none.
            if np.hypot(*(s["tips"][k] - s["centre"])) < 4.0:
                continue
            if d <= best_d:
                best, best_d = Handle("move", k), d
        if best is not None:
            return best
        for k, ring in enumerate(s["rings"]):
            closed = np.vstack([ring, ring[:1]])
            d = min(_to_segment(np.array([x, y]), a, b) for a, b in zip(closed[:-1], closed[1:]))
            if d <= best_d:
                best, best_d = Handle("turn", k), d
        return best

    def move_amount(self, axis: int, view, proj, width: int, height: int, start, now) -> float:
        """How far (m) a drag from pixel ``start`` to ``now`` moves along
        ``axis``: the pointer's travel along the arrow as drawn."""
        s = self.screen(view, proj, width, height)
        arrow = s["tips"][axis] - s["centre"]
        length = float(np.hypot(*arrow))
        if length < 1e-6:
            return 0.0
        travel = np.asarray(now, dtype=float) - np.asarray(start, dtype=float)
        return float(travel @ (arrow / length)) / length * self.size

    def turn_amount(self, axis: int, view, proj, width: int, height: int, start, now) -> float:
        """How far (radians) a drag from ``start`` to ``now`` turns about
        ``axis``: the angle swept about the centre as drawn, counter-
        clockwise about the axis (right-handed) whichever way it faces."""
        s = self.screen(view, proj, width, height)
        c = s["centre"]
        a = np.asarray(start, dtype=float) - c
        b = np.asarray(now, dtype=float) - c
        if np.hypot(*a) < 2.0 or np.hypot(*b) < 2.0:
            return 0.0
        # Screen y runs down: an angle counter-clockwise as seen is -cross.
        swept = float(np.arctan2(a[0] * b[1] - a[1] * b[0], a @ b))
        eye = np.linalg.inv(view)[:3, 3]
        facing = float(AXES[axis] @ (eye - np.asarray(self.centre, dtype=float)))
        return -swept if facing >= 0 else swept


def _to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip((p - a) @ ab / max(float(ab @ ab), 1e-12), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * ab))))


def rotation(axis: int, angle: float) -> np.ndarray:
    """(3, 3): a right-handed turn of ``angle`` radians about ``axis``."""
    c, s = np.cos(angle), np.sin(angle)
    u = AXES[axis]
    k = np.array([[0.0, -u[2], u[1]], [u[2], 0.0, -u[0]], [-u[1], u[0], 0.0]])
    return np.eye(3) * c + s * k + (1.0 - c) * np.outer(u, u)


__all__ = ["AXES", "AXIS_COLOURS", "AXIS_WORDS", "RING_STEPS", "TURN_WORDS", "Gizmo", "Handle",
           "rotation"]
