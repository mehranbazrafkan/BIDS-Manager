"""How the signal viewer's panels are arranged: the traces, the QC plots and
the sensor map (round 4 of the sensor maps).

The arrangement is DATA, a tree (``scene.DockNode``): a panel, or a row (side
by side) or column (above each other) of parts, each with its share of its
parent's length. ``TracesState.dock`` holds it, so it is remembered for the
next recording and written with a view; the GUI (``gui/viz/dock_area.py``)
only places widgets where it says. Every change is a function here: a preset,
a panel moved onto a side of another (or of the whole viewer), a handle
dragged. Each returns a NEW tree, normalised (every panel once, no part with
one child, no row inside a row).

Qt-free.
"""

from __future__ import annotations

from typing import Optional

from .scene import DockNode, default_dock

#: The panels, in the order a tree that lost one gets it back.
PANELS = ("traces", "qc", "sensors")
#: How each is named on its fold bar and in the drop preview.
TITLES = {"traces": "Traces", "qc": "QC", "sensors": "Sensors"}
#: The sides a panel can be dropped on, and the split each makes.
SIDES = {"left": "row", "right": "row", "top": "column", "bottom": "column"}
#: The share of the target's room a dropped panel takes (the traces take
#: half: they are the view).
DROP_SHARE = {"traces": 0.5, "qc": 0.38, "sensors": 0.36}


def leaf(panel: str, size: float = 1.0) -> DockNode:
    return DockNode(panel=panel, size=float(size))


def split(kind: str, *items: DockNode, size: float = 1.0) -> DockNode:
    return DockNode(split=kind, items=list(items), size=float(size))


#: The arrangements offered in the Layout menu: key, title, what it is for,
#: the tree. The first is the default (``scene.default_dock``).
PRESETS: tuple[tuple[str, str, str, DockNode], ...] = (
    ("sensors-right", "Sensors on the right, full height",
     "The sensor map down the whole right side, the QC plots under the traces only (they "
     "line up with the traces)", default_dock()),
    ("qc-bottom", "QC across the bottom",
     "The traces and the sensor map side by side, the QC plots across the whole width under "
     "both",
     split("column", split("row", leaf("traces", 3.0), leaf("sensors", 1.3), size=3.0),
           leaf("qc", 2.0))),
    ("sensors-left", "Sensors on the left, full height",
     "The sensor map down the whole left side, the QC plots under the traces",
     split("row", leaf("sensors", 1.3),
           split("column", leaf("traces", 3.0), leaf("qc", 2.0), size=3.0))),
    ("qc-right", "QC on the right, full height",
     "The QC plots down the whole right side, the sensor map under the traces",
     split("row", split("column", leaf("traces", 3.0), leaf("sensors", 2.0), size=3.0),
           leaf("qc", 1.6))),
    ("under", "QC and sensors under the traces",
     "The traces across the top, the QC plots and the sensor map side by side under them",
     split("column", leaf("traces", 3.0),
           split("row", leaf("qc", 2.0), leaf("sensors", 1.0), size=2.2))),
    ("columns", "Three columns",
     "The traces, the QC plots and the sensor map side by side",
     split("row", leaf("traces", 2.4), leaf("qc", 1.4), leaf("sensors", 1.2))),
)
PRESET_KEYS = tuple(p[0] for p in PRESETS)


def preset(key: str) -> DockNode:
    for k, _title, _tip, tree in PRESETS:
        if k == key:
            return tree.model_copy(deep=True)
    raise ValueError(f"no layout called {key!r}: one of {', '.join(PRESET_KEYS)}")


def leaves(node: DockNode) -> list[str]:
    """The panels in ``node``, left to right and top to bottom."""
    if not node.split:
        return [node.panel] if node.panel else []
    return [p for child in node.items for p in leaves(child)]


def same(a: DockNode, b: DockNode) -> bool:
    """Whether two trees arrange the panels alike (sizes to 1 %)."""
    if a.split != b.split or a.panel != b.panel or len(a.items) != len(b.items):
        return False
    if abs(a.size - b.size) > 0.01 * max(a.size, b.size, 1e-9):
        return False
    return all(same(x, y) for x, y in zip(a.items, b.items))


def _clean(node: DockNode, seen: set) -> Optional[DockNode]:
    if not node.split:
        if node.panel not in PANELS or node.panel in seen:
            return None
        seen.add(node.panel)
        return DockNode(panel=node.panel, size=_size(node.size))
    items = [c for c in (_clean(child, seen) for child in node.items) if c is not None]
    if not items:
        return None
    if len(items) == 1:
        only = items[0]
        return only.model_copy(update={"size": _size(node.size)})
    flat: list[DockNode] = []
    for child in items:
        if child.split == node.split:
            # A row inside a row is one row: the child's parts take its
            # share, in proportion.
            total = sum(c.size for c in child.items)
            flat += [c.model_copy(update={"size": child.size * c.size / total})
                     for c in child.items]
        else:
            flat.append(child)
    return DockNode(split=node.split, items=flat, size=_size(node.size))


def _size(value: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 1.0
    return v if v > 1e-6 else 1.0


def normalise(node: Optional[DockNode]) -> DockNode:
    """``node`` with every panel exactly once (unknown and repeated ones
    dropped, missing ones put back where the default has them), no part
    with a single child, no row in a row nor column in a column, every size
    positive."""
    tree = _clean(node, set()) if node is not None else None
    if tree is None:
        return default_dock()
    for panel in PANELS:
        if panel not in leaves(tree):
            tree = insert(tree, panel, "", "bottom" if panel == "qc" else "right",
                          normalised=False)
    return _clean(tree, set()) or default_dock()


def remove(node: DockNode, panel: str) -> Optional[DockNode]:
    """``node`` without ``panel`` (None when nothing is left)."""
    if not node.split:
        return None if node.panel == panel else node.model_copy(deep=True)
    items = [c for c in (remove(child, panel) for child in node.items) if c is not None]
    if not items:
        return None
    if len(items) == 1:
        return items[0].model_copy(update={"size": node.size})
    return DockNode(split=node.split, items=items, size=node.size)


def _put(node: DockNode, panel: str, target: str, side: str, share: float) -> DockNode:
    """``node`` with ``panel`` next to the leaf ``target`` (on ``side``)."""
    kind = SIDES[side]
    first = side in ("left", "top")
    if not node.split:
        if node.panel != target:
            return node
        moved = leaf(panel, share)
        stay = leaf(node.panel, 1.0 - share)
        return split(kind, *((moved, stay) if first else (stay, moved)), size=node.size)
    items: list[DockNode] = []
    for child in node.items:
        if not child.split and child.panel == target and node.split == kind:
            # Beside its target in the same row (column): the target's room
            # shared between the two.
            moved = leaf(panel, child.size * share)
            stay = child.model_copy(update={"size": child.size * (1.0 - share)})
            items += [moved, stay] if first else [stay, moved]
        else:
            items.append(_put(child, panel, target, side, share))
    return DockNode(split=node.split, items=items, size=node.size)


def insert(node: DockNode, panel: str, target: str, side: str, *,
           normalised: bool = True) -> DockNode:
    """``node`` with ``panel`` moved onto ``side`` of the panel ``target``,
    or of the whole viewer (``target`` ""): taking :data:`DROP_SHARE` of
    that room. Dropping a panel on itself changes nothing."""
    if side not in SIDES:
        raise ValueError(f"no side called {side!r}: one of {', '.join(SIDES)}")
    if target and target not in PANELS:
        raise ValueError(f"no panel called {target!r}: one of {', '.join(PANELS)}")
    if panel not in PANELS:
        raise ValueError(f"no panel called {panel!r}: one of {', '.join(PANELS)}")
    if target == panel:
        return normalise(node) if normalised else node
    share = DROP_SHARE.get(panel, 0.4)
    rest = remove(node, panel)
    if rest is None:
        return leaf(panel)
    kind = SIDES[side]
    first = side in ("left", "top")
    if not target:
        # The viewer's own edge: a part across its whole width or height.
        rest = rest.model_copy(update={"size": 1.0 - share})
        if rest.split == kind:
            total = sum(c.size for c in rest.items)
            inner = [c.model_copy(update={"size": c.size / total * (1.0 - share)})
                     for c in rest.items]
            moved = leaf(panel, share)
            tree = split(kind, *([moved] + inner if first else inner + [moved]))
        else:
            moved = leaf(panel, share)
            tree = split(kind, *((moved, rest) if first else (rest, moved)))
    else:
        if target not in leaves(rest):
            raise ValueError(f"{target!r} is not in the layout")
        tree = _put(rest, panel, target, side, share)
    return normalise(tree) if normalised else tree


def resize(node: DockNode, path: tuple[int, ...], sizes: list[float]) -> DockNode:
    """``node`` with the part at ``path`` (child indices from the root, a
    row or column) given ``sizes`` for its children (a handle dragged)."""
    tree = node.model_copy(deep=True)
    part = tree
    for k in path:
        part = part.items[k]
    if not part.split or len(sizes) != len(part.items):
        raise ValueError("a size for each part of a row or column")
    for child, value in zip(part.items, sizes):
        child.size = _size(value)
    return tree


def rects(node: DockNode, x: float, y: float, w: float, h: float,
          gap: float = 0.0) -> dict[str, tuple[float, float, float, float]]:
    """Where each panel of ``node`` lies in the rectangle ``(x, y, w, h)``,
    the parts ``gap`` apart, by their sizes alone: what a preset's
    diagram draws (the viewer itself also honours minimums and folds)."""
    if not node.split:
        return {node.panel: (x, y, w, h)} if node.panel else {}
    across = node.split == "row"
    total = sum(c.size for c in node.items) or 1.0
    room = (w if across else h) - gap * (len(node.items) - 1)
    out: dict[str, tuple[float, float, float, float]] = {}
    pos = x if across else y
    for child in node.items:
        length = room * child.size / total
        if across:
            out.update(rects(child, pos, y, length, h, gap))
        else:
            out.update(rects(child, x, pos, w, length, gap))
        pos += length + gap
    return out


def describe(node: DockNode) -> str:
    """The tree in one line: ``row(column(traces, qc), sensors)``."""
    if not node.split:
        return node.panel
    return f"{node.split}({', '.join(describe(c) for c in node.items)})"


__all__ = ["DROP_SHARE", "PANELS", "PRESETS", "PRESET_KEYS", "SIDES", "TITLES", "describe",
           "insert", "leaf", "leaves", "normalise", "preset", "rects", "remove", "resize",
           "same", "split"]
