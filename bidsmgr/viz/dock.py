"""How a viewer's panels are arranged (round 4 of the sensor maps: the
signal viewer's traces, QC plots and sensor map; round 5: the image viewer's
planes, 3-D view, mosaic, time course and quality panel, ``VOLUME``).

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

from dataclasses import dataclass, field
from typing import Callable, Mapping, Optional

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


@dataclass(frozen=True)
class DockSpec:
    """A viewer's panels: their keys and names, the share a dropped one
    takes, the arrangement a viewer opens in, which panel stays put (never
    folded or dragged), and where a panel missing from a tree goes back:
    ``homes[panel] = (targets, side)``, the first of ``targets`` present
    in the tree ("" the viewer's edge)."""

    panels: tuple[str, ...]
    titles: Mapping[str, str]
    nouns: Mapping[str, str]
    drop_share: Mapping[str, float]
    default: Callable[[], DockNode]
    fixed: frozenset = frozenset()
    homes: Mapping[str, tuple[tuple[str, ...], str]] = field(default_factory=dict)
    icons: Mapping[str, str] = field(default_factory=dict)
    #: The smallest a panel is made (pixels at scale 1.0; a panel's own
    #: minimum wins when larger).
    min_px: int = 90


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
#: Each preset's name under its diagram in the Layout menu (round 6).
PRESET_CAPTIONS = {"sensors-right": "Sensors right", "qc-bottom": "QC across",
                   "sensors-left": "Sensors left", "qc-right": "QC right",
                   "under": "Both under", "columns": "Columns"}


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


def _clean(node: DockNode, seen: set, panels=PANELS) -> Optional[DockNode]:
    if not node.split:
        if node.panel not in panels or node.panel in seen:
            return None
        seen.add(node.panel)
        return DockNode(panel=node.panel, size=_size(node.size))
    items = [c for c in (_clean(child, seen, panels) for child in node.items)
             if c is not None]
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


def normalise(node: Optional[DockNode], spec: Optional[DockSpec] = None) -> DockNode:
    """``node`` with every panel exactly once (unknown and repeated ones
    dropped, missing ones put back at their home), no part with a single
    child, no row in a row nor column in a column, every size positive."""
    spec = spec or SIGNAL
    tree = _clean(node, set(), spec.panels) if node is not None else None
    if tree is None:
        return spec.default()
    for panel in spec.panels:
        present = leaves(tree)
        if panel in present:
            continue
        targets, side = spec.homes.get(panel, (("",), "right"))
        target = next((t for t in targets if t == "" or t in present), "")
        tree = insert(tree, panel, target, side, normalised=False, spec=spec,
                      keep=bool(target))
    return _clean(tree, set(), spec.panels) or spec.default()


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


def _put(node: DockNode, panel: str, target: str, side: str,
         share: Optional[float]) -> DockNode:
    """``node`` with ``panel`` next to the leaf ``target`` (on ``side``),
    taking ``share`` of its room; ``share`` None: beside it at its size,
    the target's room untouched (a panel put back while hidden)."""
    kind = SIDES[side]
    first = side in ("left", "top")
    if not node.split:
        if node.panel != target:
            return node
        a = 0.5 if share is None else share
        moved = leaf(panel, a)
        stay = leaf(node.panel, 1.0 - a)
        return split(kind, *((moved, stay) if first else (stay, moved)), size=node.size)
    items: list[DockNode] = []
    for child in node.items:
        if not child.split and child.panel == target and node.split == kind:
            # Beside its target in the same row (column): the target's room
            # shared between the two (or a sibling of its size).
            if share is None:
                moved = leaf(panel, child.size)
                stay = child
            else:
                moved = leaf(panel, child.size * share)
                stay = child.model_copy(update={"size": child.size * (1.0 - share)})
            items += [moved, stay] if first else [stay, moved]
        else:
            items.append(_put(child, panel, target, side, share))
    return DockNode(split=node.split, items=items, size=node.size)


def insert(node: DockNode, panel: str, target: str, side: str, *,
           normalised: bool = True, spec: Optional[DockSpec] = None,
           keep: bool = False) -> DockNode:
    """``node`` with ``panel`` moved onto ``side`` of the panel ``target``,
    or of the whole viewer (``target`` ""): taking its drop share of that
    room. Dropping a panel on itself changes nothing."""
    spec = spec or SIGNAL
    panels = spec.panels
    if side not in SIDES:
        raise ValueError(f"no side called {side!r}: one of {', '.join(SIDES)}")
    if target and target not in panels:
        raise ValueError(f"no panel called {target!r}: one of {', '.join(panels)}")
    if panel not in panels:
        raise ValueError(f"no panel called {panel!r}: one of {', '.join(panels)}")
    if target == panel:
        return normalise(node, spec) if normalised else node
    # ``keep``: put back beside its target without taking its room.
    share = None if keep else spec.drop_share.get(panel, 0.4)
    rest = remove(node, panel)
    if rest is None:
        return leaf(panel)
    kind = SIDES[side]
    first = side in ("left", "top")
    if not target:
        # The viewer's own edge: a part across its whole width or height.
        share = 0.4 if share is None else share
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
    return normalise(tree, spec) if normalised else tree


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


def preset_of(tree: Optional[DockNode]) -> str:
    """The key of the preset ``tree`` is (its panels placed alike, whatever
    their sizes), or "" when it is the user's own."""
    if tree is None:
        return ""
    shape = describe(normalise(tree))
    for key, _title, _tip, preset_tree in PRESETS:
        if describe(normalise(preset_tree)) == shape:
            return key
    return ""


def describe(node: DockNode) -> str:
    """The tree in one line: ``row(column(traces, qc), sensors)``."""
    if not node.split:
        return node.panel
    return f"{node.split}({', '.join(describe(c) for c in node.items)})"


#: The signal viewer's panels (round 4).
SIGNAL = DockSpec(
    panels=PANELS, titles=TITLES,
    nouns={"traces": "the traces", "qc": "the QC plots", "sensors": "the sensor map"},
    drop_share=DROP_SHARE, default=default_dock, fixed=frozenset({"traces"}),
    homes={"qc": (("",), "bottom"), "sensors": (("",), "right"), "traces": (("",), "left")},
    icons={"qc": "plots", "sensors": "sensor_map", "traces": "plots"})


# -- the image viewer (round 5, request 10) -----------------------------------------

#: The image viewer's views, in the order they are named, and its panels.
VIEWS = ("sagittal", "coronal", "axial", "render", "mosaic")
VOLUME_PANELS = VIEWS + ("graph", "quality")
VOLUME_TITLES = {"sagittal": "Sagittal", "coronal": "Coronal", "axial": "Axial",
                 "render": "3-D", "mosaic": "Mosaic", "graph": "Time course",
                 "quality": "Quality"}
#: The share of the room a dropped panel takes, and the time course's and
#: the quality panel's in an arrangement made for the window.
VOLUME_SHARE = {"graph": 0.3, "quality": 0.3}
GRAPH_SHARE = 0.3
QUALITY_SHARE = 0.3


def _grid_shape(n: int, arrangement: str) -> tuple[int, int]:
    import math

    if n <= 1:
        return 1, 1
    if arrangement == "row":
        return 1, n
    if arrangement == "column":
        return n, 1
    cols = int(math.ceil(math.sqrt(n)))
    return int(math.ceil(n / cols)), cols


def views_block(views, *, arrangement: str = "row", hero: bool = False,
                hero_fraction: float = 0.62, hero_side: str = "left") -> DockNode:
    """The views as the image viewer arranges them for the window: in a
    row, a column or a grid (rows of the grid's width; a last row short of
    it spreads its views), or one large (``hero``) on the ``hero_side`` of
    the others."""
    views = [v for v in views if v]
    if not views:
        return leaf("axial")
    if len(views) == 1:
        return leaf(views[0])
    if hero:
        f = min(max(float(hero_fraction), 0.2), 0.9)
        across = hero_side in ("top", "bottom")
        rest = [leaf(v) for v in views[1:]]
        others = (rest[0].model_copy(update={"size": 1.0 - f}) if len(rest) == 1
                  else split("row" if across else "column", *rest, size=1.0 - f))
        big = leaf(views[0], f)
        parts = (big, others) if hero_side in ("left", "top") else (others, big)
        return split("column" if across else "row", *parts)
    rows, cols = _grid_shape(len(views), arrangement)
    if rows == 1:
        return split("row", *[leaf(v) for v in views])
    if cols == 1:
        return split("column", *[leaf(v) for v in views])
    lines = [views[k:k + cols] for k in range(0, len(views), cols)]
    return split("column", *[split("row", *[leaf(v) for v in line]) if len(line) > 1
                             else leaf(line[0]) for line in lines])


#: The edges a panel can sit along, and how each joins it to the rest.
EDGES = ("bottom", "top", "left", "right")


def _beside(rest: DockNode, panel: DockNode, edge: str) -> DockNode:
    """``panel`` along ``edge`` of ``rest``."""
    kind = "row" if edge in ("left", "right") else "column"
    parts = (panel, rest) if edge in ("left", "top") else (rest, panel)
    return split(kind, *parts)


def volume_tree(views=("sagittal", "coronal", "axial"), *, arrangement: str = "row",
                hero: bool = False, hero_fraction: float = 0.62, hero_side: str = "left",
                graph: str = "bottom", quality: str = "right") -> DockNode:
    """The image viewer's arrangement made for the window (until the user
    makes their own): the views, the time course along one of their edges,
    the quality panel along one edge of everything (``LayoutState``'s
    choices)."""
    block = views_block(views, arrangement=arrangement, hero=hero,
                        hero_fraction=hero_fraction, hero_side=hero_side)
    body = _beside(block.model_copy(update={"size": 1.0 - GRAPH_SHARE}),
                   leaf("graph", GRAPH_SHARE), graph if graph in EDGES else "bottom")
    tree = _beside(body.model_copy(update={"size": 1.0 - QUALITY_SHARE}),
                   leaf("quality", QUALITY_SHARE), quality if quality in EDGES else "right")
    return normalise(tree, VOLUME)


def only(node: DockNode, keep) -> Optional[DockNode]:
    """``node`` with only the panels in ``keep`` (a part left with one child
    is that child; None when nothing is left)."""
    if not node.split:
        return node if node.panel in keep else None
    items = [c for c in (only(child, keep) for child in node.items) if c is not None]
    if not items:
        return None
    if len(items) == 1:
        return items[0].model_copy(update={"size": node.size})
    return DockNode(split=node.split, items=items, size=node.size)


def edge_of(tree: DockNode, panel: str, spec: Optional[DockSpec] = None,
            shown=None) -> str:
    """The edge of the whole arrangement ``panel`` runs along (``bottom``,
    ``top``, ``left``, ``right``), or "" when it runs along none (a panel
    among others). ``shown``: only these panels count (the others are not
    on screen)."""
    spec = spec or VOLUME
    tree = normalise(tree, spec)
    if shown is not None:
        tree = only(tree, set(shown) | {panel}) or tree
    found = rects(tree, 0.0, 0.0, 1.0, 1.0, gap=0.0).get(panel)
    if found is None:
        return ""
    x, y, w, h = found
    eps = 1e-6
    full_w, full_h = w >= 1.0 - eps, h >= 1.0 - eps
    if full_w and not full_h:
        return "top" if y <= eps else ("bottom" if y + h >= 1.0 - eps else "")
    if full_h and not full_w:
        return "left" if x <= eps else ("right" if x + w >= 1.0 - eps else "")
    return ""


#: Where a view missing from an arrangement goes: beside the views.
_BESIDE_VIEWS = (("axial", "coronal", "sagittal", "render", "mosaic"), "right")

VOLUME = DockSpec(
    panels=VOLUME_PANELS, titles=VOLUME_TITLES,
    nouns={"sagittal": "the sagittal plane", "coronal": "the coronal plane",
           "axial": "the axial plane", "render": "the 3-D view", "mosaic": "the mosaic",
           "graph": "the time course", "quality": "the quality panel"},
    drop_share={**{v: 0.5 for v in VIEWS}, **VOLUME_SHARE},
    default=lambda: volume_tree(),
    homes={**{v: _BESIDE_VIEWS for v in VIEWS},
           "graph": (("",), "bottom"), "quality": (("",), "right")},
    icons={**{v: "layout_single" for v in ("sagittal", "coronal", "axial")},
           "render": "layout_3d", "mosaic": "layout_mosaic", "graph": "plots",
           "quality": "qc"},
    # A slice view reads at a small size (its own minimum, 72 px with its
    # name, decides): the time course under three planes must fit a short
    # window.
    min_px=60)


__all__ = ["DROP_SHARE", "EDGES", "GRAPH_SHARE", "PANELS", "PRESETS", "PRESET_KEYS",
           "PRESET_CAPTIONS", "QUALITY_SHARE", "SIDES", "SIGNAL", "TITLES", "VIEWS", "VOLUME", "VOLUME_PANELS",
           "VOLUME_TITLES", "DockSpec", "describe", "edge_of", "insert", "leaf", "leaves",
           "normalise", "only", "preset", "preset_of", "rects", "remove", "resize", "same", "split",
           "views_block", "volume_tree"]
