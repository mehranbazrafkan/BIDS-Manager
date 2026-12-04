"""The image viewer's panels, arranged as the user likes (round 5 of the
sensor maps, request 10): each plane, the 3-D view, the mosaic, the time
course and the quality panel are panels of ONE dock area
(``gui/viz/dock_area.DockArea`` with ``viz.dock.VOLUME``), as the signal
viewer's are since round 4.

Until the user arranges them, the arrangement is made for the window from
the scene's ``LayoutState`` (the views in a row, a column, a grid or one
large beside the others; the time course below or beside them; the quality
panel beside or below everything), exactly as the tiled page this replaces
placed them, and made again when the window's shape changes. A drag (by the
grip before a view's name), a handle moved or a preset makes it the user's
own (``LayoutState.dock``), remembered with the layout of its kind of image;
"Arranged for the window" in the Layout menu gives it back.

Each view sits in a slim frame with its name in a header: its grip, fold and
maximise. Panels are parented ONCE (the 3-D view is a ``QOpenGLWidget``:
CROSS_PLATFORM_RULES 5.11) and only placed and shown afterwards.
"""

from __future__ import annotations

from typing import Optional

from PyQt6.QtWidgets import QLabel, QVBoxLayout, QWidget

from ....viz import dock as dk
from ....viz import layouts, views
from ....viz.scene import PLANES
from ..canvases.slice import SliceCanvas
from ..dock_area import DockArea
from ..panels.panel_header import PanelHeader


class ViewFrame(QWidget):
    """A view in the dock: a slim header with its name (the dock adds its
    grip, fold and maximise), the view under it."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("nifti-canvas")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.header = PanelHeader(margins=(6, 2, 4, 2))
        self.header.setObjectName("viz-panel-header")
        self.title = QLabel(title)
        self.title.setObjectName("viz-track-title")
        self.header.controls.addWidget(self.title)
        lay.addWidget(self.header)
        self._body = lay
        self.content: Optional[QWidget] = None

    def set_content(self, widget: QWidget) -> None:
        """Put the view in (once: a GL view is never given another parent)."""
        if self.content is widget:
            return
        self.content = widget
        self._body.addWidget(widget, 1)
        widget.setVisible(True)


class ViewDock:
    """Places the image viewer's views and panels where the arrangement
    says (``presenter.dock`` is :attr:`area`)."""

    def __init__(self, presenter, graph_host: QWidget, quality_host: QWidget) -> None:
        self.presenter = presenter
        self.ctx = presenter.ctx
        self.area = DockArea(spec=dk.VOLUME)
        self.area.setObjectName("nifti-canvas")
        self.frames: dict[str, ViewFrame] = {}
        self.slices: dict[str, SliceCanvas] = {}
        for key in PLANES + ("render", "mosaic"):
            frame = ViewFrame(dk.VOLUME_TITLES[key])
            if key in PLANES:
                canvas = SliceCanvas(self.ctx, key, caption=False)
                frame.set_content(canvas)
                self.slices[key] = canvas
            self.area.add_panel(key, frame, shown=False)
            self.area.decorate(key, frame.header, frame.title)
            self.frames[key] = frame
        self.area.add_panel("graph", graph_host, shown=False)
        self.area.add_panel("quality", quality_host, shown=False)
        #: The views shown now, the large one, and the tree placed last.
        self.tiles: list[str] = []
        self.hero = ""
        self._auto_key = None
        #: The time course's share when the arrangement is made for the
        #: window (raised when its QC plots need room).
        self.graph_share = dk.GRAPH_SHARE
        self.area.on_resize = self._resized

    # -- views ------------------------------------------------------------------

    def slice_canvas(self, plane: str) -> SliceCanvas:
        return self.slices[plane]

    def set_render(self, render: QWidget) -> None:
        """Adopt the 3-D canvas (once, before the window shows)."""
        self.frames["render"].set_content(render)

    def set_mosaic(self, page: QWidget) -> None:
        self.frames["mosaic"].set_content(page)

    def widget_for(self, tile: str) -> Optional[QWidget]:
        if tile == layouts.RENDER:
            return self.frames["render"].content
        if tile == "mosaic":
            return self.frames["mosaic"].content
        return self.slices.get(tile)

    # -- the arrangement ------------------------------------------------------------

    def shown_views(self) -> tuple[list[str], str]:
        """The views the scene's mode shows (``mosaic`` alone in a mosaic),
        and the large one."""
        scene = self.ctx.scene
        if scene.mode == "mosaic":
            return ["mosaic"], ""
        render_ok = self.presenter.render_allowed()
        return layouts.tiles_for(scene.mode, scene.plane, scene.layout, render_ok)

    def _block_size(self) -> tuple[float, float]:
        """The room the views have when the arrangement is made for the
        window (the time course's and the quality panel's taken off)."""
        lay = self.ctx.scene.layout
        w, h = float(max(self.area.width(), 1)), float(max(self.area.height(), 1))
        if self.area.is_shown("quality"):
            if lay.quality in ("bottom", "top"):
                h *= 1.0 - dk.QUALITY_SHARE
            else:
                w *= 1.0 - dk.QUALITY_SHARE
        if self.area.is_shown("graph"):
            if lay.graph in ("left", "right"):
                w *= 1.0 - self.graph_share
            else:
                h *= 1.0 - self.graph_share
        return w, h

    def adaptive(self, tiles: Optional[list[str]] = None) -> str:
        """The arrangement "Adaptive" chooses for the window now (row,
        column or grid: whichever makes the images largest)."""
        tiles = self.tiles if tiles is None else tiles
        if len(tiles) < 2:
            return "row"
        w, h = self._block_size()
        return layouts.choose_arrangement(len(tiles), w, h, self._aspect(tiles))

    def _aspect(self, tiles: list[str]) -> float:
        """Width over height of the planes shown (their median), so the
        automatic arrangement fits the images rather than the boxes."""
        ratios = []
        for tile in tiles:
            if tile not in PLANES:
                ratios.append(1.0)
                continue
            grid = views.grid(self.ctx.store, tile)
            if grid is None:
                continue
            w, h = grid.extent_mm
            if w > 0 and h > 0:
                ratios.append(w / h)
        if not ratios:
            return 1.0
        ratios.sort()
        return ratios[len(ratios) // 2]

    def auto_tree(self) -> dk.DockNode:
        """The arrangement made for the window from the scene's choices."""
        lay = self.ctx.scene.layout
        tiles, hero = self.tiles, self.hero
        arrangement = lay.arrangement
        if arrangement == "auto" and len(tiles) > 1 and not hero:
            arrangement = self.adaptive(tiles)
        tree = dk.volume_tree(tiles, arrangement=arrangement, hero=bool(hero),
                              hero_fraction=lay.hero_fraction, hero_side=lay.hero_side,
                              graph=lay.graph, quality=lay.quality)
        if abs(self.graph_share - dk.GRAPH_SHARE) > 1e-6:
            tree = _with_share(tree, "graph", self.graph_share)
        return tree

    def tree(self) -> dk.DockNode:
        """The arrangement in force: the user's own, else the window's."""
        own = self.ctx.scene.layout.dock
        return dk.normalise(own, dk.VOLUME) if own is not None else self.auto_tree()

    def apply(self) -> None:
        """Show the views the scene asks for and place every panel."""
        self.tiles, self.hero = self.shown_views()
        wanted = set(self.tiles)
        for key in dk.VIEWS:
            if key in ("render", "mosaic") and self.frames[key].content is None:
                self.area.set_shown(key, False)
                continue
            self.area.set_shown(key, key in wanted)
        self._place()

    def _place(self) -> None:
        lay = self.ctx.scene.layout
        tree = self.tree()
        self._auto_key = None if lay.dock is not None else (
            dk.describe(tree), round(self.area.width() / 40), round(self.area.height() / 40))
        self.area.set_state(tree, lay.folded)

    def _resized(self) -> None:
        """The window's shape changed: an arrangement made for it is made
        again (a row may become a column)."""
        if self.ctx.scene.layout.dock is None and self.tiles:
            tree = self.auto_tree()
            if not dk.same(tree, self.area.tree):
                self.area.set_state(tree, self.ctx.scene.layout.folded)

    def rects(self) -> dict:
        """Where each shown view is (tests)."""
        return {t: self.area._rects[t] for t in self.tiles if t in self.area._rects}


def _with_share(tree: dk.DockNode, panel: str, share: float) -> dk.DockNode:
    """``tree`` with ``panel``'s share of its part set to ``share``."""
    out = tree.model_copy(deep=True)

    def visit(node: dk.DockNode) -> bool:
        for child in node.items:
            if not child.split and child.panel == panel:
                others = [c for c in node.items if c is not child]
                rest = sum(c.size for c in others) or 1.0
                child.size = rest * share / max(1e-6, 1.0 - share)
                return True
            if child.split and visit(child):
                return True
        return False

    visit(out)
    return out


__all__ = ["ViewDock", "ViewFrame"]
