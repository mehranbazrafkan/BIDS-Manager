"""How the signal viewer's panels are arranged (round 4 of the sensor maps,
requests 6 to 9; ``viz.dock``): a tree of rows and columns, normalised after
every change; panels moved onto a side of another or of the viewer; presets;
sizes from a handle; remembered for the next recording; one command."""

from __future__ import annotations

import pytest

from bidsmgr.viz import dock as dk
from bidsmgr.viz import memory
from bidsmgr.viz.scene import DockNode, TracesState, default_dock


def test_the_default_puts_the_sensors_down_the_right_and_qc_under_the_traces() -> None:
    tree = TracesState().dock
    assert dk.describe(tree) == "row(column(traces, qc), sensors)"
    assert dk.same(tree, dk.preset("sensors-right")), "the first preset is the default"


def test_normalising_keeps_every_panel_once() -> None:
    messy = dk.split("row", dk.leaf("traces"), dk.leaf("traces"), dk.leaf("bogus"),
                     dk.split("row", dk.split("column", dk.leaf("qc"))))
    tree = dk.normalise(messy)
    assert sorted(dk.leaves(tree)) == ["qc", "sensors", "traces"]
    assert dk.describe(tree) == "row(traces, qc, sensors)", \
        "a row in a row is one row, a part with one child is the child"
    assert dk.normalise(None) == default_dock()
    assert dk.normalise(DockNode(panel="traces")).split, "the others put back"


def test_a_panel_moved_onto_a_side_of_another() -> None:
    tree = dk.normalise(None)
    under = dk.insert(tree, "sensors", "traces", "bottom")
    assert dk.describe(under) == "column(traces, sensors, qc)", \
        "beside its target in the same column: the target's room shared"
    right = dk.insert(tree, "sensors", "qc", "right")
    assert dk.describe(right) == "column(traces, row(qc, sensors))"
    qc = right.items[1].items
    assert qc[1].size / (qc[0].size + qc[1].size) == pytest.approx(dk.DROP_SHARE["sensors"])
    assert dk.same(dk.insert(tree, "qc", "qc", "left"), tree), "onto itself: no change"
    with pytest.raises(ValueError):
        dk.insert(tree, "qc", "traces", "middle")
    with pytest.raises(ValueError):
        dk.insert(tree, "qc", "nowhere", "left")


def test_a_panel_moved_along_an_edge_of_the_viewer() -> None:
    tree = dk.normalise(None)
    bottom = dk.insert(tree, "qc", "", "bottom")
    assert dk.describe(bottom) == "column(row(traces, sensors), qc)", \
        "QC across the whole width: nothing of it under another panel"
    assert bottom.items[1].size == pytest.approx(dk.DROP_SHARE["qc"])
    left = dk.insert(tree, "sensors", "", "left")
    assert dk.describe(left) == "row(sensors, column(traces, qc))"
    top = dk.insert(dk.preset("qc-bottom"), "sensors", "", "top")
    assert dk.describe(top) == "column(sensors, traces, qc)", "into the column it already is"


def test_every_preset_is_whole_and_different() -> None:
    seen = set()
    for key, title, tip, tree in dk.PRESETS:
        assert title and tip
        assert sorted(dk.leaves(tree)) == sorted(dk.PANELS)
        assert dk.same(dk.normalise(tree), tree), f"{key} is already normalised"
        seen.add(dk.describe(tree))
    assert len(seen) == len(dk.PRESETS)
    with pytest.raises(ValueError):
        dk.preset("nope")


def test_the_parts_tile_their_rectangle() -> None:
    for _key, _title, _tip, tree in dk.PRESETS:
        rects = dk.rects(tree, 0.0, 0.0, 100.0, 60.0)
        assert set(rects) == set(dk.PANELS)
        assert sum(w * h for _x, _y, w, h in rects.values()) == pytest.approx(6000.0)
        for x, y, w, h in rects.values():
            assert 0 <= x and 0 <= y and x + w <= 100.0 + 1e-9 and y + h <= 60.0 + 1e-9


def test_a_handle_gives_new_sizes() -> None:
    tree = dk.normalise(None)
    resized = dk.resize(tree, (0,), [1.0, 1.0])
    assert [c.size for c in resized.items[0].items] == [1.0, 1.0]
    assert [c.size for c in tree.items[0].items] == [3.0, 2.0], "a new tree, not this one"
    with pytest.raises(ValueError):
        dk.resize(tree, (), [1.0])


def test_the_arrangement_is_remembered_and_a_bad_one_dropped(tmp_path) -> None:
    class Src:
        duration, ch_names, sfreq = 10.0, ["a"], 100.0
        available_types = ["eeg"]

        def event_sources(self):
            return []

    opening = TracesState().model_dump()
    moved = dk.insert(dk.normalise(None), "qc", "", "right").model_dump()
    state = memory.restore_traces(opening, {"dock": moved, "folded": ["qc"], "count": 7}, Src())
    assert dk.describe(DockNode.model_validate(state["dock"])) == "row(traces, sensors, qc)"
    assert state["folded"] == ["qc"] and state["count"] == 1
    broken = memory.restore_traces(opening, {"dock": {"split": "diagonal"}, "folded": ["x"],
                                             "scale": 2.0}, Src())
    assert DockNode.model_validate(broken["dock"]) == default_dock()
    assert broken["folded"] == [] and broken["scale"] == 2.0, "the rest is kept"


def test_one_command_arranges_the_panels() -> None:
    from bidsmgr.viz.store import SceneStore

    store = SceneStore()
    assert store.run("traces.dock", preset="qc-bottom") == {"traces.dock"}
    assert dk.describe(store.scene.traces.dock) == "column(row(traces, sensors), qc)"
    store.run("traces.dock", move="sensors", target="", side="left")
    assert dk.leaves(store.scene.traces.dock)[0] == "sensors"
    assert store.run("traces.dock", preset="qc-bottom") == {"traces.dock"}
    assert store.run("traces.dock", preset="qc-bottom") == frozenset(), "nothing changed"
    store.run("traces.dock", folded=["qc", "qc", "sensors"])
    assert store.scene.traces.folded == ["qc", "sensors"]
    with pytest.raises(ValueError):
        store.run("traces.dock", folded=["traces"])
    store.run("traces.dock", layout=dk.preset("columns").model_dump())
    assert dk.describe(store.scene.traces.dock) == "row(traces, qc, sensors)"
