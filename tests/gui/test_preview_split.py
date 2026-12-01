"""The controls above a preview are never squeezed below what they need.

A splitter holds a pane to the minimum it reads, which ignores word-wrapped
text; at font scale 2.0 on Linux the Add or remove an entity dialog's
controls got 211 px of the 428 they needed and its drop-down lists were drawn
on top of each other (``test_dialog_layout`` there; found on the Linux test
laptop, 2026-11-24).
"""

from __future__ import annotations

from PyQt6.QtWidgets import QComboBox, QLabel, QTreeWidget

from bidsmgr.gui.widgets.preview_split import PreviewSplit, controls_panel


def test_wrapped_controls_keep_their_height(qtbot) -> None:
    text = QLabel(" ".join(["A long explanation that wraps onto many lines."] * 12))
    text.setWordWrap(True)
    combos = [QComboBox() for _ in range(3)]
    for combo in combos:
        combo.addItem("an entity")
    pane = controls_panel(text, *combos)
    split = PreviewSplit(pane, QTreeWidget(), name="test_wrapped_controls")
    qtbot.addWidget(split)
    split.set_beside(False, remember=False)
    split.resize(320, 500)
    with qtbot.waitExposed(split):
        split.show()
    split.setSizes([60, 440])          # a user (or a stale size) squeezing the controls
    qtbot.wait(50)
    need = pane.layout().totalHeightForWidth(pane.width())
    assert pane.height() >= need, (pane.height(), need)
    tops = sorted(w.geometry().top() for w in (text, *combos))
    bottoms = sorted(w.geometry().bottom() for w in (text, *combos))
    assert all(b < t for b, t in zip(bottoms, tops[1:])), "rows drawn over one another"
