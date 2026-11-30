"""Qt objects that must not outlive their use, checked in the source.

Read from the source, so new code cannot bring the problem back (phase 1b,
2026-11-30; the behaviour is tested in ``tests/gui/test_menus_and_dialogs_freed.py``
and ``tests/gui/test_gc_on_gui_thread.py``):

* a ``QMenu(parent)`` built inside a function and shown there with ``exec``
  or ``popup`` is passed to ``delete_when_hidden``;
* a ``popup_menu(...)`` shown in the function that built it says
  ``transient=True``;
* a dialog is never shown with a bare ``.exec()``: ``run_modal`` shows it
  and deletes it after;
* no ``QTreeWidgetItemIterator``, in the app or the tests: one that outlives
  its tree (a reference cycle can keep any local alive) writes into freed
  memory when it is freed (``tests/gui/conftest.every_item`` walks a tree).
"""

from __future__ import annotations

import ast
from pathlib import Path

import bidsmgr

GUI = Path(bidsmgr.__file__).parent / "gui"


def _sources():
    for path in sorted(GUI.rglob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _called(call: ast.Call) -> str:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return ""


def _menus_built_and_shown(fn) -> list[tuple[str, int, ast.Call]]:
    built: dict[str, tuple[int, ast.Call]] = {}
    shown: set[str] = set()
    for node in ast.walk(fn):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Call)
                and _called(node.value) in ("QMenu", "popup_menu")):
            call = node.value
            has_parent = bool(call.args) or any(k.arg == "parent" for k in call.keywords)
            if _called(call) == "popup_menu" or has_parent:
                built[node.targets[0].id] = (node.lineno, call)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.attr in ("exec", "popup")):
            shown.add(node.func.value.id)
    return [(name, line, call) for name, (line, call) in built.items() if name in shown]


def _freed(fn) -> set[str]:
    return {
        node.args[0].id
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and _called(node) == "delete_when_hidden"
        and node.args and isinstance(node.args[0], ast.Name)
    }


def _transient(call: ast.Call) -> bool:
    return any(k.arg == "transient" and isinstance(k.value, ast.Constant) and k.value.value
               for k in call.keywords)


def test_every_right_click_menu_is_deleted_once_it_closes() -> None:
    leaks = []
    for path, tree in _sources():
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            freed = _freed(fn)
            for name, line, call in _menus_built_and_shown(fn):
                if _called(call) == "popup_menu" and _transient(call):
                    continue
                if name in freed:
                    continue
                leaks.append(f"{path.relative_to(GUI)}:{line} {fn.name}")
    assert leaks == [], (
        "menus shown once and never deleted (use delete_when_hidden or "
        f"popup_menu(..., transient=True)): {leaks}")


def test_no_dialog_is_shown_with_a_bare_exec() -> None:
    bare = []
    for path, tree in _sources():
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "exec" and not node.args and not node.keywords):
                inside_helper = path.name == "dialog_chrome.py"
                if not inside_helper:
                    bare.append(f"{path.relative_to(GUI)}:{node.lineno}")
    assert bare == [], f"show one-use dialogs with run_modal: {bare}"


def test_no_tree_iterator_anywhere() -> None:
    root = Path(__file__).resolve().parents[2]
    found = [
        f"{path.relative_to(root)}:{n}"
        for folder in (root / "bidsmgr", root / "tests")
        for path in sorted(folder.rglob("*.py"))
        if path.name != Path(__file__).name
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if "QTreeWidgetItemIterator(" in line
    ]
    assert found == [], f"walk the rows with every_item instead: {found}"


def test_the_guard_sees_a_leak(tmp_path: Path) -> None:
    """The check is only worth having if it fails on the code it replaced."""
    tree = ast.parse(
        "def on_menu(self, pos):\n"
        "    menu = QMenu(self)\n"
        "    menu.addAction('x')\n"
        "    menu.exec(pos)\n"
    )
    fn = tree.body[0]
    assert [n for n, *_ in _menus_built_and_shown(fn)] == ["menu"]
    assert _freed(fn) == set()
