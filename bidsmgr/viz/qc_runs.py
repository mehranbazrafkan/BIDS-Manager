"""A recording's QC runs, kept with the dataset (round 5 of the sensor maps).

Each run of the MEG/EEG quality check is its own: run it again with other
parameters and what the previous run marked bad is taken back first (the
viewer does that), so two runs never leave a mixture. To come back to an
earlier run, every run is kept: its parameters, what it ran on (``inputs``:
the sampling rate, the channels left out, the mains frequency), when it ran,
what it found (counts, and the channels by reason) and what was marked bad
from it. Its whole result is kept too (``viz.qc_cache``, ``meeg-qc-<id>``),
so a run opened again, or the recording opened again, is READ back, not
computed again (round 6 of the sensor maps, request 7); it is computed again
only when the recording changed or the result could not be read.

Runs live in the dataset, ``.bidsmgr/viz/qc/<recording>.json`` (one file per
recording, the path relative to the dataset with ``/`` written ``__``), as
saved scenes do (``viz/scenes``). Each can be deleted, or all of a
recording's. A folder opened view only keeps them for the session (the
viewer holds them; nothing here is called).

Qt-free.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA = 1
RUNS = Path(".bidsmgr") / "viz" / "qc"
#: Runs kept per recording, the newest first.
MAX_RUNS = 30


def runs_file(root: Path, recording: Path) -> Path:
    """Where ``recording``'s runs are kept in the dataset at ``root``."""
    try:
        rel = Path(recording).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        rel = Path(recording).name
    return Path(root) / RUNS / (rel.replace("/", "__") + ".json")


def load_runs(root: Optional[Path], recording: Path) -> list[dict]:
    """The recording's runs, newest first ([] when none or unreadable)."""
    if root is None:
        return []
    path = runs_file(root, recording)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    runs = data.get("runs") if isinstance(data, dict) else None
    return [r for r in runs if isinstance(r, dict) and r.get("id")] if isinstance(runs, list) \
        else []


#: The kept result of a run is ``viz.qc_cache``'s entry of this name.
RESULT = "meeg-qc-"


def result_name(run_id: str) -> str:
    return f"{RESULT}{run_id}"


def save_runs(root: Path, recording: Path, runs: list[dict]) -> Path:
    """Write the recording's runs (replacing the file whole, never half
    written); with none left, the file goes. The kept results of runs no
    longer listed go with them."""
    from . import qc_cache

    path = runs_file(root, recording)
    kept = runs[:MAX_RUNS]
    qc_cache.drop(root, recording, RESULT,
                  keep=tuple(result_name(str(r.get("id"))) for r in kept))
    if not kept:
        try:
            path.unlink()
        except OSError:
            pass
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"schema": SCHEMA, "recording": Path(recording).name, "runs": kept}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)
    return path


def result_key(run: Mapping[str, Any]) -> dict:
    """What a run's kept result is checked against when read back."""
    return {"settings": dict(run.get("settings") or {}),
            "inputs": dict(run.get("inputs") or {})}


def keep_result(root: Optional[Path], recording: Path, run: Mapping[str, Any],
                result: Mapping[str, Any]) -> Optional[Path]:
    """Keep ``run``'s whole result (None: nowhere to keep it)."""
    from . import qc_cache

    return qc_cache.store(root, recording, result_name(str(run["id"])), result_key(run),
                          dict(result))


def kept_result(root: Optional[Path], recording: Path,
                run: Mapping[str, Any]) -> Optional[dict]:
    """``run``'s result as kept, when it still holds (same recording, same
    parameters, same check); else None."""
    from . import qc_cache

    got = qc_cache.fetch(root, recording, result_name(str(run.get("id"))), result_key(run))
    return got if isinstance(got, dict) else None


def find_run(runs: list[dict], settings: Mapping[str, Any],
             inputs: Mapping[str, Any]) -> Optional[dict]:
    """The run made with ``settings`` on ``inputs``, or None."""
    want_settings, want_inputs = _plain(settings), _plain(inputs)
    for run in runs:
        if _plain(run.get("settings") or {}) == want_settings and \
                _plain(run.get("inputs") or {}) == want_inputs:
            return run
    return None


def _plain(value: Any) -> Any:
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def new_id(now: Optional[_dt.datetime] = None) -> str:
    now = now or _dt.datetime.now()
    return now.strftime("%Y%m%dT%H%M%S%f")


def summarise(result: Mapping[str, Any]) -> dict:
    """What a QC result found, small enough to keep: the channels by
    reason, and the flagged segments' count by label."""
    from .compute.meeg_qc import bad_label

    by_reason: dict[str, list[str]] = {}
    for c in result.get("channels") or []:
        for reason in c.get("reasons") or []:
            by_reason.setdefault(reason, []).append(c["name"])
    segments: dict[str, int] = {}
    flagged = result.get("flagged")
    kinds_of = result.get("segment_kinds")
    for bad, kinds in zip([] if flagged is None else list(flagged),
                          [] if kinds_of is None else list(kinds_of)):
        if bad:
            label = bad_label(kinds)
            segments[label] = segments.get(label, 0) + 1
    return {"text": str(result.get("summary") or ""), "channels": by_reason,
            "segments": segments}


def make_run(settings: Mapping[str, Any], result: Mapping[str, Any], *,
             inputs: Optional[Mapping[str, Any]] = None,
             now: Optional[_dt.datetime] = None) -> dict:
    now = now or _dt.datetime.now()
    return {"id": new_id(now), "created": now.isoformat(timespec="seconds"),
            "settings": dict(settings), "inputs": _plain(dict(inputs or {})),
            "found": summarise(result), "marks": {"channels": [], "segments": []}}


def add_run(runs: list[dict], run: dict) -> list[dict]:
    """``run`` first; a run with the same parameters on the same inputs is
    replaced (the check is deterministic: the same parameters find the
    same)."""
    same = find_run(runs, run.get("settings") or {}, run.get("inputs") or {})
    kept = [r for r in runs if r is not same]
    return ([run] + kept)[:MAX_RUNS]


def with_marks(runs: list[dict], run_id: str, marks: Mapping[str, Any]) -> list[dict]:
    """``runs`` with the marks of run ``run_id`` replaced."""
    out = []
    for r in runs:
        if r.get("id") == run_id:
            r = dict(r)
            r["marks"] = {"channels": list(marks.get("channels") or []),
                          "segments": [list(s) for s in marks.get("segments") or []]}
        out.append(r)
    return out


def without(runs: list[dict], run_id: Optional[str] = None) -> list[dict]:
    """``runs`` without run ``run_id`` (every run when None)."""
    return [] if run_id is None else [r for r in runs if r.get("id") != run_id]


def changed_settings(settings: Mapping[str, Any]) -> list[tuple[str, Any, Any]]:
    """The parameters a run set otherwise than the defaults: ``(title,
    value, default)``, in the settings' order."""
    from .settings import MeegQcSettings

    defaults = MeegQcSettings().model_dump()
    out = []
    for name, info in MeegQcSettings.model_fields.items():
        if name in settings and settings[name] != defaults.get(name):
            out.append((info.title or name, settings[name], defaults.get(name)))
    return out


def _value(v: Any) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, (list, tuple)):
        return ", ".join(str(x) for x in v) or "every type"
    return str(v)


def describe(run: Mapping[str, Any]) -> tuple[str, str]:
    """A run in words: a title for a menu (when, and what it found) and a
    longer text (its parameters that differ from the defaults)."""
    try:
        when = _dt.datetime.fromisoformat(str(run.get("created")))
        today = _dt.date.today()
        stamp = (when.strftime("%H:%M") if when.date() == today
                 else when.strftime("%d %b %Y %H:%M"))
    except ValueError:
        stamp = str(run.get("created") or "")
    found = run.get("found") or {}
    channels = {n for names in (found.get("channels") or {}).values() for n in names}
    segments = sum((found.get("segments") or {}).values())
    marks = run.get("marks") or {}
    marked = len(marks.get("channels") or []) + len(marks.get("segments") or [])
    title = (f"{stamp}: {len(channels)} channel{'s' if len(channels) != 1 else ''}, "
             f"{segments} segment{'s' if segments != 1 else ''} flagged")
    if marked:
        title += f", {marked} marked"
    changes = changed_settings(run.get("settings") or {})
    lines = [f"{t}: {_value(v)} (default {_value(d)})" for t, v, d in changes]
    detail = ("Parameters: " + "; ".join(lines)) if lines else "Default parameters."
    if found.get("text"):
        detail += f"\n{found['text']}"
    return title, detail


__all__ = ["MAX_RUNS", "RESULT", "RUNS", "SCHEMA", "add_run", "changed_settings", "describe",
           "find_run", "keep_result", "kept_result", "load_runs", "make_run", "new_id",
           "result_key", "result_name", "runs_file", "save_runs", "summarise", "with_marks",
           "without"]
