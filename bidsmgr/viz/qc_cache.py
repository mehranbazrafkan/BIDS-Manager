"""What a viewer computed about a recording, kept with the dataset so it is
read back instead of computed again (round 6 of the sensor maps, request 7).

The MEG/EEG quality check of each run, the anatomical and diffusion check
(with its maps), the QC plots under a series' time course, the BOLD quality
maps, a T1w's brain mask: each is kept in the dataset at
``.bidsmgr/viz/cache/<recording>.<what>.npz`` (the recording's path relative
to the dataset, ``/`` written ``__``) and read back when it was computed

- from the same file: its size and modification time (every file of a
  directory recording such as CTF's ``.ds``), so a changed recording is
  checked again;
- with the same parameters: whatever the caller puts in its ``key`` (the
  settings, the channels left out, the rows asked for);
- by the same code: :data:`VERSION`, raised when a check changes what it
  computes.

Anything else is computed again and the entry replaced. An entry holds the
value as JSON with its arrays beside it (``numpy.savez_compressed``, read
with ``allow_pickle=False``: nothing in the file can run code). A folder
open view only, or a file outside a dataset, is never written into: the
caller passes no root.

Qt-free.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np

#: Raise when a check computes something else: every kept entry is then
#: computed again.
VERSION = 1
CACHE = Path(".bidsmgr") / "viz" / "cache"


# -- where ------------------------------------------------------------------------


def relative(root: Path, recording: Path) -> str:
    """``recording`` relative to ``root`` (its name when outside)."""
    try:
        return Path(recording).resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return Path(recording).name


def entry_path(root: Path, recording: Path, what: str) -> Path:
    """Where ``what`` of ``recording`` is kept in the dataset at ``root``."""
    stem = relative(root, recording).replace("/", "__")
    return Path(root) / CACHE / f"{stem}.{what}.npz"


def writable_root(root: Optional[Path], read_only: bool = False) -> Optional[Path]:
    """``root`` when results may be kept there: a BIDS dataset
    (``dataset_description.json``) not open view only; else None."""
    if root is None or read_only:
        return None
    root = Path(root)
    return root if (root / "dataset_description.json").is_file() else None


def identity(recording: Path) -> dict:
    """What says the recording is unchanged: its size and modification time
    (a directory recording: of every file in it, recursively)."""
    path = Path(recording)
    try:
        if path.is_dir():
            size, newest, count = 0, 0, 0
            for item in sorted(path.rglob("*")):
                if item.is_file():
                    st = item.stat()
                    size += st.st_size
                    newest = max(newest, st.st_mtime_ns)
                    count += 1
            return {"size": size, "mtime_ns": newest, "files": count}
        st = path.stat()
        return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}
    except OSError:
        return {}


# -- packing --------------------------------------------------------------------

_ARRAY, _ITEMS, _TUPLE, _OBJECTS = "__array__", "__items__", "__tuple__", "__objects__"


def pack(value: Any, arrays: dict) -> Any:
    """``value`` as JSON, its numpy arrays moved into ``arrays`` (by key)."""
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            return {_OBJECTS: [pack(v, arrays) for v in value.tolist()],
                    "shape": list(value.shape)}
        key = f"a{len(arrays)}"
        arrays[key] = value
        return {_ARRAY: key}
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        if all(isinstance(k, str) and k not in (_ARRAY, _ITEMS, _TUPLE, _OBJECTS)
               for k in value):
            return {k: pack(v, arrays) for k, v in value.items()}
        return {_ITEMS: [[pack(k, arrays), pack(v, arrays)] for k, v in value.items()]}
    if isinstance(value, tuple):
        return {_TUPLE: [pack(v, arrays) for v in value]}
    if isinstance(value, (list, set, frozenset)):
        return [pack(v, arrays) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def unpack(value: Any, arrays: Mapping[str, np.ndarray]) -> Any:
    """What :func:`pack` packed."""
    if isinstance(value, list):
        return [unpack(v, arrays) for v in value]
    if not isinstance(value, dict):
        return value
    if _ARRAY in value:
        return arrays[value[_ARRAY]]
    if _TUPLE in value:
        return tuple(unpack(v, arrays) for v in value[_TUPLE])
    if _ITEMS in value:
        return {_hashable(unpack(k, arrays)): unpack(v, arrays) for k, v in value[_ITEMS]}
    if _OBJECTS in value:
        out = np.empty(len(value[_OBJECTS]), dtype=object)
        for i, v in enumerate(value[_OBJECTS]):
            out[i] = unpack(v, arrays)
        return out.reshape(value.get("shape") or (len(out),))
    return {k: unpack(v, arrays) for k, v in value.items()}


def _hashable(key: Any) -> Any:
    return tuple(_hashable(k) for k in key) if isinstance(key, list) else key


def _plain_key(key: Mapping[str, Any]) -> Any:
    """``key`` as the JSON it is compared by (tuples as lists, keys sorted)."""
    return json.loads(json.dumps(pack(dict(key), {}), sort_keys=True, default=str))


# -- keeping and reading ------------------------------------------------------------


def store(root: Optional[Path], recording: Path, what: str, key: Mapping[str, Any],
          value: Any) -> Optional[Path]:
    """Keep ``value`` (``what`` of ``recording``, computed with ``key``);
    None when there is nowhere to keep it or it could not be written."""
    if root is None:
        return None
    path = entry_path(root, recording, what)
    arrays: dict[str, np.ndarray] = {}
    try:
        meta = {"version": VERSION, "identity": identity(recording), "key": _plain_key(key),
                "value": pack(value, arrays)}
        text = json.dumps(meta)
    except (TypeError, ValueError):
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, __meta__=np.array(text), **arrays)
        os.replace(tmp, path)
    except OSError:
        return None
    return path


def fetch(root: Optional[Path], recording: Path, what: str,
          key: Mapping[str, Any]) -> Optional[Any]:
    """``what`` of ``recording`` as kept, when it was computed from this
    file, with ``key``, by this version; else None."""
    if root is None:
        return None
    path = entry_path(root, recording, what)
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
            if (meta.get("version") != VERSION or meta.get("key") != _plain_key(key)
                    or meta.get("identity") != identity(recording)):
                return None
            arrays = {k: data[k] for k in data.files if k != "__meta__"}
        return unpack(meta.get("value"), arrays)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def has(root: Optional[Path], recording: Path, what: str, key: Mapping[str, Any]) -> bool:
    """Whether :func:`fetch` would find ``what`` (its description alone is
    read: cheap enough for the GUI thread)."""
    if root is None:
        return False
    path = entry_path(root, recording, what)
    if not path.is_file():
        return False
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["__meta__"]))
    except (OSError, ValueError, KeyError):
        return False
    return (meta.get("version") == VERSION and meta.get("key") == _plain_key(key)
            and meta.get("identity") == identity(recording))


def drop(root: Optional[Path], recording: Path, prefix: str = "",
         keep: tuple[str, ...] = ()) -> int:
    """Delete the kept entries of ``recording`` whose name starts with
    ``prefix`` (every one when empty), but those in ``keep``; how many."""
    if root is None:
        return 0
    first = entry_path(root, recording, prefix + "x")
    stem = first.name[: -len(prefix + "x.npz")]
    gone = 0
    if not first.parent.is_dir():
        return 0
    for path in first.parent.glob(f"{stem}{prefix}*.npz"):
        what = path.name[len(stem):-len(".npz")]
        if what in keep:
            continue
        try:
            path.unlink()
            gone += 1
        except OSError:
            pass
    return gone


__all__ = ["CACHE", "VERSION", "drop", "entry_path", "fetch", "has", "identity", "pack",
           "relative", "store", "unpack", "writable_root"]
