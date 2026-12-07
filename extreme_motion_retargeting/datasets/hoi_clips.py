"""HOI clip lists that mix datasets, and one loader for every HOI dataset.

A clip list is a dataset config (``configs/datasets/<name>.json``, or any path)::

    {"name": "hoi_small", "description": "...",
     "clips": [{"dataset": "grab", "sequence": "s1/camera_pass_1", "tags": ["rigid", "easy"], "window": [140, 670]},
               {"dataset": "arctic", "sequence": "s01/box_use_01", "tags": ["articulated", "bimanual"]}],
     "groups": {"rigid": ["grab:s1/cup_drink_1"], ...}}

``window`` (optional) is ``[start, stop)`` in the dataset's source frames (GRAB 120 fps, ARCTIC 30 fps)
and replaces the loader's contact crop. ``tags`` are free (difficulty tiers, rigid / articulated, one
hand / two hands); every table can be
split by tag (``scripts/eval/hoi.py --by-tag``). The older GRAB form ``{"sequences": ["s1/...", ...]}``
is read as GRAB clips tagged ``rigid``.

A clip is named by its id ``"<dataset>:<sequence>"`` (``"grab:s1/cup_drink_1"``,
``"arctic:s01/box_use_01"``) and stored under its clip name (``"s1_cup_drink_1"``,
``"arctic_s01_box_use_01"``). :func:`load_hoi_clip` loads any of them into a
:class:`~extreme_motion_retargeting.tasks.hoi.HOIInput`.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from extreme_motion_retargeting.paths import CONFIG_DIR

DATASETS: tuple[str, ...] = ("grab", "arctic", "humoto")


@dataclass(frozen=True)
class ClipEntry:
    """A clip of a clip list: dataset, sequence, tags and optionally its window ``[start, stop)`` in
    source frames (else the loader's contact crop). The id carries the window
    (``grab:s1/cup_drink_1@140-670``) so that workers and evaluators load the same frames."""

    dataset: str
    sequence: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    window: tuple[int, int] | None = None

    @property
    def id(self) -> str:
        w = "" if self.window is None else f"@{self.window[0]}-{self.window[1]}"
        return f"{self.dataset}:{self.sequence}{w}"

    @property
    def name(self) -> str:
        if self.dataset == "grab":
            from extreme_motion_retargeting.datasets.grab_hoi import clip_name

            return clip_name(self.sequence)
        if self.dataset == "arctic":
            from extreme_motion_retargeting.datasets.arctic_hoi import clip_name

            return clip_name(self.sequence)
        if self.dataset == "humoto":
            from extreme_motion_retargeting.datasets.humoto_hoi import clip_name

            return clip_name(self.sequence)
        raise ValueError(f"unknown HOI dataset {self.dataset!r}")


def parse_clip_id(text: str, tags: tuple[str, ...] = ()) -> ClipEntry:
    """``"arctic:s01/box_use_01"``, ``"s1/cup_drink_1"`` (GRAB), a clip name (``"s1_cup_drink_1"``,
    ``"arctic_s01_box_use_01"``) -> :class:`ClipEntry`."""
    text = str(text).removesuffix(".npz")
    window = None
    if "@" in text:
        text, w = text.split("@", 1)
        a, b = w.split("-")
        window = (int(a), int(b))
    if ":" in text:
        ds, seq = text.split(":", 1)
    elif text.startswith("humoto_"):
        ds, seq = "humoto", text[len("humoto_"):]
    elif text.startswith("arctic_"):
        rest = text[len("arctic_"):]
        ds, seq = "arctic", rest.replace("_", "/", 1)
    elif "/" in text:
        ds, seq = "grab", text
    else:
        ds, seq = "grab", text.replace("_", "/", 1)
    if ds not in DATASETS:
        raise ValueError(f"unknown HOI dataset {ds!r} in {text!r}")
    return ClipEntry(ds, seq, tuple(tags), window)


def clip_list_path(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a clip list: a name stands for ``datasets/<name>.json``; a relative path that does not exist is taken
    under the config root."""
    path = Path(name_or_path)
    if path.suffix != ".json":
        path = Path(f"datasets/{name_or_path}.json")
    return path if path.is_absolute() or path.exists() else CONFIG_DIR / path


def is_clip_list(text: str) -> bool:
    """Whether ``text`` names a clip list (a ``.json`` path or a shipped list) rather than a clip id."""
    return str(text).endswith(".json") or clip_list_path(text).is_file()


def read_clip_entries(name_or_path: str | os.PathLike[str]) -> list[ClipEntry]:
    """The clips of a clip list (either form, module docstring)."""
    data = json.loads(clip_list_path(name_or_path).read_text(encoding="utf-8"))
    if "clips" in data:
        return [ClipEntry(c["dataset"], str(c["sequence"]), tuple(c.get("tags", ())),
                          None if c.get("window") is None else (int(c["window"][0]), int(c["window"][1])))
                for c in data["clips"]]
    ds = data.get("dataset", "grab")
    tags = ("rigid",) if ds == "grab" else ()
    return [ClipEntry(ds, str(s), tags) for s in data["sequences"]]


def read_groups(name_or_path: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Named groups of a clip list -> clip names (ids or sequences in the file)."""
    data = json.loads(clip_list_path(name_or_path).read_text(encoding="utf-8"))
    ds = data.get("dataset", "grab")
    out = {}
    for g, items in data.get("groups", {}).items():
        out[g] = [parse_clip_id(it if (":" in it or ds == "grab") else f"{ds}:{it}").name for it in items]
    return out


def expand(items: list[str]) -> list[ClipEntry]:
    """Clip list names / paths and clip ids -> entries (first occurrence kept)."""
    out: dict[str, ClipEntry] = {}
    for it in items:
        for e in (read_clip_entries(it) if is_clip_list(it) else [parse_clip_id(it)]):
            out.setdefault(e.name, e)
    return list(out.values())


def load_hoi_clip(entry: ClipEntry | str, **kwargs: Any) -> Any:
    """Load one clip of any HOI dataset (``kwargs``: ``max_frames``, ``hand_template`` (GRAB), roots)."""
    e = entry if isinstance(entry, ClipEntry) else parse_clip_id(entry)
    if e.dataset == "grab":
        from extreme_motion_retargeting.datasets.grab_hoi import load_grab_hoi

        kw = {k: v for k, v in kwargs.items() if k in ("root", "fps", "contact_pad_s", "hand_template", "max_frames",
                                                        "anchor_cache", "body_models", "mano_dir")}
        clip = load_grab_hoi(e.sequence, window=e.window, **kw)
        clip.tags = list(e.tags) or ["rigid"]
    elif e.dataset == "humoto":
        from extreme_motion_retargeting.datasets.humoto_hoi import load_humoto_hoi

        kw = {k: v for k, v in kwargs.items() if k in ("contact_pad_s", "max_frames", "anchor_cache", "body_models",
                                                        "mano_dir")}
        clip = load_humoto_hoi(e.sequence, window=e.window, **kw)
        clip.tags = list(e.tags) or ["rigid"]
    else:
        from extreme_motion_retargeting.datasets.arctic_hoi import load_arctic_hoi

        kw = {k: v for k, v in kwargs.items() if k in ("root", "fps", "contact_pad_s", "max_frames", "anchor_cache",
                                                        "body_models", "mano_dir")}
        clip = load_arctic_hoi(e.sequence, window=e.window, **kw)
        clip.tags = list(e.tags) or ["articulated"]
    clip.meta["clip_id"] = e.id
    clip.meta["tags"] = list(clip.tags)
    return clip


__all__ = ["DATASETS", "ClipEntry", "clip_list_path", "expand", "is_clip_list", "load_hoi_clip", "parse_clip_id",
           "read_clip_entries", "read_groups"]
