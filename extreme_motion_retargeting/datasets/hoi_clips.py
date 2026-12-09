"""HOI clip lists that mix datasets, and one loader for every HOI dataset."""

from __future__ import annotations

import importlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from extreme_motion_retargeting.paths import CONFIG_DIR

DATASETS: tuple[str, ...] = ("grab", "arctic", "humoto")
_LOADERS = {
    "grab": (
        "grab_hoi",
        "load_grab_hoi",
        ("root", "fps", "contact_pad_s", "hand_template", "max_frames", "anchor_cache", "body_models", "mano_dir"),
        "rigid",
    ),
    "humoto": (
        "humoto_hoi",
        "load_humoto_hoi",
        ("contact_pad_s", "max_frames", "anchor_cache", "body_models", "mano_dir"),
        "rigid",
    ),
    "arctic": (
        "arctic_hoi",
        "load_arctic_hoi",
        ("root", "fps", "contact_pad_s", "max_frames", "anchor_cache", "body_models", "mano_dir"),
        "articulated",
    ),
}


@dataclass(frozen=True)
class ClipEntry:
    """A clip of a clip list: dataset, sequence, tags and optionally its window ``[start, stop)`` in source frames (else
    the loader's contact crop). The id carries the window (``grab:s1/cup_drink_1@140-670``) so that workers and
    evaluators load the same frames.
    """

    dataset: str
    sequence: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    window: tuple[int, int] | None = None

    @property
    def id(self) -> str:
        return f"{self.dataset}:{self.sequence}" + (
            "" if self.window is None else f"@{self.window[0]}-{self.window[1]}"
        )

    @property
    def name(self) -> str:
        if self.dataset not in DATASETS:
            raise ValueError(f"unknown HOI dataset {self.dataset!r}")
        return importlib.import_module(f"extreme_motion_retargeting.datasets.{self.dataset}_hoi").clip_name(
            self.sequence
        )


def parse_clip_id(text: str, tags: tuple[str, ...] = ()) -> ClipEntry:
    """``"arctic:s01/box_use_01"``, ``"s1/cup_drink_1"`` (GRAB), a clip name (``"s1_cup_drink_1"``,
    ``"arctic_s01_box_use_01"``) -> :class:`ClipEntry`.
    """
    text, window = str(text).removesuffix(".npz"), None
    if "@" in text:
        text, w = text.split("@", 1)
        a, b = w.split("-")
        window = (int(a), int(b))
    ds, seq = (
        text.split(":", 1)
        if ":" in text
        else (
            ("humoto", text[7:])
            if text.startswith("humoto_")
            else (
                ("arctic", text[7:].replace("_", "/", 1))
                if text.startswith("arctic_")
                else ("grab", text if "/" in text else text.replace("_", "/", 1))
            )
        )
    )
    if ds not in DATASETS:
        raise ValueError(f"unknown HOI dataset {ds!r} in {text!r}")
    return ClipEntry(ds, seq, tuple(tags), window)


def clip_list_path(name_or_path: str | os.PathLike[str]) -> Path:
    """Path of a clip list: a name stands for ``datasets/<name>.json``; a relative path that does not exist is taken
    under the config root.
    """
    p = Path(name_or_path)
    p = p if p.suffix == ".json" else Path(f"datasets/{name_or_path}.json")
    return p if p.is_absolute() or p.exists() else CONFIG_DIR / p


def is_clip_list(text: str) -> bool:
    """Whether ``text`` names a clip list (a ``.json`` path or a shipped list) rather than a clip id."""
    return str(text).endswith(".json") or clip_list_path(text).is_file()


def read_clip_entries(name_or_path: str | os.PathLike[str]) -> list[ClipEntry]:
    """The clips of a clip list (either form, module docstring)."""
    data = json.loads(clip_list_path(name_or_path).read_text(encoding="utf-8"))
    if "clips" in data:
        return [
            ClipEntry(
                c["dataset"],
                str(c["sequence"]),
                tuple(c.get("tags", ())),
                None if c.get("window") is None else (int(c["window"][0]), int(c["window"][1])),
            )
            for c in data["clips"]
        ]
    ds = data.get("dataset", "grab")
    return [ClipEntry(ds, str(s), ("rigid",) if ds == "grab" else ()) for s in data["sequences"]]


def read_groups(name_or_path: str | os.PathLike[str]) -> dict[str, list[str]]:
    """Named groups of a clip list -> clip names (ids or sequences in the file)."""
    data = json.loads(clip_list_path(name_or_path).read_text(encoding="utf-8"))
    ds = data.get("dataset", "grab")
    return {
        g: [parse_clip_id(it if (":" in it or ds == "grab") else f"{ds}:{it}").name for it in items]
        for g, items in data.get("groups", {}).items()
    }


def expand(items: list[str]) -> list[ClipEntry]:
    """Clip list names / paths and clip ids -> entries (first occurrence kept)."""
    out: dict[str, ClipEntry] = {}
    for it in items:
        for e in read_clip_entries(it) if is_clip_list(it) else [parse_clip_id(it)]:
            out.setdefault(e.name, e)
    return list(out.values())


def load_hoi_clip(entry: ClipEntry | str, **kwargs: Any) -> Any:
    """Load one clip of any HOI dataset (``kwargs``: ``max_frames``, ``hand_template`` (GRAB), roots)."""
    e = entry if isinstance(entry, ClipEntry) else parse_clip_id(entry)
    mod, fn, allowed, default_tag = _LOADERS[e.dataset]
    clip = getattr(importlib.import_module(f"extreme_motion_retargeting.datasets.{mod}"), fn)(
        e.sequence, window=e.window, **{k: v for k, v in kwargs.items() if k in allowed}
    )
    clip.tags = list(e.tags) or [default_tag]
    clip.meta.update(clip_id=e.id, tags=list(clip.tags))
    return clip


__all__ = [
    "DATASETS",
    "ClipEntry",
    "clip_list_path",
    "expand",
    "is_clip_list",
    "load_hoi_clip",
    "parse_clip_id",
    "read_clip_entries",
    "read_groups",
]
