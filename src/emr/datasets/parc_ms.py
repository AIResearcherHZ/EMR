"""PARC MS parkour clips with terrain (RoboParty ``hhtools_parkour_mocap``, ``hhtools_parc_ms``).

A clip is a folder ``<root>/<clip>/`` with

* ``<clip>.pkl``: a PARC ``MSFileData`` container, a dict whose values are separately pickled blobs:
  ``motion_data`` (``root_pos [T, 3]``, ``root_rot [T, 4]`` xyzw, ``joint_rot [T, 14, 4]`` xyzw,
  ``body_contacts [T, 15]``, ``fps``, ``loop_mode``), ``terrain_data`` (``hf [nx, ny]`` heights in metres on a grid
  of spacing ``dx`` from ``min_point [2]``, ``hf_maxmin``) and ``misc_data`` (metadata);
* ``<clip>_terrain.obj`` (optional): the heightfield triangulated by human-humanoid-tools (``hf[i, j]`` at
  ``min_point + (i, j) * dx``, two triangles per cell); the five flat-ground flips have none.

The pickles are read by a restricted unpickler (:func:`safe_pickle_loads`) that only rebuilds plain containers and
numeric NumPy arrays: no code from a data file runs. The motion becomes a
:class:`~emr.human.body.HumanMotion` of the PARC humanoid
(:mod:`emr.human.parc`). Like hhtools' ``motion_from_ms_pickle``, leading bind-pose frames
(the root parked at the origin before the take starts elsewhere) are dropped. The terrain becomes a
:class:`~emr.geometry.terrain.Heightfield` (and, for the solver, the convex obstacles of
:func:`~emr.geometry.terrain.heightfield_obstacles`).

Clip ids are folder names (``D0429_PKO001_长方形越障_低_01_Sk00_000``); task codes ``PKO001`` ... ``PKO015`` name the
obstacle course, the five flips have none (``flat``). Metadata keeps only portable keys (no absolute path of the
capture machine).
"""

from __future__ import annotations

import io
import json
import os
import pickle
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from emr import paths
from emr.human.body import HumanMotion

DATASET_DIRNAME = "hhtools_parkour_mocap"
PARKOUR_ENV = "EMR_PARKOUR_DIR"
_TASK_RE = re.compile(r"^D\d{4}_(PKO\d+)_")
TASK_NAMES: dict[str, str] = {
    "PKO001": "box vault, low",
    "PKO002": "box vault, mid",
    "PKO003": "box vault, high",
    "PKO004": "trapezoid, lowest",
    "PKO005": "trapezoid, low",
    "PKO006": "trapezoid, mid",
    "PKO007": "trapezoid, high",
    "PKO008": "trapezoid with slope",
    "PKO009": "trapezoid with high slope",
    "PKO010": "inclined-plane parkour",
    "PKO011": "inclined-plane flip",
    "PKO012": "trapezoid, high",
    "PKO013": "balance beam",
    "PKO014": "box vault, high and wide",
    "PKO015": "combined parkour run",
    "flat": "flat-ground flip / kick",
}
_PORTABLE_MISC = ("library_folder_label", "source_skeleton_bvh", "terrain_heightfield_frame", "obstacle_pairs")
_MAX_PICKLE_BYTES = 256 * 1024 * 1024
# the globals a PARC MS pickle may name: NumPy's array reconstruction only
_ALLOWED_GLOBALS = {
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
}


class UnsafePickleError(pickle.UnpicklingError):
    """A pickle names a global other than NumPy's array reconstruction, or holds an object array."""


class _DataUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise UnsafePickleError(f"pickle global {module}.{name} is not allowed")
        return super().find_class(module, name)

    def persistent_load(self, pid: Any) -> Any:
        raise UnsafePickleError("persistent ids are not allowed")


def _check_arrays(obj: Any) -> Any:
    if isinstance(obj, np.ndarray) and obj.dtype.hasobject:
        raise UnsafePickleError("object arrays are not allowed")
    if isinstance(obj, dict):
        for v in obj.values():
            _check_arrays(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _check_arrays(v)
    return obj


def safe_pickle_loads(data: bytes) -> Any:
    """Unpickle plain data: containers, numbers, strings and numeric NumPy arrays (anything else raises
    :class:`UnsafePickleError`)."""
    if len(data) > _MAX_PICKLE_BYTES:
        raise UnsafePickleError(f"pickle of {len(data)} bytes is too large")
    return _check_arrays(_DataUnpickler(io.BytesIO(data)).load())


def read_ms_file(path: str | os.PathLike[str]) -> dict[str, Any]:
    """The ``motion_data``, ``terrain_data`` and ``misc_data`` dicts of a PARC ``MSFileData`` pickle (a missing or
    empty blob: None)."""
    container = safe_pickle_loads(Path(path).read_bytes())
    if not isinstance(container, dict):
        raise ValueError(f"{Path(path).name}: not a PARC MSFileData container")
    out: dict[str, Any] = {}
    for key in ("motion_data", "terrain_data", "misc_data"):
        raw = container.get(key)
        out[key] = safe_pickle_loads(bytes(raw)) if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(out["motion_data"], dict):
        raise ValueError(f"{Path(path).name}: no motion_data")
    return out


def default_parkour_dir() -> Path:
    """Root of the PARC MS parkour clips: ``$EMR_PARKOUR_DIR`` or ``<DATA_DIR>/raw_datasets/parkour/
    hhtools_parkour_mocap`` (``scripts/data/parkour/download_parkour_mocap.py`` puts it there)."""
    v = os.environ.get(PARKOUR_ENV)
    if v:
        p = Path(v).expanduser()
        return p if p.is_absolute() else paths.REPO_ROOT / p
    return paths.DATA_DIR / paths.RAW_DATASETS / "parkour" / DATASET_DIRNAME


def task_of(clip: str) -> str:
    """Task code of a clip id (``PKO001`` ...; ``flat`` for the flips)."""
    m = _TASK_RE.match(Path(clip).name)
    return m.group(1) if m else "flat"


def list_clips(root: str | os.PathLike[str] | None = None, tasks: tuple[str, ...] | None = None) -> list[str]:
    """Clip ids (folders with ``<clip>/<clip>.pkl``) under ``root``, sorted; ``tasks`` keeps those task codes."""
    root = Path(root) if root is not None else default_parkour_dir()
    out = sorted(p.parent.name for p in root.glob("*/*.pkl") if p.stem == p.parent.name)
    return [c for c in out if tasks is None or task_of(c) in tasks]


def resolve_clip(clip: str, root: str | os.PathLike[str] | None = None) -> Path:
    """The ``.pkl`` of a clip id, a clip folder or a ``.pkl`` path; a unique substring of a clip id under ``root``
    works too (``PKO013_过独木桥_01``)."""
    p = Path(clip)
    if p.suffix == ".pkl" and p.is_file():
        return p
    if p.is_dir() and (p / f"{p.name}.pkl").is_file():
        return p / f"{p.name}.pkl"
    root = Path(root) if root is not None else default_parkour_dir()
    if (root / clip / f"{clip}.pkl").is_file():
        return root / clip / f"{clip}.pkl"
    hits = [c for c in list_clips(root) if clip in c]
    if len(hits) == 1:
        return root / hits[0] / f"{hits[0]}.pkl"
    raise FileNotFoundError(
        f"parkour clip {clip!r}: {'ambiguous: ' + ', '.join(hits[:5]) if hits else 'not found'} under "
        f"{paths.show_path(root)}"
    )


def leading_bind_frames(root_pos: np.ndarray, eps: float = 1e-3, jump: float = 0.05) -> int:
    """Number of leading frames whose root is parked at the horizontal origin before the take starts elsewhere
    (a jump of more than ``jump`` m after them); 0 when the clip starts in place."""
    xy = np.linalg.norm(np.asarray(root_pos)[:, :2], axis=1)
    n = 0
    while n < len(xy) - 1 and xy[n] <= eps:
        n += 1
    if n == 0 or n >= len(xy) - 1:
        return 0
    return n if np.linalg.norm(root_pos[n, :2] - root_pos[n - 1, :2]) > jump else 0


@dataclass
class ParkourClip:
    """A parkour clip: the human motion, its per-body contact labels, its terrain and metadata.

    Attributes:
        name: clip id (folder name).
        motion: the PARC humanoid motion (:func:`~emr.human.parc.parc_motion`).
        contacts: ``[T, 15]`` body contact labels of the data in [0, 1] (columns in ``motion.joint_names`` order).
        terrain: the heightfield (None: flat floor at z = 0).
        meta: task code, source file relative to its root, dropped bind frames, portable misc data.
    """

    name: str
    motion: HumanMotion
    contacts: np.ndarray
    terrain: Any | None
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def task(self) -> str:
        return str(self.meta.get("task", task_of(self.name)))

    @property
    def num_frames(self) -> int:
        return self.motion.num_frames

    def slice(self, start: int = 0, stop: int | None = None, step: int = 1) -> ParkourClip:
        """Frames ``start:stop:step`` of the motion and the contact labels (the terrain is static). ``meta["frames"]``
        keeps ``[start, stop, step]`` in the frames of the loaded clip (after the bind frames), composed over
        repeated slices, so :func:`clip_from_meta` rebuilds the same frames."""
        stop = self.num_frames if stop is None else min(int(stop), self.num_frames)
        a, _, k = self.meta.get("frames", [0, self.num_frames, 1])
        return ParkourClip(
            self.name,
            self.motion.slice(start, stop, step),
            self.contacts[start:stop:step],
            self.terrain,
            {**self.meta, "frames": [int(a + start * k), int(a + stop * k), int(k * step)]},
        )

    def resample(self, fps: float) -> ParkourClip:
        """Subsample to ``fps`` by an integer frame stride (120 Hz -> 30 Hz: every 4th frame)."""
        stride = self.motion.fps / fps
        if abs(stride - round(stride)) > 1e-6 or round(stride) < 1:
            raise ValueError(f"cannot subsample {self.motion.fps} fps to {fps} fps by an integer stride")
        return self if round(stride) == 1 else self.slice(step=int(round(stride)))


def load_parkour_clip(
    clip: str | os.PathLike[str],
    root: str | os.PathLike[str] | None = None,
    *,
    fps: float | None = None,
    trim_bind: bool = True,
) -> ParkourClip:
    """Load a PARC MS clip (id, folder or ``.pkl``; see :func:`resolve_clip`), optionally subsampled to ``fps``."""
    from emr.geometry.terrain import Heightfield
    from emr.human.parc import PARC_JOINT_NAMES, parc_motion

    pkl = resolve_clip(str(clip), root)
    root_dir = Path(root) if root is not None else default_parkour_dir()
    ms = read_ms_file(pkl)
    md = ms["motion_data"]
    root_pos = np.asarray(md["root_pos"], dtype=np.float64)
    root_rot = np.asarray(md["root_rot"], dtype=np.float64)
    joint_rot = np.asarray(md["joint_rot"], dtype=np.float64)
    contacts = md.get("body_contacts")
    contacts = (
        np.zeros((len(root_pos), len(PARC_JOINT_NAMES)))
        if contacts is None
        else np.clip(np.asarray(contacts, dtype=np.float64), 0.0, 1.0)
    )
    if contacts.shape != (len(root_pos), len(PARC_JOINT_NAMES)):
        raise ValueError(f"{pkl.name}: body_contacts {contacts.shape} do not match {len(root_pos)} x 15")
    t0 = leading_bind_frames(root_pos) if trim_bind else 0
    name = pkl.stem
    rel = paths.relative_to_root(pkl, root_dir)
    raw_misc = ms.get("misc_data")
    misc: dict[str, Any] = raw_misc if isinstance(raw_misc, dict) else {}
    meta: dict[str, Any] = {
        "format": "parc_ms",
        "dataset": DATASET_DIRNAME,
        "clip": name,
        "task": task_of(name),
        "source": rel if rel is not None else pkl.name,
        "source_root": PARKOUR_ENV,
        "source_fps": float(np.asarray(md["fps"]).item()),
        "loop_mode": str(md.get("loop_mode", "CLAMP")),
        "dropped_bind_frames": int(t0),
        "ground": "terrain",
        **{k: misc[k] for k in _PORTABLE_MISC if k in misc and misc[k] is not None},
    }
    motion = parc_motion(
        root_pos[t0:], root_rot[t0:], joint_rot[t0:], float(np.asarray(md["fps"]).item()), meta=dict(meta)
    )
    td = ms.get("terrain_data")
    terrain = Heightfield.from_ms_terrain_data(td) if isinstance(td, dict) and "hf" in td else None
    out = ParkourClip(name, motion, contacts[t0:], terrain, meta)
    json.dumps(out.meta)  # metadata stays JSON (results store it)
    paths.check_relative(out.meta)
    return out.resample(fps) if fps is not None else out


def clip_from_meta(human_meta: dict[str, Any], root: str | os.PathLike[str] | None = None) -> ParkourClip:
    """The clip a result was solved from: its ``source`` (relative to ``root``, default
    :func:`default_parkour_dir`) and its ``frames`` window (``ParkourClip.slice``)."""
    clip = load_parkour_clip(Path(human_meta["source"]).parent.name, root)
    a, b, k = human_meta.get("frames", [0, clip.num_frames, 1])
    return clip.slice(a, b, k) if (a, b, k) != (0, clip.num_frames, 1) else clip


__all__ = [
    "DATASET_DIRNAME",
    "clip_from_meta",
    "PARKOUR_ENV",
    "TASK_NAMES",
    "ParkourClip",
    "UnsafePickleError",
    "default_parkour_dir",
    "leading_bind_frames",
    "list_clips",
    "load_parkour_clip",
    "read_ms_file",
    "resolve_clip",
    "safe_pickle_loads",
    "task_of",
]
