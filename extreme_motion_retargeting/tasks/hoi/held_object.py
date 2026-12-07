"""The object of an HOI clip as the two-stage body solve sees it: resting where the scene placed it, or a link
of the hand that holds it.

* **Rest**: the part keeps its placed pose (the human's, mapped by the scene map; stage 1).
* **One-hand hold**: the held part rides on the palm, ``X_O = palm_k(q) G_k`` with ``G_k = palm_in_part_k^-1``
  from the hand plan, so on a held span the object follows the achieved palm exactly.
* **Two-hand hold**: the part rides on its carrier hand (the larger contact share); the other palm gets a
  relative-pose target ``rel = G_c palm_in_part_o`` in the carrier palm's frame (6 soft rows in the body solve).
* **Articulated objects** keep their data-driven part poses (no ride).

``hold`` (0..1) ramps the ride in over the lift-off (the placed part's lowest point ``hold_lift_m`` above its
support) and with the hands' contact ramps; ``share`` splits it between the hands. Head phases move the placed
object toward the human's head relation (:func:`head_relation_offset`, capped at ``head_max_offset_m``); the
body solve keeps it out of the head with hard rows on the object's sphere set (:func:`object_spheres`, 16-32
spheres fitted to the filled solid of its convex pieces).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from extreme_motion_retargeting.tasks.hoi.object_stage import (
    blend_rotations,
    distance_blend,
    lowest_vertices,
    moved,
    place_object,
    rest_hold,
    support_heights,
)
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap
from extreme_motion_retargeting.tasks.hoi.types import HOIInput

OBJECT_DEFAULTS: dict[str, Any] = {
    "hold_lift_m": (0.005, 0.015),
    "object_spheres": 32,
    "object_sphere_inflate_m": 0.004,
    "head_relation": True,
    "head_near_m": 0.20,
    "head_far_m": 0.30,
    "head_sigma_frames": 2.0,
    "head_max_offset_m": 0.08,
    "table_near_m": 0.05,
    "rest_speed_mps": 0.01,
}


def object_spheres(pieces: list[np.ndarray], max_spheres: int = 24, inflate: float = 0.002) -> np.ndarray:
    """``[N, 4]`` spheres ``(x, y, z, r)`` (part frame) covering the filled solid of the convex ``pieces``:
    a greedy cover of the surface of their union by spheres inscribed in the pieces plus ``inflate``
    (:func:`extreme_motion_retargeting.geometry.sphere_fit.fit_link`), at most ``max_spheres`` of them."""
    from extreme_motion_retargeting.geometry.sphere_fit import FitSettings, HullPart, fit_link

    ext = float(np.ptp(np.concatenate(pieces), axis=0).max())
    grid = float(np.clip(ext / 14.0, 0.002, 0.008))
    settings = FitSettings(grid=grid, inflate=float(inflate), tol=0.0015, target_frac=0.995,
                           max_spheres=int(max_spheres), n_targets=3000, min_radius=min(0.004, grid),
                           n_check=500)
    fit = fit_link([HullPart(v) for v in pieces], settings)
    return np.c_[fit.centers, fit.radii]


def part_spheres(clip: HOIInput, part: Any, parts_dir: Any, max_spheres: int, inflate: float) -> np.ndarray:
    """:func:`object_spheres` of a part's convex pieces (:func:`~extreme_motion_retargeting.tasks.hoi.head_avoidance.
    object_pieces`: the convex decomposition, or one filled hull for an open cavity), kept on the part."""
    from extreme_motion_retargeting.tasks.hoi.head_avoidance import object_pieces

    key = ("two_stage_spheres", int(max_spheres), float(inflate), None if parts_dir is None else str(parts_dir))
    cached = part.__dict__.get("_two_stage_spheres")
    if cached is not None and cached[0] == key:
        return cached[1]
    spheres = object_spheres(object_pieces(clip, part, parts_dir), max_spheres, inflate)
    part.__dict__["_two_stage_spheres"] = (key, spheres)
    return spheres


def torso_estimate(pelvis: np.ndarray, torso_rot: np.ndarray, pelvis_to_torso: np.ndarray) -> np.ndarray:
    """``[T, 4, 4]`` the robot torso link's pose from the pelvis target poses ``pelvis [T, 4, 4]``, the torso
    target rotations ``torso_rot [T, 3, 3]`` and the torso origin in the pelvis frame (zero pose; the waist joints
    turn the torso about it)."""
    out = np.tile(np.eye(4), (len(pelvis), 1, 1))
    out[:, :3, :3] = torso_rot
    out[:, :3, 3] = pelvis[:, :3, 3] + np.einsum("tij,j->ti", pelvis[:, :3, :3], pelvis_to_torso)
    return out


def head_relation_offset(clip: HOIInput, scene: SceneMap, delta: np.ndarray, torso: np.ndarray,
                         head: dict[str, Any], torso_offset: np.ndarray, settings: dict[str, Any]
                         ) -> tuple[np.ndarray | None, np.ndarray, dict[str, Any]]:
    """Head phases (the human's object within ``head_near_m`` of the head joint, ramped to ``head_far_m``): the
    object offset ``[T, 3]`` that puts the object where the human's is relative to the eyes, scaled and turned
    with the head (the offset in the head frame: the human's head pitches and turns, the robot's turns with its
    torso ``torso [T, 4, 4]``), times the head weight, capped at ``head_max_offset_m`` and smoothed in time.
    Returns the offset (None without head phases), the head weight ``[T]`` and diagnostics."""
    from scipy.ndimage import gaussian_filter1d

    b = clip.body
    ho = clip.object_poses[:, :3, 3]
    hh = b.positions[:, b.index("head")]
    w = distance_blend(np.linalg.norm(ho - hh, axis=1), float(settings["head_near_m"]), float(settings["head_far_m"]))
    if w.max() <= 0:
        return None, w, {}
    eh = b.positions[:, b.indices(["left_eye_smplhf", "right_eye_smplhf"])].mean(1)
    er = np.einsum("tij,j->ti", torso[:, :3, :3], head["eye"]) + torso[:, :3, 3]
    Rh = b.rotations[:, b.index("head")]
    Rd = np.einsum("tij,jk,tlk->til", torso[:, :3, :3], np.asarray(torso_offset).T, Rh)
    target = er + np.einsum("tij,tj->ti", Rd, scene.scale * (ho - eh))
    dh = w[:, None] * (target - (ho + delta))
    cap = float(settings["head_max_offset_m"])
    nrm = np.linalg.norm(dh, axis=1, keepdims=True)
    dh = dh * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))
    dh = gaussian_filter1d(dh, float(settings["head_sigma_frames"]), axis=0, mode="nearest")
    sel = w > 0.5
    return dh, w, {"head_phase_frames": int(sel.sum()), "head_offset_mm_max": float(1e3 * np.linalg.norm(dh, axis=1).max())}


@dataclass
class ObjectModel:
    """The object of one clip for the body solve (module docstring).

    Attributes:
        placed: ``[T, P, 4, 4]`` the parts where the scene puts them (stage-1 placement plus the head offset).
        offset: ``[T, 3]`` that placement's translation of the human's object.
        held_part: the part that can ride on the hands (-1: none, an articulated object).
        hold: ``[T]`` 0..1 weight of the ride (1 on held spans).
        share: ``[T, 2]`` each hand's share of the ride (right, left; sums to 1 where a hand holds).
        grasp: ``[T, 2, 4, 4]`` the held part in each palm's frame (``palm_in_part^-1``).
        carrier: ``[T]`` the hand whose wrist carries the part in the body solve.
        two_hand: ``[T]`` weight of the other palm's relative-pose rows.
        rel: ``[T, 4, 4]`` the other palm's target in the carrier palm's frame.
        head: ``[T]`` head-phase weight (the human's object near the human head).
        table: ``[T]`` bool, the held part within ``table_near_m`` above the table top.
        spheres: ``[N, 4]`` the held part's spheres in its frame (``(0, 4)`` without a held part).
    """

    placed: np.ndarray
    offset: np.ndarray
    held_part: int
    hold: np.ndarray
    share: np.ndarray
    grasp: np.ndarray
    carrier: np.ndarray
    two_hand: np.ndarray
    rel: np.ndarray
    head: np.ndarray
    table: np.ndarray
    spheres: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    rest_speed: float = 0.0
    _clip: Any = field(default=None, repr=False)

    @property
    def num_frames(self) -> int:
        return int(len(self.placed))

    @classmethod
    def build(cls, clip: HOIInput, plan: Any, scene: SceneMap, *, torso: np.ndarray | None = None,
              head: dict[str, Any] | None = None, torso_offset: np.ndarray | None = None, parts_dir: Any = None,
              settings: dict[str, Any] | None = None, placed: np.ndarray | None = None) -> ObjectModel:
        """The object model of ``clip`` for the hand plan ``plan`` (``palm_in_part``, ``part``, ``contact``).
        ``torso`` (``[T, 4, 4]``, the robot torso's expected poses), ``head`` (the robot head of
        :func:`~extreme_motion_retargeting.tasks.hoi.head_avoidance.robot_head`) and ``torso_offset`` (the
        locomotion torso frame's rotation offset) turn the head-relation offset on; ``parts_dir``: the object's
        convex parts (its sphere set); ``placed``: the stage-1 placement ``[T, P, 4, 4]`` if already made
        (:func:`~extreme_motion_retargeting.tasks.hoi.object_stage.place_object`)."""
        cfg = {**OBJECT_DEFAULTS, **(settings or {})}
        T = clip.num_frames
        if placed is None:
            delta = place_object(clip, scene)
        else:
            delta = np.asarray(placed, dtype=np.float64)[:, 0, :3, 3] - clip.part_poses()[:, 0, :3, 3]
        diag: dict[str, Any] = {}
        hw = np.zeros(T)
        if cfg["head_relation"] and head is not None and torso is not None:
            dh, hw, hd = head_relation_offset(clip, scene, delta, torso, head, torso_offset, cfg)
            diag.update(hd)
            if dh is not None:
                delta = delta + dh
        speed = float(cfg["rest_speed_mps"])
        in_rest = np.zeros(T, dtype=bool)
        if speed > 0.0 and T >= 2:
            rh, rd = rest_hold(clip, moved(clip.object_poses, delta), speed)
            if rh is not None:
                delta = delta + rh
                diag.update(rd)
            v = np.linalg.norm(np.diff(clip.object_poses[:, :3, 3], axis=0), axis=1) * float(clip.fps)
            rest = np.zeros(T, dtype=bool)
            rest[1:] |= v < speed
            rest[:-1] |= v < speed
            if rest.any():
                from scipy.ndimage import binary_dilation

                in_rest = binary_dilation(rest, iterations=4)
        placed = moved(clip.part_poses(), delta)
        held_part = -1 if clip.articulated else 0
        hold = np.zeros(T)
        share = np.zeros((T, 2))
        grasp = np.linalg.inv(np.asarray(plan.palm_in_part, dtype=np.float64))
        carrier = np.zeros(T, dtype=np.int64)
        two = np.zeros(T)
        rel = np.tile(np.eye(4), (T, 1, 1))
        table = np.zeros(T, dtype=bool)
        spheres = np.zeros((0, 4))
        if held_part >= 0:
            low = lowest_vertices(clip.parts, placed)
            height = low[:, 2] - support_heights(clip, scene, low[:, :2])
            lo, hi = cfg["hold_lift_m"]
            lifted = np.clip((height - float(lo)) / max(float(hi) - float(lo), 1e-9), 0.0, 1.0)
            c = np.clip(np.asarray(plan.contact, dtype=np.float64), 0.0, 1.0) * (np.asarray(plan.part) == held_part)
            hold = lifted * c.max(axis=1)
            if in_rest.any():
                hold = np.where(in_rest, np.minimum(hold, 1.0 - 1e-6), hold)
            tot = c.sum(axis=1, keepdims=True)
            share = np.where(tot > 0, c / np.maximum(tot, 1e-12), 0.0)
            carrier = np.argmax(c, axis=1)
            two = lifted * c.min(axis=1)
            idx = np.arange(T)
            rel = grasp[idx, carrier] @ np.asarray(plan.palm_in_part, dtype=np.float64)[idx, 1 - carrier]
            if clip.table_poses is not None and clip.table_vertices is not None:
                over = support_heights(clip, scene, low[:, :2]) > 0
                table = over & (height < float(cfg["table_near_m"])) & (hold > 0)
            spheres = part_spheres(clip, clip.parts[held_part], parts_dir, int(cfg["object_spheres"]),
                                   float(cfg["object_sphere_inflate_m"]))
            diag.update({"object_hold_frames": int((hold >= 1.0).sum()), "object_two_hand_frames": int((two > 0.5).sum()),
                         "object_table_frames": int(table.sum()), "object_spheres": int(len(spheres))})
        return cls(placed=placed, offset=delta, held_part=held_part, hold=hold, share=share, grasp=grasp,
                   carrier=carrier, two_hand=two, rel=rel, head=hw, table=table, spheres=spheres, diagnostics=diag,
                   rest_speed=speed, _clip=clip if speed > 0.0 else None)

    def ride(self, palms: np.ndarray) -> np.ndarray:
        """``[T, 4, 4]`` the held part's pose on the hands with palms ``palms [T, 2, 4, 4]``: the carrier's
        ``palm G``, turned and moved toward the other hand's by that hand's share."""
        T = self.num_frames
        idx = np.arange(T)
        X = palms @ self.grasp  # [T, 2, 4, 4]
        c = self.carrier
        Xc, Xo = X[idx, c], X[idx, 1 - c]
        a = self.share[idx, 1 - c]
        out = Xc.copy()
        mix = a > 0
        if mix.any():
            out[mix, :3, 3] = (1.0 - a[mix])[:, None] * Xc[mix, :3, 3] + a[mix, None] * Xo[mix, :3, 3]
            out[mix, :3, :3] = blend_rotations(Xc[mix, :3, :3], Xo[mix, :3, :3], a[mix])
        return out

    def part_poses(self, palms: np.ndarray) -> np.ndarray:
        """``[T, P, 4, 4]`` the parts' poses with the achieved palms ``palms [T, 2, 4, 4]`` (right, left): the
        placed poses, the held part moved onto :meth:`ride` by ``hold``."""
        out = np.array(self.placed, copy=True)
        if self.held_part < 0 or not (self.hold > 0).any():
            return out
        k = self.held_part
        X = self.ride(palms)
        P0 = self.placed[:, k]
        h = self.hold
        out[:, k, :3, 3] = (1.0 - h)[:, None] * P0[:, :3, 3] + h[:, None] * X[:, :3, 3]
        out[:, k, :3, :3] = blend_rotations(P0[:, :3, :3], X[:, :3, :3], h)
        full = h >= 1.0
        out[full, k] = X[full]
        if self._clip is not None and self.rest_speed > 0.0:
            rh, _ = rest_hold(self._clip, out[:, 0], self.rest_speed)
            if rh is not None:
                out[:, :, :3, 3] += rh[:, None]
        return out


__all__ = ["OBJECT_DEFAULTS", "ObjectModel", "head_relation_offset", "object_spheres", "part_spheres", "torso_estimate"]
