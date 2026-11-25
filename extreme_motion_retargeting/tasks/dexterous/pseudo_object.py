"""Object fields for the penetration terms of Eq. 12 (``delta_s``) and the hard test of App. D.

* :class:`PseudoObject` (CARD App. D, Fig. 12): without an object mesh, the positions ``c_f`` of
  every frame's active anchors (palm excluded) are expressed in that frame's human wrist frame
  and accumulated over the clip; their convex hull is the pseudo-object. A query at frame ``t``
  maps the points into frame ``t``'s wrist frame and measures the depth inside the hull.
* :class:`LocalPseudoObject` (what the solver uses, :func:`build_pseudo_object`): the same hull
  built per frame from the anchors of frame ``t``, widened to the nearest anchor frames where it
  is degenerate (too few points, coplanar, or thinner than the hard-test floor). The whole-clip
  hull would hold space the demonstrating hand itself occupies on other frames.
* :class:`MeshObjectSDF`: a tracked object mesh with a per-frame pose (motion capture). The
  exact signed distance is precomputed on a dense voxel grid in the object frame and read
  with trilinear interpolation in torch.

Both expose ``kind`` (``"pseudo"`` / ``"mesh"``, which picks ``w_obj`` of Tab. 5),
``penetration(points_world[B, P, 3], t) -> depth[B, P]`` (meters, positive inside, 0
outside) and ``for_frame(t)``, a one-argument closure for the costs.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import torch
import trimesh

from extreme_motion_retargeting.geometry.convex_sdf import ConvexHullSDF
from scipy.optimize import linprog
from scipy.spatial import cKDTree

from extreme_motion_retargeting.geometry.mesh import (
    closest_point_on_triangles,
    point_mesh_distance_torch,
    points_inside_mesh,
    solid_union,
)
from extreme_motion_retargeting.human.regions import PALM_REGIONS

# Regions left out of the pseudo-object cloud ("palm excluded", App. D): all three palm-type
# regions, pinky_base included (palm skin on the human hand).
PSEUDO_EXCLUDED: tuple[str, ...] = tuple(PALM_REGIONS)


class PseudoObject:
    """Convex hull of the clip's anchor centres in the human wrist frame (App. D).

    Args:
        rotations: ``[T, 3, 3]`` wrist frame of each frame (columns are the axes; the human
            ``W^H`` of Eq. 7, ``HumanHandSequence.palm_frames``).
        origins: ``[T, 3]`` wrist frame origin (the wrist keypoint ``g_0``).
        points_local: ``[M, 3]`` accumulated anchor centres in the wrist frame.

    The wrist frame of frame ``t`` maps a world point ``x`` to ``R_t^T (x - o_t)``. An
    empty or degenerate cloud (fewer than 4 non-coplanar points) gives no object: the depth
    is 0 everywhere (``is_empty``).
    """

    kind = "pseudo"

    def __init__(self, rotations: np.ndarray, origins: np.ndarray, points_local: np.ndarray) -> None:
        self.rotations = np.asarray(rotations, np.float64).reshape(-1, 3, 3)
        self.origins = np.asarray(origins, np.float64).reshape(-1, 3)
        self.points_local = np.asarray(points_local, np.float64).reshape(-1, 3)
        self.hull = ConvexHullSDF(self.points_local)
        if self.hull.is_empty:
            self.center, self.radius = np.zeros(3), 0.0
        else:
            v = self.hull.vertices
            self.center = 0.5 * (v.min(0) + v.max(0))
            self.radius = float(np.linalg.norm(v - self.center, axis=-1).max())
        self._cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def from_anchors(
        cls,
        hand: Any,
        anchors: Any,
        *,
        exclude: Sequence[str] | None = None,
    ) -> "PseudoObject":
        """Accumulate the active anchors of ``anchors`` (per human region) over the clip.

        Args:
            hand: :class:`extreme_motion_retargeting.human.HumanHandSequence` (wrist frames from its keypoints).
            anchors: :class:`extreme_motion_retargeting.contact.ContactAnchors` (``region_names``, ``c``, ``active``).
            exclude: regions left out (default :data:`PSEUDO_EXCLUDED`, the palm-type regions).
        """
        if exclude is None:
            exclude = PSEUDO_EXCLUDED
        R, o = hand.palm_frames()
        keep = np.asarray([r not in set(exclude) for r in anchors.region_names])
        act = np.asarray(anchors.active, bool) & keep[None]
        t_idx, r_idx = np.nonzero(act)
        c = np.asarray(anchors.c, np.float64)[t_idx, r_idx]
        local = np.einsum("nji,nj->ni", R[t_idx], c - o[t_idx])  # R_t^T (c - o_t)
        return cls(R, o, local)

    @property
    def is_empty(self) -> bool:
        return self.hull.is_empty

    @property
    def num_frames(self) -> int:
        return len(self.rotations)

    def _tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        key = (ref.device, ref.dtype)
        if key not in self._cache:
            self._cache[key] = (
                torch.as_tensor(self.rotations, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.origins, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.center, dtype=ref.dtype, device=ref.device),
            )
        return self._cache[key]

    def to_local(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """World points ``[..., 3]`` -> frame ``t``'s wrist frame."""
        R, o, _ = self._tensors(points_world)
        return (points_world - o[t]) @ R[t]

    def signed_distance(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Signed distance to the hull at frame ``t`` (negative inside; outside a lower bound)."""
        return self.hull.lower_bound(self.to_local(points_world, t))

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) of ``points_world[..., 3]`` inside the hull at frame ``t``.

        Only points inside the hull's bounding sphere are evaluated against the planes (the
        others cannot be inside); the result is the same as a full evaluation.
        """
        out = points_world.new_zeros(points_world.shape[:-1])
        if self.is_empty:
            return out
        local = self.to_local(points_world, t)
        _, _, center = self._tensors(points_world)
        near = ((local - center) ** 2).sum(-1) <= self.radius**2
        if near.any():
            depth = (-self.hull.lower_bound(local[near])).clamp(min=0.0)
            out = out.masked_scatter(near, depth)
        return out

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        """``points_world[B, P, 3] -> depth[B, P]`` at frame ``t`` (for :class:`FrameTargets`)."""
        return lambda pts: self.penetration(pts, t)

    def human_penetration(self, hand: Any) -> np.ndarray:
        """Diagnostic: deepest human-mesh vertex inside the hull per frame, ``[T]`` (m).

        App. D expects the demonstrating hand to wrap the hull "with little penetration";
        large values mean the hull covers space the hand occupies (e.g. anchors activated
        before the finger reaches the object), which then also blocks the robot hand.
        """
        v = torch.as_tensor(np.asarray(hand.vertices, np.float64))
        return np.asarray([float(self.penetration(v[t], t).max()) if v.shape[1] else 0.0
                           for t in range(len(v))])

    def hull_mesh(self) -> trimesh.Trimesh:
        """The hull as a mesh in the wrist frame (for visualization)."""
        return trimesh.Trimesh(self.hull.vertices, self.hull.simplices, process=False)


# --------------------------------------------------------------------------- local hulls
def _pseudo_cloud(hand: Any, anchors: Any, exclude: Sequence[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Wrist frames and the per-frame non-palm anchor centres in their own wrist frame.

    Returns ``R[T, 3, 3]``, ``o[T, 3]``, ``local[T, R, 3]`` (``R_t^T (c - o_t)``) and the
    activity ``act[T, R]`` with the excluded regions masked out.
    """
    R, o = hand.palm_frames()
    keep = np.asarray([r not in set(exclude) for r in anchors.region_names], bool)
    act = np.asarray(anchors.active, bool) & keep[None]
    local = np.einsum("tji,trj->tri", R, np.asarray(anchors.c, np.float64) - o[:, None])
    return np.asarray(R, np.float64), np.asarray(o, np.float64), local, act


# Default thickness a local hull needs to count as an object (m): the App. D hard-test floor
# delta_max (Tab. 5, 3 mm). A thinner hull can never hold a point deeper than delta_max, so the
# hard test could never fire on it (and the barrier, eps = 2 mm, barely or never).
DEFAULT_MIN_INRADIUS: float = 0.003


def hull_inradius(hull: ConvexHullSDF) -> float:
    """Radius (m) of the largest ball inside ``hull``: the deepest any point can sit in it.

    The depth of Eq. 12 is ``-max_i (n_i . x + b_i)``, so no query point can be deeper than
    this radius. Exact (Chebyshev centre, a small LP in mm); 0 for an empty hull.
    """
    if hull.is_empty:
        return 0.0
    n, b = hull.equations[:, :3], hull.equations[:, 3] * 1000.0
    # Cheap bounds first. Upper: the hull lies in the slab between every facet plane and the
    # farthest vertex, so 2 r <= that slab width. Lower: the vertex centroid is inside.
    width = (-(hull.vertices * 1000.0) @ n.T - b).max(axis=0)
    upper = 0.5 * float(width.min())
    centre = hull.vertices.mean(axis=0) * 1000.0
    lower = float(-(n @ centre + b).max())
    if upper - lower <= 1e-9:
        return max(0.0, lower) / 1000.0
    res = linprog(c=[0.0, 0.0, 0.0, -1.0], A_ub=np.c_[n, np.ones(len(n))], b_ub=-b,
                  bounds=[(None, None)] * 3 + [(0.0, None)], method="highs")
    r = float(res.x[3]) if res.success else lower
    return min(max(r, lower, 0.0), upper) / 1000.0


class LocalPseudoObject:
    """Pseudo-object whose hull depends on the frame.

    App. D builds one hull from the anchors of the whole clip (:class:`PseudoObject`). Here
    each frame ``t`` gets the convex hull of the non-palm anchor centres of the frames
    ``[t - k, t + k]`` (``k = 0``, the default, is the frame's own anchors; all in the human
    wrist frame, as in App. D).

    A range's hull is *degenerate* when it has fewer than ``min_points`` points, when they are
    coplanar (Qhull fails), or when it is too thin to hold anything: its inradius (the deepest
    any point can sit in it, :func:`hull_inradius`) is below ``min_inradius`` (default 3 mm,
    the hard-test floor ``delta_max``). ``min_inradius = 0`` keeps only the point-count and
    coplanarity tests.

    A degenerate range is widened: the hull takes the anchor frames nearest to ``t`` (by frame
    distance, the later one on a tie), one anchor frame at a time, starting from those inside
    the window, until the hull is not degenerate. An anchor-free frame thus borrows the nearest
    grasp's anchors and the range never jumps past an anchor frame that is closer. The smallest
    such set is found by bisection (the inradius only grows when anchor frames are added). If
    even the whole clip is degenerate, the frame has no object (depth 0).

    The hulls are built once at construction; frames whose range holds the same anchor
    frames share one hull. ``frame_hull[t]`` is the hull index of frame ``t`` (-1 = none),
    ``frame_range[t]`` the ``[a, b)`` range finally used (for a widened frame, from its first to
    its last borrowed anchor frame) and ``widened[t]`` whether the range was widened.
    ``inradii[h]`` is the inradius (m) of hull ``h``.
    """

    kind = "pseudo"

    def __init__(
        self,
        rotations: np.ndarray,
        origins: np.ndarray,
        local: np.ndarray,
        active: np.ndarray,
        *,
        k: int = 0,
        min_points: int = 4,
        min_inradius: float = DEFAULT_MIN_INRADIUS,
    ) -> None:
        if k < 0:
            raise ValueError("k must be >= 0")
        if min_inradius < 0:
            raise ValueError("min_inradius must be >= 0")
        self.rotations = np.asarray(rotations, np.float64).reshape(-1, 3, 3)
        self.origins = np.asarray(origins, np.float64).reshape(-1, 3)
        local = np.asarray(local, np.float64)
        active = np.asarray(active, bool)
        T = len(self.rotations)
        if local.shape[0] != T or active.shape[0] != T:
            raise ValueError("local / active must have one row per frame")
        self.k, self.min_points = int(k), int(min_points)
        self.min_inradius = float(min_inradius)
        has = active.any(axis=1)
        anchor_frames = np.flatnonzero(has)  # a range's hull depends only on its anchor frames
        self._local, self._active = local, active
        self.hulls: list[ConvexHullSDF] = []
        self.centers: list[np.ndarray] = []
        self.radii: list[float] = []
        self.num_points: list[int] = []
        self.inradii: list[float] = []
        # (first, last + 1) anchor frame -> (hull or None if degenerate, points, inradius)
        built: dict[tuple[int, int], tuple[ConvexHullSDF | None, int, float]] = {}
        used: dict[tuple[int, int], int] = {}  # key -> index into self.hulls
        self.frame_hull = np.full(T, -1, dtype=np.int64)
        self.frame_range = np.zeros((T, 2), dtype=np.int64)
        self.widened = np.zeros(T, dtype=bool)

        def key_of(i0: int, i1: int) -> tuple[int, int] | None:
            """Frame key of the anchor frames ``anchor_frames[i0:i1]``; None when empty."""
            return None if i1 <= i0 else (int(anchor_frames[i0]), int(anchor_frames[i1 - 1]) + 1)

        def span(a: int, b: int) -> tuple[int, int]:
            """Indices ``[i0, i1)`` into ``anchor_frames`` of the anchor frames inside ``[a, b)``."""
            return (int(np.searchsorted(anchor_frames, a, side="left")),
                    int(np.searchsorted(anchor_frames, b, side="left")))

        def valid(key: tuple[int, int] | None) -> bool:
            if key is None:
                return False
            if key not in built:
                a, b = key
                pts = local[a:b][active[a:b]]
                hull = ConvexHullSDF(pts) if len(pts) >= max(4, self.min_points) else None
                r = 0.0 if hull is None or hull.is_empty else hull_inradius(hull)
                ok = hull is not None and not hull.is_empty and r >= self.min_inradius
                built[key] = (hull if ok else None, len(pts), r)
            return built[key][0] is not None

        def register(key: tuple[int, int] | None) -> int:
            if not valid(key):
                return -1
            if key not in used:
                hull, n_pts, r = built[key]
                v = hull.vertices
                c = 0.5 * (v.min(0) + v.max(0))
                self.hulls.append(hull)
                self.centers.append(c)
                self.radii.append(float(np.linalg.norm(v - c, axis=-1).max()))
                self.num_points.append(n_pts)
                self.inradii.append(r)
                used[key] = len(self.hulls) - 1
            return used[key]

        n_af = len(anchor_frames)
        for t in range(T):
            a0, b0 = max(0, t - self.k), min(T, t + self.k + 1)
            i0, i1 = span(a0, b0)
            key = key_of(i0, i1)
            rng = (a0, b0)
            if not valid(key) and n_af:
                self.widened[t] = True
                key = self._nearest_anchor_key(t, i0, i1, anchor_frames, key_of, valid)
                if key is not None:
                    rng = key
            self.frame_hull[t] = register(key)
            self.frame_range[t] = rng
        self._cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def _nearest_anchor_key(
        t: int,
        i0: int,
        i1: int,
        anchor_frames: np.ndarray,
        key_of: Callable[[int, int], tuple[int, int] | None],
        valid: Callable[[tuple[int, int] | None], bool],
    ) -> tuple[int, int] | None:
        """Key of the fewest anchor frames nearest to ``t`` (holding ``[i0, i1)``) with a valid hull.

        The anchor frames ordered by distance to ``t`` (the later one on a tie) are a sequence
        of nested index intervals; validity is monotone along it (more points only enlarge
        the hull), so the shortest valid prefix is found by exponential search + bisection.
        Returns None when even all anchor frames give a degenerate hull.
        """
        n = len(anchor_frames)
        steps = [(i0, i1)]  # steps[m]: interval of the m anchor frames nearest to t beyond [i0, i1)
        last = n - (i1 - i0)  # index of the step that holds every anchor frame

        def step_at(m: int) -> tuple[int, int]:
            while len(steps) <= m:
                lo, hi = steps[-1]
                left = t - int(anchor_frames[lo - 1]) if lo > 0 else None
                right = int(anchor_frames[hi]) - t if hi < n else None
                if right is not None and (left is None or right <= left):
                    steps.append((lo, hi + 1))
                else:
                    steps.append((lo - 1, hi))
            return steps[m]

        # step 0 is known to be degenerate; exponential search for a valid step, then bisection.
        bad, good, m = 0, None, 1
        while m < last:
            if valid(key_of(*step_at(m))):
                good = m
                break
            bad, m = m, 2 * m
        if good is None:
            if last < 1 or not valid(key_of(*step_at(last))):
                return None
            good = last
        while good - bad > 1:
            mid = (good + bad) // 2
            if valid(key_of(*step_at(mid))):
                good = mid
            else:
                bad = mid
        return key_of(*step_at(good))

    @classmethod
    def from_anchors(
        cls,
        hand: Any,
        anchors: Any,
        *,
        exclude: Sequence[str] | None = None,
        **kwargs: Any,
    ) -> "LocalPseudoObject":
        """Per-frame hulls of ``anchors`` (palm excluded as in :meth:`PseudoObject.from_anchors`).

        ``kwargs`` go to the constructor (``k``, ``min_points``, ``min_inradius``).
        """
        if exclude is None:
            exclude = PSEUDO_EXCLUDED
        R, o, local, act = _pseudo_cloud(hand, anchors, exclude)
        return cls(R, o, local, act, **kwargs)

    # ------------------------------------------------------------------ queries
    @property
    def num_frames(self) -> int:
        return len(self.rotations)

    @property
    def is_empty(self) -> bool:
        """True when no frame has a hull."""
        return not self.hulls

    @property
    def points_local(self) -> np.ndarray:
        """All non-palm anchor centres of the clip in the wrist frame (as :class:`PseudoObject`)."""
        return self._local[self._active]

    def hull_at(self, t: int) -> ConvexHullSDF | None:
        h = int(self.frame_hull[t])
        return None if h < 0 else self.hulls[h]

    def _tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        key = (ref.device, ref.dtype)
        if key not in self._cache:
            self._cache[key] = (
                torch.as_tensor(self.rotations, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.origins, dtype=ref.dtype, device=ref.device),
            )
        return self._cache[key]

    def to_local(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        R, o = self._tensors(points_world)
        return (points_world - o[t]) @ R[t]

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) inside the hull of frame ``t`` (0 where it has none)."""
        out = points_world.new_zeros(points_world.shape[:-1])
        h = int(self.frame_hull[t])
        if h < 0:
            return out
        hull = self.hulls[h]
        local = self.to_local(points_world, t)
        center = torch.as_tensor(self.centers[h], dtype=local.dtype, device=local.device)
        near = ((local - center) ** 2).sum(-1) <= self.radii[h] ** 2
        if near.any():
            depth = (-hull.lower_bound(local[near])).clamp(min=0.0)
            out = out.masked_scatter(near, depth)
        return out

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda pts: self.penetration(pts, t)

    def human_penetration(self, hand: Any) -> np.ndarray:
        """Deepest human-mesh vertex inside the frame's hull, ``[T]`` (m); see :class:`PseudoObject`."""
        return field_human_depth(self, hand)

    def info(self) -> dict[str, Any]:
        """Summary for logs: hull count, frames without a hull, widened frames, points and inradius.

        ``frames_widened`` counts every widened frame, anchor-free frames
        (approach, release) included; ``frames_widened_with_anchors`` only the frames that
        carry anchors of their own (those graded by the metrics). The inradius (deepest
        possible point, mm) is taken over the frames that have a hull.
        """
        has_hull = self.frame_hull >= 0
        n_pts = np.asarray([self.num_points[h] if h >= 0 else 0 for h in self.frame_hull])
        r_mm = np.asarray([self.inradii[h] * 1000.0 for h in self.frame_hull[has_hull]])
        has_anchor = self._active.any(axis=1)
        return {
            "k": self.k, "min_points": self.min_points, "min_inradius_mm": self.min_inradius * 1000.0,
            "num_hulls": len(self.hulls),
            "frames": int(len(self.frame_hull)), "frames_with_anchors": int(has_anchor.sum()),
            "frames_without_hull": int(np.sum(~has_hull)),
            "frames_widened": int(self.widened.sum()),
            "frames_widened_with_anchors": int(np.sum(self.widened & has_anchor)),
            "points_per_frame_median": float(np.median(n_pts)) if len(n_pts) else 0.0,
            "range_frames_median": float(np.median(np.diff(self.frame_range, axis=1))) if len(n_pts) else 0.0,
            "inradius_mm_median": float(np.median(r_mm)) if len(r_mm) else 0.0,
            "inradius_mm_min": float(r_mm.min()) if len(r_mm) else 0.0,
        }


def field_human_depth(field: Any, hand: Any) -> np.ndarray:
    """Deepest human-mesh vertex inside ``field`` per frame, ``[T]`` (m); 0 without vertices.

    Works for any object field with ``penetration(points_world, t)`` (the human vertices are
    scored as if they were robot surface samples).
    """
    v = torch.as_tensor(np.asarray(hand.vertices, np.float64))
    T = int(hand.num_frames)
    if v.ndim != 3 or v.shape[1] == 0:
        return np.zeros(T)
    with torch.no_grad():
        return np.asarray([float(field.penetration(v[t], t).max()) for t in range(T)])


def build_pseudo_object(hand: Any, anchors: Any, config: Any) -> LocalPseudoObject:
    """The solver's pseudo-object: the per-frame :class:`LocalPseudoObject` with the
    ``pseudo_min_points`` / ``pseudo_min_inradius_mm`` of ``config`` (``SolverConfig``)."""
    return LocalPseudoObject.from_anchors(
        hand, anchors, k=0, min_points=int(config.pseudo_min_points),
        min_inradius=float(config.pseudo_min_inradius_mm) / 1000.0,
    )


class MeshObjectSDF:
    """Penetration depth into a tracked mesh (motion capture, App. D), via a voxel SDF.

    Args:
        mesh: object mesh in its own frame.
        poses: ``[T, 4, 4]`` (or ``[4, 4]``) world poses of the object per frame.
        voxel: grid spacing (m). ASSUMPTION: 1.5 mm by default. The SDF is linear across a
            cell wherever one face is closest at all eight corners, so trilinear interpolation
            is exact there; the error is confined to cells crossing the medial axis or near
            convex edges and corners (a fraction of a millimeter at 1.5 mm, measured in the
            tests), fine for the inside depth of Eq. 12 (allowance 2 mm, hard floor 3 mm).
        margin: grid padding around the mesh bounds (m); points outside the grid are outside
            the object (depth 0).
        max_cells: cap on the cells per axis; the spacing is enlarged if needed.
        method: how the unsigned node distances are computed. ``"candidates"`` (default):
            exact point-triangle distance to the faces owning the nearest dense surface
            samples (an upper bound, see :meth:`_candidate_distance`), then made exact for
            every node whose bound is within ``exact_band`` + one voxel of the surface
            (:meth:`_refine_band`, on ``device``); ``"exact"``: brute force over all triangles
            (:func:`extreme_motion_retargeting.geometry.point_mesh_distance_torch`).
        exact_band: distance (m) below which ``"candidates"`` node values are exact.
            ASSUMPTION: default ``max(4.5 mm, 2 voxels)``: it covers every cell that
            straddles the surface and the whole Eq. 12 regime (allowance 2 mm, hard floor
            3 mm). Deeper / farther nodes keep the candidate upper bound (off by at most the
            surface sample covering radius), which only changes depths that are rejected
            anyway.
        device: device of the ``"exact"`` computation and of the band refinement (default
            CUDA when available). The grid itself is stored on the CPU and copied to each query device once.

    The sign of each node comes from the inside test (:func:`extreme_motion_retargeting.geometry.points_inside_mesh`:
    ray test for watertight meshes, per body for several shells, else the generalized
    winding number). A watertight mesh with several overlapping shells is first replaced by
    its solid union (:func:`extreme_motion_retargeting.geometry.mesh.solid_union`, attribute ``surface_mesh``), so
    depths are measured to the object's surface and not to faces buried in another shell.
    """

    kind = "mesh"

    def __init__(
        self,
        mesh: trimesh.Trimesh,
        poses: np.ndarray | None = None,
        *,
        voxel: float = 0.0015,
        margin: float = 0.006,
        max_cells: int = 160,
        method: str = "candidates",
        exact_band: float | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if method not in ("candidates", "exact"):
            raise ValueError(f"method must be 'candidates' or 'exact', got {method!r}")
        self.mesh = mesh
        # Distances and signs are taken w.r.t. the solid's surface: a watertight mesh with
        # overlapping shells is replaced by its union (faces buried in another shell dropped).
        self.surface_mesh = solid_union(mesh)
        self.method = method
        poses = np.eye(4)[None] if poses is None else np.asarray(poses, np.float64)
        self.poses = poses.reshape(-1, 4, 4)
        if len(self.poses) == 0:
            raise ValueError("poses must hold at least one pose")
        self.inv_poses = np.linalg.inv(self.poses)
        lo = np.asarray(mesh.bounds[0], np.float64) - margin
        hi = np.asarray(mesh.bounds[1], np.float64) + margin
        voxel = max(float(voxel), float((hi - lo).max()) / (max_cells - 1))
        shape = np.ceil((hi - lo) / voxel).astype(int) + 1
        self.origin, self.voxel, self.shape = lo, voxel, tuple(int(s) for s in shape)
        self.exact_band = max(0.0045, 2.0 * voxel) if exact_band is None else float(exact_band)
        self.grid = self._compute_grid(device)  # [nx, ny, nz] float32, negative inside
        self._cache: dict[tuple[torch.device, torch.dtype], tuple[torch.Tensor, ...]] = {}

    def _compute_grid(self, device: torch.device | str | None) -> torch.Tensor:
        axes = [self.origin[i] + self.voxel * np.arange(self.shape[i]) for i in range(3)]
        nodes = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
        if self.method == "exact":
            dist = self._exact_distance(nodes, device)
        else:
            # The +1 voxel slack also catches nodes whose bound overestimates (< 1 mm measured).
            dist = self._refine_band(nodes, self._candidate_distance(nodes), self.exact_band + self.voxel, device)
        inside = points_inside_mesh(nodes, self.surface_mesh)
        sdf = np.where(inside, -dist, dist)
        return torch.as_tensor(sdf.reshape(self.shape), dtype=torch.float32)

    @staticmethod
    def _device(device: torch.device | str | None) -> torch.device:
        if device is not None:
            return torch.device(device)
        return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    def _exact_distance(self, nodes: np.ndarray, device: torch.device | str | None) -> np.ndarray:
        """Brute-force exact distance of every node to every triangle (CUDA if available)."""
        dev = self._device(device)
        V = torch.as_tensor(np.asarray(self.surface_mesh.vertices), dtype=torch.float64, device=dev)
        Fc = torch.as_tensor(np.asarray(self.surface_mesh.faces), dtype=torch.long, device=dev)
        out = []
        for i in range(0, len(nodes), 1 << 16):
            d, _, _ = point_mesh_distance_torch(torch.as_tensor(nodes[i : i + (1 << 16)], device=dev), V, Fc)
            out.append(d.cpu())
        return torch.cat(out).numpy()

    def _candidate_distance(self, nodes: np.ndarray, k: int = 8) -> np.ndarray:
        """Exact point-triangle distance to the faces of the ``k`` nearest dense surface samples.

        ASSUMPTION (speed): the surface is sampled at ``voxel / 2`` spacing (plus every face
        centroid, so no face is missed); each node takes the exact distance to the triangles
        that own its ``k`` nearest samples. The value is an upper bound of the true distance
        that equals it whenever the closest triangle owns one of those samples. That fails
        near fans of skinny triangles (cylinder caps, capsule poles): there the bound was
        measured up to ~0.5 mm too large at 1.5 mm spacing, also for nodes on the surface,
        so :meth:`_refine_band` recomputes the exact distance near the surface. Elsewhere
        the error is at most the sample covering radius.
        """
        mesh = self.surface_mesh
        count = int(min(2_000_000, max(1000, np.ceil(mesh.area / (0.5 * self.voxel) ** 2))))
        pts, face_idx = trimesh.sample.sample_surface(mesh, count, seed=0)
        pts = np.concatenate([np.asarray(pts), np.asarray(mesh.triangles_center)])
        face_idx = np.concatenate([np.asarray(face_idx), np.arange(len(mesh.faces))])
        tree = cKDTree(pts)
        k = min(k, len(pts))
        _, nn = tree.query(nodes, k=k)
        nn = nn.reshape(len(nodes), k)
        tri = torch.as_tensor(np.array(mesh.triangles, dtype=np.float64))  # [F, 3, 3]
        out = np.empty(len(nodes))
        step = 1 << 17
        for i in range(0, len(nodes), step):
            p = torch.as_tensor(nodes[i : i + step])[:, None]  # [n, 1, 3]
            f = torch.as_tensor(face_idx[nn[i : i + step]])  # [n, k]
            t = tri[f]  # [n, k, 3, 3]
            cp = closest_point_on_triangles(p, t[..., 0, :], t[..., 1, :], t[..., 2, :])
            out[i : i + step] = (cp - p).norm(dim=-1).amin(dim=-1).numpy()
        return out

    def _refine_band(self, nodes: np.ndarray, upper: np.ndarray, band: float,
                     device: torch.device | str | None = None) -> np.ndarray:
        """Exact distance for the nodes whose upper bound ``upper`` is at most ``band``.

        The closest triangle of such a node lies within ``upper <= band`` of it, hence its
        bounding box grown by ``band`` contains the node. Faces are binned by their grown
        boxes on a cubic grid of cell size ``band``; each node is tested exactly against the
        faces binned in its own cell (a superset of the faces within ``band``), so the result
        is the exact distance, not an approximation. The point-triangle tests run on
        ``device`` (default CUDA when available) in chunks of 2^20 pairs (float64).
        """
        sel = np.nonzero(upper <= band)[0]
        out = upper.copy()
        if len(sel) == 0 or band <= 0:
            return out
        tri_np = np.array(self.surface_mesh.triangles, dtype=np.float64)  # [F, 3, 3], writable copy
        h = float(band)
        cell_n = np.floor((nodes[sel] - self.origin) / h).astype(np.int64)  # [S, 3], >= 0
        ncell = cell_n.max(0) + 1
        cmin = np.floor((tri_np.min(1) - band - self.origin) / h).astype(np.int64)
        cmax = np.floor((tri_np.max(1) + band - self.origin) / h).astype(np.int64)
        cmin = np.clip(cmin, 0, ncell - 1)
        cmax = np.clip(cmax, 0, ncell - 1)
        ext = cmax - cmin + 1  # >= 1 per axis (clipping keeps cmin <= cmax)
        n_per_face = ext.prod(1)
        face_rep = np.repeat(np.arange(len(tri_np)), n_per_face)
        k = np.arange(len(face_rep)) - np.repeat(np.cumsum(n_per_face) - n_per_face, n_per_face)
        e = ext[face_rep]
        cells = cmin[face_rep] + np.stack([k % e[:, 0], (k // e[:, 0]) % e[:, 1], k // (e[:, 0] * e[:, 1])], -1)

        def key(c: np.ndarray) -> np.ndarray:
            return (c[:, 0] * ncell[1] + c[:, 1]) * ncell[2] + c[:, 2]

        order = np.argsort(key(cells), kind="stable")
        pair_key, pair_face = key(cells)[order], face_rep[order]
        node_key = key(cell_n)
        start = np.searchsorted(pair_key, node_key, side="left")
        count = np.searchsorted(pair_key, node_key, side="right") - start
        # Every selected node has its closest face in its cell (see above); guard anyway.
        has = count > 0
        sel, start, count = sel[has], start[has], count[has]
        node_rep = np.repeat(np.arange(len(sel)), count)
        offs = np.arange(len(node_rep)) - np.repeat(np.cumsum(count) - count, count)
        faces = pair_face[np.repeat(start, count) + offs]
        dev = self._device(device)
        tri = torch.as_tensor(tri_np, device=dev)
        pts = torch.as_tensor(nodes[sel], device=dev)
        node_rep_t = torch.as_tensor(node_rep, device=dev)
        faces_t = torch.as_tensor(faces, device=dev)
        d = np.empty(len(node_rep))
        step = 1 << 20
        for i in range(0, len(node_rep), step):
            p = pts[node_rep_t[i : i + step]]
            t = tri[faces_t[i : i + step]]
            cp = closest_point_on_triangles(p, t[:, 0], t[:, 1], t[:, 2])
            d[i : i + step] = (cp - p).norm(dim=-1).cpu().numpy()
        bounds = np.cumsum(count) - count
        exact = np.minimum.reduceat(d, bounds) if len(d) else np.zeros(0)
        out[sel] = np.minimum(out[sel], exact)
        return out

    @property
    def num_frames(self) -> int:
        """Number of poses; 1 means a static object valid for every frame."""
        return len(self.poses)

    def _frame(self, t: int) -> int:
        n = len(self.poses)
        if not -n <= int(t) < n:
            raise IndexError(f"frame {t} out of range for an object with {n} poses")
        return int(t)

    def _tensors(self, ref: torch.Tensor) -> tuple[torch.Tensor, ...]:
        key = (ref.device, ref.dtype)
        if key not in self._cache:
            # grid_sample reads (x, y, z) as (W, H, D): store the [nx, ny, nz] grid as [nz, ny, nx].
            vol = self.grid.permute(2, 1, 0).contiguous()[None, None]
            extent = self.voxel * (torch.as_tensor(self.shape, dtype=torch.float64) - 1.0)
            self._cache[key] = (
                vol.to(device=ref.device, dtype=ref.dtype),
                torch.as_tensor(self.inv_poses, dtype=ref.dtype, device=ref.device),
                torch.as_tensor(self.origin, dtype=ref.dtype, device=ref.device),
                extent.to(device=ref.device, dtype=ref.dtype),
            )
        return self._cache[key]

    def signed_distance_local(self, x: torch.Tensor) -> torch.Tensor:
        """Trilinear SDF ``[...]`` at object-frame points ``x[..., 3]`` (+inf off the grid).

        One fused ``grid_sample`` call (``align_corners=True`` puts the normalized
        coordinates -1 / +1 on the first / last node, i.e. plain trilinear interpolation of
        the node values).
        """
        vol, _, origin, extent = self._tensors(x)
        g = 2.0 * (x - origin) / extent - 1.0  # [-1, 1] on the grid box
        inside = (g.abs() <= 1.0).all(-1)
        flat = g.reshape(1, -1, 1, 1, 3)
        val = torch.nn.functional.grid_sample(vol, flat, mode="bilinear", padding_mode="border", align_corners=True)
        val = val.reshape(x.shape[:-1])
        return torch.where(inside, val, torch.full_like(val, float("inf")))

    def signed_distance(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Signed distance ``[...]`` at frame ``t`` (negative inside, +inf off the grid).

        A single pose (static object) serves every frame; otherwise ``t`` must index one of
        the given poses (an ``IndexError`` otherwise, as for :class:`PseudoObject`).
        """
        inv = self._tensors(points_world)[1]
        T = inv[0] if len(inv) == 1 else inv[self._frame(t)]
        local = points_world @ T[:3, :3].T + T[:3, 3]
        return self.signed_distance_local(local)

    def penetration(self, points_world: torch.Tensor, t: int) -> torch.Tensor:
        """Depth ``[...]`` (m, >= 0) of ``points_world[..., 3]`` inside the object at frame ``t``."""
        return (-self.signed_distance(points_world, t)).clamp(min=0.0)

    def for_frame(self, t: int) -> Callable[[torch.Tensor], torch.Tensor]:
        return lambda pts: self.penetration(pts, t)


__all__ = [
    "DEFAULT_MIN_INRADIUS",
    "LocalPseudoObject",
    "MeshObjectSDF",
    "PSEUDO_EXCLUDED",
    "PseudoObject",
    "build_pseudo_object",
    "field_human_depth",
    "hull_inradius",
]
