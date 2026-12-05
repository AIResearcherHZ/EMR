"""Keypoints + object mesh: interaction-mesh retargeting (TopoRetarget's method) on frax and ElastiQP.

The input is what a hand tracker and an object tracker give: the 21 hand keypoints (wrist; thumb
CMC, MCP, IP, tip; MCP, PIP, DIP, tip of the index, middle, ring and little fingers) and the
object (mesh, convex parts, per-frame pose). No hand mesh and no contact labels. The method is
TopoRetarget's (wuji-technology/toporetarget, its solver defaults in
:class:`~extreme_motion_retargeting.tasks.dexterous.config.InteractionMeshSettings`):

* **Wrist.** A palm frame per frame from keypoints 0 / 5 / 9 (:func:`palm_frame`, the MANO
  convention), composed with the robot's alignment (:func:`palm_align`, from the robot at rest).
  The problem is posed in that frame. The robot root sits at a bounded 6-DoF offset (translation,
  XYZ Euler angles) that is pulled toward zero.
* **Interaction mesh, per frame.** The 21 keypoints and ``object_samples`` object surface points
  are tetrahedralized with Delaunay. The object points are sampled once per clip, weighted by
  dihedral curvature and fingertip proximity. The graph Laplacian uses ``exp(-k d)`` edge weights,
  and its value at the source points is the target.
* **Robot keypoints.** The link origins named by a :class:`KeypointMap`.
* **Stage 1 (warm-up).** Bone-direction IK over the 20 finger-chain edges (unit edge directions in
  the root frame against the source's), plus temporal smoothness and the wrist prior. By default it
  runs on the first frame only (`warmup_iters=0`; TopoRetarget runs one step on every frame).
* **Stage 2.** The Laplacian of the robot keypoints with the object points, held to the source
  Laplacian, plus smoothness, a weak bone-direction prior and the wrist prior.
* **Constraints, both stages.** One Gauss-Newton QP per iteration (ElastiQP, elastic rows) under
  a per-iteration box, the joint limits and the wrist-offset limits:
  * linearized hand-object non-penetration rows for each link and each of the ``parts_per_link``
    convex object parts nearest it: its ``rows_per_part`` deepest surface samples, each against
    its binding plane of the part (one witness point per pair made the iterates cycle);
  * in stage 2 only, cross-finger capsule clearance rows.

Everything runs in one compiled ``lax.scan`` over the frames, in float64 on the CPU. The per-frame
topology (Delaunay, Laplacian) is built in NumPy before the scan and counted in the solve time.

Differences from TopoRetarget:

* Frame rate. It resamples clips to 50 Hz. Here frames are solved at the input rate, with the
  smoothness weight scaled by ``(reference_fps / fps)^2``.
* Collision geometry. It uses MuJoCo distances between each link's collision mesh and each convex
  object part. Here link surface samples are tested against the planes of the convex parts.
* Constraint rows. It uses quadratic slacks; here ElastiQP's L1-penalized elastic rows.
* Self-collision clean-up. Its sliding-window post-pass is not ported: the per-frame clearance rows
  already apply its capsule test (EMR's capsules), and :func:`self_gaps_mm` checks the result.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import savgol_filter  # imported here, not in the timed solve (its first import takes ~1-2 s)

from extreme_motion_retargeting.tasks.dexterous import model as M  # sets JAX to CPU / float64 / one thread

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from extreme_motion_retargeting.tasks.dexterous.config import InteractionMeshSettings  # noqa: E402

CHUNK = 64  # frames per compiled scan chunk
MAX_COMPILED = 8  # compiled engines kept per retargeter, memory maps permitting (process-wide budget, as the frax solver)
N_KP = 21
# The 20 (parent, child) edges along the five finger chains of the 21 keypoints.
CHAIN_EDGES = np.asarray([(c[k], c[k + 1]) for c in ((0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (0, 9, 10, 11, 12),
                                                      (0, 13, 14, 15, 16), (0, 17, 18, 19, 20)) for k in range(4)])
FINGERTIPS = (4, 8, 12, 16, 20)
# Operator (palm frame of the keypoints) -> MANO, right hand (TopoRetarget's OPERATOR2MANO_RIGHT).
OPERATOR2MANO_RIGHT = np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


# --------------------------------------------------------------------------- robot keypoints
@dataclass(frozen=True)
class KeypointMap:
    """Robot side of the 21 keypoints.

    * ``links``: one link per keypoint, the keypoint is its origin.
    * ``palm_links``: the links at the index and middle MCPs; they set the palm alignment.
    * ``collision_excluded``: links left out of the hand-object rows.
    """

    links: tuple[str, ...]
    palm_links: tuple[str, str]
    collision_excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.links) != N_KP:
            raise ValueError(f"a keypoint map needs {N_KP} links, got {len(self.links)}")


def _sharpa_wave_right() -> KeypointMap:
    # TopoRetarget's mapping, as configured for the SHARPA Wave in the hand benchmark:
    # * thumb links CMC_VL, MC, MCP_VL, PP, DP, with keypoints 2 / 3 on links 2 / 4;
    # * the other fingers: links MCP_VL, PP, MP, DP, with keypoints PIP / DIP on links 2 / 3;
    # * every finger's root keypoint (thumb CMC, the MCPs) uses the second link (the "link2"
    #   surrogate);
    # * each tip is the fingertip frame.
    links = ["right_hand_C_MC", "right_thumb_MC", "right_thumb_MCP_VL", "right_thumb_DP", "right_thumb_fingertip"]
    for f in ("index", "middle", "ring", "pinky"):
        links += [f"right_{f}_PP", f"right_{f}_MP", f"right_{f}_DP", f"right_{f}_fingertip"]
    excluded = ("right_thumb_CMC_VL",) + tuple(f"right_{f}_MCP_VL" for f in ("index", "middle", "ring", "pinky"))
    return KeypointMap(tuple(links), ("right_index_MCP_VL", "right_middle_MCP_VL"), excluded)


def _unitree_dex5_right() -> KeypointMap:
    # The same rule on the Dex5-1: the wrist on the palm body; the thumb's CMC / MCP / IP on the
    # origins of Link_12R / Link_13R / Link_14R; each finger's MCP / PIP / DIP on Link_k2R / k3R / k4R
    # (the flexion frames); the tips on the fingertip frames of scripts/setup/derive_dex5.py. The
    # yaw and abduction carriers (Link_11R, Link_k1R) sit inside the knuckles and stay out of the
    # hand-object rows, like SHARPA's MCP_VL links.
    links = ["base_link00", "Link_12R", "Link_13R", "Link_14R", "thumb_tip_R"]
    for k, f in zip((2, 3, 4, 5), ("index", "middle", "ring", "pinky")):
        links += [f"Link_{k}2R", f"Link_{k}3R", f"Link_{k}4R", f"{f}_tip_R"]
    excluded = ("Link_11R",) + tuple(f"Link_{k}1R" for k in (2, 3, 4, 5))
    return KeypointMap(tuple(links), ("Link_22R", "Link_32R"), excluded)


def _wuji_hand2_right() -> KeypointMap:
    # TopoRetarget's mapping for Wuji Hand 2.2 (wujihand2_right.json):
    # * wrist (keypoint 0) on the URDF root r_mount; palm alignment uses the index and middle MCP
    #   flexion links (r_*_proximal);
    # * every finger's root keypoint uses its "link2" surrogate (r_*_proximal_abd), followed by
    #   middle, distal and the fingertip query frame;
    # * the five short proximal yokes (r_*_proximal) stay out of hand-object collision rows.
    links = ["r_mount", "r_thumb_proximal_abd", "r_thumb_middle", "r_thumb_distal", "r_thumb_tip"]
    for f in ("index_finger", "middle_finger", "ring_finger", "pinky"):
        links += [f"r_{f}_proximal_abd", f"r_{f}_middle", f"r_{f}_distal", f"r_{f}_tip"]
    excluded = ("r_thumb_proximal", "r_index_finger_proximal", "r_middle_finger_proximal",
                "r_ring_finger_proximal", "r_pinky_proximal")
    return KeypointMap(tuple(links), ("r_index_finger_proximal", "r_middle_finger_proximal"), excluded)


def _rp_hand_right() -> KeypointMap:
    # The same rule on the RP Hand: the wrist on the palm body; the thumb's CMC / MCP / IP on the
    # origins of finger11_link (the rotation housing) / finger12_link / finger13_link; each finger's
    # MCP / PIP on finger{k}1_link / finger{k}2_link and its DIP on the DIP frame <finger>_dip_R of
    # scripts/setup/derive_rp_hand.py (the PIP drives one rigid link to the fingertip); the tips on
    # the fingertip frames. Every link is a real body surface, so none is left out of the rows.
    links = ["base_link", "finger11_link", "finger12_link", "finger13_link", "thumb_tip_R"]
    for k, f in zip((2, 3, 4, 5), ("index", "middle", "ring", "pinky"), strict=True):
        links += [f"finger{k}1_link", f"finger{k}2_link", f"{f}_dip_R", f"{f}_tip_R"]
    return KeypointMap(tuple(links), ("finger21_link", "finger31_link"))


KEYPOINT_MAPS: dict[str, KeypointMap] = {
    "sharpa_wave": _sharpa_wave_right(),
    "unitree_dex5": _unitree_dex5_right(),
    "wuji_hand2": _wuji_hand2_right(),
    "rp_hand": _rp_hand_right(),
}


# --------------------------------------------------------------------------- geometry helpers (NumPy)
def palm_frame(keypoints: np.ndarray) -> np.ndarray:
    """``[3, 3]`` palm frame (MANO convention) of ``[21, 3]`` keypoints, from keypoints 0 / 5 / 9.

    A port of TopoRetarget's (and dex-retargeting's) ``estimate_frame_from_hand_points``.
    """
    points = np.asarray(keypoints, np.float64)[[0, 5, 9]]
    x_vector = points[0] - points[2]
    points = points - points.mean(0, keepdims=True)
    _, _, v = np.linalg.svd(points)
    normal = v[2].copy()
    x = x_vector - np.dot(x_vector, normal) * normal
    x = x / np.linalg.norm(x)
    z = np.cross(x, normal)
    if np.dot(z, points[1] - points[2]) < 0:
        normal, z = -normal, -z
    return np.stack([x, normal, z], 1)


def euler_xyz(e):
    """Rotation of intrinsic XYZ Euler angles (``Rx @ Ry @ Rz``; MuJoCo's hinge x, y, z chain)."""
    c, s = jnp.cos(e), jnp.sin(e)
    one, zero = jnp.ones(()), jnp.zeros(())
    rx = jnp.array([[one, zero, zero], [zero, c[0], -s[0]], [zero, s[0], c[0]]])
    ry = jnp.array([[c[1], zero, s[1]], [zero, one, zero], [-s[1], zero, c[1]]])
    rz = jnp.array([[c[2], -s[2], zero], [s[2], c[2], zero], [zero, zero, one]])
    return rx @ ry @ rz


def rmat_to_quat(R):
    """wxyz quaternion of a rotation matrix (branch-free Shepperd)."""
    t = jnp.trace(R)
    cands = jnp.stack([
        jnp.array([1.0 + t, R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]),
        jnp.array([R[2, 1] - R[1, 2], 1.0 + 2 * R[0, 0] - t, R[0, 1] + R[1, 0], R[0, 2] + R[2, 0]]),
        jnp.array([R[0, 2] - R[2, 0], R[0, 1] + R[1, 0], 1.0 + 2 * R[1, 1] - t, R[1, 2] + R[2, 1]]),
        jnp.array([R[1, 0] - R[0, 1], R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], 1.0 + 2 * R[2, 2] - t]),
    ])
    k = jnp.argmax(jnp.array([t, R[0, 0], R[1, 1], R[2, 2]]))
    q = cands[k]
    return q / jnp.linalg.norm(q)


def smallest(x, k: int):
    """The ``k`` smallest values of ``x`` along its last axis and their indices, ascending (ties:
    the lower index first). Equal to ``-top_k(-x)`` for distinct values; ``k`` argmin passes,
    faster than XLA's CPU top_k for the small k used here."""
    vals, idx = [], []
    ar = jnp.arange(x.shape[-1])
    for _ in range(int(k)):
        j = jnp.argmin(x, -1)
        vals.append(jnp.take_along_axis(x, j[..., None], -1)[..., 0])
        idx.append(j)
        x = jnp.where(ar == j[..., None], jnp.inf, x)
    return jnp.stack(vals, -1), jnp.stack(idx, -1)


def delaunay_neighbors(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The edges of the Delaunay tetrahedralization of ``points`` as CSR ``(indptr, indices)``."""
    from scipy.spatial import Delaunay

    return Delaunay(points).vertex_neighbor_vertices


def laplacian_topology(points: np.ndarray, decay_k: float, eps: float = 1e-6) -> np.ndarray:
    """``[N, N]`` Laplacian of the Delaunay interaction mesh over ``points``:
    ``L[i, i] = 1``, ``L[i, j] = -w_ij / sum_j w_ij`` with ``w_ij = exp(-k |p_i - p_j|)`` over
    the tetrahedra's edges (TopoRetarget's ``calculate_laplacian_matrix``, mode "exp")."""
    n = len(points)
    indptr, j = delaunay_neighbors(points)
    i = np.repeat(np.arange(n), np.diff(indptr))
    w = np.exp(-decay_k * np.linalg.norm(points[j] - points[i], axis=1))
    row = np.bincount(i, w, minlength=n)
    L = np.zeros((n, n))
    L[i, j] = -w / np.where(row[i] > eps, row[i], 1.0)
    has = np.flatnonzero(np.diff(indptr) > 0)
    L[has, has] = 1.0
    return L


def _all_pairs_sq_distance(points: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """``[N]`` ``min_j sum((p_i - t_j)**2)`` over all pairs, in blocks of targets."""
    d2 = np.full(len(points), np.inf)
    for s in range(0, len(targets), 512):
        diff = points[:, None] - targets[None, s:s + 512]
        d2 = np.minimum(d2, np.min(np.sum(diff * diff, 2), 1))
    return d2


def nearest_sq_distance(points: np.ndarray, targets: np.ndarray, k: int = 2, rel: float = 1e-9) -> np.ndarray:
    """``[N]`` squared distance from each point to its nearest target: the all-pairs minimum
    ``min_j sum((p_i - t_j)**2)`` (:func:`_all_pairs_sq_distance`), the same numbers bit for bit, without
    visiting all pairs.

    A k-d tree gives each point's ``k`` nearest targets (duplicate targets counted once); the squared
    distances to those are computed with the all-pairs expression. Their minimum is the answer when
    the k-th nearest is farther than the nearest by more than ``rel`` (relative; rounding is ~1e-16),
    since then no other target can give a smaller value. The few points where it is not (``k`` or more
    targets at one distance) take the all-pairs minimum. ``k = 2`` suffices for that test and
    searches ~1.5x faster than 8 (the same numbers)."""
    from scipy.spatial import cKDTree

    P = np.asarray(points, np.float64).reshape(-1, 3)
    Tg = np.unique(np.asarray(targets, np.float64).reshape(-1, 3), axis=0)
    if len(Tg) <= k:
        return _all_pairs_sq_distance(P, Tg)
    dist, idx = cKDTree(Tg).query(P, k=k)
    diff = P[:, None] - Tg[idx]
    d2 = np.min(np.sum(diff * diff, 2), 1)
    unsure = ~(dist[:, -1] > dist[:, 0] * (1.0 + rel))
    if unsure.any():
        d2[unsure] = _all_pairs_sq_distance(P[unsure], Tg)
    return d2


def sample_object_points(mesh: Any, tips_local: np.ndarray, count: int, seed: int, sigma: float,
                         alpha: float) -> np.ndarray:
    """``[count, 3]`` object-frame surface points, faces drawn by area x (1 + curvature + alpha x
    fingertip proximity) (TopoRetarget's "proxcurv" sampler)."""
    faces = np.asarray(mesh.faces)
    adj = np.asarray(mesh.face_adjacency, np.int64).reshape(-1, 2)
    ang = np.abs(np.asarray(mesh.face_adjacency_angles, np.float64))

    def norm(s):
        s = np.where(np.isfinite(s) & (s > 0.0), s, 0.0)
        return s / s.max() if s.size and s.max() > 0 else s

    if adj.size and ang.size:
        curv = np.zeros(len(faces))
        np.add.at(curv, adj[:, 0], ang)
        np.add.at(curv, adj[:, 1], ang)
        curv = norm(curv)
    else:
        curv = np.ones(len(faces))
    centers = np.asarray(mesh.triangles_center, np.float64)
    tips = np.asarray(tips_local, np.float64).reshape(-1, 3)
    d2 = nearest_sq_distance(centers, tips)  # to the nearest fingertip position of the clip
    prox = norm(np.exp(-0.5 * d2 / (sigma * sigma)))
    w = np.asarray(mesh.area_faces, np.float64) * (1.0 + curv + alpha * prox)
    if not np.all(np.isfinite(w)) or w.sum() <= 0:
        w = np.asarray(mesh.area_faces, np.float64)
    rng = np.random.default_rng(seed)
    fi = rng.choice(len(faces), size=count, replace=True, p=w / w.sum())
    uv = rng.random((count, 2))
    su = np.sqrt(uv[:, 0])
    bary = np.column_stack((1.0 - su, su * (1.0 - uv[:, 1]), su * uv[:, 1]))
    return np.einsum("nf,nfd->nd", bary, np.asarray(mesh.triangles, np.float64)[fi])


def _farthest_subset(points: np.ndarray, k: int) -> np.ndarray:
    """Indices of ``k`` farthest-point samples of ``points`` (all of them when ``k >= len``)."""
    n = len(points)
    if k >= n:
        return np.arange(n)
    sel = [int(np.argmin(np.linalg.norm(points - points.mean(0), axis=1)))]
    d = np.linalg.norm(points - points[sel[0]], axis=1)
    for _ in range(k - 1):
        sel.append(int(np.argmax(d)))
        d = np.minimum(d, np.linalg.norm(points - points[sel[-1]], axis=1))
    return np.asarray(sel)


# --------------------------------------------------------------------------- the solver
@dataclass
class InteractionMeshResult:
    """``q`` in CARD's layout ``[T, 6 + J]`` (world root translation, axis-angle, joints), after the
    output filter (``InteractionMeshSettings.output_sg_window``); ``q_raw`` before it."""

    q: np.ndarray
    q_solver: np.ndarray  # [T, 6 + J]: wrist offset (t, XYZ Euler) in the palm frame + joints
    palm_rotation: np.ndarray  # [T, 3, 3] keypoint palm frame x alignment (world)
    palm_origin: np.ndarray  # [T, 3] (keypoint 0)
    object_points_local: np.ndarray
    timing: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    q_raw: np.ndarray | None = None


class InteractionMeshRetargeter:
    """Keypoints + object mesh retargeting (module docstring) for one robot hand.

    ``retarget(keypoints, object_mesh, object_poses, parts)``:

    * ``keypoints``: ``[T, 21, 3]``, world frame.
    * ``object_mesh``: trimesh, object frame; or, for an articulated object, its rigid bodies
      (:class:`~extreme_motion_retargeting.datasets.bodies.RigidBody` list; ``object_poses`` is then
      unused and the object samples are split over the bodies by surface area).
    * ``object_poses``: ``[T, 4, 4]``, object to world.
    * ``parts``: a :class:`~extreme_motion_retargeting.tasks.dexterous.object_parts.ConvexPartsObject`
      of the same object (its planes move with the parts' own poses).
    """

    def __init__(self, robot: Any, settings: InteractionMeshSettings | None = None,
                 keypoint_map: KeypointMap | None = None) -> None:
        self.robot = robot
        self.settings = settings or InteractionMeshSettings()
        name = getattr(getattr(robot, "config", None), "name", "sharpa_wave")
        self.kmap = keypoint_map or KEYPOINT_MAPS[str(name)]
        self.model = M.HandModel.from_robot(robot)
        m = self.model
        idx = {n: i for i, n in enumerate(m.link_names)}
        self.kp_link = np.asarray([idx[n] for n in self.kmap.links])
        # Palm alignment: the robot at rest with its root at the identity.
        P0 = m.rest_poses()
        pts = np.zeros((N_KP, 3))
        root = P0[idx[self.kmap.links[0]]]
        for k, n in ((5, self.kmap.palm_links[0]), (9, self.kmap.palm_links[1])):
            pts[k] = (P0[idx[n]][:3, 3] - root[:3, 3]) @ root[:3, :3]
        self.align = OPERATOR2MANO_RIGHT.T @ palm_frame(pts).T
        if idx[self.kmap.links[0]] != 0:
            raise ValueError("keypoint 0 must map to the robot's root link")
        # Collision samples: up to samples_per_link farthest-point samples per link, padded.
        st = self.settings
        if st.collision_geometry == "convex_hull":
            from extreme_motion_retargeting.tasks.dexterous.parts_collision import robot_hull_collision

            hc = robot_hull_collision(self.robot, self.kmap.collision_excluded)
            surf, sl = np.asarray(hc["surf_local"]), np.asarray(hc["surf_link"])
        elif st.collision_geometry == "surface":
            surf, sl = np.asarray(m.surf), np.asarray(m.surf_link)
        else:
            raise ValueError(f"collision_geometry must be 'surface' or 'convex_hull', not {st.collision_geometry!r}")
        excl = {idx[n] for n in self.kmap.collision_excluded}
        links = [l for l in np.unique(sl) if l not in excl]
        S = int(st.samples_per_link)
        mem, mask = np.zeros((len(links), S), np.int64), np.zeros((len(links), S), bool)
        for r, l in enumerate(links):
            ids = np.flatnonzero(sl == l)
            sub = ids[_farthest_subset(surf[ids], S)]
            mem[r, : len(sub)], mem[r, len(sub):], mask[r, : len(sub)] = sub, sub[0], True
        self.col_link = np.asarray(links)
        self.col_local = surf[mem]  # [Lc, S, 3]
        self.col_mask = mask
        c = np.where(mask[..., None], self.col_local, 0.0).sum(1) / mask.sum(1)[:, None]
        self.col_center = c
        self.col_radius = np.max(np.where(mask, np.linalg.norm(self.col_local - c[:, None], axis=-1), 0.0), 1)
        # Clusters of each link's samples (recursive bisection, <= cluster_size each) with bounding
        # spheres: a cheap bound picks the clusters worth testing sample by sample.
        G = max(int(st.cluster_size), 1)
        groups = []
        for r in range(len(links)):
            pts = self.col_local[r]

            def split(ids):
                if len(ids) <= G:
                    return [ids]
                ax = int(np.argmax(np.ptp(pts[ids], 0)))
                o = ids[np.argsort(pts[ids, ax], kind="stable")]
                return split(o[: len(o) // 2]) + split(o[len(o) // 2:])

            groups.append(split(np.flatnonzero(mask[r])))
        Cn = max(len(g) for g in groups)
        self.cl_mem = np.zeros((len(links), Cn, G), np.int64)
        self.cl_mask = np.zeros((len(links), Cn, G), bool)
        self.cl_center = np.zeros((len(links), Cn, 3))
        self.cl_radius = np.full((len(links), Cn), -1e3)  # padding clusters: bound +inf below
        for r, gs in enumerate(groups):
            for k, g in enumerate(gs):
                self.cl_mem[r, k, : len(g)], self.cl_mem[r, k, len(g):] = g, g[0]
                self.cl_mask[r, k, : len(g)] = True
                cc = self.col_local[r, g].mean(0)
                self.cl_center[r, k] = cc
                self.cl_radius[r, k] = np.linalg.norm(self.col_local[r, g] - cc, axis=1).max()
        from extreme_motion_retargeting.solvers.jax_setup import CompiledCache

        self._compiled: CompiledCache = CompiledCache(MAX_COMPILED)

    # ------------------------------------------------------------------ preprocessing (NumPy)
    def frame_data(self, keypoints: np.ndarray, object_mesh: Any, object_poses: np.ndarray, parts: Any,
                   fps: float = 30.0) -> dict:
        st = self.settings
        L = np.asarray(keypoints, np.float64)
        T = len(L)
        R_in = np.stack([palm_frame(L[t] - L[t, 0]) @ OPERATOR2MANO_RIGHT @ self.align for t in range(T)])
        o_in = L[:, 0].copy()
        lm = np.einsum("tnj,tjk->tnk", L - o_in[:, None], R_in)  # palm frame
        if isinstance(object_mesh, (list, tuple)):  # rigid bodies: samples split by surface area
            bodies = list(object_mesh)
            area = np.array([float(b.mesh.area) for b in bodies])
            share = st.object_samples * area / area.sum()
            counts = np.floor(share).astype(int)
            counts[np.argsort(-(share - counts))[: st.object_samples - counts.sum()]] += 1  # largest remainders
            locs, worlds = [], []
            for b, n in zip(bodies, counts):
                if n == 0:
                    continue
                P = np.asarray(b.poses, np.float64).reshape(T, 4, 4)
                tips = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - P[:, None, :3, 3], P[:, :3, :3]).reshape(-1, 3)
                loc = sample_object_points(b.mesh, tips, int(n), st.sampler_seed, st.sampler_sigma, st.sampler_alpha)
                locs.append(loc)
                worlds.append(np.einsum("tij,nj->tni", P[:, :3, :3], loc) + P[:, None, :3, 3])
            obj_local, obj_world = np.concatenate(locs), np.concatenate(worlds, 1)
        else:
            poses = np.asarray(object_poses, np.float64).reshape(T, 4, 4)
            Ro, to = poses[:, :3, :3], poses[:, :3, 3]
            tips_local = np.einsum("tnj,tjk->tnk", L[:, FINGERTIPS] - to[:, None], Ro).reshape(-1, 3)
            obj_local = sample_object_points(object_mesh, tips_local, st.object_samples, st.sampler_seed,
                                             st.sampler_sigma, st.sampler_alpha)
            obj_world = np.einsum("tij,nj->tni", Ro, obj_local) + to[:, None]
        obj = np.einsum("tnj,tjk->tnk", obj_world - o_in[:, None], R_in)
        t0 = time.perf_counter()
        n_all = N_KP + len(obj_local)
        A = np.zeros((T, n_all, N_KP))
        C = np.zeros((T, n_all, 3))
        for t in range(T):
            pts = np.concatenate([lm[t], obj[t]])
            Lm = laplacian_topology(pts, st.exp_decay_k)
            A[t] = Lm[:, :N_KP]
            C[t] = Lm[:, N_KP:] @ obj[t] - Lm @ pts
        topo_s = time.perf_counter() - t0
        e = lm[:, CHAIN_EDGES[:, 1]] - lm[:, CHAIN_EDGES[:, 0]]
        d_src = e / np.maximum(np.linalg.norm(e, axis=-1, keepdims=True), 1e-12)
        # Object part planes in the palm frame: n' = R_in^T R_o n, b' = b + (R_o n) . (o_in - t_o).
        eq = np.asarray(parts.equations, np.float64)  # [P, H, 4] object frame
        P_real = eq.shape[0]
        P_pad = 1 << int(math.ceil(math.log2(max(P_real, 1))))
        if getattr(parts, "per_part", False):  # each part moves with its body
            Rp, tp = parts.rotations, parts.origins  # [T, P, 3, 3], [T, P, 3]
            nw = np.einsum("tpij,phj->tphi", Rp, eq[..., :3])
            b_off = np.einsum("tphi,tpi->tph", nw, o_in[:, None] - tp)
        else:
            Rp, tp = parts.rotations, parts.origins  # [T, 3, 3], [T, 3]
            nw = np.einsum("tij,phj->tphi", Rp, eq[..., :3])
            b_off = np.einsum("tphi,ti->tph", nw, o_in - tp)
        n_palm = np.einsum("tji,tphj->tphi", R_in, nw)
        b_palm = eq[None, ..., 3] + b_off
        b_palm = np.where(eq[None, ..., 3] <= -1e3 + 1e-9, -1e3, b_palm)
        planes = np.zeros((T, P_pad, eq.shape[1], 4))
        planes[..., 3] = -1e3
        planes[:, :P_real, :, :3], planes[:, :P_real, :, 3] = n_palm, b_palm
        part_ok = np.zeros((T, P_pad))
        part_ok[:, :P_real] = 1.0
        widths = np.full((T, P_pad, eq.shape[1]), np.inf)  # part widths along the planes (exit_plane_depth)
        widths[:, :P_real] = parts.plane_widths[None]
        fr = {"A": A, "C": C, "d_src": d_src, "planes": planes, "part_ok": part_ok, "widths": widths,
              "first": (np.arange(T) == 0).astype(np.float64),
              "w_smooth": np.full(T, st.smooth_weight * (st.reference_fps / float(fps)) ** 2)}
        return {"fr": fr, "R_in": R_in, "o_in": o_in, "obj_local": obj_local, "topology_s": topo_s,
                "landmarks_palm": lm, "object_palm": obj}

    # ------------------------------------------------------------------ compiled scan
    def _engine(self, n_obj: int, P: int, H: int):
        key = (n_obj, P, H)
        eng = self._compiled.lookup(key)
        if eng is not None:
            return eng
        # each engine holds a compiled program (memory maps, about 100 MB): the process-wide budget drops the least
        # recently used programs of every solver in the process first (solvers/jax_setup.py)
        self._compiled.make_room()
        import elastiqp.jax as eqp

        st = self.settings
        m = self.model
        nj = m.n_joints
        nq = 6 + nj
        kp_link = jnp.asarray(self.kp_link)
        lo = jnp.asarray(np.r_[np.full(3, -st.wrist_t_limit), np.full(3, -st.wrist_r_limit), np.asarray(m.q_lower)])
        hi = jnp.asarray(np.r_[np.full(3, st.wrist_t_limit), np.full(3, st.wrist_r_limit), np.asarray(m.q_upper)])
        wrist_w = jnp.asarray(np.r_[np.full(3, st.wrist_t_weight), np.full(3, st.wrist_r_weight), np.zeros(nj)])
        col_link = jnp.asarray(self.col_link)
        col_local = jnp.asarray(self.col_local)
        col_mask = jnp.asarray(self.col_mask)
        col_center, col_radius = jnp.asarray(self.col_center), jnp.asarray(self.col_radius)
        Lc, S = self.col_local.shape[:2]
        K = min(int(st.parts_per_link), P)
        n_cl = min(int(st.clusters_checked), self.cl_mem.shape[1]) if st.cluster_size > 0 else 0
        cl_mem, cl_mask = jnp.asarray(self.cl_mem), jnp.asarray(self.cl_mask)
        # each cluster's samples as one block [Lc, C, G, 3]: the candidates of a (link, part) are then n_cl
        # block gathers instead of n_cl * G point gathers
        cl_local = jnp.asarray(self.col_local[np.arange(Lc)[:, None, None], self.cl_mem])
        cl_center, cl_radius = jnp.asarray(self.cl_center), jnp.asarray(self.cl_radius)
        cap_link = jnp.asarray(m.cap_link)
        cap_p0, cap_p1, cap_r = jnp.asarray(m.cap_p0), jnp.asarray(m.cap_p1), jnp.asarray(m.cap_r)
        # The rows need no grouping: each capsule pair once (the model repeats a pair to give every
        # finger pair the same number, see RobotHand.self_pairs; a no-op when the counts match).
        _, first = np.unique(m.self_pairs, axis=0, return_index=True)
        pairs = m.self_pairs[np.sort(first)]
        ci, cj = jnp.asarray(pairs[:, 0]), jnp.asarray(pairs[:, 1])
        M = int(st.rows_per_part)
        n_pen, n_self = Lc * K * M, len(pairs)
        n_pen_qp = min(n_pen, int(st.max_pen_rows)) if st.max_pen_rows > 0 else n_pen
        n_self_qp = min(n_self, int(st.max_self_rows)) if st.max_self_rows > 0 else n_self
        edge_w = 1.0 / math.sqrt(len(CHAIN_EDGES))
        e0, e1 = jnp.asarray(CHAIN_EDGES[:, 0]), jnp.asarray(CHAIN_EDGES[:, 1])
        from extreme_motion_retargeting.tasks.dexterous.solver import segment_params, skew

        fm = self._fast_model()

        def kin(q):
            """Link poses and the analytic point Jacobian in q (wrist offset t, XYZ Euler, joints).

            frax's velocity is [base linear (world), base angular (body), joint rates]; with
            R = Rx(e0) Ry(e1) Rz(e2) the body angular velocity is R^T [x, Rx y, Rx Ry z] de."""
            R = euler_xyz(q[3:6])
            x = jnp.concatenate([q[:3], rmat_to_quat(R), q[6:]])
            P, Jv, Jw, O = fm.kin(x)  # per link: poses, Jacobians of the link body's joint origin
            c, s_ = jnp.cos(q[3:6]), jnp.sin(q[3:6])
            ax1 = jnp.array([0.0, c[0], s_[0]])  # Rx y
            ax2 = jnp.array([s_[1], -s_[0] * c[1], c[0] * c[1]])  # Rx Ry z
            E = R.T @ jnp.stack([jnp.array([1.0, 0.0, 0.0]), ax1, ax2], 1)
            B = jnp.zeros((nq, nq)).at[:3, :3].set(jnp.eye(3)).at[3:6, 3:6].set(E).at[6:, 6:].set(jnp.eye(nj))
            JvB, JwB = Jv @ B, Jw @ B

            def jpt(l, p):  # d(point p on link l)/dq, [..., 3, nq]
                return JvB[l] - skew(p - O[l]) @ JwB[l]

            return P, jpt

        def select(Pq, fr):
            """Choices at link poses Pq: parts, deepest samples and their planes per (link, part),
            capsule closest-point parameters."""
            planes = fr["planes"]
            # per link, the parts nearest it by a plane bound of the link's bounding sphere
            T_l = Pq[col_link]
            cw = jnp.einsum("lij,lj->li", T_l[:, :3, :3], col_center) + T_l[:, :3, 3]
            vb = jnp.max(jnp.einsum("li,phi->lph", cw, planes[..., :3]) + planes[..., 3][None], -1) - col_radius[:, None]
            vb = jnp.where(fr["part_ok"][None] > 0, vb, jnp.inf)  # [Lc, P]
            vb_k, pid = smallest(vb, K)  # [Lc, K]
            # A row counts only if its link's bounding sphere is within pen_query of the part (ok below).
            # When no link is (a hand away from the object: every frame of an idle hand), every row is
            # masked whatever its sample, so the sample search is skipped: the same QP, bit for bit
            near = jnp.any(vb_k < st.pen_query)
            pl = planes[pid]  # [Lc, K, H, 4]
            # the plane each link's centre lies outside of, per part (exit_plane_depth)
            vc = jnp.einsum("li,lkhi->lkh", cw, pl[..., :3]) + pl[..., 3]  # [Lc, K, H]
            hc, c_out = jnp.argmax(vc, -1), jnp.max(vc, -1) > 0  # [Lc, K]
            wd = fr["widths"][pid]  # [Lc, K, H]

            def plane_values(X, pl):
                """``n . x + b`` of points ``X [Lc, K or 1, N, 3]`` against planes ``pl [Lc, K, H, 4]``:
                ``[Lc, K, N, H]``. Written out term by term: XLA compiles this to one vectorised loop, a
                batched dot product to scalar loops. Equal to the einsum it replaces up to round-off."""
                x, n = X[:, :, :, None, :], pl[:, :, None, :, :]
                return x[..., 0] * n[..., 0] + x[..., 1] * n[..., 1] + x[..., 2] * n[..., 2] + n[..., 3]

            def exit_value(V):
                """Per sample ([Lc, K, N, H] plane values): the row value and plane. A sample whose
                depth below its nearest plane exceeds exit_plane_depth x the part's width along it
                leaves through its link's plane, when the link's centre is outside the part;
                otherwise through its own nearest plane."""
                vfull, hfull = jnp.max(V, -1), jnp.argmax(V, -1)
                w = jnp.take_along_axis(jnp.broadcast_to(wd[:, :, None], V.shape), hfull[..., None], -1)[..., 0]
                hl = jnp.broadcast_to(hc[:, :, None, None], V.shape[:3] + (1,))
                vlink = jnp.take_along_axis(V, hl, -1)[..., 0]
                use = (-vfull > st.exit_plane_depth * w) & c_out[:, :, None] & (st.exit_plane_depth > 0)
                return jnp.where(use, vlink, vfull), jnp.where(use, hc[:, :, None], hfull)

            def deepest(V, mask, wd, hc, c_out):
                """The ``M`` deepest valid samples per (link, part) of ``V [Lc, K, N, H]``: their values,
                their indices and their planes (:func:`exit_value`'s). A sample leaves through its link's
                plane only when it is deeper than ``exit_plane_depth`` x a width of the part; when no
                sample is deeper than that fraction of the part's smallest width (nearly every
                iteration) each value is its largest plane value, and the plane index, an argmax over
                the H planes of every sample (the costliest step here), is taken for the M selected
                samples only. The same numbers either way."""
                vfull = jnp.max(V, -1)

                def general(_):
                    v, h = exit_value(V)
                    val, j = smallest(jnp.where(mask, v, jnp.inf), M)
                    return val, j, jnp.take_along_axis(h, j, -1)

                def no_exit(_):
                    val, j = smallest(jnp.where(mask, vfull, jnp.inf), M)
                    rows = jnp.take_along_axis(V, j[..., None], 2)  # [Lc, K, M, H]
                    return val, j, jnp.argmax(rows, -1)

                if not st.exit_plane_depth > 0:
                    return no_exit(None)
                may_exit = jnp.any((-vfull > st.exit_plane_depth * jnp.min(wd, -1)[:, :, None]) & c_out[:, :, None])
                return jax.lax.cond(may_exit, general, no_exit, None)
            def samples(_):
              if n_cl > 0:
                  # the n_cl clusters with the lowest sphere bound per (link, part), sample by sample
                  Xc = jnp.einsum("lij,lcj->lci", T_l[:, :3, :3], cl_center) + T_l[:, None, :3, 3]
                  Vc = jnp.max(plane_values(Xc[:, None], pl), -1)
                  Vc = jnp.where(cl_radius[:, None] >= 0, Vc - cl_radius[:, None], jnp.inf)  # [Lc, K, C]
                  _, cid = smallest(Vc, n_cl)  # [Lc, K, n_cl]
                  lix = jnp.arange(Lc)[:, None, None]
                  cand = cl_mem[lix, cid].reshape(Lc, K, -1)  # sample ids [Lc, K, n_cl * G]
                  cmask = cl_mask[lix, cid].reshape(Lc, K, -1)
                  Xs = jnp.einsum("lij,lknj->lkni", T_l[:, :3, :3], cl_local[lix, cid].reshape(Lc, K, -1, 3)) \
                      + T_l[:, None, None, :3, 3]
                  V = plane_values(Xs, pl)  # [Lc, K, N, H]
                  val, j, h_idx = deepest(V, cmask, wd, hc, c_out)  # the M deepest samples and their planes
                  s_idx = jnp.take_along_axis(cand, j, -1)  # [Lc, K, M]
              else:
                  X = jnp.einsum("lij,lsj->lsi", T_l[:, :3, :3], col_local) + T_l[:, None, :3, 3]
                  V = jnp.swapaxes(jnp.einsum("lsi,lkhi->lskh", X, pl[..., :3]) + pl[..., 3][:, None], 1, 2)
                  val, j, h_idx = deepest(V, jnp.broadcast_to(col_mask[:, None], V.shape[:3]), wd, hc, c_out)  # [Lc, K, M]
                  s_idx = j
              nrm = jnp.take_along_axis(pl[:, :, None, :, :3], h_idx[..., None, None], 3)[..., 0, :]  # [Lc, K, M, 3]
              return s_idx, val, nrm

            def no_samples(_):
                return jnp.zeros((Lc, K, M), jnp.int64), jnp.zeros((Lc, K, M)), jnp.zeros((Lc, K, M, 3))

            s_idx, val, nrm = jax.lax.cond(near, samples, no_samples, None)
            ok = (vb_k < st.pen_query)[..., None] & (val < st.pen_query)
            Tc = Pq[cap_link]
            p0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
            p1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
            sa, tb = segment_params(p0[ci], p1[ci], p0[cj], p1[cj])
            return dict(s_idx=s_idx, val=val, nrm=nrm, ok=ok, sa=sa, tb=tb, near=near)

        def keypoints(Pq, jpt):
            """Keypoints, bone directions (root frame) and their Jacobians."""
            kp = Pq[kp_link][:, :3, 3]
            Jkp = jpt(kp_link, kp)
            R0 = Pq[0][:3, :3]
            e = (kp[e1] - kp[e0]) @ R0  # root frame: no wrist dependence
            Je = jnp.einsum("ji,ejq->eiq", R0, Jkp[e1] - Jkp[e0]).at[:, :, :6].set(0.0)
            n = jnp.sqrt(jnp.sum(e * e, -1) + 1e-24)
            d = e / n[:, None]
            Jd = (Je - d[:, :, None] * jnp.einsum("ei,eiq->eq", d, Je)[:, None]) / n[:, None, None]
            return kp, d, Jkp, Jd

        def build(q, q_prev, fr, w_bone, w_lap, w_self):
            Pq, jpt = kin(q)
            sel = select(Pq, fr)
            kp, d, Jkp, Jd = keypoints(Pq, jpt)
            # costs (0.5 dq' H dq + c' dq)
            rb = edge_w * (d - fr["d_src"]).reshape(-1)
            Jb = edge_w * Jd.reshape(-1, nq)
            # Laplacian residual A kp + C, one column per axis d: Jl' Jl = sum_d Jkp_d' (A'A) Jkp_d and
            # Jl' rl = sum_d Jkp_d' (A'A kp_d + A'C_d). A'A and A'C are fixed over a frame's iterations
            # (step builds them once), so an iteration works on the 21 keypoints, not the 71 mesh points
            Jk = jnp.moveaxis(Jkp, 1, 0)  # [3, 21, nq]
            Hl = jnp.einsum("dkp,dkq->pq", Jk, jnp.einsum("kj,djq->dkq", fr["AtA"], Jk))
            cl = jnp.einsum("dkq,kd->q", Jk, fr["AtA"] @ kp + fr["AtC"])
            ws = fr["w_smooth"]
            Hm = w_bone * Jb.T @ Jb + w_lap * Hl + jnp.diag(ws + wrist_w + 1e-12)
            c = w_bone * Jb.T @ rb + w_lap * cl + ws * (q - q_prev) + wrist_w * q
            # hand-object rows: n . J dq >= -(val + tol). The rows passed to the QP are chosen from their
            # values first; the witness points and their Jacobians are then built for those rows only
            # (a third of the candidates), row by row the same numbers as building them for all
            okp = sel["ok"].reshape(n_pen)
            hp = jnp.where(okp, (sel["val"] + st.pen_tolerance).reshape(n_pen), 1.0)
            if n_pen_qp < n_pen:  # the rows nearest to binding (the rest are far from the object)
                _, rows = jax.lax.top_k(-hp, n_pen_qp)
                hp, okp = hp[rows], okp[rows]
            else:
                rows = jnp.arange(n_pen)
            def pen_rows(_):
                lr = rows // (K * M)  # the row's link
                T_r = Pq[col_link][lr]
                X = jnp.einsum("rij,rj->ri", T_r[:, :3, :3], col_local[lr, sel["s_idx"].reshape(n_pen)[rows]]) + T_r[:, :3, 3]
                Gp = -jnp.einsum("ri,riq->rq", sel["nrm"].reshape(n_pen, 3)[rows], jpt(col_link[lr], X))
                return jnp.where(okp[:, None], Gp, 0.0)

            Gp = jax.lax.cond(sel["near"], pen_rows, lambda _: jnp.zeros((len(rows), nq)), None)  # no link near: all masked
            # cross-finger capsule rows: phi + nhat . (Ja - Jb) dq >= -tol, chosen the same way
            Tc = Pq[cap_link]
            p0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
            p1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
            pa = p0[ci] + sel["sa"][:, None] * (p1[ci] - p0[ci])
            pb = p0[cj] + sel["tb"][:, None] * (p1[cj] - p0[cj])
            diff = pa - pb
            dist = jnp.sqrt(jnp.sum(diff * diff, -1) + 1e-24)
            phi = dist - cap_r[ci] - cap_r[cj] - 2.0 * st.self_margin
            nh = diff / dist[:, None]
            oks = (phi < st.self_band) & (w_self > 0)
            hs = jnp.where(oks, phi + st.self_tolerance, 1.0)
            if n_self_qp < n_self:
                _, rows = jax.lax.top_k(-hs, n_self_qp)
                hs, oks, nh, pa, pb, la, lb_ = hs[rows], oks[rows], nh[rows], pa[rows], pb[rows], cap_link[ci][rows], cap_link[cj][rows]
            else:
                la, lb_ = cap_link[ci], cap_link[cj]
            Gs = jnp.where(oks[:, None], -jnp.einsum("pi,piq->pq", nh, jpt(la, pa) - jpt(lb_, pb)), 0.0)
            lb = jnp.maximum(-st.step_size, lo - q)
            ub = jnp.minimum(st.step_size, hi - q)
            return Hm, c, jnp.concatenate([Gp, Gs]), jnp.concatenate([hp, hs]), lb, ub, sel

        pen = jnp.concatenate([jnp.full(n_pen_qp + n_self_qp, st.row_penalty), jnp.full(2 * nq, 1e3 * st.row_penalty)])

        def qp_step(q, q_prev, fr, w_bone, w_lap, w_self):
            Hm, c, G, h, lb, ub, sel = build(q, q_prev, fr, w_bone, w_lap, w_self)
            Ga = jnp.concatenate([G, jnp.eye(nq), -jnp.eye(nq)])
            ha = jnp.concatenate([h, ub, -lb])

            def with_object(_):
                return eqp.solve(Hm, c, Ga, ha, penalty=pen, eps_abs=st.qp_tol).x

            def without_object(_):  # no link near the object: its rows are 0 dq <= 1, left out
                return eqp.solve(Hm, c, Ga[n_pen_qp:], ha[n_pen_qp:], penalty=pen[n_pen_qp:], eps_abs=st.qp_tol).x

            dq = jnp.clip(jax.lax.cond(sel["near"], with_object, without_object, None), lb, ub)
            return dq, sel

        def loop(q0, q_prev, fr, max_it, w_bone, w_lap, w_self):
            def cond(c):
                return (c[1] < max_it) & ~c[2]

            def body(c):
                q, i, _, _ = c
                dq, sel = qp_step(q, q_prev, fr, w_bone, w_lap, w_self)
                qn = jnp.clip(q + dq, lo, hi)
                pen = -jnp.min(jnp.where(sel["ok"], sel["val"], jnp.inf))  # at the start of the step
                return qn, i + 1, jnp.linalg.norm(qn - q) < st.convergence, pen

            z = jnp.zeros(())
            q, n, _, pen = jax.lax.while_loop(cond, body, (q0, jnp.zeros((), jnp.int32), jnp.zeros((), bool), z))
            return q, n, pen

        def step(q_prev, fr):
            fr = {**fr, "AtA": fr["A"].T @ fr["A"], "AtC": fr["A"].T @ fr["C"]}
            first = fr["first"] > 0
            q1, n1, _ = loop(q_prev, q_prev, fr, jnp.where(first, st.warmup_iters_first, st.warmup_iters),
                             st.warmup_weight, 0.0, 0.0)
            q2, n2, pen = loop(q1, q_prev, fr, jnp.where(first, st.iters_first, st.iters), st.pose_prior_weight,
                               st.laplacian_weight, 1.0)
            return q2, (q2, n1, n2, 1e3 * pen)

        @jax.jit
        def chunk(q_prev, frs, mask):
            def f(q, inp):
                fr, mk = inp
                qn, rec = step(q, fr)
                return jnp.where(mk, qn, q), rec

            return jax.lax.scan(f, q_prev, (frs, mask))

        q_home = jnp.clip(jnp.zeros(nq), lo, hi)
        eng = {"chunk": chunk, "q_home": q_home, "nq": nq}
        self._compiled[key] = eng
        return eng

    def release(self) -> None:
        """Drop the compiled engines (rebuilt, and warmed up again, on the next clip)."""
        import gc

        self._compiled.clear()
        gc.collect()
        jax.clear_caches()

    def _fast_model(self):
        """frax kinematics with per-link joint Jacobians (shared with the anchors solver)."""
        if getattr(self, "_fm", None) is None:
            from extreme_motion_retargeting.tasks.dexterous.solver import FastModel

            self._fm = FastModel(self.model)
        return self._fm

    # ------------------------------------------------------------------ main
    def retarget(self, keypoints: np.ndarray, object_mesh: Any, object_poses: np.ndarray, parts: Any,
                 fps: float = 30.0, verbose: bool = False) -> InteractionMeshResult:
        from scipy.spatial.transform import Rotation

        t_all = time.perf_counter()
        data = self.frame_data(keypoints, object_mesh, object_poses, parts, fps)
        fr = data["fr"]
        T = len(fr["first"])
        n_obj = fr["A"].shape[1] - N_KP
        P, H = fr["planes"].shape[1:3]
        eng = self._engine(n_obj, P, H)
        n_chunks = int(math.ceil(T / CHUNK))
        pad = n_chunks * CHUNK - T

        def padded(a):
            return np.concatenate([a, np.repeat(a[-1:], pad, 0)]) if pad else a

        frs = {k: padded(v) for k, v in fr.items()}
        if pad:
            frs["first"][T:] = 0.0
        mask = np.r_[np.ones(T, bool), np.zeros(pad, bool)]
        timing = {"prep_s": time.perf_counter() - t_all - data["topology_s"], "topology_s": data["topology_s"]}
        # compile (excluded from the solve time)
        t_c = time.perf_counter()
        if not eng.get("warm"):
            sl = {k: v[:CHUNK] for k, v in frs.items()}
            jax.block_until_ready(eng["chunk"](eng["q_home"], sl, mask[:CHUNK]))
            eng["warm"] = True
        timing["compile_s"] = time.perf_counter() - t_c
        t0 = time.perf_counter()
        q = eng["q_home"]
        outs = []
        for c in range(n_chunks):
            s = slice(c * CHUNK, (c + 1) * CHUNK)
            q, rec = eng["chunk"](q, {k: v[s] for k, v in frs.items()}, mask[s])
            outs.append(rec)
        outs = jax.block_until_ready(outs)
        timing["scan_s"] = time.perf_counter() - t0
        rec = [np.concatenate([np.asarray(o[i]) for o in outs])[:T] for i in range(4)]
        qs, n1, n2, pen_mm = rec
        # world: root rotation R_in Rxyz(e), origin o_in + R_in t
        Re = Rotation.from_euler("XYZ", qs[:, 3:6]).as_matrix()
        Rw = np.einsum("tij,tjk->tik", data["R_in"], Re)
        tw = data["o_in"] + np.einsum("tij,tj->ti", data["R_in"], qs[:, :3])
        q_card = np.concatenate([tw, Rotation.from_matrix(Rw).as_rotvec(), qs[:, 6:]], 1)
        # unwrap the axis-angle so consecutive frames stay on the same branch
        for t in range(1, T):
            w, wp = q_card[t, 3:6], q_card[t - 1, 3:6]
            th = np.linalg.norm(w)
            if th > 1e-9:
                u = w / th
                k = np.round((np.dot(u, wp) - th) / (2 * np.pi))
                q_card[t, 3:6] = u * (th + 2 * np.pi * k)
        q_raw = q_card
        t_f = time.perf_counter()
        st = self.settings
        win = min(int(st.output_sg_window), T if T % 2 else T - 1)
        if win > st.output_sg_order:  # q_card's axis-angle is continuous already (above)
            q_card = savgol_filter(q_raw, window_length=win, polyorder=st.output_sg_order, axis=0, mode="interp")
        timing["filter_s"] = time.perf_counter() - t_f
        timing["solve_s"] = timing["scan_s"] + timing["topology_s"] + timing["filter_s"]
        timing["fps"] = T / timing["solve_s"] if timing["solve_s"] > 0 else float("inf")
        timing["total_s"] = time.perf_counter() - t_all
        diag = {"stage1_iters_mean": float(n1.mean()), "stage2_iters_mean": float(n2.mean()),
                "stage2_capped_frac": float(np.mean(n2[1:] >= self.settings.iters)) if T > 1 else 0.0,
                "solver_pen_mm_max": float(np.max(pen_mm)), "object_parts": int(parts.num_parts)}
        if verbose:
            print(f"interaction mesh: {T} frames, solve {timing['solve_s']:.2f}s ({timing['fps']:.1f} FPS; "
                  f"topology {timing['topology_s']:.2f}s), compile {timing['compile_s']:.1f}s, "
                  f"iters {diag['stage1_iters_mean']:.1f}+{diag['stage2_iters_mean']:.1f}")
        return InteractionMeshResult(q=q_card, q_solver=qs, palm_rotation=data["R_in"], palm_origin=data["o_in"],
                                     object_points_local=data["obj_local"], timing=timing, diagnostics=diag,
                                     q_raw=q_raw)


def self_gaps_mm(robot: Any, q: np.ndarray) -> np.ndarray:
    """``[T]`` smallest cross-finger capsule gap (mm) of a CARD-layout trajectory."""
    model = M.HandModel.from_robot(robot)
    f = jax.jit(jax.vmap(lambda qq: jnp.min(model.self_gaps_mm(model.poses_card(qq)))))
    return np.asarray(f(jnp.asarray(q)))


__all__ = ["InteractionMeshResult", "InteractionMeshRetargeter", "KEYPOINT_MAPS", "KeypointMap",
           "laplacian_topology", "palm_frame", "sample_object_points", "self_gaps_mm"]
