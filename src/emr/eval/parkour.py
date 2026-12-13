"""Metrics of parkour results (robot trajectories on terrain).

**Honest metrics** (:func:`honest_metrics`; they need the result, the robot's MuJoCo evaluation model and, for the
human-side ones, the clip - no solver object and none of the solver's geometry):

* **dense mesh penetration**: the robot's surface is its full visual meshes posed with MuJoCo
  (:class:`DenseRobotSurface`: every mesh vertex and samples of every triangle, thinned to one point per
  ``spacing`` voxel, 5 mm, plus every convex-hull vertex of every geom, so each link is covered in full). A point
  is inside the terrain when it is below the surface above or under it; its depth is the exact distance to the
  terrain mesh. ``pen_mesh_max_mm``, ``pen_mesh_p99_mm`` (over frames, of the deepest point per frame),
  ``pen_frames_pct_5mm`` / ``_10mm`` / ``_20mm`` (frames deeper than that), ``per_link_pen_max_mm``;
* **mutual penetration** ``pen_mutual_max_mm``: the larger of the above and the deepest sample of the terrain's
  convex edges and corners (:func:`~emr.geometry.terrain.segment_terrain`, 1 cm apart)
  inside a geom's convex hull (depth: the distance to the nearest hull face; ``pen_edge_in_hull_max_mm`` alone) -
  a box rim that cuts into a link between its vertices. The hull of a non-convex geom is an upper bound of it;
* **swept penetration** ``pen_swept_max_mm``: the dense mesh depth over the frames and ``substeps - 1`` poses
  between each two (root position and joints linear, root rotation slerp; 120 Hz for a 30 Hz result);
* **semantic contact** (frames where the human effector touches the terrain; the terrain is segmented into planar
  patches and every human contact interval is assigned its patch by a vote over its frames,
  :meth:`~emr.geometry.terrain.TerrainSegmentation.vote_patch`; the anchor is the median of
  the human contact point projected onto that patch, or the result's own anchors when it carries them):
  ``semantic_foot_contact_acc_pct`` / ``semantic_hand_contact_acc_pct`` share of those frames where the robot
  effector (1) is within ``contact_tol`` of the terrain, (2) bears on the same patch (the patch under most of its
  points within 1 cm of its closest one), (3) is within 5 cm of the anchor along the patch (a foot: its ankle
  projected onto the patch against the human ankle's; a hand: its bearing centroid against the human hand point)
  and (4) has its sole / palm normal within 10 deg of the patch normal (a hand without a palm, config surface
  ``"stub"``: either of its two bearing faces, the side towards the body's mid-plane or the far end of the link;
  the same two the solver may use); the four shares alone are
  ``semantic_<kind>_touch_pct`` / ``_patch_pct`` / ``_anchor_pct`` / ``_normal_pct``, and
  ``<kind>_anchor_err_p50_mm`` is the median anchor distance. ``wrong_face_foot_pct`` / ``wrong_face_hand_pct``:
  share of the frames where the human is on a non-wall patch in which the robot effector touches another patch
  (``wrong_face_<kind>_other_patch_pct``) or, on the planned patch, a steep face (closest-point normal
  ``n_z < 0.7``; ``wrong_face_<kind>_steep_face_pct``). A planned slope patch is exempt from the steep-face rule
  where the touched face is that slope's own (normal within ``SLOPE_FACE_TOL_DEG``, 20 deg, of the patch's and
  ``n_z >= 0.30``): the bands of a curved ramp reach 72 deg. The anchors' stored ``patch_id`` are checked against
  this segmentation first and found again when they do not hold their point (:func:`anchor_patch`; another
  segmentation version numbers the patches differently): ``relocated_anchors``, ``anchor_relocations``;
* **sole alignment** (settled stance frames of the feet: human contact intervals without their first and last two
  frames; the support patch is the non-wall patch under most of the robot's footprint; class ``flat`` / ``slope``
  by its kind, ``edge`` when it holds less than 70 % of the footprint): ``sole_tilt_flat_p50_deg``,
  ``sole_tilt_slope_p50_deg`` / ``_p90_deg`` (and ``sole_tilt_edge_p50_deg``) angle between the sole normal and the
  patch normal; ``sole_coverage_flat_pct`` / ``sole_coverage_slope_pct`` mean share of the sole grid (1 cm, the
  flat bottom of the foot mesh) within 5 mm of the terrain; ``sole_gap_p90_mm`` largest gap under the sole;
* **stance motion**: ``stance_drift_p95_mm`` distance of the sole centre from its median position of the stance,
  ``stance_yaw_drift_p95_deg`` turn of the foot's long axis about the patch normal from its mean of the stance,
  ``foot_ang_vel_p99_dps`` foot angular speed over all frames (snaps and flips);
  ``foot_pelvis_yaw_slope_p90_deg`` / ``_max_deg`` (and ``foot_pelvis_yaw_flat_p90_deg`` for reference) turn of
  the foot's long axis about the patch normal from the pelvis heading, in the settled stance frames (a foot twisted
  across the body on a slope);
* **footholds** (:func:`foothold_metrics`, of the result's own anchors when it carries them):
  ``slope_foot_turn_max_deg`` largest heading turn the planner gave a foot anchor on a slope patch,
  ``slope_foot_turn_over_45deg_anchors``, ``wall_foot_anchors`` foot anchors on a patch with ``n_z`` below 0.30;
* **smoothness** (:func:`jitter_metrics`, of ``q`` alone): ``accel_rms_rads2`` RMS joint acceleration,
  ``ddq_p95_dps2`` / ``ddq_max_dps2`` the largest joint acceleration of a frame, ``vel_flip_frames_pct`` frames in
  which a joint reverses at speed, ``root_accel_p95_ms2`` root translational acceleration;
* **touch-down snapping** (:func:`snapping_metrics`, of the sole / palm centres around the human contact
  intervals; with the clip also of the scaled human's ankles and wrists, ``human_*``): ``td_<kind>_accel_p95_ms2``
  / ``_max_ms2`` and ``td_<kind>_jerk_p95_ms3`` peak acceleration and jerk around a touch-down,
  ``td_<kind>_snap_ratio_p95`` the peak over the two frames before and the one after it against the approach (an
  effector pulled onto its anchor in one frame), ``td_<kind>_swing_ratio_p95`` against mid-swing,
  ``td_<kind>_peak_lead_p50`` the frames before the contact at which it peaks, ``td_<kind>_vs_human_p50`` / ``_p95``
  the peak against the human's at the same touch-down, ``lo_<kind>_*`` the same at lift-off;
* **dataset consistency** (:func:`~emr.geometry.terrain.audit_human_terrain_misfit`):
  ``human_terrain_misfit_slope_p50_mm``, ``human_terrain_misfit_slope_pct_3cm``, ``human_terrain_misfit_flagged``.

**Body tracking** (:func:`tracking_metrics`; against the human scaled by the result's terrain scale, so a robot
left behind an obstacle shows even when its contacts and clearances are clean): ``root_pos_err_mean_mm`` /
``_p95_mm`` / ``_max_mm`` distance of the robot's pelvis point from the scaled human pelvis (it includes the
planner's deliberate root shift, at most 15 cm, mostly downwards), ``root_worst`` its worst frame,
``root_rot_err_p95_deg`` pelvis orientation error, ``body_mpjpe_mm`` mean distance over the 21 body keypoints,
``stuck_frames_pct`` share of frames with the pelvis more than ``STUCK_DIST`` (250 mm) away. Continuity, frame to
frame: ``root_step_max_mm`` largest pelvis step, ``root_step_over_200mm_frames`` steps above 200 mm,
``root_step_ratio_max`` largest robot step over the human's (floored at 20 mm), ``root_offset_step_max_mm``
largest one-frame change of the robot-minus-human offset, ``frozen_frames`` frames in which the robot does not
move while the human moves more than 10 mm.

**Legacy metrics** (:func:`parkour_metrics`, which also returns the honest ones): they sample the robot by the
``body_points`` YAML and the sphere set's foot ``floor_points`` - the point sets the solver's terrain rows are
subsampled from, so what those miss (RP1's upper foot, a box edge between two points of G1's hand) is invisible to
both - and count a contact when any point of the link is within 2 cm of any face. Kept for comparison only:

* ``pen_max_mm``, ``pen_mean_mm``, ``pen_frames_pct`` (frames deeper than ``pen_tol``, 1 cm) on those points;
* ``contact_acc_pct`` share of human contact frames with the effector's closest point within ``contact_tol``
  (2 cm, either side), ``contact_float_pct``, ``contact_dist_mm``; per kind (``foot_*``, ``hand_*``);
* **skating**: in those frames, while the robot effector is within ``contact_tol``, the speed of its closest point
  along the terrain; ``skate_mean_cms``, ``skate_p95_cms``, ``skate_frames_pct`` (faster than 10 cm/s);
* **self-collision** ``self_min_mm``, ``self_frames_pct``; **joint limits** ``limit_max_rad``,
  ``limit_frames_pct``; **tracking** ``mpjpe_mm``, ``ee_mpjpe_mm``, ``root_rot_err_deg``; ``solve_fps``.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

PEN_TOL = 0.01
CONTACT_TOL = 0.02
SKATE_TOL = 0.10
SELF_TOL = 0.001
LIMIT_TOL = 1e-3
MESH_SPACING = 0.005  # dense evaluation surface: one point per voxel of this size (m)
PROBE_SPACING = 0.01  # effector points for the bearing / closest-face checks
SOLE_SPACING = 0.01  # sole grid
SUBSTEPS = 4  # poses per frame interval of the swept check (30 Hz -> 120 Hz)
ANCHOR_TOL = 0.05
NORMAL_TOL_DEG = 10.0
STUCK_DIST = 0.25  # a frame whose pelvis is farther than this from the human's is stuck (m)
STEP_LIMIT = 0.2  # a pelvis step in one frame above this is a jump
STEP_FLOOR = 0.02  # the human's step is floored at this in the step ratio
FROZEN_STEP = 0.0005  # the robot stands still below this pelvis step ...
FROZEN_HUMAN = 0.01  # ... while the human moves more than this
FLIP_SPEED = 0.3  # a joint velocity reversal counts when the speed is above this before and after it (rad/s)
WALL_FOOT_NZ = 0.30  # a foot anchor on a patch whose normal's z is below this is on a wall
SLOPE_TURN_FLAG_DEG = 45.0  # a slope foot anchor turned more than this is counted
COVERAGE_TOL = 0.005
BEARING_BAND = 0.01
WRONG_FACE_NZ = 0.7
SLOPE_FACE_TOL_DEG = 20.0  # a touched face within this of its planned slope patch's normal is that slope
PEN_LEVELS_MM = (5, 10, 20)
SETTLE_FRAMES = 2
CLUSTER_SIZE = 0.05  # the dense surface is culled against the terrain in clusters of this size (m)
ANCHOR_PATCH_DIST = 0.03  # a stored anchor patch must hold the anchor's point within this (plane and outline, m)
ANCHOR_PATCH_NORMAL_DEG = 20.0  # ... and have the anchor's normal within this, when the anchor carries one
TD_BEFORE, TD_AFTER = 6, 2  # touch-down window [a - 6, a + 2] of a contact interval [a, b)
LO_BEFORE, LO_AFTER = 2, 6  # lift-off window [b - 2, b + 6]
SNAP_NEAR = (2, 1)  # the snap: frames [a - 2, a + 1] ...
SNAP_PRE = (8, 3)  # ... against the approach, frames [a - 8, a - 3]
SNAP_ACC_FLOOR = 2.0  # the approach (and mid-swing) acceleration is floored at this in the ratios (m/s^2)
SWING_MARGIN = 6  # mid-swing: non-contact frames more than this from any contact boundary


def _fk(retargeter: Any, q: np.ndarray, chunk: int = 256) -> np.ndarray:
    """``[T, nj, 4, 4]`` joint frames of configurations ``q [T, nq]``."""
    import jax

    robot = retargeter.model.robot
    kern = retargeter.__dict__.setdefault("_eval_fk", jax.jit(jax.vmap(robot.joint_to_world_transforms)))
    out = []
    for s in range(0, len(q), chunk):
        c = q[s : s + chunk]
        pad = np.concatenate([c, np.repeat(c[-1:], chunk - len(c), axis=0)]) if len(c) < chunk else c
        out.append(np.asarray(kern(pad))[: len(c)])
    return np.concatenate(out)


def evaluation_points(retargeter: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The legacy evaluation points (the solver's own point sets, see the module): ``joint index [N]``, ``local
    point [N, 3]`` and the link of each point."""
    model = retargeter.model
    src = retargeter.config.floor.body_points
    pts = dict(model.load_body_floor_points(src)) if src is not None else {}
    pts.update(model.floor_points())
    links = [lk for lk, p in pts.items() for _ in range(len(p))]
    j = np.array([model.link_joint_index(lk) for lk in links], dtype=np.int64)
    return j, np.concatenate([np.asarray(p).reshape(-1, 3) for p in pts.values()]), links


def _world(tfs: np.ndarray, j: np.ndarray, p: np.ndarray) -> np.ndarray:
    tj = tfs[:, j]
    return tj[..., :3, 3] + np.einsum("tkab,kb->tka", tj[..., :3, :3], p)


def _sdf_filtered(terrain: Any, pts: np.ndarray, reach: float = 0.06, window: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance ``[...]`` and gradient of points ``[..., 3]``; points more than ``reach`` above their
    window's highest grid point get that height bound instead of the exact value (they are far from any surface)."""
    from emr.geometry.terrain import window_max_height

    flat = pts.reshape(-1, 3)
    bound = flat[:, 2] - window_max_height(np, flat, terrain.hf, terrain.grid_meta(), window)
    phi, nrm = bound.copy(), np.tile([0.0, 0.0, 1.0], (len(flat), 1))
    near = bound < reach
    if near.any():
        phi[near], nrm[near] = terrain.sdf(flat[near], window=window)
    return phi.reshape(pts.shape[:-1]), nrm.reshape(pts.shape)


def parkour_metrics(
    result: Any,
    retargeter: Any,
    prepared: dict[str, Any] | None = None,
    pen_tol: float = PEN_TOL,
    contact_tol: float = CONTACT_TOL,
    skate_tol: float = SKATE_TOL,
    honest: bool = True,
) -> dict[str, Any]:
    """Metrics of a :class:`~emr.tasks.parkour.result.ParkourResult` (see the module): the
    legacy ones and, with ``honest``, those of :func:`honest_metrics`. ``prepared``
    (:meth:`~emr.tasks.parkour.engine.ParkourRetargeter.prepare` of its clip) adds the
    tracking errors and the human-side honest metrics; without it they are left out."""
    from emr.eval.locomotion import rotation_angle_deg

    q, fps, terrain = np.asarray(result.q, dtype=np.float64), float(result.fps), result.terrain
    t_len = len(q)
    tfs = _fk(retargeter, q)
    j, p, links = evaluation_points(retargeter)
    world = _world(tfs, j, p)  # [T, N, 3]
    phi, nrm = _sdf_filtered(terrain, world)
    depth = np.maximum(-phi.min(axis=1), 0.0)
    out: dict[str, Any] = {
        "frames": int(t_len),
        "pen_max_mm": float(depth.max() * 1e3),
        "pen_mean_mm": float(depth.mean() * 1e3),
        "pen_frames_pct": float(100.0 * np.mean(depth > pen_tol)),
    }
    # contacts per effector
    effs = retargeter.parkour_config.effectors
    labels = result.contacts if result.contacts is not None else np.zeros((t_len, len(effs)), dtype=bool)
    link_arr = np.asarray(links)
    per_kind: dict[str, dict[str, list[np.ndarray]]] = {}
    per_eff: dict[str, Any] = {}
    for e, eff in enumerate(effs):
        mask = np.isin(link_arr, eff.robot)
        idx = np.flatnonzero(mask)
        if not len(idx):
            continue
        d_all = phi[:, idx]
        k = d_all.argmin(axis=1)
        d = d_all[np.arange(t_len), k]
        lab = labels[:, e]
        on = lab & (np.abs(d) <= contact_tol)
        # speed of the closest (body-fixed) point along the terrain
        sel = idx[k]
        pts_k = world[np.arange(t_len), sel]
        nxt = world[np.minimum(np.arange(t_len) + 1, t_len - 1), sel]
        prv = world[np.maximum(np.arange(t_len) - 1, 0), sel]
        span = np.where((np.arange(t_len) > 0) & (np.arange(t_len) < t_len - 1), 2.0, 1.0)
        vel = (nxt - prv) * fps / span[:, None]
        n_k = nrm[np.arange(t_len), sel]
        vt = np.linalg.norm(vel - np.sum(vel * n_k, axis=1, keepdims=True) * n_k, axis=1)
        del pts_k
        kind = per_kind.setdefault(eff.kind, {"d": [], "lab": [], "on": [], "vt": []})
        kind["d"].append(d[lab])
        kind["lab"].append(lab)
        kind["on"].append(on)
        kind["vt"].append(vt[on])
        per_eff[eff.name] = {
            "human_contact_frames": int(lab.sum()),
            "contact_acc_pct": float(100.0 * on.sum() / max(lab.sum(), 1)),
            "contact_dist_mm": float(np.abs(d[lab]).mean() * 1e3) if lab.any() else None,
        }
    all_d = np.concatenate([np.concatenate(v["d"]) for v in per_kind.values()]) if per_kind else np.zeros(0)
    all_vt = np.concatenate([np.concatenate(v["vt"]) for v in per_kind.values()]) if per_kind else np.zeros(0)
    n_lab = sum(int(np.concatenate(v["lab"]).sum()) for v in per_kind.values())
    out.update(_contact_block("", all_d, all_vt, n_lab, contact_tol, skate_tol))
    for kind, v in per_kind.items():
        out.update(
            _contact_block(
                f"{kind}_",
                np.concatenate(v["d"]),
                np.concatenate(v["vt"]),
                int(np.concatenate(v["lab"]).sum()),
                contact_tol,
                skate_tol,
            )
        )
    out["effectors"] = per_eff
    # self-collision and joint limits
    out.update(robot_checks(result, retargeter))
    # tracking
    if prepared is not None:
        tg = retargeter.targets(prepared)
        fj = retargeter._frame_joints
        pos = tfs[:, fj][..., :3, 3]
        err = np.linalg.norm(pos - tg["frame_pos"][:t_len], axis=-1)
        out["mpjpe_mm"] = float(err.mean() * 1e3)
        names = [f.robot for f in retargeter.config.frames]
        ee = [i for i, f in enumerate(retargeter.config.frames) if f.position == "leg" or "wrist" in f.robot]
        out["ee_mpjpe_mm"] = float(err[:, ee].mean() * 1e3) if ee else None
        r = retargeter.config.root_frame
        root_rot = tfs[:, fj[r]][:, :3, :3]
        out["root_rot_err_deg"] = float(rotation_angle_deg(root_rot, tg["frame_rmat"][:t_len, r]).mean())
        out["root_pos_err_mm"] = float(err[:, r].mean() * 1e3)
        del names
    fps_t = result.timing.get("fps", result.timing.get("batch_fps"))
    out["solve_fps"] = None if fps_t is None else float(fps_t)
    if honest:
        out.update(honest_metrics(result, None if prepared is None else prepared["clip"], effectors=effs))
    return out


def robot_checks(result: Any, retargeter: Any) -> dict[str, Any]:
    """Self-collision and joint limits of a result with the retargeter's own robot model (``model``, ``sc_caps``,
    ``_sanity_per_frame``; the legacy and the SQP retargeter both have them): ``self_min_mm`` / ``self_frames_pct``
    (the closest capsule pair, frames with an overlap past :data:`SELF_TOL`), ``limit_max_rad`` /
    ``limit_frames_pct`` (the robot's joint limits, frames past :data:`LIMIT_TOL`)."""
    q = np.asarray(result.q, dtype=np.float64)
    out: dict[str, Any] = {}
    if retargeter.sc_caps is not None or retargeter.model.robot.has_sc_data:
        sd = retargeter._sanity_per_frame(q, only="self_dist")["self_dist"]
        out["self_min_mm"] = float(sd.min() * 1e3)
        out["self_frames_pct"] = float(100.0 * np.mean(sd < -SELF_TOL))
    robot = retargeter.model.robot
    joints = q[:, robot.nq_floating :]
    lo, hi = np.asarray(robot.actuated_joint_lower_limits), np.asarray(robot.actuated_joint_upper_limits)
    exc = np.maximum(lo - joints, 0.0) + np.maximum(joints - hi, 0.0)
    out["limit_max_rad"] = float(exc.max())
    out["limit_frames_pct"] = float(100.0 * np.mean(exc.max(axis=1) > LIMIT_TOL))
    return out


def _contact_block(
    prefix: str, d: np.ndarray, vt: np.ndarray, n_lab: int, contact_tol: float, skate_tol: float
) -> dict[str, Any]:
    if n_lab == 0:
        return {f"{prefix}contact_frames": 0}
    return {
        f"{prefix}contact_frames": int(n_lab),
        f"{prefix}contact_acc_pct": float(100.0 * np.mean(np.abs(d) <= contact_tol)),
        f"{prefix}contact_float_pct": float(100.0 * np.mean(d > contact_tol)),
        f"{prefix}contact_dist_mm": float(np.abs(d).mean() * 1e3),
        f"{prefix}skate_mean_cms": float(vt.mean() * 100) if len(vt) else 0.0,
        f"{prefix}skate_p95_cms": float(np.percentile(vt, 95) * 100) if len(vt) else 0.0,
        f"{prefix}skate_frames_pct": float(100.0 * np.mean(vt > skate_tol)) if len(vt) else 0.0,
    }


# ---------------------------------------------------------------------------------------------- honest metrics
def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.sum(a * b, axis=-1), -1.0, 1.0)))


def _voxel_thin(points: np.ndarray, voxel: float) -> np.ndarray:
    """One point per occupied voxel (the first in order)."""
    if not len(points):
        return points
    _, first = np.unique(np.floor(points / voxel).astype(np.int64), axis=0, return_index=True)
    return points[np.sort(first)]


def surface_samples(vertices: np.ndarray, faces: np.ndarray, spacing: float = MESH_SPACING) -> np.ndarray:
    """A dense point set of a triangle mesh: its vertices and, for every triangle with an edge longer than
    ``spacing``, a barycentric grid at most ``spacing`` apart, thinned to one point per ``spacing`` voxel; the
    mesh's convex-hull vertices are always kept (they are the deepest points against any plane)."""
    from scipy.spatial import ConvexHull

    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    parts = [v]
    if len(f):
        a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
        edges = [np.linalg.norm(b - a, axis=-1), np.linalg.norm(c - b, axis=-1), np.linalg.norm(a - c, axis=-1)]
        longest = np.max(edges, axis=0)
        n = np.minimum(np.ceil(longest / spacing).astype(np.int64), 64)
        for k in np.unique(n[n > 1]):
            m = n == k
            i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
            keep = i + j <= k
            u, w = i[keep] / k, j[keep] / k
            parts.append(
                (
                    a[m][:, None] * (1 - u - w)[None, :, None]
                    + b[m][:, None] * u[None, :, None]
                    + c[m][:, None] * w[None, :, None]
                ).reshape(-1, 3)
            )
    pts = _voxel_thin(np.concatenate(parts), spacing)
    try:
        hull = v[ConvexHull(v).vertices]
    except Exception:  # a degenerate (flat) geom: every vertex
        hull = v
    return np.concatenate([hull, pts])


def hull_planes(vertices: np.ndarray, max_directions: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Half-spaces ``(normals [M, 3], offsets [M])`` of the convex hull of points (inside: ``normals @ x + offsets
    <= 0``). A hull with many facets is rebuilt from its support points along ``max_directions`` directions (an
    inner approximation, off by well under a millimetre for robot links: it never reports a depth that is not
    there)."""
    from scipy.spatial import ConvexHull

    v = np.asarray(vertices, dtype=np.float64)
    try:
        hull = ConvexHull(v)
    except Exception:
        return np.zeros((0, 3)), np.zeros(0)
    if len(hull.simplices) > 2 * max_directions:
        k = np.arange(max_directions) + 0.5
        z = 1.0 - 2.0 * k / max_directions
        a = k * 2.399963229728653
        dirs = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], axis=-1)
        hv = v[hull.vertices]
        hull = ConvexHull(hv[np.unique(np.argmax(hv @ dirs.T, axis=0))])
    eq = np.unique(np.round(hull.equations, 9), axis=0)
    return eq[:, :3], eq[:, 3]


def _geom_mesh(m: Any, g: int) -> tuple[np.ndarray, np.ndarray]:
    """``(vertices, faces)`` of a MuJoCo geom in its frame (a primitive: the hull of its bounding points)."""
    import mujoco
    from scipy.spatial import ConvexHull

    from emr.eval.robot_model import geom_points

    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
        mid = int(m.geom_dataid[g])
        va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
        fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
        return np.asarray(m.mesh_vert[va : va + vn], dtype=np.float64), np.asarray(m.mesh_face[fa : fa + fn])
    pts, radii = geom_points(m, g)
    if np.any(radii > 0):  # spheres and capsules: points on their spheres
        k = np.arange(200) + 0.5
        z = 1.0 - 2.0 * k / 200
        a = k * 2.399963229728653
        ball = np.stack([np.sqrt(1 - z * z) * np.cos(a), np.sqrt(1 - z * z) * np.sin(a), z], axis=-1)
        pts = np.concatenate([p + r * ball for p, r in zip(pts, radii, strict=True)])
    hull = ConvexHull(pts)
    return pts, hull.simplices


@dataclass
class EffectorGeometry:
    """The bearing surface of a contact effector link, from its visual meshes (link frame).

    Attributes:
        name, kind, link: the effector's name, its kind (``"foot"`` / ``"hand"`` / ``"stub"`` / ``"body"``) and its
            robot link.
        body: MuJoCo body id of the link.
        normal: ``[3]`` outward unit normal of the bearing surface: a foot's sole (the area-weighted normal of the
            hull facets that face down in the zero pose), a hand's palm (the side that faces the body's mid-plane
            in the zero pose, across the hand's long axis; the hand's thin axis when that is within 35 deg).
        normals: ``[K, 3]`` every bearing face's normal, ``normal`` first. A hand of kind ``"stub"`` (no palm:
            RP1's) has two, the side of its end that faces the body's mid-plane and its far end (the tenth of
            its surface farthest from the wrist, across the side): it bears on either.
        forward: ``[3]`` the long axis of the bearing surface (unit, in its plane).
        sole_points: ``[S, 3]`` grid over the flat bottom of a foot (empty for the other kinds).
        probe_points: ``[K, 3]`` the link's surface thinned to :data:`PROBE_SPACING`, with its hull vertices.
    """

    name: str
    kind: str
    link: str
    body: int
    normal: np.ndarray
    forward: np.ndarray
    sole_points: np.ndarray
    probe_points: np.ndarray
    normals: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.normals is None:
            self.normals = self.normal[None]


class DenseRobotSurface:
    """The dense evaluation surface of a robot: its visual meshes in MuJoCo (module docstring).

    Attributes:
        mj: the :class:`~emr.eval.robot_model.MjRobotModel`.
        geom_ids: ``[G]`` the visual geoms; ``geom_link`` their link names, ``geom_body`` their body ids.
        geom_points: per geom ``[N_g, 3]`` surface points in the geom frame (:func:`surface_samples`), ordered by
            cluster (the points of one 5 cm voxel); ``cluster_start`` per geom ``[C_g + 1]`` the clusters' first
            points, ``cluster_centers`` per geom ``[C_g, 3]`` and ``cluster_radius [G]`` their bounding spheres.
        geom_vertices: per geom every mesh vertex (the deepest point found is refined on them).
        centers, radii: ``[G, 3]``, ``[G]`` a bounding sphere per geom (geom frame).
        hulls: per geom its hull half-spaces (:func:`hull_planes`).
        links: the link names that carry a visual geom.
    """

    def __init__(self, robot: Any, spacing: float = MESH_SPACING) -> None:
        from emr.eval.robot_model import MjRobotModel

        self.mj = robot if isinstance(robot, MjRobotModel) else MjRobotModel(robot)
        self.spacing = float(spacing)
        m = self.mj.model
        self.geom_ids = np.asarray(self.mj.visual_geoms, dtype=np.int64)
        self.geom_body = np.asarray([int(m.geom_bodyid[g]) for g in self.geom_ids], dtype=np.int64)
        self.geom_link = [m.body(int(b)).name for b in self.geom_body]
        self.links = list(dict.fromkeys(self.geom_link))
        self.geom_points, self.hulls, centers, radii = [], [], [], []
        self.cluster_start, self.cluster_centers, cluster_radius = [], [], []
        self.geom_vertices = []
        for g in self.geom_ids:
            v, f = _geom_mesh(m, int(g))
            self.geom_vertices.append(v)
            pts = surface_samples(v, f, self.spacing)
            c = 0.5 * (v.min(axis=0) + v.max(axis=0))
            _, inv = np.unique(np.floor(pts / CLUSTER_SIZE).astype(np.int64), axis=0, return_inverse=True)
            order = np.argsort(inv.ravel(), kind="stable")
            pts, inv = pts[order], inv.ravel()[order]
            start = np.searchsorted(inv, np.arange(inv.max() + 2))
            spans = zip(start[:-1], start[1:], strict=True)
            cc = np.stack([0.5 * (pts[a:b].min(axis=0) + pts[a:b].max(axis=0)) for a, b in spans])
            self.cluster_start.append(start)
            self.cluster_centers.append(cc)
            cluster_radius.append(float(np.linalg.norm(pts - cc[inv], axis=-1).max()))
            self.geom_points.append(pts)
            self.hulls.append(hull_planes(v))
            centers.append(c)
            radii.append(float(np.linalg.norm(v - c, axis=-1).max()))
        self.centers, self.radii = np.asarray(centers), np.asarray(radii)
        self.cluster_radius = np.asarray(cluster_radius)
        self.num_points = int(sum(len(p) for p in self.geom_points))
        self._effectors: dict[tuple[str, str, str], EffectorGeometry] = {}
        self._zero: dict[str, np.ndarray] | None = None

    # ------------------------------------------------------------------ posing
    def pose(self, q: np.ndarray, joint_names: Sequence[str] | None = None) -> dict[str, np.ndarray]:
        """World frames of configurations ``q [P, 7 + n]`` (root position, wxyz quaternion, joints in
        ``joint_names`` order, default the model's): ``geom_pos [P, G, 3]``, ``geom_mat [P, G, 3, 3]`` of the visual
        geoms and ``body_pos [P, B, 3]``, ``body_mat [P, B, 3, 3]`` of every body."""
        mj, q = self.mj, np.asarray(q, dtype=np.float64)
        dof = q[:, 7:]
        if joint_names is not None and list(joint_names) != list(mj.joint_names):
            col = {n: i for i, n in enumerate(joint_names)}
            dof = dof[:, [col[n] for n in mj.joint_names]]
        quat = _unit(q[:, 3:7])
        p_len, d = len(q), mj.data
        gpos, gmat = np.empty((p_len, len(self.geom_ids), 3)), np.empty((p_len, len(self.geom_ids), 3, 3))
        bpos, bmat = np.empty((p_len, mj.model.nbody, 3)), np.empty((p_len, mj.model.nbody, 3, 3))
        for i in range(p_len):
            mj.set_qpos(q[i, :3], quat[i], dof[i])
            gpos[i], gmat[i] = d.geom_xpos[self.geom_ids], d.geom_xmat[self.geom_ids].reshape(-1, 3, 3)
            bpos[i], bmat[i] = d.xpos, d.xmat.reshape(-1, 3, 3)
        return {"geom_pos": gpos, "geom_mat": gmat, "body_pos": bpos, "body_mat": bmat}

    def _zero_pose(self) -> dict[str, np.ndarray]:
        if self._zero is None:
            q0 = np.zeros((1, 7 + len(self.mj.joint_names)))
            q0[0, 3] = 1.0
            self._zero = {k: v[0] for k, v in self.pose(q0).items()}
        return self._zero

    def link_points(self, link: str) -> np.ndarray:
        """``[N, 3]`` the dense surface points of a link's geoms in the link (body) frame."""
        z = self._zero_pose()
        b = self.mj.model.body(link).id
        out = []
        for k in np.flatnonzero(self.geom_body == b):
            w = z["geom_pos"][k] + self.geom_points[k] @ z["geom_mat"][k].T
            out.append((w - z["body_pos"][b]) @ z["body_mat"][b])
        return np.concatenate(out) if out else np.zeros((0, 3))

    # ------------------------------------------------------------------ effectors
    def effector(self, name: str, kind: str, link: str) -> EffectorGeometry:
        """The bearing surface of an effector link (:class:`EffectorGeometry`; cached)."""
        key = (name, kind, link)
        if key not in self._effectors:
            self._effectors[key] = self._build_effector(name, kind, link)
        return self._effectors[key]

    def _build_effector(self, name: str, kind: str, link: str) -> EffectorGeometry:
        from scipy.spatial import ConvexHull

        z, m = self._zero_pose(), self.mj.model
        b = m.body(link).id
        pts = self.link_points(link)
        if not len(pts):
            raise ValueError(f"{self.mj.config.name}: link {link!r} has no visual geom")
        r0 = z["body_mat"][b]
        root = z["body_mat"][self.mj.root_id]
        cen = pts.mean(axis=0)
        normals = None
        evals, evecs = np.linalg.eigh(np.cov((pts - cen).T))
        long_axis, thin_axis = evecs[:, 2], evecs[:, 0]
        sole = np.zeros((0, 3))
        if kind == "foot":
            down = r0.T @ np.array([0.0, 0.0, -1.0])
            hull = ConvexHull(pts)
            tri = pts[hull.simplices]
            fa = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=-1)
            fn = hull.equations[:, :3]
            sel = fn @ down > np.cos(np.radians(20.0))
            normal = _unit((fn[sel] * fa[sel, None]).sum(axis=0)) if sel.any() else down
            off = float((pts @ normal).max())
            bottom = pts[pts @ normal > off - 0.004]
            fwd = long_axis - (long_axis @ normal) * normal
            fwd = _unit(fwd) * (1.0 if (r0 @ fwd) @ root[:, 0] >= 0 else -1.0)
            side = np.cross(normal, fwd)
            uv = np.stack([bottom @ fwd, bottom @ side], axis=-1)
            if len(uv) >= 3:
                h2 = ConvexHull(uv)
                gu = np.arange(uv[:, 0].min(), uv[:, 0].max() + 1e-9, SOLE_SPACING)
                gv = np.arange(uv[:, 1].min(), uv[:, 1].max() + 1e-9, SOLE_SPACING)
                grid = np.asarray(np.stack(np.meshgrid(gu, gv, indexing="ij"), axis=-1), dtype=np.float64).reshape(
                    -1, 2
                )
                inside = np.all(grid @ h2.equations[:, :2].T + h2.equations[:, 2] <= 1e-9, axis=1)
                grid = np.concatenate([grid[inside], uv[h2.vertices]])
                sole = off * normal + grid[:, :1] * fwd + grid[:, 1:] * side
        else:
            y = (z["body_pos"][b] + r0 @ cen - z["body_pos"][self.mj.root_id]) @ root[:, 1]
            medial = r0.T @ (root[:, 1] * (-1.0 if y >= 0 else 1.0))  # towards the body's mid-plane
            normal = medial - (medial @ long_axis) * long_axis
            normal = _unit(normal) if np.linalg.norm(normal) > 1e-6 else thin_axis
            if abs(thin_axis @ normal) > np.cos(np.radians(35.0)):
                normal = thin_axis * np.sign(thin_axis @ normal)
            fwd = _unit(long_axis - (long_axis @ normal) * normal)
            fwd = fwd * (1.0 if fwd @ cen >= 0 else -1.0)  # away from the wrist
            if kind == "stub":
                far = pts[np.argsort(np.linalg.norm(pts, axis=-1))[-max(len(pts) // 10, 1) :]].mean(axis=0)
                normal, fwd = medial, _unit(far - (far @ medial) * medial)
                normals = np.stack([medial, fwd])
        probe = _voxel_thin(np.concatenate([pts[ConvexHull(pts).vertices], pts]), PROBE_SPACING)
        return EffectorGeometry(name, kind, link, int(b), normal, fwd, sole, probe, normals)


_SURFACES: dict[tuple[str, float], DenseRobotSurface] = {}


def robot_surface(robot: str, spacing: float = MESH_SPACING) -> DenseRobotSurface:
    """The (cached) :class:`DenseRobotSurface` of a robot config name."""
    key = (str(robot), float(spacing))
    if key not in _SURFACES:
        _SURFACES[key] = DenseRobotSurface(robot, spacing)
    return _SURFACES[key]


def slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    """Spherical interpolation of unit quaternions ``[..., 4]`` (the short way)."""
    q0, q1 = _unit(np.asarray(q0, dtype=np.float64)), _unit(np.asarray(q1, dtype=np.float64))
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    theta = np.arccos(dot)
    s = np.sin(theta)
    small = s < 1e-8
    w0 = np.where(small, 1.0 - t, np.sin((1.0 - t) * theta) / np.where(small, 1.0, s))
    w1 = np.where(small, t, np.sin(t * theta) / np.where(small, 1.0, s))
    return _unit(w0 * q0 + w1 * q1)


def interpolate_configurations(q: np.ndarray, substeps: int = SUBSTEPS) -> np.ndarray:
    """The ``substeps - 1`` configurations between each two frames of ``q [T, 7 + n]`` (root position and joints
    linear, root quaternion slerp): ``[(T - 1) (substeps - 1), 7 + n]``, frame interval by frame interval."""
    q = np.asarray(q, dtype=np.float64)
    out = []
    for k in range(1, int(substeps)):
        t = k / float(substeps)
        mid = (1.0 - t) * q[:-1] + t * q[1:]
        mid[:, 3:7] = slerp(q[:-1, 3:7], q[1:, 3:7], t)
        out.append(mid)
    if not out or len(q) < 2:
        return np.zeros((0, q.shape[1]))
    return np.stack(out, axis=1).reshape(-1, q.shape[1])


def _max_window(terrain: Any) -> int:
    return max((min(terrain.shape) - 2) // 2, 1)


def _sdf(terrain: Any, points: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact signed distance and gradient with a window capped to the grid (chunked by the window's size)."""
    w = int(min(max(window, 1), _max_window(terrain)))
    return terrain.sdf(points, window=w, chunk=max(128, 400_000 // (2 * (2 * w + 1) ** 2)))


def _sdf_exact(terrain: Any, points: np.ndarray, max_reach: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Exact signed distance ``[...]`` and gradient of points ``[..., 3]`` with a window per point: a value found
    with a window of ``w`` cells is exact once it is at most ``w dx`` (the closest surface point is then inside the
    window), so the window is doubled for the points whose value is still larger (up to ``max_reach``; beyond it the
    value overestimates)."""
    from emr.geometry.terrain import required_sdf_window

    flat = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    cap = min(_max_window(terrain), required_sdf_window(max_reach, terrain.dx, 0.0))
    w = 1
    phi, grad = _sdf(terrain, flat, w) if len(flat) else (np.zeros(0), np.zeros((0, 3)))
    while w < cap:
        todo = np.flatnonzero(np.abs(phi) > w * terrain.dx)
        if not len(todo):
            break
        w = min(2 * w, cap)
        phi[todo], grad[todo] = _sdf(terrain, flat[todo], w)
    return phi.reshape(points.shape[:-1]), grad.reshape(points.shape)


def _bearing_sdf(terrain: Any, pw: np.ndarray, reach: float, band: float) -> tuple[np.ndarray, np.ndarray]:
    """Signed distance ``[F, K]`` and gradient of an effector's points ``pw [F, K, 3]``, exact for every point
    within ``band`` of the frame's closest one when that is within ``reach`` of the terrain (the others get inf):
    a point's height above the highest grid point of its window bounds its distance from below, the vertical
    distance of any point bounds the closest one from above."""
    from emr.geometry.terrain import required_sdf_window, surface_height, window_max_height

    f_len, k_len = pw.shape[:2]
    flat = pw.reshape(-1, 3)
    meta = terrain.grid_meta()
    c = np.abs(flat[:, 2] - surface_height(np, flat[:, :2], terrain.hf, meta)).reshape(f_len, k_len)
    lower = (flat[:, 2] - window_max_height(np, flat, terrain.hf, meta, 2)).reshape(f_len, k_len)
    upper = c.min(axis=1)
    cand = lower <= np.minimum(upper, reach)[:, None] + band
    cand[np.arange(f_len), c.argmin(axis=1)] = True
    phi, grad = np.full((f_len, k_len), np.inf), np.tile([0.0, 0.0, 1.0], (f_len, k_len, 1))
    # this window is exact for every point within reach + band of the surface; farther ones read too far
    phi[cand], grad[cand] = _sdf(terrain, pw[cand], required_sdf_window(reach + band, terrain.dx, 0.0))
    return phi, grad


def mesh_penetration(
    surface: DenseRobotSurface, terrain: Any, geom_pos: np.ndarray, geom_mat: np.ndarray, budget: int = 1_500_000
) -> dict[str, Any]:
    """Depth of the dense surface inside the terrain for poses ``geom_pos [P, G, 3]``, ``geom_mat [P, G, 3, 3]``
    (:meth:`DenseRobotSurface.pose`): ``depth [P]`` the deepest point per pose (m, 0 when none is inside),
    ``geom_depth [G]`` the deepest per geom over the poses and ``worst`` (geom index, pose, depth) of the deepest
    point. A point is inside when it is below the surface height at its ``xy`` (exact for a heightfield); its depth
    is the exact distance to the mesh (:func:`_sdf_exact`). The deepest geom is checked
    again at its deepest pose with every vertex of its mesh, so the maximum is that of the full-resolution mesh."""
    from scipy.ndimage import maximum_filter, minimum_filter

    from emr.geometry.terrain import surface_height

    hgt, meta, dx = terrain.hf, terrain.grid_meta(), terrain.dx
    shape = np.asarray(terrain.shape)
    p_len = len(geom_pos)
    depth, geom_depth = np.zeros(p_len), np.zeros(len(surface.geom_ids))
    worst = (-1, -1, 0.0)
    max_filters: dict[int, np.ndarray] = terrain.__dict__.setdefault("_pen_max_filters", {})
    min_filters: dict[int, np.ndarray] = terrain.__dict__.setdefault("_pen_min_filters", {})

    def _bounds(centers: np.ndarray, r: float, *, need_min: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
        """The highest (and optionally lowest) grid height within ``r`` (and margin cells) of ``centers [..., 3]``."""
        size = 2 * (int(np.ceil(r / dx)) + 1) + 1
        if size not in max_filters:
            max_filters[size] = maximum_filter(hgt, size=size, mode="nearest")
        ij = np.clip(np.rint((centers[..., :2] - terrain.min_point) / dx).astype(np.int64), 0, shape - 1)
        hi = max_filters[size][ij[..., 0], ij[..., 1]]
        if not need_min:
            return hi, None
        if size not in min_filters:
            min_filters[size] = minimum_filter(hgt, size=size, mode="nearest")
        return hi, min_filters[size][ij[..., 0], ij[..., 1]]

    for g, pts in enumerate(surface.geom_points):
        c, r = surface.centers[g], surface.radii[g]
        wc = geom_pos[:, g] + geom_mat[:, g] @ c
        near = np.flatnonzero(wc[:, 2] - r < _bounds(wc, r)[0])  # poses with the geom's sphere down at the terrain
        if not len(near):
            continue
        cr, start = surface.cluster_radius[g], surface.cluster_start[g]
        cw = geom_pos[near, g][:, None, :] + np.matmul(geom_mat[near, g], surface.cluster_centers[g].T).swapaxes(1, 2)
        h_hi, h_lo = _bounds(cw, cr, need_min=True)
        assert h_lo is not None
        low = cw[..., 2] - cr < h_hi  # [poses, clusters]
        if not low.any():
            continue
        # Batch non-flat candidate points across all clusters of geom g into ONE surface_height call
        cand_w: list[np.ndarray] = []
        cand_pose: list[np.ndarray] = []
        cand_flat: list[np.ndarray] = []
        gp_g = geom_pos[:, g]
        gm_g = geom_mat[:, g]
        gm_gx = gm_g[:, 0, :]
        gm_gy = gm_g[:, 1, :]
        gm_gz = gm_g[:, 2, :]
        for k in np.flatnonzero(low.any(axis=0)):
            cp = pts[start[k] : start[k + 1]]
            sel_k = low[:, k]
            poses = near[sel_k]
            hi_k, lo_k = h_hi[sel_k, k], h_lo[sel_k, k]
            step = max(budget // len(cp), 1)
            for s in range(0, len(poses), step):
                idx = poses[s : s + step]
                hi_s, lo_s = hi_k[s : s + step], lo_k[s : s + step]
                zw = gp_g[idx, 2:3] + gm_gz[idx] @ cp.T
                maybe = zw < hi_s[:, None]
                if not maybe.any():
                    continue
                pi, ni = np.nonzero(maybe)
                idx_p = idx[pi]
                zw_m = zw[pi, ni]
                if len(pi) * 4 > maybe.size:
                    xw_m = (gp_g[idx, 0:1] + gm_gx[idx] @ cp.T)[pi, ni]
                    yw_m = (gp_g[idx, 1:2] + gm_gy[idx] @ cp.T)[pi, ni]
                else:
                    cp_m = cp[ni]
                    xw_m = gp_g[idx_p, 0] + (gm_gx[idx_p] * cp_m).sum(axis=1)
                    yw_m = gp_g[idx_p, 1] + (gm_gy[idx_p] * cp_m).sum(axis=1)
                cand_w.append(np.column_stack((xw_m, yw_m, zw_m)))
                cand_pose.append(idx_p)
                cand_flat.append(hi_s[pi] == lo_s[pi])
        if not cand_w:
            continue
        w_all = np.concatenate(cand_w, axis=0)
        p_all = np.concatenate(cand_pose)
        f_all = np.concatenate(cand_flat)
        if f_all.all():
            below = np.arange(len(w_all))
        else:
            below_mask = f_all.copy()
            nf = ~f_all
            below_mask[nf] = w_all[nf, 2] < surface_height(np, w_all[nf, :2], hgt, meta)
            below = np.flatnonzero(below_mask)
        if not len(below):
            continue
        d = np.maximum(-_sdf_exact(terrain, w_all[below])[0], 0.0)
        pose = p_all[below]
        np.maximum.at(depth, pose, d)
        top = int(np.argmax(d))
        geom_depth[g] = max(geom_depth[g], float(d[top]))
        if d[top] > worst[2]:
            worst = (g, int(pose[top]), float(d[top]))
    if worst[0] >= 0:  # the deepest geom at its deepest pose: every mesh vertex
        g, p = worst[0], worst[1]
        w = geom_pos[p, g] + surface.geom_vertices[g] @ geom_mat[p, g].T
        wb = w[w[:, 2] < surface_height(np, w[:, :2], hgt, meta)]
        if len(wb):
            d = float(np.maximum(-_sdf_exact(terrain, wb)[0], 0.0).max())
            if d > worst[2]:
                worst = (g, p, d)
                depth[p], geom_depth[g] = max(depth[p], d), max(geom_depth[g], d)
    return {"depth": depth, "geom_depth": geom_depth, "worst": worst}


def edge_penetration(
    surface: DenseRobotSurface,
    edge_points: np.ndarray,
    geom_pos: np.ndarray,
    geom_mat: np.ndarray,
    *,
    tree: Any = None,
) -> dict[str, Any]:
    """Depth of terrain edge samples ``edge_points [E, 3]`` inside the geoms' convex hulls for poses ``geom_pos``,
    ``geom_mat``: ``depth [P]`` (the deepest sample per pose, its distance to the nearest hull face), ``geom_depth
    [G]`` and ``worst`` (geom index, pose, depth)."""
    from scipy.spatial import cKDTree

    p_len = len(geom_pos)
    depth, geom_depth = np.zeros(p_len), np.zeros(len(surface.geom_ids))
    worst = (-1, -1, 0.0)
    e = np.asarray(edge_points, dtype=np.float64).reshape(-1, 3)
    if not len(e):
        return {"depth": depth, "geom_depth": geom_depth, "worst": worst}
    if tree is None:
        tree = cKDTree(e)
    for g, (nrm, off) in enumerate(surface.hulls):
        if not len(nrm):
            continue
        wc = geom_pos[:, g] + geom_mat[:, g] @ surface.centers[g]
        hits = tree.query_ball_point(wc, surface.radii[g])
        for p in np.flatnonzero([len(h) > 0 for h in hits]):
            local = (e[hits[p]] - geom_pos[p, g]) @ geom_mat[p, g]
            d = float(-(local @ nrm.T + off).max(axis=1).min())
            if d > 0:
                depth[p] = max(depth[p], d)
                geom_depth[g] = max(geom_depth[g], d)
                if d > worst[2]:
                    worst = (g, int(p), d)
    return {"depth": depth, "geom_depth": geom_depth, "worst": worst}


def _intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    d = np.flatnonzero(np.diff(m.astype(np.int8)))
    return list(zip(d[::2].tolist(), d[1::2].tolist(), strict=True))


def _pct(x: np.ndarray, q: float, scale: float = 1.0) -> float | None:
    return float(np.percentile(x, q) * scale) if len(x) else None


def _patch_holds(
    patch: Any, point: np.ndarray, normal: np.ndarray | None, dist: float = ANCHOR_PATCH_DIST,
    normal_deg: float = ANCHOR_PATCH_NORMAL_DEG,
) -> bool:  # fmt: skip
    """Whether ``patch`` holds ``point [3]``: within ``dist`` of its plane, its projection on the patch grown by
    ``dist``, and (with ``normal``) the patch normal within ``normal_deg`` of it."""
    if abs(float(patch.signed_distance(point[None])[0])) > dist or not bool(patch.contains(point[None], dist)[0]):
        return False
    return normal is None or float(_angle_deg(_unit(normal), patch.normal)) <= normal_deg


def anchor_patch(seg: Any, anchor: dict[str, Any]) -> int:
    """The patch of ``seg`` an anchor is on. A stored ``patch_id`` indexes the segmentation of the code that solved
    the result, which may number (or cut) the patches differently from ``seg``; it is kept when that patch of
    ``seg`` holds the anchor's ``point`` (:func:`_patch_holds`: within :data:`ANCHOR_PATCH_DIST` of its plane and
    outline, normal within :data:`ANCHOR_PATCH_NORMAL_DEG` of the anchor's ``normal`` when it has one). Otherwise
    the patch is found again at the point: of the patches that hold it, the one whose normal matches (nearest plane
    first), else the nearest plane (the location decides when no normal matches: an upright sole planned on a
    slope band is on that band); when none holds it, the scene's vote at the point along its normal
    (:meth:`~emr.geometry.terrain.TerrainSegmentation.vote_patch`). An anchor without a point, or with a negative
    id (no patch: the planner stores none; :func:`foothold_metrics` then reads the anchor's own normal), keeps its
    id; an id past the last patch is found again like a stale one."""
    pid = int(anchor.get("patch_id", -1))
    if anchor.get("point") is None or pid < 0:
        return pid
    point = np.asarray(anchor["point"], dtype=np.float64).reshape(3)
    normal = None if anchor.get("normal") is None else np.asarray(anchor["normal"], dtype=np.float64).reshape(3)
    if 0 <= pid < len(seg.patches) and _patch_holds(seg.patches[pid], point, normal):
        return pid
    fits = [p for p in seg.nearby_patches(point, ANCHOR_PATCH_DIST) if _patch_holds(p, point, None)]
    if fits:
        plane = {p.patch_id: abs(float(p.signed_distance(point[None])[0])) for p in fits}
        good = [p for p in fits if normal is not None and _patch_holds(p, point, normal)]
        stored = [p for p in fits if p.patch_id == pid]
        pick = good or stored or fits
        return int(min(pick, key=lambda p: (plane[p.patch_id], p.patch_id)).patch_id)
    got, _ = seg.vote_patch(point[None], None if normal is None else _unit(normal)[None])
    if got >= 0:
        return int(got)
    return pid if pid < len(seg.patches) else int(seg.patch_at_xy(point[:2]))


def rehome_anchors(anchors: Sequence[dict[str, Any]], seg: Any) -> list[dict[str, Any]]:
    """Copies of ``anchors`` whose ``patch_id`` index ``seg`` (:func:`anchor_patch`); a changed one keeps its stored
    id in ``stored_patch_id``."""
    out = []
    for a in anchors:
        pid = anchor_patch(seg, a)
        stored = int(a.get("patch_id", -1))
        out.append({**a, "patch_id": pid} if pid == stored else {**a, "patch_id": pid, "stored_patch_id": stored})
    return out


def _contact_centre(geo: EffectorGeometry) -> np.ndarray:
    """``[3]`` the centre of an effector's bearing surface in its link frame: a foot's sole grid, or the probe
    points within a centimetre of the bearing face (a palm; a stub hand's side)."""
    if len(geo.sole_points):
        return geo.sole_points.mean(axis=0)
    h = geo.probe_points @ geo.normal
    return geo.probe_points[h >= h.max() - 0.01].mean(axis=0)


def _frame_norms(p: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per frame ``[T]`` the acceleration ``|p[t+1] - 2 p[t] + p[t-1]| fps^2`` (frames 1 .. T-2) and the jerk
    ``|p[t+2] - 3 p[t+1] + 3 p[t] - p[t-1]| fps^3`` (frames 1 .. T-3) of a trajectory ``p [T, 3]``; NaN elsewhere."""
    t_len = len(p)
    acc, jerk = np.full(t_len, np.nan), np.full(t_len, np.nan)
    if t_len >= 3:
        acc[1:-1] = np.linalg.norm(np.diff(p, n=2, axis=0), axis=-1) * fps**2
    if t_len >= 4:
        jerk[1:-2] = np.linalg.norm(np.diff(p, n=3, axis=0), axis=-1) * fps**3
    return acc, jerk


def _window_max(x: np.ndarray, lo: int, hi: int) -> float:
    """The largest finite value of ``x`` over frames ``[lo, hi]`` (NaN when none)."""
    w = x[max(lo, 0) : max(hi + 1, 0)]
    w = w[np.isfinite(w)]
    return float(w.max()) if len(w) else float("nan")


def snapping_metrics(
    positions: np.ndarray,
    labels: np.ndarray,
    kinds: Sequence[str],
    fps: float,
    prefix: str = "",
    names: Sequence[str] | None = None,
    reference: np.ndarray | None = None,
) -> dict[str, Any]:
    """How hard the effectors arrive at and leave their contacts (the "snap" of a contact switched on at full weight):
    accelerations and jerks of contact points ``positions [T, E, 3]`` (the robot's sole / palm centres, or the
    human's ankles and wrists) around the contact intervals ``[a, b)`` of ``labels [T, E]``, per effector kind
    (``kinds [E]``) and pooled. Accelerations are second differences, jerks third (:func:`_frame_norms`).

    For every touch-down (an interval with ``a > 0``):

    * peak acceleration and jerk over the touch-down window ``[a - 6, a + 2]``;
    * the snap ratio: the peak acceleration over ``[a - 2, a + 1]`` against the median over the approach
      ``[a - 8, a - 3]`` (floored at :data:`SNAP_ACC_FLOOR`, 2 m/s^2): a smooth landing decelerates over the
      approach and scores about 1 or less, a contact that pulls the effector onto its anchor in a frame scores
      tens;
    * the swing ratio: the touch-down peak against the median acceleration of the effector's mid-swing (contact-free
      frames more than :data:`SWING_MARGIN` from any boundary; floored the same; left out without mid-swing frames);
    * the peak lead: how many frames before ``a`` the acceleration peaks over ``[a - 8, a + 2]`` (a human heel strike
      peaks one or two frames before the contact frame; a contact row that pulls the effector in over its approach
      peaks earlier, where the snap ratio does not see it);
    * with ``reference [T, E, 3]`` (the human's ankles and wrists): the touch-down peak against the reference's over
      the same window (floored the same), how much harder the effector lands than the human.

    For every lift-off (``b < T``): peak acceleration and jerk over ``[b - 2, b + 6]``.

    Keys (``<k>``: ``foot``, ``hand``, ...; without ``<k>_``: all effectors pooled; each with ``prefix``):
    ``td_<k>_touchdowns``, ``td_<k>_accel_p95_ms2`` / ``_max_ms2``, ``td_<k>_jerk_p95_ms3``,
    ``td_<k>_snap_ratio_p95`` / ``_max``, ``td_<k>_swing_ratio_p95``, ``td_<k>_peak_lead_p50`` (frames),
    ``td_<k>_vs_human_p50`` / ``_p95`` (with ``reference``), ``lo_<k>_liftoffs``,
    ``lo_<k>_accel_p95_ms2``, ``lo_<k>_jerk_p95_ms3``, and ``snap_worst`` (effector, touch-down frame, ratio and
    peak acceleration of the largest snap ratio). Percentiles are over the events of the clip; the counts are there
    (0) for every kind in ``kinds``, the other keys only with events."""
    pos = np.asarray(positions, dtype=np.float64)
    lab = np.asarray(labels, dtype=bool)
    t_len, e_len = lab.shape
    names = list(names) if names is not None else [str(e) for e in range(e_len)]
    stats: dict[str, dict[str, list[float]]] = {k: {} for k in [*dict.fromkeys(str(k) for k in kinds), ""]}
    worst: dict[str, Any] | None = None

    def add(kind: str, key: str, v: float) -> None:
        for k in (kind, ""):
            stats.setdefault(k, {}).setdefault(key, []).append(v)

    ref = None if reference is None else np.asarray(reference, dtype=np.float64)
    for e in range(e_len):
        kind = str(kinds[e])
        acc, jerk = _frame_norms(pos[:, e], fps)
        acc_ref = None if ref is None else _frame_norms(ref[:, e], fps)[0]
        iv = _intervals(lab[:, e])
        bounds = [x for a, b in iv for x in (a, b) if 0 < x < t_len]
        swing = ~lab[:, e] & np.isfinite(acc)
        for x in bounds:
            swing[max(x - SWING_MARGIN, 0) : x + SWING_MARGIN + 1] = False
        swing_med = float(np.median(acc[swing])) if swing.any() else None
        for a, b in iv:
            peak = _window_max(acc, max(a - TD_BEFORE, 1), min(a + TD_AFTER, t_len - 2)) if a > 0 else np.nan
            if np.isfinite(peak):
                add(kind, "td", 1.0)
                add(kind, "td_acc", peak)
                j = _window_max(jerk, max(a - TD_BEFORE, 1), min(a + TD_AFTER, t_len - 3))
                if np.isfinite(j):
                    add(kind, "td_jerk", j)
                near = _window_max(acc, a - SNAP_NEAR[0], a + SNAP_NEAR[1])
                pre = acc[max(a - SNAP_PRE[0], 0) : max(a - SNAP_PRE[1] + 1, 0)]
                pre = pre[np.isfinite(pre)]
                base = max(float(np.median(pre)) if len(pre) else 0.0, SNAP_ACC_FLOOR)
                if np.isfinite(near):
                    ratio = near / base
                    add(kind, "snap", ratio)
                    if worst is None or ratio > worst["snap_ratio"]:
                        worst = {"effector": names[e], "frame": int(a), "snap_ratio": round(ratio, 2),
                                 "accel_ms2": round(near, 1)}  # fmt: skip
                if swing_med is not None:
                    add(kind, "swing", peak / max(swing_med, SNAP_ACC_FLOOR))
                w = acc[max(a - SNAP_PRE[0], 1) : min(a + TD_AFTER, t_len - 2) + 1]
                if np.isfinite(w).any():
                    add(kind, "lead", float(a - (max(a - SNAP_PRE[0], 1) + int(np.nanargmax(w)))))
                if acc_ref is not None:
                    peak_ref = _window_max(acc_ref, max(a - TD_BEFORE, 1), min(a + TD_AFTER, t_len - 2))
                    if np.isfinite(peak_ref):
                        add(kind, "vs_ref", peak / max(peak_ref, SNAP_ACC_FLOOR))
            peak = _window_max(acc, max(b - LO_BEFORE, 1), min(b + LO_AFTER, t_len - 2)) if b < t_len else np.nan
            if np.isfinite(peak):
                add(kind, "lo", 1.0)
                add(kind, "lo_acc", peak)
                j = _window_max(jerk, max(b - LO_BEFORE, 1), min(b + LO_AFTER, t_len - 3))
                if np.isfinite(j):
                    add(kind, "lo_jerk", j)
    out: dict[str, Any] = {}
    order = [k for k in ("foot", "hand") if k in stats] + sorted(k for k in stats if k not in ("foot", "hand", ""))
    for kind in [*order, ""] if e_len else []:
        s, tag = stats[kind], f"{kind}_" if kind else ""

        def put(key: str, src: str, q: float | None, s: dict[str, list[float]] = s) -> None:
            v = np.asarray(s.get(src, []))
            if len(v):
                out[f"{prefix}{key}"] = float(v.max() if q is None else np.percentile(v, q))

        out[f"{prefix}td_{tag}touchdowns"] = int(len(s.get("td", [])))
        put(f"td_{tag}accel_p95_ms2", "td_acc", 95)
        put(f"td_{tag}accel_max_ms2", "td_acc", None)
        put(f"td_{tag}jerk_p95_ms3", "td_jerk", 95)
        put(f"td_{tag}snap_ratio_p95", "snap", 95)
        put(f"td_{tag}snap_ratio_max", "snap", None)
        put(f"td_{tag}swing_ratio_p95", "swing", 95)
        put(f"td_{tag}peak_lead_p50", "lead", 50)
        put(f"td_{tag}vs_human_p50", "vs_ref", 50)
        put(f"td_{tag}vs_human_p95", "vs_ref", 95)
        out[f"{prefix}lo_{tag}liftoffs"] = int(len(s.get("lo", [])))
        put(f"lo_{tag}accel_p95_ms2", "lo_acc", 95)
        put(f"lo_{tag}jerk_p95_ms3", "lo_jerk", 95)
    if worst is not None:
        out[f"{prefix}snap_worst"] = worst
    return out


def _effector_list(result: Any, effectors: Sequence[Any] | None) -> list[Any]:
    if effectors is not None:
        return list(effectors)
    from emr.tasks.parkour.config import load_parkour_config

    cfg = load_parkour_config(result.meta["config"])
    by_name = {e.name: e for e in cfg.effectors}
    return [by_name[n] for n in result.meta.get("effectors", list(by_name))]


def honest_metrics(
    result: Any,
    clip: Any | None = None,
    surface: DenseRobotSurface | None = None,
    effectors: Sequence[Any] | None = None,
    anchors: Sequence[dict[str, Any]] | None = None,
    seg: Any | None = None,
    substeps: int = SUBSTEPS,
    contact_tol: float = CONTACT_TOL,
    human_to_robot: Callable[[np.ndarray], np.ndarray] | None = None,
) -> dict[str, Any]:
    """The honest metrics of a :class:`~emr.tasks.parkour.result.ParkourResult` (see the
    module).

    Args:
        result: the result (``q``, ``fps``, ``terrain``, ``contacts [T, E]``, ``meta``).
        clip: its human clip at the result's frames (``motion``, ``terrain``; e.g. ``prepared["clip"]`` or
            ``clip_from_meta(result.meta["human_meta"]).resample(result.fps)``); only joint positions are read,
            never the dataset's limb rotations. Without it the contact, wrong-face and misfit metrics are left out.
        surface: the robot's :class:`DenseRobotSurface` (default: :func:`robot_surface` of ``result.robot``).
        effectors: the contact effectors, one per column of ``result.contacts`` (``name``, ``kind``, ``human``,
            ``robot``; default: those of the result's config).
        anchors: contact anchors of the solve, when it has them (default ``result.anchors`` or
            ``result.meta["anchors"]``): dicts with ``effector`` (name), ``start`` / ``stop`` (frames, stop
            exclusive), ``patch_id`` (in :func:`segment_terrain` of the result's terrain with its defaults) and
            ``point`` (``[3]``, on that patch). An interval with an anchor uses it instead of the patch vote and
            the human median. The anchors also give the foothold metrics (:func:`foothold_metrics`; left out
            without anchors).
        seg: the segmentation of ``result.terrain`` (default: computed).
        human_to_robot: maps human points ``[..., 3]`` into the result's terrain frame (default: times
            ``meta["terrain_scale"]``, the scaled course).
    """
    from emr.geometry.terrain import audit_human_terrain_misfit, segment_terrain

    q, fps, terrain = np.asarray(result.q, dtype=np.float64), float(result.fps), result.terrain
    t_len = len(q)
    surface = surface if surface is not None else robot_surface(result.robot)
    seg = seg if seg is not None else segment_terrain(terrain)
    kinds = seg.kinds
    poses = surface.pose(q, result.joint_names)
    out: dict[str, Any] = {"frames": int(t_len)}
    # ---- dense mesh, mutual and swept penetration
    pen = mesh_penetration(surface, terrain, poses["geom_pos"], poses["geom_mat"])
    depth = pen["depth"]
    out["pen_mesh_max_mm"] = float(depth.max() * 1e3)
    out["pen_mesh_p99_mm"] = float(np.percentile(depth, 99) * 1e3)
    out["pen_mesh_mean_mm"] = float(depth.mean() * 1e3)
    for lv in PEN_LEVELS_MM:
        out[f"pen_frames_pct_{lv}mm"] = float(100.0 * np.mean(depth > lv * 1e-3))
    edge_pts = np.concatenate([seg.convex_edges, seg.corners]) if len(seg.convex_edges) else np.zeros((0, 3))
    mut = edge_penetration(surface, edge_pts, poses["geom_pos"], poses["geom_mat"])
    out["pen_edge_in_hull_max_mm"] = float(mut["depth"].max() * 1e3)
    out["pen_mutual_max_mm"] = float(max(depth.max(), mut["depth"].max()) * 1e3)
    out["pen_mutual_frames_pct_10mm"] = float(100.0 * np.mean(np.maximum(depth, mut["depth"]) > 0.01))
    sub = interpolate_configurations(q, substeps)
    swept = pen["geom_depth"].copy()
    swept_max = float(depth.max())
    if len(sub):
        sp = surface.pose(sub, result.joint_names)
        pen_s = mesh_penetration(surface, terrain, sp["geom_pos"], sp["geom_mat"])
        swept = np.maximum(swept, pen_s["geom_depth"])
        swept_max = max(swept_max, float(pen_s["depth"].max()))
    out["pen_swept_max_mm"] = swept_max * 1e3
    per_link: dict[str, float] = {}
    for g, link in enumerate(surface.geom_link):
        d = float(max(pen["geom_depth"][g], mut["geom_depth"][g]) * 1e3)
        per_link[link] = max(per_link.get(link, 0.0), d)
    out["per_link_pen_max_mm"] = {k: round(v, 2) for k, v in sorted(per_link.items(), key=lambda kv: -kv[1]) if v > 0}

    def _where(w: tuple[int, int, float]) -> dict[str, Any] | None:
        if w[0] < 0:
            return None
        return {"link": surface.geom_link[w[0]], "frame": int(w[1]), "depth_mm": round(w[2] * 1e3, 2)}

    out["worst"] = {"mesh": _where(pen["worst"]), "edge_in_hull": _where(mut["worst"])}
    # ---- smoothness
    out.update(jitter_metrics(q, fps, joint_names=result.joint_names))
    # ---- effectors
    effs = _effector_list(result, effectors)
    labels = result.contacts if result.contacts is not None else np.zeros((t_len, len(effs)), dtype=bool)
    labels = np.asarray(labels, dtype=bool)[:t_len]
    if anchors is None:
        anchors = getattr(result, "anchors", None) or result.meta.get("anchors")
    if anchors is not None:  # stored patch ids may index another segmentation version: find them again in seg
        anchors = rehome_anchors(anchors, seg)
        moved = [a for a in anchors if "stored_patch_id" in a]
        out["relocated_anchors"] = len(moved)
        out["anchor_relocations"] = [
            f"{a['effector']}[{int(a['start'])},{int(a['stop'])}) {a['stored_patch_id']}->{a['patch_id']}"
            for a in moved
        ]

    def anchor_for(name: str, a: int, b: int) -> dict[str, Any] | None:
        """The given anchor of effector ``name`` that overlaps frames ``[a, b)`` most."""
        best, got = 0, None
        for an in anchors or []:
            if an["effector"] == name:
                o = min(b, int(an["stop"])) - max(a, int(an["start"]))
                if o > best:
                    best, got = o, an
        return got

    scale = float(result.meta.get("terrain_scale", (result.meta.get("clip_params") or {}).get("leg_scale", 1.0)))
    to_robot = human_to_robot if human_to_robot is not None else (lambda x: x * scale)
    motion = None if clip is None else clip.motion
    bpos, bmat = poses["body_pos"], poses["body_mat"]
    sem: dict[str, dict[str, list[np.ndarray]]] = {}
    sole: dict[str, list[np.ndarray]] = {
        k: [] for k in ("tilt", "cov", "gap", "cls", "drift", "yaw", "pelvis_yaw", "angvel")
    }
    root_body = surface.mj.root_id
    per_eff: dict[str, Any] = {}
    snap: dict[str, list[Any]] = {k: [] for k in ("robot", "human", "lab", "kind", "name")}
    for e, eff in enumerate(effs):
        links = [lk for lk in eff.robot if lk in surface.links]
        if not links:
            continue
        geo = surface.effector(eff.name, "stub" if getattr(eff, "surface", "palm") == "stub" else eff.kind, links[0])
        b = geo.body
        n_w = bmat[:, b] @ geo.normal  # outward bearing normal in the world
        lab = labels[:, e]
        frames = np.flatnonzero(lab)
        if eff.kind == "foot":
            rel = np.einsum("tab,tcb->tac", bmat[1:, b], bmat[:-1, b])
            ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0))) * fps
            sole["angvel"].append(ang)
        if not len(frames):
            continue
        # contact point trajectories for the touch-down metrics: the sole / palm centre, the human's ankle / wrist
        snap["robot"].append(bpos[:, b] + bmat[:, b] @ _contact_centre(geo))
        snap["lab"].append(lab)
        snap["kind"].append(eff.kind)
        snap["name"].append(eff.name)
        if motion is not None:
            snap["human"].append(to_robot(np.asarray(motion.positions[:t_len, motion.index(eff.human)], np.float64)))
        # robot side: probe points of the link in the contact frames
        pw = bpos[frames, b][:, None, :] + np.einsum("tab,kb->tka", bmat[frames, b], geo.probe_points)
        phi, grad = _bearing_sdf(terrain, pw, contact_tol, BEARING_BAND)
        kmin = phi.argmin(axis=1)
        ar = np.arange(len(frames))
        phi_min = phi[ar, kmin]
        band = phi <= phi_min[:, None] + BEARING_BAND
        cp = pw - np.where(band, phi, 0.0)[..., None] * grad
        pid_pts = seg.patch_at_xy(cp[..., :2])
        bear_pid = np.array(
            [np.bincount(pid_pts[i][band[i]], minlength=len(seg.patches)).argmax() for i in range(len(frames))]
        )
        bear_cen = (pw * band[..., None]).sum(axis=1) / band.sum(axis=1, keepdims=True)
        face_nz = grad[ar, kmin, 2]
        touch = np.abs(phi_min) <= contact_tol
        info = {"human_contact_frames": int(len(frames)), "robot_touch_pct": float(100.0 * touch.mean())}
        # human side: patch and anchor per contact interval
        if motion is not None:
            j = motion.index(eff.human)
            par = int(motion.parents[j])
            hp = to_robot(np.asarray(motion.positions[:t_len, j], dtype=np.float64))
            up = _unit(to_robot(np.asarray(motion.positions[:t_len, par], dtype=np.float64)) - hp)
            h_phi, h_grad = _sdf_exact(terrain, hp[frames])
            h_cp = hp[frames] - h_phi[:, None] * h_grad
            pos_of = {int(f): i for i, f in enumerate(frames)}
            same = np.zeros(len(frames), dtype=bool)
            near = np.zeros(len(frames), dtype=bool)
            aligned = np.zeros(len(frames), dtype=bool)
            valid = np.zeros(len(frames), dtype=bool)
            on_support = np.zeros(len(frames), dtype=bool)
            on_slope = np.zeros(len(frames), dtype=bool)
            plan_n = np.tile([0.0, 0.0, 1.0], (len(frames), 1))
            tang = np.full(len(frames), np.nan)
            for a, bb in _intervals(lab):
                sl = slice(pos_of[a], pos_of[bb - 1] + 1)
                given = anchor_for(eff.name, a, bb)
                if given is not None:
                    pid = int(given["patch_id"])  # re-homed in seg (rehome_anchors)
                else:
                    pid = seg.vote_patch(h_cp[sl], up[a:bb])[0]
                if not 0 <= pid < len(seg.patches):
                    continue
                patch = seg.patches[pid]
                if given is not None:
                    y_c = patch.project(np.asarray(given["point"], dtype=np.float64))
                else:
                    trim = SETTLE_FRAMES if bb - a > 2 * SETTLE_FRAMES + 1 else 0
                    y_c = np.median(patch.project(h_cp[sl])[trim : (bb - a) - trim], axis=0)
                ref = bpos[a:bb, b] if eff.kind == "foot" else bear_cen[sl]
                tang[sl] = np.linalg.norm(patch.project(ref) - y_c, axis=-1)
                valid[sl] = True
                same[sl] = bear_pid[sl] == pid
                near[sl] = tang[sl] <= ANCHOR_TOL
                # the bearing face on the patch: any of the effector's faces (a stub hand has two)
                faces_w = np.einsum("tab,kb->tka", bmat[a:bb, b], geo.normals)
                aligned[sl] = _angle_deg(-faces_w, patch.normal).min(axis=1) <= NORMAL_TOL_DEG
                on_support[sl] = patch.kind != "wall"
                on_slope[sl] = patch.kind == "slope"
                plan_n[sl] = patch.normal
            ok = valid & touch & same & near & aligned
            # wrong face: touching another patch than the planned one, or a face steeper than WRONG_FACE_NZ while on
            # it - unless the planned patch is a slope (a band of a curved ramp can be 50 - 72 deg) and the touched
            # face is that slope's (normal within SLOPE_FACE_TOL_DEG of it, and no wall: n_z >= WALL_FOOT_NZ)
            face_n = grad[ar, kmin]
            slope_face = on_slope & (face_nz >= WALL_FOOT_NZ) & (_angle_deg(face_n, plan_n) <= SLOPE_FACE_TOL_DEG)
            at = on_support & (phi_min <= contact_tol)
            other = at & ~same
            steep = at & same & (face_nz < WRONG_FACE_NZ) & ~slope_face
            wrong = other | steep
            k = sem.setdefault(
                eff.kind, {x: [] for x in ("ok", "touch", "same", "near", "aligned", "tang", "wrong", "other", "steep")}
            )
            for name, arr in (("ok", ok), ("touch", touch), ("same", same), ("near", near), ("aligned", aligned)):
                k[name].append(arr[valid])
            k["tang"].append(tang[valid])
            k["wrong"].append(wrong[on_support])
            k["other"].append(other[on_support])
            k["steep"].append(steep[on_support])
            info.update(
                semantic_contact_acc_pct=float(100.0 * ok[valid].mean()) if valid.any() else None,
                wrong_face_pct=float(100.0 * wrong[on_support].mean()) if on_support.any() else None,
                anchor_err_p50_mm=_pct(tang[valid], 50, 1e3),
            )
        per_eff[eff.name] = info
        # sole alignment, coverage and stance motion (feet)
        if eff.kind != "foot" or not len(geo.sole_points):
            continue
        for a, bb in _intervals(lab):
            if bb - a < 2 * SETTLE_FRAMES + 1:
                continue
            fr = np.arange(a + SETTLE_FRAMES, bb - SETTLE_FRAMES)
            sw = bpos[fr, b][:, None, :] + np.einsum("tab,kb->tka", bmat[fr, b], geo.sole_points)
            s_phi = _sdf_exact(terrain, sw)[0]
            ids = seg.patch_at_xy(sw[..., :2])
            tilt, cls = np.empty(len(fr)), np.empty(len(fr), dtype="<U5")
            pn = np.empty((len(fr), 3))
            for i in range(len(fr)):
                cnt = np.bincount(ids[i], minlength=len(seg.patches)).astype(np.float64)
                sup = np.where(kinds == "wall", 0.0, cnt)
                top = int(np.argmax(sup if sup.sum() > 0 else cnt))
                p = seg.patches[top]
                pn[i] = p.normal
                tilt[i] = _angle_deg(-n_w[fr[i]], p.normal)
                cls[i] = (
                    "edge"
                    if p.kind == "wall" or cnt[top] < 0.7 * cnt.sum()
                    else "slope"
                    if p.kind == "slope"
                    else "flat"
                )
            sole["tilt"].append(tilt)
            sole["cls"].append(cls)
            sole["cov"].append(np.mean(np.abs(s_phi) <= COVERAGE_TOL, axis=1))
            sole["gap"].append(np.maximum(s_phi.max(axis=1), 0.0))
            cen = sw.mean(axis=1)
            sole["drift"].append(np.linalg.norm(cen - np.median(cen, axis=0), axis=-1))
            nbar = _unit(pn.mean(axis=0))
            f_w = bmat[fr, b] @ geo.forward
            f_p = f_w - (f_w @ nbar)[:, None] * nbar
            ref_dir = _unit(f_p.mean(axis=0))
            yaw = np.degrees(np.arctan2(np.cross(ref_dir, f_p) @ nbar, f_p @ ref_dir))
            sole["yaw"].append(np.abs(yaw))
            # the foot's turn from the pelvis heading about the support patch's normal (frames whose pelvis axis
            # is not within 72 deg of the patch plane are left out: no heading to turn from)
            f_n = f_w - np.sum(f_w * pn, axis=1, keepdims=True) * pn
            h_w = bmat[fr, root_body][:, :, 0]
            h_n = h_w - np.sum(h_w * pn, axis=1, keepdims=True) * pn
            turn = np.degrees(np.arctan2(np.sum(np.cross(h_n, f_n) * pn, axis=1), np.sum(h_n * f_n, axis=1)))
            sole["pelvis_yaw"].append(np.where(np.linalg.norm(h_n, axis=1) > 0.3, np.abs(turn), np.nan))
    for kind, k in sem.items():
        n = int(sum(len(x) for x in k["ok"]))
        out[f"semantic_{kind}_frames"] = n
        if n:
            for name, key in (
                ("ok", "contact_acc"),
                ("touch", "touch"),
                ("same", "patch"),
                ("near", "anchor"),
                ("aligned", "normal"),
            ):
                out[f"semantic_{kind}_{key}_pct"] = float(100.0 * np.concatenate(k[name]).mean())
            out[f"{kind}_anchor_err_p50_mm"] = _pct(np.concatenate(k["tang"]), 50, 1e3)
        w = np.concatenate(k["wrong"])
        out[f"wrong_face_{kind}_frames"] = int(len(w))
        if len(w):
            out[f"wrong_face_{kind}_pct"] = float(100.0 * w.mean())
            out[f"wrong_face_{kind}_other_patch_pct"] = float(100.0 * np.concatenate(k["other"]).mean())
            out[f"wrong_face_{kind}_steep_face_pct"] = float(100.0 * np.concatenate(k["steep"]).mean())
    if sole["tilt"]:
        tilt, cls = np.concatenate(sole["tilt"]), np.concatenate(sole["cls"])
        cov, gap = np.concatenate(sole["cov"]), np.concatenate(sole["gap"])
        p_yaw = np.concatenate(sole["pelvis_yaw"])
        out["stance_frames"] = int(len(tilt))
        for c in ("flat", "slope", "edge"):
            m = cls == c
            out[f"sole_{c}_frames"] = int(m.sum())
            if m.any():
                out[f"sole_tilt_{c}_p50_deg"] = _pct(tilt[m], 50)
                out[f"sole_tilt_{c}_p90_deg"] = _pct(tilt[m], 90)
                out[f"sole_coverage_{c}_pct"] = float(100.0 * cov[m].mean())
            turn = p_yaw[m & np.isfinite(p_yaw)]
            if len(turn):
                out[f"foot_pelvis_yaw_{c}_p90_deg"] = _pct(turn, 90)
                out[f"foot_pelvis_yaw_{c}_max_deg"] = float(turn.max())
        out["sole_gap_p90_mm"] = _pct(gap, 90, 1e3)
        out["stance_drift_p95_mm"] = _pct(np.concatenate(sole["drift"]), 95, 1e3)
        out["stance_yaw_drift_p95_deg"] = _pct(np.concatenate(sole["yaw"]), 95)
    if sole["angvel"] and sum(len(x) for x in sole["angvel"]):
        out["foot_ang_vel_p99_dps"] = _pct(np.concatenate(sole["angvel"]), 99)
    # ---- touch-down and lift-off snapping (robot sole / palm centres; the scaled human's ankles and wrists)
    if snap["robot"]:
        lab_s = np.stack(snap["lab"], axis=1)
        human = np.stack(snap["human"], axis=1) if snap["human"] else None
        out.update(snapping_metrics(np.stack(snap["robot"], axis=1), lab_s, snap["kind"], fps, "", snap["name"], human))
        if human is not None:
            out.update(snapping_metrics(human, lab_s, snap["kind"], fps, "human_", snap["name"]))
    # ---- the planned footholds (the result's own anchors)
    if anchors is not None:
        out.update(foothold_metrics(anchors, seg, {e.name: e.kind for e in effs}))
    # ---- dataset consistency
    if clip is not None and clip.terrain is not None:
        h = (result.meta.get("clip_params") or {}).get("human_ankle_height")
        if h is None:
            from emr.tasks.parkour.contacts import stance_ankle_height

            h = stance_ankle_height(motion, clip.terrain)
        audit = audit_human_terrain_misfit(motion, clip.terrain, float(h))
        out["human_slope_stance_frames"] = int(audit["slope"]["n"])
        out["human_terrain_misfit_slope_p50_mm"] = audit["slope"]["p50_mm"]
        out["human_terrain_misfit_slope_pct_3cm"] = audit["slope"]["pct_deeper_3cm"]
        out["human_terrain_misfit_flagged"] = bool(audit["flagged"])
        out["human_terrain_misfit"] = {c: audit[c] for c in ("floor", "flat_top", "slope", "edge")}
    out["honest_effectors"] = per_eff
    return out


_WEIGHTS = (  # metric prefix -> the per-clip count it is averaged over
    ("semantic_foot_", "semantic_foot_frames"),
    ("semantic_hand_", "semantic_hand_frames"),
    ("semantic_body_", "semantic_body_frames"),
    ("foot_anchor_", "semantic_foot_frames"),
    ("hand_anchor_", "semantic_hand_frames"),
    ("wrong_face_foot_", "wrong_face_foot_frames"),
    ("wrong_face_hand_", "wrong_face_hand_frames"),
    ("sole_tilt_flat_", "sole_flat_frames"),
    ("sole_coverage_flat_", "sole_flat_frames"),
    ("sole_tilt_slope_", "sole_slope_frames"),
    ("sole_coverage_slope_", "sole_slope_frames"),
    ("sole_tilt_edge_", "sole_edge_frames"),
    ("sole_coverage_edge_", "sole_edge_frames"),
    ("sole_gap_", "stance_frames"),
    ("stance_drift_", "stance_frames"),
    ("stance_yaw_", "stance_frames"),
    ("foot_pelvis_yaw_flat_", "sole_flat_frames"),
    ("foot_pelvis_yaw_slope_", "sole_slope_frames"),
    ("foot_pelvis_yaw_edge_", "sole_edge_frames"),
    ("human_terrain_misfit_slope_", "human_slope_stance_frames"),
)


def foothold_metrics(
    anchors: Sequence[dict[str, Any]], seg: Any, kinds: dict[str, str] | None = None
) -> dict[str, Any]:
    """The quality of a result's planned footholds: its own contact anchors (dicts as
    :meth:`~emr.tasks.parkour.anchors.RobotAnchor.to_dict` writes them), which the robot-side
    metrics see only as far as the solver follows them.

    * ``foot_anchors``, ``slope_foot_anchors``: the foot anchors, those on a patch of kind ``slope``;
    * ``slope_foot_turn_max_deg``: the largest heading turn (``turned_deg``, from the limb's plane) of a foot anchor
      on a slope patch: the planner turning a foot towards the fall line (45 - 65 deg reads as a twisted ankle);
      ``slope_foot_turn_over_45deg_anchors`` the number turned more than :data:`SLOPE_TURN_FLAG_DEG` (left out
      without slope foot anchors, or when the anchors carry no turn);
    * ``wall_foot_anchors``: foot anchors on a patch whose normal has ``n_z`` below :data:`WALL_FOOT_NZ` (0.30), a
      steep face no sole bears on (the anchor's own ``normal`` when its patch is not in ``seg``);
    * ``foothold_worst``: the most turned slope anchor and the wall anchors (``<effector>[start,stop)``).

    ``seg``: the segmentation of the result's terrain (:func:`segment_terrain` with its defaults); an anchor whose
    stored ``patch_id`` does not hold its point there (another segmentation version) is found again in it
    (:func:`anchor_patch`). ``kinds``: effector name -> kind (default: a name ending in ``_foot`` is a foot)."""

    def is_foot(name: str) -> bool:
        return kinds[name] == "foot" if kinds and name in kinds else str(name).endswith("_foot")

    def label(a: dict[str, Any]) -> str:
        return f"{a['effector']}[{int(a['start'])},{int(a['stop'])})"

    feet = [a for a in rehome_anchors(anchors, seg) if is_foot(a["effector"])]
    slope, wall = [], []
    for a in feet:
        pid = int(a.get("patch_id", -1))
        patch = seg.patches[pid] if 0 <= pid < len(seg.patches) else None
        nz = float(patch.normal[2]) if patch is not None else float(np.asarray(a.get("normal", (0.0, 0.0, 1.0)))[2])
        if nz < WALL_FOOT_NZ:
            wall.append(a)
        if patch is not None and patch.kind == "slope":
            slope.append(a)
    out: dict[str, Any] = {
        "foot_anchors": len(feet),
        "slope_foot_anchors": len(slope),
        "wall_foot_anchors": len(wall),
    }
    turns = [(abs(float(a["turned_deg"])), a) for a in slope if a.get("turned_deg") is not None]
    worst = None
    if turns:
        t_max, a_max = max(turns, key=lambda ta: ta[0])
        out["slope_foot_turn_max_deg"] = t_max
        out["slope_foot_turn_over_45deg_anchors"] = int(sum(t > SLOPE_TURN_FLAG_DEG for t, _ in turns))
        worst = {"anchor": label(a_max), "turned_deg": t_max, "patch_id": int(a_max["patch_id"])}
    out["foothold_worst"] = {"slope_turn": worst, "wall": [label(a) for a in wall]}
    return out


def tracking_metrics(result: Any, clip: Any, retargeter: Any, stuck: float = STUCK_DIST) -> dict[str, Any]:
    """How closely the robot's body follows the human, which no contact or penetration metric sees (a robot held
    up behind an obstacle can score well on both). The human is the clip at the result's frames, scaled about the
    world origin by ``meta["terrain_scale"]`` (the scaled course): only its joint positions are read.

    * ``root_pos_err_p95_mm`` / ``root_pos_err_max_mm`` / ``root_pos_err_mean_mm``: the distance of the robot's
      pelvis vertex from the human's pelvis joint;
    * ``root_rot_err_p95_deg``: the angle between the robot's pelvis link and the human's pelvis frame (forward,
      left, up from the hips and the spine);
    * ``body_mpjpe_mm``: the mean distance of the robot's 21 body vertices (:mod:`.robot_geom`: pelvis, torso,
      head, shoulders, elbows, wrists, hips, knees, ankles, heels, toes, palms) from the human's
      (:func:`~emr.tasks.parkour.interaction_mesh.human_body_vertices`, without contact
      corrections); the two bodies' proportions differ, so it does not go to zero;
    * ``stuck_frames_pct``: the share of frames whose pelvis is more than ``stuck`` (25 cm) from the human's.

    Continuity, frame to frame (a robot that stands still while the human runs on and then covers the gap in one
    frame can pass every metric above):

    * ``root_step_max_mm``: the largest distance the robot's pelvis moves in one frame, and
      ``root_step_over_200mm_frames`` the number of steps above ``STEP_LIMIT`` (200 mm);
    * ``root_step_ratio_max``: the largest robot step over the human's step in the same frame, the human's floored
      at ``STEP_FLOOR`` (20 mm) so that slow frames do not inflate it;
    * ``root_offset_step_max_mm``: the largest one-frame change of the robot-minus-human pelvis offset (a jump
      shows here even in fast motion);
    * ``frozen_frames``: the number of frames in which the robot's pelvis moves less than ``FROZEN_STEP``
      (0.5 mm) and no joint more than 0.01 deg while the human's pelvis moves more than ``FROZEN_HUMAN``
      (10 mm);
    * ``step_worst``: the frames of the three maxima (a step from frame ``t`` to ``t + 1`` is listed at ``t``).

    The smoothness of the trajectory (:func:`jitter_metrics`) needs no human and is in :func:`honest_metrics`.

    ``retargeter``: a :class:`~emr.tasks.parkour.ParkourRetargeter` of the result's robot
    (its model, body vertices and pelvis link; the result need not be its own)."""
    from scipy.spatial.transform import Rotation

    from emr.tasks.parkour.frames import position_frames
    from emr.tasks.parkour.interaction_mesh import human_body_vertices

    q = np.asarray(result.q, dtype=np.float64)
    t_len = len(q)
    scale = float(result.meta.get("terrain_scale", 1.0))
    motion = clip.motion
    human = human_body_vertices(motion)[:t_len] * scale
    tfs = _fk(retargeter, q)
    body = retargeter.geom.keypoints_world(tfs)
    err = np.linalg.norm(body[:, 0] - human[:, 0], axis=-1)
    pelvis = tfs[:, retargeter.model.link_joint_index(retargeter.config.pelvis_link), :3, :3]
    rel = np.einsum("tji,tjk->tik", position_frames(motion)[0][:t_len], pelvis)
    ang = np.degrees(Rotation.from_matrix(rel).magnitude())
    step = np.linalg.norm(np.diff(body[:, 0], axis=0), axis=-1)
    h_step = np.linalg.norm(np.diff(human[:, 0], axis=0), axis=-1)
    ratio = step / np.maximum(h_step, STEP_FLOOR)
    off_step = np.linalg.norm(np.diff(body[:, 0] - human[:, 0], axis=0), axis=-1)
    still = np.abs(np.diff(q[:, 7:], axis=0)).max(axis=-1, initial=0.0) < np.radians(0.01)
    frozen = (step < FROZEN_STEP) & still & (h_step > FROZEN_HUMAN)
    if t_len < 2:
        step = h_step = ratio = off_step = np.zeros(1)
    return {
        "root_step_max_mm": float(step.max() * 1e3),
        "root_step_over_200mm_frames": int(np.sum(step > STEP_LIMIT)),
        "root_step_ratio_max": float(ratio.max()),
        "root_offset_step_max_mm": float(off_step.max() * 1e3),
        "frozen_frames": int(np.sum(frozen)),
        "step_worst": {
            "root_step": {"frame": int(step.argmax()), "human_mm": round(float(h_step[step.argmax()] * 1e3), 1)},
            "ratio": {"frame": int(ratio.argmax()), "robot_mm": round(float(step[ratio.argmax()] * 1e3), 1)},
            "offset_step": {"frame": int(off_step.argmax())},
        },
        "root_pos_err_mean_mm": float(err.mean() * 1e3),
        "root_pos_err_p95_mm": float(np.percentile(err, 95) * 1e3),
        "root_pos_err_max_mm": float(err.max() * 1e3),
        "root_worst": {"frame": int(err.argmax()), "err_mm": round(float(err.max() * 1e3), 1)},
        "root_rot_err_p95_deg": float(np.percentile(ang, 95)),
        "body_mpjpe_mm": float(np.linalg.norm(body - human, axis=-1).mean() * 1e3),
        "stuck_frames_pct": float(100.0 * np.mean(err > stuck)),
    }


def jitter_metrics(
    q: np.ndarray, fps: float, pelvis: np.ndarray | None = None, joint_names: Sequence[str] | None = None
) -> dict[str, Any]:
    """Smoothness of a trajectory ``q [T, 7 + n]`` at ``fps``, on its joint angles (second differences; frame rate
    matters: the same poses at 30 fps and at 120 fps differ 16-fold):

    * ``accel_rms_rads2``: RMS joint acceleration over all joints and inner frames (rad/s^2);
    * ``ddq_p95_dps2`` / ``ddq_max_dps2``: 95th percentile and maximum over the inner frames of the frame's largest
      joint acceleration (deg/s^2);
    * ``vel_flip_frames_pct``: share of the inner frames in which some joint's velocity changes sign from one frame
      interval to the next with a speed above :data:`FLIP_SPEED` (0.3 rad/s) on both sides: the joint reverses
      within a frame (a buzzing joint; fast natural motion reverses too, at a lower rate);
    * ``root_accel_p95_ms2``: 95th percentile of the root's translational acceleration (``pelvis [T, 3]``, m/s^2;
      the root position of ``q`` when not given);
    * ``jitter_worst``: the frame, joint index (in ``q[:, 7:]``) and, with ``joint_names``, the joint of the largest
      acceleration.

    A trajectory of fewer than three frames (or without joints) scores 0."""
    q = np.asarray(q, dtype=np.float64)
    v = np.diff(q[:, 7:], axis=0) * fps
    a = np.diff(v, axis=0) * fps
    if len(a) == 0 or a.shape[1] == 0:
        return dict.fromkeys(_JITTER_KEYS, 0.0)
    flip = (v[1:] * v[:-1] < 0.0) & (np.minimum(np.abs(v[1:]), np.abs(v[:-1])) > FLIP_SPEED)
    peak = np.abs(a).max(axis=1)
    root = np.asarray(q[:, :3] if pelvis is None else pelvis, dtype=np.float64)
    ra = np.linalg.norm(np.diff(root, n=2, axis=0), axis=-1) * fps * fps
    frame, joint = (int(i) for i in np.unravel_index(int(np.abs(a).argmax()), a.shape))
    worst: dict[str, Any] = {"frame": frame + 1, "joint": joint}
    if joint_names is not None:
        worst["joint_name"] = str(joint_names[joint])
    return {
        "accel_rms_rads2": float(np.sqrt(np.mean(a * a))),
        "ddq_p95_dps2": float(np.degrees(np.percentile(peak, 95))),
        "ddq_max_dps2": float(np.degrees(peak.max())),
        "vel_flip_frames_pct": float(100.0 * np.mean(flip.any(axis=1))),
        "root_accel_p95_ms2": float(np.percentile(ra, 95)),
        "jitter_worst": worst,
    }


_JITTER_KEYS = ("accel_rms_rads2", "ddq_p95_dps2", "ddq_max_dps2", "vel_flip_frames_pct", "root_accel_p95_ms2")


def _weight_key(k: str) -> str:
    """The per-clip count a metric is averaged over: contact and skate metrics over their contact frames, the
    semantic, sole and stance metrics over the frames they cover, the touch-down (lift-off) metrics over their
    touch-downs (lift-offs)."""
    snap = re.match(r"^((?:human_)?)(td|lo)_(?:([a-z]+)_)?", k)
    if snap is not None:
        human, event, kind = snap.groups()
        tag = f"{kind}_" if kind in ("foot", "hand", "body") else ""
        return f"{human}{event}_{tag}{'touchdowns' if event == 'td' else 'liftoffs'}"
    for prefix, key in _WEIGHTS:
        if k.startswith(prefix):
            return key
    for prefix in ("foot_", "hand_", ""):
        if k.startswith(prefix) and k[len(prefix) :].startswith(("contact_", "skate_")):
            return f"{prefix}contact_frames"
    return "frames"


def summarize(rows: Sequence[dict[str, Any]], keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Pooled per-clip metrics: counts (``frames``, ``*_frames``, ``*_anchors``, ``*_touchdowns``, ``*_liftoffs``)
    summed, ``*_max_*`` maxima,
    ``self_min_mm`` minimum, ``solve_fps`` all frames over all solve seconds, ``*_rms_*`` the root of the weighted
    mean square, the rest means weighted by the frames they cover (:func:`_weight_key`; a pooled percentile is the
    weighted mean of the clips' percentiles).
    ``per_link_pen_max_mm`` pools to the maximum per link and ``human_terrain_misfit_flagged`` to
    ``human_terrain_misfit_flagged_clips``; other non-numeric entries are skipped."""
    numeric = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    keys = keys or list(dict.fromkeys(k for r in rows for k, v in r.items() if numeric(v)))
    out: dict[str, Any] = {}
    for k in keys:
        vals = [(float(r[k]), r) for r in rows if numeric(r.get(k))]
        if not vals:
            continue
        v = np.array([a for a, _ in vals])
        if k == "frames" or k.endswith(("_frames", "_anchors", "_touchdowns", "_liftoffs")):
            out[k] = float(v.sum())
        elif "_max_" in k or k.endswith("_max"):
            out[k] = float(v.max())
        elif k == "self_min_mm":
            out[k] = float(v.min())
        elif k == "solve_fps":
            f = np.array([float(r["frames"]) for _, r in vals])
            out[k] = float(f.sum() / (f / np.maximum(v, 1e-12)).sum())
        else:
            w = np.array([float(r.get(_weight_key(k), r["frames"])) for _, r in vals])
            if w.sum() > 0:
                rms = "_rms_" in k
                m = ((v * v if rms else v) * w).sum() / w.sum()
                out[k] = float(np.sqrt(m) if rms else m)
    links: dict[str, float] = {}
    for r in rows:
        for link, d in (r.get("per_link_pen_max_mm") or {}).items():
            links[link] = max(links.get(link, 0.0), float(d))
    if links:
        out["per_link_pen_max_mm"] = dict(sorted(links.items(), key=lambda kv: -kv[1]))
    flags = [r["human_terrain_misfit_flagged"] for r in rows if "human_terrain_misfit_flagged" in r]
    if flags:
        out["human_terrain_misfit_flagged_clips"] = int(sum(bool(f) for f in flags))
    return out


__all__ = [
    "ANCHOR_PATCH_DIST",
    "ANCHOR_PATCH_NORMAL_DEG",
    "ANCHOR_TOL",
    "FLIP_SPEED",
    "CONTACT_TOL",
    "COVERAGE_TOL",
    "MESH_SPACING",
    "NORMAL_TOL_DEG",
    "PEN_TOL",
    "SKATE_TOL",
    "FROZEN_HUMAN",
    "FROZEN_STEP",
    "STEP_FLOOR",
    "STEP_LIMIT",
    "SLOPE_FACE_TOL_DEG",
    "SLOPE_TURN_FLAG_DEG",
    "SNAP_ACC_FLOOR",
    "STUCK_DIST",
    "SUBSTEPS",
    "WALL_FOOT_NZ",
    "WRONG_FACE_NZ",
    "DenseRobotSurface",
    "EffectorGeometry",
    "anchor_patch",
    "edge_penetration",
    "evaluation_points",
    "foothold_metrics",
    "honest_metrics",
    "hull_planes",
    "interpolate_configurations",
    "jitter_metrics",
    "mesh_penetration",
    "parkour_metrics",
    "rehome_anchors",
    "robot_checks",
    "robot_surface",
    "slerp",
    "snapping_metrics",
    "summarize",
    "surface_samples",
    "tracking_metrics",
]
