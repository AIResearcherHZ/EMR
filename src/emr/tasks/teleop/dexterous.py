"""Strictly causal single-frame streaming retargeter for dexterous robot hands."""

from __future__ import annotations

import dataclasses
import gc
import math
import time
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from emr.solvers.jax_setup import configure_jax_env, enable_x64, trim_heap

configure_jax_env()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from emr.geometry.convex_sdf import ConvexHullSDF  # noqa: E402
from emr.human.hand import PAD_NORMAL_RADIUS  # noqa: E402
from emr.human.regions import (  # noqa: E402
    BONES,
    FINGER_KEYPOINTS,
    FINGER_REGIONS,
    FINGERS,
    INDEX_MCP,
    MIDDLE_MCP,
    PINKY_MCP,
    REGION_BOUNDS,
    TIP_KEYPOINTS,
    WRIST,
)
from emr.paths import REPO_ROOT  # noqa: E402
from emr.robots.config import FUSED_SEGMENTS, RobotConfig, resolve_config_path  # noqa: E402
from emr.robots.humanoid import farthest_points  # noqa: E402
from emr.robots.pad_geometry import finger_pairs, load_or_derive_hand_geometry  # noqa: E402
from emr.robots.urdf_xml import URDFKinematics, aa_to_matrix_np  # noqa: E402
from emr.tasks.dexterous.bimanual import (  # noqa: E402
    LEFT_NEGATED_JOINTS,
    ROBOT_LOCAL_MIRROR,
    _segment_distance,
)
from emr.tasks.dexterous.init import FUSED_HINGE, LONG_FINGERS, fused_rest_bends  # noqa: E402
from emr.tasks.dexterous.thumb_map import ThumbAffineMap, default_thumb_map, thumb_joint_indices  # noqa: E402
from emr.tasks.teleop._dexterous_kernel import (  # noqa: E402
    _DIP_IDS,
    _MM,
    _fit_poly_flex_jnp,
    _horner_jnp,
    _kinematic_normals_xp,
    _pulp_from_kp_xp,
    _uvec_xp,
    build_dexterous_kernel,
    quat_wxyz_to_rmat,
    rmat_to_quat_wxyz,
    segment_closest_points,
)
from emr.tasks.teleop.config import SHIPPED_DEXTEROUS_ROBOTS, DexterousTeleopConfig  # noqa: E402
from emr.tasks.teleop.filters import (  # noqa: E402
    FlatLayout,
    SE3KalmanParams,
    make_chunked_scan,
)
from emr.tasks.teleop.types import (  # noqa: E402
    CalibrationData,
    DexterousStepResult,
    HandInputMode,
    HandSide,
    HandTeleopFrame,
    LatencyStats,
    Pose,
)

MIRROR_X = np.diag([-1.0, 1.0, 1.0])
_PALM_FINE_PTS = 16
_MAX_STREAM_DT = 0.1
_SELF_ROWS_ALL = True
_PAIR_INDICES = tuple((i, j) for i in range(5) for j in range(i + 1, 5))
_TIP_IDS = np.asarray(TIP_KEYPOINTS)


def _check_palm(kp: np.ndarray) -> None:
    """Reject keypoints without a palm frame (e.g. a lost track sent as zeros) before any state changes."""
    f = kp[MIDDLE_MCP] - kp[WRIST]
    a = kp[PINKY_MCP] - kp[INDEX_MCP]
    fl = float(np.linalg.norm(f))
    if fl < 0.005 or float(np.linalg.norm(np.cross(f / max(fl, 1e-12), a))) < 0.005:
        raise ValueError("keypoints have no palm frame (wrist, index/middle/pinky knuckles collapsed); frame skipped")


__reexported__ = (
    _fit_poly_flex_jnp,
    _horner_jnp,
    _kinematic_normals_xp,
    _pulp_from_kp_xp,
    _uvec_xp,
    quat_wxyz_to_rmat,
    rmat_to_quat_wxyz,
    segment_closest_points,
)


def teleop_unsupported_reason(robot: str) -> str | None:
    """Why ``robot`` is not shipped for dexterous teleoperation (``None`` when it is).

    Raises ``FileNotFoundError`` for an unknown robot name (so callers such as the CLI can report an
    invalid choice); returns a descriptive reason for non-hand robots, hands without a 21-keypoint
    spec, or offline-only hands outside :data:`SHIPPED_DEXTEROUS_ROBOTS` (e.g. ``wuji_hand2``)."""
    from emr import params
    from emr.robots.config import RobotConfig
    from emr.tasks.teleop.config import HAND_KEYPOINT_SPECS

    entry = params.ROBOTS.get(robot)
    if entry is not None and entry.kind != "hand":
        return (
            f"{robot}: not a dexterous hand (kind={entry.kind!r}); "
            "use scripts/teleop/locomotion.py for humanoids, or choose one of "
            f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    rcfg = RobotConfig.load(robot)
    if rcfg.name not in HAND_KEYPOINT_SPECS:
        return (
            f"{rcfg.name}: no 21-keypoint map is registered for teleop. "
            f"Supported hands: {', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    if rcfg.name not in SHIPPED_DEXTEROUS_ROBOTS:
        return (
            f"{rcfg.name}: offline-only (streaming accuracy and latency have not been measured); "
            f"retarget offline with scripts/retarget/dexterous.py, or teleoperate one of "
            f"{', '.join(SHIPPED_DEXTEROUS_ROBOTS)}."
        )
    return None


class _LiteRobotHand:
    """Zero-torch pure-NumPy robot hand container used only during teleop kernel construction."""

    def __init__(self, robot_name: str) -> None:
        cfg = RobotConfig.load(resolve_config_path(robot_name))
        kin = URDFKinematics.from_urdf(cfg.urdf_path, coupling=cfg.joint_coupling)
        geom = load_or_derive_hand_geometry(cfg, kin)
        self.config, self.kinematics, self.geometry, self.name = cfg, kin, geom, cfg.name
        self.link_names, self.link_index = list(kin.link_names), dict(kin.link_index)
        self.joint_names, self.joint_index = list(kin.joint_names), dict(kin.joint_index)
        self.n_joints, self.dof = len(self.joint_names), 6 + len(self.joint_names)
        self.pad_links = list(geom.pad_links)
        self.pad_index = {link: f for f, link in enumerate(self.pad_links)}
        self.region_pad_index = {
            r: (None if link is None else self.pad_index[link]) for r, link in cfg.semantic_map.items()
        }
        self.abduction_sign = {
            f: float(geom.abduction_sign[i]) for i, f in enumerate(FINGERS) if geom.abduction_sign[i] != 0
        }
        self.finger_pairs = [(FINGERS[a], FINGERS[b]) for a, b in finger_pairs()]
        self.joint_coupling = {
            j.name: (
                (self.joint_index[j.coupling[0]], tuple(j.coupling[1]))
                if j.coupling is not None
                else (
                    (self.joint_index[j.mimic[0]], (float(j.mimic[2]), float(j.mimic[1])))
                    if j.mimic is not None
                    else (self.joint_index[j.name], (0.0, 1.0))
                )
            )
            for j in kin.joints
            if j.type != "fixed"
        }
        self.abduction_joint_index = {
            f: [self.joint_coupling[j][0] for j in c.abduction_joints] for f, c in cfg.fingers.items()
        }
        self.finger_joint_index = {
            f: list(dict.fromkeys(self.joint_coupling[j][0] for j in c.joints)) for f, c in cfg.fingers.items()
        }
        self.capsule_segments = list(geom.capsule_segment)
        self.palm_hull = ConvexHullSDF(geom.palm_hull_points, exact_outside=True)
        if cfg.palm_hull_max_planes:
            self.palm_hull = self.palm_hull.outer_approximation(int(cfg.palm_hull_max_planes))
        self.palm_link_index = self.link_index[cfg.palm_link]
        palm_caps = [
            c
            for c, seg in enumerate(self.capsule_segments)
            if seg in cfg.palm_test_segments and geom.capsule_links[c] not in cfg.palm_test_exclude
        ]
        surface_owner = np.asarray(geom.surface_links)[geom.surface_link]
        test_pts = [geom.surface_points[surface_owner == geom.capsule_links[c]] for c in palm_caps]
        w_tp = max(len(t) for t in test_pts)
        self.palm_test_points_local = np.stack(
            [np.concatenate((t, np.repeat(t[:1], w_tp - len(t), axis=0))) for t in test_pts]
        ).astype(np.float64)
        self.palm_test_link_index = np.asarray([self.link_index[geom.capsule_links[c]] for c in palm_caps], np.int64)

        distal = [cfg.fingers[f].segment_links["distal"] for f in FINGERS]
        self._q_lo_np = kin.lower_np.astype(np.float64)
        self._q_hi_np = kin.upper_np.astype(np.float64)
        self._tip_link_np = np.asarray([self.link_index[l] for l in distal], np.int64)
        self.tip_pad_index = np.asarray([self.pad_index[l] for l in distal], np.int64)
        self.pad_link_index = np.asarray([self.link_index[l] for l in self.pad_links], np.int64)
        self.capsule_link_index = np.asarray([self.link_index[l] for l in geom.capsule_links], np.int64)
        self.capsule_p0 = np.asarray(geom.capsule_p0, np.float64)
        self.capsule_p1 = np.asarray(geom.capsule_p1, np.float64)
        self.capsule_radius = np.asarray(geom.capsule_radius, np.float64)
        self._apex_np = np.asarray(geom.apex, np.float64)
        self._belly_np = np.asarray(geom.belly, np.float64)
        self.long_axis_local = np.asarray(geom.long_axis, np.float64)
        groups = [
            [
                (ci, cj)
                for ci in np.flatnonzero(geom.capsule_finger == a)
                for cj in np.flatnonzero(geom.capsule_finger == b)
            ]
            for a, b in finger_pairs()
        ]
        w_g = max(len(g) for g in groups)
        self.self_pairs = np.asarray(
            [pair for g in groups for pair in g + g[:1] * (w_g - len(g))], np.int64
        ).reshape(-1, 2)
        self.self_pair_id = np.asarray([k_g for k_g in range(len(groups)) for _ in range(w_g)], np.int64)

    def link_poses_np(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, np.float64)
        B = q.shape[0]
        base = np.broadcast_to(np.eye(4, dtype=np.float64), (B, 4, 4)).copy()
        base[:, :3, :3] = aa_to_matrix_np(q[:, 3:6])
        base[:, :3, 3] = q[:, :3]
        return self.kinematics.forward_numpy(q[:, 6:], base_T=base)

    def rest_palm_frame_np(self) -> np.ndarray:
        wrist, idx_m, mid_m, pnk_m = np.asarray(self.geometry.palm_keypoints, np.float64)
        f = (mid_m - wrist) / np.linalg.norm(mid_m - wrist)
        a = pnk_m - idx_m - float(np.dot(pnk_m - idx_m, f)) * f
        a = a / np.linalg.norm(a)
        return np.stack((f, a, np.cross(f, a)), axis=-1)


class DexterousTeleopRetargeter:
    """Strictly causal, object-mesh-free single-frame streaming retargeter for dexterous robot hands.

    ``mano_flat_hand_mean``: the convention of MANO frames (``HandTeleopFrame.mano_pose``): True when the hand
    pose is relative to the flat hand (GRAB, ARCTIC and OakInk2 store theirs so), False (the default, the
    MANO / smplx default) when it is relative to MANO's mean hand pose. A frame in the other convention is
    off by MANO's mean pose (several cm at the fingertips)."""

    config: DexterousTeleopConfig
    calibration: CalibrationData

    def __init__(
        self,
        robot: str | DexterousTeleopConfig = "sharpa_wave",
        config: DexterousTeleopConfig | None = None,
        *,
        side: HandSide = "right",
        bimanual: bool = False,
        input_mode: HandInputMode = "keypoints",
        calibration: CalibrationData | None = None,
        warmup: bool = False,
        mano_flat_hand_mean: bool = False,
        **overrides: Any,
    ) -> None:
        enable_x64()
        if isinstance(robot, DexterousTeleopConfig):
            self.config = cfg = robot.replace(**overrides) if overrides else robot
        elif config is not None:
            self.config = cfg = config.replace(**overrides) if overrides else config
        else:
            self.config = cfg = DexterousTeleopConfig.from_robot(
                robot, side=side, bimanual=bimanual, input_mode=input_mode, **overrides
            )
        rh = _LiteRobotHand(cfg.robot)
        self._mano_flat_hand_mean = bool(mano_flat_hand_mean)
        self._nj = int(rh.n_joints)
        self._nv = 6 + int(rh.n_joints)
        self._nq = 7 + int(rh.n_joints)
        self._num_caps = int(len(rh.capsule_radius))

        p_rest = rh.link_poses_np(np.zeros((1, rh.dof), dtype=np.float64))[0]
        li = rh.link_index
        klinks = cfg.keypoint_map.links
        self._robot_mid_ray_len = float(
            np.sum(
                np.linalg.norm(
                    np.diff(np.stack([p_rest[li[klinks[k]], :3, 3] for k in (0, 9, 10, 11, 12)]), axis=0), axis=-1
                )
            )
        )

        tactile_local = np.zeros((5, 3), dtype=np.float64)
        g = rh.geometry
        for f_i in range(5):
            p_idx = int(rh.tip_pad_index[f_i])
            mask = g.pad_valid[p_idx] & g.pad_palmar[p_idx] & g.pad_tactile[p_idx]
            if not mask.any():
                mask = g.pad_valid[p_idx] & g.pad_tactile[p_idx]
            pts = np.asarray(g.pad_points[p_idx], dtype=np.float64)
            tactile_local[f_i] = pts[mask].mean(axis=0) if mask.any() else rh._apex_np[f_i]
        self._tactile_local = tactile_local
        self._tactile_link = rh._tip_link_np.copy()

        knuckle_rest_r = np.zeros((5, 3), dtype=np.float64)
        finger_len_r = np.zeros(5, dtype=np.float64)
        for f_i, fname in enumerate(FINGERS):
            fspec = rh.config.fingers[fname]
            pts = [p_rest[li[fspec.segment_links[seg]], :3, 3] for seg in fspec.segments]
            pts.append(p_rest[li[fspec.segment_links["distal"]], :3, :3] @ tactile_local[f_i] + pts[-1])
            knuckle_rest_r[f_i], finger_len_r[f_i] = (
                pts[0] - p_rest[0, :3, 3],
                sum(float(np.linalg.norm(b - a)) for a, b in zip(pts[:-1], pts[1:], strict=True)),
            )
        self._knuckle_rest_r = knuckle_rest_r
        self._finger_len_r = finger_len_r

        tp = None if cfg.thumb_map_path is None else Path(cfg.thumb_map_path)
        self._thumb_map = (
            default_thumb_map(rh) if tp is None else ThumbAffineMap.load(tp if tp.is_absolute() else REPO_ROOT / tp)
        )
        self._q_lower = rh._q_lo_np.copy()
        self._q_upper = rh._q_hi_np.copy()
        left_sign = np.ones(self._nj, dtype=np.float64)
        for jname in LEFT_NEGATED_JOINTS.get(cfg.robot, ()):
            left_sign[rh.joint_index[jname]] = -1.0
        self._left_joint_sign = left_sign
        self._robot_local_mirror = ROBOT_LOCAL_MIRROR.get(cfg.robot, np.diag([1.0, -1.0, 1.0])).astype(np.float64)
        self._cap_radii = rh.capsule_radius.copy()

        self._calibration_explicit = calibration is not None
        self.calibration = calibration or CalibrationData(1.0, 1.0, 0.0, hand_scale=1.0)
        self._locked_finger_scale, self._scale_locked = (
            np.full(5, self.calibration.hand_scale, dtype=np.float64),
            bool(calibration is not None and abs(calibration.hand_scale - 1.0) > 1e-9),
        )

        self._mano_adapters: dict[str, Any] = {}
        self._mesh_apex_cache: dict[tuple[int, str], tuple[np.ndarray, np.ndarray]] = {}
        self._compile_s = 0.0
        self._is_compiled = False
        self._compiled_scan = None
        self._bimanual_jit = None
        self._bimanual_scan = None
        self._step_index = 0
        self._latencies_ms: deque[float] = deque(maxlen=4096)
        self._state_vec: dict[HandSide, jax.Array] = {}
        self._recovering_jump: dict[HandSide, int] = {"right": 0, "left": 0}
        self._last_world_caps: dict[HandSide, tuple[np.ndarray, np.ndarray] | None] = {"right": None, "left": None}
        self._last_timestamp: dict[HandSide, float | None] = {"right": None, "left": None}
        self._build_fused_kernel(rh)
        del rh
        self.reset()
        if warmup:
            self.warmup()

    @property
    def compiled_cache_size(self) -> int:
        return int(self._step_jit._cache_size())

    def _build_fused_kernel(self, rh: _LiteRobotHand) -> None:
        kin = rh.kinematics
        cfg = self.config
        num_j_all = len(kin.joints)
        num_links = len(kin.link_names)
        nj = self._nj
        nv = self._nv
        nq = self._nq
        n_caps = self._num_caps
        parents = tuple(kin._parent_list)

        anc_np = np.zeros((num_links, num_j_all), dtype=np.float64)
        c_act_np = np.zeros((num_j_all, nj), dtype=np.float64)
        for k in range(num_j_all):
            anc_np[k + 1] = anc_np[parents[k]]
            anc_np[k + 1, k] = 1.0
            if int(kin._kind_np[k]) != 0:
                c_act_np[k, int(kin._src_np[k])] = float(kin._mult_np[k])

        origin_np = kin._origin_np.copy()
        axis_np = kin._axis_np.copy()
        orig_r_np = np.ascontiguousarray(origin_np[:, :3, :3])
        orig_p_np = np.ascontiguousarray(origin_np[:, :3, 3])
        src_np = kin._src_np.copy()
        mult_np = kin._mult_np.copy()
        off_np = kin._offset_np.copy()
        kind_np = kin._kind_np.copy()
        poly_row_np = np.asarray(kin._poly_rows, dtype=np.int64)
        has_poly = len(poly_row_np) > 0
        if has_poly:
            poly_src_np = kin._poly_src_np.copy()
            raw_pcoef = kin._poly_coef_np.copy()
            nz_cols = np.flatnonzero(np.any(raw_pcoef != 0.0, axis=0))
            p_deg = int(nz_cols[-1]) if len(nz_cols) else 0
            poly_coef_np = np.ascontiguousarray(raw_pcoef[:, : p_deg + 1])
            poly_dcoef_np = (
                np.ascontiguousarray(poly_coef_np[:, 1:] * np.arange(1, p_deg + 1, dtype=np.float64))
                if p_deg >= 1
                else np.zeros((len(poly_row_np), 1), dtype=np.float64)
            )
        else:
            poly_src_np = np.zeros(0, dtype=np.int64)
            poly_coef_np = np.zeros((0, 1), dtype=np.float64)
            poly_dcoef_np = np.zeros((0, 1), dtype=np.float64)

        w_r_np = rh.rest_palm_frame_np().copy()
        q_lo_np = self._q_lower.copy()
        q_hi_np = self._q_upper.copy()
        flex_sign = float(rh.config.flexion_sign)
        # Eq. 5 hinges (MCP, PIP, DIP; FUSED_HINGE: a fused finger's PIP, the chord PIP -> tip) by
        # the theta column they drive, as GeometricInitializer groups them. With every flexion joint
        # actuated, three hinges per finger and distinct columns (SHARPA Wave, Dex5-1) each column
        # copies its hinge; with mimic/coupled followers (Linker Hand, Revo2, RP Hand) it fits the
        # column by least squares under the linear terms and, when any follower is nonlinear, refines
        # with 10 projected 1-D Gauss-Newton iterations (approximating GeometricInitializer._fit_column
        # within <0.01 deg on RP Hand while staying inside [q_lo, q_hi] and guarding den ~ 0).
        fused_np = np.asarray([rh.config.fingers[f].segments == FUSED_SEGMENTS for f in LONG_FINGERS])
        flex_groups: dict[int, list[tuple[int, tuple[float, ...]]]] = {}
        for i, fname in enumerate(LONG_FINGERS):
            for h, jname in enumerate(rh.config.fingers[fname].flexion_joints):
                col, law = rh.joint_coupling[jname]
                flex_groups.setdefault(int(col), []).append(
                    (4 * i + (FUSED_HINGE if fused_np[i] and h == 1 else h), tuple(float(v) for v in law))
                )
        flex_cols_np = np.asarray(sorted(flex_groups), dtype=np.int64)
        flex_w_np = np.zeros((len(flex_cols_np), 4 * len(LONG_FINGERS)))
        flex_b_np = np.zeros(len(flex_cols_np))
        poly_flex_entries: list[tuple[int, int, tuple[float, ...]]] = []
        for c_i, col in enumerate(flex_cols_np):
            hinges = flex_groups[int(col)]
            den = sum((law[1] if len(law) > 1 else 0.0) ** 2 for _, law in hinges)
            if den > 1e-12:
                for idx_h, law in hinges:
                    c0 = law[0] if len(law) > 0 else 0.0
                    c1 = law[1] if len(law) > 1 else 0.0
                    flex_w_np[c_i, idx_h] += c1 / den
                    flex_b_np[c_i] -= c1 * c0 / den
            else:
                flex_b_np[c_i] = 0.5 * (q_lo_np[int(col)] + q_hi_np[int(col)])
            if any(len(law) > 2 and any(v != 0.0 for v in law[2:]) for _, law in hinges):
                for idx_h, law in hinges:
                    poly_flex_entries.append((c_i, idx_h, law))
        has_poly_flex = len(poly_flex_entries) > 0
        if has_poly_flex:
            pf_deg = max(k for _, _, law in poly_flex_entries for k, v in enumerate(law) if v != 0.0)
            pf_col_np = np.asarray([e[0] for e in poly_flex_entries], dtype=np.int64)
            pf_hinge_np = np.asarray([e[1] for e in poly_flex_entries], dtype=np.int64)
            pf_coef_np = np.zeros((len(poly_flex_entries), pf_deg + 1), dtype=np.float64)
            for r_i, (_, _, law) in enumerate(poly_flex_entries):
                n_c = min(len(law), pf_deg + 1)
                pf_coef_np[r_i, :n_c] = law[:n_c]
            pf_dcoef_np = np.ascontiguousarray(pf_coef_np[:, 1:] * np.arange(1, pf_deg + 1, dtype=np.float64))
        else:
            pf_col_np = np.zeros(0, dtype=np.int64)
            pf_hinge_np = np.zeros(0, dtype=np.int64)
            pf_coef_np = np.zeros((0, 1), dtype=np.float64)
            pf_dcoef_np = np.zeros((0, 1), dtype=np.float64)
        fused_bend_np = fused_rest_bends(rh, "decomposed") if fused_np.any() else np.zeros((len(LONG_FINGERS), 2))
        abd_fingers = [f for f in LONG_FINGERS if rh.abduction_joint_index[f]]  # no Eq. 6 term without one
        abd_idx_np = np.asarray([rh.abduction_joint_index[f][0] for f in abd_fingers], dtype=np.int64)
        abd_sign_np = np.asarray([rh.abduction_sign[f] for f in abd_fingers], dtype=np.float64)
        thumb_idx_np = thumb_joint_indices(rh)
        thumb_a_np = self._thumb_map.A.copy()
        thumb_b_np = self._thumb_map.b.copy()
        pinky_cmc_idx = rh.joint_index.get("right_pinky_CMC", -1)

        tac_link_np = self._tactile_link.copy()
        tac_loc_np = self._tactile_local.copy()
        belly_loc_np = rh._belly_np.copy()
        knuckle_rest_np = self._knuckle_rest_r.copy()
        finger_len_r_np = self._finger_len_r.copy()
        pad_link_all = rh.pad_link_index
        long_axis_all = rh.long_axis_local
        style_link_np = np.zeros(len(FINGER_REGIONS), dtype=np.int64)
        style_axis_np = np.zeros((len(FINGER_REGIONS), 3))
        style_valid_np = np.zeros(len(FINGER_REGIONS))
        for r_i, r_name in enumerate(FINGER_REGIONS):
            p_i = rh.region_pad_index.get(r_name)
            if p_i is not None:
                style_link_np[r_i], style_axis_np[r_i], style_valid_np[r_i] = (
                    int(pad_link_all[p_i]),
                    long_axis_all[p_i],
                    1.0,
                )

        cap_link_np = rh.capsule_link_index.copy()
        cap_p0_np = rh.capsule_p0.copy()
        cap_p1_np = rh.capsule_p1.copy()
        cap_r_np = self._cap_radii.copy()
        self_pairs_np = rh.self_pairs.copy()
        self_pid_np = rh.self_pair_id.copy()
        n_finger_pairs = len(rh.finger_pairs)
        cap_segs = rh.capsule_segments
        self_rows_all = bool(_SELF_ROWS_ALL)
        recess_pair_np = np.asarray(
            [
                1.0
                if (cap_segs[a] == "distal" and cap_segs[b] == "distal")
                else (0.75 if {cap_segs[a], cap_segs[b]} == {"distal", "middle"} else 0.0)
                for a, b in self_pairs_np
            ],
            dtype=np.float64,
        )

        palm_link_idx = int(rh.palm_link_index)
        palm_eq_np = np.asarray(rh.palm_hull.equations, dtype=np.float64).copy()
        palm_test_link_np = rh.palm_test_link_index.copy()
        raw_palm_pts = rh.palm_test_points_local
        n_palm_rows = len(palm_test_link_np)
        n_fine = min(_PALM_FINE_PTS, raw_palm_pts.shape[1])
        sub_palm_pts = np.zeros((n_palm_rows, n_fine, 3), dtype=np.float64)
        for r_i in range(n_palm_rows):
            uniq = np.unique(np.round(raw_palm_pts[r_i], 6), axis=0)
            idx_fp = farthest_points(uniq, n_fine)
            sub_palm_pts[r_i] = uniq[
                np.pad(idx_fp, (0, n_fine - len(idx_fp)), mode="edge") if len(idx_fp) < n_fine else idx_fp
            ]

        bones_a_np = np.asarray([b[0] for b in BONES], dtype=np.int64)
        bones_b_np = np.asarray([b[1] for b in BONES], dtype=np.int64)
        reg_a_np = np.asarray([REGION_BOUNDS[r][0] for r in range(len(FINGER_REGIONS))], dtype=np.int64)
        reg_b_np = np.asarray([REGION_BOUNDS[r][1] for r in range(len(FINGER_REGIONS))], dtype=np.int64)
        pair_i_np = np.asarray([p[0] for p in _PAIR_INDICES], dtype=np.int64)
        pair_j_np = np.asarray([p[1] for p in _PAIR_INDICES], dtype=np.int64)
        pair_prio_np = np.asarray([1.0 if p[0] == 0 else (0.35 if p[1] - p[0] == 1 else 0.15) for p in _PAIR_INDICES])
        mirror_x_np = MIRROR_X.astype(np.float64)
        robot_mirror_np = self._robot_local_mirror.copy()
        left_sign_np = self._left_joint_sign.copy()

        n_hh_rows = 2 * n_caps
        self._n_ineq = n_ineq_2h = n_palm_rows + n_hh_rows + 2 * nv
        kf: SE3KalmanParams | None = cfg.input_kalman
        has_kp_gate = cfg.input_kp_gate_m is not None
        dz = cfg.input_kp_deadzone_m
        dz_cm = None if dz is None else (100.0 * dz[0], 100.0 * dz[1])
        dz_mm = None if dz is None else (_MM * dz[0], _MM * dz[1])

        lay = FlatLayout(
            {
                "x": nq,
                "x_prev": nq,
                "dt_prev": 1,
                "hist_n": 1,
                "q_init_prev": nv,
                "ws_x": nv,
                "ws_z": n_ineq_2h,
                "f_scale": 5,
                "frame_idx": 1,
                "rec_cnt": 1,
                "prev_raw_w": 3,
                "prev_raw_palm": 9,
                "has_prev_raw": 1,
                "prev_tw": 3,
                "lim_t": 3,
                "lim_vt": 3,
                "lim_th": nj,
                "lim_vth": nj,
                "lim_init": 1,
                "prev_wq": 4,
                "omega_out": 3,
                "wq_init": 1,
                "filt_init": 1,
            },
            {"pg_x": 63, "pg_raw": 63, "pg_v": 63, "pg_h": 21, "pg_init": 1} if has_kp_gate else {},
            {**FlatLayout.euro_slots("wf", 1), **FlatLayout.euro_slots("rf", 21), **FlatLayout.so3_euro_slots("qf", 1)}
            if kf is None
            else {
                **FlatLayout.cv_kf_slots("wk", 1),
                **FlatLayout.cv_kf_slots("rk", 21),
                **FlatLayout.so3_kf_slots("qk", 1),
            },
        )
        self._layout = lay
        self._state_idx = lay.idx
        self._state_dim = lay.dim
        self._raw_dim = 93 + 6 * n_caps + 12
        self._raw_buf, self._raw_buf_l = (
            np.zeros(self._raw_dim, dtype=np.float64),
            np.zeros(self._raw_dim, dtype=np.float64),
        )
        sl = lay.sl
        put = lay.put

        w_tip0 = float(cfg.tip_pos_weight)
        w_pinch0 = float(cfg.pinch_weight)
        d_act = float(cfg.pinch_activate_m)
        d_inner = min(0.015, 0.5 * d_act)
        # capped by the task config's finger-finger margin: a clearance wider than the hand's fingers stand apart
        # at rest keeps the self rows active on every frame, and the solve then flips between finger pairs
        m_self_mm = min(float(cfg.self_clearance_mm), float(cfg.task_config.objective.self_margin_mm))
        w_bone0 = float(cfg.bone_dir_weight)
        w_pad0 = float(cfg.pad_normal_weight)
        w_init0 = float(cfg.init_prior_weight)
        w_wpos = float(cfg.wrist_pos_weight)
        w_wrot = float(cfg.wrist_rot_weight)
        w_self0 = float(cfg.self_collision_weight)
        w_hh0 = float(cfg.bimanual_collision_weight)
        m_hh_mm = float(cfg.bimanual_clearance_mm)
        qp_tol = float(cfg.qp_tol)
        k_steady_cfg = int(cfg.sqp_iters)
        k_first_cfg = int(cfg.first_frame_iters)
        diag_nv = np.arange(nv)
        g_box_nv = np.vstack([np.eye(nv), -np.eye(nv)])
        pen_1h_np = np.concatenate([np.full(n_palm_rows, 1e7), np.full(2 * nv, 1e9)])
        pen_2h_np = np.concatenate([np.full(n_palm_rows + n_hh_rows, 1e7), np.full(2 * nv, 1e9)])

        spec = SimpleNamespace(
            cfg=cfg,
            lay=lay,
            sl=sl,
            put=put,
            kf=kf,
            has_kp_gate=has_kp_gate,
            dz_cm=dz_cm,
            dz_mm=dz_mm,
            num_links=num_links,
            nj=nj,
            nv=nv,
            n_caps=n_caps,
            raw_dim=self._raw_dim,
            parents=parents,
            anc_np=anc_np,
            c_act_np=c_act_np,
            orig_r_np=orig_r_np,
            orig_p_np=orig_p_np,
            axis_np=axis_np,
            src_np=src_np,
            mult_np=mult_np,
            off_np=off_np,
            kind_np=kind_np,
            has_poly=has_poly,
            poly_row_np=poly_row_np,
            poly_src_np=poly_src_np,
            poly_coef_np=poly_coef_np,
            poly_dcoef_np=poly_dcoef_np,
            w_r_np=w_r_np,
            q_lo_np=q_lo_np,
            q_hi_np=q_hi_np,
            flex_sign=flex_sign,
            fused_np=fused_np,
            fused_bend_np=fused_bend_np,
            flex_cols_np=flex_cols_np,
            flex_w_np=flex_w_np,
            flex_b_np=flex_b_np,
            has_poly_flex=has_poly_flex,
            pf_col_np=pf_col_np,
            pf_hinge_np=pf_hinge_np,
            pf_coef_np=pf_coef_np,
            pf_dcoef_np=pf_dcoef_np,
            abd_fingers=abd_fingers,
            abd_idx_np=abd_idx_np,
            abd_sign_np=abd_sign_np,
            thumb_idx_np=thumb_idx_np,
            thumb_a_np=thumb_a_np,
            thumb_b_np=thumb_b_np,
            pinky_cmc_idx=pinky_cmc_idx,
            tac_link_np=tac_link_np,
            tac_loc_np=tac_loc_np,
            belly_loc_np=belly_loc_np,
            knuckle_rest_np=knuckle_rest_np,
            finger_len_r_np=finger_len_r_np,
            style_link_np=style_link_np,
            style_axis_np=style_axis_np,
            style_valid_np=style_valid_np,
            cap_link_np=cap_link_np,
            cap_p0_np=cap_p0_np,
            cap_p1_np=cap_p1_np,
            cap_r_np=cap_r_np,
            self_pairs_np=self_pairs_np,
            self_pid_np=self_pid_np,
            n_finger_pairs=n_finger_pairs,
            self_rows_all=self_rows_all,
            recess_pair_np=recess_pair_np,
            palm_link_idx=palm_link_idx,
            palm_eq_np=palm_eq_np,
            palm_test_link_np=palm_test_link_np,
            sub_palm_pts=sub_palm_pts,
            n_palm_rows=n_palm_rows,
            n_hh_rows=n_hh_rows,
            n_ineq_2h=n_ineq_2h,
            bones_a_np=bones_a_np,
            bones_b_np=bones_b_np,
            reg_a_np=reg_a_np,
            reg_b_np=reg_b_np,
            pair_i_np=pair_i_np,
            pair_j_np=pair_j_np,
            pair_prio_np=pair_prio_np,
            mirror_x_np=mirror_x_np,
            robot_mirror_np=robot_mirror_np,
            left_sign_np=left_sign_np,
            w_tip0=w_tip0,
            w_pinch0=w_pinch0,
            d_act=d_act,
            d_inner=d_inner,
            m_self_mm=m_self_mm,
            w_bone0=w_bone0,
            w_pad0=w_pad0,
            w_init0=w_init0,
            w_wpos=w_wpos,
            w_wrot=w_wrot,
            w_self0=w_self0,
            w_hh0=w_hh0,
            m_hh_mm=m_hh_mm,
            qp_tol=qp_tol,
            k_steady_cfg=k_steady_cfg,
            k_first_cfg=k_first_cfg,
            diag_nv=diag_nv,
            g_box_nv=g_box_nv,
            pen_1h_np=pen_1h_np,
            pen_2h_np=pen_2h_np,
        )
        (
            self._fk_and_jac,
            self._step_body,
            self._step_jit,
            self._bimanual_body,
            self._bimanual_scan_step,
        ) = build_dexterous_kernel(spec)

    def _make_initial_state_vec(self) -> jax.Array:
        sv = np.zeros(self._state_dim, dtype=np.float64)
        x0 = np.zeros(self._nq, dtype=np.float64)
        x0[3], x0[7:] = 1.0, np.clip(0.0, self._q_lower, self._q_upper)
        sv[slice(*self._state_idx["x"])] = sv[slice(*self._state_idx["x_prev"])] = x0
        sv[self._state_idx["q_init_prev"][0] + 6 : self._state_idx["q_init_prev"][1]] = x0[7:]
        (
            sv[slice(*self._state_idx["f_scale"])],
            sv[self._state_idx["dt_prev"][0]],
            sv[slice(*self._state_idx["prev_raw_palm"])],
        ) = self._locked_finger_scale, 1.0 / self.config.fps, np.eye(3).reshape(-1)
        for qk in ("prev_wq", "qf_qf", "qf_qr", "qf_qo", "qk_q", "qk_lr", "qk_qo"):
            if qk in self._state_idx:
                sv[self._state_idx[qk][0]] = 1.0
        return jnp.asarray(sv)

    def reset(self, side: HandSide | None = None) -> None:
        if side is None:
            for s in ("right", "left"):
                self.reset(s)
            self._latencies_ms.clear()
            self._step_index = 0
            return
        if side not in ("right", "left"):
            raise ValueError(f"side must be 'right', 'left', or None, got {side!r}")
        self._state_vec[side], self._recovering_jump[side], self._last_world_caps[side], self._last_timestamp[side] = (
            self._make_initial_state_vec(),
            0,
            None,
            None,
        )

    def calibrate(self, frame: HandTeleopFrame | Sequence[HandTeleopFrame]) -> CalibrationData:
        frames = [frame] if isinstance(frame, HandTeleopFrame) else list(frame)
        if not frames:
            raise ValueError("calibrate requires at least one HandTeleopFrame")
        mid_scales = []
        per_f = []
        ids = np.asarray([FINGER_KEYPOINTS[f] for f in FINGERS])
        for fr in frames:
            kp, _, _ = self._extract_raw_hand(fr, fr.side)
            mid_scales.append(
                float(
                    np.clip(
                        self._robot_mid_ray_len
                        / max(float(np.sum(np.linalg.norm(np.diff(kp[[0, 9, 10, 11, 12]], axis=0), axis=-1))), 1e-6),
                        0.65,
                        1.45,
                    )
                )
            )
            per_f.append(
                np.clip(
                    self._finger_len_r
                    / np.maximum(np.linalg.norm(np.diff(kp[ids], axis=1), axis=-1).sum(axis=1), 1e-6),
                    0.75,
                    1.65,
                )
            )
        self.calibration = dataclasses.replace(self.calibration, hand_scale=float(np.mean(mid_scales)))
        self._locked_finger_scale = np.mean(per_f, axis=0).astype(np.float64)
        self._scale_locked = True
        af, bf = self._state_idx["f_scale"]
        for s in ("right", "left"):
            self._state_vec[s] = self._state_vec[s].at[af:bf].set(jnp.asarray(self._locked_finger_scale))
        return self.calibration

    def _pack_raw(
        self,
        raw: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        side: HandSide,
        dt: float,
        reset: bool,
        oh_caps: tuple[np.ndarray, np.ndarray] | None,
        buf: np.ndarray,
    ) -> None:
        kp_r, pulp_r, nrm_r = raw
        buf[:63], buf[63:78], buf[78:93] = (
            kp_r.reshape(63),
            (0.0 if pulp_r is None else pulp_r.reshape(15)),
            (0.0 if nrm_r is None else nrm_r.reshape(15)),
        )
        nc3 = 3 * self._num_caps
        oh_end = 93 + 6 * self._num_caps
        if oh_caps is not None:
            buf[93 : 93 + nc3], buf[93 + nc3 : oh_end] = oh_caps[0].reshape(nc3), oh_caps[1].reshape(nc3)
        else:
            buf[93:oh_end] = 0.0
        buf[oh_end : oh_end + 7], buf[oh_end + 7 : oh_end + 12] = (
            [
                dt,
                float(side == "left"),
                float(reset),
                float(pulp_r is not None),
                float(nrm_r is not None),
                float(oh_caps is not None),
                float(self._scale_locked),
            ],
            self._locked_finger_scale,
        )

    def warmup(self) -> float:
        if self._is_compiled:
            return self._compile_s
        dummy_kp = np.zeros((21, 3))
        dummy = np.zeros(self._raw_dim)
        for f_i in range(5):
            for s_i in range(4):
                dummy_kp[1 + 4 * f_i + s_i] = [0.06 + 0.025 * (s_i + 1), 0.04 - 0.02 * f_i, 0.0]
        self._pack_raw((dummy_kp, None, None), "right", 1.0 / self.config.fps, True, None, dummy)
        t0 = time.perf_counter()
        jax.block_until_ready(self._step_jit(self._make_initial_state_vec(), dummy)[1])
        if self._compile_s == 0.0:
            self._compile_s = float(time.perf_counter() - t0)
        self._is_compiled = True
        gc.collect()
        trim_heap()
        return self._compile_s

    def latency_stats(self) -> LatencyStats:
        return LatencyStats.from_samples_ms(self._latencies_ms, compile_s=self._compile_s)

    def _get_mano_adapter(self, side: HandSide) -> Any:
        if side in self._mano_adapters:
            return self._mano_adapters[side]
        from emr.human.mano import ManoAdapter, resolve_mano_path

        try:
            right_path = resolve_mano_path(None)
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"{exc} See docs/ASSETS.md for MANO model installation instructions.") from exc
        if side == "right":
            self._mano_adapters[side] = (
                "direct",
                ManoAdapter(model_dir=right_path, flat_hand_mean=self._mano_flat_hand_mean),
            )
            return self._mano_adapters[side]
        left_candidates = (right_path.with_name("MANO_LEFT.pkl"), right_path.with_name("MANO_LEFT.npz"))
        left_path = next((c for c in left_candidates if c.is_file()), None)
        if left_path is not None:
            from emr.human.mano import load_mano_numpy

            self._mano_adapters[side] = (
                "direct",
                ManoAdapter(
                    model=load_mano_numpy(left_path, flat_hand_mean=self._mano_flat_hand_mean),
                ),
            )
            return self._mano_adapters[side]
        raise FileNotFoundError(
            f"MANO left hand model MANO_LEFT.pkl not found next to {right_path}. See docs/ASSETS.md for MANO setup."
        )

    def _extract_mesh_pulp_and_normals(
        self, kp: np.ndarray, verts: np.ndarray, v_nrm: np.ndarray | None, side: HandSide
    ) -> tuple[np.ndarray, np.ndarray | None]:
        kp_c, verts_c = (kp @ MIRROR_X, verts @ MIRROR_X) if side == "left" else (kp, verts)
        if len(verts_c) == 5:
            return verts.copy(), (None if v_nrm is None else _uvec_xp(v_nrm, np))
        mapping = self._mesh_apex_cache.get((len(verts_c), side))
        if mapping is None:
            kin_nrm = _kinematic_normals_xp(kp_c, np)
            apex_ids = np.zeros(5, dtype=np.int64)
            weights = np.zeros((5, len(verts_c)), dtype=np.float64)
            a_pts = kp_c[_DIP_IDS]
            seg_vecs = kp_c[_TIP_IDS] - kp_c[_DIP_IDS]
            seg_lens = np.maximum(np.linalg.norm(seg_vecs, axis=-1), 1e-9)
            seg_axes = seg_vecs / seg_lens[:, None]
            rel = verts_c[None, :, :] - a_pts[:, None, :]
            all_s = np.einsum("fvi,fi->fv", rel, seg_axes)
            all_rad = rel - np.clip(all_s, 0.0, seg_lens[:, None])[:, :, None] * seg_axes[:, None, :]
            all_dist = np.linalg.norm(all_rad, axis=-1)
            nearest = np.argmin(all_dist, axis=0)
            for f_i in range(5):
                li_f = seg_lens[f_i]
                pcos = (all_rad[f_i] @ kin_nrm[f_i]) / np.maximum(all_dist[f_i], 1e-12)
                cand = (
                    (nearest == f_i)
                    & (all_s[f_i] >= 0.30 * li_f)
                    & (all_s[f_i] <= 1.05 * li_f)
                    & (all_dist[f_i] <= 0.85 * li_f)
                    & (pcos > 0.2)
                )
                ids = np.flatnonzero(cand if np.any(cand) else (nearest == f_i))
                heights = verts_c[ids] @ kin_nrm[f_i]
                plat = ids[heights >= heights.max() - 0.001]
                apex_ids[f_i] = apex_v = int(
                    plat[np.argmin(np.linalg.norm(verts_c[plat] - verts_c[plat].mean(axis=0), axis=1))]
                )
                weights[f_i, ids[np.linalg.norm(verts_c[ids] - verts_c[apex_v], axis=-1) <= PAD_NORMAL_RADIUS]] = 1.0
                weights[f_i, apex_v] = 1.0
            mapping = self._mesh_apex_cache[(len(verts_c), side)] = (apex_ids, weights)
        return verts[mapping[0]].copy(), (None if v_nrm is None else _uvec_xp(mapping[1] @ v_nrm, np))

    def _extract_raw_hand(
        self, frame: HandTeleopFrame, side: HandSide
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Keypoints plus mesh pad centres / normals when the frame has a mesh. Changes no state."""
        if frame.keypoints is not None:
            _check_palm(frame.keypoints)
            return (
                (
                    frame.keypoints,
                    *self._extract_mesh_pulp_and_normals(frame.keypoints, frame.vertices, frame.vertex_normals, side),
                )
                if frame.vertices is not None
                else (frame.keypoints, None, None)
            )
        assert frame.mano_pose is not None
        mp = frame.mano_pose
        go, hp = (
            (np.zeros((1, 3)), mp.reshape(1, 45)) if mp.size == 45 else (mp[:3].reshape(1, 3), mp[3:48].reshape(1, 45))
        )
        tr = (
            (mp[48:51].reshape(1, 3) if mp.size == 51 else np.zeros((1, 3)))
            if frame.mano_trans is None
            else frame.mano_trans.reshape(1, 3)
        )
        _, adapter = self._get_mano_adapter(side)
        verts_seq, kp_seq = adapter.forward(go, hp, frame.mano_betas, tr)
        from emr.human.hand import compute_vertex_normals

        _check_palm(kp_seq[0])
        return kp_seq[0], *self._extract_mesh_pulp_and_normals(
            kp_seq[0], verts_seq[0], compute_vertex_normals(verts_seq, adapter.faces)[0], side
        )

    def _unpack_out(
        self, out_np: np.ndarray, side: HandSide
    ) -> tuple[np.ndarray, Pose, np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
        nv = self._nv
        nc = self._num_caps
        o_c0 = nv + 19
        o_c1 = nv + 19 + 3 * nc
        o_end = nv + 19 + 6 * nc
        q_cmd = out_np[:nv].copy()
        quat_cmd = out_np[nv : nv + 4].copy()
        tips_w = out_np[nv + 4 : o_c0].reshape(5, 3).copy()
        cp0_w = out_np[o_c0:o_c1].reshape(nc, 3).copy()
        cp1_w = out_np[o_c1:o_end].reshape(nc, 3).copy()
        f_sc = out_np[o_end : o_end + 5]
        self._recovering_jump[side] = int(round(float(out_np[o_end + 7])))
        if not self._scale_locked and not self._calibration_explicit:
            self.calibration = dataclasses.replace(
                self.calibration, hand_scale=float(np.clip(np.mean(f_sc), 0.65, 1.45))
            )
        self._last_world_caps[side] = (cp0_w, cp1_w)
        return (
            q_cmd,
            Pose._fast(q_cmd[:3], quat_cmd),
            tips_w,
            float(out_np[o_end + 5]),
            float(out_np[o_end + 6]),
            (cp0_w, cp1_w),
        )

    def _solve_one_hand(
        self,
        raw: tuple[np.ndarray, np.ndarray | None, np.ndarray | None],
        side: HandSide,
        dt: float,
        reset: bool,
        oh_caps: tuple[np.ndarray, np.ndarray] | None,
    ) -> tuple[np.ndarray, Pose, np.ndarray, float, float, tuple[np.ndarray, np.ndarray]]:
        if reset:
            self.reset(side)
        self._pack_raw(raw, side, dt, reset, oh_caps, self._raw_buf)
        self._state_vec[side], flat_out = self._step_jit(self._state_vec[side], self._raw_buf)
        return self._unpack_out(np.asarray(flat_out), side)

    def _step_dt(self, frame: HandTeleopFrame, dt: float | None) -> float:
        """``dt`` if given, else the gap to this hand's previous frame timestamp, else ``1 / fps``.

        A gap longer than ``_MAX_STREAM_DT`` (a dropout) counts as that long, so the speed caps
        still bound the first command after it.
        """
        prev = self._last_timestamp[frame.side]
        val = float(
            min(frame.timestamp - prev, _MAX_STREAM_DT)
            if (dt is None and frame.timestamp is not None and prev is not None and frame.timestamp > prev)
            else ((1.0 / self.config.fps) if dt is None else dt)
        )
        if val <= 0.0 or not math.isfinite(val):
            raise ValueError(f"dt must be finite and > 0, got {dt}")
        return val

    def _record_ts(self, side: HandSide, frame: HandTeleopFrame) -> None:
        prev = self._last_timestamp[side]
        if frame.timestamp is not None and (prev is None or float(frame.timestamp) > prev):
            self._last_timestamp[side] = float(frame.timestamp)

    def _result(
        self,
        out: tuple[np.ndarray, Pose, np.ndarray, float, float, Any],
        side: HandSide,
        elapsed_ms: float,
        **extra: Any,
    ) -> DexterousStepResult:
        q_cmd, wrist_pose, tips_w, tip_err, pinch_err, _ = out
        self._latencies_ms.append(elapsed_ms)
        self._step_index += 1
        fields: dict[str, Any] = {
            "q": q_cmd,
            "wrist_pose": wrist_pose,
            "joint_pos": q_cmd[6:].copy(),
            "fingertip_pos": tips_w,
            "tip_pos_error_m": tip_err,
            "pinch_error_m": pinch_err,
            "latency_ms": elapsed_ms,
            "side": side,
            "step_index": self._step_index - 1,
            **extra,
        }
        return DexterousStepResult(**fields)

    def step(
        self,
        frame: HandTeleopFrame | Mapping[HandSide, HandTeleopFrame],
        dt: float | None = None,
        *,
        reset: bool = False,
    ) -> DexterousStepResult:
        """Retarget one frame of one hand (the hand ``frame.side`` names), or of both from a mapping.

        Raises ``ValueError`` for keypoints without a palm frame; the retargeter state is then
        unchanged, so a caller can skip the frame and go on.
        """
        if isinstance(frame, Mapping):
            if "right" in frame and "left" in frame:
                return self.step_bimanual(frame["right"], frame["left"], dt=dt, reset=reset)
            if "right" in frame or "left" in frame:
                return self.step(frame["right"] if "right" in frame else frame["left"], dt=dt, reset=reset)
            raise ValueError("bimanual frame mapping must contain 'right' and/or 'left'")
        if not self._is_compiled:
            self.warmup()
        side = frame.side
        step_dt = self._step_dt(frame, dt)
        t0 = time.perf_counter()
        out = self._solve_one_hand(self._extract_raw_hand(frame, side), side, step_dt, reset, oh_caps=None)
        self._record_ts(side, frame)
        return self._result(out, side, (time.perf_counter() - t0) * 1000.0)

    def step_bimanual(
        self, right_frame: HandTeleopFrame, left_frame: HandTeleopFrame, dt: float | None = None, *, reset: bool = False
    ) -> DexterousStepResult:
        """Retarget both hands; the right hand avoids the left's previous capsules, the left the right's new ones."""
        if right_frame.side != "right" or left_frame.side != "left":
            raise ValueError("step_bimanual takes a right-hand frame and a left-hand frame")
        if not self._is_compiled:
            self.warmup()
        step_dt = self._step_dt(right_frame, dt)
        t0 = time.perf_counter()
        raw_r = self._extract_raw_hand(right_frame, "right")
        raw_l = self._extract_raw_hand(left_frame, "left")
        if self._bimanual_jit is not None:
            if reset:
                self.reset("right")
                self.reset("left")
            self._pack_raw(
                raw_r, "right", step_dt, reset, None if reset else self._last_world_caps["left"], self._raw_buf
            )
            self._pack_raw(raw_l, "left", step_dt, reset, None, self._raw_buf_l)
            self._state_vec["right"], self._state_vec["left"], or_j, ol_j, gap_j = self._bimanual_jit(
                self._state_vec["right"], self._state_vec["left"], self._raw_buf, self._raw_buf_l
            )
            out_r = self._unpack_out(np.asarray(or_j), "right")
            out_l = self._unpack_out(np.asarray(ol_j), "left")
            gap_mm = float(gap_j)
        else:
            out_r = self._solve_one_hand(
                raw_r, "right", step_dt, reset, oh_caps=None if reset else self._last_world_caps["left"]
            )
            out_l = self._solve_one_hand(raw_l, "left", step_dt, reset, oh_caps=out_r[5])
            gap_mm = float(
                np.min(
                    _segment_distance(out_r[5][0][:, None], out_r[5][1][:, None], out_l[5][0][None], out_l[5][1][None])
                    - self._cap_radii[:, None]
                    - self._cap_radii[None, :]
                )
                * _MM
            )
        self._record_ts("right", right_frame)
        self._record_ts("left", left_frame)
        q_l, wp_l, tips_l, tip_err_l, pinch_err_l, _ = out_l
        return self._result(
            out_r,
            "right",
            (time.perf_counter() - t0) * 1000.0,
            tip_pos_error_m=0.5 * (out_r[3] + tip_err_l),
            pinch_error_m=max(out_r[4], pinch_err_l),
            left_q=q_l,
            left_wrist_pose=wp_l,
            left_joint_pos=q_l[6:].copy(),
            left_fingertip_pos=tips_l,
            hand_gap_mm=gap_mm,
        )

    def retarget_stream(
        self, frames: Iterable[HandTeleopFrame | Mapping[HandSide, HandTeleopFrame]], dt: float | None = None
    ) -> list[DexterousStepResult]:
        fr_list = list(frames)
        if (
            len(fr_list) >= 32
            and self.config.bimanual
            and all(isinstance(f, Mapping) and "right" in f and "left" in f for f in fr_list)
        ):
            if not self._is_compiled:
                self.warmup()
            n_f = len(fr_list)
            blk = 64
            d = self._raw_dim
            nc6 = 6 * self._num_caps
            n_pad = ((n_f + blk - 1) // blk) * blk
            raw_rl = np.zeros((n_pad, 2 * d))
            t_p0 = time.perf_counter()
            for i, fm in enumerate(fr_list):
                assert isinstance(fm, Mapping)
                fr_r = fm["right"]
                fr_l = fm["left"]
                if fr_r.side != "right" or fr_l.side != "left":
                    return [self.step(fr, dt=dt) for fr in fr_list]
                sdt = self._step_dt(fr_r, dt)
                self._record_ts("right", fr_r)
                self._record_ts("left", fr_l)
                self._pack_raw(self._extract_raw_hand(fr_r, "right"), "right", sdt, False, None, raw_rl[i, :d])
                self._pack_raw(self._extract_raw_hand(fr_l, "left"), "left", sdt, False, None, raw_rl[i, d:])
            if n_pad > n_f:
                raw_rl[n_f:] = raw_rl[n_f - 1]
            pack_s = time.perf_counter() - t_p0
            lc0 = np.zeros(nc6 + 1)
            prev_l = self._last_world_caps["left"]
            if prev_l is not None:
                lc0[: nc6 // 2], lc0[nc6 // 2 : nc6], lc0[nc6] = prev_l[0].reshape(-1), prev_l[1].reshape(-1), 1.0
            carry = (self._state_vec["right"], self._state_vec["left"], jnp.asarray(lc0))
            if self._bimanual_scan is None:
                self._bimanual_scan = make_chunked_scan(self._bimanual_scan_step)
                jax.block_until_ready(self._bimanual_scan(carry, raw_rl[:blk], jnp.int32(1))[1])
            t_s0 = time.perf_counter()
            blks = []
            for b0 in range(0, n_pad, blk):
                carry, ob = self._bimanual_scan(carry, raw_rl[b0 : b0 + blk], jnp.int32(min(blk, n_f - b0)))
                blks.append(ob)
            outs_np = np.asarray(jnp.concatenate(blks, axis=0)[:n_f])
            per_ms = (((time.perf_counter() - t_s0) + pack_s) * 1000.0) / n_f
            o_d = self._nv + 27 + nc6
            self._state_vec["right"], self._state_vec["left"] = carry[0], carry[1]
            res_bi = []
            for i in range(n_f):
                or_i = self._unpack_out(outs_np[i, :o_d], "right")
                ol_i = self._unpack_out(outs_np[i, o_d : 2 * o_d], "left")
                res_bi.append(
                    self._result(
                        or_i,
                        "right",
                        per_ms,
                        tip_pos_error_m=0.5 * (or_i[3] + ol_i[3]),
                        pinch_error_m=max(or_i[4], ol_i[4]),
                        left_q=ol_i[0],
                        left_wrist_pose=ol_i[1],
                        left_joint_pos=ol_i[0][6:].copy(),
                        left_fingertip_pos=ol_i[2],
                        hand_gap_mm=float(outs_np[i, 2 * o_d]),
                    )
                )
            return res_bi
        if len(fr_list) < 4 or any(isinstance(f, Mapping) for f in fr_list):
            return [self.step(fr, dt=dt) for fr in fr_list]
        typed = [f for f in fr_list if isinstance(f, HandTeleopFrame)]
        side0 = typed[0].side
        if len(typed) != len(fr_list) or any(f.side != side0 for f in typed):
            return [self.step(fr, dt=dt) for fr in fr_list]
        if not self._is_compiled:
            self.warmup()
        n_f = len(typed)
        blk = 64
        n_pad = ((n_f + blk - 1) // blk) * blk
        raw_mat = np.zeros((n_pad, self._raw_dim))
        t_pack0 = time.perf_counter()
        for i, fr in enumerate(typed):
            sdt = self._step_dt(fr, dt)
            self._record_ts(side0, fr)
            self._pack_raw(self._extract_raw_hand(fr, side0), side0, sdt, False, None, raw_mat[i])
        if n_pad > n_f:
            raw_mat[n_f:] = raw_mat[n_f - 1]
        pack_s = time.perf_counter() - t_pack0
        if self._compiled_scan is None:
            self._compiled_scan = make_chunked_scan(self._step_body)
            jax.block_until_ready(self._compiled_scan(self._state_vec[side0], raw_mat[:blk], jnp.int32(1))[1])
        t_solve0 = time.perf_counter()
        sv_cur = self._state_vec[side0]
        blks = []
        for b0 in range(0, n_pad, blk):
            sv_cur, ob = self._compiled_scan(sv_cur, raw_mat[b0 : b0 + blk], jnp.int32(min(blk, n_f - b0)))
            blks.append(ob)
        outs_np = np.asarray(jnp.concatenate(blks, axis=0)[:n_f])
        per_ms = (((time.perf_counter() - t_solve0) + pack_s) * 1000.0) / n_f
        self._state_vec[side0] = sv_cur
        return [self._result(self._unpack_out(outs_np[i], side0), side0, per_ms) for i in range(n_f)]


__all__ = ["DexterousTeleopRetargeter", "teleop_unsupported_reason"]
