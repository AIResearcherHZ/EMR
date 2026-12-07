"""Leg posture rows of the ``hand_first`` whole-trajectory smoothing (``BodyStage.smooth``).

Two row groups, both on by default (``smooth_pelvis_point = "hip_centre"``, ``smooth_w_knee_deg = 2``);
``"pelvis_joint"`` / ``0`` turn them off:

* **Hip-centre anchor** (``smooth_pelvis_point = "hip_centre"``): the horizontal pelvis row of the
  smoothing pulls the robot hip centre (mean of the locomotion config's ``robot_hip_center`` links,
  G1 / H2: the two ``hip_pitch_link`` origins) toward
  ``s x`` the human hip centre (mean of SMPL-X ``left_hip`` / ``right_hip``), the point the per-frame
  root target is built on (``locomotion/engine.py``: ``leg * hips + R root_offset``). With
  ``"pelvis_joint"`` the row pulls the robot pelvis toward ``s x`` the SMPL-X ``pelvis`` joint, which
  sits ahead of the hip centre, so the smoothed hips drift forward of the feet.
* **Knee rows** (``smooth_w_knee_deg > 0``): each knee joint toward the human's sagittal knee
  flexion (:func:`human_knee_flexion`). The hip-to-ankle chord barely changes over small knee angles,
  so the knee is targeted directly rather than through the pelvis height; the base height keeps only
  its prior, so the knees set the hip height.

The functions here are numpy only (no JAX import); the hip-centre Jacobian program is built by
:func:`hip_centre_program` on first use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

KNEES = ("left_knee_joint", "right_knee_joint")
HIP_LINKS = ("left_hip_pitch_link", "right_hip_pitch_link")  # G1 / H2; the stage uses its config's robot_hip_center


def hip_links(stage: Any) -> tuple[str, ...]:
    """The robot hip-centre links of a ``BodyStage``: its locomotion config's ``scaling.robot_hip_center``
    (the links the per-frame root target is built on), :data:`HIP_LINKS` when the config has none."""
    return tuple(stage.loco.config.scaling.robot_hip_center) or HIP_LINKS


def human_hip_centre(body: Any) -> np.ndarray:
    """``[T, 3]`` mean of the human ``left_hip`` / ``right_hip`` joints (human world, unscaled)."""
    return 0.5 * (body.positions[:, body.index("left_hip")] + body.positions[:, body.index("right_hip")])


def hip_centre_xy(body: Any, scale: float) -> np.ndarray:
    """``[T, 2]`` the smoothing's hip-centre target: ``scale x`` the human hip centre, horizontal part
    (the scene map moves heights only, so x / y are just scaled)."""
    return float(scale) * human_hip_centre(body)[:, :2]


def sagittal_flexion(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    """``[T]`` knee flexion (rad) in the sagittal plane: thigh ``knee - hip`` and shank ``ankle - knee``
    projected on the plane normal to ``lateral [T, 3]``, then the angle between them (0 = straight).
    The projection drops the out-of-plane (valgus / varus) part that the unsigned thigh-shank angle
    keeps (SMPL-X rest valgus is ~10-16 deg)."""
    u = lateral / np.maximum(np.linalg.norm(lateral, axis=-1, keepdims=True), 1e-12)
    v1, v2 = knee - hip, ankle - knee
    v1 = v1 - np.sum(v1 * u, -1, keepdims=True) * u
    v2 = v2 - np.sum(v2 * u, -1, keepdims=True) * u
    c = np.sum(v1 * v2, -1) / np.maximum(np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1), 1e-12)
    return np.arccos(np.clip(c, -1.0, 1.0))


def human_knee_flexion(body: Any, sigma_frames: float = 2.0, q_min: Any = None, q_max: Any = None,
                       min_margin: float = 0.02) -> np.ndarray:
    """``[T, 2]`` (left, right) sagittal knee flexion of the human (rad), the knee rows' target.

    The sagittal plane of each leg is normal to that hip joint's lateral axis (its global x axis:
    SMPL-X's canonical +x is the subject's left); if the hip rotations are degenerate the pelvis
    lateral axis (right hip -> left hip) is used. Smoothed in time by a Gaussian of ``sigma_frames``
    and clipped to ``[q_min + min_margin, q_max]`` (the robot knee's limits; per knee or scalar).
    A knee whose joint flexes toward negative angles (its range reaches further below zero than above:
    RP1's left knee, axis -y, limits [-2.83, 0.06]) gets the negated flexion, clipped to
    ``[q_min, q_max - min_margin]``."""
    from scipy.ndimage import gaussian_filter1d

    P, R = body.positions, body.rotations
    pel_lat = P[:, body.index("left_hip")] - P[:, body.index("right_hip")]
    out = np.zeros((body.num_frames, 2))
    for k, sd in enumerate(("left", "right")):
        h, kn, a = (body.index(f"{sd}_{j}") for j in ("hip", "knee", "ankle"))
        lat = R[:, h, :, 0]
        bad = ~np.isfinite(lat).all(-1) | (np.linalg.norm(lat, axis=-1) < 0.5)
        lat = np.where(bad[:, None], pel_lat, lat)
        out[:, k] = sagittal_flexion(P[:, h], P[:, kn], P[:, a], lat)
    if sigma_frames and sigma_frames > 0:
        out = gaussian_filter1d(out, float(sigma_frames), axis=0, mode="nearest")
    if q_min is None or q_max is None:
        lo = -np.inf if q_min is None else np.asarray(q_min, dtype=np.float64) + float(min_margin)
        hi = np.inf if q_max is None else np.asarray(q_max, dtype=np.float64)
        return np.clip(out, lo, hi)
    q_lo = np.broadcast_to(np.asarray(q_min, dtype=np.float64), (2,))
    q_hi = np.broadcast_to(np.asarray(q_max, dtype=np.float64), (2,))
    neg = q_hi < -q_lo  # the joint flexes toward negative angles
    sign = np.where(neg, -1.0, 1.0)
    lo = np.where(neg, q_lo, q_lo + float(min_margin))
    hi = np.where(neg, q_hi - float(min_margin), q_hi)
    return np.clip(out * sign, lo, hi)


def knee_columns(joint_names: Any, active: np.ndarray, nv_floating: int) -> np.ndarray:
    """Columns (in the smoothing's active velocity vector) of the left and right knee joints."""
    names = list(joint_names)
    cols = {names[i]: 6 + k for k, i in enumerate(np.asarray(active)[6:] - nv_floating)}
    return np.array([cols[n] for n in KNEES])


def add_knee_rows(Hb: np.ndarray, g0: np.ndarray, y: np.ndarray, cols: np.ndarray, theta: np.ndarray,
                  weight_deg: float) -> None:
    """In place: rows ``w (y_k + d_k - theta_k)`` for both knee columns ``cols`` (``w`` per degree,
    so ``w * 180 / pi`` per rad) in the per-frame Gauss-Newton blocks ``Hb [T, n, n]`` / ``g0 [T, n]``."""
    if weight_deg <= 0:
        return
    w2 = (float(weight_deg) * 180.0 / np.pi) ** 2
    for j, k in enumerate(cols):
        Hb[:, k, k] += w2
        g0[:, k] -= w2 * (y[:, k] - theta[:, j])


def add_hip_centre_rows(Hb: np.ndarray, g0: np.ndarray, p_hc: np.ndarray, J_hc: np.ndarray, h_xy: np.ndarray,
                        weight: float) -> None:
    """In place: rows ``w (p_hc + J_hc d - h_xy)`` (``p_hc [T, 2]``, ``J_hc [T, 2, n]``, ``w`` per m)."""
    if weight <= 0:
        return
    w2 = float(weight) ** 2
    JT = J_hc.transpose(0, 2, 1)
    Hb += w2 * np.matmul(JT, J_hc)
    g0 -= w2 * np.matmul(JT, (p_hc - h_xy)[:, :, None])[:, :, 0]


def hip_centre_program(robot: Any, hip_joints: Any, active: np.ndarray, T: int | None = None) -> Any:
    """Compiled ``q [T, nq] -> (p_hc [T, 2], J_hc [T, 2, n])``: the hip centre's horizontal position and
    its Jacobian over the active velocity columns (mean of the two hip-pitch frames' linear Jacobians).
    For any number of frames (``T`` is not used: the program works on blocks of frames,
    :mod:`extreme_motion_retargeting.solvers.block_programs`)."""
    import jax.numpy as jnp

    from extreme_motion_retargeting.solvers.block_programs import RowProgram

    hips = jnp.asarray(np.asarray(hip_joints))
    act = jnp.asarray(np.asarray(active))

    def one(q):
        tfs = robot.joint_to_world_transforms(q)
        Jv, _ = robot._joint_jacobians(tfs)
        return jnp.mean(tfs[hips, :2, 3], axis=0), jnp.mean(Jv[hips], axis=0)[:2][:, act]

    return RowProgram(one, (np.zeros(robot.nq),))


def smooth_frames(cfg: dict[str, Any], body: Any, scale: float, joint_names: Any, q_min: np.ndarray,
                  q_max: np.ndarray) -> dict[str, np.ndarray]:
    """The smoothing inputs of the enabled leg rows (empty when both are off): ``hip_xy [T, 2]`` and
    ``knee_flex [T, 2]`` (rad, clipped to the robot knee limits ``q_min`` / ``q_max``, actuated order)."""
    out: dict[str, np.ndarray] = {}
    if cfg.get("smooth_pelvis_point", "pelvis_joint") == "hip_centre":
        out["hip_xy"] = hip_centre_xy(body, scale)
    elif cfg.get("smooth_pelvis_point", "pelvis_joint") != "pelvis_joint":
        raise ValueError(f"smooth_pelvis_point {cfg['smooth_pelvis_point']!r}: 'pelvis_joint' or 'hip_centre'")
    if float(cfg.get("smooth_w_knee_deg", 0.0)) > 0:
        idx = [list(joint_names).index(n) for n in KNEES]
        out["knee_flex"] = human_knee_flexion(body, float(cfg.get("knee_sigma_frames", 2.0)),
                                              np.asarray(q_min)[idx], np.asarray(q_max)[idx])
    return out


class SmoothLegRows:
    """The leg rows of one ``BodyStage.smooth`` call (:meth:`build` returns None when both are off)."""

    def __init__(self, stage: Any, T: int, frames: dict[str, Any]) -> None:
        cfg = stage.cfg
        self._stage = stage
        self._T = T
        self.hip_centre = "hip_xy" in frames and cfg.get("smooth_pelvis_point", "pelvis_joint") == "hip_centre"
        self.w_knee = float(cfg.get("smooth_w_knee_deg", 0.0)) if "knee_flex" in frames else 0.0
        self.compile_s = 0.0
        self.prog = None
        if self.hip_centre:
            self.h_xy = np.asarray(frames["hip_xy"], dtype=np.float64)
            self.w_pel = 1e3 * float(cfg["smooth_w_pelvis_mm"])
        if self.w_knee > 0:
            self.theta = np.asarray(frames["knee_flex"], dtype=np.float64)
            self.cols = knee_columns(stage.joint_names, stage.active, stage.robot.nv_floating)

    @classmethod
    def build(cls, stage: Any, T: int, frames: dict[str, Any]) -> SmoothLegRows | None:
        rows = cls(stage, T, frames)
        return rows if (rows.hip_centre or rows.w_knee > 0) else None

    def add(self, Hb: np.ndarray, g0: np.ndarray, y: np.ndarray, qc: Any,
            p_hc: np.ndarray | None = None, J_hc: np.ndarray | None = None) -> None:
        """Add the rows at the current trajectory ``qc`` (``y``: the smoothing's stacked coordinates)."""
        if self.hip_centre:
            if p_hc is None or J_hc is None:
                if self.prog is None:
                    key = ("leg_hc",)
                    if key not in self._stage._compiled:
                        hips = [self._stage.model.link_joint_index(h) for h in hip_links(self._stage)]
                        self._stage._compiled[key] = hip_centre_program(self._stage.robot, hips, self._stage.active, self._T)
                    self.prog = self._stage._compiled[key]
                p_hc, J_hc = (np.asarray(x) for x in self.prog(qc))
            add_hip_centre_rows(Hb, g0, p_hc, J_hc, self.h_xy, self.w_pel)
        if self.w_knee > 0:
            add_knee_rows(Hb, g0, y, self.cols, self.theta, self.w_knee)


__all__ = ["HIP_LINKS", "KNEES", "SmoothLegRows", "add_hip_centre_rows", "add_knee_rows", "hip_centre_program",
           "hip_centre_xy", "hip_links", "human_hip_centre", "human_knee_flexion", "knee_columns", "sagittal_flexion",
           "smooth_frames"]
