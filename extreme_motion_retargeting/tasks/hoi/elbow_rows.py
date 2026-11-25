"""Elbow posture rows of the ``hand_first`` whole-trajectory smoothing (``BodyStage.smooth``).

With the palm pose held (6 rows) each G1 / H2 arm (shoulder pitch / roll / yaw, elbow, wrist roll / pitch /
yaw: 7 joints) keeps one degree of freedom: the elbow swivels about the shoulder -> wrist axis. The
elbow interior angle is fixed by how far the palm sits from the shoulder; only the swivel is free. The
palm rows and the absolute arm-direction rows leave that swivel to the per-frame solution; these rows
set it from the human's upper arm.

**Elbow row** (``smooth_w_elbow_cm > 0``): per arm and frame the residual

    r = (E - S) - |E - S| u*        (m; E elbow_link, S shoulder_roll_link origin)

with ``u*`` the human upper-arm direction (shoulder -> elbow) transferred in the torso frame
(``u* = R_torso,robot R_torso,human^T u_h``, the human torso being spine3 with the locomotion config's
torso offset). Its Jacobian is restricted to the arm's own seven columns and projected on the palm null
space of those columns: ``A = (J_E - J_S)[:, arm] n n^T`` with ``n`` the unit null vector of the arm block
of the palm Jacobian (6 x 7, from its SVD). So the row only swivels the elbow and, to first order, moves
neither the palm nor the trunk; the Gauss-Newton iterations bring the elbow to the point of its swivel
circle closest to the human direction (the row Jacobian includes the small change of ``|E - S|``: the
shoulder yaw axis does not pass through the shoulder roll origin). The swivel steps are first order: a
large one leaves a second-order palm drift that the palm rows take out in the next iteration, so
``smooth_elbow_extra_iters`` adds Gauss-Newton iterations when the rows are on and the last
``smooth_elbow_hold_iters`` of them hold the elbow where it is (target = the current direction) instead
of pulling it; ``smooth_elbow_start_iter`` leaves the first iterations without the rows (the per-frame
solution's palms first reach their targets). ``smooth_elbow_bind_scale`` scales the rows on the frames
where pass 2's self-collision rows bind (the smoothing's ramped bind mask; hands next to each other or to
the body). The weight is ``100 smooth_w_elbow_cm`` per m, times ``smooth_elbow_free_scale`` away from
contact (``1 - (1 - scale) (1 - blend)``, blend = the palm target's object blend).

``smooth_w_elbow_cm = 0`` turns every row off (the other keys are then unused). The functions here are
numpy only; the torso-rotation program is built on first use.
"""

from __future__ import annotations

from typing import Any

import numpy as np

ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_SIDES = ("left", "right")  # the order of the smoothing's arm points (``Pa`` / ``Ja``)
PALM_SIDES = ("right", "left")  # the order of the palm rows (``Jp``)


def rows_on(cfg: dict[str, Any]) -> bool:
    return float(cfg.get("smooth_w_elbow_cm", 0.0)) > 0


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def arm_columns(joint_names: Any, active: np.ndarray, nv_floating: int) -> np.ndarray:
    """``[2 (left, right), 7]`` columns (in the smoothing's active velocity vector) of each arm's joints."""
    names = list(joint_names)
    cols = {names[i]: 6 + k for k, i in enumerate(np.asarray(active)[6:] - nv_floating)}
    return np.array([[cols[f"{sd}_{j}_joint"] for j in ARM_JOINTS] for sd in ARM_SIDES])


def human_upper_arm(body: Any) -> np.ndarray:
    """``[T, 2 (left, right), 3]`` unit shoulder -> elbow directions of the human (world)."""
    return np.stack([_unit(body.positions[:, body.index(f"{sd}_elbow")] - body.positions[:, body.index(f"{sd}_shoulder")])
                     for sd in ARM_SIDES], 1)


def human_torso(body: Any, rot_offset: np.ndarray) -> np.ndarray:
    """``[T, 3, 3]`` the human torso frame in robot axes: spine3's rotation times the torso frame offset."""
    return np.einsum("tij,jk->tik", body.rotations[:, body.index("spine3")], np.asarray(rot_offset, dtype=np.float64))


def smooth_frames(cfg: dict[str, Any], body: Any, rot_offset: np.ndarray, blend: np.ndarray) -> dict[str, np.ndarray]:
    """The smoothing inputs of the elbow rows (empty when off): ``elbow_dir_h [T, 2, 3]`` (left, right),
    ``elbow_torso_h [T, 3, 3]`` (the human torso frame) and ``elbow_w [T, 2]`` (left, right) weight factors."""
    if not rows_on(cfg):
        return {}
    out = {"elbow_dir_h": human_upper_arm(body), "elbow_torso_h": human_torso(body, rot_offset)}
    fs = float(cfg.get("smooth_elbow_free_scale", 1.0))
    bl = np.asarray(blend, dtype=np.float64)[:, ::-1]  # palm order (right, left) -> (left, right)
    out["elbow_w"] = 1.0 - (1.0 - fs) * (1.0 - np.clip(bl, 0.0, 1.0))
    return out


def target_dirs(frames: dict[str, np.ndarray], R_torso: np.ndarray | None) -> np.ndarray:
    """``[T, 2, 3]`` the target upper-arm directions ``u*`` (world): the human's in the human torso frame
    (``elbow_torso_h``) carried to the robot torso ``R_torso [T, 3, 3]``; the human's as they are without
    those frames."""
    u = np.asarray(frames["elbow_dir_h"], dtype=np.float64)
    if "elbow_torso_h" not in frames or R_torso is None:
        return u
    Rh = np.asarray(frames["elbow_torso_h"], dtype=np.float64)
    local = np.einsum("tji,tkj->tki", Rh, u)  # human torso coordinates
    return np.einsum("tij,tkj->tki", R_torso, local)


def null_vectors(Jp_arm: np.ndarray) -> np.ndarray:
    """``[..., 7]`` unit right null vector of each ``[..., 6, 7]`` palm Jacobian block (last right singular
    vector; the sign is arbitrary, the rows use ``n n^T``). Position rows (m) and rotation rows (rad) are
    scaled alike: the null vector of a rank-6 block does not depend on the row scaling."""
    _, _, vt = np.linalg.svd(Jp_arm)
    return vt[..., -1, :]


def residuals(S: np.ndarray, E: np.ndarray, u: np.ndarray) -> np.ndarray:
    """``[..., 3]`` elbow residual ``(E - S) - |E - S| u`` (m)."""
    v = E - S
    return v - np.linalg.norm(v, axis=-1, keepdims=True) * u


def add_elbow_rows(Hb: np.ndarray, g0: np.ndarray, Pa: np.ndarray, Ja: np.ndarray, Jp: np.ndarray, cols: np.ndarray,
                   u: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    """In place on the per-frame Gauss-Newton blocks ``Hb [T, n, n]`` / ``g0 [T, n]``: the elbow rows.

    ``Pa [T, 2, 3, 3]`` / ``Ja [T, 2, 3, 3, n]``: shoulder roll, elbow, wrist roll points and their
    Jacobians (left, right); ``Jp [T, 2, 6, n]``: palm Jacobians (right, left); ``cols [2, 7]``: arm
    columns (left, right); ``u [T, 2, 3]``: target directions; ``weight [T, 2]``: per m. The residual's
    Jacobian is ``J_r = (I - u v^T / |v|) (J_E - J_S)`` (``v = E - S``); the row Jacobian is
    ``J_r[:, arm] n n^T`` (the arm's palm null space)."""
    T = len(Pa)
    stats = {}
    for k in range(2):
        c = cols[k]
        pk = PALM_SIDES.index(ARM_SIDES[k])
        nv = null_vectors(Jp[:, pk][:, :, c])  # [T, 7]
        S, E = Pa[:, k, 0], Pa[:, k, 1]
        r = residuals(S, E, u[:, k])  # [T, 3]
        # d r = (I - u v^T / |v|) (J_E - J_S) d: the segment length changes a little (the shoulder yaw axis
        # does not pass through the shoulder roll origin)
        vh = _unit(E - S)
        Pr = np.eye(3)[None] - np.einsum("ti,tj->tij", u[:, k], vh)
        Jr = np.einsum("tab,tbi->tai", Pr, Ja[:, k, 1] - Ja[:, k, 0])  # [T, 3, n]
        w2 = np.asarray(weight[:, k], dtype=np.float64) ** 2
        a = np.einsum("tri,ti->tr", Jr[:, :, c], nv)  # [T, 3]: the elbow's velocity along the swivel
        aa = np.einsum("tr,tr->t", a, a)
        ar = np.einsum("tr,tr->t", a, r)
        idx = np.ix_(np.arange(T), c, c)
        Hb[idx] += (w2 * aa)[:, None, None] * np.einsum("ti,tj->tij", nv, nv)
        g0[:, c] -= (w2 * ar)[:, None] * nv
        stats[f"{ARM_SIDES[k]}_01"] = float(np.median(np.linalg.norm(r, axis=-1)))
    return stats


def torso_program(robot: Any, torso_joint: int, T: int | None = None) -> Any:
    """Compiled ``q [T, nq] -> R_torso [T, 3, 3]`` for any number of frames (``T`` is not used: the
    program works on blocks of frames, :mod:`extreme_motion_retargeting.solvers.block_programs`)."""
    from extreme_motion_retargeting.solvers.block_programs import RowProgram

    return RowProgram(lambda q: robot.joint_to_world_transforms(q)[torso_joint, :3, :3], (np.zeros(robot.nq),))


class SmoothElbowRows:
    """The elbow rows of one ``BodyStage.smooth`` call (:meth:`build` returns None when off)."""

    def __init__(self, stage: Any, T: int, frames: dict[str, Any]) -> None:
        import time

        cfg = stage.cfg
        self.w = 100.0 * float(cfg.get("smooth_w_elbow_cm", 0.0))
        self.frames = frames
        self.cols = arm_columns(stage.joint_names, stage.active, stage.robot.nv_floating)
        self.weight = self.w * np.asarray(frames["elbow_w"], dtype=np.float64)
        self.extra_iters = int(cfg.get("smooth_elbow_extra_iters", 0))
        self.hold_iters = int(cfg.get("smooth_elbow_hold_iters", 0))
        self.start_iter = int(cfg.get("smooth_elbow_start_iter", 0))
        self.bind_scale = float(cfg.get("smooth_elbow_bind_scale", 1.0))
        self.compile_s = 0.0
        self.prog = None
        if "elbow_torso_h" in frames:
            key = ("elbow_torso",)
            if key not in stage._compiled:
                t0 = time.perf_counter()
                stage._compiled[key] = torso_program(stage.robot, stage.torso_joint, T)
                self.compile_s = time.perf_counter() - t0
            self.prog = stage._compiled[key]
        self.last: dict[str, float] = {}

    @classmethod
    def build(cls, stage: Any, T: int, frames: dict[str, Any]) -> SmoothElbowRows | None:
        if not rows_on(stage.cfg) or "elbow_dir_h" not in frames:
            return None
        return cls(stage, T, frames)

    def scale_frames(self, soft: np.ndarray) -> None:
        """Scale the row weights by ``1 - (1 - smooth_elbow_bind_scale) soft`` (``soft [T]``: the smoothing's ramped
        mask of frames where pass 2's self-collision rows bind, e.g. two hands on one small object): a swivel
        there moves the wrists into each other's space (second order) and the palms off their targets."""
        if self.bind_scale != 1.0:
            self.weight = self.weight * (1.0 - (1.0 - self.bind_scale) * np.asarray(soft, dtype=np.float64))[:, None]

    def iterations(self, base: int) -> int:
        """The smoothing's Gauss-Newton iterations with the rows on: ``base + smooth_elbow_extra_iters``."""
        return int(base) + self.extra_iters

    def add_at(self, it: int, n_iters: int, Hb: np.ndarray, g0: np.ndarray, qc: Any, Pa: np.ndarray, Ja: np.ndarray,
               Jp: np.ndarray) -> None:
        """The rows of Gauss-Newton iteration ``it`` of ``n_iters``: none before ``smooth_elbow_start_iter`` (the
        per-frame solution's palms are first brought onto their targets), a hold in the last
        ``smooth_elbow_hold_iters``, else the pull."""
        if it < self.start_iter:
            return
        self.add(Hb, g0, qc, Pa, Ja, Jp, hold=it >= n_iters - self.hold_iters)

    def add(self, Hb: np.ndarray, g0: np.ndarray, qc: Any, Pa: np.ndarray, Ja: np.ndarray, Jp: np.ndarray,
            hold: bool = False) -> None:
        """Add the rows at the current trajectory ``qc`` (``Pa``, ``Ja``, ``Jp`` from the smoothing's linearisation).
        ``hold``: the target is the current segment direction (zero residual, the rows' stiffness only), so the
        last iterations let the palm rows take out the second-order palm drift of the swivel steps."""
        R = None if self.prog is None else np.asarray(self.prog(qc))
        u = target_dirs(self.frames, R)
        if hold:
            u = _unit(Pa[:, :, 1] - Pa[:, :, 0])
        self.last = add_elbow_rows(Hb, g0, Pa, Ja, Jp, self.cols, u, self.weight)


__all__ = ["ARM_JOINTS", "SmoothElbowRows", "add_elbow_rows", "arm_columns", "human_torso", "human_upper_arm", "null_vectors",
           "residuals", "rows_on", "smooth_frames", "target_dirs", "torso_program"]
