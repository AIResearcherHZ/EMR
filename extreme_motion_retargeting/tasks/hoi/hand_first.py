"""The hand-first cascade (HOI method ``hand_first``).

Contact is decided first, in the object frame, by the finished dexterous solver; the body then
follows the palms.

1. **Scene and object** (:func:`place_object`). ``s`` = robot leg / human leg (the evaluator's
   method-independent scale), floor drop ``dz`` from the subject's rest ankle height (the locomotion
   task's ``rest`` offset). The table is moved by the map ``x -> s x - dz e_z`` and scaled by ``s``.
   The object keeps its real size and the human's orientation and articulation; every part moves by
   one translation per frame chosen so that the object's lowest point is mapped by the scene map
   (``L_r = s L_h - dz``) and its centre horizontally by it. So the gap between the object and its
   support is the human's times ``s`` (no sinking into the table, a resting object stays still)
   while the object travels the scaled human path. Stored as ``meta["scene_map"]`` (a
   :class:`~extreme_motion_retargeting.tasks.hoi.scene.SceneMap`) plus the per-frame object offset.
   Held objects are then placed in the interaction mesh of the robot body (``object_topology``) and,
   near the head, relative to the robot head (``head_relation``).
2. **Floating hands.** One dexterous solve per hand
   (:class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver`, setting ``preset``: by
   default ``"keypoints"``, the dexterous task's "Keypoints + Object mesh" method on the object's convex
   parts; ``"surface"`` is its "Hand mesh + Object mesh" mode) against the human's real-size object,
   the left hand in its mirrored scene. The palm pose relative to the object is what the robot
   copies: all parts move by the same translation, so the robot palm target is the floating palm
   moved by the object's offset on contact frames. Away from contact the target blends to the floating palm
   mapped by the scene map (the human-like wrist), with a lower weight.
3. **Whole body.** The locomotion task (SMPL-X -> robot body frames, foot no-slip, floor CBF on the
   feet's floor points, joint position / velocity limits, link-pair self-collision including the
   hand-body and hand-hand pairs) on the whole humanoid with hands (``unitree_g1_sharpa_wave``,
   ``unitree_g1_dex5``, ``unitree_h2_sharpa_wave``, ``unitree_h2_dex5``), plus the two palm poses as
   the heaviest task; fingers are frozen at the floating solution (the QP has the body velocities only:
   G1 35; H2 35, its two head joints held at 0; ``finger_mode`` frees them). Per-frame differential-IK
   passes, a whole-trajectory smoothing and a tracking pass (:class:`BodyStage`).
4. **Feedback** (setting ``feedback``): with ``"shift"`` a held, rigid object that is off its
   support follows the palms the body achieved (:meth:`HandFirstMethod.feedback`); ``"none"`` keeps it.
   Where the human's object rests, the robot's is held still (:func:`rest_hold`).

Robots: the method settings are the same on every robot; only robot configuration differs (the
hand and the body's locomotion config from the robot id, the head from ``evaluation.head_mesh``, the
feet from the body's foot end effectors; see :func:`robot_settings`).

Timing: ``solve_s`` = scene + both floating hands + body (+ feedback), each stage kept as
``<stage>_solve_s``; compile and preprocessing (anchors, convex parts, frame targets) excluded.

Speed: stage 3 runs pass 1 with ``pass1_steps`` IK steps per frame (it finds the self-collision link
pairs and, on head phases, the robot head), pass 2 with ``steps_per_frame``, then the whole-trajectory
smoothing (``smooth_iters`` Gauss-Newton iterations) and pass 3 with ``track_steps``. The QPs of the
passes keep the joint-limit rows of the solved joints and floor rows on the lowest spheres only
(``floor_sphere_rows``, checked per clip); a head phase costs one more pass per object placement. The
compiled programs work on blocks of frames, so one set serves every clip length.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np

from extreme_motion_retargeting.solvers.block_programs import (
    MapProgram,
    ProgramCache,
    RowProgram,
    ScanProgram,
    map_count,
)
from extreme_motion_retargeting.tasks.hoi import head_still
from extreme_motion_retargeting.tasks.hoi.floating import PARTS_SETTINGS, parts_setting
from extreme_motion_retargeting.tasks.hoi.elbow_rows import SmoothElbowRows
from extreme_motion_retargeting.tasks.hoi.elbow_rows import smooth_frames as elbow_smooth_frames
from extreme_motion_retargeting.tasks.hoi.leg_rows import SmoothLegRows
from extreme_motion_retargeting.tasks.hoi.leg_rows import smooth_frames as leg_smooth_frames
from extreme_motion_retargeting.tasks.hoi.scene import SceneMap, mirror_pose, palm_from_floating
from extreme_motion_retargeting.tasks.hoi.types import SIDES, HOIInput, HOIResult

DEFAULTS: dict[str, Any] = {
    # stage 2: floating hands
    "hand": None,  # robot hand of the floating solve; None: the robot's (unitree_g1_sharpa_wave: sharpa_wave)
    "preset": "keypoints",  # floating-hand preset (tasks/hoi/floating.py): "keypoints" (the dexterous Keypoints +
    # Object mesh method), "surface" (Hand mesh + Object mesh) or "fast"
    "object_parts": None,  # folder of convex parts of GRAB objects (runtime path; stored by name only)
    "object_parts_arctic": None,  # the same for ARCTIC, one folder per body: <dir>/<object>/<body>/
    "object_parts_humoto": None,  # the same for HUMOTO (never GRAB's folder: the datasets share object names)
    "object_max_planes": 32,
    "delta_max_mm_with_parts": 4.5,
    "near_m": 0.05,  # human hand this close to the object: object-relative palm target (also between anchor frames)
    "far_m": 0.25,  # this far: human-like palm target
    "near_rot_sigma_frames": 6.0,  # world-frame time smoothing (frames) of the object-relative palm target's rotation
    # off contact (near band and the ramp out of contact), ramped in over contact_ramp frames from the contact frames,
    # which keep the floating palm; the keypoints preset's palm turns abruptly there
    "near_pos_sigma_frames": 3.0,  # the same for its position (a wider kernel lags the hand leaving the object)
    "free_sigma_frames": 6.0,  # time smoothing of the human-like (free) palm target: the floating solve jitters off contact
    "contact_ramp": 10,  # frames over which the palm target blends from the anchor frames
    # stage 3: whole body, per-frame passes
    "body_config": None,  # locomotion config (frames, weights, limits, floor, self-collision); None: smplx_to_<the
    # robot's body> (unitree_g1_*: smplx_to_unitree_g1, unitree_h2_*: smplx_to_unitree_h2)
    "sigma_rot": None,  # target smoothing (s) of the human poses; None: the locomotion config's
    "sigma_pos": None,
    "steps_per_frame": 3,  # IK steps per frame of pass 2 (fewer raise the body acceleration)
    "palm_pos_weight": 300.0,  # per m (body frames: pelvis 50, ankles 100)
    "palm_rot_weight": 100.0,  # per rad
    "palm_free_scale": 0.1,  # palm weight factor far from contact
    "palm_gain": None,  # None: the locomotion gain
    "plant_weight": 1000.0,  # foot plant weight of the locomotion contact lock (the palms would lift stance feet)
    "no_slip_weight": 5000.0,  # stance-foot no-slip weight of the contact lock (the palms would drag the feet)
    "init_contact_lock": False,  # the contact lock also in the first frame's convergence. False: the feet are placed
    # without the lock (its no-slip rows would hold them at the default stance the convergence starts from), then a
    # second convergence with it plants the stance feet where they are
    "pelvis_pos_weight": 300.0,  # pelvis position weight of the per-frame passes (None: the config's); holds the body
    # at s x human against the pull of the palms
    "torso_rot_weight": 200.0,  # torso (spine3) rotation weight of the per-frame passes (None: the config's): the
    # reach the robot lacks goes into the arms rather than into a lean of the torso
    "elbow_pos_weight": 0.0,  # position weight of the elbow frames (scaled human elbow; the config has 0)
    "sc_select_m": 0.05,  # broad phase: link pairs whose bounding spheres come this close in pass 1
    "sc_hand_hand_margin_m": -0.003,  # margin of the hand-hand sphere pairs (None: the config's; the evaluator's
    # gate allows 5 mm of hand-hand overlap)
    "sc_small_block": 16,  # link pairs whose frames have at most this many spheres use small dense blocks
    "sc_narrow_m": 0.02,  # narrow phase: ... and whose closest sphere pair comes this close (every other frame)
    # hard rows of the per-frame passes (1, 2 and 3). Every collision sphere off the feet is a floor row in the
    # locomotion config (most of the QP's rows and of its solve time); a standing robot has none of them near the
    # floor, so only the lowest ones get a row, and a clip where more than that come near the floor (kneeling,
    # lying) is solved again with every row
    "floor_sphere_rows": 16,  # floor rows on the lowest spheres per step (None: every sphere, the locomotion config's)
    "floor_rows_safe_m": 0.03,  # ... valid while the first sphere left out stays this far above the floor margin on
    # every frame of a pass (a row binds only if its sphere would come down faster than gain x height)
    "pass1_steps": 1,  # IK steps per frame of pass 1, which finds the self-collision link pairs and the head-phase
    # robot head (None: steps_per_frame); with fewer steps than pass 2, pass 2 always follows, even with no pair
    # stage 3: whole-trajectory smoothing (BodyStage.smooth)
    "smooth": True,
    "smooth_iters": 4,
    "smooth_w_acc": 1.4,  # per rad/s^2, body joints
    "smooth_w_pelvis_acc": 8.0,  # per m/s^2
    "smooth_w_rot_acc": 1.0,  # per rad/s^2, base rotation
    "smooth_w_palm_mm": 3.0,  # per mm; trades palm accuracy (~1 mm median) for joint acceleration on fast motions
    "smooth_w_palm_deg": 3.0,
    "smooth_w_foot_mm": 5.0,  # stance feet, per mm and per degree
    "smooth_w_swing_mm": 0.3,  # feet off stance (weight x (1 - contact weight)): ankle position against the per-frame
    # solution's, per mm (without it a clip starting mid-step has its first swing frames redrawn as a straighter path)
    "smooth_w_prior": 5.0,  # per rad (per m for the base position)
    "smooth_prior_waist": 40.0,  # prior factor of the waist joints (keeps the torso direction)
    "smooth_prior_base_rot": 40.0,  # prior factor of the base rotation
    "smooth_w_pelvis_mm": 1.0,  # pelvis horizontal position against s x human (smooth_pelvis_point), per mm (the
    # prior is per m like a joint's per rad: without this row the palms move the whole body back)
    "smooth_w_vel": 0.0,  # per rad/s
    "smooth_w_trunk_deg": 10.0,  # pelvis and torso orientation rows in the smoothing toward the per-frame body solve
    # without the palms (the object topology's solve; the human's trunk when that solve is not run), per degree:
    # without them the palm rows tilt the trunk and the arms reach less
    "arm_dir_held_scale": 3.0,  # smooth_w_arm_dir_cm x this on an arm whose hand holds a lifted object (1: off); the
    # palm target alone would hold the elbow up and the forearm down
    "arm_dir_held_sigma_frames": 8.0,  # time smoothing of that weight (frames; the smoothed weight never above the raw)
    "smooth_w_arm_dir_cm": 2.0,  # arm segments along the human's bones, per cm of segment-end offset
    "smooth_w_floor_mm": 30.0,  # per mm below the floor margin, feet floor points (active set)
    "smooth_w_self_mm": 1.0,  # per mm of self-collision clearance lost, pass 2's link pairs (active set, the rows
    # linearised once at the per-frame solution); without it pass 3's hard rows push a smoothed trajectory that
    # entered the body out within a few frames
    "smooth_active_rounds": 3,  # active-set rounds per Gauss-Newton iteration (floor and self-collision rows)
    "smooth_sc_bind_m": 0.002,  # pass-2 self-collision clearance below which a frame counts as binding
    "smooth_sc_palm_scale": 1.0,  # palm weight factor in the smoothing on binding frames (pass 3 holds the hard rows)
    "smooth_damping": 30.0,  # Levenberg-Marquardt damping per rad of step (bounds the step: the linearisation holds)
    # leg posture rows of the smoothing (tasks/hoi/leg_rows.py)
    "smooth_pelvis_point": "hip_centre",  # the smoothing's horizontal pelvis row: "hip_centre" (the robot hip centre
    # toward s x the human hip centre, the point the per-frame root target uses) or "pelvis_joint" (the robot pelvis
    # toward s x the SMPL-X pelvis joint, which sits ahead of the hip centre); weight smooth_w_pelvis_mm either way
    "smooth_w_knee_deg": 2.0,  # knee joints toward the human's sagittal knee flexion in the smoothing, per degree
    # (without them the palm residuals flex one knee and lock the other)
    "knee_sigma_frames": 2.0,  # Gaussian time smoothing (frames) of that knee target
    # elbow posture rows of the smoothing (tasks/hoi/elbow_rows.py): the elbow swivelled toward the human's upper-arm
    # direction in the arm's palm null space (the palm and the trunk do not move to first order)
    "smooth_w_elbow_cm": 5.0,  # per cm of elbow offset from |E - S| u* (0: rows off)
    "smooth_elbow_free_scale": 0.3,  # weight factor of the elbow rows away from the object (blend 0)
    "smooth_elbow_extra_iters": 2,  # Gauss-Newton iterations added to smooth_iters when the elbow rows are on (the
    # palms converge again after the swivel steps)
    "smooth_elbow_hold_iters": 2,  # ... of which the last ones hold the elbow (the palm rows take out the swivel's drift)
    "smooth_elbow_start_iter": 0,  # the elbow rows from this Gauss-Newton iteration on (0: from the first)
    "smooth_elbow_bind_scale": 0.0,  # elbow row weight factor on frames where pass 2's self-collision rows bind
    # (ramped): a swivel there moves the hands into each other
    # stage 3: pass 3, per-frame IK tracking the smoothed trajectory with the hard rows as CBFs
    "track_w_joint": 300.0,  # per rad, body joints
    "track_w_pelvis": 1000.0,  # per m / rad
    "track_palm_scale": 1.0,  # palm task weight factor in pass 3
    "track_steps": 2,  # IK steps per frame of pass 3 (its hard rows are linearised once per step)
    # free fingers in the whole-body passes (the paper's coupled-finger ablations). "frozen": the fingers stay at the
    # floating solution. "joint": the fingers are QP columns of every per-frame pass and of pass 3 (one joint solve of
    # body and fingers): a finger prior toward the floating fingers, pad points (the hand spheres nearest to the
    # object in the floating solution) toward where the floating solution has them relative to the object, and a
    # hard hand-object barrier (hand spheres outside the object's plane-reduced convex parts); the body's
    # whole-trajectory smoothing is unchanged and the fingers are smoothed apart (smooth_fingers). "track": the same
    # rows in pass 3 only. With either, stage 4 (feedback, rest hold) runs on the smoothed trajectory before pass 3,
    # so pass 3 solves the hands against the object's final pose
    "finger_mode": "frozen",
    "joint_w_finger": 10.0,  # per rad: finger prior toward the floating fingers (per-frame passes)
    "joint_pads": 8,  # pad points per hand
    "joint_w_pad": 300.0,  # per m and pad point
    "joint_pad_near_mm": 3.0,  # pad weight 1 where the floating pad sphere is this close to the object (gap) ...
    "joint_pad_far_mm": 15.0,  # ... 0 from this far
    "joint_pad_sigma_frames": 2.0,  # time smoothing of the pad weights
    "joint_palm_scale": 1.0,  # palm weight factor on contact frames (the contact blend) in the passes with free fingers
    "joint_obj_rows": 24,  # hand-object barrier rows (closest hand spheres per step)
    "joint_obj_allow_mm": 2.0,  # a hand sphere may enter the object's parts this far (the self-collision spheres are
    # inflated relative to the hand mesh)
    "joint_obj_gain": 10.0,  # CBF gain of the barrier (1/s; None: the self-collision rows')
    "joint_obj_penalty": None,  # its elastic penalty (None: the self-collision rows')
    "joint_obj_spheres": "fingers",  # barrier spheres: "fingers" (the finger links') or "hand" (also the palm's,
    # which ride on the wrist link: only the arm and body can move them)
    "joint_obj_columns": "fingers",  # barrier rows act on the "fingers" only (the fingers give way) or on "all"
    # velocity columns
    "joint_w_finger_vel": 3.0,  # per rad: finger damping toward the previous frame's fingers (free-finger passes)
    "joint_smooth_finger_acc": 0.3,  # per rad/s^2, finger smoothing ("joint")
    "joint_smooth_finger_prior": 5.0,  # per rad, toward the per-frame fingers
    "track_w_finger": 30.0,  # per rad, pass 3 with free fingers: toward the smoothed ("joint") / floating ("track") fingers
    # head phases (stage 1 corrected after pass 2)
    "head_relation": True,  # the object where the human's is relative to the head, scaled, on head phases
    "head_near_m": 0.20,  # the human's object this close to the head joint: full head-relative placement
    "head_far_m": 0.30,  # ... ramped to none at this distance
    "head_sigma_frames": 2.0,
    "head_clearance_m": 0.003,  # the object kept this far outside the robot head's convex pieces
    "head_max_offset_m": 0.08,  # cap of the head-relative object offset (the arm's reach)
    "head_max_push_m": 0.12,  # a larger push out of the head: the object does not fit the robot head, no head relation
    "head_fit_median_m": 0.03,  # ... or a median push (head phases) above this
    "head_rounds": 2,  # re-solves that restore the head clearance after the body leaned toward the object
    "head_repush_resolve_mm": 10.0,  # a re-push of the object out of the head below this only moves the palm targets
    # (the smoothing and pass 3 follow them); a larger one also repeats the per-frame pass
    "head_pin_pos_weight": 1000.0,  # head phases: the torso held where the object was placed against the head
    "head_pin_rot_weight": 300.0,
    "head_pin_sigma_frames": 4.0,  # time smoothing of the pin's target (frames)
    "smooth_w_head_mm": 10.0,  # the same pin in the smoothing (per mm of torso position)
    "head_hull_points": 200,  # convex-hull vertices kept per object piece for the head barrier
    "head_robot_hull_points": 200,  # ... and per piece of the robot head (None: every vertex of its hull; a
    # farthest-point subset moves the hull in by under 1 mm)
    "head_slabs": 6,  # the robot head in the barrier as this many convex pieces: slices of its mesh across the torso's
    # up axis, one hull each (1: one hull, as wide as the head's widest part at every height)
    "object_topology": True,  # stage 1b: the held object placed where its interaction mesh with the robot body
    # (no hands: pelvis, torso, head, shoulders, elbows, hips, knees, ankles; the table's corners) keeps the human's
    # Laplacian coordinates (x s), the body from a solve without palm targets (HandFirstMethod.topology_offset)
    "topo_object_points": 40,  # object surface points in the mesh (farthest-point subset of the parts' hull points)
    "topo_decay_k": 5.0,  # edge weights exp(-k d) (1/m) of the Laplacian
    "topo_reg": 0.005,  # pull of the offset toward the stage-1 placement (per Laplacian row weight sum)
    "topo_sigma_frames": 3.0,  # time smoothing of the offset (frames)
    "topo_max_m": 0.25,  # cap of the offset's norm
    "topo_lift_m": (0.01, 0.04),  # the offset ramps in as the human's object rises this far above its support
    "topo_head": True,  # the head in the mesh: the standard skeleton's head points fitted to the robot head
    # (head_fit.py); False: no head points
    "head_anchor": "eyes",  # head-relative placement from the eyes ("eyes") or the head joint onto the head centre
    # ("centre")
    "head_turn": 1.0,  # head phases: fraction of the object's turn with the robot head (HandFirstMethod.head_turn); 0: off
    "head_offset_sigma_frames": 6.0,  # time smoothing of the whole head-phase object offset (frames; 0: off)
    "head_clear_sigma_frames": 6.0,  # time smoothing of the head clearance shift (frames)
    # stage 4
    "rest_speed_mps": 0.01,  # rest hold: the human object slower than this (m/s) is held still
    "feedback": "shift",  # stage 4: "shift" (a held object follows the achieved palms) or "none"
    # head stillness rows of the smoothing (tasks/hoi/head_still.py); smooth_w_head_vel 0 and
    # smooth_head_still_arm_acc 1 turn them off
    "smooth_w_head_vel": 200.0,  # robot head point moves with s x human head where that is still, per m/s
    "smooth_head_still_mps": 0.05,  # human head slower than this (scaled, m/s): full head-velocity row
    "smooth_head_moving_mps": 0.10,  # ... ramped to none at this speed
    "smooth_head_still_arm_acc": 1.1,  # arm-joint acceleration weight factor on those still frames (1 = off)
}


# ---------------------------------------------------------------------------------------------- robot
# Everything robot-specific comes from the robot's configs: the hand and the body from the HOI robot
# config (configs/robots/<robot>.json), the frames, the torso, the hip centre and the leg chains from
# the body's locomotion config, the feet from the body's end effectors, the head from the evaluation
# model (evaluation.head_mesh, as the evaluator). The method settings are the same on every robot.
HUMAN_MODEL = "smplx"  # the HOI clips' body model
TORSO_HUMAN_JOINT = "spine3"  # the locomotion frame tracking this human joint is the robot torso
FOOT_EFFECTORS = ("left_foot", "right_foot")


def robot_settings(robot: str) -> dict[str, str]:
    """The robot-configuration settings of a humanoid-with-hands ``robot``: ``hand`` (its hand) and
    ``body_config`` (the locomotion config ``smplx_to_<its body>``)."""
    from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig

    hoi = HOIRobotConfig.load(robot)
    return {"hand": hoi.hand, "body_config": f"{HUMAN_MODEL}_to_{hoi.body}"}


def load_body_config(body_config: str) -> Any:
    """The locomotion config named by the ``body_config`` setting (``smplx_to_unitree_g1``)."""
    from extreme_motion_retargeting.tasks.locomotion.config import load_locomotion_config

    human, _, body_robot = str(body_config).partition("_to_")
    return load_locomotion_config(human, body_robot) if body_robot else load_locomotion_config(body_config)


def torso_link(lcfg: Any) -> str:
    """The robot torso: the link of the locomotion frame that tracks the human ``spine3`` (G1 / H2: ``torso_link``)."""
    links = [f.robot for f in lcfg.frames if f.human == TORSO_HUMAN_JOINT]
    if len(links) != 1:
        raise ValueError(f"{lcfg.name}: {len(links)} frames track {TORSO_HUMAN_JOINT}, the torso needs one")
    return links[0]


def foot_links(model_config: Any) -> tuple[str, str]:
    """(left, right) foot links: the foot end effectors' links (G1: ankle_roll_link, H2: ankle_pitch_link),
    as the evaluator's foot samples."""
    ee = model_config.end_effectors
    return tuple(model_config.joint_to_child[ee[k].parent_joint] for k in FOOT_EFFECTORS)


def arm_links() -> tuple[str, str, str]:
    """Shoulder, elbow and wrist points of an arm (link suffixes): the evaluator's arm segments
    (``eval.hoi.ROBOT_SEGMENTS``: upper arm shoulder_roll -> elbow, forearm elbow -> wrist_roll)."""
    from extreme_motion_retargeting.eval.hoi import ROBOT_SEGMENTS

    ua, fa = ROBOT_SEGMENTS["upper_arm"], ROBOT_SEGMENTS["forearm"]
    assert ua[1] == fa[0]
    return ua[0], ua[1], fa[1]


# ---------------------------------------------------------------------------------------------- stage 1
def human_leg(body: Any) -> float:
    """Hip -> knee -> ankle length of the rest pose, mean of both legs (the evaluator's ``s`` uses it)."""
    return float(np.mean([np.linalg.norm(body.rest_point(f"{sd}_knee") - body.rest_point(f"{sd}_hip"))
                          + np.linalg.norm(body.rest_point(f"{sd}_ankle") - body.rest_point(f"{sd}_knee"))
                          for sd in ("left", "right")]))


def hull_points(part: Any) -> np.ndarray:
    """``[H, 3]`` the part's vertices that lie on its convex hull, in mesh order (computed once per
    part and kept on it). The lowest point of a posed part is one of them, so the per-frame searches
    below run over a few hundred points instead of the whole mesh (20,000-50,000 vertices)."""
    pts = part.__dict__.get("_hull_points")
    if pts is None:
        from scipy.spatial import ConvexHull, QhullError

        v = np.asarray(part.vertices, dtype=np.float64)
        try:
            pts = v[np.sort(ConvexHull(v).vertices)]
        except (QhullError, ValueError):  # a flat or degenerate mesh: every vertex
            pts = v
        part.__dict__["_hull_points"] = pts
    return pts


def lowest_points(clip: HOIInput) -> np.ndarray:
    """``[T]`` height of the object's lowest vertex (over all parts) in the human scene."""
    low = np.full(clip.num_frames, np.inf)
    for part in clip.parts:
        P = part.poses
        z = np.einsum("tj,vj->tv", P[:, 2, :3], hull_points(part)) + P[:, 2, 3, None]
        low = np.minimum(low, z.min(axis=1))
    return low


def lowest_vertices(parts: Any, poses: np.ndarray) -> np.ndarray:
    """``[T, 3]`` lowest vertex (over all parts) per frame; ``poses [T, P, 4, 4]``."""
    best = None
    for j, part in enumerate(parts):
        pts = hull_points(part)
        z = np.einsum("tj,vj->tv", poses[:, j, 2, :3], pts) + poses[:, j, 2, 3, None]  # heights only
        low = np.einsum("tij,tj->ti", poses[:, j, :3, :3], pts[np.argmin(z, axis=1)]) + poses[:, j, :3, 3]
        best = low if best is None else np.where((low[:, 2] < best[:, 2])[:, None], low, best)
    return best


def support_heights(clip: HOIInput, scene: SceneMap, xy: np.ndarray) -> np.ndarray:
    """``[T]`` support height under robot-world points ``xy [T, 2]``: the scaled table's top where the
    point is over its plate, else the floor (0)."""
    if clip.table_poses is None or clip.table_vertices is None:
        return np.zeros(len(xy))
    tab = scene.poses(clip.table_poses)
    tv = clip.table_vertices * scene.scale
    lo, hi = tv.min(0), tv.max(0)
    thin = int(np.argmin(hi - lo))
    top = (tv @ tab[0, :3, :3].T + tab[0, :3, 3])[:, 2].max()
    loc = np.einsum("tji,tj->ti", tab[:, :3, :3], np.c_[xy, np.full(len(xy), top)] - tab[:, :3, 3])
    keep = [k for k in range(3) if k != thin]
    over = np.all((loc[:, keep] >= lo[keep]) & (loc[:, keep] <= hi[keep]), axis=1)
    return np.where(over, top, 0.0)


def rest_hold(clip: HOIInput, obj_poses: np.ndarray, speed: float, ramp: int = 4
              ) -> tuple[np.ndarray | None, dict[str, Any]]:
    """``[T, 3]`` the translation that holds the robot's object still where the human's rests (its speed
    below ``speed`` m/s between two frames): on each run the object sits at the run's mean
    position, ramped in and out over ``ramp`` frames outside the run. The head placement, the clearance
    pushes and the palms' feedback otherwise move an object the human holds still."""
    ho = clip.object_poses[:, :3, 3]
    fps = float(clip.fps)
    T = len(ho)
    v = np.linalg.norm(np.diff(ho, axis=0), axis=1) * fps
    rest = np.zeros(T, bool)
    rest[1:] |= v < speed
    rest[:-1] |= v < speed
    out = np.zeros((T, 3))
    w = np.zeros(T)
    runs = np.flatnonzero(np.diff(np.r_[0, rest.astype(int), 0]))
    n = 0
    for a, b in zip(runs[::2], runs[1::2]):
        if b - a < 2:
            continue
        n += 1
        p = obj_poses[a:b, :3, 3]
        out[a:b] = p.mean(0) - p
        w[a:b] = 1.0
        for k in range(1, ramp + 1):  # ramps: the run's end offsets fade out
            f = 1.0 - k / (ramp + 1)
            if a - k >= 0 and w[a - k] < f:
                out[a - k] = f * out[a]
                w[a - k] = f
            if b - 1 + k < T and w[b - 1 + k] < f:
                out[b - 1 + k] = f * out[b - 1]
                w[b - 1 + k] = f
    if n == 0:
        return None, {}
    return out, {"rest_hold_runs": n, "rest_hold_frames": int((w == 1).sum()),
                 "rest_hold_mm_max": float(1e3 * np.linalg.norm(out, axis=1).max())}


def support_lift(clip: HOIInput, scene: SceneMap, delta: np.ndarray, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T]`` the lift that keeps the object (placed by ``delta``) ``lift_margin`` above its support where
    it is below it (0 elsewhere): :func:`place_object`'s rule, after a later offset."""
    lowest = lowest_vertices(clip.parts, moved(clip.part_poses(), delta))
    lift = np.maximum(0.0, support_heights(clip, scene, lowest[:, :2]) + lift_margin - lowest[:, 2])
    lift[lift <= lift_margin + 1e-9] = 0.0
    return lift


def rotated_clip(clip: HOIInput, E: np.ndarray) -> HOIInput:
    """The clip with its (single-part, rigid) object moved by the world transforms ``E [T, 4, 4]``; the
    part's cached hulls (part frame) are kept."""
    import dataclasses

    from extreme_motion_retargeting.tasks.hoi.types import ObjectPart

    O = E @ clip.object_poses
    part = clip.parts[0]
    new = ObjectPart(part.name, part.vertices, part.faces, E @ part.poses)
    new.__dict__.update({k: v for k, v in part.__dict__.items() if k.startswith("_")})
    return dataclasses.replace(clip, object_poses=O, parts=[new])


def place_object(clip: HOIInput, scene: SceneMap, lift_margin: float = 5e-4) -> np.ndarray:
    """``[T, 3]`` world translation added to every part of the human's object (stage 1).

    The object's centre is mapped horizontally by the scene map and its lowest point vertically,
    so the object (real size) keeps ``s`` times the human's gap to its support; where that gap is
    negative (the human's object sinks into the table, e.g. a stapler pressed down) the object is
    lifted to ``lift_margin`` above its support (table top over the plate, else the floor)."""
    s = scene.scale
    off = np.asarray(scene.offset, dtype=np.float64)
    p = clip.object_poses[:, :3, 3]
    target = scene.points(p)
    low = lowest_points(clip)
    target[:, 2] = s * low + off[2] + (p[:, 2] - low)  # lowest point -> s L + off_z, centre above it as the human's
    delta = target - p
    lowest = lowest_vertices(clip.parts, moved(clip.part_poses(), delta))
    lift = np.maximum(0.0, support_heights(clip, scene, lowest[:, :2]) + lift_margin - lowest[:, 2])
    lift[lift <= lift_margin + 1e-9] = 0.0  # only where the object really sinks
    delta[:, 2] += lift
    return delta


def moved(T: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Poses ``[T, ..., 4, 4]`` translated by ``delta [T, 3]`` (rotation kept)."""
    out = np.array(T, dtype=np.float64, copy=True)
    shape = (len(delta),) + (1,) * (out.ndim - 3) + (3,)
    out[..., :3, 3] += delta.reshape(shape)
    return out


def hand_object_distance(clip: HOIInput, side: str, frames: np.ndarray | None = None,
                         upper: float = np.inf) -> np.ndarray:
    """``[T]`` distance (m) from the human hand (MANO vertices) to the object's vertices (all parts).
    ``frames`` (bool ``[T]``): only those frames are measured, the others get ``inf``; ``upper``: a
    distance beyond it is returned as ``inf`` (the tree search stops early). Both leave
    :func:`distance_blend` of the result unchanged when ``upper`` is its ``far`` and the skipped
    frames do not need it."""
    from scipy.spatial import cKDTree

    V = np.asarray(clip.hands[side].vertices, dtype=np.float64)[:, ::4]  # every 4th MANO vertex
    out = np.full(len(V), np.inf)
    sel = np.arange(len(V)) if frames is None else np.flatnonzero(frames)
    if not len(sel):
        return out
    rows = np.arange(len(sel))
    for part in clip.parts:
        tree = part.__dict__.get("_vertex_tree")
        if tree is None:
            tree = part.__dict__["_vertex_tree"] = cKDTree(part.vertices)
        P = part.poses[sel]
        L = np.einsum("tvj,tji->tvi", V[sel] - P[:, None, :3, 3], P[:, :3, :3])
        # The per-frame minimum, exactly, from fewer tree searches: the distance to the vertices' box
        # bounds each hand vertex's distance from below; the vertex nearest the box gives an upper
        # bound ``ub`` of the frame's minimum; only vertices whose lower bound is within ``ub`` (1 nm of
        # round-off) can reach it. Those are searched in groups of similar ``ub`` with that bound (a
        # tighter bound prunes the search; a vertex beyond it is not the minimum), so every frame's
        # minimum comes from the same tree query of the same point as a search over every vertex.
        lb = np.linalg.norm(np.maximum(tree.mins - L, 0.0) + np.maximum(L - tree.maxes, 0.0), axis=2)  # [t, v]
        v0 = np.argmin(lb, 1)
        best, _ = tree.query(L[rows, v0], distance_upper_bound=upper)
        ub = np.minimum(best, upper)
        cand = lb <= ub[:, None] + 1e-9
        cand[rows, v0] = False
        t_, v_ = np.nonzero(cand)
        if len(t_):
            b = ub[t_]
            group = np.searchsorted(np.quantile(b, np.linspace(0.0, 1.0, 17)[1:-1]), b)
            for g in np.unique(group):
                m = group == g
                d, _ = tree.query(L[t_[m], v_[m]], distance_upper_bound=min(upper, float(b[m].max()) + 1e-9))
                np.minimum.at(best, t_[m], d)
        out[sel] = np.minimum(out[sel], best)
    return out


def distance_blend(dist: np.ndarray, near: float, far: float) -> np.ndarray:
    """1 within ``near`` (m) of the object, a cosine ramp to 0 at ``far``."""
    x = np.clip((np.asarray(dist) - near) / max(far - near, 1e-9), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


def smooth_poses(T: np.ndarray, sigma: float) -> np.ndarray:
    """Poses ``[T, 4, 4]`` smoothed in time: positions by a Gaussian of ``sigma`` frames, rotations
    likewise as sign-aligned quaternions (renormalised)."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    if sigma <= 0:
        return np.array(T, copy=True)
    out = np.array(T, dtype=np.float64, copy=True)
    out[:, :3, 3] = gaussian_filter1d(T[:, :3, 3], sigma, axis=0, mode="nearest")
    qt = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    for t in range(1, len(qt)):
        if qt[t] @ qt[t - 1] < 0:
            qt[t] = -qt[t]
    qt = gaussian_filter1d(qt, sigma, axis=0, mode="nearest")
    out[:, :3, :3] = Rotation.from_quat(qt / np.linalg.norm(qt, axis=1, keepdims=True)).as_matrix()
    return out


def blend_rotations(R0: np.ndarray, R1: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``[T, 3, 3]``: ``R0`` rotated toward ``R1`` by the fraction ``w [T]`` (geodesic)."""
    from scipy.spatial.transform import Rotation

    rel = Rotation.from_matrix(np.einsum("tji,tjk->tik", R0, R1)).as_rotvec() * np.asarray(w)[:, None]
    return np.einsum("tij,tjk->tik", R0, Rotation.from_rotvec(rel).as_matrix())


def smooth_off_contact(P: np.ndarray, contact: np.ndarray, ramp: int, pos_sigma: float, rot_sigma: float) -> np.ndarray:
    """Palm targets ``P [T, 4, 4]`` smoothed in time (world frame) off contact: position by ``pos_sigma``
    frames, rotation by ``rot_sigma``, blended in by ``1 - contact_blend(contact, ramp)`` so contact frames
    keep ``P``."""
    if pos_sigma <= 0 and rot_sigma <= 0:
        return P
    c = contact_blend(contact, ramp)
    out = np.array(P, dtype=np.float64, copy=True)
    if pos_sigma > 0:
        out[:, :3, 3] = c[:, None] * P[:, :3, 3] + (1 - c[:, None]) * smooth_poses(P, pos_sigma)[:, :3, 3]
    if rot_sigma > 0:
        out[:, :3, :3] = blend_rotations(P[:, :3, :3], smooth_poses(P, rot_sigma)[:, :3, :3], 1 - c)
    return out


def contact_blend(mask: np.ndarray, ramp: int) -> np.ndarray:
    """``[T]`` in [0, 1]: 1 on contact frames, a cosine ramp over ``ramp`` frames to 0 away from them."""
    mask = np.asarray(mask, dtype=bool)
    T = len(mask)
    if not mask.any():
        return np.zeros(T)
    idx = np.flatnonzero(mask)
    d = np.abs(np.arange(T)[:, None] - idx[None]).min(1).astype(np.float64)
    if ramp <= 0:
        return (d == 0).astype(np.float64)
    x = np.clip(d / (ramp + 1), 0.0, 1.0)
    return 0.5 + 0.5 * np.cos(np.pi * x)


# ---------------------------------------------------------------------------------------------- stage 3
# Block sizes of the smoothing's per-frame loops (linearisation, self-collision rows): their outputs are
# large (60 kB per frame), so a clip takes the smallest block that holds it (solvers/block_programs.py).
LIN_BLOCKS = (64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 640, 768, 896, 1024)


# Slot counts of the selected self-collision link pairs (BodyStage._sc_slots), per block size. Steps of about
# 1/8: an unused slot still costs its block of sphere distances in every IK step.
SC_SLOT_SIZES = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192,
                 224, 256, 320, 384, 448, 512)
SC_FAR = 1.0e3  # h (m) of an unused slot's row
FINGER_MODES = ("frozen", "track", "joint")  # setting finger_mode (see DEFAULTS)
# frame keys of the free-finger rows (finger_mode "joint" / "track")
JOINT_KEYS = ("fingers_track", "pad_frame", "pad_local", "pad_target", "pad_w", "obj_planes")


def _frax_parts():
    """frax subclasses (built on first use so that importing this module does not import JAX)."""
    global _FRAX
    if "_FRAX" in globals():
        return _FRAX
    import elastiqp
    import jax
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask
    from frax.ik.solver import SolverInfo, SolverState

    @jax.tree_util.register_static
    class WeightedFrameTask(FrameTask):
        """frax's :class:`FrameTask` with a per-step weight factor per tracked frame (``ref[w_key]``, [n])."""

        def __init__(self, *args: Any, w_key: str = "frame_w", **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.w_key = w_key
            self.rows_per_frame = self.num_rows // len(self.joints)

        def linearize(self, q, ref):
            J, v, w = super().linearize(q, ref)
            return J, v, w * jnp.repeat(ref[self.w_key], self.rows_per_frame)

    @jax.tree_util.register_static
    class ReducedDiffIKSolver(DiffIKSolver):
        """frax's :class:`DiffIKSolver` on a subset ``active`` of the velocity components (the others
        stay 0): the QP keeps those columns only."""

        def __init__(self, robot: Any, tasks: Any, constraints: Any, active: Any, **kwargs: Any) -> None:
            super().__init__(robot, tasks, constraints, **kwargs)
            self.active = np.asarray(active, dtype=np.int64)

        def init(self, q0):
            n = len(self.active)
            return SolverState(q=jnp.asarray(q0, dtype=jnp.float64),
                               qp_warm_start=(jnp.zeros(n), jnp.zeros(self.n_eq), jnp.zeros(self.n_ineq)))

        def solve(self, q, ref, qp_warm_start):
            P, c, G, h, A, b, cost = self._qp(q, ref)
            idx = self.active
            P, c, G = P[idx][:, idx], c[idx], G[:, idx]
            A = None if A is None else A[:, idx]
            result = elastiqp.jax.solve(P, c, G, h, penalty=self.penalty, A=A, b=b, eps_abs=self.solver_tol,
                                        warm_start=qp_warm_start if self.warm_start else None)
            v = jnp.zeros(self.robot.nv, dtype=q.dtype).at[idx].set(result.x)
            return v, (result.x, result.y, result.z), SolverInfo(result.iters, result.converged, cost)

    from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision
    from frax.ik import FloorConstraint, JointLimits
    from frax.utils.spatial_utils import point_jacobians
    from frax.utils.transform_utils import transform_points

    def sphere_jacobians(robot, joint_tfs, jv, jw, spheres):
        """Linear Jacobians ``[n, 3, nv]`` of the collision spheres ``spheres [n]`` (flat sphere indices,
        possibly chosen per step). frax's ``_link_collision_jacobians`` builds the Jacobian of every
        padded sphere slot (``[nv, K, 3, nv]``) and gathers the rows; with rows chosen per step that
        whole table would be computed every step. Same formula, on the chosen spheres only."""
        k = robot.padded_collision_positions.shape[1]
        flat = jnp.asarray(robot.collision_slice_indices)[spheres]
        frame, slot = flat // k, flat % k
        r = jnp.einsum("nab,nb->na", joint_tfs[frame, :3, :3], jnp.asarray(robot.padded_collision_positions)[frame, slot])
        return point_jacobians(jv[frame], jw[frame], r)

    @jax.tree_util.register_static
    class ActiveJointLimits(JointLimits):
        """The rows of a :class:`JointLimits` ``base`` that act on the velocity columns ``active``: a
        row of a frozen joint (the fingers) is all zero in the reduced QP and only takes solver time."""

        def __init__(self, base: Any, active: Any) -> None:
            self.__dict__.update(base.__dict__)
            self.keep = np.flatnonzero(np.abs(np.asarray(base.G)[:, np.asarray(active)]).sum(axis=1) > 0)
            self.num_rows = len(self.keep)

        def rows(self, q, ref):
            G, h = super().rows(q, ref)
            return jnp.asarray(G)[self.keep], h[self.keep]

    @jax.tree_util.register_static
    class LowestFloorSpheres(FloorConstraint):
        """frax's :class:`FloorConstraint` on the ``max_rows`` lowest spheres of ``base`` (None: all),
        with the Jacobians of the kept spheres only (:func:`sphere_jacobians`)."""

        def __init__(self, base: Any, max_rows: int | None) -> None:
            self.__dict__.update(base.__dict__)
            self._set_num_rows(len(self.sphere_idxs), max_rows)

        def rows(self, q, ref):
            joint_tfs = self.robot.joint_to_world_transforms(q)
            pos = self.robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
            h = pos[:, 2] - self.radii[self.sphere_idxs] - self.margin
            keep = self._keep(h)
            jv, jw = self.robot._joint_jacobians(joint_tfs)
            jac = sphere_jacobians(self.robot, joint_tfs, jv, jw, jnp.asarray(self.sphere_idxs)[keep])
            return -jac[:, 2], self.gain * h[keep]

    @jax.tree_util.register_static
    class SlottedLinkPairSelfCollision(LinkPairSelfCollision):
        """:class:`LinkPairSelfCollision` with its dense blocks in groups of one block size each and the
        link pairs given at run time: ``slot_groups`` (name, block size, slots) fixes how many pairs of
        each block size fit (pairs whose two frames have few spheres, the fingers, use small blocks), and
        the pairs' tables come with the reference, ``ref["sc"]`` (``BodyStage._sc_slots``): per group a, b [slots],
        offsets / index [slots, k*k]; ``inverse`` (the slots in link-pair order, unused ones last) and
        ``valid``. An unused slot has offsets of -inf (h = +inf, never among the closest) and gives the
        row ``0 v <= gain * SC_FAR``. One compiled program serves every selection with these slot counts.
        The rows' Jacobians are those of the kept sphere pairs only (:func:`sphere_jacobians`)."""

        def rows(self, q, ref):
            robot, tb = self.robot, ref["sc"]
            joint_tfs = robot.joint_to_world_transforms(q)
            h_min, idx, pos = self.closest_per_link_pair(joint_tfs, tb)
            valid = tb["valid"]
            if self.max_rows is not None:
                top = jax.lax.top_k(-h_min, self.max_rows)[1]
                idx, valid = idx[top], valid[top]
            keep = idx
            pairs = jnp.asarray(robot.sc_pairs)[keep]
            margin = self.margin if np.ndim(self.margin) == 0 else jnp.asarray(self.margin)[keep]
            delta = pos[pairs[:, 1]] - pos[pairs[:, 0]]
            dist = jnp.linalg.norm(delta, axis=-1)
            h_keep = (dist - jnp.asarray(self.radii)[pairs[:, 0]] - jnp.asarray(self.radii)[pairs[:, 1]]
                      - jnp.asarray(robot.sc_tols)[keep] - margin)
            jv, jw = robot._joint_jacobians(joint_tfs)
            rel = (sphere_jacobians(robot, joint_tfs, jv, jw, pairs[:, 1])
                   - sphere_jacobians(robot, joint_tfs, jv, jw, pairs[:, 0]))
            jac = jnp.einsum("pi,pij->pj", delta / dist[:, None], rel)
            return -jnp.where(valid[:, None], jac, 0.0), self.gain * jnp.where(valid, h_keep, SC_FAR)

        def closest_per_link_pair(self, joint_tfs, tb):
            padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)
            pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
            p = padded - joint_tfs[0, :3, 3]
            hs, ids = [], []
            for name, k, slots in self.slot_groups:
                g = tb[name]
                pa, pb = p[g["a"], :k], p[g["b"], :k]
                d2 = (jnp.sum(pa * pa, -1)[:, :, None] + jnp.sum(pb * pb, -1)[:, None, :]
                      - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb))
                h = jnp.sqrt(jnp.maximum(d2, 0.0)).reshape(slots, -1) - g["offsets"]
                arg = jnp.argmin(h, axis=1)
                ids.append(jnp.take_along_axis(g["index"], arg[:, None], axis=1)[:, 0])
                hs.append(jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0])
            back = tb["inverse"]  # the slots in the link-pair order of the selection, unused slots last
            return jnp.concatenate(hs)[back], jnp.concatenate(ids)[back], pos

    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.tasks import Task

    @jax.tree_util.register_static
    class PadPointTask(Task):
        """Collision-sphere centres of the hands (``finger_mode`` "joint" / "track") toward world targets:
        ``ref["pad_frame"] [n]`` (joint index of each point's frame), ``ref["pad_local"] [n, 3]`` (the point
        in that frame), ``ref["pad_target"] [n, 3]`` and per-point weight factors ``ref["pad_w"] [n]``."""

        def __init__(self, robot: Any, n: int, gain: float, weight: float) -> None:
            self.robot, self.n = robot, int(n)
            self.num_rows = 3 * self.n
            self.gain, self.weight = float(gain), float(weight)

        def linearize(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            f = ref["pad_frame"]
            T = tfs[f]
            r = jnp.einsum("kab,kb->ka", T[:, :3, :3], ref["pad_local"])
            jv, jw = self.robot._joint_jacobians(tfs)
            J = point_jacobians(jv[f], jw[f], r)  # [n, 3, nv]
            e = T[:, :3, 3] + r - ref["pad_target"]
            return J.reshape(self.num_rows, -1), (-self.gain * e).reshape(-1), self.weight * jnp.repeat(ref["pad_w"], 3)

    @jax.tree_util.register_static
    class HandPartsBarrier(InequalityConstraint):
        """Hand collision spheres outside the object's convex parts (``finger_mode`` "joint" / "track"):
        ``h = min_parts max_planes (n . x + b) - r + allow >= 0`` (the plane-reduced parts of the floating
        hands, world planes per frame ``ref["obj_planes"] [P, H, 4]``; padding parts are planes that put
        every point outside), a CBF row on the ``max_rows`` closest spheres of ``spheres`` (flat sphere
        indices), along the binding plane's normal."""

        def __init__(self, robot: Any, spheres: Any, allow: float, max_rows: int, gain: float,
                     penalty: float = DEFAULT_PENALTY, columns: Any = None) -> None:
            self.robot = robot
            self.columns = None if columns is None else np.asarray(columns, dtype=np.int64)  # rows on these only
            self.spheres = np.asarray(spheres, dtype=np.int64)
            self.radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)[self.spheres]
            self.allow = float(allow)
            self.num_rows = int(min(max_rows, len(self.spheres)))
            self.gain, self.penalty = float(gain), float(penalty)

        def clearance(self, pos, planes):
            """``h [n]`` of sphere centres ``pos [n, 3]`` and the binding (part, plane) of each."""
            val = jnp.einsum("nk,phk->nph", pos, planes[..., :3]) + planes[..., 3]
            hi = jnp.argmax(val, axis=-1)  # [n, P]
            m = jnp.take_along_axis(val, hi[..., None], axis=-1)[..., 0]
            pi = jnp.argmin(m, axis=-1)  # [n]
            sd = jnp.take_along_axis(m, pi[:, None], axis=-1)[:, 0]
            return sd, pi, jnp.take_along_axis(hi, pi[:, None], axis=-1)[:, 0]

        def rows(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            pos = self.robot._link_collision_positions(tfs)[self.spheres]
            planes = ref["obj_planes"]
            sd, pi, hi = self.clearance(pos, planes)
            h = sd - jnp.asarray(self.radii) + self.allow
            keep = jax.lax.top_k(-h, self.num_rows)[1]
            normal = planes[pi[keep], hi[keep], :3]
            jv, jw = self.robot._joint_jacobians(tfs)
            J = sphere_jacobians(self.robot, tfs, jv, jw, jnp.asarray(self.spheres)[keep])
            G = -jnp.einsum("ki,kij->kj", normal, J)
            if self.columns is not None:
                G = jnp.zeros_like(G).at[:, self.columns].set(G[:, self.columns])
            return G, self.gain * h[keep]

    _FRAX = {"WeightedFrameTask": WeightedFrameTask, "ReducedDiffIKSolver": ReducedDiffIKSolver,
             "PadPointTask": PadPointTask, "HandPartsBarrier": HandPartsBarrier,
             "SlottedLinkPairSelfCollision": SlottedLinkPairSelfCollision, "ActiveJointLimits": ActiveJointLimits,
             "LowestFloorSpheres": LowestFloorSpheres, "FloorConstraint": FloorConstraint, "JointLimits": JointLimits}
    return _FRAX


class _Band:
    """Lower band storage ``ab [u + 1, T n]`` (``ab[i - j, j] = H[i, j]``) of the smoothing's normal
    equations: ``T`` frames of ``n`` unknowns, frames t and t +- 2 coupled. The matrix is assembled
    here directly from its dense per-frame blocks (cheaper than sparse-matrix sums and conversions).
    Bandwidth ``u = 2 n``: blocks (t, t) and (t, t + 1) are dense (offsets up to ``2 n - 1``), the
    acceleration rows couple t and t + 2 on the diagonal only (offset ``2 n``)."""

    def __init__(self, T: int, n: int) -> None:
        self.T, self.n, self.u = T, n, 2 * n
        i, j = np.tril_indices(n)
        self._diag = (i - j, j, i)  # band row, column in the block, row in the block
        i2, j2 = (x.ravel() for x in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
        self._next = (n + j2 - i2, i2, j2)  # block (t, t + 1) entry (i, j): its transpose is in the lower band
        self._cols = n * np.arange(T)

    def blocks(self, Hb: np.ndarray) -> np.ndarray:
        """Band array of the symmetric diagonal blocks ``Hb [T, n, n]``."""
        ab = np.zeros((self.u + 1, self.T * self.n))
        d, j, i = self._diag
        ab[d[None], self._cols[:, None] + j[None]] = Hb[:, i, j]
        return ab

    def next_blocks(self, Hab: np.ndarray) -> np.ndarray:
        """Band array of the blocks ``Hab [T - 1, n, n]`` at (t, t + 1) and their transposes at (t + 1, t)."""
        ab = np.zeros((self.u + 1, self.T * self.n))
        d, i, j = self._next
        ab[d[None], self._cols[:-1, None] + i[None]] = Hab[:, i, j]
        return ab

    def assemble(self, static: np.ndarray, Hd: np.ndarray, Hn: np.ndarray | None = None) -> np.ndarray:
        """A new band array: ``static`` plus the diagonal blocks ``Hd [T, n, n]`` and (if given) the
        blocks ``Hn [T - 1, n, n]`` at (t, t + 1); one pass over the band instead of one per term."""
        T, n = self.T, self.n
        ab = static.copy()
        A = ab.reshape(self.u + 1, T, n)  # band row, frame, column in the frame's block (a view)
        for d in range(n):  # the blocks' sub-diagonals: slices (cheaper than index arrays)
            A[d, :, :n - d] += np.diagonal(Hd, -d, 1, 2)
        if Hn is not None:
            for off in range(1 - n, n):  # entry (i, i + off) of block (t, t + 1) is at band row n + off
                A[n + off, :T - 1, max(0, -off):max(0, -off) + n - abs(off)] += np.diagonal(Hn, off, 1, 2)
        return ab

    def sparse(self, H: Any) -> np.ndarray:
        """Band array of a sparse symmetric matrix (its lower entries within the band)."""
        L = H.tocoo()
        keep = (L.row >= L.col) & (L.row - L.col <= self.u)
        ab = np.zeros((self.u + 1, H.shape[0]))
        np.add.at(ab, (L.row[keep] - L.col[keep], L.col[keep]), L.data[keep])
        return ab


def _normal(J: np.ndarray, w2: Any, r: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Per-frame normal-equation blocks of weighted rows: ``J^T W J [T, n, n]`` and ``J^T W r [T, n]`` for
    rows ``J [T, ..., n]``, squared weights ``w2`` (broadcast to ``[T, ...]``) and residuals ``r [T, ...]``
    (matrix products: BLAS, where a three-operand einsum loops)."""
    T, n = J.shape[0], J.shape[-1]
    A = J.reshape(T, -1, n)
    WA = (A * np.broadcast_to(w2, J.shape[:-1]).reshape(T, -1, 1)).transpose(0, 2, 1)
    return np.matmul(WA, A), None if r is None else np.matmul(WA, r.reshape(T, -1, 1))[:, :, 0]


def _active_rows(J: np.ndarray, on: np.ndarray, w2: float, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Normal-equation blocks of the one-sided rows that are on: ``sum_p w2 J_p^T J_p [T, n, n]`` and
    ``sum_p w2 J_p^T r_p [T, n]`` over the rows ``on [T, P]`` of ``J [T, P, n]`` with residuals ``r [T, P]``.
    The dense sums over every row with the weight ``on * w2`` (rows that are off add zeros there), at
    the cost of the few rows that are on (170 floor points per frame, a handful on)."""
    T, _, n = J.shape
    H, g = np.zeros((T, n, n)), np.zeros((T, n))
    t, p = np.nonzero(on)
    if len(t):
        B = J[t, p]
        A = B * w2  # [m, n], rows in (t, p) order
        first = np.flatnonzero(np.r_[True, t[1:] != t[:-1]])  # one run of rows per frame that has any
        H[t[first]] = np.add.reduceat(A[:, :, None] * B[:, None, :], first, axis=0)
        g[t[first]] = np.add.reduceat(A * r[t, p][:, None], first, axis=0)
    return H, g


class BodyStage:
    """Stage 3: the whole robot follows the palm targets, the fingers frozen or free (``finger_mode``; see
    the module docstring). Built once per process; its compiled programs work on blocks of frames
    (:mod:`extreme_motion_retargeting.solvers.block_programs`), so they serve every clip length."""

    def __init__(self, robot: str, cfg: dict[str, Any], head_centre: Any = None, fixed_joints: Any = ()) -> None:
        """``head_centre``: the robot head point in the torso frame (the head-phase pin holds it).
        ``fixed_joints``: body joints left out of the solve (held at the default configuration, 0;
        H2: its two head joints, so the head stays rigid on the torso as the G1 head)."""
        from extreme_motion_retargeting.robots.hoi_robot import HOIRobotConfig, hand_joints
        from extreme_motion_retargeting.tasks.locomotion import LocomotionRetargeter
        import dataclasses

        if cfg.get("body_config") is None:  # the robot's (HandFirstMethod resolves it; DEFAULTS as given)
            cfg = {**cfg, "body_config": robot_settings(robot)["body_config"]}
        self.cfg = cfg
        lcfg = load_body_config(cfg["body_config"])
        self.torso_link = torso_link(lcfg)

        if float(cfg["elbow_pos_weight"]) > 0:  # elbow position (scaled human elbow): the swivel the palms leave free
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                dataclasses.replace(f, pos_weight=float(cfg["elbow_pos_weight"])) if f.robot.endswith("_elbow_link") else f
                for f in lcfg.frames))
        if cfg.get("pelvis_pos_weight") is not None:
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                dataclasses.replace(f, pos_weight=float(cfg["pelvis_pos_weight"])) if f.robot == "pelvis" else f
                for f in lcfg.frames))
        if cfg.get("torso_rot_weight") is not None:
            lcfg = dataclasses.replace(lcfg, frames=tuple(
                dataclasses.replace(f, rot_weight=float(cfg["torso_rot_weight"])) if f.robot == self.torso_link else f
                for f in lcfg.frames))
        cl_over = {k: float(cfg[k]) for k in ("plant_weight", "no_slip_weight") if cfg.get(k) is not None}
        if cl_over:  # stance feet drawn to the floor and held (the palms pull the body)
            lcfg = dataclasses.replace(lcfg, contact_lock=dataclasses.replace(lcfg.contact_lock, **cl_over))
        over = {k: float(cfg[k]) for k in ("sigma_rot", "sigma_pos") if cfg.get(k) is not None}
        if over:
            lcfg = dataclasses.replace(lcfg, **over)
        self.hoi_cfg = HOIRobotConfig.load(robot)
        # the robot by name: the retargeter loads it once, with the config's extra self-collision pairs
        # (a model loaded here first is loaded a second time when those pairs are missing from it)
        self.loco = LocomotionRetargeter(robot, config=lcfg, self_collision=True)
        self.model = self.loco.model
        self.robot = self.model.robot
        names = list(self.model.joint_names)
        self.joint_names = names
        self.finger_joints = {s: [names.index(j) for j in hand_joints(robot, s)] for s in SIDES}
        fingers = sorted(self.finger_joints["right"] + self.finger_joints["left"])
        self.fixed_joints = tuple(fixed_joints)
        fixed = set(fingers) | {names.index(j) for j in self.fixed_joints}
        nvf = self.robot.nv_floating
        self.finger_q = np.array(fingers) + self.robot.nq_floating  # q indices
        self.active = np.array([i for i in range(self.robot.nv) if i < nvf or (i - nvf) not in fixed])
        self.finger_mode = str(cfg.get("finger_mode", "frozen"))
        if self.finger_mode not in FINGER_MODES:
            raise ValueError(f"hand_first finger_mode {self.finger_mode!r}: one of {FINGER_MODES}")
        # finger modes "joint" / "track": the fingers are QP columns too (the body's fixed joints stay out)
        body_fixed = {names.index(j) for j in self.fixed_joints}
        self.active_joint = np.array([i for i in range(self.robot.nv) if i < nvf or (i - nvf) not in body_fixed])
        self.finger_v = np.array(fingers) + nvf  # velocity indices, the order of ``finger_q``
        self.hand_spheres = self._hand_spheres()
        self.foot_links = foot_links(self.model.config)
        self.head_centre = np.zeros(3) if head_centre is None else np.asarray(head_centre, dtype=np.float64)
        self._build()
        # the programs that hold a selection of self-collision pairs are dropped, oldest first, when the
        # process's memory mappings run short (several clips in one process; solvers/block_programs.py)
        self._compiled: ProgramCache = ProgramCache(lambda key: key[0] in ("sc", "track", "lin") and key[1] is not None)
        self._slot_sc: dict[Any, Any] = {}  # slot counts -> constraint (:meth:`_sc_slots`)

    def _build(self) -> None:
        from extreme_motion_retargeting.tasks.locomotion.constraints import LinkPairSelfCollision

        F = _frax_parts()
        cfg, loco = self.cfg, self.loco
        old = loco.solver
        gain = float(cfg["palm_gain"] if cfg["palm_gain"] is not None else loco.config.gain)
        wrist = [self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES]
        mounts = np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES])
        palm = F["WeightedFrameTask"](self.robot, wrist, gain_pos=gain, gain_rot=gain,
                                      weight_pos=float(cfg["palm_pos_weight"]), weight_rot=float(cfg["palm_rot_weight"]),
                                      pos_key="palm_pos", rot_key="palm_rmat", offsets=mounts, w_key="palm_w")
        torso = self.model.link_joint_index(self.torso_link)
        self.torso_joint = torso
        hoff = np.eye(4)[None].copy()
        hoff[0, :3, 3] = self.head_centre
        head = F["WeightedFrameTask"](self.robot, [torso], gain_pos=gain, gain_rot=gain,
                                      weight_pos=float(cfg["head_pin_pos_weight"]), weight_rot=float(cfg["head_pin_rot_weight"]),
                                      pos_key="head_pos", rot_key="head_rmat", offsets=hoff, w_key="head_w")
        self.palm_task, self.head_task = palm, head
        self.tasks = tuple(old.tasks) + (head, palm)
        self.sc = next((c for c in old.constraints if isinstance(c, LinkPairSelfCollision)), None)
        self.sc_max_rows = None if self.sc is None else self.sc.max_rows
        if self.sc is not None and cfg["sc_hand_hand_margin_m"] is not None:
            # sphere pairs between the two hands (palm spheres ride on the wrist yaw links) get their own
            # margin: the evaluator allows 5 mm of hand-hand overlap, and two hands on one small object
            # need the room the config's margin (on inflated spheres) takes away
            from extreme_motion_retargeting.robots.hoi_robot import hand_links

            K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
            frame = np.asarray(self.robot.collision_slice_indices) // K
            side_of = np.full(self.robot.nv, -1)
            for k, side in enumerate(SIDES):
                side_of[self.model.link_joint_index(self.hoi_cfg.mount_parent(side))] = k
                for link in hand_links(self.hoi_cfg, side):
                    try:
                        side_of[self.model.link_joint_index(link)] = k
                    except (KeyError, ValueError):
                        pass
            pairs = np.asarray(self.robot.sc_pairs)
            sa, sb = side_of[frame[pairs[:, 0]]], side_of[frame[pairs[:, 1]]]
            hh = (sa >= 0) & (sb >= 0) & (sa != sb)
            margin = np.broadcast_to(np.asarray(self.sc.margin, dtype=np.float64), (len(pairs),)).copy()
            margin[hh] = float(cfg["sc_hand_hand_margin_m"])
            self.sc = LinkPairSelfCollision(self.robot, max_rows=self.sc_max_rows, gain=self.sc.gain,
                                            penalty=self.sc.penalty, margin=margin)
        hard = tuple(c for c in old.constraints if not isinstance(c, LinkPairSelfCollision))
        if self.finger_mode != "frozen":  # the fingers' joint-limit rows too (built first: the capped call sets _floor_cap)
            self.base_constraints_j = self._hard_rows(hard, capped=True, active=self.active_joint)
            self.full_constraints_j = self._hard_rows(hard, capped=False, active=self.active_joint)
        self.base_constraints = self._hard_rows(hard, capped=True)  # joint limits and floor rows of the per-frame passes
        self.full_constraints = self._hard_rows(hard, capped=False)  # ... with every floor row (the fallback)
        self.full_rows = self._floor_cap is None  # this clip is solved with every floor row
        self.regularization = old.regularization
        self.solver_tol = old.solver_tol
        if self.sc is not None:
            self._link_spheres()
            # pairs of a wrist yaw link (it carries the palm spheres) and a link of its own hand: with the
            # fingers frozen nothing the body does changes them, so their rows only take QP rows
            from extreme_motion_retargeting.robots.hoi_robot import hand_links

            a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
            fixed = np.zeros(len(a), bool)
            for side in SIDES:
                w = self.model.link_joint_index(self.hoi_cfg.mount_parent(side))
                own = []
                for link in hand_links(self.hoi_cfg, side):
                    try:
                        own.append(self.model.link_joint_index(link))
                    except (KeyError, ValueError):
                        pass  # the palm (fixed to the wrist): no frame of its own
                own = np.asarray(own)
                fixed |= ((a == w) & np.isin(b, own)) | ((b == w) & np.isin(a, own)) | (np.isin(a, own) & np.isin(b, own))
            self.sc_controllable = ~fixed
            self._pair_tables: dict[int, tuple] = {}
            self._padded_radii = None
            n_pairs = len(np.asarray(self.robot.sc_pairs))  # the largest tolerance + margin of a sphere pair
            self._sc_extra = float(np.max(np.asarray(self.robot.sc_tols, dtype=np.float64)
                                          + np.broadcast_to(np.asarray(self.sc.margin, dtype=np.float64), (n_pairs,))))
        if self.finger_mode != "frozen":
            from frax.ik import JointTask

            self.finger_task = JointTask(self.robot, self.finger_v, "fingers", gain=gain, weight=float(cfg["joint_w_finger"]))
            self.track_finger_task = JointTask(self.robot, self.finger_v, "fingers_track", gain=gain,
                                               weight=float(cfg["track_w_finger"]))
            self.pad_task = F["PadPointTask"](self.robot, 2 * int(cfg["joint_pads"]), gain, float(cfg["joint_w_pad"]))
            ref_c = self.sc if self.sc is not None else next(c for c in hard if type(c) is F["FloorConstraint"])
            og, op = cfg["joint_obj_gain"], cfg["joint_obj_penalty"]
            sph = np.concatenate([self.hand_spheres[s] for s in SIDES])
            if cfg["joint_obj_spheres"] == "fingers":
                wl = {self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES}
                sph = sph[~np.isin(self.sphere_layout(sph)[0], sorted(wl))]
            elif cfg["joint_obj_spheres"] != "hand":
                raise ValueError(f"joint_obj_spheres {cfg['joint_obj_spheres']!r}")
            cols = None if cfg["joint_obj_columns"] == "all" else self.finger_v
            self.obj_barrier = F["HandPartsBarrier"](
                self.robot, sph, 1e-3 * float(cfg["joint_obj_allow_mm"]), int(cfg["joint_obj_rows"]),
                float(ref_c.gain if og is None else og), penalty=float(ref_c.penalty if op is None else op), columns=cols)
            self.finger_vel_task = JointTask(self.robot, self.finger_v, "fingers_prev", gain=gain,
                                             weight=float(cfg["joint_w_finger_vel"]))
            self.tasks_joint = self.tasks + (self.finger_task, self.finger_vel_task, self.pad_task)

    def _hand_spheres(self) -> dict[str, np.ndarray]:
        """Flat collision-sphere indices of each hand: the spheres of its links and of the wrist link that
        carries the palm."""
        from extreme_motion_retargeting.robots.hoi_robot import hand_links

        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        frame = np.asarray(self.robot.collision_slice_indices) // K
        out = {}
        for side in SIDES:
            own = {self.model.link_joint_index(self.hoi_cfg.mount_parent(side))}
            for link in hand_links(self.hoi_cfg, side):
                try:
                    own.add(self.model.link_joint_index(link))
                except (KeyError, ValueError):
                    pass
            out[side] = np.flatnonzero(np.isin(frame, sorted(own)))
        return out

    def sphere_layout(self, spheres: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Joint (frame) index and frame-local centre of the flat collision spheres ``spheres``."""
        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        flat = np.asarray(self.robot.collision_slice_indices)[np.asarray(spheres)]
        return flat // K, np.asarray(self.robot.padded_collision_positions, dtype=np.float64)[flat // K, flat % K]

    @staticmethod
    def _jkey(frames: dict, fingers_free: bool) -> tuple:
        """Program-key suffix of a pass: with free fingers the object's piece count (the planes' shape, which
        is in the program)."""
        return ("joint", int(np.shape(frames["obj_planes"])[1])) if fingers_free else ()

    def _cons(self, full: bool, fingers_free: bool) -> tuple:
        """Hard rows of a per-frame pass: the body's, or with free fingers the fingers' joint limits too and
        the hand-object barrier."""
        if fingers_free:
            return (self.full_constraints_j if full else self.base_constraints_j) + (self.obj_barrier,)
        return self.full_constraints if full else self.base_constraints

    def smooth_fingers(self, q: np.ndarray, fps: float) -> np.ndarray:
        """``finger_mode`` "joint": the finger columns of ``q`` smoothed in time on their own (the body's
        smoothing keeps them): per joint ``joint_smooth_finger_acc^2 |second difference x fps^2|^2 +
        joint_smooth_finger_prior^2 |f - f_q|^2`` (a banded solve), clipped to the limits."""
        from scipy.linalg import solveh_banded

        T = len(q)
        if T < 3:
            return q
        wa = float(self.cfg["joint_smooth_finger_acc"]) * float(fps) ** 2
        wp = float(self.cfg["joint_smooth_finger_prior"])
        d, s1, s2 = np.zeros(T), np.zeros(T - 1), np.ones(T - 2)
        d[:-2] += 1.0
        d[1:-1] += 4.0
        d[2:] += 1.0
        s1[:-1] -= 2.0
        s1[1:] -= 2.0
        ab = np.zeros((3, T))
        ab[0] = wp ** 2 + wa ** 2 * d
        ab[1, :-1] = wa ** 2 * s1
        ab[2, :-2] = wa ** 2 * s2
        cols = self.finger_q
        out = np.array(q, dtype=np.float64, copy=True)
        out[:, cols] = solveh_banded(ab, wp ** 2 * out[:, cols], lower=True)
        nqf = self.robot.nq_floating
        out[:, cols] = np.clip(out[:, cols], self.loco.q_min[cols - nqf], self.loco.q_max[cols - nqf])
        return out

    def _hard_rows(self, constraints: tuple, capped: bool, active: Any = None) -> tuple:
        """The locomotion solver's joint-limit and floor constraints for the reduced QP: joint-limit rows of
        the active joints only (``active``: those velocity columns; default the body's), the floor rows'
        Jacobians computed for the kept rows only, and (``capped``) the floor rows of the
        ``floor_sphere_rows`` lowest spheres."""
        F = _frax_parts()
        cfg = self.cfg
        out = []
        if capped:
            self._floor_cap = None
        for c in constraints:
            if type(c) is F["JointLimits"]:
                c = F["ActiveJointLimits"](c, self.active if active is None else active)
            elif type(c) is F["FloorConstraint"]:
                own = c.max_rows  # the locomotion config's own cap (G1: none): kept, never raised
                k = own
                if capped and cfg["floor_sphere_rows"] is not None:
                    k = int(cfg["floor_sphere_rows"]) if own is None else min(int(own), int(cfg["floor_sphere_rows"]))
                c = F["LowestFloorSpheres"](c, k)
                if c.max_rows is not None and (own is None or c.max_rows < own):
                    # the cap is ours: what floor_gap needs (the spheres' frames, local centres, radii + margin)
                    K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
                    flat = np.asarray(self.robot.collision_slice_indices)[np.asarray(c.sphere_idxs)]
                    self._floor_cap = (flat // K, np.asarray(self.robot.padded_collision_positions)[flat // K, flat % K],
                                       np.asarray(c.radii)[np.asarray(c.sphere_idxs)] + float(c.margin), int(c.max_rows))
            out.append(c)
        return tuple(out)

    def _transforms(self, q: np.ndarray) -> tuple[np.ndarray, float]:
        """``[T, nv, 4, 4]`` joint transforms of ``q`` and the seconds spent compiling the program."""
        key, c = ("tfs",), 0.0
        if key not in self._compiled:
            t0 = time.perf_counter()
            self._compiled[key] = RowProgram(self.robot.joint_to_world_transforms, (np.zeros(self.robot.nq),))
            c = time.perf_counter() - t0
        return self._compiled[key](q), c

    def floor_gap(self, tfs: np.ndarray) -> float:
        """With the floor rows capped: the height (m) above the floor margin of the first sphere without a
        row, its minimum over the frames ``tfs [T, nv, 4, 4]``; ``inf`` without a cap. Below
        ``floor_rows_safe_m`` the cap may have dropped a row that binds."""
        if self._floor_cap is None or self.full_rows:
            return float("inf")
        frame, local, off, k = self._floor_cap
        h = np.einsum("tij,ij->ti", tfs[:, frame, 2, :3], local) + tfs[:, frame, 2, 3] - off
        return float(np.partition(h, k, axis=1)[:, k].min())

    def _link_spheres(self) -> None:
        """Per collision frame a bounding sphere of its spheres (centre in the frame, radius): the
        broad phase that picks the link pairs of a clip's self-collision rows."""
        robot = self.robot
        P = np.asarray(robot.padded_collision_positions)  # [nv, K, 3]
        k = P.shape[1]
        flat = np.asarray(robot.collision_slice_indices)
        frame, slot = flat // k, flat % k
        radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)
        n = P.shape[0]
        centre = np.zeros((n, 3))
        rad = np.full(n, -1.0)
        for f in np.unique(frame):
            m = frame == f
            pts = P[f, slot[m]]
            c = pts.mean(0)
            centre[f] = c
            rad[f] = float((np.linalg.norm(pts - c, axis=1) + radii[m]).max())
        self._bound_centre, self._bound_radius = centre, rad

    def _sc_slots(self, mask: np.ndarray) -> tuple[Any, Any, dict[str, Any]]:
        """The self-collision constraint for the link pairs ``mask`` with the pairs as run-time data: the
        constraint for the selection's slot counts (one object per
        counts, so its programs are shared), those counts (the key of its programs) and the tables of
        this selection (see ``SlottedLinkPairSelfCollision``)."""
        F = _frax_parts()
        K = int(np.asarray(self.robot.padded_collision_positions).shape[1])
        small = int(self.cfg["sc_small_block"])
        counts = np.bincount(np.asarray(self.robot.collision_slice_indices) // K, minlength=self.robot.nv)
        a, b = np.asarray(self.sc.blocks["a"])[mask], np.asarray(self.sc.blocks["b"])[mask]
        off = np.asarray(self.sc.blocks["offsets"])[mask].reshape(-1, K, K)
        idx = np.asarray(self.sc.blocks["index"])[mask].reshape(-1, K, K)
        is_small = (counts[a] <= small) & (counts[b] <= small)
        n = len(a)
        tables: dict[str, Any] = {}
        groups, position, start = [], np.zeros(n, np.int64), 0
        for name, sel, k in (("small", is_small, small), ("big", ~is_small, K)):
            m = int(sel.sum())
            if not m:
                continue
            slots = next((c for c in SC_SLOT_SIZES if c >= m), m)
            g = {"a": np.zeros(slots, np.int64), "b": np.zeros(slots, np.int64),
                 "offsets": np.full((slots, k * k), -np.inf), "index": np.zeros((slots, k * k), np.int64)}
            g["a"][:m], g["b"][:m] = a[sel], b[sel]
            g["offsets"][:m] = off[sel, :k, :k].reshape(m, -1)
            g["index"][:m] = idx[sel, :k, :k].reshape(m, -1)
            tables[name] = g
            position[np.flatnonzero(sel)] = start + np.arange(m)
            groups.append((name, k, slots))
            start += slots
        unused = np.setdiff1d(np.arange(start), position)
        tables["inverse"] = np.concatenate([position, unused])
        tables["valid"] = np.arange(start) < n
        key = tuple(groups)
        if key not in self._slot_sc:
            sc = F["SlottedLinkPairSelfCollision"].__new__(F["SlottedLinkPairSelfCollision"])
            sc.__dict__.update(self.sc.__dict__)
            sc.slot_groups = key
            sc.blocks = None
            sc.num_link_pairs = start
            sc._set_num_rows(start, self.sc_max_rows)
            self._slot_sc[key] = sc
        return self._slot_sc[key], key, tables

    def _bound_gaps(self, tfs: np.ndarray) -> np.ndarray:
        """``[T, L]`` gap (m) between the bounding spheres of each link pair's two frames."""
        c = np.einsum("tnij,nj->tni", tfs[:, :, :3, :3], self._bound_centre) + tfs[:, :, :3, 3]
        c = c - c[:, :1]  # about the root: the squared form below loses less to cancellation
        a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
        sq = np.einsum("tni,tni->tn", c, c)
        d2 = sq[:, a] + sq[:, b] - 2.0 * np.matmul(c, c.transpose(0, 2, 1))[:, a, b]  # one gather of [T, L]
        return np.sqrt(np.maximum(d2, 0.0)) - self._bound_radius[a] - self._bound_radius[b]

    def _pair_table(self, pair: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """The sphere pairs of link pair ``pair``: the two frames' local sphere centres ``[na, 3]`` /
        ``[nb, 3]`` (the spheres in some pair), their offsets ``[na, nb]`` (radii + tolerance + margin;
        ``-inf`` where the two spheres are no pair, so ``h = d - offset`` is ``+inf`` there) and the
        largest tolerance + margin (what ``h`` can be below the bounding spheres' gap)."""
        tab = self._pair_tables.get(pair)
        if tab is None:
            P = np.asarray(self.robot.padded_collision_positions)
            K = P.shape[1]
            if self._padded_radii is None:
                flat = np.asarray(self.robot.collision_slice_indices)
                self._padded_radii = np.zeros(P.shape[:2])
                self._padded_radii[flat // K, flat % K] = np.asarray(self.robot.flat_collision_radii, dtype=np.float64)
            a, b = int(np.asarray(self.sc.blocks["a"])[pair]), int(np.asarray(self.sc.blocks["b"])[pair])
            off = np.asarray(self.sc.blocks["offsets"])[pair].reshape(K, K)
            sa, sb = np.nonzero(np.isfinite(off))
            ua, ub = np.unique(sa), np.unique(sb)
            extra = float((off[sa, sb] - self._padded_radii[a, sa] - self._padded_radii[b, sb]).max()) if len(sa) else 0.0
            tab = self._pair_tables[pair] = (P[a, ua], P[b, ub], off[np.ix_(ua, ub)], extra)
        return tab

    def _narrow(self, tfs: np.ndarray, gaps: np.ndarray, mask: np.ndarray, narrow: float) -> np.ndarray:
        """The link pairs of ``mask`` whose closest sphere pair comes within ``narrow`` (``h < narrow``) on
        some frame of ``tfs [F, nv, 4, 4]``. A pair is measured only on the frames where its bounding
        spheres' gap ``gaps [F, L]`` allows it (``h >= gap - tolerance - margin``): the same pairs as
        measuring every frame, a fraction of the sphere distances."""
        a, b = np.asarray(self.sc.blocks["a"]), np.asarray(self.sc.blocks["b"])
        out = np.zeros_like(mask)
        self._last_hmin = np.full(len(mask), np.inf)  # smallest h of the pairs measured (inf: not within narrow)
        idx = np.flatnonzero(mask)
        # pairs that cannot come within narrow on any frame, by the largest tolerance + margin of any pair
        idx = idx[gaps[:, idx].min(0) - self._sc_extra < narrow + 1e-6]
        for pair in idx:
            la, lb, off, extra = self._pair_table(int(pair))
            fr = np.flatnonzero(gaps[:, pair] - extra < narrow + 1e-6)
            if not len(fr) or not off.size:
                continue
            Ta, Tb = tfs[fr, a[pair]], tfs[fr, b[pair]]
            pa = np.matmul(la, Ta[:, :3, :3].transpose(0, 2, 1))  # [f, na, 3], about frame a's origin
            pb = np.matmul(lb, Tb[:, :3, :3].transpose(0, 2, 1)) + (Tb[:, :3, 3] - Ta[:, :3, 3])[:, None]
            d2 = ((pa * pa).sum(-1)[:, :, None] + (pb * pb).sum(-1)[:, None, :] - 2.0 * np.matmul(pa, pb.transpose(0, 2, 1)))
            self._last_hmin[pair] = (np.sqrt(np.maximum(d2, 0.0)) - off).min()
            out[pair] = self._last_hmin[pair] < narrow
        return out

    def select_pairs(self, q: np.ndarray, tfs: np.ndarray | None = None) -> tuple[np.ndarray, float, float, int]:
        """Self-collision link pairs for trajectory ``q``: broad phase (bounding spheres within
        ``sc_select_m`` on some frame), controllable pairs only, then narrow phase (closest sphere
        pair within ``sc_narrow_m``, every other frame). Returns the mask, solve and compile seconds,
        and the broad-phase count. ``tfs``: the joint transforms of ``q`` when already computed."""
        t2 = time.perf_counter()
        c = 0.0
        if tfs is None:
            tfs, c = self._transforms(q)
            t2 += c
        gaps = self._bound_gaps(tfs)
        mask = (gaps.min(0) < float(self.cfg["sc_select_m"])) & self.sc_controllable
        broad = int(mask.sum())
        if mask.any():
            mask = self._narrow(tfs[::2], gaps[::2], mask, float(self.cfg["sc_narrow_m"]))
        return mask, time.perf_counter() - t2, c, broad

    def _make_run(self, solver: Any, steps: int | None = None, locked_start: bool = False,
                  fingers_free: bool = False) -> Any:
        """``locked_start``: the run always starts from a given pose that the previous pass converged on
        this frame with the contact lock, so only the locked convergence runs (pass 2 and its re-solves).
        ``fingers_free``: the fingers are solved (finger prior, pad points, hand-object barrier), not reset
        to ``frame["fingers"]`` before each frame."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import rmat_to_quat_wxyz

        loco, robot, cfg = self.loco, self.robot, self.cfg
        steps = int(cfg["steps_per_frame"] if steps is None else steps)
        preprocess = loco.preprocess
        fq = jnp.asarray(self.finger_q)
        conv_iters = int(loco.config.solver.converge_max_iters)
        conv_tol = float(loco.config.solver.converge_tol)
        conv_dt = 1.0 / float(solver.max_gain)
        root = loco.config.root_frame
        init_lock = bool(cfg["init_contact_lock"])

        def ref_of(frame):
            ref = preprocess(frame)
            ref.update(palm_pos=frame["palm_pos"], palm_rmat=frame["palm_rmat"], palm_w=frame["palm_w"],
                       head_pos=frame["head_pos"], head_rmat=frame["head_rmat"], head_w=frame["head_w"])
            if fingers_free:
                ref["fingers"] = frame["fingers"]
                ref["fingers_prev"] = frame["fingers"]  # the first frame; later frames: the previous solution
                ref.update({k: frame[k] for k in JOINT_KEYS if k in frame})
            return ref

        def init(first, q_start, warm, *sc):
            """The first frame's convergence. warm (bool scalar): start it from q_start, else from
            the default pose at the root target. ``sc``: the selected link pairs' tables, if they are data."""
            ref0 = ref_of(first)
            ref0.update(sc=sc[0]) if sc else None
            q0 = jnp.asarray(robot.default_configuration).at[:3].set(ref0["frame_pos"][root])
            q0 = q0.at[3:7].set(rmat_to_quat_wxyz(ref0["frame_rmat"][root]))
            q0 = jnp.where(warm, q_start, q0).at[fq].set(first["fingers"])
            # the first frame's convergence starts from the default stance (feet under the pelvis); the
            # contact lock's no-slip rows (zero foot velocity, weight no_slip_weight) would hold the feet
            # there instead of letting them reach the human's stance, so it is off for this solve
            # (init_contact_lock False); a second convergence with the lock then plants the stance feet
            # where they are (no-slip holds them horizontally, the plant rows draw them to the floor)
            if locked_start:
                state, iters = solver.converge(solver.init(q0), ref0, conv_iters, conv_dt, conv_tol)
            else:
                state, iters = solver.converge(solver.init(q0), ref0 if init_lock or "contact" not in ref0 else
                                               {**ref0, "contact": jnp.zeros_like(ref0["contact"])}, conv_iters, conv_dt, conv_tol)
                if not init_lock and "contact" in ref0:
                    state, it2 = solver.converge(state, ref0, conv_iters, conv_dt, conv_tol)
                    iters = iters + it2
            return state, iters

        def step(state, frame, dt, *sc):
            """One later frame: ``steps`` IK steps from the previous frame's state."""
            ref = ref_of(frame)
            ref.update(sc=sc[0]) if sc else None
            if not fingers_free:
                state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
            else:
                ref["fingers_prev"] = state.q[fq]

            def one(s, _):  # an inner loop, not ``steps`` unrolled copies (XLA runs the copies slower)
                s, _, info = solver.step(s, ref, dt)
                return s, info.cost

            state, costs = jax.lax.scan(one, state, None, length=steps)
            return state, (state.q, costs[-1])

        return init, step

    def _program(self, key: Any, constraints: tuple, frames: dict, dt: float, steps: int | None = None,
                 locked_start: bool = False, tables: Any = None, fingers_free: bool = False) -> tuple[Any, float]:
        import jax

        if key in self._compiled:
            return self._compiled[key], 0.0
        t0 = time.perf_counter()
        self._compiled.make_room()
        F = _frax_parts()
        solver = F["ReducedDiffIKSolver"](self.robot, self.tasks_joint if fingers_free else self.tasks, constraints,
                                          self.active_joint if fingers_free else self.active,
                                          regularization=self.regularization, solver_tol=self.solver_tol)
        import jax.numpy as jnp

        # two programs, neither of which depends on the clip's length: the first frame's convergence and
        # the later frames as a loop over blocks of frames (solvers/block_programs.py)
        init, step = self._make_run(solver, steps, locked_start, fingers_free)
        row = jax.tree.map(lambda x: np.asarray(x)[0], frames)
        sc = () if tables is None else (tables,)  # the selected link pairs' tables (data of the programs)
        args = (row, jnp.zeros(self.robot.nq), jnp.asarray(False), *sc)
        lowered = jax.jit(init).lower(*args)
        self._compiled[key] = {"init": lowered.compile(),
                               "loop": ScanProgram(step, lowered.out_info[0], row, consts=(float(dt), *sc))}
        return self._compiled[key], time.perf_counter() - t0

    @staticmethod
    def _run(prog: dict, frames: dict, dt: float, q_start: Any, warm: bool, tables: Any = None
             ) -> tuple[np.ndarray, np.ndarray, Any]:
        """A per-frame pass with the programs of :meth:`_program`: the trajectory ``[T, nq]``, the cost
        of the later frames ``[T - 1]`` and the first frame's convergence iterations."""
        import jax
        import jax.numpy as jnp

        sc = () if tables is None else (tables,)
        state, iters = prog["init"](jax.tree.map(lambda x: np.asarray(x)[0], frames), jnp.asarray(q_start),
                                    jnp.asarray(warm), *sc)
        q0 = np.asarray(state.q)
        _, (q, cost) = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], frames), float(dt), *sc)
        return np.concatenate([q0[None], q]), cost, iters

    def frames(self, clip: HOIInput, params: Any, palm: np.ndarray, palm_w: np.ndarray,
               fingers: np.ndarray) -> dict[str, np.ndarray]:
        """Solver input: the locomotion frames plus palm targets ``[T, 2, 4, 4]`` (right, left), their
        weight factors ``[T, 2]`` and the frozen finger angles ``[T, n_fingers]`` (robot q order)."""
        fr = self.loco.frames(clip.body, params)
        fr["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
        fr["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])
        fr["palm_w"] = np.asarray(palm_w, dtype=np.float64)
        fr["fingers"] = np.asarray(fingers, dtype=np.float64)
        T = len(palm)
        fr["head_pos"] = np.zeros((T, 1, 3))  # the torso pin of head phases (weight 0 elsewhere)
        fr["head_rmat"] = np.tile(np.eye(3), (T, 1, 1, 1))
        fr["head_w"] = np.zeros((T, 1))
        return fr

    def solve(self, frames: dict[str, np.ndarray], fps: float, second: bool = True) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 without self-collision rows; the link pairs whose bounding spheres come within
        ``sc_select_m`` on some frame; pass 2 with those pairs' rows (if any; ``second`` False: pass 1
        and the selection only, pass 2 follows by :meth:`second_pass` or :meth:`resolve`). Timing: the
        passes and the selection (solve), the compilations (compile). The passes run with the capped
        floor rows (``floor_sphere_rows``); if a pass brings more spheres than that within
        ``floor_rows_safe_m`` of the floor, it is solved again with every floor row (that time is
        solve time too) and the clip's later passes use every row (``full_rows``)."""
        q, info = self._pass1(frames, fps)
        if self._cap_failed(info):
            q, full = self._pass1(frames, fps)
            info = self._merged(full, info)
        if second:
            q, info = self._after_pass1(frames, fps, q, info)
        return q, self._row_info(info)

    def second_pass(self, frames: dict[str, np.ndarray], fps: float, q1: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 2 after ``solve(..., second=False)`` returned ``q1``, on the same targets: the selected
        pairs' rows, started from ``q1[0]`` (``q1`` itself when no pair was selected)."""
        q, info = self._after_pass1(frames, fps, q1, {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf")})
        return q, self._row_info(info)

    def resolve(self, frames: dict[str, np.ndarray], fps: float, q_prev: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """The per-frame solve again after the targets moved a little (the head-relative object
        placement): pass 2 only, with the link pairs selected so far and started from ``q_prev[0]``,
        instead of both passes. The pairs are then selected again on the new trajectory; new pairs
        that overlap there join and the pass is repeated, new pairs that only come within
        ``sc_narrow_m`` join the rows of the smoothing and of pass 3 (so every pair within
        ``sc_narrow_m`` of the per-frame result has rows in the passes that make the final trajectory)."""
        info: dict[str, Any] = {"solve_s": 0.0, "compile_s": 0.0, "floor_gap_m": float("inf"), "resolve_passes": 0}
        mask = np.zeros(0 if self.sc is None else self.sc.num_link_pairs, bool) if self._last_mask is None else self._last_mask
        q = q_prev
        for _ in range(4):
            q, one, tfs = self._pass2(frames, fps, q_prev[0], mask)
            info["resolve_passes"] += 1
            info["solve_s"] += one["pass2_s"]
            info["compile_s"] += one["compile_s"]
            info["floor_gap_m"] = one["floor_gap_m"]
            if self._cap_failed(info):
                continue  # again with every floor row
            if self.sc is None:
                break
            new, sel_s, sel_c, _ = self.select_pairs(q, tfs)
            info["solve_s"] += sel_s
            info["compile_s"] += sel_c
            new = new & ~mask
            if not new.any():
                break
            mask = mask | new
            if self._last_hmin[new].min() >= 0.0:
                # the new pairs came near but do not overlap: they get rows in the smoothing and in pass 3
                # (which hold them), the per-frame pass is not repeated for them
                self._last_mask, self._last_sc = mask, self._sc_slots(mask)
                info["resolve_pairs_added"] = info.get("resolve_pairs_added", 0) + int(new.sum())
                break
        info["sc_link_pairs"] = int(mask.sum())
        return q, self._row_info(info)

    def _pass1_steps(self) -> int:
        return int(self.cfg["steps_per_frame"] if self.cfg.get("pass1_steps") is None else self.cfg["pass1_steps"])

    def _cap_failed(self, info: dict[str, Any]) -> bool:
        """The capped floor rows were not safe on the pass ``info`` describes: switch to every row."""
        if self.full_rows or info["floor_gap_m"] >= float(self.cfg["floor_rows_safe_m"]):
            return False
        self.full_rows = True
        return True

    @staticmethod
    def _merged(new: dict[str, Any], old: dict[str, Any]) -> dict[str, Any]:
        """``new`` (a pass solved again with every floor row) with the first attempt's time added."""
        new["solve_s"] += old["solve_s"]
        new["compile_s"] += old["compile_s"]
        new["floor_rows_resolve_s"] = old["solve_s"] + old.get("floor_rows_resolve_s", 0.0)
        return new

    def _row_info(self, info: dict[str, Any]) -> dict[str, Any]:
        info["floor_rows"] = "all" if self.full_rows or self._floor_cap is None else f"lowest {self._floor_cap[3]}"
        info["floor_gap_m"] = info["floor_gap_m"] if np.isfinite(info["floor_gap_m"]) else None
        return info

    def _after_pass1(self, frames: dict[str, np.ndarray], fps: float, q: np.ndarray, info: dict[str, Any]
                     ) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 2 with the pairs pass 1 selected, its time added to ``info`` (no pair: ``q`` as is, unless
        pass 1 ran with fewer steps than ``steps_per_frame``)."""
        if self._last_mask is None and self._pass1_steps() == int(self.cfg["steps_per_frame"]):
            return q, info
        q0 = q[0]
        none = np.zeros(0, bool)
        while True:
            q, two, _ = self._pass2(frames, fps, q0, none if self._last_mask is None else self._last_mask)
            info["pass2_s"] = two["pass2_s"] + info.get("pass2_s", 0.0)
            info["init_iters_pass2"] = two["init_iters_pass2"]
            info["cost_median"] = two["cost_median"]
            info["solve_s"] += two["pass2_s"]
            info["compile_s"] += two["compile_s"]
            info["floor_gap_m"] = min(info["floor_gap_m"], two["floor_gap_m"])
            if not self._cap_failed(two):
                return q, info

    def _pass1(self, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, Any]]:
        """Pass 1 and the pair selection (``_last_mask``: the selected pairs, None when there are none)."""
        import jax.numpy as jnp

        dt = 1.0 / float(fps)
        full = self.full_rows
        J = self.finger_mode == "joint"
        cons = self._cons(full, J)
        steps = self._pass1_steps()
        prog1, c1 = self._program(("nosc", full, steps, False) + self._jkey(frames, J), cons, frames, dt, steps,
                                  fingers_free=J)
        self._last_sc = (None, None, None)
        self._last_mask = None
        t1 = time.perf_counter()
        q, cost, iters = self._run(prog1, frames, dt, jnp.zeros(self.robot.nq), False)
        info: dict[str, Any] = {"pass1_s": time.perf_counter() - t1, "init_iters": float(iters)}
        t2 = time.perf_counter()
        tfs, compile_s = self._transforms(q)  # for the row-cap check and the pair selection
        info["floor_gap_m"] = self.floor_gap(tfs)
        info["select_s"] = time.perf_counter() - t2 - compile_s
        compile_s += c1
        if self.sc is not None:
            mask, sel_s, sel_c, info["sc_link_pairs_broad"] = self.select_pairs(q, tfs)
            compile_s += sel_c
            info["select_s"] += sel_s
            info["sc_link_pairs"] = int(mask.sum())
            if mask.any():
                self._last_mask = mask
        info["solve_s"] = info["pass1_s"] + info["select_s"]
        info["compile_s"] = compile_s
        info["cost_median"] = float(np.median(np.asarray(cost)))
        return q, info

    def _pass2(self, frames: dict[str, np.ndarray], fps: float, q0: np.ndarray, mask: np.ndarray
               ) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
        """The per-frame pass with the self-collision rows of the link pairs ``mask`` (none: the
        program of pass 1), its first frame converged from ``q0``. Sets ``_last_sc`` / ``_last_mask``;
        returns the trajectory, timing and the trajectory's joint transforms."""
        dt = 1.0 / float(fps)
        full = self.full_rows
        J = self.finger_mode == "joint"
        cons = self._cons(full, J)
        jk = self._jkey(frames, J)
        ls = True  # started from pass 1's first frame, converged with the contact lock only
        tables = None
        if len(mask) and mask.any():
            sub, sc_key, tables = self._sc_slots(mask)
            self._last_sc = (sub, sc_key, tables)
            self._last_mask = mask
            prog, c2 = self._program(("sc", sc_key, full, ls) + jk, cons + (sub,), frames, dt, locked_start=ls,
                                     tables=tables, fingers_free=J)
        else:
            self._last_sc, self._last_mask = (None, None, None), None
            prog, c2 = self._program(("nosc", full, int(self.cfg["steps_per_frame"]), ls) + jk, cons, frames, dt,
                                     locked_start=ls, fingers_free=J)
        t3 = time.perf_counter()
        q, cost, iters = self._run(prog, frames, dt, q0, True, tables)
        tfs, c3 = self._transforms(q)  # the row-cap check on this trajectory (and the caller's pair selection)
        gap = self.floor_gap(tfs)
        return q, {"pass2_s": time.perf_counter() - t3 - c3, "compile_s": c2 + c3, "init_iters_pass2": float(iters),
                   "floor_gap_m": gap, "cost_median": float(np.median(np.asarray(cost)))}, tfs

    # ------------------------------------------------------------------ whole-trajectory smoothing
    def _linearize_program(self, T: int, sc: Any = None, sc_key: Any = None, tables: Any = None) -> tuple[Any, float]:
        """Compiled ``q [T, nq], palm targets -> palm residuals [T, 2, 6], palm Jacobians [T, 2, 6, n],
        foot Jacobians [T, 2, 6, n]`` (active velocity columns)."""
        import jax
        import jax.numpy as jnp
        from frax.utils.rotation_utils import orientation_error_quat
        from frax.utils.spatial_utils import offset_transforms_and_jacobians

        key = ("lin2", sc_key)  # the programs work on blocks of frames (solvers/block_programs.py)
        if key in self._compiled:
            progs = self._compiled[key]  # T: only picks the block sizes of the two loops
            return progs, sum(progs[k].prepare(T) for k in ("lin", "sc") if k in progs)
        t0 = time.perf_counter()
        self._compiled.make_room()
        robot, act = self.robot, jnp.asarray(self.active)
        wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
        feet = np.array([self.model.link_joint_index(f) for f in self.foot_links])
        mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))

        fj = jnp.asarray(self.loco.floor_point_joints)
        fp = jnp.asarray(self.loco.floor_points)
        from frax.utils.spatial_utils import point_jacobians

        torso = self.torso_joint
        hc = jnp.asarray(self.head_centre)
        arm = np.array([[self.model.link_joint_index(f"{sd}_{k}") for k in arm_links()]
                        for sd in ("left", "right")])  # the evaluator's arm segments

        trunk = self.trunk_joints

        def one(q, pos, rmat, trot):
            tfs = robot.joint_to_world_transforms(q)
            Jv, Jw = robot._joint_jacobians(tfs)
            P, Pv, Pw = offset_transforms_and_jacobians(tfs[wrist], Jv[wrist], Jw[wrist], mounts)
            e = jnp.concatenate([P[:, :3, 3] - pos, jax.vmap(orientation_error_quat)(P[:, :3, :3], rmat)], axis=1)
            Jp = jnp.concatenate([Pv, Pw], axis=1)[..., act]
            Jf = jnp.concatenate([Jv[feet], Jw[feet]], axis=1)[..., act]
            r = jnp.einsum("kab,kb->ka", tfs[fj, :3, :3], fp)
            z = tfs[fj, 2, 3] + r[:, 2]
            Jz = point_jacobians(Jv[fj], Jw[fj], r)[:, 2][..., act]
            rh = tfs[torso, :3, :3] @ hc  # the head point (pinned on head phases)
            Jh = point_jacobians(Jv[torso][None], Jw[torso][None], rh[None])[0][..., act]
            er = jax.vmap(orientation_error_quat)(tfs[trunk, :3, :3], trot)  # pelvis, torso against the targets
            return (e, Jp, Jf, z, Jz, tfs[arm, :3, 3], Jv[arm][..., act], tfs[torso, :3, 3] + rh, Jh, tfs[feet, :3, 3],
                    er, Jw[trunk][..., act])

        def sc_one(q, *tb):  # tb: the selected link pairs' tables
            G, hg = sc.rows(q, {"sc": tb[0]} if tb else None)  # the closest link pairs' sphere pairs: -J, gain * h
            return hg / sc.gain, -G[:, act]

        z = np.zeros(robot.nq)
        progs = {  # frame by frame (a loop): a vmap would hold every frame's joint Jacobians at once and run slower
            "lin": MapProgram(one, (z, np.zeros((2, 3)), np.zeros((2, 3, 3)), np.zeros((2, 3, 3))), block=LIN_BLOCKS),
            "diff": RowProgram(robot.difference, (z, z), block=256),
            "integ": RowProgram(lambda q, v: robot.integrate(q, v, 1.0), (z, np.zeros(robot.nv)), block=256),
        }
        if sc is not None:  # a loop: faster than vmap for these gathers on the CPU
            progs["sc"] = MapProgram(sc_one, (z,), consts=() if tables is None else (tables,), block=LIN_BLOCKS)
        for k in ("lin", "sc"):
            if k in progs:
                progs[k].prepare(T)
        self._compiled[key] = progs
        return progs, time.perf_counter() - t0

    def track(self, q_s: np.ndarray, frames: dict[str, np.ndarray], fps: float) -> tuple[np.ndarray, dict[str, float]]:
        """Pass 3: per-frame differential IK that tracks the smoothed trajectory ``q_s`` (body joints,
        pelvis pose) and the palm targets, with the hard rows of pass 2 (joint position / velocity
        limits, floor, pass 2's self-collision pairs) as CBFs: the trajectory leaves ``q_s`` only
        where a hard row binds."""
        import jax
        import jax.numpy as jnp
        from frax.ik import FrameTask, JointTask

        cfg = self.cfg
        dt = 1.0 / float(fps)
        sc, sc_key, sc_tables = None, None, None
        sel_s = sel_c = 0.0
        if self.sc is not None:  # the pairs of pass 2 plus those the smoothed trajectory brings close
            ts = time.perf_counter()
            tfs, sel_c = self._transforms(q_s)
            mask, _, c2, _ = self.select_pairs(q_s, tfs)
            sel_s = time.perf_counter() - ts - sel_c - c2
            sel_c += c2
            prev = getattr(self, "_last_mask", None)
            if prev is not None:
                mask = mask | prev
            if mask.any():
                sc, sc_key, sc_tables = self._sc_slots(mask)
            self.track_pairs = int(mask.sum())
        nqf, nvf = self.robot.nq_floating, self.robot.nv_floating
        body_v = self.active[6:]
        body_q = body_v - nvf + nqf
        pelvis = self.model.link_joint_index(self.model.config.root_link)
        gain = float(self.loco.config.gain)
        trk = dict(frames)
        pel = self._root_poses(q_s)
        trk["q_track"] = np.ascontiguousarray(q_s[:, body_q])
        trk["pelvis_pos"] = np.ascontiguousarray(pel[:, None, :3, 3])  # [T, 1, 3]: one tracked frame
        trk["pelvis_rmat"] = np.ascontiguousarray(pel[:, None, :3, :3])
        trk["palm_w"] = np.asarray(frames["palm_w"]) * float(cfg["track_palm_scale"])
        J = self.finger_mode != "frozen"  # the fingers solved in this pass too
        trk = {k: trk[k] for k in ("q_track", "pelvis_pos", "pelvis_rmat", "palm_pos", "palm_rmat", "palm_w", "fingers",
                                   "contact", "head_pos", "head_rmat", "head_w") + (JOINT_KEYS if J else ())
               if k in trk}
        F = _frax_parts()
        tb = () if sc_tables is None else (sc_tables,)
        compile_s = solve_s = 0.0
        while True:  # with the capped floor rows; again with every row if the cap was not safe (see solve)
            full = self.full_rows
            key = ("track", sc_key, full) + self._jkey(trk, J)
            if key not in self._compiled:
                t0 = time.perf_counter()
                self._compiled.make_room()
                tasks = (JointTask(self.robot, body_v, "q_track", gain=gain, weight=float(cfg["track_w_joint"])),
                         FrameTask(self.robot, [pelvis], gain_pos=gain, gain_rot=gain, weight_pos=float(cfg["track_w_pelvis"]),
                                   weight_rot=float(cfg["track_w_pelvis"]), pos_key="pelvis_pos", rot_key="pelvis_rmat"),
                         self.head_task, self.palm_task) + ((self.track_finger_task, self.finger_vel_task, self.pad_task)
                                                            if J else ())
                cons = self._cons(full, J) + ((sc,) if sc is not None else ())
                solver = F["ReducedDiffIKSolver"](self.robot, tasks, cons, self.active_joint if J else self.active,
                                                  regularization=self.regularization, solver_tol=self.solver_tol)
                fq = jnp.asarray(self.finger_q)
                steps = int(cfg["track_steps"])

                def init(first, q0, *tb, solver=solver, fq=fq, J=J):  # tb: the link pairs' tables, if they are data
                    first = {**first, "sc": tb[0]} if tb else first
                    if J:
                        first = {**first, "fingers_prev": q0[fq]}
                    return solver.converge(solver.init(q0), first, 100, 1.0 / float(solver.max_gain), 1e-4)[0]

                def step(state, frame, dt, *tb, solver=solver, fq=fq, steps=steps, J=J):
                    frame = {**frame, "sc": tb[0]} if tb else frame
                    if not J:
                        state = state._replace(q=state.q.at[fq].set(frame["fingers"]))
                    else:
                        frame = {**frame, "fingers_prev": state.q[fq]}
                    state, _ = jax.lax.scan(lambda s, _: (solver.step(s, frame, dt)[0], None), state, None, length=steps)
                    return state, state.q

                # as the per-frame passes (:meth:`_program`): the first frame, then a loop over blocks of frames
                row = jax.tree.map(lambda x: np.asarray(x)[0], trk)
                args = (row, jnp.zeros(self.robot.nq), *tb)
                lowered = jax.jit(init).lower(*args)
                self._compiled[key] = {"init": lowered.compile(),
                                       "loop": ScanProgram(step, lowered.out_info, row, consts=(float(dt), *tb))}
                compile_s += time.perf_counter() - t0
            t1 = time.perf_counter()
            prog = self._compiled[key]
            state = prog["init"](jax.tree.map(lambda x: np.asarray(x)[0], trk), jnp.asarray(q_s[0]), *tb)
            q_first = np.asarray(state.q)
            _, q = prog["loop"](state, jax.tree.map(lambda x: np.asarray(x)[1:], trk), float(dt), *tb)
            q = np.concatenate([q_first[None], q])
            safe = True
            if not full:
                tfs, c3 = self._transforms(q)
                safe = self.floor_gap(tfs) >= float(cfg["floor_rows_safe_m"])
                compile_s += c3
                t1 += c3
            solve_s += time.perf_counter() - t1
            if safe:
                break
            self.full_rows = True
        return q, {"track_s": solve_s + sel_s, "track_compile_s": compile_s + sel_c}

    def _root_poses(self, q: np.ndarray) -> np.ndarray:
        key = ("root",)
        if key not in self._compiled:
            j = self.model.link_joint_index(self.model.config.root_link)
            self._compiled[key] = RowProgram(lambda x: self.robot.joint_to_world_transforms(x)[j], (np.zeros(self.robot.nq),))
        return self._compiled[key](q)

    @property
    def trunk_joints(self) -> np.ndarray:
        """The joint indices of the pelvis (root link) and the torso."""
        return np.array([self.model.link_joint_index(self.model.config.root_link), self.torso_joint])

    def trunk_targets(self, frames: dict[str, np.ndarray]) -> np.ndarray:
        """``[T, 2, 3, 3]`` the pelvis and torso orientations the locomotion frames track: the human's
        (smoothed) pelvis / spine3 rotations of ``frames["poses"]`` times the frames' rotation offsets."""
        from scipy.spatial.transform import Rotation

        fl = list(self.loco.config.frames)
        out = []
        for link in (self.model.config.root_link, self.torso_link):
            k = next(i for i, f in enumerate(fl) if f.robot == link)
            quat = np.asarray(frames["poses"])[:, k, 3:]
            out.append(Rotation.from_quat(quat, scalar_first=True).as_matrix() @ fl[k].rot_offset_matrix())
        return np.ascontiguousarray(np.stack(out, 1))

    def smooth(self, q: np.ndarray, frames: dict[str, np.ndarray], foot_w: np.ndarray, fps: float,
               ) -> tuple[np.ndarray, dict[str, Any]]:
        """Whole-trajectory smoothing of the per-frame solution ``q`` (Gauss-Newton on the stacked
        active velocity increments ``d [T, n]``, sparse normal equations): minimise

        * ``w_acc^2 |second difference x fps^2|^2`` per body joint (``smooth_w_acc``), base position
          (``smooth_w_pelvis_acc``) and base rotation (``smooth_w_rot_acc``);
        * the palm residuals (``smooth_w_palm_mm`` per mm, ``smooth_w_palm_deg`` per degree, times the
          per-frame palm weight factor), which also corrects pass 2's lag;
        * stance-foot displacement (``smooth_w_foot_mm`` per mm and degree, times the contact weight);
        * ``smooth_w_prior^2 |d|^2`` (stay near the per-frame solution).

        Then the joints are clipped to their limits. Returns the smoothed ``q`` and timing."""
        import jax.numpy as jnp
        import scipy.sparse as sp
        from scipy.linalg import solveh_banded

        cfg = self.cfg
        T = len(q)
        n = len(self.active)
        sc, sc_key, sc_tables = getattr(self, "_last_sc", (None, None, None))
        prog, comp = self._linearize_program(T, sc, sc_key, sc_tables)
        legs = SmoothLegRows.build(self, T, frames)  # leg posture rows (None: off)
        comp += 0.0 if legs is None else legs.compile_s
        elbows = SmoothElbowRows.build(self, T, frames)  # elbow posture rows (None: off)
        comp += 0.0 if elbows is None else elbows.compile_s
        t0 = time.perf_counter()
        nvf = self.robot.nv_floating
        wa = np.full(n, float(cfg["smooth_w_acc"]))
        wa[:3] = float(cfg["smooth_w_pelvis_acc"])
        wa[3:6] = float(cfg["smooth_w_rot_acc"])
        wa = wa / fps ** -2  # per rad/s^2 of the second difference (x fps^2)
        D = sp.diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T))
        Hacc = sp.kron((D.T @ D).tocsr(), sp.diags(wa ** 2)).tocsr()
        V = sp.diags([-np.ones(T - 1), np.ones(T - 1)], [0, 1], shape=(T - 1, T))
        wv = np.full(n, float(cfg["smooth_w_vel"]) * fps)  # per rad/s (m/s for the base position)
        Hvel = sp.kron((V.T @ V).tocsr(), sp.diags(wv ** 2)).tocsr()
        band = _Band(T, n)
        ab_static = band.sparse(Hacc) + band.sparse(Hvel)  # the terms that stay over the iterations
        arm_acc_band = False
        lam = float(cfg["smooth_damping"]) ** 2
        pw = np.asarray(frames["palm_w"])  # [T, 2]
        w_palm = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_palm_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_palm_deg"]))]
        w_foot = np.r_[np.full(3, 1e3 * float(cfg["smooth_w_foot_mm"])), np.full(3, np.degrees(1.0) * float(cfg["smooth_w_foot_mm"]))]
        prior = np.full(n, float(cfg["smooth_w_prior"]))
        prior[3:6] *= float(cfg["smooth_prior_base_rot"])
        names = self.joint_names
        for k, i in enumerate(self.active[6:] - nvf):
            if names[i].startswith("waist_"):
                prior[6 + k] *= float(cfg["smooth_prior_waist"])
        prior = prior ** 2
        # one-sided rows (active set): a value below its target gets the row ``value + J d = target``
        floor_t = 0.5 * float(self.loco.config.floor.margin)
        self_t = 0.0  # self-collision h already holds the config's margin
        wfl = 1e3 * float(cfg["smooth_w_floor_mm"])
        wsc = 1e3 * float(cfg["smooth_w_self_mm"])
        wdir = 100.0 * float(cfg["smooth_w_arm_dir_cm"])
        arm_dir = frames.get("arm_dir")
        wpel = 1e3 * float(cfg["smooth_w_pelvis_mm"])
        wsw = 1e3 * float(cfg["smooth_w_swing_mm"])
        pel_xy = frames.get("pelvis_xy")
        qc = jnp.asarray(q)
        pos, rmat = jnp.asarray(frames["palm_pos"]), jnp.asarray(frames["palm_rmat"])
        wtr = np.degrees(1.0) * float(cfg["smooth_w_trunk_deg"])
        trot = frames.get("trunk_rmat")  # [T, 2, 3, 3]: pelvis, torso targets (rows off without them)
        if trot is None:
            wtr, trot = 0.0, np.tile(np.eye(3), (T, 2, 1, 1))
        trot = jnp.asarray(trot)
        hw_s = np.asarray(frames.get("head_w", np.zeros((T, 1))))[:, 0]
        hpos = np.asarray(frames.get("head_pos", np.zeros((T, 1, 3))))[:, 0]
        q_ref = q.copy()
        qr = jnp.asarray(q_ref)
        n_iters = int(cfg["smooth_iters"]) if elbows is None else elbows.iterations(int(cfg["smooth_iters"]))
        for it in range(n_iters):
            e, Jp, Jf, z, Jz, Pa, Ja, Pt, Jt, Pf, er, Jr = (np.asarray(x) for x in prog["lin"](qc, pos, rmat, trot))
            if it == 0:
                foot_ref = Pf  # the per-frame solution's ankles (they track s x human within mm)
            if sc is not None and it == 0:  # linearised once: the closest sphere pair of a link pair
                # switches between iterations and its Jacobian jumps; later iterations use h + J d
                hs, Js = (np.asarray(x) for x in prog["sc"](qc, *(() if sc_tables is None else (sc_tables,))))
                # frames where pass 2's self-collision rows bind (the two floating hands, or a hand and the
                # body, want the same space): the palms keep pass 2's pose there (palm weight scaled down,
                # the prior holds the per-frame solution), ramped over a few frames
                bind = hs.min(1) < float(cfg["smooth_sc_bind_m"])
                soft = contact_blend(bind, int(cfg["contact_ramp"]) // 2)
                pw = pw * (1.0 - (1.0 - float(cfg["smooth_sc_palm_scale"])) * soft[:, None])
                self.last_smooth_bind_frames = int(bind.sum())
                if elbows is not None:  # the elbow rows scaled on those frames too
                    elbows.scale_frames(soft)
            elif sc is None and it == 0:
                hs, Js = np.ones((T, 1)), np.zeros((T, 1, n))
            # base rotation acceleration: body-frame angular velocity differences of the current q
            qn = np.array(qc)
            dq = np.asarray(prog["diff"](qc, jnp.concatenate([qc[1:], qc[-1:]])))[:-1]  # [T-1, nv]
            y = np.zeros((T, n))
            y[:, :3] = qn[:, :3]
            y[:, 6:] = qn[:, self.robot.nq_floating:][:, self.active[6:] - nvf]
            y[1:, 3:6] = np.cumsum(dq[:, 3:6], axis=0)  # integrated body rates (only differences matter)
            # offset of the current q from the per-frame solution (the prior pulls towards q_ref)
            dref = np.asarray(prog["diff"](qc, qr))[:, self.active]
            a = (D @ y)  # [T-2, n]
            Wp = (pw[:, :, None] * w_palm[None, None]) ** 2  # [T, 2, 6]
            Wf = (np.asarray(foot_w)[:, :, None] * w_foot[None, None]) ** 2
            Hp_, gp_ = _normal(Jp, Wp, e)
            Hb = Hp_ + _normal(Jf, Wf)[0]
            # floor: one-sided rows on the feet's floor points below the activation height (active set)
            Hb += lam * np.eye(n)[None] + np.diag(prior)[None]
            g0 = -gp_ + prior[None] * dref
            if wpel > 0 and pel_xy is not None and (legs is None or not legs.hip_centre):  # pelvis horizontal position
                Hb[:, 0, 0] += wpel ** 2
                Hb[:, 1, 1] += wpel ** 2
                g0[:, :2] -= wpel ** 2 * (y[:, :2] - pel_xy)
            if wsw > 0:  # swing feet: ankle position against the per-frame solution's (cumulative residual)
                Ws = (wsw * (1.0 - np.clip(np.asarray(foot_w), 0.0, 1.0))) ** 2  # [T, 2]
                Jfp = Jf[:, :, :3]
                Hsw, gsw = _normal(Jfp, Ws[:, :, None], Pf - foot_ref)
                Hb += Hsw
                g0 = g0 - gsw
            if legs is not None:  # hip-centre anchor (replaces the pelvis row) and knee rows
                legs.add(Hb, g0, y, qc)
            if elbows is not None:  # elbow swivel toward the human upper-arm direction (palm null space)
                elbows.add_at(it, n_iters, Hb, g0, qc, Pa, Ja, Jp)
            if wtr > 0:  # pelvis and torso orientation toward the human's
                Htr, gtr = _normal(Jr, wtr ** 2, er)
                Hb += Htr
                g0 = g0 - gtr
            if hw_s.any():  # the torso pin of head phases
                wh = (hw_s * 1e3 * float(cfg["smooth_w_head_mm"])) ** 2
                Hh, gh = _normal(Jt, wh[:, None], Pt - hpos)
                Hb += Hh
                g0 = g0 - gh
            if wdir > 0 and arm_dir is not None:
                # arm segments (shoulder -> elbow, elbow -> wrist) along the human's bones: rows v - |v| u_h
                # (m; the palms leave the elbow swivel free, on free frames the whole arm)
                v = np.stack([Pa[:, :, 1] - Pa[:, :, 0], Pa[:, :, 2] - Pa[:, :, 1]], 2)  # [T, 2, 2, 3]
                Jv_ = np.stack([Ja[:, :, 1] - Ja[:, :, 0], Ja[:, :, 2] - Ja[:, :, 1]], 2)  # [T, 2, 2, 3, n]
                res = v - np.linalg.norm(v, axis=-1, keepdims=True) * arm_dir
                aw = frames.get("arm_dir_w2")  # [T, 2] per arm (held objects: arm_dir_held_scale ** 2)
                Hd_, gd_ = _normal(Jv_, 1.0 if aw is None else aw[:, :, None, None], res)
                Hb += wdir ** 2 * Hd_
                g0 = g0 - wdir ** 2 * gd_
            ga = -(D.T @ (a * wa ** 2)).reshape(-1) - (V.T @ ((V @ y) * wv ** 2)).reshape(-1)
            Hn = None  # blocks (t, t + 1)
            if head_still.head_vel_on(cfg) and head_still.KEY_W in frames:  # head-velocity rows (head_still.py)
                Hd, Hn, ghv = head_still.head_vel_blocks(Pt, Jt, frames, cfg, fps)
                Hb += Hd
                ga = ga + ghv
            if head_still.arm_acc_on(cfg) and head_still.KEY_W in frames:  # arm acceleration on still frames
                warm = np.zeros(n)
                warm[6:] = wa[6:] * head_still.arm_columns(names, self.active[6:] - nvf)
                Hha, gha = head_still.arm_acc_system(D, y, frames[head_still.KEY_W], warm, float(cfg["smooth_head_still_arm_acc"]))
                if not arm_acc_band:  # the matrix does not depend on the trajectory: into the static band once
                    ab_static = ab_static + band.sparse(Hha)
                    arm_acc_band = True
                ga = ga + gha
            # one-sided rows (floor points, self-collision pairs): active set on the linearised problem,
            # rows below their target now or after the step join and the step is solved again
            on_f = z < floor_t
            on_s = hs < self_t
            Hf = Hs = None  # a set that did not change keeps its blocks (the same numbers)
            for _ in range(int(cfg["smooth_active_rounds"])):
                if Hf is None:
                    Hf, gf = _active_rows(Jz, on_f, wfl ** 2, z - floor_t)
                if Hs is None:
                    Hs, gs = _active_rows(Js, on_s, wsc ** 2, hs - self_t)
                g = g0 - gf - gs
                d = solveh_banded(band.assemble(ab_static, Hb + Hf + Hs, Hn), g.reshape(-1) + ga, lower=True,
                                  overwrite_ab=True, check_finite=False).reshape(T, n)
                zp = z + np.matmul(Jz, d[:, :, None])[:, :, 0]
                hp = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
                new_f, new_s = on_f | (zp < floor_t - 1e-4), on_s | (hp < self_t - 1e-4)
                same_f, same_s = (new_f == on_f).all(), (new_s == on_s).all()
                if same_f and same_s:
                    break
                if not same_f:
                    Hf = None
                if not same_s:
                    Hs = None
                on_f, on_s = new_f, new_s
            hs = hs + np.matmul(Js, d[:, :, None])[:, :, 0]
            v = np.zeros((T, self.robot.nv))
            v[:, self.active] = d
            qc = prog["integ"](qc, jnp.asarray(v))
        qs = np.array(qc)
        joints = qs[:, self.robot.nq_floating:]
        qs[:, self.robot.nq_floating:] = np.clip(joints, self.loco.q_min, self.loco.q_max)
        return qs, {"smooth_s": time.perf_counter() - t0, "smooth_compile_s": comp}

    def palm_poses(self, q: np.ndarray) -> np.ndarray:
        """``[T, 2, 4, 4]`` palm poses (right, left) of configurations ``q [T, nq]``."""
        import jax.numpy as jnp

        if not hasattr(self, "_fk"):
            wrist = np.array([self.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))
            robot = self.robot
            self._fk = RowProgram(lambda x: robot.joint_to_world_transforms(x)[wrist] @ mounts, (np.zeros(robot.nq),))
        return self._fk(q)


# ---------------------------------------------------------------------------------------------- method
class HandFirstMethod:
    """See the module docstring. ``config`` overrides :data:`DEFAULTS`."""

    name = "hand_first"

    def __init__(self, robot: str = "unitree_g1_sharpa_wave", config: dict[str, Any] | None = None) -> None:
        self.robot = robot
        self.config = {**DEFAULTS, **(config or {})}
        unknown = set(self.config) - set(DEFAULTS)
        if unknown:
            raise KeyError(f"hand_first: unknown settings {sorted(unknown)}")
        # robot configuration (not method settings): the robot's hand and its body's locomotion config
        for key, value in robot_settings(robot).items():
            if self.config[key] is None:
                self.config[key] = value
            elif key == "hand" and self.config[key] != value:
                raise ValueError(f"hand_first: hand {self.config[key]!r} is not {robot}'s hand {value!r}")
        self._ready = False

    # ------------------------------------------------------------------ set-up (not timed)
    def _setup(self) -> None:
        if self._ready:
            return
        from extreme_motion_retargeting.robots.humanoid import HumanoidConfig
        from extreme_motion_retargeting.tasks.hoi.floating import FloatingHandSolver

        cfg = self.config
        self.robot_cfg = HumanoidConfig.load(self.robot)
        self._head_model(torso_link(load_body_config(cfg["body_config"])))
        self._reduce_head_hull()
        self.body = BodyStage(self.robot, cfg, head_centre=None if self._head is None else self._head["center"],
                              fixed_joints=() if self._head is None else self._head["fixed_joints"])
        self.hoi_cfg = self.body.hoi_cfg
        # stage 2: the base's shared floating-hand solve (tasks/hoi/floating.py)
        self._floating = FloatingHandSolver(cfg["hand"], object_parts=cfg["object_parts"],
                                            object_parts_arctic=cfg["object_parts_arctic"],
                                            object_parts_humoto=cfg["object_parts_humoto"],
                                            max_planes=int(cfg["object_max_planes"]),
                                            delta_max_mm_with_parts=float(cfg["delta_max_mm_with_parts"]),
                                            release=False, robot=self.robot)
        self._floating.mj_model = self._mj  # the head model's compiled MuJoCo model, for the overlap check
        self._hand = self._floating.hand
        self._last_floating: dict[str, Any] = {}
        tfs0 = self.body.model.zero_pose_transforms()
        from extreme_motion_retargeting.tasks.locomotion.engine import chain_length

        # the locomotion config's leg chains (G1 / H2: hip_pitch -> knee -> ankle_roll link origins)
        self.robot_leg = float(np.mean([chain_length([self.body.model.link_position(p, tfs0) for p in chain])
                                        for chain in self.body.loco.config.scaling.leg.robot]))
        self._ready = True

    def _head_model(self, torso: str) -> None:
        """The robot head (the evaluator's head geom: the mesh ``evaluation.head_mesh`` of the robot config,
        G1: ``head_link`` on ``torso_link``; H2: ``head_yaw_link`` on its head joints): its centre and the
        planes of its convex hull in the frame of the ``torso`` link, for the head-phase object placement.
        Joints between the torso and the head (H2: ``head_pitch_joint``, ``head_yaw_joint``; G1: none)
        are held at 0 (``fixed_joints``): the head is rigid on the torso, as the G1 head, and the body
        locomotion config does not track them either."""
        import mujoco
        from scipy.spatial import ConvexHull
        from scipy.spatial.transform import Rotation

        from extreme_motion_retargeting.eval.robot_model import MjRobotModel

        mj = MjRobotModel(self.robot)
        self._mj = mj  # only read here; the floating hands' overlap check takes it instead of compiling its own
        m = mj.model
        head_mesh = mj.config.evaluation.get("head_mesh", "head_link")  # as eval.hoi.build_context
        geoms = [g for g in mj.eval_geoms + mj.visual_geoms if m.geom_dataid[g] >= 0
                 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.mesh(m.geom_dataid[g]).name == head_mesh]
        self._head = None
        if not geoms:
            return
        g = geoms[0]
        mid = m.geom_dataid[g]
        v = np.asarray(m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]], dtype=np.float64)
        R = Rotation.from_quat(np.asarray(m.geom_quat[g]), scalar_first=True).as_matrix()
        pos = np.asarray(m.geom_pos[g], dtype=np.float64)
        body, tb = int(m.geom_bodyid[g]), m.body(torso).id
        fixed: list[str] = []
        if body != tb:  # the head on joints of its own: the geom in the torso frame at the zero pose
            b = body
            while b != tb:
                if b == 0:
                    raise ValueError(f"{self.robot}: the head mesh {head_mesh!r} is not on {torso}")
                fixed += [m.joint(int(j)).name for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])]
                b = int(m.body_parentid[b])
            d = mujoco.MjData(m)
            d.qpos[:] = m.qpos0
            mujoco.mj_kinematics(m, d)
            Rt = d.xmat[tb].reshape(3, 3)
            R = Rt.T @ d.geom_xmat[g].reshape(3, 3)
            pos = Rt.T @ (d.geom_xpos[g] - d.xpos[tb])
        pts = v @ R.T + pos
        hull = ConvexHull(pts)
        faces = np.asarray(m.mesh_face[m.mesh_faceadr[mid]: m.mesh_faceadr[mid] + m.mesh_facenum[mid]])
        # the standard skeleton's head points on this robot's head (tasks/hoi/head_fit.py: SMPL-X's head box
        # aligned per axis with the robot head's above its neck); the eye point is the eyes' midpoint
        from extreme_motion_retargeting.tasks.hoi.head_fit import fit_head_points, robot_head_landmarks

        fit = fit_head_points(pts)
        labels = robot_head_landmarks(self.robot)  # the robot config's labelled head points win
        if labels:
            fit.update({k: v for k, v in labels.items() if k in fit})
        eye = 0.5 * (fit["left_eye"] + fit["right_eye"])
        self._head = {"link": torso, "mesh": head_mesh, "center": pos, "planes": hull.equations, "points": pts[hull.vertices],
                      "eye": eye, "fit": fit,
                      "pieces": self._head_slabs(pts, faces, int(self.config["head_slabs"])),
                      "fixed_joints": tuple(reversed(fixed))}

    @staticmethod
    def _head_slabs(pts: np.ndarray, faces: np.ndarray, n: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """The head mesh (``pts`` in the torso frame, triangles ``faces``) cut into ``n`` slabs of equal height
        across the torso's z axis, each slab's convex hull as ``(vertices, planes)``. A slab of the solid
        lies in the hull of its surface between the two cuts (cut lines included), so the hulls together
        cover the head; each is narrower than the one hull where the head is."""
        import trimesh
        from scipy.spatial import ConvexHull

        if n <= 1:
            h = ConvexHull(pts)
            return [(pts[h.vertices], h.equations)]
        mesh = trimesh.Trimesh(pts, faces, process=False)
        z = np.linspace(pts[:, 2].min(), pts[:, 2].max(), n + 1)
        out = []
        for z0, z1 in zip(z[:-1], z[1:]):
            sl = trimesh.intersections.slice_mesh_plane(mesh, (0.0, 0.0, 1.0), (0.0, 0.0, z0))
            sl = trimesh.intersections.slice_mesh_plane(sl, (0.0, 0.0, -1.0), (0.0, 0.0, z1))
            v = np.asarray(sl.vertices, dtype=np.float64)
            if len(v) < 4 or np.ptp(v, axis=0).min() < 1e-6:
                continue
            h = ConvexHull(v)
            out.append((v[h.vertices], h.equations))
        return out

    def _reduce_head_hull(self) -> None:
        """The head barrier's pieces (``pieces`` of the head model, ``head_slabs`` hulls), each on a
        farthest-point subset of ``head_robot_hull_points`` of its vertices, as the object parts' hulls."""
        from scipy.spatial import ConvexHull

        from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

        n = self.config["head_robot_hull_points"]
        if self._head is None or n is None:
            return
        pieces = []
        for pts, planes in self._head["pieces"]:
            if len(pts) > int(n):
                pts = np.asarray(pts, dtype=np.float64)
                pts = pts[farthest_points(pts, int(n))]
                hull = ConvexHull(pts)
                pts, planes = pts[hull.vertices], hull.equations
            pieces.append((pts, planes))
        self._head = {**self._head, "pieces": pieces}

    def head_offset(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray, q: np.ndarray, capped: bool = True
                    ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Head phases (the human's object within ``head_near_m`` of the head joint, ramped to
        ``head_far_m``): the extra object offset ``[T, 3]`` that puts the object where the human's is
        relative to the head, scaled (robot head point = the head geom centre, as the evaluator's
        head distance), then pushed out of the head's convex hull to ``head_clearance_m`` (the head in
        the object barrier). ``q``: a per-frame body solution (the robot head pose)."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        cfg = self.config
        if self._head is None:
            return None, {}
        b = clip.body
        ho = clip.object_poses[:, :3, 3]
        hh = b.positions[:, b.index("head")]
        dist = np.linalg.norm(ho - hh, axis=1)
        w = distance_blend(dist, float(cfg["head_near_m"]), float(cfg["head_far_m"]))
        if w.max() <= 0:
            return None, {}
        Tt, Hr = self.head_frames(q)
        s = scene.scale
        if cfg["head_anchor"] == "eyes":  # the human's eyes onto the robot's eye point (the head joint sits at the skull
            # base, behind and below the eyes; the robot head point is its geom centre)
            eh = b.positions[:, b.indices(["left_eye_smplhf", "right_eye_smplhf"])].mean(1)
            er = np.einsum("tij,j->ti", Tt[:, :3, :3], self._head["eye"]) + Tt[:, :3, 3]
            turned = getattr(self, "_turn_R", None) is not None
            if turned:  # the object was turned about the head joint (head_turn): the eyes with it
                eh = np.einsum("tij,tj->ti", self._turn_R, eh - hh) + hh
            off_h = s * (ho - eh)
            if not turned:
                # the offset in the head's frame: the human's head pitches and turns, the robot's (no neck) turns
                # with the torso; the object's position relative to the face follows the robot head (its
                # orientation stays the human's)
                off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
                Rh = b.rotations[:, b.index("head")]
                Rd = np.einsum("tij,jk,tlk->til", Tt[:, :3, :3], off.T, Rh)  # robot head (spine3 frame) x human head^T
                off_h = np.einsum("tij,tj->ti", Rd, off_h)
            target = er + off_h
        else:
            target = Hr + s * (ho - hh)
        dh = w[:, None] * (target - (ho + delta))
        cap = float(cfg["head_max_offset_m"]) if capped else np.inf  # the arm's reach limits how far the object may move
        nrm = np.linalg.norm(dh, axis=1, keepdims=True)
        dh = dh * np.minimum(1.0, cap / np.maximum(nrm, 1e-12))
        dh = gaussian_filter1d(dh, float(cfg["head_sigma_frames"]), axis=0, mode="nearest")
        # the head in the object barrier: push the object out of the head. The evaluator charges head points
        # inside the object (an open cup's cavity filled) as well as the object inside the head, so the convex
        # hulls are kept apart: separating-axis test over the face normals of both hulls (a lower bound of
        # the true gap, so conservative), linear in the push
        shift = self.head_clear(clip, Tt, Hr, delta + dh, w > 0)
        nsh = np.linalg.norm(shift, axis=1)
        if nsh.max() > float(cfg["head_max_push_m"]) or float(np.median(nsh[w > 0.5] if (w > 0.5).any() else nsh)) > \
                float(cfg["head_fit_median_m"]):  # a few frames may need a long push (eyeglasses going on), most not
            # the object cannot sit at the robot's head as at the human's: keep the stage-1 placement,
            # only cleared of the head (the stage-1 object can be inside it)
            n_skip = float(np.median(nsh[w > 0.5]) if (w > 0.5).any() else nsh.max())
            clear0 = self.head_clear(clip, Tt, Hr, delta, w > 0)
            diag0 = {"head_relation": f"skipped: the head barrier needs a {1e3 * n_skip:.0f} mm shift (median), "
                                      f"{1e3 * float(nsh.max()):.0f} mm (max)",
                     "head_phase_frames": int((w > 0.5).sum()),
                     "head_clear_mm_max": float(1e3 * np.linalg.norm(clear0, axis=1).max())}
            return (clear0 if clear0.any() else None), diag0
        dh = dh + shift
        sg = float(cfg["head_offset_sigma_frames"])
        if sg > 0:  # the whole head-phase offset smoothed in time (its parts switch on frame by frame: the
            # head-relative target's weight, the clearance shift's direction), then cleared of the head again
            dh = gaussian_filter1d(dh, sg, axis=0, mode="nearest")
            res = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta + dh), ho + delta + dh, w > 0)
            if res.any():
                res = np.maximum(gaussian_filter1d(maximum_filter1d(res, 7, mode="nearest"), 2.0, mode="nearest"), res)
                u = (ho + delta + dh) - Hr
                u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
                dh = dh + res[:, None] * u
        push = np.linalg.norm(shift, axis=1)
        d_r = np.linalg.norm(ho + delta + dh - Hr, axis=1)
        d_0 = np.linalg.norm(ho + delta - Hr, axis=1)
        sel = w > 0.5
        diag = {"head_phase_frames": int(sel.sum()),
                "head_dist_mm_human_scaled_median": float(np.median(1e3 * s * dist[sel])) if sel.any() else None,
                "head_dist_mm_before_median": float(np.median(1e3 * d_0[sel])) if sel.any() else None,
                "head_dist_mm_after_median": float(np.median(1e3 * d_r[sel])) if sel.any() else None,
                "head_push_mm_max": float(1e3 * push.max()), "head_offset_mm_max": float(1e3 * np.linalg.norm(dh, axis=1).max())}
        return dh, diag

    def head_clear(self, clip: HOIInput, Tt: np.ndarray, Hr: np.ndarray, delta: np.ndarray, frames: np.ndarray
                   ) -> np.ndarray:
        """``[T, 3]`` the shift that clears the object (placed by ``delta``) of the robot head on ``frames``:
        per frame the smallest push over the head -> object direction and the torso's sideways (+-y),
        forward (x), up (z) and their diagonals; smoothed in time (``head_clear_sigma_frames``), then
        whatever the smoothing left inside is pushed out along head -> object. The radial push alone
        would lift a pair of glasses whose temple touches the side of the head over the crown, where a
        short sideways push clears it."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        T = len(Tt)
        sel = np.asarray(frames, bool)
        sel0 = sel.copy()
        shift = np.zeros((T, 3))
        if not sel.any():
            return shift
        P0 = moved(clip.part_poses(), delta)
        centre = clip.object_poses[:, :3, 3] + delta
        R = Tt[:, :3, :3]
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        dirs = [u, R[:, :, 1], -R[:, :, 1], R[:, :, 0], R[:, :, 2]]
        for a in (R[:, :, 0], R[:, :, 2]):
            for b in (R[:, :, 1], -R[:, :, 1]):
                v = a + b
                dirs.append(v / np.linalg.norm(v, axis=1, keepdims=True))
        best = np.full(T, np.inf)
        # the gaps along every axis depend on the placement only, not on the push direction: computed once
        # for all directions (only the rates along each direction are per direction)
        tables = self._head_tables(clip, Tt, P0, sel)
        for i, d in enumerate(dirs):  # the first (radial) wins ties
            pd = self._push_along(tables, self._push_dirs(Hr + d, Hr), T, sel)
            better = pd < best - 1e-6
            best = np.where(better, pd, best)
            shift[better] = pd[better, None] * d[better]
            if i == 0:  # where the radial push is 0, no direction does better: the others on the rest only
                sel = sel & (pd > 0)
                if not sel.any():
                    break
        shift[~np.isfinite(best)] = 0.0
        if not shift.any():
            return shift
        shift = gaussian_filter1d(shift, float(self.config["head_clear_sigma_frames"]), axis=0, mode="nearest")
        res = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta + shift), centre + shift, sel0)
        if res.any():  # what the smoothing left inside, pushed out radially (smoothed, never below a frame's need)
            res = np.maximum(gaussian_filter1d(maximum_filter1d(res, 7, mode="nearest"), 2.0, mode="nearest"), res)
            u2 = centre + shift - Hr
            u2 /= np.maximum(np.linalg.norm(u2, axis=1, keepdims=True), 1e-9)
            shift = shift + res[:, None] * u2
        return shift

    def lift_weight(self, clip: HOIInput) -> np.ndarray:
        """``[T]`` 0 -> 1 as the human's object rises ``topo_lift_m`` above its support (table top over
        the plate, else the floor): 0 while it rests there."""
        low = lowest_vertices(clip.parts, clip.part_poses())
        if clip.table_poses is None or clip.table_vertices is None:
            # no table in the data (ARCTIC: the objects stand on a table that is not given): the support is the
            # lowest the object's lowest point comes in the clip, not the floor
            gap = low[:, 2] - float(low[:, 2].min())
        else:
            gap = low[:, 2] - support_heights(clip, SceneMap(), low[:, :2])
        lo_m, hi_m = self.config["topo_lift_m"]
        return np.clip((gap - lo_m) / (hi_m - lo_m), 0.0, 1.0)

    def head_turn(self, clip: HOIInput, q: np.ndarray, hw: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        """``[T, 4, 4]`` (human world) a rotation about the human's head joint that keeps the object's
        orientation relative to the head on head phases (``hw``, by ``head_turn``): the robot has no neck
        (G1; H2's head joints held at 0), so its head turns with the torso, ``q``'s torso rotation mapped
        back to the human's spine3 frame (the locomotion config's rotation offset) stands for the human's
        head. Without the turn, worn eyeglasses keep their world orientation while the robot head turns
        against the human's, and a temple runs into the side of the head."""
        from scipy.ndimage import gaussian_filter1d
        from scipy.spatial.transform import Rotation

        Tt, _ = self.head_frames(q)
        off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
        Req = Tt[:, :3, :3] @ off.T
        b = clip.body
        Rh = b.rotations[:, b.index("head")]
        Rdev = np.einsum("tij,tkj->tik", Req, Rh)
        rv = Rotation.from_matrix(Rdev).as_rotvec() * (float(self.config["head_turn"]) * np.asarray(hw))[:, None]
        rv = gaussian_filter1d(rv, float(self.config["head_sigma_frames"]), axis=0, mode="nearest")
        Rd = Rotation.from_rotvec(rv).as_matrix()
        piv = b.positions[:, b.index("head")]
        E = np.tile(np.eye(4), (len(Rd), 1, 1))
        E[:, :3, :3] = Rd
        E[:, :3, 3] = piv - np.einsum("tij,tj->ti", Rd, piv)
        ang = np.degrees(np.linalg.norm(rv, axis=1))
        sel = np.asarray(hw) > 0.5
        self._turn_R = Rd  # head_offset turns the human's eyes with the object (the offset stays the human's, turned)
        return E, {"head_turn_deg_median": float(np.median(ang[sel])) if sel.any() else 0.0, "head_turn_deg_max": float(ang.max())}

    TOPO_LINKS = (("pelvis", None), ("spine3", "torso_link"), ("head", "head"),
                  ("left_shoulder", "left_shoulder_roll_link"), ("right_shoulder", "right_shoulder_roll_link"),
                  ("left_elbow", "left_elbow_link"), ("right_elbow", "right_elbow_link"),
                  ("left_hip", "left_hip_roll_link"), ("right_hip", "right_hip_roll_link"),
                  ("left_knee", "left_knee_link"), ("right_knee", "right_knee_link"),
                  ("left_ankle", "left_ankle_roll_link"), ("right_ankle", "right_ankle_roll_link"))

    def _topo_program(self) -> tuple[Any, list[str]]:
        """The body keypoints' forward kinematics (``TOPO_LINKS``; the head: the head geom centre, as
        :meth:`head_frames`), compiled once."""
        key = ("topo_fk",)
        humans = [h for h, _ in self.TOPO_LINKS]
        if key not in self.body._compiled:
            import jax.numpy as jnp

            links = [self.body.model.config.root_link if r is None else
                     (self._head["link"] if r == "head" else r) for _, r in self.TOPO_LINKS]
            js = jnp.asarray([self.body.model.link_joint_index(l) for l in links])
            robot = self.body.robot
            self.body._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[js], (np.zeros(robot.nq),))
        return self.body._compiled[key], humans

    def topology_offset(self, clip: HOIInput, scene: SceneMap, delta: np.ndarray, q: np.ndarray, held: np.ndarray
                        ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """``[T, 3]`` the object offset (added to ``delta``) that keeps the object's place in the
        interaction mesh of the body without its hands (OmniRetarget's / TopoRetarget's Laplacian
        coordinates, here with the body fixed and the object's translation free). Per frame: a Delaunay
        mesh over the human's body keypoints (``TOPO_LINKS``), the table's top corners and
        ``topo_object_points`` object points; Laplacian ``L`` (weights ``exp(-k d)``). The robot's points:
        the body keypoints of ``q`` (a solve without palm targets), the table corners by the scene map,
        the object points placed by ``delta`` plus the unknown ``t``. ``L P_r - s L P_h`` is linear in
        ``t``: closed-form least squares, pulled toward 0 by ``topo_reg``. Weighted by ``held`` (0 where
        no hand is at the object: it stays where stage 1 put it, on its support), smoothed in time,
        capped at ``topo_max_m``."""
        from scipy.ndimage import gaussian_filter1d

        from extreme_motion_retargeting.tasks.dexterous.interaction_mesh import laplacian_topology
        from extreme_motion_retargeting.tasks.locomotion.engine import farthest_points

        cfg = self.config
        T = len(q)
        # only where the human's object is off its support: a resting object stays on the table
        w = np.clip(np.asarray(held, dtype=np.float64), 0.0, 1.0) * self.lift_weight(clip)
        if cfg["head_relation"] and self._head is not None:  # near the head the head placement decides alone (both
            # at once would pull the object two ways)
            b_ = clip.body
            hw = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - b_.positions[:, b_.index("head")], axis=1),
                                float(cfg["head_near_m"]), float(cfg["head_far_m"]))
            w = w * (1.0 - hw)
        if w.max() <= 0:
            return None, {"topology": "no held frames"}
        prog, humans = self._topo_program()
        X = prog(q)  # [T, L, 4, 4]
        R_pts = X[:, :, :3, 3].copy()
        hi = humans.index("head")
        R_pts[:, hi] = np.einsum("tij,j->ti", X[:, hi, :3, :3], self._head["center"]) + X[:, hi, :3, 3]
        b = clip.body
        H_pts = b.positions[:, b.indices(humans)]
        keep = [i for i, h in enumerate(humans) if h != "head"]  # the head: the fitted points below, or none
        R_pts, H_pts = R_pts[:, keep], H_pts[:, keep]
        if cfg["topo_head"]:  # the standard head's points on both heads (head_fit.py)
            from extreme_motion_retargeting.tasks.hoi.head_fit import HEAD_POINTS, human_head_points

            Xh = X[:, hi]
            fp = np.stack([self._head["fit"][n] for n in HEAD_POINTS])
            R_pts = np.concatenate([R_pts, np.einsum("tij,pj->tpi", Xh[:, :3, :3], fp) + Xh[:, None, :3, 3]], 1)
            H_pts = np.concatenate([H_pts, human_head_points(b, HEAD_POINTS)], 1)
        # object points: a farthest-point subset of every part's hull points, in the part's frame
        n_obj = int(cfg["topo_object_points"])
        per = max(4, n_obj // max(1, len(clip.parts)))
        loc = []
        for j, part in enumerate(clip.parts):
            hp = hull_points(part)
            loc.append((j, hp[farthest_points(hp, min(per, len(hp)))]))
        Pp = clip.part_poses()
        Oh = np.concatenate([np.einsum("tij,nj->tni", Pp[:, j, :3, :3], v) + Pp[:, j, None, :3, 3] for j, v in loc], 1)
        Or = Oh + delta[:, None]
        # the table's top corners (fixed points; the scene map carries them to the robot's table)
        if clip.table_poses is not None and clip.table_vertices is not None:
            tv = np.asarray(clip.table_vertices, dtype=np.float64)
            lo, hi_ = tv.min(0), tv.max(0)
            thin = int(np.argmin(hi_ - lo))
            ax = [k for k in range(3) if k != thin]
            cs = []
            for a0 in (lo[ax[0]], hi_[ax[0]]):
                for a1 in (lo[ax[1]], hi_[ax[1]]):
                    c = np.zeros(3)
                    c[ax[0]], c[ax[1]], c[thin] = a0, a1, hi_[thin]
                    cs.append(c)
            cs = np.asarray(cs)
            Tab = clip.table_poses
            Ch = np.einsum("tij,nj->tni", Tab[:, :3, :3], cs) + Tab[:, None, :3, 3]
            # the corner on the top face: the one of +-thin that is up
            Cr = scene.points(Ch)
        else:
            Ch = np.zeros((T, 0, 3))
            Cr = Ch
        s = scene.scale
        nb, nc, no = R_pts.shape[1], Ch.shape[1], Oh.shape[1]
        k = float(cfg["topo_decay_k"])
        reg = float(cfg["topo_reg"])
        t_off = np.zeros((T, 3))
        idx = np.flatnonzero(w > 0)
        for t in idx:
            Ph = np.concatenate([H_pts[t], Ch[t], Oh[t]])
            L = laplacian_topology(Ph, k)
            Pr0 = np.concatenate([R_pts[t], Cr[t], Or[t]])
            a = L[:, nb + nc:].sum(1)  # d(L Pr)/dt per row
            r = s * (L @ Ph) - L @ Pr0  # wanted change of L Pr
            num = a @ r
            t_off[t] = num / (a @ a + reg * no)
        t_off *= w[:, None]
        t_off = gaussian_filter1d(t_off, float(cfg["topo_sigma_frames"]), axis=0, mode="nearest")
        nrm = np.linalg.norm(t_off, axis=1, keepdims=True)
        t_off *= np.minimum(1.0, float(cfg["topo_max_m"]) / np.maximum(nrm, 1e-12))
        sel = w > 0.5
        return t_off, {"topology_offset_mm_median_held": float(np.median(1e3 * np.linalg.norm(t_off[sel], axis=1))) if sel.any() else 0.0,
                       "topology_offset_mm_max": float(1e3 * np.linalg.norm(t_off, axis=1).max()),
                       "topology_offset_mm_median_xyz_held": [float(x) for x in np.median(1e3 * t_off[sel], 0)] if sel.any() else None}

    def _head_program(self, T: int) -> float:
        """Compile the head link's forward kinematics for ``T`` frames (if not yet); the seconds it took.
        ``retarget`` calls it before the timed stages, so that no compilation falls into the timed target
        building."""
        key = ("head_fk",)  # T: unused, the program works on blocks of frames
        if self._head is None or key in self.body._compiled:
            return 0.0
        t0 = time.perf_counter()
        j = self.body.model.link_joint_index(self._head["link"])
        robot = self.body.robot
        self.body._compiled[key] = RowProgram(lambda x: robot.joint_to_world_transforms(x)[j], (np.zeros(robot.nq),))
        return time.perf_counter() - t0

    def head_frames(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Torso poses ``[T, 4, 4]`` and robot head points ``[T, 3]`` (the head geom centre) of ``q``."""
        self._head_program(len(q))
        Tt = self.body._compiled[("head_fk",)](q)
        return Tt, np.einsum("tij,j->ti", Tt[:, :3, :3], self._head["center"]) + Tt[:, :3, 3]

    def head_repush(self, clip: HOIInput, delta: np.ndarray, q: np.ndarray, frames: np.ndarray) -> np.ndarray:
        """``[T, 3]`` the extra object offset that restores the head clearance on the body solution
        ``q`` (the body leans toward the object it brings to the head, so the head moves after the
        object was placed against the head of the previous solve)."""
        from scipy.ndimage import gaussian_filter1d, maximum_filter1d

        Tt, Hr = self.head_frames(q)
        centre = clip.object_poses[:, :3, 3] + delta
        push = self.head_push(clip, Tt, Hr, moved(clip.part_poses(), delta), centre, frames)
        if push.any():
            push = np.maximum(gaussian_filter1d(maximum_filter1d(push, 7, mode="nearest"), 2.0, mode="nearest"), push)
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        return push[:, None] * u

    def head_push(self, clip: HOIInput, Tt: np.ndarray, Hr: np.ndarray, Pp: np.ndarray, centre: np.ndarray,
                  frames: np.ndarray) -> np.ndarray:
        """``[T]`` the smallest shift (m) of the object along head centre -> ``centre`` that keeps its
        parts' convex hulls (poses ``Pp [T, parts, 4, 4]``) ``head_clearance_m`` away from each convex
        piece of the head (``head_slabs``; torso poses ``Tt``), on ``frames``. The gap along a face normal
        of either hull is linear in the shift, two hulls are apart when one axis separates them: closed form
        per frame and pair, the largest shift over the pairs."""
        return self._push_along(self._head_tables(clip, Tt, Pp, frames), self._push_dirs(centre, Hr), len(Tt))

    @staticmethod
    def _push_dirs(centre: np.ndarray, Hr: np.ndarray) -> np.ndarray:
        """``[T, 3]`` the unit push directions head centre -> ``centre``."""
        u = centre - Hr
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
        return u

    def _push_along(self, tables: list[tuple], u: np.ndarray, T: int, frames: np.ndarray | None = None) -> np.ndarray:
        """``[T]`` :meth:`head_push` along the unit directions ``u [T, 3]`` from the gap tables of
        :meth:`_head_tables`, on ``frames`` (a subset of the tables' frames; None: all of them)."""
        clear = float(self.config["head_clearance_m"])
        push = np.zeros(T)
        for idx, a, Nw, R, op in tables:
            uu = u[idx]
            b1 = np.einsum("tpi,ti->tp", Nw, uu)
            b2 = -np.einsum("pi,tji,tj->tp", op[:, :3], R, uu)
            b = np.concatenate([b1, b2], 1)
            need = np.where(a >= clear, 0.0, np.where(b > 1e-9, (clear - a) / np.maximum(b, 1e-9), np.inf))
            p = np.minimum(need.min(1), 0.25)
            if frames is not None:  # frames outside the subset keep 0, as head_push on that subset
                keep = np.asarray(frames, bool)[idx]
                idx, p = idx[keep], p[keep]
            push[idx] = np.maximum(push[idx], p)
        return push

    def _head_tables(self, clip: HOIInput, Tt: np.ndarray, Pp: np.ndarray, frames: np.ndarray) -> list[tuple]:
        """The part of :meth:`head_push` that does not depend on the push direction: per pair of a head
        piece and an object hull whose bounding spheres are within the clearance, in chunks of frames,
        ``(frames, gaps [t, axes], head face normals (world) [t, planes, 3], object rotations [t, 3, 3],
        object hull planes)``; the gap along every separating axis is linear in the push, with the rate
        ``n . u`` (head normals) or ``-m . (R^T u)`` (object normals)."""
        from scipy.spatial import ConvexHull

        clear = float(self.config["head_clearance_m"])
        idx = np.flatnonzero(frames)
        tables: list[tuple] = []
        if not len(idx):
            return tables
        hulls = []  # (part index, hull vertices, hull planes) in the part's frame
        n_keep = int(self.config["head_hull_points"])
        for j, part in enumerate(clip.parts):
            key = n_keep
            cached = part.__dict__.get("_head_hull")
            if cached is not None and cached[0] == key:  # the head offset and each re-push use the same hulls
                hulls += [(j, *h) for h in cached[1]]
                continue
            pieces = []
            for v in self._head_object_pieces(clip, part):
                hv = v[ConvexHull(v).vertices]
                if len(hv) > n_keep:  # farthest-point subset of the hull vertices (the hull shrinks by < ~1 mm)
                    keep = [int(np.argmax(np.linalg.norm(hv - hv.mean(0), axis=1)))]
                    dmin = np.linalg.norm(hv - hv[keep[0]], axis=1)
                    for _ in range(n_keep - 1):
                        keep.append(int(np.argmax(dmin)))
                        dmin = np.minimum(dmin, np.linalg.norm(hv - hv[keep[-1]], axis=1))
                    hv = hv[keep]
                hull = ConvexHull(hv)
                pieces.append((hv[hull.vertices], hull.equations))
            part.__dict__["_head_hull"] = (key, pieces)
            hulls += [(j, *h) for h in pieces]
        spheres = [(ov.mean(0), float(np.linalg.norm(ov - ov.mean(0), axis=1).max())) for _, ov, _ in hulls]
        pieces = self._head.get("pieces") or [(self._head["points"], self._head["planes"])]  # (one hull: a bare head)
        for hx, hp in pieces:  # torso frame; the object clear of every piece of the head
            hc = hx.mean(0)
            hr = float(np.linalg.norm(hx - hc, axis=1).max())
            Hc = np.einsum("tij,j->ti", Tt[idx, :3, :3], hc) + Tt[idx, :3, 3]
            for (j, ov, op), (oc, orad) in zip(hulls, spheres):
                # bounding spheres apart by the clearance: that pair needs no push (exact, only skips work)
                Oc = np.einsum("tij,j->ti", Pp[idx, j, :3, :3], oc) + Pp[idx, j, :3, 3]
                near = np.linalg.norm(Oc - Hc, axis=1) < hr + orad + clear
                act = idx[near]
                if len(act):  # one axis that already separates the pair by the clearance: no push (exact)
                    act = act[~self._separated(ov, op, Tt, Pp, j, act, hp, hx, Oc[near] - Hc[near], clear)]
                for c0 in range(0, len(act), 32):  # frame chunks: the vertex x plane tables stay small
                    tables.append(self._head_gap_chunk(j, ov, op, Tt, Pp, act[c0:c0 + 32], hp, hx))
        return tables

    def _head_object_pieces(self, clip: HOIInput, part: Any) -> list[np.ndarray]:
        """Vertex sets (the part's frame) whose convex hulls stand for an object part in the head barrier:
        its convex decomposition (``object_parts`` / ``object_parts_arctic``, the floating hands' parts)
        when the object has no open cavity, else the part's own vertices (one hull). One hull of the
        eyeglasses spans the gap between the temples, so a head between them is inside it; an open cup
        keeps its one hull, because the evaluator fills the cavity and counts head points in it."""
        v = np.asarray(part.vertices, dtype=np.float64)
        meta = getattr(clip, "meta", None) or {}
        if meta.get("object_open_cavity", False):
            return [v]
        from extreme_motion_retargeting.tasks.dexterous.object_parts import load_object_parts

        d = self.config[parts_setting(meta.get("dataset"), len(clip.parts) > 1)]
        obj = meta.get("object")
        if d is None or obj is None:
            return [v]
        name = f"{obj}/{part.name}" if len(clip.parts) > 1 else obj
        try:
            pieces = [np.asarray(x, dtype=np.float64) for x in load_object_parts(d, name)]
        except FileNotFoundError:
            return [v]
        pieces = [x for x in pieces if len(x) >= 4 and np.ptp(x, axis=0).min() > 1e-6]
        return pieces or [v]

    @staticmethod
    def _separated(ov, op, Tt, Pp, j, idx, hp, hx, d, clear) -> np.ndarray:
        """``[t]`` frames where one face normal of the pair already keeps the object hull and the head piece
        ``clear`` apart: the head face most aligned with head -> object (``d``, world) and the object face
        most aligned with object -> head. :meth:`head_push` takes the smallest push over every face normal
        of both hulls, and 0 when one of them separates, so these frames need no push. A margin of 1 nm
        covers the round-off between this test and the full table (the same gap, other operations).
        Any face that separates proves it, so the face choice and the gaps here are computed in the
        cheapest order: the normals carried into the other hull's frame, then one ``[t, 3] x [3, N]``
        matrix product per hull (vertices in their own frame), not the posed vertices."""
        Rt, pt = Tt[idx, :3, :3], Tt[idx, :3, 3]
        R, p = Pp[idx, j, :3, :3], Pp[idx, j, :3, 3]
        k = np.argmax(np.einsum("tji,tj->ti", Rt, d) @ hp[:, :3].T, axis=1)  # head face toward the object
        nk = np.einsum("tij,tj->ti", Rt, hp[k, :3])  # its normal, world
        # n.(R v + p) + e - n.pt over the object vertices v (object frame)
        g1 = (np.einsum("tji,tj->ti", R, nk) @ ov.T).min(1) + np.einsum("ti,ti->t", nk, p - pt) + hp[k, 3]
        m = np.argmax(np.einsum("tji,tj->ti", R, -d) @ op[:, :3].T, axis=1)  # object face toward the head
        mw = np.einsum("tij,tj->ti", R, op[m, :3])  # its normal, world
        # m.(R^T (Rt h + pt - p)) + e over the head vertices h (torso frame)
        g2 = (np.einsum("tji,tj->ti", Rt, mw) @ hx.T).min(1) + np.einsum("ti,ti->t", mw, pt - p) + op[m, 3]
        return np.maximum(g1, g2) >= clear + 1e-9

    @staticmethod
    def _head_gap_chunk(j, ov, op, Tt, Pp, idx, hp, hx) -> tuple:
        Rt, pt = Tt[idx, :3, :3], Tt[idx, :3, 3]
        Hw = np.einsum("tij,nj->tni", Rt, hx) + pt[:, None]  # head hull vertices, world
        Nw = np.einsum("tij,pj->tpi", Rt, hp[:, :3])  # head face normals, world
        Dw = hp[None, :, 3] - np.einsum("tpi,ti->tp", Nw, pt)
        R, p = Pp[idx, j, :3, :3], Pp[idx, j, :3, 3]
        Ow = np.einsum("tij,nj->tni", R, ov) + p[:, None]
        # head normals: gap = min over object vertices of n.x + d, rate n.u (the normal x vertex tables
        # as matrix products: BLAS, where einsum loops)
        a1 = np.matmul(Nw, Ow.transpose(0, 2, 1)).min(2) + Dw
        # object normals (object frame): gap = min over head vertices of m.y + e, rate -m.(R^T u)
        Hl = np.einsum("tji,tnj->tni", R, Hw - p[:, None])
        a2 = np.matmul(op[None, :, :3], Hl.transpose(0, 2, 1)).min(2) + op[None, :, 3]
        return idx, np.concatenate([a1, a2], 1), Nw, R, op

    def scene_map(self, clip: HOIInput) -> tuple[SceneMap, Any]:
        """The scene map (``s`` = robot leg / human leg, floor drop from the rest ankle height) and the
        locomotion clip parameters with that uniform scale."""
        from extreme_motion_retargeting.tasks.locomotion.engine import ClipParams

        body = clip.body
        loco = self.body.loco
        s = self.robot_leg / human_leg(body)
        ankle = float(np.mean([body.rest_height(a) for a in loco.config.floor.human_ankles]))
        dz = s * (ankle + body.floor_z) - self.body.model.config.ankle_height
        return SceneMap(s, (0.0, 0.0, -dz)), ClipParams(s, s, dz, None, None, ankle)

    # ------------------------------------------------------------------ solve
    def floating_hands(self, clip: HOIInput) -> tuple[dict[str, np.ndarray], dict[str, float], dict[str, Any]]:
        """Stage 2: floating-hand solutions ``[T, 6 + n]`` per side (in that hand's scene) and timing,
        from the base's :class:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver`
        (setting ``preset``, one of :data:`~extreme_motion_retargeting.tasks.hoi.floating.PRESETS`:
        ``"keypoints"``, the dexterous task's Keypoints + Object mesh method (default); ``"surface"``,
        its Hand mesh + Object mesh mode; ``"fast"``, the hand-mesh-only solve). Both hands are solved
        on their own; with a frax preset a coupled second pass follows when they overlap
        (:meth:`~extreme_motion_retargeting.tasks.hoi.floating.FloatingHandSolver.solve_pair`)."""
        q: dict[str, np.ndarray] = {}
        timing: dict[str, float] = {}
        diag: dict[str, Any] = {}
        self._last_floating = {}
        pair = self._floating.solve_pair(clip, self.config["preset"], couple="auto")
        for side in SIDES:
            fh = pair[side]
            self._last_floating[side] = fh
            for key in ("hand_hand_max_mm", "hand_hand_max_mm_independent"):
                if key in fh.diagnostics:
                    diag[f"{side}_{key}"] = fh.diagnostics[key]
            q[side] = np.asarray(fh.q, dtype=np.float64)
            timing[f"{side}_hand_solve_s"] = float(fh.solve_s)
            timing[f"{side}_hand_compile_s"] = float(fh.timing.get("compile_s", 0.0))
            diag[f"{side}_hand_feasible_frames"] = fh.diagnostics.get("feasible_frames")
        return q, timing, diag

    def palm_world(self, q_float: np.ndarray, side: str) -> np.ndarray:
        """``[T, 4, 4]`` floating palm poses in the human's world (the left one mirrored back)."""
        T = palm_from_floating(q_float)
        return mirror_pose(T, self.hoi_cfg.hand_mirror) if side == "left" else T

    def feedback(self, clip: HOIInput, q: np.ndarray, achieved: np.ndarray, near: np.ndarray, blend: np.ndarray,
                 obj_delta: np.ndarray, scene: SceneMap, other: np.ndarray | None = None
                 ) -> tuple[np.ndarray | None, dict[str, Any]]:
        """Stage 4: where the body did not reach a palm target, either move the object with the palm
        (``feedback = "shift"``) or keep everything (``"none"``).

        ``"shift"``: a rigid, single-part object that is off its support (lowest point more than 5 mm
        above the table top / floor, ramped to 15 mm) moves rigidly with the hands' deviations
        ``achieved @ near^-1`` (``near``: the object-relative palm targets, ``[T, 2, 4, 4]``),
        weighted by each hand's blend ``[T, 2]``: the dominant hand's deviation (rotation about its
        palm and translation), scaled by its weight minus the other hand's. A held object then keeps
        the floating hand's relation to the palm that holds it; held by both hands, it stays. Returns the
        ``[T, 4, 4]`` world transform applied to every part (None: no change) and diagnostics."""
        from scipy.spatial.transform import Rotation

        mode = self.config["feedback"]
        if mode == "none" or clip.articulated or len(clip.parts) != 1:
            return None, {}
        if mode != "shift":
            raise ValueError(f"hand_first feedback {mode!r}: 'shift' or 'none'")
        low = lowest_vertices(clip.parts, moved(clip.part_poses(), obj_delta))
        height = low[:, 2] - support_heights(clip, scene, low[:, :2])
        held = np.clip((height - 0.005) / 0.01, 0.0, 1.0)
        w = blend * held[:, None]  # [T, 2]
        dom = np.argmax(w, axis=1)
        idx = np.arange(len(w))
        # the dominant hand's deviation, scaled by its weight minus the other hand's: a held object
        # follows the hand that holds it; held by both hands, it stays (their deviations disagree)
        wo = w if other is None else other * held[:, None]  # ``other``: the other hand's holding weight
        r = np.clip(w[idx, dom] - wo[idx, 1 - dom], 0.0, 1.0)
        trans = (achieved[idx, dom, :3, 3] - near[idx, dom, :3, 3]) * r[:, None]
        Rd = np.einsum("tij,tkj->tik", achieved[idx, dom, :3, :3], near[idx, dom, :3, :3])
        Rs = Rotation.from_rotvec(Rotation.from_matrix(Rd).as_rotvec() * r[:, None]).as_matrix()
        pivot = near[idx, dom, :3, 3]
        E = np.tile(np.eye(4), (len(w), 1, 1))
        E[:, :3, :3] = Rs
        E[:, :3, 3] = pivot + trans - np.einsum("tij,tj->ti", Rs, pivot)  # rotate about the palm, then move
        shift = np.linalg.norm(trans, axis=1) * 1e3
        return E, {"feedback_shift_mm_max": float(shift.max()), "feedback_shift_mm_median_held": (
            float(np.median(shift[held > 0])) if (held > 0).any() else 0.0), "feedback_held_frames": int((held > 0).sum())}

    # ------------------------------------------------------------------ free fingers (finger_mode)
    def object_pieces(self, clip: HOIInput) -> tuple[np.ndarray, np.ndarray]:
        """The object's plane-reduced convex pieces for the hand-object barrier: planes ``[Pc, H, 4]`` in
        their part's frame (outside: ``n . x + b > 0``) and each piece's part index ``[Pc]``; the pieces
        are the floating hands' convex parts (as :meth:`_head_object_pieces`), else the part's own hull.
        Padded to a power of two with pieces that put every point outside."""
        from extreme_motion_retargeting.tasks.dexterous.object_parts import load_object_parts, reduced_parts

        H = int(self.config["object_max_planes"])
        meta = getattr(clip, "meta", None) or {}
        d = self.config[parts_setting(meta.get("dataset"), len(clip.parts) > 1)]
        eqs, owner = [], []
        for p, part in enumerate(clip.parts):
            pieces = None
            if d is not None and meta.get("object") is not None:
                name = f"{meta['object']}/{part.name}" if len(clip.parts) > 1 else meta["object"]
                try:
                    pieces = [np.asarray(x, dtype=np.float64) for x in load_object_parts(d, name)]
                except FileNotFoundError:
                    pieces = None
            if not pieces:
                pieces = [np.asarray(part.vertices, dtype=np.float64)]
            if meta.get("object_open_cavity", False) and len(clip.parts) == 1 and clip.dexterous.get("right") is not None:
                # an open container: its inside made solid as for the floating hands (the evaluator fills the
                # cavity; a barrier on the walls alone pushed fingers through a thin wall into the cup)
                from extreme_motion_retargeting.tasks.dexterous.object_parts import ConvexPartsObject
                from extreme_motion_retargeting.tasks.dexterous.pipeline import cavity_plug

                self._floating._setup()
                dex = clip.dexterous["right"]
                obj = ConvexPartsObject(pieces, dex.episode.object_poses, max_planes=H)
                pl = cavity_plug(dex, obj, float(self._floating._pipe.settings("surface").cavity_plug_mm))
                if pl is not None and pl[0] is not None:
                    pieces = [np.asarray(x, dtype=np.float64) for x in pl[0].parts]
            red, _ = reduced_parts(pieces, H)
            for e, _v, _err in red:
                row = np.zeros((H, 4))
                row[:, 3] = -1e3  # unused planes: never the largest value of their piece
                row[: len(e)] = e
                eqs.append(row)
                owner.append(p)
        n = 1 << int(np.ceil(np.log2(max(len(eqs), 1))))
        pad = np.zeros((H, 4))
        pad[:, 3] = 1e3  # a padding piece: every point 1 km outside it
        eqs += [pad] * (n - len(eqs))
        owner += [0] * (n - len(owner))
        return np.stack(eqs), np.asarray(owner, dtype=np.int64)

    @staticmethod
    def world_planes(eq: np.ndarray, owner: np.ndarray, part_poses: np.ndarray) -> np.ndarray:
        """``[T, Pc, H, 4]`` world planes of the pieces ``eq [Pc, H, 4]`` (part frames) at part poses
        ``[T, P, 4, 4]``; padding planes and pieces stay as they are."""
        Pw = part_poses[:, owner]  # [T, Pc, 4, 4]
        R, o = Pw[..., :3, :3], Pw[..., :3, 3]
        n = np.einsum("tpij,phj->tphi", R, eq[..., :3])
        b = eq[None, ..., 3] - np.einsum("tphi,tpi->tph", n, o)
        inert = np.abs(eq[..., 3]) >= 1e3 - 1e-9
        b = np.where(inert[None], eq[None, ..., 3], b)
        return np.ascontiguousarray(np.concatenate([n, b[..., None]], -1))

    def pad_setup(self, clip: HOIInput, P_all: list[np.ndarray], fingers: np.ndarray, cblend: np.ndarray,
                  blend: np.ndarray) -> dict[str, Any]:
        """The pad points of ``finger_mode`` "joint" / "track": per hand, the ``joint_pads`` hand spheres that
        are most often within ``joint_pad_near_mm`` of the object in the floating solution on contact frames.
        Returns their frames and local centres (constant), their centres in the floating palm's frame per frame
        (``local_in_palm [T, 2N, 3]``, from the floating fingers), their weight factors ``[T, 2N]`` (the hand's
        blend times a ramp of the floating gap, smoothed in time) and the object's pieces."""
        import jax.numpy as jnp
        from scipy.ndimage import gaussian_filter1d

        cfg, body = self.config, self.body
        T = clip.num_frames
        N = int(cfg["joint_pads"])
        key = ("padfk",)
        compile_s = 0.0
        if key not in body._compiled:
            tc = time.perf_counter()
            wrist = np.array([body.model.link_joint_index(self.hoi_cfg.mount_parent(s)) for s in SIDES])
            mounts = jnp.asarray(np.stack([self.hoi_cfg.mount_transform(s) for s in SIDES]))
            idx = jnp.asarray(np.concatenate([body.hand_spheres[s] for s in SIDES]))
            robot = body.robot

            def fk(x):
                tfs = robot.joint_to_world_transforms(x)
                return tfs[wrist] @ mounts, robot._link_collision_positions(tfs)[idx]

            body._compiled[key] = RowProgram(fk, (np.zeros(robot.nq),))
            compile_s = time.perf_counter() - tc
        q = np.tile(np.asarray(body.robot.default_configuration, dtype=np.float64), (T, 1))
        q[:, body.finger_q] = fingers
        palms, pos = body._compiled[key](q)
        palms, pos = np.asarray(palms), np.asarray(pos)
        n_r = len(body.hand_spheres["right"])
        side = np.r_[np.zeros(n_r, int), np.ones(len(pos[0]) - n_r, int)]
        inv = np.linalg.inv(palms)  # [T, 2, 4, 4]
        inv_s = inv[:, side]  # [T, n, 4, 4]
        lip = np.einsum("tsij,tsj->tsi", inv_s[..., :3, :3], pos) + inv_s[..., :3, 3]  # in the palm frame
        tp = time.perf_counter()
        eq, owner = self.object_pieces(clip)  # per object preprocessing, as the floating hands' convex parts
        prep_s = time.perf_counter() - tp
        Wh = self.world_planes(eq, owner, clip.part_poses())  # the human's object (the floating hands' world)
        radii = np.asarray(body.robot.flat_collision_radii, dtype=np.float64)
        flat = np.concatenate([body.hand_spheres[s] for s in SIDES])
        near, far = 1e-3 * float(cfg["joint_pad_near_mm"]), 1e-3 * float(cfg["joint_pad_far_mm"])
        sel, wts, lips = [], [], []
        for k in range(2):
            ids = np.flatnonzero(side == k)
            X = np.einsum("tij,tnj->tni", P_all[k][:, :3, :3], lip[:, ids]) + P_all[k][:, None, :3, 3]
            gap = np.empty(X.shape[:2])
            for a in range(0, T, 32):  # blocks of frames: [t, n, Pc, H] is large for a whole clip
                val = np.einsum("tnk,tphk->tnph", X[a:a + 32], Wh[a:a + 32, ..., :3]) + Wh[a:a + 32, None, ..., 3]
                gap[a:a + 32] = val.max(-1).min(-1)
            gap -= radii[flat[ids]][None]  # [T, n]
            on = cblend[:, k] > 0
            score = ((gap < near) & on[:, None]).sum(0) + 1e-6 * (-np.median(np.where(on[:, None], gap, far), 0))
            top = ids[np.argsort(-score)[:N]]
            sel.append(top)
            g = gap[:, np.searchsorted(ids, top)]
            w = np.clip((far - g) / (far - near), 0.0, 1.0) * blend[:, k, None]
            sg = float(cfg["joint_pad_sigma_frames"])
            if sg > 0:
                w = gaussian_filter1d(w, sg, axis=0, mode="nearest")
            wts.append(w)
            lips.append(lip[:, top])
        sel = np.concatenate(sel)
        frame, local = body.sphere_layout(flat[sel])
        return {"frame": frame, "local": local, "lip": np.concatenate(lips, 1), "w": np.concatenate(wts, 1),
                "eq": eq, "owner": owner, "compile_s": compile_s, "prep_s": prep_s, "spheres": flat[sel]}

    def set_pads(self, frames: dict[str, np.ndarray], pads: dict[str, Any], near_all: np.ndarray,
                 part_poses: np.ndarray, E: np.ndarray | None = None, hold: np.ndarray | None = None,
                 weight: bool = True) -> None:
        """The pad and barrier rows' frame data (in place on ``frames``): pad targets ``near_all [T, 2, 4, 4]``
        (the object-relative palm targets) times the pads' palm-frame centres, moved by the object's stage-4
        transform ``E [T, 4, 4]`` and rest hold ``hold [T, 3]`` if given; the object's world planes at
        ``part_poses [T, P, 4, 4]`` (already moved)."""
        T = len(near_all)
        N = pads["lip"].shape[1] // 2
        side = np.r_[np.zeros(N, int), np.ones(N, int)]
        ns = near_all[:, side]  # [T, 2N, 4, 4]
        tgt = np.einsum("tnij,tnj->tni", ns[..., :3, :3], pads["lip"]) + ns[..., :3, 3]
        if E is not None:
            tgt = np.einsum("tij,tnj->tni", E[:, :3, :3], tgt) + E[:, None, :3, 3]
        if hold is not None:
            tgt = tgt + hold[:, None]
        frames["pad_target"] = np.ascontiguousarray(tgt)
        frames["pad_frame"] = np.ascontiguousarray(np.tile(pads["frame"], (T, 1)))
        frames["pad_local"] = np.ascontiguousarray(np.tile(pads["local"], (T, 1, 1)))
        if weight:
            frames["pad_w"] = np.ascontiguousarray(pads["w"])
        frames["obj_planes"] = self.world_planes(pads["eq"], pads["owner"], part_poses)

    def _stage4(self, clip: HOIInput, clip_in: HOIInput, q: np.ndarray, near_all: np.ndarray, blend: np.ndarray,
                cblend: np.ndarray, delta: np.ndarray, scene: SceneMap) -> dict[str, Any]:
        """Stage 4 on the trajectory ``q``: the feedback transform ``E`` (None: none) at the palms ``q``
        achieves, the object's poses moved by ``delta``, ``E`` and the rest hold, and diagnostics."""
        cfg = self.config
        achieved = self.body.palm_poses(q)
        t4 = time.perf_counter()
        E, d4 = self.feedback(clip, q, achieved, near_all, blend, delta, scene, other=cblend)
        feedback_s = time.perf_counter() - t4
        diag = dict(d4)
        obj_poses = moved(clip.object_poses, delta)
        part_poses = moved(clip.part_poses(), delta)
        stage1_parts = part_poses
        if E is not None:
            obj_poses = E @ obj_poses
            part_poses = E[:, None] @ part_poses
        # where the human's object rests, the robot's stays put (the evaluator's rest rule)
        hold, dh_ = rest_hold(clip_in, obj_poses, float(cfg["rest_speed_mps"]))
        if hold is not None:
            obj_poses[:, :3, 3] += hold
            part_poses[:, :, :3, 3] += hold[:, None]
            diag.update(dh_)
        return {"E": E, "hold": hold, "obj_poses": obj_poses, "part_poses": part_poses, "stage1_parts": stage1_parts,
                "diag": diag, "feedback_s": feedback_s}

    def retarget(self, clip: HOIInput, floating: dict[str, np.ndarray] | None = None) -> HOIResult:
        """``floating``: precomputed stage-2 solutions (tests, ablations); their time is then not counted."""
        self._setup()
        cfg = self.config
        self.body.full_rows = self.body._floor_cap is None  # the floor-row cap is tried on every clip
        self._turn_R = None  # head_turn's rotation of this clip (None: not turned)
        clip_in = clip  # the clip as given (``clip`` may be replaced by one with the object turned)
        head_compile_s = self._head_program(clip.num_frames) if cfg["head_relation"] else 0.0
        timing: dict[str, float] = {}
        diag: dict[str, Any] = {}
        # stage 1
        t0 = time.perf_counter()
        scene, params = self.scene_map(clip)
        delta = place_object(clip, scene)
        timing["scene_solve_s"] = time.perf_counter() - t0
        # stage 2
        floating_given = floating is not None
        if floating is None:
            floating, t2, d2 = self.floating_hands(clip)
            timing.update(t2)
            diag.update(d2)
            # the hands' compiled programs are kept for the next clips (a clip whose object has the same number
            # of parts finds them; both hands of a clip share them) while the process's memory mappings stay
            # within the body programs' budget (solvers/block_programs.py), else dropped with JAX's caches
            maps = map_count()
            free = maps is None or maps > self.body._compiled.map_budget
            if free:
                self._floating.release_programs()
                import gc

                import jax

                jax.clear_caches()
                gc.collect()
        else:
            timing.update({f"{s}_hand_solve_s": 0.0 for s in SIDES})
            diag["floating"] = "given"
        # stage 3 targets
        t3 = time.perf_counter()
        T = clip.num_frames
        names = list(self.body.joint_names)
        hand_names = list(self._hand.joint_names)
        order = sorted(self.body.finger_joints["right"] + self.body.finger_joints["left"])
        fingers = np.zeros((T, len(order)))  # both hands' finger joints, robot q order
        palm = np.zeros((T, 2, 4, 4))
        palm_w = np.zeros((T, 2))
        blend = np.zeros((T, 2))
        cblend = np.zeros((T, 2))  # contact ramps only (no near-distance term): the hands that hold
        near_all = np.zeros((T, 2, 4, 4))
        P_all, palm_free = [], []
        for k, side in enumerate(SIDES):
            for j, n in enumerate(hand_names):
                fingers[:, order.index(names.index(self.hoi_cfg.hand_name(n, side)))] = floating[side][:, 6 + j]
            P = self.palm_world(floating[side], side)
            P = smooth_off_contact(P, clip.contact_frames[side], int(cfg["contact_ramp"]), float(cfg["near_pos_sigma_frames"]),
                                   float(cfg["near_rot_sigma_frames"]))
            P_all.append(P)
            a = contact_blend(clip.contact_frames[side], int(cfg["contact_ramp"]))
            cblend[:, k] = a
            # the distance only where it can raise the blend (not on contact frames, where it is 1 already),
            # and only up to far_m, where its blend is 0
            a = np.maximum(a, distance_blend(hand_object_distance(clip, side, a < 1.0, float(cfg["far_m"])),
                                             float(cfg["near_m"]), float(cfg["far_m"])))
            blend[:, k] = a
            near = moved(P, delta)  # object-relative
            free = scene.poses(smooth_poses(P, float(cfg["free_sigma_frames"])))  # human-like, smoothed in time
            palm_free.append(free)
            palm[:, k] = near
            near_all[:, k] = near
            palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * free[:, :3, 3]
            palm[:, k, :3, :3] = blend_rotations(near[:, :3, :3], free[:, :3, :3], 1 - a)
            palm_w[:, k] = float(cfg["palm_free_scale"]) + (1 - float(cfg["palm_free_scale"])) * a
        b = clip.body
        dirs = []
        for sd in ("left", "right"):
            jp = [b.positions[:, b.index(f"{sd}_{k}")] for k in ("shoulder", "elbow", "wrist")]
            dirs.append(np.stack([jp[1] - jp[0], jp[2] - jp[1]], 1))
        arm_dir = np.stack(dirs, 1)  # [T, 2 (left, right), 2 (upper arm, forearm), 3]
        arm_dir /= np.linalg.norm(arm_dir, axis=-1, keepdims=True)
        fq = np.asarray(order)  # actuated-joint indices of the finger columns
        fingers = np.clip(fingers, self.body.loco.q_min[fq], self.body.loco.q_max[fq])
        frames = self.body.frames(clip, params, palm, palm_w, fingers)
        fm = cfg["finger_mode"]
        pads = None
        palm_w0 = np.array(frames["palm_w"])  # the smoothing keeps these palm weights
        if fm != "frozen":  # the pad points and the object's pieces (solve time: per clip, at run time)
            pads = self.pad_setup(clip, P_all, fingers, cblend, blend)
            t3 += pads["compile_s"] + pads["prep_s"]  # the FK program's compilation and the object's pieces: not solve time
            pscale = 1.0 - cblend * (1.0 - float(cfg["joint_palm_scale"]))  # palm weight factor in the free-finger passes
            if fm == "joint":
                frames["palm_w"] = np.ascontiguousarray(palm_w0 * pscale)

        def update_pads(weight: bool = True) -> None:  # the pad targets and object planes on the current targets
            if pads is not None:
                self.set_pads(frames, pads, near_all, moved(clip.part_poses(), delta), weight=weight)

        update_pads()
        lf = leg_smooth_frames(cfg, b, scene.scale, names, self.body.loco.q_min, self.body.loco.q_max)
        smooth_frames = {"arm_dir": arm_dir, "pelvis_xy": scene.scale * b.positions[:, b.index("pelvis"), :2]}
        if float(cfg["smooth_w_trunk_deg"]) > 0:
            smooth_frames["trunk_rmat"] = self.body.trunk_targets(frames)
        if float(cfg["arm_dir_held_scale"]) != 1.0:
            # the arm holding a lifted object along the human's bones, more than elsewhere: the object
            # follows the palm it reaches (feedback "shift"), so the palm target gives way to the arm there.
            # Arm order as arm_dir: left, right; blend: right, left
            lift = self.lift_weight(clip)
            if clip.articulated or len(clip.parts) != 1 or cfg["feedback"] == "none":
                lift = np.zeros_like(lift)  # the object does not follow the palms (feedback): the palms must stay
            follow = np.clip(blend - cblend[:, ::-1], 0.0, 1.0) * lift[:, None]  # [T, 2] (right, left): the object
            # follows this hand (feedback "shift"); held by both hands it follows neither
            # ... and the idle arm (its hand touches nothing) while the other hand carries the object alone
            follow = np.maximum(follow, (1.0 - cblend) * follow[:, ::-1])
            from scipy.ndimage import gaussian_filter1d

            sg = float(cfg["arm_dir_held_sigma_frames"])  # a fast switch of the weight jerks the arm (contact onsets)
            if sg > 0:
                follow = np.minimum(follow, gaussian_filter1d(follow, sg, axis=0, mode="nearest"))
            m = 1.0 + (float(cfg["arm_dir_held_scale"]) - 1.0) * follow[:, ::-1]
            smooth_frames["arm_dir_w2"] = np.ascontiguousarray(m ** 2)
        smooth_frames.update(lf)
        torso_off = next(f.rot_offset_matrix() for f in self.body.loco.config.frames if f.robot == self.body.torso_link)
        smooth_frames.update(elbow_smooth_frames(cfg, b, torso_off, blend))
        smooth_frames.update(head_still.smooth_frames(cfg, b, scene.scale, clip.fps))  # {} when off
        prep_s = time.perf_counter() - t3
        tb_topo = None
        hw0 = None
        if cfg["head_relation"] and self._head is not None and float(cfg["head_turn"]) > 0:
            hw0 = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - clip.body.positions[:, clip.body.index("head")], axis=1),
                                 float(cfg["head_near_m"]), float(cfg["head_far_m"]))
            if hw0.max() <= 0:
                hw0 = None
        if cfg["object_topology"] or hw0 is not None:  # a body solve without palm targets
            fb = dict(frames)
            fb["palm_w"] = np.zeros_like(frames["palm_w"])  # the body without its hands
            if "pad_w" in fb:
                fb["pad_w"] = np.zeros_like(fb["pad_w"])
            q_b, tb_topo = self.body.solve(fb, clip.fps, second=False)
            if "trunk_rmat" in smooth_frames:  # the trunk rows' target: this solve's pelvis and torso
                tfs_b, _ = self.body._transforms(q_b)
                smooth_frames["trunk_rmat"] = np.ascontiguousarray(np.asarray(tfs_b)[:, self.body.trunk_joints, :3, :3])
            th2 = time.perf_counter()

            def retarget_palms(rot: bool) -> None:
                for k in range(2):
                    near = moved(P_all[k], delta)
                    a = blend[:, k]
                    near_all[:, k] = near
                    palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
                    if rot:
                        palm[:, k, :3, :3] = blend_rotations(near[:, :3, :3], palm_free[k][:, :3, :3], 1 - a)
                frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
                frames["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])

            if hw0 is not None and not clip.articulated:
                self._turn_R = None
                Eh, dh_ = self.head_turn(clip, q_b, hw0)
                turned = rotated_clip(clip, Eh)  # the object (and both palms) turned with the robot head
                d_t = place_object(turned, scene)
                # only if the turned object then fits the robot head (the head-relative placement is not
                # skipped on the body without hands): a turn that cannot end on the face only moves the hands
                fit, _ = self.head_offset(turned, scene, d_t, q_b, capped=False)  # at the head itself, not where the cap stops
                dh_["head_turn"] = "applied" if fit is not None and not _.get("head_relation", "").startswith("skipped") else "dropped: no fit"
                diag.update(dh_)
                if dh_["head_turn"] != "applied":
                    self._turn_R = None
                else:
                    clip = turned
                    P_all = [Eh @ P for P in P_all]
                    delta = d_t
                    retarget_palms(True)
            if cfg["object_topology"]:
                held = np.max(blend, axis=1)  # a hand at the object (contact ramp, near distance)
                dt, dtd = self.topology_offset(clip, scene, delta, q_b, held)
                diag.update(dtd)
                if dt is not None:
                    delta = delta + dt
                    delta[:, 2] += support_lift(clip, scene, delta)  # never pulled into the table
                    retarget_palms(False)
            prep_s += time.perf_counter() - th2
            timing["topology_body_solve_s"] = tb_topo["solve_s"]
        hw = None
        if cfg["head_relation"] and self._head is not None:  # head phases: the human's object near the head
            hw = distance_blend(np.linalg.norm(clip.object_poses[:, :3, 3] - clip.body.positions[:, clip.body.index("head")], axis=1),
                                float(cfg["head_near_m"]), float(cfg["head_far_m"]))
        head = hw is not None and hw.max() > 0
        # on head phases the robot head is read after pass 1, then one pass 2 per object placement
        update_pads(weight=False)
        q, tb = self.body.solve(frames, clip.fps, second=not head)
        if tb_topo is not None:  # the body-only pass of the object topology is solve time too
            tb["solve_s"] += tb_topo["solve_s"]
            tb["compile_s"] += tb_topo["compile_s"]

        def again(q: np.ndarray, moved_targets: bool) -> np.ndarray:
            """Pass 2 on the current targets (its time added to ``tb``); the compiled programs are the same
            (targets are data)."""
            update_pads(weight=False)
            if moved_targets:
                q, tb2 = self.body.resolve(frames, clip.fps, q)
            else:
                q, tb2 = self.body.second_pass(frames, clip.fps, q)
            tb["solve_s"] += tb2["solve_s"]
            tb["compile_s"] += tb2["compile_s"]
            if moved_targets:
                tb["head_resolve_s"] = tb.get("head_resolve_s", 0.0) + tb2["solve_s"]
            for key in ("pass2_s", "init_iters_pass2", "sc_link_pairs", "floor_rows", "floor_gap_m", "floor_rows_resolve_s"):
                if key in tb2:
                    tb[key] = tb2[key]
            return q

        if head:
            th = time.perf_counter()
            dh, hd = self.head_offset(clip, scene, delta, q)
            diag.update(hd)
            if dh is not None:
                delta = delta + dh
                # the torso held where the object was placed against the head (the body would lean toward
                # the object it brings to the head, and the head into it).
                # The target is the per-frame solve's head, smoothed in time (that solve is not smooth yet,
                # a pin on its raw path would carry its jerk into the smoothed trajectory)
                Tt, _ = self.head_frames(q)
                Ts = smooth_poses(Tt, float(cfg["head_pin_sigma_frames"]))
                frames["head_pos"] = np.ascontiguousarray((np.einsum("tij,j->ti", Ts[:, :3, :3], self._head["center"]) + Ts[:, :3, 3])[:, None])
                frames["head_rmat"] = np.ascontiguousarray(Ts[:, None, :3, :3])
                frames["head_w"] = np.ascontiguousarray(hw[:, None])
                for k in range(2):
                    near = moved(P_all[k], delta)
                    a = blend[:, k]
                    near_all[:, k] = near
                    palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
                frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
                frames["palm_rmat"] = np.ascontiguousarray(palm[:, :, :3, :3])
            prep_s += time.perf_counter() - th  # counted also when the placement is skipped
            q = again(q, dh is not None)
            if dh is not None:
                for r in range(int(cfg["head_rounds"])):
                    th = time.perf_counter()
                    extra = self.head_repush(clip, delta, q, hw > 0)
                    diag[f"head_repush_mm_max_{r}"] = float(1e3 * np.linalg.norm(extra, axis=1).max())
                    if np.linalg.norm(extra, axis=1).max() < 1e-3:
                        prep_s += time.perf_counter() - th
                        break
                    delta = delta + extra
                    for k in range(2):
                        near = moved(P_all[k], delta)
                        a = blend[:, k]
                        near_all[:, k] = near
                        palm[:, k, :3, 3] = a[:, None] * near[:, :3, 3] + (1 - a[:, None]) * palm_free[k][:, :3, 3]
                    frames["palm_pos"] = np.ascontiguousarray(palm[:, :, :3, 3])
                    prep_s += time.perf_counter() - th
                    if 1e3 * np.linalg.norm(extra, axis=1).max() < float(cfg["head_repush_resolve_mm"]):
                        break  # a small push: the targets moved, the smoothing and pass 3 follow them
                    q = again(q, True)
        pre = None  # stage 4 (feedback, rest hold), run early with free fingers in pass 3
        if cfg["smooth"]:
            loco = self.body.loco
            from extreme_motion_retargeting.tasks.locomotion.engine import contact_weights

            cl = loco.config.contact_lock
            foot_w = contact_weights(loco.foot_contacts(clip.body), cl.min_frames, cl.blend_frames)
            q, ts = self.body.smooth(q, {**frames, **smooth_frames, "palm_w": palm_w0}, foot_w, clip.fps)
            tb["solve_s"] += ts["smooth_s"]
            tb["compile_s"] += ts["smooth_compile_s"]
            tb["smooth_s"] = ts["smooth_s"]
            if fm == "joint":  # the fingers of the per-frame passes, smoothed apart
                tf = time.perf_counter()
                q = self.body.smooth_fingers(q, clip.fps)
                tb["solve_s"] += time.perf_counter() - tf
            # pass 3
            if fm != "frozen":  # stage 4 on the smoothed trajectory: pass 3 solves the hands on the final object
                pre = self._stage4(clip, clip_in, q, near_all, blend, cblend, delta, scene)
                frames["fingers_track"] = np.ascontiguousarray(q[:, self.body.finger_q] if fm == "joint" else frames["fingers"])
                frames["palm_w"] = np.ascontiguousarray(palm_w0 * pscale)
                self.set_pads(frames, pads, near_all, pre["part_poses"], E=pre["E"], hold=pre["hold"])
            q, tt = self.body.track(q, frames, clip.fps)
            q = np.array(q)
            nqf = self.body.robot.nq_floating
            q[:, nqf:] = np.clip(q[:, nqf:], self.body.loco.q_min, self.body.loco.q_max)  # CBF round-off
            tb["solve_s"] += tt["track_s"]
            tb["compile_s"] += tt["track_compile_s"]
            tb["track_s"] = tt["track_s"]
        timing["body_solve_s"] = tb["solve_s"]
        timing["body_compile_s"] = tb["compile_s"] + head_compile_s + (pads["compile_s"] if pads is not None else 0.0)
        if pads is not None:
            diag["pad_spheres"] = [int(x) for x in pads["spheres"]]
        timing["body_prep_s"] = prep_s
        diag.update({f"body_{k}": v for k, v in tb.items() if k not in ("solve_s", "compile_s")})
        # diagnostics: palm residual on contact frames
        achieved = self.body.palm_poses(q)
        if pre is None:
            pre = self._stage4(clip, clip_in, q, near_all, blend, cblend, delta, scene)
        timing["feedback_solve_s"] = pre["feedback_s"]
        diag.update(pre["diag"])
        obj_poses, part_poses, stage1_parts = pre["obj_poses"], pre["part_poses"], pre["stage1_parts"]
        # palm error against the floating solve's palm in the contacted part's frame (contact frames):
        # the body stage alone (stage-1 object) and after stage 4 (the object moved with the palm)
        for k, side in enumerate(SIDES):
            fh = self._last_floating.get(side) if floating_given is False else None
            m = np.asarray(clip.contact_frames[side], dtype=bool)
            if fh is None or not m.any():
                continue
            idx = np.arange(T)
            for tag, Pp in (("body", stage1_parts), ("final", part_poses)):
                X = np.linalg.inv(Pp[idx, fh.part_index]) @ achieved[:, k]
                pe = np.linalg.norm(X[:, :3, 3] - fh.palm_in_part[:, :3, 3], axis=1)[m] * 1e3
                Rr = np.einsum("tji,tjk->tik", X[:, :3, :3], fh.palm_in_part[:, :3, :3])
                re = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))[m]
                diag[f"{side}_palm_vs_floating_{tag}_mm_mean"] = float(pe.mean())
                diag[f"{side}_palm_vs_floating_{tag}_mm_max"] = float(pe.max())
                diag[f"{side}_palm_vs_floating_{tag}_deg_mean"] = float(re.mean())
                diag[f"{side}_palm_vs_floating_{tag}_deg_max"] = float(re.max())
        for k, side in enumerate(SIDES):
            m = np.asarray(clip.contact_frames[side], dtype=bool)
            err = np.linalg.norm(achieved[:, k, :3, 3] - palm[:, k, :3, 3], axis=1) * 1e3
            diag[f"{side}_palm_err_mm_contact_p50"] = float(np.median(err[m])) if m.any() else None
            diag[f"{side}_palm_err_mm_contact_max"] = float(err[m].max()) if m.any() else None
            diag[f"{side}_palm_err_mm_all_p50"] = float(np.median(err))
            Rr = np.einsum("tji,tjk->tik", achieved[:, k, :3, :3], palm[:, k, :3, :3])
            ang = np.degrees(np.arccos(np.clip((np.trace(Rr, axis1=1, axis2=2) - 1) / 2, -1, 1)))
            diag[f"{side}_palm_err_deg_contact_p50"] = float(np.median(ang[m])) if m.any() else None
            diag[f"{side}_palm_err_deg_contact_max"] = float(ang[m].max()) if m.any() else None
        # target building (palm targets, hand-object distances) counts as solve time
        solve_s = (timing["scene_solve_s"] + timing["right_hand_solve_s"] + timing["left_hand_solve_s"]
                   + timing["body_prep_s"] + timing["body_solve_s"] + timing["feedback_solve_s"])
        timing.update(solve_s=solve_s, frames=float(T), fps=T / solve_s if solve_s > 0 else float("inf"),
                      compile_s=timing["body_compile_s"] + timing.get("right_hand_compile_s", 0.0)
                      + timing.get("left_hand_compile_s", 0.0))
        parts = cfg[parts_setting((getattr(clip, "meta", None) or {}).get("dataset"), clip.articulated)]
        meta = {
            "method": self.name, "scene_map": scene.to_dict(),
            "object_placement": "lowest point and horizontal centre mapped by the scene map; real size; human orientation",
            "object_offset_minus_map_mm": {
                "median": float(np.median(1e3 * np.linalg.norm(delta - (scene.points(clip.object_poses[:, :3, 3])
                                                                        - clip.object_poses[:, :3, 3]), axis=1))),
            },
            "body_config": self.body.loco.config.path, "hand": cfg["hand"], "preset": cfg["preset"],
            "dexterous_mode": "hand_mesh_object_mesh" if parts is not None else "hand_mesh_only",
            "object_parts": None if parts is None else Path(parts).name,
            "clip_params": params.to_dict(),
            "settings": {k: v for k, v in cfg.items() if k not in PARTS_SETTINGS},
        }
        tab = None if clip.table_poses is None else scene.poses(clip.table_poses)
        return HOIResult(
            robot=self.robot, method=self.name, clip=clip.name, fps=clip.fps, q=q, joint_names=names,
            object_poses=obj_poses, object_scale=1.0,
            part_poses=part_poses, part_names=clip.part_names,
            table_poses=tab, table_scale=scene.scale, timing=timing, diagnostics=diag, meta=meta,
            extra={**{f"floating_q_{s}": q_s for s, q_s in floating.items()}, "object_offset": delta,
                   "palm_target": palm, "palm_blend": blend})


__all__ = ["DEFAULTS", "BodyStage", "HandFirstMethod", "contact_blend", "place_object", "smooth_off_contact"]
